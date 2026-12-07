"""Phase 4: Offline Base vs. Fine-Tuned benchmark on held-out test.jsonl (50 frames)."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from rouge_score import rouge_scorer
from transformers import AutoModelForImageTextToText, AutoProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL_DIR = PROJECT_ROOT / "models" / "base" / "SmolVLM2-500M-Video-Instruct"
DEFAULT_MERGED_MODEL_DIR = PROJECT_ROOT / "models" / "merged"
DEFAULT_TEST_JSONL = PROJECT_ROOT / "dataset" / "test.jsonl"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "output" / "eval_results.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 4: Benchmark Base vs. Fine-Tuned SmolVLM2 on held-out test frames."
    )
    parser.add_argument(
        "--base-model-dir",
        type=Path,
        default=DEFAULT_BASE_MODEL_DIR,
        help=f"Base model path (default: {DEFAULT_BASE_MODEL_DIR}).",
    )
    parser.add_argument(
        "--merged-model-dir",
        type=Path,
        default=DEFAULT_MERGED_MODEL_DIR,
        help=f"Fine-tuned merged model path (default: {DEFAULT_MERGED_MODEL_DIR}).",
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=DEFAULT_TEST_JSONL,
        help=f"Held-out evaluation JSONL (default: {DEFAULT_TEST_JSONL}).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Benchmark JSON output path (default: {DEFAULT_OUTPUT_JSON}).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Maximum generated tokens per frame (default: 32).",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Test dataset not found: {path}")
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"Test dataset is empty: {path}")
    return records


def is_clean_spoken_line(text: str) -> bool:
    if not text:
        return False
    stripped = text.strip()
    if stripped.startswith(('"', "'")) and stripped.endswith(('"', "'")):
        return False
    lowered = stripped.lower()
    if lowered.startswith(("mode:", "assistant:", "user:", "sure,", "here is")):
        return False
    return True


def evaluate_model(
    label: str,
    model_dir: Path,
    records: list[dict[str, str]],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Load model offline on MPS and benchmark all held-out test records."""
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    print(f"\n[{label}] Loading offline from {model_dir} ...")
    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    if hasattr(processor, "image_processor") and hasattr(
        processor.image_processor, "do_image_splitting"
    ):
        processor.image_processor.do_image_splitting = False

    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=torch.float16,
        _attn_implementation="eager",
    ).to("mps")
    model.eval()
    torch.mps.synchronize()
    print(f"[{label}] Loaded in {time.perf_counter() - t_load:.2f}s")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def infer_one(record: dict[str, str]) -> tuple[str, float]:
        img_path = Path(record["image"])
        if not img_path.is_absolute():
            img_path = PROJECT_ROOT / img_path
        image = Image.open(img_path).convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": record["prompt"]},
                ],
            }
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[image], return_tensors="pt")
        inputs = {
            k: (v.to("mps", dtype=torch.float16) if torch.is_floating_point(v) else v.to("mps"))
            for k, v in inputs.items()
        }
        in_len = inputs["input_ids"].shape[1]

        torch.mps.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        torch.mps.synchronize()
        elapsed = time.perf_counter() - t0

        pred = processor.batch_decode(generated_ids[:, in_len:], skip_special_tokens=True)[
            0
        ].strip()
        return pred, elapsed

    # Warm-up pass
    _ = infer_one(records[0])

    predictions: list[dict[str, Any]] = []
    latencies: list[float] = []
    word_counts: list[int] = []
    in_range_hits = 0
    clean_hits = 0
    r1_scores: list[float] = []
    r2_scores: list[float] = []
    rl_scores: list[float] = []

    for idx, rec in enumerate(records, start=1):
        pred, latency = infer_one(rec)
        wc = len(pred.split())
        in_range = 12 <= wc <= 20
        clean = is_clean_spoken_line(pred)
        scores = scorer.score(rec["target"], pred)

        latencies.append(latency)
        word_counts.append(wc)
        in_range_hits += int(in_range)
        clean_hits += int(clean)
        r1_scores.append(scores["rouge1"].fmeasure)
        r2_scores.append(scores["rouge2"].fmeasure)
        rl_scores.append(scores["rougeL"].fmeasure)

        predictions.append(
            {
                "index": idx,
                "image": rec["image"],
                "mode": rec["mode"],
                "target": rec["target"],
                "prediction": pred,
                "word_count": wc,
                "in_word_range_12_20": in_range,
                "clean_format": clean,
                "latency_sec": round(latency, 4),
                "rouge1": round(scores["rouge1"].fmeasure, 4),
                "rouge2": round(scores["rouge2"].fmeasure, 4),
                "rougeL": round(scores["rougeL"].fmeasure, 4),
            }
        )

        if idx % 10 == 0 or idx == len(records):
            print(f"[{label}] Evaluated {idx}/{len(records)} frames...")

    mps_mem_mb = torch.mps.current_allocated_memory() / (1024 * 1024)
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    summary = {
        "label": label,
        "model_dir": str(model_dir),
        "num_frames": len(records),
        "rouge1": round(statistics.mean(r1_scores), 4),
        "rouge2": round(statistics.mean(r2_scores), 4),
        "rougeL": round(statistics.mean(rl_scores), 4),
        "word_count_mean": round(statistics.mean(word_counts), 2),
        "word_count_range_pct": round(100.0 * in_range_hits / len(records), 1),
        "clean_format_pct": round(100.0 * clean_hits / len(records), 1),
        "latency_mean_sec": round(statistics.mean(latencies), 3),
        "latency_min_sec": round(min(latencies), 3),
        "latency_p95_sec": round(sorted_lat[p95_idx], 3),
        "mps_memory_mb": round(mps_mem_mb, 1),
    }

    del model, processor
    gc.collect()
    torch.mps.empty_cache()

    return {"summary": summary, "predictions": predictions}


def main() -> int:
    args = parse_args()

    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS backend is required for Phase 4 evaluation.")

    records = load_jsonl(args.test_jsonl)
    print(f"=== Phase 4: Base vs. Fine-Tuned Benchmark ({len(records)} held-out frames) ===")

    base_res = evaluate_model("Base", args.base_model_dir, records, args.max_new_tokens)
    ft_res = evaluate_model("Fine-Tuned", args.merged_model_dir, records, args.max_new_tokens)

    b = base_res["summary"]
    f = ft_res["summary"]

    print("\n=== Benchmark Comparison ===")
    print(f"{'Metric':<26} {'Base (500M)':>14} {'Fine-Tuned':>14} {'Delta':>12}")
    print("-" * 68)
    metrics_rows = [
        ("ROUGE-1 (F1)", b["rouge1"], f["rouge1"], f["rouge1"] - b["rouge1"], ".4f"),
        ("ROUGE-2 (F1)", b["rouge2"], f["rouge2"], f["rouge2"] - b["rouge2"], ".4f"),
        ("ROUGE-L (F1)", b["rougeL"], f["rougeL"], f["rougeL"] - b["rougeL"], ".4f"),
        (
            "Word Range 12-20 (%)",
            b["word_count_range_pct"],
            f["word_count_range_pct"],
            f["word_count_range_pct"] - b["word_count_range_pct"],
            ".1f",
        ),
        (
            "Clean Spoken Format (%)",
            b["clean_format_pct"],
            f["clean_format_pct"],
            f["clean_format_pct"] - b["clean_format_pct"],
            ".1f",
        ),
        (
            "Mean Words",
            b["word_count_mean"],
            f["word_count_mean"],
            f["word_count_mean"] - b["word_count_mean"],
            ".2f",
        ),
        (
            "Mean Latency (s)",
            b["latency_mean_sec"],
            f["latency_mean_sec"],
            f["latency_mean_sec"] - b["latency_mean_sec"],
            ".3f",
        ),
        (
            "P95 Latency (s)",
            b["latency_p95_sec"],
            f["latency_p95_sec"],
            f["latency_p95_sec"] - b["latency_p95_sec"],
            ".3f",
        ),
    ]
    for name, bv, fv, dv, fmt in metrics_rows:
        sign = "+" if dv >= 0 else ""
        print(f"{name:<26} {format(bv, fmt):>14} {format(fv, fmt):>14} {sign + format(dv, fmt):>12}")

    print("\n=== Sample Side-by-Side Predictions (1 per held-out scenario) ===")
    for idx in (0, 10, 20, 30, 40):
        if idx < len(records):
            bp = base_res["predictions"][idx]
            fp = ft_res["predictions"][idx]
            print(f"\n[{bp['mode'].upper()}] {bp['image']}")
            print(f"  Target    : {bp['target']}")
            print(f"  Base      : {bp['prediction']} ({bp['word_count']}w, {bp['latency_sec']}s)")
            print(f"  Fine-Tuned: {fp['prediction']} ({fp['word_count']}w, {fp['latency_sec']}s)")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "test_jsonl": str(args.test_jsonl),
        "num_frames": len(records),
        "base": base_res,
        "finetuned": ft_res,
    }
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Saved] Full benchmark log -> {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
