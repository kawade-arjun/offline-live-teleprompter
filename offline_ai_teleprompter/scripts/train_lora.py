"""Phase 2: PEFT LoRA fine-tuning on Apple Silicon MPS and weight merging."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    get_cosine_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL_DIR = PROJECT_ROOT / "models" / "base" / "SmolVLM2-500M-Video-Instruct"
DEFAULT_LORA_DIR = PROJECT_ROOT / "models" / "finetuned_lora"
DEFAULT_MERGED_DIR = PROJECT_ROOT / "models" / "merged"
DEFAULT_TRAIN_JSONL = PROJECT_ROOT / "dataset" / "train.jsonl"
DEFAULT_LOG_PATH = PROJECT_ROOT / "output" / "train_lora_log.json"

LORA_TARGET_MODULES = r"model\.text_model\..*\.(q_proj|k_proj|v_proj|o_proj)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2: Fine-tune SmolVLM2 with LoRA on MPS and merge weights."
    )
    parser.add_argument(
        "--base-model-dir",
        type=Path,
        default=DEFAULT_BASE_MODEL_DIR,
        help=f"Locally cached base model path (default: {DEFAULT_BASE_MODEL_DIR}).",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=DEFAULT_TRAIN_JSONL,
        help=f"Training JSONL path (default: {DEFAULT_TRAIN_JSONL}).",
    )
    parser.add_argument(
        "--lora-dir",
        type=Path,
        default=DEFAULT_LORA_DIR,
        help=f"Directory for LoRA adapter output (default: {DEFAULT_LORA_DIR}).",
    )
    parser.add_argument(
        "--merged-dir",
        type=Path,
        default=DEFAULT_MERGED_DIR,
        help=f"Directory for merged offline deployment model (default: {DEFAULT_MERGED_DIR}).",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3).")
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4).",
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate (default: 2e-4).")
    parser.add_argument("--lora-r", type=int, default=8, help="LoRA rank r (default: 8).")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (default: 16).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise ValueError(f"Dataset file is empty: {path}")
    return records


def build_training_example(
    processor: AutoProcessor, record: dict[str, str]
) -> dict[str, torch.Tensor]:
    """Encode image + mode prompt + target script with prompt tokens masked (-100)."""
    image_path = Path(record["image"])
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path
    image = Image.open(image_path).convert("RGB")

    user_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": record["prompt"]},
            ],
        }
    ]
    full_messages = user_messages + [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": record["target"]}],
        }
    ]

    prompt_text = processor.apply_chat_template(user_messages, add_generation_prompt=True)
    full_text = processor.apply_chat_template(full_messages, add_generation_prompt=False)

    prompt_inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
    full_inputs = processor(text=[full_text], images=[image], return_tensors="pt")

    prompt_len = prompt_inputs["input_ids"].shape[1]
    labels = full_inputs["input_ids"].clone()
    labels[:, :prompt_len] = -100

    full_inputs["labels"] = labels
    return full_inputs


def move_batch_to_mps(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k: (v.to("mps", dtype=torch.float16) if torch.is_floating_point(v) else v.to("mps"))
        for k, v in batch.items()
    }


def verify_merged_model(merged_dir: Path, sample_record: dict[str, str]) -> str:
    """Reload merged model strictly offline on MPS and run one sanity inference."""
    processor = AutoProcessor.from_pretrained(str(merged_dir), local_files_only=True)
    if hasattr(processor, "image_processor") and hasattr(
        processor.image_processor, "do_image_splitting"
    ):
        processor.image_processor.do_image_splitting = False

    model = AutoModelForImageTextToText.from_pretrained(
        str(merged_dir),
        local_files_only=True,
        torch_dtype=torch.float16,
        _attn_implementation="eager",
    ).to("mps")
    model.eval()

    image_path = PROJECT_ROOT / sample_record["image"]
    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": sample_record["prompt"]},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt")
    inputs = move_batch_to_mps(inputs)
    in_len = inputs["input_ids"].shape[1]

    torch.mps.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        generated_ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    torch.mps.synchronize()
    latency = time.perf_counter() - t0

    line = processor.batch_decode(generated_ids[:, in_len:], skip_special_tokens=True)[0].strip()
    print(f"[Merged Verify] Latency: {latency:.3f}s ({len(line.split())} words) -> {line!r}")
    del model
    torch.mps.empty_cache()
    return line


def main() -> int:
    args = parse_args()

    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS backend is required for Phase 2 training.")
    if not args.base_model_dir.exists():
        raise FileNotFoundError(f"Base model directory missing: {args.base_model_dir}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    records = load_jsonl(args.train_jsonl)
    print(f"=== Phase 2: LoRA Fine-Tuning on MPS ===")
    print(f"Base Model   : {args.base_model_dir}")
    print(f"Train Pairs  : {len(records)} from {args.train_jsonl}")
    print(f"Epochs / GA  : {args.epochs} epochs, grad_accum={args.grad_accum}, lr={args.lr}")

    processor = AutoProcessor.from_pretrained(str(args.base_model_dir), local_files_only=True)
    if hasattr(processor, "image_processor") and hasattr(
        processor.image_processor, "do_image_splitting"
    ):
        processor.image_processor.do_image_splitting = False

    base_model = AutoModelForImageTextToText.from_pretrained(
        str(args.base_model_dir),
        local_files_only=True,
        torch_dtype=torch.float16,
        _attn_implementation="eager",
    )
    base_model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(base_model, lora_config).to("mps")
    model.print_trainable_parameters()

    print("[Preprocess] Tokenizing training pairs...")
    encoded_examples = [build_training_example(processor, rec) for rec in records]

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    total_optim_steps = math.ceil(len(encoded_examples) / args.grad_accum) * args.epochs
    warmup_steps = max(1, int(0.1 * total_optim_steps))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_optim_steps
    )

    history: list[dict[str, float | int]] = []
    train_start = time.perf_counter()
    global_optim_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        indices = list(range(len(encoded_examples)))
        random.shuffle(indices)

        epoch_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)

        for step_idx, ex_idx in enumerate(indices, start=1):
            batch = move_batch_to_mps(encoded_examples[ex_idx])
            outputs = model(**batch)
            raw_loss = outputs.loss
            if torch.isnan(raw_loss):
                raise RuntimeError(f"Encountered NaN loss at epoch {epoch}, step {step_idx}.")

            scaled_loss = raw_loss / args.grad_accum
            scaled_loss.backward()
            epoch_losses.append(float(raw_loss.item()))

            is_accum_boundary = (step_idx % args.grad_accum == 0) or (step_idx == len(indices))
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_optim_step += 1

            if step_idx % 50 == 0 or step_idx == len(indices):
                avg_recent = sum(epoch_losses[-50:]) / len(epoch_losses[-50:])
                print(
                    f"[Epoch {epoch}/{args.epochs}] step {step_idx}/{len(indices)} "
                    f"| loss={avg_recent:.4f} | lr={scheduler.get_last_lr()[0]:.2e}"
                )

        mean_epoch_loss = sum(epoch_losses) / len(epoch_losses)
        history.append(
            {
                "epoch": epoch,
                "mean_loss": round(mean_epoch_loss, 4),
                "optim_steps": global_optim_step,
            }
        )
        print(f"[Epoch {epoch} Complete] mean_loss={mean_epoch_loss:.4f}")

    train_elapsed = time.perf_counter() - train_start
    torch.mps.synchronize()
    print(f"[Train Done] Finished in {train_elapsed:.1f}s")

    # Save LoRA adapter checkpoint
    args.lora_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.lora_dir))
    processor.save_pretrained(str(args.lora_dir))
    print(f"[Save] Saved LoRA adapter to: {args.lora_dir}")

    # Merge LoRA weights into base model for standalone offline deployment
    print("[Merge] Merging LoRA adapter into base weights...")
    model.eval()
    merged_model = model.merge_and_unload()
    merged_model = merged_model.to(dtype=torch.float16)
    merged_model.config.use_cache = True

    args.merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(args.merged_dir), safe_serialization=True)
    processor.save_pretrained(str(args.merged_dir))
    print(f"[Save] Saved merged offline model to: {args.merged_dir}")

    del model, base_model, merged_model
    torch.mps.empty_cache()

    sanity_output = verify_merged_model(args.merged_dir, records[0])

    DEFAULT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_payload = {
        "base_model_dir": str(args.base_model_dir),
        "train_examples": len(records),
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_seconds": round(train_elapsed, 2),
        "history": history,
        "sanity_sample_mode": records[0]["mode"],
        "sanity_sample_target": records[0]["target"],
        "sanity_sample_prediction": sanity_output,
    }
    DEFAULT_LOG_PATH.write_text(json.dumps(log_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Log] Saved training log to: {DEFAULT_LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
