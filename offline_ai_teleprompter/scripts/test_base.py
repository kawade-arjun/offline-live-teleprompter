"""Phase 1: Offline MPS inference and latency verification for SmolVLM2."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PRIMARY_MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
FALLBACK_MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
LATENCY_THRESHOLD_SEC = 2.0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_BASE_DIR = PROJECT_ROOT / "models" / "base"
OUTPUT_DIR = PROJECT_ROOT / "output"

VLOGGER_PROMPT = (
    "Describe what is happening in this image as one natural, spoken-style vlogger "
    "talking point (12 to 20 words) spoken directly to the camera. Output only the spoken line."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1: Verify offline SmolVLM2 inference and MPS latency."
    )
    parser.add_argument(
        "--model-id",
        default=PRIMARY_MODEL_ID,
        help=f"HuggingFace model ID to test (default: {PRIMARY_MODEL_ID}).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download and cache the model into models/base/ before running offline verification.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to an input test image.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Capture one live frame from the default macOS webcam for testing.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of timed inference runs after warm-up (default: 3).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=32,
        help="Maximum generated tokens per inference (default: 32).",
    )
    parser.add_argument(
        "--image-splitting",
        action="store_true",
        help="Enable multi-crop image splitting (slower: 17 crops instead of 1 single frame).",
    )
    parser.add_argument(
        "--latency-threshold",
        type=float,
        default=LATENCY_THRESHOLD_SEC,
        help=f"Target max latency in seconds (default: {LATENCY_THRESHOLD_SEC}).",
    )
    return parser.parse_args()


def ensure_local_model(model_id: str, local_dir: Path, allow_download: bool) -> None:
    """Download model and processor to local_dir if requested and missing."""
    has_weights = local_dir.exists() and any(local_dir.glob("*.safetensors"))
    has_config = (local_dir / "config.json").exists()
    if has_weights and has_config:
        print(f"[Cache] Found locally cached model at: {local_dir}")
        return

    if not allow_download:
        raise FileNotFoundError(
            f"Local model not found at {local_dir}. "
            "Run once with --download to cache weights locally for offline execution."
        )

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Download] Fetching {model_id} to {local_dir} ...")
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        _attn_implementation="eager",
    )
    processor.save_pretrained(local_dir)
    model.save_pretrained(local_dir)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    print(f"[Download] Saved locally in {time.perf_counter() - t0:.2f}s")


def create_synthetic_scene(save_path: Path) -> Image.Image:
    """Create a realistic 512x512 test frame (coffee desk scene) using OpenCV."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.full((512, 512, 3), (228, 222, 214), dtype=np.uint8)

    # Wooden desk surface
    cv2.rectangle(canvas, (0, 310), (512, 512), (96, 132, 168), -1)
    # Window / sunlit background
    cv2.rectangle(canvas, (30, 30), (310, 260), (242, 232, 200), -1)
    cv2.rectangle(canvas, (30, 30), (310, 260), (120, 110, 100), 4)
    cv2.line(canvas, (170, 30), (170, 260), (120, 110, 100), 3)
    # Laptop silhouette on desk
    cv2.rectangle(canvas, (70, 200), (260, 330), (55, 58, 64), -1)
    cv2.rectangle(canvas, (82, 212), (248, 318), (195, 215, 230), -1)
    cv2.fillPoly(
        canvas,
        [np.array([[70, 330], [260, 330], [285, 368], [45, 368]], dtype=np.int32)],
        (80, 84, 92),
    )
    # Coffee mug on right
    cv2.rectangle(canvas, (345, 290), (425, 375), (245, 245, 245), -1)
    cv2.ellipse(canvas, (385, 290), (40, 10), 0, 0, 360, (70, 50, 38), -1)
    cv2.ellipse(canvas, (430, 332), (16, 22), 0, -90, 90, (245, 245, 245), 6)

    cv2.imwrite(str(save_path), canvas)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def load_test_image(image_path: Path | None, use_webcam: bool) -> tuple[Image.Image, str]:
    """Load test image from disk, webcam, or generate a synthetic fallback scene."""
    if image_path is not None:
        if not image_path.exists():
            raise FileNotFoundError(f"Test image not found: {image_path}")
        img = Image.open(image_path).convert("RGB").resize((512, 512))
        return img, f"file:{image_path}"

    if use_webcam:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open macOS webcam (index 0).")
        try:
            for _ in range(5):
                cap.read()
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None:
            raise RuntimeError("Failed to capture a frame from webcam.")
        save_path = OUTPUT_DIR / "phase1_webcam_frame.jpg"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        resized = cv2.resize(frame, (512, 512))
        cv2.imwrite(str(save_path), resized)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb), f"webcam:{save_path}"

    fallback_path = OUTPUT_DIR / "phase1_test_scene.jpg"
    return create_synthetic_scene(fallback_path), f"synthetic:{fallback_path}"


def load_offline_model(
    local_dir: Path, image_splitting: bool = False
) -> tuple[AutoProcessor, AutoModelForImageTextToText]:
    """Strictly load processor and model offline on Apple Silicon MPS."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(str(local_dir), local_files_only=True)
    if hasattr(processor, "image_processor") and hasattr(
        processor.image_processor, "do_image_splitting"
    ):
        processor.image_processor.do_image_splitting = image_splitting
    model = AutoModelForImageTextToText.from_pretrained(
        str(local_dir),
        local_files_only=True,
        torch_dtype=torch.float16,
        _attn_implementation="eager",
    )
    model = model.to("mps")
    model.eval()
    torch.mps.synchronize()
    print(
        f"[Offline Load] Loaded on MPS (fp16, eager, image_splitting={image_splitting}) "
        f"in {time.perf_counter() - t0:.2f}s"
    )
    return processor, model


def run_single_inference(
    processor: AutoProcessor,
    model: AutoModelForImageTextToText,
    image: Image.Image,
    max_new_tokens: int,
) -> tuple[str, float]:
    """Run one timed MPS inference pass and return (generated_text, latency_sec)."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": VLOGGER_PROMPT},
            ],
        }
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[prompt], images=[image], return_tensors="pt")
    inputs = {
        k: (v.to("mps", dtype=torch.float16) if torch.is_floating_point(v) else v.to("mps"))
        for k, v in inputs.items()
    }

    input_len = inputs["input_ids"].shape[1]

    torch.mps.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    torch.mps.synchronize()
    elapsed = time.perf_counter() - start

    output_ids = generated_ids[:, input_len:]
    text = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    return text, elapsed


def main() -> int:
    args = parse_args()

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "PyTorch MPS backend is NOT available. "
            "Ensure you are running on Apple Silicon macOS outside restricted GPU sandboxes."
        )

    model_name = args.model_id.split("/")[-1]
    local_dir = MODELS_BASE_DIR / model_name

    print("=== Phase 1: Offline MPS Inference & Latency Verification ===")
    print(f"Model ID      : {args.model_id}")
    print(f"Local Cache   : {local_dir}")
    print(f"PyTorch       : {torch.__version__} (MPS available: {torch.backends.mps.is_available()})")

    ensure_local_model(args.model_id, local_dir, allow_download=args.download)
    image, image_source = load_test_image(args.image, args.webcam)
    print(f"Test Image    : {image_source} ({image.size[0]}x{image.size[1]})")

    processor, model = load_offline_model(local_dir, image_splitting=args.image_splitting)

    print("[Warm-up] Running 1 warm-up pass for MPS shader compilation...")
    warmup_text, warmup_sec = run_single_inference(processor, model, image, args.max_new_tokens)
    print(f"[Warm-up] Done in {warmup_sec:.3f}s | Output: {warmup_text!r}")

    latencies: list[float] = []
    last_text = warmup_text
    for idx in range(1, args.runs + 1):
        text, latency = run_single_inference(processor, model, image, args.max_new_tokens)
        latencies.append(latency)
        last_text = text
        word_count = len(text.split())
        print(f"[Run {idx}/{args.runs}] {latency:.3f}s ({word_count} words) -> {text!r}")

    avg_sec = statistics.mean(latencies)
    min_sec = min(latencies)
    max_sec = max(latencies)
    mps_alloc_mb = torch.mps.current_allocated_memory() / (1024 * 1024)

    print("\n--- Summary ---")
    print(f"Mean Latency  : {avg_sec:.3f}s (min={min_sec:.3f}s, max={max_sec:.3f}s)")
    print(f"MPS Memory    : {mps_alloc_mb:.1f} MB allocated")
    print(f"Sample Line   : {last_text} ({len(last_text.split())} words)")

    if avg_sec > args.latency_threshold:
        print(
            f"[WARN] Mean latency {avg_sec:.3f}s exceeds {args.latency_threshold:.2f}s target. "
            f"Consider testing lightweight fallback: {FALLBACK_MODEL_ID}"
        )
        return 2

    print(
        f"[PASS] Offline MPS inference verified under {args.latency_threshold:.2f}s "
        f"({avg_sec:.3f}s avg)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
