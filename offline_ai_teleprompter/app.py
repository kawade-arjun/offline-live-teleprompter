"""Phase 3: Dual-thread 100% offline AI vision-powered live teleprompter for macOS."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
from collections import deque
import queue
import random
import textwrap
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "merged"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"

MODES: tuple[str, ...] = ("casual", "reporter", "tech", "story")

MODE_BASE_PROMPTS: dict[str, str] = {
    "casual": "Mode: casual vlog. Look at the scene and say one natural, conversational line (12 to 18 words) to the camera.",
    "reporter": "Mode: street reporter. Look at the scene and give one crisp, observational on-the-ground update (12 to 18 words).",
    "tech": "Mode: tech creator. Look at the scene and share one clear, engaging studio or gear talking point (12 to 18 words).",
    "story": "Mode: storyteller. Look at the scene and speak one vivid, atmospheric line (12 to 18 words) capturing the moment.",
}

DIVERSE_ANGLES: tuple[str, ...] = (
    "Focus on the overall mood, lighting, or setting right in front of you.",
    "Open with an engaging question or direct hook for viewers watching.",
    "Spotlight one specific visual detail or object in the scene.",
    "Share an upbeat transition about what is happening next.",
    "Give a fresh, spontaneous personal reaction to what you see.",
)


@dataclass
class TeleprompterState:
    """Thread-safe shared state between the OpenCV UI thread and VLM worker."""

    mode: str = "casual"
    lines: list[str] = field(default_factory=list)  # Rolling buffer of up to 2 lines (older top, newer bottom)
    placeholder: str = "Loading offline AI teleprompter on Apple Silicon MPS..."
    status: str = "LOADING"
    latency_sec: float = 0.0
    word_count: int = 0
    paused: bool = False
    model_ready: bool = False
    error: str | None = None


def prepare_vlm_image(bgr_frame: np.ndarray, size: int = 512) -> Image.Image:
    """Center-crop BGR camera frame to square and convert to RGB PIL Image."""
    h, w = bgr_frame.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    square = bgr_frame[y0 : y0 + side, x0 : x0 + side]
    interp = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    resized = cv2.resize(square, (size, size), interpolation=interp)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _jaccard_similarity(a: str, b: str) -> float:
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def _first_word(text: str) -> str:
    parts = text.strip().lower().split()
    return parts[0].strip(".,!?:;\"'") if parts else ""


class VLMInferenceWorker(threading.Thread):
    """Background worker running offline SmolVLM2 inference on Apple Silicon MPS."""

    def __init__(
        self,
        model_dir: Path,
        state: TeleprompterState,
        state_lock: threading.Lock,
        refresh_interval: float = 3.0,
        max_new_tokens: int = 30,
    ) -> None:
        super().__init__(daemon=True, name="VLMInferenceWorker")
        self.model_dir = model_dir
        self.state = state
        self.state_lock = state_lock
        self.refresh_interval = refresh_interval
        self.max_new_tokens = max_new_tokens

        self._stop_event = threading.Event()
        self._trigger_event = threading.Event()
        self._frame_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._angle_index = 0
        self._recent_lines: deque[str] = deque(maxlen=4)

        self.processor: AutoProcessor | None = None
        self.model: AutoModelForImageTextToText | None = None

    def submit_frame(self, bgr_frame: np.ndarray) -> None:
        """Keep only the most recent frame copy without blocking the capture loop."""
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait(bgr_frame.copy())
        except queue.Full:
            pass

    def trigger_now(self) -> None:
        self._trigger_event.set()

    def stop(self) -> None:
        self._stop_event.set()
        self._trigger_event.set()

    def _load_model_offline(self) -> None:
        if not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch MPS backend is not available.")
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Merged model directory not found: {self.model_dir}")

        processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        if hasattr(processor, "image_processor") and hasattr(
            processor.image_processor, "do_image_splitting"
        ):
            processor.image_processor.do_image_splitting = False

        model = AutoModelForImageTextToText.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            torch_dtype=torch.float16,
            _attn_implementation="eager",
        ).to("mps")
        model.eval()
        torch.mps.synchronize()

        self.processor = processor
        self.model = model

    def _build_diverse_prompt(self, mode: str) -> str:
        angle = DIVERSE_ANGLES[self._angle_index % len(DIVERSE_ANGLES)]
        self._angle_index += 1
        prompt = f"{MODE_BASE_PROMPTS[mode]} {angle}"
        recent_openers = [
            " ".join(line.split()[:2]) for line in self._recent_lines if line.split()
        ]
        if recent_openers:
            prompt += f" Vary your opening words and avoid starting with: {', '.join(recent_openers[-2:])}."
        return prompt

    def _generate_once(self, inputs: dict[str, torch.Tensor], temperature: float) -> tuple[str, float]:
        assert self.processor is not None and self.model is not None
        in_len = inputs["input_ids"].shape[1]

        torch.mps.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                top_k=40,
                repetition_penalty=1.18,
                no_repeat_ngram_size=3,
            )
        torch.mps.synchronize()
        elapsed = time.perf_counter() - t0

        text = self.processor.batch_decode(
            generated_ids[:, in_len:], skip_special_tokens=True
        )[0].strip()
        return text, elapsed

    def _infer(self, bgr_frame: np.ndarray, mode: str) -> tuple[str, float]:
        assert self.processor is not None and self.model is not None
        pil_img = prepare_vlm_image(bgr_frame, size=512)

        best_text = ""
        total_elapsed = 0.0
        for attempt in range(2):
            prompt_text = self._build_diverse_prompt(mode)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(text=[prompt], images=[pil_img], return_tensors="pt")
            inputs = {
                k: (
                    v.to("mps", dtype=torch.float16)
                    if torch.is_floating_point(v)
                    else v.to("mps")
                )
                for k, v in inputs.items()
            }

            temp = 0.82 if attempt == 0 else 0.95
            text, elapsed = self._generate_once(inputs, temperature=temp)
            total_elapsed += elapsed
            best_text = text

            last_line = self._recent_lines[-1] if self._recent_lines else ""
            same_opener = bool(last_line) and (_first_word(text) == _first_word(last_line))
            too_similar = any(_jaccard_similarity(text, prev) > 0.65 for prev in self._recent_lines)
            if text and not same_opener and not too_similar:
                break

        if best_text:
            self._recent_lines.append(best_text)
        return best_text, total_elapsed

    def run(self) -> None:
        try:
            self._load_model_offline()
            with self.state_lock:
                self.state.model_ready = True
                self.state.status = "READY"
                self.state.placeholder = "Camera live. Generating your first talking point..."
        except Exception as exc:
            with self.state_lock:
                self.state.error = str(exc)
                self.state.status = "ERROR"
                self.state.placeholder = f"Model load failed: {exc}"
            return

        last_infer_time = 0.0
        while not self._stop_event.is_set():
            with self.state_lock:
                paused = self.state.paused

            if paused:
                self._trigger_event.wait(timeout=0.15)
                self._trigger_event.clear()
                continue

            now = time.perf_counter()
            forced = self._trigger_event.is_set()
            due = (now - last_infer_time) >= self.refresh_interval

            if not (forced or due):
                wait_s = min(0.15, max(0.02, self.refresh_interval - (now - last_infer_time)))
                self._trigger_event.wait(timeout=wait_s)
                continue

            self._trigger_event.clear()
            try:
                frame = self._frame_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            with self.state_lock:
                self.state.status = "THINKING"
                mode = self.state.mode

            try:
                line, latency = self._infer(frame, mode)
                last_infer_time = time.perf_counter()
                with self.state_lock:
                    if line:
                        # Keep only the last 2 generated lines: older on top, newest below
                        self.state.lines = (self.state.lines + [line])[-2:]
                        self.state.word_count = len(line.split())
                    self.state.latency_sec = latency
                    self.state.status = "PAUSED" if self.state.paused else "LIVE"
            except Exception as exc:
                with self.state_lock:
                    self.state.status = "ERROR"
                    self.state.error = str(exc)


def draw_teleprompter_hud(
    raw_frame: np.ndarray,
    state: TeleprompterState,
    recording: bool,
    rec_elapsed_sec: float,
) -> np.ndarray:
    """Render rolling 2-line teleprompter HUD strictly on a copy of raw_frame."""
    hud = raw_frame.copy()
    h, w = hud.shape[:2]

    margin_x = max(18, int(w * 0.05))
    box_w = w - 2 * margin_x
    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = max(0.50, min(0.88, w / 1200.0))
    thickness = 2 if w >= 720 else 1
    approx_chars_per_line = max(28, int((box_w - 36) / (17.5 * font_scale)))

    # Prepare slots: up to 2 entries (older on top, newer below)
    if state.lines:
        entries = [
            (idx == len(state.lines) - 1, textwrap.wrap(txt, width=approx_chars_per_line)[:3] or [""])
            for idx, txt in enumerate(state.lines)
        ]
    else:
        entries = [(True, textwrap.wrap(state.placeholder, width=approx_chars_per_line)[:3] or [""])]

    line_height = int(32 * font_scale) + 7
    header_height = 34
    entry_gap = 10 if len(entries) == 2 else 0
    total_text_rows = sum(len(wrapped) for _, wrapped in entries)
    pad_y = 14
    box_h = header_height + total_text_rows * line_height + entry_gap + pad_y
    top_y = 14

    overlay = hud.copy()
    cv2.rectangle(
        overlay,
        (margin_x, top_y),
        (w - margin_x, min(h - 44, top_y + box_h)),
        (16, 18, 24),
        -1,
    )
    cv2.addWeighted(overlay, 0.74, hud, 0.26, 0, hud)
    cv2.rectangle(
        hud,
        (margin_x, top_y),
        (w - margin_x, min(h - 44, top_y + box_h)),
        (90, 185, 255) if not state.paused else (150, 150, 160),
        1,
    )

    # Header status row
    cv2.putText(
        hud,
        f"MODE: {state.mode.upper()}",
        (margin_x + 12, top_y + 23),
        font,
        0.52,
        (110, 215, 255),
        1,
        cv2.LINE_AA,
    )

    if recording:
        mins, secs = divmod(int(rec_elapsed_sec), 60)
        rec_color = (70, 80, 255)
        cv2.circle(hud, (w // 2 - 48, top_y + 17), 6, rec_color, -1)
        cv2.putText(
            hud,
            f"REC {mins:02d}:{secs:02d}",
            (w // 2 - 34, top_y + 23),
            font,
            0.52,
            rec_color,
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            hud, "STANDBY", (w // 2 - 36, top_y + 23), font, 0.50, (170, 175, 185), 1, cv2.LINE_AA
        )

    ai_badge = (
        f"{state.status} | {state.latency_sec:.2f}s ({state.word_count}w)"
        if state.latency_sec > 0
        else state.status
    )
    (bw, _), _ = cv2.getTextSize(ai_badge, font, 0.48, 1)
    cv2.putText(
        hud,
        ai_badge,
        (w - margin_x - bw - 12, top_y + 23),
        font,
        0.48,
        (165, 240, 170) if state.model_ready else (240, 200, 110),
        1,
        cv2.LINE_AA,
    )

    # Render rolling 2-line teleprompter text (older top, newer below)
    text_y = top_y + header_height + int(20 * font_scale)
    for e_idx, (is_newest, wrapped_lines) in enumerate(entries):
        if e_idx > 0:
            divider_y = text_y - int(18 * font_scale)
            cv2.line(
                hud,
                (margin_x + 14, divider_y),
                (w - margin_x - 14, divider_y),
                (75, 85, 100),
                1,
            )
            text_y += 6

        text_color = (252, 254, 255) if is_newest else (175, 184, 198)
        cur_thickness = thickness if is_newest else 1
        badge_color = (110, 215, 255) if is_newest else (120, 130, 145)

        if state.lines:
            marker_y_top = text_y - int(15 * font_scale)
            marker_y_bot = text_y + (len(wrapped_lines) - 1) * line_height + 4
            cv2.rectangle(
                hud,
                (margin_x + 10, marker_y_top),
                (margin_x + 14, marker_y_bot),
                badge_color,
                -1,
            )

        for line in wrapped_lines:
            (tw, _), _ = cv2.getTextSize(line, font, font_scale, cur_thickness)
            tx = max(margin_x + 22, (w - tw) // 2)
            cv2.putText(
                hud,
                line,
                (tx, text_y),
                font,
                font_scale,
                text_color,
                cur_thickness,
                cv2.LINE_AA,
            )
            text_y += line_height

    # Bottom controls legend bar
    footer = "[R] Record  [M] Mode  [Space] Refresh  [P] Pause AI  [Q] Quit"
    overlay_bot = hud.copy()
    cv2.rectangle(overlay_bot, (0, h - 32), (w, h), (14, 16, 20), -1)
    cv2.addWeighted(overlay_bot, 0.68, hud, 0.32, 0, hud)
    (fw, _), _ = cv2.getTextSize(footer, font, 0.46, 1)
    cv2.putText(
        hud,
        footer,
        (max(12, (w - fw) // 2), h - 10),
        font,
        0.46,
        (210, 215, 225),
        1,
        cv2.LINE_AA,
    )
    return hud


def create_clean_writer(
    output_dir: Path, width: int, height: int, fps: float, fixed_name: str | None = None
) -> tuple[cv2.VideoWriter, Path]:
    """Open a clean MP4 VideoWriter for raw camera frames (no HUD text)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = fixed_name or f"vlog_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    out_path = output_dir / filename
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter at {out_path}")
    return writer, out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3: Dual-thread offline OpenCV AI teleprompter."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Merged offline model directory (default: {DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for clean .mp4 recordings (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="macOS camera index (default: 0).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional video file to simulate a live camera stream.",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="casual",
        help="Initial vlogger mode (default: casual).",
    )
    parser.add_argument(
        "--refresh-interval",
        type=float,
        default=3.0,
        help="Seconds between automatic VLM refreshes (default: 3.0).",
    )
    parser.add_argument(
        "--auto-record",
        action="store_true",
        help="Start recording clean .mp4 immediately on launch.",
    )
    parser.add_argument(
        "--headless-test",
        action="store_true",
        help="Run without opening a GUI window (for automated verification).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional max frame count before exiting cleanly (0 = unlimited).",
    )
    parser.add_argument(
        "--record-name",
        type=str,
        default=None,
        help="Optional fixed filename for the recorded clean .mp4.",
    )
    parser.add_argument(
        "--save-hud-preview",
        type=Path,
        default=None,
        help="Optional path to save HUD preview snapshot once 2 lines are visible.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(int(time.time()))

    source: int | str = str(args.video) if args.video is not None else args.camera_index
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    if args.video is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(src_fps) if src_fps and 5.0 <= src_fps <= 60.0 else 30.0

    state = TeleprompterState(mode=args.mode)
    state_lock = threading.Lock()
    worker = VLMInferenceWorker(
        model_dir=args.model_dir,
        state=state,
        state_lock=state_lock,
        refresh_interval=args.refresh_interval,
    )
    worker.start()

    window_name = "Offline AI Teleprompter (Live Preview Only)"
    if not args.headless_test:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    writer: cv2.VideoWriter | None = None
    recording_path: Path | None = None
    rec_started_at = 0.0

    if args.auto_record:
        writer, recording_path = create_clean_writer(
            args.output_dir, width, height, fps, fixed_name=args.record_name
        )
        rec_started_at = time.perf_counter()
        print(f"[Record] Recording CLEAN feed -> {recording_path}")

    frame_count = 0
    saved_hud_snapshot = False
    mode_idx = MODES.index(args.mode)

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                if args.video is not None and args.max_frames > 0 and frame_count < args.max_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            frame_count += 1

            # 1) Write CLEAN raw camera frame (zero HUD text burned in)
            if writer is not None:
                writer.write(raw_frame)

            # 2) Submit latest frame copy to async VLM worker
            worker.submit_frame(raw_frame)

            # 3) Render HUD strictly on a copy for display preview
            with state_lock:
                snapshot = TeleprompterState(
                    mode=state.mode,
                    lines=list(state.lines),
                    placeholder=state.placeholder,
                    status=state.status,
                    latency_sec=state.latency_sec,
                    word_count=state.word_count,
                    paused=state.paused,
                    model_ready=state.model_ready,
                    error=state.error,
                )

            rec_elapsed = (time.perf_counter() - rec_started_at) if writer is not None else 0.0
            display_frame = draw_teleprompter_hud(
                raw_frame, snapshot, recording=(writer is not None), rec_elapsed_sec=rec_elapsed
            )

            if (
                args.save_hud_preview is not None
                and len(snapshot.lines) >= 2
                and not saved_hud_snapshot
            ):
                args.save_hud_preview.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.save_hud_preview), display_frame)
                saved_hud_snapshot = True

            if not args.headless_test:
                cv2.imshow(window_name, display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("r"):
                    if writer is None:
                        writer, recording_path = create_clean_writer(
                            args.output_dir, width, height, fps, fixed_name=args.record_name
                        )
                        rec_started_at = time.perf_counter()
                        print(f"[Record] Started CLEAN feed -> {recording_path}")
                    else:
                        writer.release()
                        writer = None
                        print(f"[Record] Saved CLEAN feed -> {recording_path}")
                elif key == ord("m"):
                    mode_idx = (mode_idx + 1) % len(MODES)
                    with state_lock:
                        state.mode = MODES[mode_idx]
                    worker.trigger_now()
                elif key == ord(" "):
                    worker.trigger_now()
                elif key == ord("p"):
                    with state_lock:
                        state.paused = not state.paused
                        state.status = "PAUSED" if state.paused else "LIVE"
            else:
                time.sleep(1.0 / fps)

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        worker.stop()
        worker.join(timeout=5.0)
        if writer is not None:
            writer.release()
            print(f"[Record] Saved CLEAN feed -> {recording_path}")
        cap.release()
        if not args.headless_test:
            cv2.destroyAllWindows()

    with state_lock:
        print(
            f"[Summary] Processed {frame_count} frames | Last mode={state.mode} "
            f"| Last latency={state.latency_sec:.3f}s | Visible lines ({len(state.lines)}):"
        )
        for idx, txt in enumerate(state.lines, start=1):
            print(f"  [{idx}] {txt}")
        if state.error:
            print(f"[ERROR] Worker reported: {state.error}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
