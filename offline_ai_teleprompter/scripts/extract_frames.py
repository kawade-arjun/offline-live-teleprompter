"""Phase 2: Video-to-frame extractor (1 frame / 2s, 512x512) and dataset builder."""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
FRAMES_DIR = DATASET_DIR / "frames"
TRAIN_JSONL = DATASET_DIR / "train.jsonl"
TEST_JSONL = DATASET_DIR / "test.jsonl"
DEMO_VIDEOS_DIR = DATASET_DIR / "demo_videos"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}

MODE_PROMPTS = {
    "casual": (
        "Mode: casual vlog. Look at the scene and write one natural, conversational "
        "talking point (12 to 20 words) to say to the camera."
    ),
    "reporter": (
        "Mode: street reporter. Look at the scene and write one crisp, observational "
        "on-the-ground update (12 to 20 words) for viewers."
    ),
    "tech": (
        "Mode: tech creator. Look at the scene and write one clear, engaging studio or "
        "gear talking point (12 to 20 words) for viewers."
    ),
    "story": (
        "Mode: storyteller. Look at the scene and write one vivid, atmospheric spoken "
        "line (12 to 20 words) capturing the moment."
    ),
}


@dataclass(frozen=True)
class ScenarioSpec:
    slug: str
    split: str  # "train" or "test"
    mode: str
    theme: str
    scripts: tuple[str, ...]


# Diverse scenarios across train (150 frames) and held-out test (50 frames)
SCENARIOS: list[ScenarioSpec] = [
    ScenarioSpec(
        slug="rainy_crosswalk_train",
        split="train",
        mode="reporter",
        theme="rainy_street",
        scripts=(
            "Traffic is slowing down across this wet downtown crosswalk as steady rain keeps rolling through the neighborhood.",
            "Headlights are reflecting off the soaked pavement right now while pedestrians hurry across the busy street.",
            "Notice how slick the crosswalk lines look in this downpour, so drivers are taking turns very carefully.",
        ),
    ),
    ScenarioSpec(
        slug="cone_roadwork_train",
        split="train",
        mode="reporter",
        theme="roadwork",
        scripts=(
            "Crews have lined the right lane with bright orange cones, funneling afternoon traffic into one narrow path.",
            "Expect a short delay near this corner because orange barriers are blocking off the freshly marked curb.",
            "Workers set up fresh safety cones along the sidewalk edge while cars merge slowly past the zone.",
        ),
    ),
    ScenarioSpec(
        slug="morning_coffee_desk_train",
        split="train",
        mode="casual",
        theme="coffee_desk",
        scripts=(
            "Good morning guys, I just poured a fresh mug of coffee and opened my laptop to start editing.",
            "Nothing beats sitting by the sunny window with hot coffee before diving into today's busy filming schedule.",
            "Quick morning check-in from my desk setup with warm sunlight coming through and coffee keeping me focused.",
        ),
    ),
    ScenarioSpec(
        slug="studio_mic_desk_train",
        split="train",
        mode="tech",
        theme="tech_studio",
        scripts=(
            "Here is my compact creator desk with the main display, mechanical keyboard, and condenser mic ready to roll.",
            "I switched to this clean monitor and desk light arrangement so framing stays sharp throughout long shoots.",
            "Testing the studio audio chain right here at the workstation before we record today's full gear breakdown.",
        ),
    ),
    ScenarioSpec(
        slug="golden_hour_park_train",
        split="train",
        mode="story",
        theme="sunset_park",
        scripts=(
            "The late afternoon sun is slipping behind the trees, painting this quiet park trail in warm gold.",
            "Walking down this shaded path as sunset hits the water feels like hitting pause on the whole city.",
            "Look at how the golden light catches the treetops right above the calm bench by the river.",
        ),
    ),
    ScenarioSpec(
        slug="kitchen_prep_train",
        split="train",
        mode="casual",
        theme="kitchen",
        scripts=(
            "We are back in the kitchen tonight with fresh chopped veggies prepped on the board for dinner.",
            "Everything is laid out on the counter right now, so let's get this quick weeknight meal sizzling.",
            "Just finished slicing bright peppers and herbs on the wooden board before firing up the hot pan.",
        ),
    ),
    ScenarioSpec(
        slug="night_neon_street_train",
        split="train",
        mode="story",
        theme="night_neon",
        scripts=(
            "Once the sun drops, glowing storefront signs turn this quiet city block into a cinematic neon corridor.",
            "Walking past warm cafe windows and glowing signs tonight shows a completely different side of downtown life.",
            "The streetlamps and bright shopfronts light up the evening air as the neighborhood winds down for tonight.",
        ),
    ),
    ScenarioSpec(
        slug="unboxing_gear_train",
        split="train",
        mode="tech",
        theme="unboxing",
        scripts=(
            "Just cracked open the shipping box on the studio table to see what accessories came inside today.",
            "Let's pull this new camera kit out of the box and check the build quality up close.",
            "Unboxing day on the desk right now, and the packaging around this new lens looks super clean.",
        ),
    ),
    ScenarioSpec(
        slug="bike_lane_commute_train",
        split="train",
        mode="casual",
        theme="bike_path",
        scripts=(
            "Cruising past the green bike lane this afternoon, and the breeze off the trees feels really refreshing.",
            "The dedicated path alongside the park is wide open today, making this afternoon ride super smooth.",
            "Taking a quick breather near the bike lane markers while watching commuters roll past in the sun.",
        ),
    ),
    ScenarioSpec(
        slug="transit_platform_train",
        split="train",
        mode="reporter",
        theme="transit",
        scripts=(
            "Standing along the yellow safety line at the station while evening commuters wait for the next train.",
            "The platform board shows steady arrivals right now, and crowds are moving smoothly toward the main exit.",
            "Evening rush is picking up under the station lights as another commuter train glides along the tracks.",
        ),
    ),
    # Held-out test scenarios (50 frames total across 5 distinct test scenarios)
    ScenarioSpec(
        slug="rainy_intersection_test",
        split="test",
        mode="reporter",
        theme="rainy_street",
        scripts=(
            "Heavy rain is pooling near this corner crosswalk, forcing evening drivers to brake early before the light.",
            "Wet pavement and glowing streetlights are slowing traffic right through this busy downtown intersection tonight.",
        ),
    ),
    ScenarioSpec(
        slug="cafe_laptop_test",
        split="test",
        mode="casual",
        theme="coffee_desk",
        scripts=(
            "Grabbed a quiet corner table with my laptop and fresh coffee to plan out next week's vlog.",
            "Warm light from the window and a fresh cup beside the keyboard make this spot perfect today.",
        ),
    ),
    ScenarioSpec(
        slug="sunset_river_test",
        split="test",
        mode="story",
        theme="sunset_park",
        scripts=(
            "Soft orange light is fading across the quiet water while the park settles down for the evening.",
            "Standing by the riverbank at dusk always brings out the richest colors across the sky and trees.",
        ),
    ),
    ScenarioSpec(
        slug="studio_monitor_test",
        split="test",
        mode="tech",
        theme="tech_studio",
        scripts=(
            "Everything on the editing desk is dialed in with balanced key lighting and clean audio levels today.",
            "Quick look at the studio workstation setup before we kick off today's live camera performance test.",
        ),
    ),
    ScenarioSpec(
        slug="workzone_cones_test",
        split="test",
        mode="reporter",
        theme="roadwork",
        scripts=(
            "Bright orange cones mark an active lane closure ahead, so traffic is merging down to single file.",
            "Safety barriers line the curb right here while road crews finish repairs along the main avenue.",
        ),
    ),
]


def center_crop_and_resize(frame: np.ndarray, size: int = 512) -> np.ndarray:
    """Center-crop BGR frame to square and resize cleanly to size x size."""
    h, w = frame.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    square = frame[y0 : y0 + side, x0 : x0 + side]
    interp = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    return cv2.resize(square, (size, size), interpolation=interp)


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    interval_sec: float = 2.0,
    size: int = 512,
) -> list[Path]:
    """Extract 1 frame every interval_sec seconds as size x size JPEGs."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    step_frames = max(1, int(round(fps * interval_sec)))
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    frame_idx = 0
    saved_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame_idx % step_frames == 0:
                processed = center_crop_and_resize(frame, size=size)
                out_path = output_dir / f"{video_path.stem}_f{saved_idx:04d}.jpg"
                cv2.imwrite(str(out_path), processed, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved_paths.append(out_path)
                saved_idx += 1
            frame_idx += 1
    finally:
        cap.release()
    return saved_paths


def _render_theme_frame(theme: str, t_norm: float, variant: int, size: int = 512) -> np.ndarray:
    """Render a visually distinct synthetic 512x512 scene frame with subtle motion."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    shift_x = int(math.sin(t_norm * math.pi * 2 + variant) * 14)
    shift_y = int(math.cos(t_norm * math.pi * 2 + variant) * 6)

    if theme == "rainy_street":
        img[:, :] = (64, 58, 52)
        cv2.rectangle(img, (0, 290), (size, size), (42, 42, 46), -1)
        for i in range(5):
            x = 55 + i * 95 + (shift_x // 2)
            cv2.rectangle(img, (x, 340), (x + 48, 465), (220, 225, 230), -1)
        cv2.circle(img, (120 + shift_x, 270), 18, (180, 230, 255), -1)
        cv2.circle(img, (380 - shift_x, 265), 18, (90, 120, 255), -1)
        rng = np.random.default_rng(100 + int(t_norm * 100) + variant)
        for _ in range(70):
            rx = int(rng.integers(0, size))
            ry = int(rng.integers(0, size - 20))
            cv2.line(img, (rx, ry), (rx - 4, ry + 16), (170, 185, 200), 1)
    elif theme == "roadwork":
        img[:, :] = (185, 195, 205)
        cv2.rectangle(img, (0, 270), (size, size), (78, 82, 88), -1)
        for i in range(4):
            cx = 90 + i * 105 + shift_x
            cy = 345 + (i % 2) * 28
            pts = np.array([[cx, cy - 55], [cx - 24, cy + 20], [cx + 24, cy + 20]], np.int32)
            cv2.fillPoly(img, [pts], (35, 120, 250))
            cv2.rectangle(img, (cx - 12, cy - 22), (cx + 12, cy - 8), (245, 245, 245), -1)
        cv2.rectangle(img, (60, 220), (452, 248), (40, 145, 255), -1)
    elif theme == "coffee_desk":
        img[:, :] = (218, 212, 202)
        cv2.rectangle(img, (0, 305), (size, size), (94, 130, 166), -1)
        cv2.rectangle(img, (28, 28), (295, 255), (245, 234, 198), -1)
        cv2.rectangle(img, (28, 28), (295, 255), (125, 115, 105), 4)
        cv2.rectangle(img, (72 + shift_x // 2, 198), (255 + shift_x // 2, 326), (52, 56, 62), -1)
        cv2.rectangle(img, (84 + shift_x // 2, 210), (243 + shift_x // 2, 314), (195, 218, 235), -1)
        cv2.rectangle(img, (345, 288 + shift_y // 2), (425, 372 + shift_y // 2), (245, 245, 245), -1)
        cv2.ellipse(img, (385, 288 + shift_y // 2), (40, 10), 0, 0, 360, (68, 46, 32), -1)
    elif theme == "tech_studio":
        img[:, :] = (34, 36, 44)
        cv2.rectangle(img, (0, 330), (size, size), (56, 58, 66), -1)
        cv2.rectangle(img, (105, 120), (405, 295), (24, 26, 30), -1)
        cv2.rectangle(img, (118, 133), (392, 282), (165, 110, 60), -1)
        cv2.circle(img, (90, 210 + shift_y), 26, (180, 190, 200), -1)
        cv2.rectangle(img, (85, 236 + shift_y), (95, 335), (110, 115, 125), -1)
        cv2.rectangle(img, (165, 355), (345, 392), (82, 86, 94), -1)
    elif theme == "sunset_park":
        for y in range(280):
            r = int(110 + (y / 280) * 125)
            g = int(130 + (y / 280) * 65)
            b = int(205 - (y / 280) * 90)
            img[y, :] = (b, g, r)
        cv2.circle(img, (256 + shift_x, 195), 42, (110, 195, 255), -1)
        cv2.rectangle(img, (0, 280), (size, 385), (120, 105, 75), -1)
        cv2.rectangle(img, (0, 385), (size, size), (52, 102, 58), -1)
        for tx in (65, 155, 375, 445):
            cv2.rectangle(img, (tx - 10, 220), (tx + 10, 300), (48, 62, 76), -1)
            cv2.circle(img, (tx, 200), 42, (45, 92, 48), -1)
    elif theme == "kitchen":
        img[:, :] = (232, 228, 220)
        cv2.rectangle(img, (0, 300), (size, size), (195, 198, 202), -1)
        cv2.rectangle(img, (75, 325), (310, 440), (92, 138, 185), -1)
        cv2.circle(img, (150 + shift_x // 2, 375), 22, (48, 65, 215), -1)
        cv2.circle(img, (215 + shift_x // 2, 390), 18, (60, 165, 75), -1)
        cv2.circle(img, (395, 360), 58, (70, 72, 78), -1)
    elif theme == "night_neon":
        img[:, :] = (24, 20, 32)
        cv2.rectangle(img, (0, 330), (size, size), (38, 36, 44), -1)
        cv2.rectangle(img, (55, 110), (225, 215), (210, 60, 185), 4)
        cv2.rectangle(img, (275, 95), (455, 205), (235, 195, 50), 4)
        cv2.rectangle(img, (75, 230), (210, 330), (95, 175, 235), -1)
        cv2.circle(img, (256 + shift_x, 85), 14, (140, 220, 255), -1)
    elif theme == "unboxing":
        img[:, :] = (210, 208, 204)
        cv2.rectangle(img, (0, 295), (size, size), (125, 150, 175), -1)
        cv2.rectangle(img, (130, 205), (380, 375), (112, 152, 195), -1)
        cv2.rectangle(img, (130, 205), (380, 238), (92, 128, 168), -1)
        cv2.circle(img, (255 + shift_x // 2, 290), 34, (45, 48, 55), -1)
    elif theme == "bike_path":
        img[:, :] = (210, 190, 145)
        cv2.rectangle(img, (0, 275), (size, size), (72, 138, 78), -1)
        pts = np.array([[175, 275], [335, 275], [465, size], [45, size]], np.int32)
        cv2.fillPoly(img, [pts], (88, 155, 65))
        cv2.line(img, (256, 285), (256 + shift_x, size), (240, 240, 240), 4)
    else:  # transit
        img[:, :] = (92, 96, 105)
        cv2.rectangle(img, (0, 315), (size, size), (118, 122, 128), -1)
        cv2.rectangle(img, (0, 315), (size, 334), (45, 215, 245), -1)
        cv2.rectangle(img, (60 + shift_x * 2, 165), (385 + shift_x * 2, 310), (195, 202, 212), -1)
        cv2.rectangle(img, (155, 70), (355, 120), (35, 42, 52), -1)
    return img


def generate_demo_dataset(
    interval_sec: float = 2.0,
    size: int = 512,
    fps: int = 12,
) -> tuple[int, int]:
    """Render demo scenario .mp4 clips, extract 1 frame / 2s, and write train/test JSONLs."""
    DEMO_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    train_records: list[dict[str, str]] = []
    test_records: list[dict[str, str]] = []

    train_specs = [s for s in SCENARIOS if s.split == "train"]
    test_specs = [s for s in SCENARIOS if s.split == "test"]

    # 10 train scenarios * 15 frames = 150 train frames (30s clips @ 1 frame/2s)
    # 5 test scenarios * 10 frames = 50 held-out test frames (20s clips @ 1 frame/2s)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for spec, frames_target, bucket in [
        *[(s, 15, train_records) for s in train_specs],
        *[(s, 10, test_records) for s in test_specs],
    ]:
        video_path = DEMO_VIDEOS_DIR / f"{spec.slug}.mp4"
        duration_sec = frames_target * interval_sec
        total_frames = int(duration_sec * fps)

        writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (size, size))
        try:
            for idx in range(total_frames):
                frame = _render_theme_frame(
                    spec.theme,
                    t_norm=idx / max(1, total_frames),
                    variant=hash(spec.slug) % 17,
                    size=size,
                )
                writer.write(frame)
        finally:
            writer.release()

        extracted = extract_video_frames(
            video_path=video_path,
            output_dir=FRAMES_DIR,
            interval_sec=interval_sec,
            size=size,
        )[:frames_target]

        for i, frame_path in enumerate(extracted):
            rel_img = str(frame_path.relative_to(PROJECT_ROOT))
            script = spec.scripts[i % len(spec.scripts)]
            word_count = len(script.split())
            if not (12 <= word_count <= 20):
                raise ValueError(
                    f"Target script for {spec.slug} has {word_count} words (expected 12-20): {script}"
                )
            bucket.append(
                {
                    "image": rel_img,
                    "mode": spec.mode,
                    "prompt": MODE_PROMPTS[spec.mode],
                    "target": script,
                }
            )

    random.Random(42).shuffle(train_records)

    TRAIN_JSONL.write_text(
        "\n".join(json.dumps(r) for r in train_records) + "\n", encoding="utf-8"
    )
    TEST_JSONL.write_text(
        "\n".join(json.dumps(r) for r in test_records) + "\n", encoding="utf-8"
    )
    return len(train_records), len(test_records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2: Extract 512x512 frames (1 frame / 2s) from videos."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to a video file or directory of videos.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FRAMES_DIR,
        help=f"Directory to save extracted frames (default: {FRAMES_DIR}).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Sampling interval in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Square output frame size in pixels (default: 512).",
    )
    parser.add_argument(
        "--build-demo-dataset",
        action="store_true",
        help="Generate multi-scenario demo .mp4 videos, extract 1 frame/2s, and build train/test JSONLs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.build_demo_dataset:
        n_train, n_test = generate_demo_dataset(interval_sec=args.interval, size=args.size)
        print(f"[Dataset] Extracted 512x512 frames to: {FRAMES_DIR}")
        print(f"[Dataset] Train pairs: {n_train} -> {TRAIN_JSONL}")
        print(f"[Dataset] Test pairs : {n_test} -> {TEST_JSONL}")
        return 0

    if args.input is None:
        raise ValueError("Provide --input <video_or_dir> or pass --build-demo-dataset.")

    if args.input.is_file():
        videos = [args.input]
    elif args.input.is_dir():
        videos = sorted(
            p for p in args.input.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Input path does not exist: {args.input}")

    if not videos:
        raise FileNotFoundError(f"No video files found in: {args.input}")

    total = 0
    for video in videos:
        saved = extract_video_frames(
            video_path=video,
            output_dir=args.output_dir,
            interval_sec=args.interval,
            size=args.size,
        )
        total += len(saved)
        print(f"[Extract] {video.name} -> {len(saved)} frames ({args.size}x{args.size})")

    print(f"[Done] Total extracted frames: {total} in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
