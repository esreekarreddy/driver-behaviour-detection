"""
predict_video.py
----------------
Samples one frame per second directly from a video (no frames saved to disk),
runs the Safe-Drive-TN/State-farm-detection classifier, and prints a timestamped
log plus a final summary.

Usage:
    python predict_video.py --video driver_video.mp4 --fps 1
"""

import argparse
import os
import sys
from collections import Counter

import cv2
from PIL import Image
from transformers import pipeline


MODEL_ID = "openai/clip-vit-base-patch32"

# These prompts are carefully "engineered" to help CLIP understand the action better.
CLASS_DESCRIPTIONS = {
    "c0": "A photo of a person driving safely with both hands on the wheel",
    "c1": "A photo of a driver texting with their right hand",
    "c2": "A photo of a driver talking on a phone held in their right hand",
    "c3": "A photo of a driver texting with their left hand",
    "c4": "A photo of a driver talking on a phone held in their left hand",
    "c5": "A photo of a driver operating the radio or dashboard buttons",
    "c6": "A photo of a driver drinking water or a beverage",
    "c7": "A photo of a driver reaching to the back seat",
    "c8": "A photo of a driver doing hair or makeup",
    "c9": "A photo of a driver talking to a passenger next to them",
    "looking_aside": "A photo of a driver looking out the side window or away from the road",
}


def predict_video(video_path: str, fps: float) -> None:
    # ── Validate input ──────────────────────────────────────────────────────
    if not os.path.isfile(video_path):
        print(
            f"[ERROR] Video file not found: '{video_path}'\n"
            "  → Place your video in the project folder and pass --video <filename>."
        )
        sys.exit(1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: '{video_path}'. Is it a valid video file?")
        sys.exit(1)

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0:
        print("[ERROR] Could not determine video FPS. The file may be corrupted.")
        cap.release()
        sys.exit(1)

    frame_interval = max(1, int(round(native_fps / fps)))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / native_fps

    print(f"[INFO] Video: {video_path}")
    print(f"       Native FPS: {native_fps:.2f} | Duration: {duration_s:.1f}s")
    print(f"       Sampling 1 frame every {frame_interval} native frames (≈{fps} frame/s)")
    print(f"[INFO] Loading model: {MODEL_ID} (Zero-Shot) …")
    classifier = pipeline("zero-shot-image-classification", model=MODEL_ID)
    
    # Map descriptions back to IDs
    desc_to_id = {v: k for k, v in CLASS_DESCRIPTIONS.items()}
    candidate_labels = list(CLASS_DESCRIPTIONS.values())

    print("[INFO] Model ready. Running inference …\n")

    label_counter: Counter = Counter()
    frame_idx = 0
    sampled = 0

    print(f"{'Timestamp':>12}  {'ID':<15} {'Score':>7}  Description")
    print("-" * 75)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp_s = frame_idx / native_fps

            # Convert BGR (OpenCV) → RGB (PIL)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)

            # Get Top-2 predictions
            results = classifier(image, candidate_labels=candidate_labels)
            
            # Top-1 result
            top = results[0]
            desc = top["label"]
            score = top["score"]
            label_id = desc_to_id.get(desc, "unknown")

            ts_str = f"{int(timestamp_s // 60):02d}:{timestamp_s % 60:05.2f}"
            
            # Print row
            output_row = f"{ts_str:>12}  {label_id:<15} {score:>7.1%}  {desc}"
            
            # If Top-1 is low confidence, show Top-2 too
            if score < 0.45:
                top2 = results[1]
                output_row += f" (or {top2['score']:>4.1%} {desc_to_id.get(top2['label'], '?')})"

            print(output_row)
            label_counter[label_id] += 1
            sampled += 1

        frame_idx += 1

    cap.release()

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"SUMMARY — {sampled} sample(s) analysed")
    print("=" * 60)
    for label, count in sorted(label_counter.items()):
        desc = CLASS_DESCRIPTIONS.get(label, "Unknown")
        pct = count / sampled * 100 if sampled else 0
        bar = "█" * count
        print(f"  {label}  {desc:<35} {count:>4}  ({pct:5.1f}%)  {bar}")
    print("=" * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run distracted-driver classification directly on a video."
    )
    parser.add_argument(
        "--video",
        default="driver_video.mp4",
        help="Path to the input video file (default: driver_video.mp4)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Frames per second to sample (default: 1)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_video(args.video, args.fps)
