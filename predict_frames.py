"""
predict_frames.py
-----------------
Runs the Safe-Drive-TN/State-farm-detection classifier on every JPEG frame
inside a directory and prints per-frame results plus a summary label count.

Usage:
    python predict_frames.py --frames_dir data/frames
"""

import argparse
import os
import sys
from collections import Counter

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


def load_frames(frames_dir: str) -> list[str]:
    """Return sorted list of .jpg/.jpeg paths in frames_dir."""
    if not os.path.isdir(frames_dir):
        print(
            f"[ERROR] Frames directory not found: '{frames_dir}'\n"
            "  → Run extract_frames.py first, or pass --frames_dir <path>."
        )
        sys.exit(1)

    jpgs = sorted(
        f
        for f in os.listdir(frames_dir)
        if f.lower().endswith((".jpg", ".jpeg"))
    )

    if not jpgs:
        print(
            f"[ERROR] No JPEG frames found in '{frames_dir}'.\n"
            "  → Run extract_frames.py to populate this directory."
        )
        sys.exit(1)

    return [os.path.join(frames_dir, f) for f in jpgs]


def predict_frames(frames_dir: str) -> None:
    frame_paths = load_frames(frames_dir)
    print(f"[INFO] Loading model: {MODEL_ID} (Zero-Shot) …")
    classifier = pipeline("zero-shot-image-classification", model=MODEL_ID)
    
    # Map descriptions back to IDs
    desc_to_id = {v: k for k, v in CLASS_DESCRIPTIONS.items()}
    candidate_labels = list(CLASS_DESCRIPTIONS.values())

    print(f"[INFO] Model ready. Running inference on {len(frame_paths)} frame(s).\n")

    label_counter: Counter = Counter()
    col_w = 15  # column width for alignment

    print(f"{'Frame':<30} {'ID':<{col_w}} {'Score':>7}  Description")
    print("-" * 75)

    for path in frame_paths:
        fname = os.path.basename(path)
        image = Image.open(path).convert("RGB")
        
        # Get Top-2 predictions
        results = classifier(image, candidate_labels=candidate_labels)

        top = results[0]
        desc = top["label"]
        score = top["score"]
        label_id = desc_to_id.get(desc, "unknown")

        output_row = f"{fname:<30} {label_id:<{col_w}} {score:>7.1%}  {desc}"
        
        # If Top-1 is low confidence, show Top-2 too
        if score < 0.45:
            top2 = results[1]
            output_row += f" (or {top2['score']:>4.1%} {desc_to_id.get(top2['label'], '?')})"

        print(output_row)
        label_counter[label_id] += 1

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY — frame count per predicted class")
    print("=" * 70)
    for label, count in sorted(label_counter.items()):
        desc = CLASS_DESCRIPTIONS.get(label, "Unknown")
        bar = "█" * count
        print(f"  {label}  {desc:<35} {count:>4}  {bar}")
    print("=" * 70)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run distracted-driver classification on extracted frames."
    )
    parser.add_argument(
        "--frames_dir",
        default="data/frames",
        help="Directory containing extracted JPEG frames (default: data/frames)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_frames(args.frames_dir)
