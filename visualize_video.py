"""
visualize_video.py
------------------
A visualization tool that combines Zero-Shot Image Classification (CLIP)
with Pose Estimation (MediaPipe Tasks API). Displays the video with a
professional HUD (Heads-Up Display), skeleton overlay, and real-time
behavior labels.

Usage:
    python visualize_video.py --video driver_video.mp4 --fps 1

Notes:
- Requires pose_landmarker.task in the project folder.
  Download it with:
    curl -L -o pose_landmarker.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
- Press 'q' in the video window to exit.
"""

import argparse
import math
import os
import sys

import cv2
from PIL import Image
from transformers import pipeline

# --- MediaPipe Tasks API ---
POSE_MODEL_PATH = "pose_landmarker.task"
HAS_SKELETON = False

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.core import base_options as mp_base_options

    if os.path.isfile(POSE_MODEL_PATH):
        HAS_SKELETON = True
    else:
        print(f"[WARN] Pose model not found at '{POSE_MODEL_PATH}'. Running in HUD-only mode.")
except ImportError:
    print("[WARN] MediaPipe not installed. Running in HUD-only mode.")

# --- CLIP Model ---
MODEL_ID = "openai/clip-vit-base-patch32"

# Descriptive prompts for accurate Zero-Shot classification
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

# MediaPipe pose connections (pairs of landmark indices to draw lines between)
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),
]


def draw_skeleton(frame, landmarks, h, w):
    """Draw skeleton dots and connections on the frame."""
    pts = []
    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        pts.append((x, y))
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

    for a, b in POSE_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], (0, 200, 255), 2)


def visualize_video(video_path: str, classification_fps: float) -> None:
    if not os.path.isfile(video_path):
        print(f"[ERROR] Video file not found: '{video_path}'")
        sys.exit(1)

    # --- Initialize MediaPipe Pose Landmarker (Tasks API) ---
    pose_landmarker = None
    if HAS_SKELETON:
        try:
            base_opts = mp_base_options.BaseOptions(model_asset_path=POSE_MODEL_PATH)
            opts = mp_vision.PoseLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp_vision.RunningMode.IMAGE,
            )
            pose_landmarker = mp_vision.PoseLandmarker.create_from_options(opts)
            print("[INFO] MediaPipe Skeleton: ENABLED")
        except Exception as e:
            print(f"[WARN] Could not initialize skeleton: {e}")
    else:
        print("[INFO] MediaPipe Skeleton: DISABLED (HUD mode)")

    # --- Initialize CLIP ---
    print(f"[INFO] Loading Zero-Shot model: {MODEL_ID} ...")
    classifier = pipeline("zero-shot-image-classification", model=MODEL_ID)
    desc_to_id = {v: k for k, v in CLASS_DESCRIPTIONS.items()}
    candidate_labels = list(CLASS_DESCRIPTIONS.values())

    # --- Open Video ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        sys.exit(1)

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps <= 0:
        native_fps = 25.0  # Safe fallback
    frame_interval = max(1, int(round(native_fps / classification_fps)))
    frame_delay_ms = max(1, int(1000 / native_fps))

    print("[INFO] Starting visualization. Press 'q' to exit.")

    current_label = "Detecting..."
    current_score = 0.0
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        # 1. Run CLIP Classification (sampled at classification_fps rate)
        if frame_idx % frame_interval == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            clip_results = classifier(Image.fromarray(rgb), candidate_labels=candidate_labels)
            top = clip_results[0]
            current_label = desc_to_id.get(top["label"], "unknown")
            current_score = top["score"]

        # 2. Run Pose Estimation (every frame for smooth skeleton)
        if pose_landmarker:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            import numpy as np
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = pose_landmarker.detect(mp_image)
            if result.pose_landmarks:
                draw_skeleton(frame, result.pose_landmarks[0], h, w)

        # 3. Draw HUD
        # Corner brackets
        b = 50
        cv2.line(frame, (15, 15), (15+b, 15), (0, 255, 0), 2)
        cv2.line(frame, (15, 15), (15, 15+b), (0, 255, 0), 2)
        cv2.line(frame, (w-15, 15), (w-15-b, 15), (0, 255, 0), 2)
        cv2.line(frame, (w-15, 15), (w-15, 15+b), (0, 255, 0), 2)
        cv2.line(frame, (15, h-15), (15+b, h-15), (0, 255, 0), 2)
        cv2.line(frame, (15, h-15), (15, h-15-b), (0, 255, 0), 2)
        cv2.line(frame, (w-15, h-15), (w-15-b, h-15), (0, 255, 0), 2)
        cv2.line(frame, (w-15, h-15), (w-15, h-15-b), (0, 255, 0), 2)

        # Info box
        cv2.rectangle(frame, (10, 10), (460, 105), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (460, 105), (0, 255, 0), 1)

        label_text = f"ANALYSIS: {current_label}  ({current_score:.1%})"
        desc_text = CLASS_DESCRIPTIONS.get(current_label, "").replace("A photo of a ", "").upper()[:45]

        cv2.putText(frame, label_text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, f"> {desc_text}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # Bottom-right status
        skel_str = "SKELETON: ACTIVE" if pose_landmarker else "SKELETON: OFF"
        skel_col = (0, 255, 0) if pose_landmarker else (0, 165, 255)
        cv2.putText(frame, "MODEL: CLIP-ViT-B32", (w-190, h-35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, skel_str, (w-190, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, skel_col, 1)

        cv2.imshow("Distracted Driver Detection — AI Visualizer", frame)

        if cv2.waitKey(frame_delay_ms) & 0xFF == ord('q'):
            break

        frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    if pose_landmarker:
        pose_landmarker.close()
    print("[INFO] Visualization finished.")


def parse_args():
    p = argparse.ArgumentParser(description="Visualize driver detection with optional skeleton overlay.")
    p.add_argument("--video", default="driver_video.mp4", help="Input video file (default: driver_video.mp4)")
    p.add_argument("--fps",   type=float, default=1.0,   help="CLIP classification rate in frames/s (default: 1)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    visualize_video(args.video, args.fps)
