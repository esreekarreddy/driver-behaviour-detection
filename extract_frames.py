"""
extract_frames.py
-----------------
Extracts one frame per second (or at a custom rate) from a video file and saves
them as JPEG images inside data/frames/.

Usage:
    python extract_frames.py --video driver_video.mp4 --fps 1
"""

import argparse
import os
import sys

import cv2


def extract_frames(video_path: str, output_dir: str, fps: float) -> None:
    # ── Validate input ──────────────────────────────────────────────────────
    if not os.path.isfile(video_path):
        print(
            f"[ERROR] Video file not found: '{video_path}'\n"
            f"  → Place your video in the same folder and pass --video <filename>, "
            "or specify the full path."
        )
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: '{video_path}'. Is it a valid video file?")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        print("[ERROR] Could not determine video FPS. The file may be corrupted.")
        cap.release()
        sys.exit(1)

    # How many native frames to skip between each saved frame
    frame_interval = max(1, int(round(video_fps / fps)))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / video_fps
    print(
        f"[INFO] Video: {video_path}\n"
        f"       Native FPS: {video_fps:.2f} | Duration: {duration_s:.1f}s\n"
        f"       Extracting 1 frame every {frame_interval} native frames "
        f"(≈{fps} frame/s) → saving to '{output_dir}/'"
    )

    saved = 0
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            out_path = os.path.join(output_dir, f"frame_{saved:05d}.jpg")
            cv2.imwrite(out_path, frame)
            saved += 1

        frame_idx += 1

    cap.release()
    print(f"[DONE] Saved {saved} frame(s) to '{output_dir}/'")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract frames from a video at a given rate."
    )
    parser.add_argument(
        "--video",
        default="driver_video.mp4",
        help="Path to the input video file (default: driver_video.mp4)",
    )
    parser.add_argument(
        "--output_dir",
        default="data/frames",
        help="Directory to save extracted frames (default: data/frames)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="How many frames per second to extract (default: 1)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    extract_frames(args.video, args.output_dir, args.fps)
