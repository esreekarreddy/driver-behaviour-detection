# Driver Behaviour Detection - Proof of Concept

This project implements a distracted driver detection system using modern Deep Learning techniques. It utilizes OpenAI's **[CLIP (Contrastive Language-Image Pre-training)](https://huggingface.co/openai/clip-vit-base-patch32)** model to perform Zero-Shot classification of driver activities.

The advanced visualizer combines behavior classification with **Pose Estimation (Skeleton Tracking)** using the MediaPipe Tasks API.

---

## Installation & Setup

**1. Create a Virtual Environment:**

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
```

**2. Install Dependencies:**

```bash
pip install -r requirements.txt
```

**3. Download the Pose Estimation Model (for skeleton visualization):**

```bash
curl -L -o pose_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

---

## Usage

### 1. Frame Processing (Recommended for Evidence)

Extracts frames first, then analyses each saved image. This is the best way to pick specific images/frames for a report.

```bash
# Extract frames from video (default 1 fps)
python extract_frames.py --video driver_video.mp4 --fps 1

# Run the AI on those saved images
python predict_frames.py
```

### 2. Direct Video Prediction (CLI)

Analyzes the video file directly and prints a timestamped report to the terminal.

```bash
python predict_video.py --video driver_video.mp4 --fps 1
```

### 3. Advanced Visualizer (MediaPipe GUI)

Opens a real-time window with **Skeleton Tracking** and behavioral labels overlaid on the video.

```bash
python visualize_video.py --video driver_video.mp4 --fps 1
```

> [!NOTE]
> Requires `pose_landmarker.task` to be in the project folder. If missing, it runs in HUD-only mode.

---

## Technical Overview for Submission

This project demonstrates several advanced computer vision concepts:

1.  **Vision Transformers (ViT)**: Unlike traditional CNNs (e.g., ResNet, VGG), this project uses a Transformer-based model (CLIP), trained on hundreds of millions of image-text pairs.
2.  **Zero-Shot Learning**: The model classifies driver actions using natural language descriptions, without being explicitly trained on the State Farm dataset.
3.  **Pose Estimation**: The visualizer uses MediaPipe to detect and draw the driver's body skeleton. _Note: Alignment may vary based on camera angle (e.g., dashboard vs. overhead views)._

---

## Behaviour Classes (11 Categories)

| ID              | Description                        |
| --------------- | ---------------------------------- |
| `c0`            | Safe driving (both hands on wheel) |
| `c1`            | Texting — right hand               |
| `c2`            | Talking on phone — right hand      |
| `c3`            | Texting — left hand                |
| `c4`            | Talking on phone — left hand       |
| `c5`            | Operating the radio / dashboard    |
| `c6`            | Drinking a beverage                |
| `c7`            | Reaching to the back seat          |
| `c8`            | Hair and makeup                    |
| `c9`            | Talking to passenger               |
| `looking_aside` | Looking away from the road         |

---

## Cache & Maintenance

Clear the downloaded CLIP model cache:

```bash
rm -rf ~/.cache/huggingface/hub/models--openai--clip-vit-base-patch32
```
