A lightweight Python proof-of-concept that classifies driver behaviour in a dashcam/cabin video using a **Zero-Shot classification** approach with the **[openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)** model from Hugging Face.

> **Why Zero-Shot?** Instead of relying on a specialized "black box" model that might be private or gated, this version uses a powerful, general-purpose Vision AI (CLIP) that understands English descriptions of the 10 driver behaviours.

---

## What's Inside

| File                | Purpose                                                             |
| ------------------- | ------------------------------------------------------------------- |
| `extract_frames.py` | Pull frames from a video at 1 fps (or custom rate) → `data/frames/` |
| `predict_frames.py` | Classify every saved frame and print results + summary              |
| `predict_video.py`  | Sample + classify frames directly from video (no disk writes)       |
| `requirements.txt`  | Python dependencies                                                 |

---

## The 10 Driver-Behaviour Classes

| ID   | Behaviour                        |
| ---- | -------------------------------- |
| `c0` | ✅ Safe driving                  |
| `c1` | 📱 Texting — right hand          |
| `c2` | 📞 Talking on phone — right hand |
| `c3` | 📱 Texting — left hand           |
| `c4` | 📞 Talking on phone — left hand  |
| `c5` | 🎵 Operating the radio           |
| `c6` | 🥤 Drinking                      |
| `c7` | 👋 Reaching behind               |
| `c8` | 💄 Hair and makeup               |
| `c9` | 🗣️ Talking to passenger          |

---

## Setup

### 1 — Prerequisites

- Python 3.9 or later
- A GPU is optional but speeds things up considerably (CPU works fine)

### 2 — Create & activate a virtual environment

```bash
# Make sure you are in the project root
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **First run** will download the model weights from Hugging Face (~500 MB).
> They are cached in `~/.cache/huggingface/` for subsequent runs.

### 4 — Cache Management (Freeing up space)

If you want to delete the downloaded model to save space:

```bash
rm -rf ~/.cache/huggingface/
```

_Note: The model will be re-downloaded the next time you run a prediction script._

### 5 — Add your video

Place your dashcam or cabin-camera video inside the project folder and name it `driver_video.mp4` (or pass `--video <path>` to any script).

---

## Running the Scripts

### Option A — Two-step: extract then predict

**Step 1 — Extract frames** (default: 1 frame per second)

```bash
python extract_frames.py --video driver_video.mp4 --fps 1
# Frames are saved to  data/frames/frame_00000.jpg, frame_00001.jpg, …
```

**Step 2 — Classify the frames**

```bash
python predict_frames.py --frames_dir data/frames
```

Sample output:

```
Frame                          Label        Score  Description
----------------------------------------------------------------------
frame_00000.jpg                c0            98.2%  Safe driving
frame_00001.jpg                c1            87.4%  Texting (right hand)
…

======================================================================
SUMMARY — frame count per predicted class
======================================================================
  c0  Safe driving                          42  ██████████…
  c1  Texting (right hand)                   5  █████
======================================================================
```

---

### Option B — All-in-one: predict directly from video

```bash
python predict_video.py --video driver_video.mp4 --fps 1
```

Sample output:

```
Timestamp  Label     Score  Description
------------------------------------------------------------
    00:00.00  c0        98.2%  Safe driving
    00:01.00  c0        97.8%  Safe driving
    00:02.00  c1        85.1%  Texting (right hand)
…

============================================================
SUMMARY — 47 sample(s) analysed
============================================================
  c0  Safe driving                          40  ( 85.1%)  ████████…
  c1  Texting (right hand)                   7  ( 14.9%)  ███████
============================================================
```

---

## Common Arguments

| Script              | Argument       | Default            | Description                  |
| ------------------- | -------------- | ------------------ | ---------------------------- |
| `extract_frames.py` | `--video`      | `driver_video.mp4` | Input video path             |
| `extract_frames.py` | `--output_dir` | `data/frames`      | Where to save frames         |
| `extract_frames.py` | `--fps`        | `1`                | Frames per second to extract |
| `predict_frames.py` | `--frames_dir` | `data/frames`      | Directory of JPEG frames     |
| `predict_video.py`  | `--video`      | `driver_video.mp4` | Input video path             |
| `predict_video.py`  | `--fps`        | `1`                | Frames per second to sample  |

---

## How It Works

```
Video file
   │
   ▼
OpenCV reads native frames
   │
   ├─── extract_frames.py ──► saves JPEG to data/frames/
   │                               │
   │                               ▼
   │                         predict_frames.py
   │                         (PIL → HF pipeline)
   │
   └─── predict_video.py ──► PIL frame in memory → HF pipeline
                                    │
                                    ▼
                        label + confidence score printed
```

The Hugging Face `pipeline("image-classification")` loads a fine-tuned vision model (EfficientNet / ViT family) that was trained on the State Farm Distracted Driver dataset. Each frame is resized and normalised to the model's expected input, then the model outputs a probability distribution over the 10 classes. We display the **top-1** prediction per frame.

---

## Troubleshooting

| Symptom                | Fix                                                 |
| ---------------------- | --------------------------------------------------- |
| `Video file not found` | Check the `--video` path; the file must exist       |
| `No JPEG frames found` | Run `extract_frames.py` first                       |
| Slow inference         | Use a GPU, or reduce `--fps` to sample fewer frames |
| CUDA out of memory     | Add `device="cpu"` to the `pipeline(...)` call      |
