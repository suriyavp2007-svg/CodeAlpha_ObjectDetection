# CodeAlpha Internship — Task 4
## Object Detection and Tracking (YOLOv8 + Deep SORT)

---

## What This Does
- Captures live video from your **webcam** (or a video file)
- Detects 80 object classes using **YOLOv8** (COCO dataset)
- Tracks each object across frames using **Deep SORT** (assigns unique IDs)
- Displays **bounding boxes**, **class labels**, **tracking IDs**, and **FPS** in real time
- Optionally saves the output as `output.mp4`

---

## Setup (one time)

```bash
# 1. Install dependencies
pip install -r requirements.txt
```

> YOLOv8 weights (`yolov8n.pt`) download automatically on first run (~6 MB).

---

## How to Run

### Live webcam
```bash
python main.py
```

### From a video file
```bash
python main.py --source test_video.mp4
```

### Save the output to output.mp4
```bash
python main.py --save
```

### All options combined
```bash
python main.py --source test_video.mp4 --save
```

Press **Q** in the video window to quit.

---

## Switch Model (Speed vs Accuracy)

Edit `MODEL_PATH` in `main.py`:

| Model | Speed | Accuracy |
|-------|-------|----------|
| `yolov8n.pt` | ⚡ Fastest | Good |
| `yolov8s.pt` | Fast | Better |
| `yolov8m.pt` | Medium | Great |
| `yolov8l.pt` | Slow | Best |

---

## Tech Stack

| Component | Library |
|-----------|---------|
| Video I/O | OpenCV |
| Object Detection | YOLOv8 (Ultralytics) |
| Object Tracking | Deep SORT |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Webcam not found | Try `--source 1` instead of `0` |
| Slow FPS | Use `yolov8n.pt` or reduce resolution in `main.py` |
| Module not found | Run `pip install -r requirements.txt` again |
