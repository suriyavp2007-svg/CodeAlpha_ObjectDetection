"""
CodeAlpha Internship - Task 4
Object Detection and Tracking using YOLOv8 + Deep SORT
Author: CodeAlpha Intern
"""

import cv2
import random
import argparse
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.4      # Ignore detections below this score
MAX_AGE              = 30       # Frames to keep a lost track alive
MODEL_PATH           = "yolov8n.pt"   # nano=fast | yolov8m.pt=balanced | yolov8l.pt=accurate


# ─────────────────────────────────────────────
#  Colour helpers (one unique colour per track)
# ─────────────────────────────────────────────
_COLORS: dict = {}

def get_color(track_id: int) -> tuple:
    """Return a consistent BGR colour for a given track ID."""
    if track_id not in _COLORS:
        random.seed(track_id * 37)          # deterministic per ID
        _COLORS[track_id] = (
            random.randint(60, 255),
            random.randint(60, 255),
            random.randint(60, 255),
        )
    return _COLORS[track_id]


# ─────────────────────────────────────────────
#  Draw utilities
# ─────────────────────────────────────────────
def draw_box(frame, l, t, r, b, track_id, class_name, color):
    """Draw bounding box + label pill on a frame."""
    # Box
    cv2.rectangle(frame, (l, t), (r, b), color, 2)

    # Label background pill
    label      = f"ID {track_id}  {class_name}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    pill_top   = max(t - th - 10, 0)
    cv2.rectangle(frame, (l, pill_top), (l + tw + 8, t), color, -1)

    # Label text
    cv2.putText(frame, label, (l + 4, t - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def draw_hud(frame, fps: float, num_tracks: int):
    """Overlay FPS and active tracks count."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (220, 50), (20, 20, 20), -1)
    cv2.putText(frame, f"FPS : {fps:5.1f}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2)
    cv2.putText(frame, f"Tracks: {num_tracks}", (8, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
    cv2.putText(frame, "Press Q to quit", (w - 160, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


# ─────────────────────────────────────────────
#  Main pipeline
# ─────────────────────────────────────────────
def run(source, save_output: bool = False):
    # Load model
    print(f"[INFO] Loading YOLOv8 model: {MODEL_PATH}")
    model   = YOLO(MODEL_PATH)
    tracker = DeepSort(max_age=MAX_AGE)

    # Open video source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Source opened  {W}x{H}")

    # Optional video writer
    writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter("output.mp4", fourcc, 30, (W, H))
        print("[INFO] Saving output to output.mp4")

    tick = cv2.getTickFrequency()
    prev = cv2.getTickCount()

    print("[INFO] Running — press Q in the window to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── 1. YOLOv8 Detection ──────────────────────
        results    = model(frame, verbose=False)[0]
        detections = []

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < CONFIDENCE_THRESHOLD:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id          = int(box.cls[0])
            cls_name        = model.names[cls_id]

            # Deep SORT wants [left, top, width, height]
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, cls_name))

        # ── 2. Deep SORT Tracking ────────────────────
        tracks = tracker.update_tracks(detections, frame=frame)

        # ── 3. Draw results ──────────────────────────
        active = 0
        for track in tracks:
            if not track.is_confirmed():
                continue

            active    += 1
            tid        = track.track_id
            cls_name   = track.get_det_class() or "object"
            l, t, r, b = map(int, track.to_ltrb())
            color      = get_color(tid)

            draw_box(frame, l, t, r, b, tid, cls_name, color)

        # ── 4. HUD ───────────────────────────────────
        now = cv2.getTickCount()
        fps = tick / (now - prev + 1e-9)
        prev = now
        draw_hud(frame, fps, active)

        # ── 5. Display / Save ────────────────────────
        cv2.imshow("CodeAlpha | Object Detection & Tracking", frame)
        if writer:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CodeAlpha Task 4 – Object Detection & Tracking")
    parser.add_argument("--source", default=0,
                        help="0 for webcam, or path to a video file (e.g. test.mp4)")
    parser.add_argument("--save",   action="store_true",
                        help="Save the output to output.mp4")
    args = parser.parse_args()

    # Convert source to int if it's a digit string (webcam index)
    source = int(args.source) if str(args.source).isdigit() else args.source
    run(source, save_output=args.save)
