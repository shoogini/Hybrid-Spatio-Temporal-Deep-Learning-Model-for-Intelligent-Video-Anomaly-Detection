


"""
Real-time Video Anomaly Detection Demo

Processes video frames in real-time, combining:
- Hybrid model for anomaly detection
- YOLOv8 for object detection
- Simple tracking for object continuity
- Visual output with annotations
"""

import cv2
import torch
import torch.nn.functional as F
import numpy as np
import os
import logging
import sys
from collections import deque
from pathlib import Path

from models.hybrid_model import HybridModel
from ultralytics import YOLO

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ========== CONFIG ========== 
TEST_FOLDER = "data/processed/test"
MODEL_PATH = "models/hybrid_model.pth"

SEQUENCE_LENGTH = 2
ANOMALY_THRESHOLD = 0.010
TARGET_CLASS = "bicycle"

MAX_MISSING = 5
DIST_THRESHOLD = 80

# ========== LOAD MODEL =========
try:
    logger.info("Loading hybrid model...")
    device = torch.device("cpu")
    
    model = HybridModel().to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device)
    
    # Fix mismatch issue: skip FC layers
    state_dict = {k: v for k, v in state_dict.items() if "fc" not in k}
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    logger.info("[LOAD] Model loaded successfully")
    
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    sys.exit(1)

# ========== LOAD YOLO =========
try:
    logger.info("Loading YOLOv8 detector...")
    yolo = YOLO("yolov8n.pt")
    logger.info("[LOAD] YOLO loaded successfully")
    
except Exception as e:
    logger.error(f"Failed to load YOLO: {e}")
    sys.exit(1)

# ========== LOAD FRAMES =========
try:
    frames = sorted([
        f for f in os.listdir(TEST_FOLDER)
        if f.endswith((".jpg", ".png", ".tif"))
    ])
    
    if len(frames) == 0:
        raise FileNotFoundError(f"No frames found in {TEST_FOLDER}")
    
    logger.info(f"✅ Loaded {len(frames)} frames")
    
except Exception as e:
    logger.error(f"Failed to load frames: {e}")
    sys.exit(1)

# ========== VIDEO OUTPUT =========
try:
    first = cv2.imread(os.path.join(TEST_FOLDER, frames[0]))
    
    if first is None:
        raise ValueError("Failed to read first frame")

    if len(first.shape) == 2:
        first = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)
    elif first.shape[2] == 1:
        first = cv2.cvtColor(first, cv2.COLOR_GRAY2BGR)

    SIZE = (1000, 750)

    out = cv2.VideoWriter(
        "final_output.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        10,
        SIZE
    )
    
    if not out.isOpened():
        raise RuntimeError("Failed to create video writer")
    
    logger.info(f"✅ Video output initialized: final_output.mp4 ({SIZE[0]}x{SIZE[1]})")
    
except Exception as e:
    logger.error(f"Failed to initialize video output: {e}")
    sys.exit(1)

# ========== BUFFERS =========
frame_buffer = deque(maxlen=SEQUENCE_LENGTH)
prev_score = 0

tracked = []
missing = []

frame_count = 0
skipped_frames = 0

logger.info(f"Starting frame processing...")

# ========== MAIN LOOP =========
try:
    for name in frames:
        frame_count += 1

        try:
            frame = cv2.imread(os.path.join(TEST_FOLDER, name))
            if frame is None:
                skipped_frames += 1
                continue

            if len(frame.shape) == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[2] == 1:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            original = frame.copy()

            # ---------- PREPROCESS ----------
            small = cv2.resize(frame, (128, 128)) / 255.0
            frame_buffer.append(small)

            anomaly_score = 0

            # ---------- MODEL ----------
            if len(frame_buffer) >= SEQUENCE_LENGTH:
                seq = np.array(frame_buffer)
                seq = torch.tensor(seq, dtype=torch.float32).permute(0,3,1,2).unsqueeze(0)

                with torch.no_grad():
                    out_model = model(seq)

                target = seq[:, -1]
                target = F.interpolate(target, size=out_model.shape[-2:], mode='bilinear', align_corners=False)

                loss = torch.mean((out_model - target) ** 2).item()

                anomaly_score = 0.6 * prev_score + 0.4 * loss
                prev_score = anomaly_score

            # ---------- YOLO ----------
            results = yolo(original, conf=0.3, iou=0.5, verbose=False)[0]

            detections = []

            for box in results.boxes:
                cls = yolo.names[int(box.cls[0])]
                conf = float(box.conf[0])

                if cls == TARGET_CLASS and conf > 0.3:
                    detections.append(list(map(int, box.xyxy[0])))

            # ---------- TRACKING ----------
            new_tracked = []
            new_missing = []

            for i, old in enumerate(tracked):
                found = False

                for det in detections:
                    if abs(old[0] - det[0]) < DIST_THRESHOLD and abs(old[1] - det[1]) < DIST_THRESHOLD:
                        new_tracked.append(det)
                        new_missing.append(0)
                        found = True
                        break

                if not found:
                    if missing[i] < MAX_MISSING:
                        new_tracked.append(old)
                        new_missing.append(missing[i] + 1)

            for det in detections:
                if det not in new_tracked:
                    new_tracked.append(det)
                    new_missing.append(0)

            tracked = new_tracked
            missing = new_missing

            # ---------- DRAW ----------
            for box in tracked:
                x1, y1, x2, y2 = box

                if anomaly_score > ANOMALY_THRESHOLD:
                    color = (0, 0, 255)
                    label = "ANOMALY"
                else:
                    color = (0, 200, 0)
                    label = "BICYCLE"

                # Draw bounding box
                cv2.rectangle(original, (x1, y1), (x2, y2), color, 2)

                # Safe text position
                text_y = y1 - 6 if y1 - 6 > 15 else y1 + 15
                (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

                # Text background
                cv2.rectangle(
                    original,
                    (x1, text_y - text_h - 2),
                    (x1 + text_w, text_y + 2),
                    (0, 0, 0),
                    -1
                )

                # Draw text
                cv2.putText(
                    original,
                    label,
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA
                )

            # ---------- INFO DISPLAY ----------
            status = "ANOMALY" if anomaly_score > ANOMALY_THRESHOLD else "NORMAL"

            cv2.putText(original, f"Frame: {frame_count}", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.putText(original, f"Score: {anomaly_score:.4f}", (15, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

            cv2.putText(original, status, (15, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0,0,255) if status=="ANOMALY" else (0,255,0), 2)

            # ---------- OUTPUT ----------
            display = cv2.resize(original, SIZE)
            out.write(display)
            cv2.imshow("Anomaly Detection Live", display)

            if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                logger.info("User interrupted processing")
                break
                
        except Exception as e:
            logger.warning(f"Error processing frame {frame_count}: {e}")
            skipped_frames += 1
            continue

except Exception as e:
    logger.error(f"Error in main processing loop: {e}")
    
finally:
    out.release()
    cv2.destroyAllWindows()
    
    # Print summary
    print("\n" + "="*60)
    print("[SUCCESS] PROCESSING COMPLETE")
    print("="*60)
    print(f"Total Frames: {frame_count}")
    print(f"Successfully Processed: {frame_count - skipped_frames}")
    print(f"Skipped: {skipped_frames}")
    print(f"Final Output: final_output.mp4")
    print("="*60 + "\n")
    
    logger.info("[SUCCESS] Video demo complete!")