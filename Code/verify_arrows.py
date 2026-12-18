"""Quick check: run arrow detection on several frames from the video."""
import sys
sys.path.insert(0, "Code")
import cv2
from perception.arrow_detector import ArrowDetector

cap = cv2.VideoCapture("P3Data/P3Data/Sequences/scene7/Undist/2023-03-03_11-21-43-front_undistort.mp4")
det = ArrowDetector()
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

total_dets = 0
for idx in range(0, total_frames, 16):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if not ok:
        break
    r = det.detect(frame)
    arrows = r["road_arrows"]
    if arrows:
        dirs = [a["direction"] for a in arrows]
        print(f"  frame {idx:5d}/{total_frames}: {len(arrows)} arrows — {dirs}")
        total_dets += len(arrows)

cap.release()
print(f"Total detections: {total_dets}")
print("Done")
