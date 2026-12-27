"""Draw ground truth (green) and RF-DETR 'person' detections (red) on one frame of SoccerTrack v2 match 117093.

Run from the repository root with the CV environment:  .venv-cv/Scripts/python 05-real-video/check_frame.py [frame]
"""
from pathlib import Path
import sys
import warnings

import cv2
import numpy as np
import pandas as pd
from rfdetr import RFDETRMedium

warnings.filterwarnings("ignore")
CLIP = "data/soccertrack/mot/clips/117093.mp4"
GT = "data/soccertrack/mot/117093.txt"
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main(F=0):
    cap = cv2.VideoCapture(CLIP)
    cap.set(cv2.CAP_PROP_POS_FRAMES, F)
    ok, frame = cap.read()
    cap.release()
    gt = pd.read_csv(GT, header=None, names=["f", "id", "x", "y", "w", "h", "a", "b", "c", "d"])
    g = gt[gt.f == F]
    gb = g[["x", "y", "w", "h"]].to_numpy()
    gb = np.c_[gb[:, :2], gb[:, :2] + gb[:, 2:]]

    det = RFDETRMedium().predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), threshold=0.3)
    det = det[det.class_id == 1]                       # COCO 'person'
    hit = sum(any(iou(b, d) >= 0.3 for d in det.xyxy) for b in gb)
    extra = sum(not any(iou(d, b) >= 0.3 for b in gb) for d in det.xyxy)
    print(f"frame {F}: {len(gb)} ground-truth players, {len(det)} detections, "
          f"{hit} players matched, {extra} detections with no player (referees, staff or false)")

    img = frame.copy()
    for x1, y1, x2, y2 in gb.astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 220, 60), 3)
    for (x1, y1, x2, y2), c in zip(det.xyxy.astype(int), det.confidence):
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 230), 2)
        cv2.putText(img, f"{c:.2f}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 230), 2)
    full = cv2.resize(img, (2048, 540))
    cx = int(np.median(gb[:, 0]))
    x0 = int(np.clip(cx - 700, 0, frame.shape[1] - 1400))
    crop = cv2.resize(img[100:780, x0:x0 + 1400], (2048, int(680 * 2048 / 1400)))
    bar = np.full((60, 2048, 3), 30, np.uint8)
    cv2.putText(bar, f"Zoom on x {x0}-{x0 + 1400} px  |  players matched {hit}/{len(gb)}  |  detections without a player: {extra}",
                (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    top = np.full((60, 2048, 3), 30, np.uint8)
    cv2.putText(top, f"SoccerTrack v2, match 117093, frame {F}. Green: ground truth. Red: RF-DETR Medium 'person' (score >= 0.3)",
                (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    out = np.vstack([top, full, bar, crop])
    cv2.imwrite(str(OUT / f"frame{F}_check.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"saved {OUT / f'frame{F}_check.jpg'}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
