"""Run RF-DETR Medium 'person' detection on every frame of the SoccerTrack v2 clip, two ways.

whole: the full 4096 x 1080 frame in one pass (the model resizes it to its input resolution).
tiled: six overlapping 1100 x 1080 tiles (stride 768 px), boxes cut by an inner tile edge dropped,
       then class-agnostic NMS (IoU 0.5) across tiles.
Detections down to score 0.2 are kept so that thresholds can be compared later.
Run with the CV environment:  .venv-cv/Scripts/python 05-real-video/detect.py
"""
import time
import warnings

import cv2
import numpy as np
import pandas as pd
import torch
from rfdetr import RFDETRMedium
from torchvision.ops import nms

warnings.filterwarnings("ignore")
CLIP = "data/soccertrack/mot/clips/117093.mp4"
OUT = "data/soccertrack/det_{}.parquet"
TILE_W, STRIDE, MIN_SCORE, PERSON = 1100, 768, 0.2, 1


def tiles(width):
    xs = list(range(0, width - TILE_W + 1, STRIDE))
    if xs[-1] + TILE_W < width:
        xs.append(width - TILE_W)
    return xs


def tiled_detect(model, rgb, xs):
    res = model.predict([rgb[:, x:x + TILE_W] for x in xs], threshold=MIN_SCORE)
    boxes, scores = [], []
    W = rgb.shape[1]
    for x, d in zip(xs, res):
        d = d[d.class_id == PERSON]
        for (x1, y1, x2, y2), s in zip(d.xyxy, d.confidence):
            cut_left = x > 0 and x1 <= 3
            cut_right = x + TILE_W < W and x2 >= TILE_W - 3
            if cut_left or cut_right:                       # partial box at an inner edge: another tile has it whole
                continue
            boxes.append([x1 + x, y1, x2 + x, y2])
            scores.append(s)
    if not boxes:
        return np.empty((0, 4)), np.empty(0)
    b, s = torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores, dtype=torch.float32)
    keep = nms(b, s, 0.5).numpy()
    return b.numpy()[keep], s.numpy()[keep]


def main():
    model = RFDETRMedium()
    rows = {"whole": [], "tiled": []}
    cap = cv2.VideoCapture(CLIP)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    xs = None
    t0 = time.time()
    for f in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        xs = xs or tiles(rgb.shape[1])
        d = model.predict(rgb, threshold=MIN_SCORE)
        d = d[d.class_id == PERSON]
        rows["whole"] += [(f, *b, s) for b, s in zip(d.xyxy, d.confidence)]
        b, s = tiled_detect(model, rgb, xs)
        rows["tiled"] += [(f, *bb, ss) for bb, ss in zip(b, s)]
        if f % 250 == 0:
            el = time.time() - t0
            print(f"frame {f}/{n}  {el / 60:.1f} min elapsed, ~{el / (f + 1) * (n - f - 1) / 60:.0f} min left", flush=True)
    cap.release()
    for k, r in rows.items():
        pd.DataFrame(r, columns=["frame", "x1", "y1", "x2", "y2", "score"]).to_parquet(OUT.format(k), index=False)
        print(f"saved {OUT.format(k)}: {len(r)} detections")


if __name__ == "__main__":
    main()
