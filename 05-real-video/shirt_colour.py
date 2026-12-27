"""Shirt colour for every detection and every ground-truth box: one pass over the video.

Players are 15-30 px wide in this 4096 px panorama, so a learned re-identification embedding has little to work
with. Shirt colour is what a human uses at this scale. For each box we take the torso (20-50% of the height,
middle 60% of the width), drop grass pixels (green hue, enough saturation), and keep the median colour in CIE Lab
plus the number of pixels that survived, and a coarse 3x4x4 Lab histogram (48 bins): a median blurs a white
shirt in shadow towards blue, a histogram keeps both parts. Lab is used because its distances roughly follow
perceived colour.

Run with the CV environment (OpenCV):  .venv-cv/Scripts/python 05-real-video/shirt_colour.py
Writes data/soccertrack/colour_det.parquet and colour_gt.parquet (same rows as the inputs, plus L, a, b, n_px, h0-h47).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

VIDEO = "data/soccertrack/mot/clips/117093.mp4"
GT = "data/soccertrack/mot/117093.txt"
DET = "data/soccertrack/det_tiled.parquet"
OUT = Path("data/soccertrack")
SCORE = 0.3
NBINS = 48
HCOLS = [f"h{i}" for i in range(NBINS)]


def torso_colour(lab, hsv, x1, y1, x2, y2):
    h, w = y2 - y1, x2 - x1
    ya, yb = int(y1 + 0.20 * h), int(np.ceil(y1 + 0.50 * h))
    xa, xb = int(x1 + 0.20 * w), int(np.ceil(x2 - 0.20 * w))
    ya, xa = max(ya, 0), max(xa, 0)
    yb, xb = min(yb, lab.shape[0]), min(xb, lab.shape[1])
    if yb <= ya or xb <= xa:
        return np.r_[np.nan, np.nan, np.nan, 0, np.full(NBINS, np.nan)]
    hs = hsv[ya:yb, xa:xb].reshape(-1, 3)
    px = lab[ya:yb, xa:xb].reshape(-1, 3)
    # OpenCV hue is 0-180; grass sits around 35-85 with moderate saturation
    grass = (hs[:, 0] >= 35) & (hs[:, 0] <= 85) & (hs[:, 1] >= 60)
    px = px[~grass]
    if len(px) < 4:
        return np.r_[np.nan, np.nan, np.nan, len(px), np.full(NBINS, np.nan)]
    L, a, b = np.median(px, axis=0)
    # coarse Lab histogram: 3 lightness x 4 x 4 chroma bins, normalised to sum 1
    hist, _ = np.histogramdd(px.astype(float), bins=(3, 4, 4), range=((0, 256), (64, 192), (64, 192)))
    return np.r_[L * 100 / 255, a - 128, b - 128, len(px), hist.ravel() / len(px)]   # OpenCV 8-bit Lab -> CIE


def main():
    gt = pd.read_csv(GT, header=None, names=["frame", "id", "x", "y", "w", "h", "a", "b", "c", "d"])
    gt = gt.assign(x1=gt.x, y1=gt.y, x2=gt.x + gt.w, y2=gt.y + gt.h)[["frame", "id", "x1", "y1", "x2", "y2"]]
    det = pd.read_parquet(DET)
    det = det[det.score >= SCORE].reset_index(drop=True)
    tables = {"gt": gt, "det": det}
    groups = {k: dict(tuple(v.groupby("frame"))) for k, v in tables.items()}
    results = {k: np.full((len(v), 4 + NBINS), np.nan) for k, v in tables.items()}

    cap = cv2.VideoCapture(VIDEO)
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for k in tables:
            g = groups[k].get(f)
            if g is None:
                continue
            for idx, r in zip(g.index, g[["x1", "y1", "x2", "y2"]].to_numpy()):
                results[k][idx] = torso_colour(lab, hsv, *r)
        f += 1
        if f % 1000 == 0:
            print(f"frame {f}", flush=True)
    cap.release()
    print(f"read {f} frames")
    for k, v in tables.items():
        out = v.copy()
        out[["L", "a", "b", "n_px", *HCOLS]] = results[k]
        out.to_parquet(OUT / f"colour_{k}.parquet")
        print(k, len(out), "rows,", int(out.L.isna().sum()), "without colour")


if __name__ == "__main__":
    main()
