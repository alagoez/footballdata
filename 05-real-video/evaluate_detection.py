"""Score the two RF-DETR detection modes against SoccerTrack v2 ground truth (match 117093 clip, 5,976 frames).

Matching: Hungarian assignment on IoU, a match needs IoU >= 0.5 (the usual detection criterion).
Ground truth covers the 22 players only, so detections of referees, substitutes and staff count as
'unmatched detections', not as errors in the usual sense.
Run with the analysis environment:  python 05-real-video/evaluate_detection.py
"""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
GT = "data/soccertrack/mot/117093.txt"
THRESHOLDS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]
HEIGHT_BINS = [0, 30, 45, 60, 90, 1000]
COL = {"whole": "#7FA7D9", "tiled": "#1D3C6E"}
LABEL = {"whole": "Whole frame, one pass", "tiled": "Six tiles + NMS"}


def iou_matrix(a, b):
    """IoU between boxes a (n, 4) and b (m, 4), xyxy."""
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(gt_by_f, det, thr, iou_thr=0.5):
    """Per ground-truth box: matched or not. Returns (matched flags aligned with gt rows, unmatched det count)."""
    d = det[det.score >= thr]
    d_by_f = {f: g[["x1", "y1", "x2", "y2"]].to_numpy() for f, g in d.groupby("frame")}
    flags, unmatched = [], 0
    for f, g in gt_by_f.items():
        db = d_by_f.get(f, np.empty((0, 4)))
        hit = np.zeros(len(g), bool)
        if len(db):
            iou = iou_matrix(g, db)
            r, c = linear_sum_assignment(-iou)
            ok = iou[r, c] >= iou_thr
            hit[r[ok]] = True
            unmatched += len(db) - ok.sum()
        flags.append(hit)
    return np.concatenate(flags), unmatched


def main():
    gt = pd.read_csv(GT, header=None, names=["frame", "id", "x", "y", "w", "h", "a", "b", "c", "d"])
    gt = gt.sort_values(["frame", "id"])
    gt_by_f = {f: np.c_[g.x, g.y, g.x + g.w, g.y + g.h] for f, g in gt.groupby("frame")}
    heights = np.concatenate([g[:, 3] - g[:, 1] for g in gt_by_f.values()])
    n_frames = len(gt_by_f)
    det = {m: pd.read_parquet(f"data/soccertrack/det_{m}.parquet") for m in ("whole", "tiled")}

    curves, by_height = {}, {}
    for m, d in det.items():
        curves[m] = []
        for thr in THRESHOLDS:
            flags, un = match(gt_by_f, d, thr)
            curves[m].append({"threshold": thr, "recall": float(flags.mean()), "unmatched_per_frame": un / n_frames})
        flags, _ = match(gt_by_f, d, 0.3)
        bins = pd.cut(heights, HEIGHT_BINS, right=False)
        by_height[m] = pd.Series(flags).groupby(bins, observed=True).mean()
    hist = pd.Series(heights).groupby(pd.cut(heights, HEIGHT_BINS, right=False), observed=True).size()

    summary = {m: {f"{c['threshold']}": {"recall": round(c["recall"], 4), "unmatched_per_frame": round(c["unmatched_per_frame"], 2)}
                   for c in curves[m]} for m in curves}
    summary["recall_by_box_height_at_0.3"] = {m: {str(k): round(float(v), 4) for k, v in s.items()} for m, s in by_height.items()}
    summary["gt_boxes_by_height"] = {str(k): int(v) for k, v in hist.items()}
    summary["frames"], summary["gt_boxes"] = n_frames, int(len(heights))
    (OUT / "detection_scores.json").write_text(json.dumps(summary, indent=2))
    for m in curves:
        print(m, [(c["threshold"], round(c["recall"], 3), round(c["unmatched_per_frame"], 1)) for c in curves[m]])
    print("recall by box height (px) at score 0.3:")
    print(pd.DataFrame(by_height).assign(gt_boxes=hist).round(3).to_string())

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in curves:
        c = pd.DataFrame(curves[m])
        a1.plot(c.unmatched_per_frame, c.recall * 100, "o-", color=COL[m], label=LABEL[m], lw=1.8, ms=4)
        for _, r in c.iterrows():
            if r.threshold in (0.2, 0.3, 0.5, 0.7):
                a1.annotate(f"{r.threshold:.1f}", (r.unmatched_per_frame, r.recall * 100), xytext=(4, -10),
                            textcoords="offset points", fontsize=7, color=COL[m])
    a1.set_xlabel("Detections with no player per frame (referees, staff, false positives)")
    a1.set_ylabel("Players found (recall, %)")
    a1.set_title("Recall against extra detections, by score threshold", fontsize=11, loc="left")
    a1.legend(frameon=False, fontsize=9)
    x = np.arange(len(hist))
    for k, (m, s) in enumerate(by_height.items()):
        a2.bar(x + (k - 0.5) * 0.4, s.values * 100, 0.4, color=COL[m], label=LABEL[m])
    a2.set_xticks(x, [f"{int(b.left)}–{int(b.right) if b.right < 1000 else ''} px\n({hist.iloc[i] / len(heights):.0%} of boxes)"
                      for i, b in enumerate(hist.index)], fontsize=8)
    a2.set_ylabel("Players found (recall, %), score >= 0.3")
    a2.set_title("Recall by player height in the image", fontsize=11, loc="left")
    a2.legend(frameon=False, fontsize=9)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, f"SoccerTrack v2 match 117093, {n_frames:,} frames, {len(heights):,} player boxes · match = IoU >= 0.5 · "
             "RF-DETR Medium (COCO 'person', not fine-tuned)", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "detection_comparison.png", dpi=200)
    print(f"saved {OUT / 'detection_comparison.png'}")


if __name__ == "__main__":
    main()
