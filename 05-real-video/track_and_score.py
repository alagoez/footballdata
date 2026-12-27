"""Real video: pitch mask, image-to-pitch mapping, Kalman tracking, scored against SoccerTrack v2 ground truth.

1. Mapping: a thin-plate spline from the 65 labelled pitch keypoints (pixel -> metres). The panorama is stitched
   from several cameras, so one homography does not fit it; the spline bends with the stitching.
2. Mask: detections whose foot point lies outside the pitch outline (from the same keypoints, +1.5 m margin) are dropped.
3. Tracking: the tracker from 04-broadcast-tracking, on tiled RF-DETR detections (score >= 0.3) in metres,
   with settings chosen on the first 2 minutes (tune_tracker.py, run it first).
4. Scoring: on the last 2 minutes only; ground-truth boxes mapped through the same spline, CLEAR-MOT-style within 2 m.
Run with the analysis environment (after detect.py):  python 05-real-video/track_and_score.py
"""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "04-broadcast-tracking"))
from tracker import Tracker  # noqa: E402

OUT = HERE / "outputs"
KP = "data/soccertrack/raw/117093/117093_keypoints.json"
GT = "data/soccertrack/mot/117093.txt"
FPS, L, W, SCORE, MARGIN = 25.0, 105.0, 68.0, 0.3, 1.5


def keypoints():
    k = json.load(open(KP))
    pitch = np.array([tuple(map(float, s.strip("()").split(","))) for s in k])
    pix = np.array(list(k.values()), float)
    return pix, pitch


def spline(pix, pitch, smoothing=1.0):
    return RBFInterpolator(pix, pitch, kernel="thin_plate_spline", smoothing=smoothing)


def loo_error(pix, pitch, smoothing):
    errs = []
    for i in range(len(pix)):
        m = np.arange(len(pix)) != i
        errs.append(np.linalg.norm(spline(pix[m], pitch[m], smoothing)(pix[i:i + 1])[0] - pitch[i]))
    return np.array(errs)


def boxes_to_feet(df, cols=("x1", "y1", "x2", "y2")):
    x1, y1, x2, y2 = (df[c].to_numpy() for c in cols)
    return np.c_[(x1 + x2) / 2, y2]


def score(out_frames, gt_xy, thresh=2.0, gt_team=None):
    """CLEAR-MOT-style: keep last frame's valid correspondences, Hungarian for the rest.
    With gt_team (per frame, team of each ground-truth box), a switch counts as cross-team when the new track
    was last matched to a player of the other team. A switch "to a new track" means the player's identity moved
    to a track that had never been matched before: the old track was lost and a fresh one was born (fragmentation),
    rather than two existing tracks swapping players."""
    matched = total = n_out = 0
    sq, last_id, switches, cross, track_team, fresh, seen = [], {}, 0, 0, {}, 0, set()
    for f, out in enumerate(out_frames):
        g = gt_xy[f]
        total += len(g)
        n_out += len(out)
        if not out:
            continue
        ids = list(out)
        tp = np.array([out[t][:2] for t in ids])
        cost = np.linalg.norm(tp[:, None] - g[None], axis=2)
        pairs, taken = [], set()
        for b in range(len(g)):
            t = last_id.get(b)
            if t in out and t not in taken and cost[ids.index(t), b] <= thresh:
                pairs.append((ids.index(t), b))
                taken.add(t)
        fr = [a for a in range(len(ids)) if a not in {p[0] for p in pairs}]
        fc = [b for b in range(len(g)) if b not in {p[1] for p in pairs}]
        if fr and fc:
            sub = cost[np.ix_(fr, fc)]
            for a, b in zip(*linear_sum_assignment(sub)):
                if sub[a, b] <= thresh:
                    pairs.append((fr[a], fc[b]))
        for a, b in pairs:
            matched += 1
            sq.append(cost[a, b] ** 2)
            if b in last_id and last_id[b] != ids[a]:
                switches += 1
                fresh += ids[a] not in seen
                if gt_team is not None and ids[a] in track_team and track_team[ids[a]] != gt_team[f][b]:
                    cross += 1
            last_id[b] = ids[a]
            seen.add(ids[a])
            if gt_team is not None:
                track_team[ids[a]] = gt_team[f][b]
    minutes = len(out_frames) / FPS / 60
    res = {"coverage_pct": 100 * matched / total, "unmatched_tracks_per_frame": (n_out - matched) / len(out_frames),
           "position_rmse_m": float(np.sqrt(np.mean(sq))), "id_switches_per_min": switches / minutes}
    res["switches_to_new_track_per_min"] = fresh / minutes
    if gt_team is not None:
        res["cross_team_switches_per_min"] = cross / minutes
    return res


def main():
    pix, pitch = keypoints()
    errs = {s: loo_error(pix, pitch, s) for s in (0.0, 1.0, 10.0)}
    smooth = min(errs, key=lambda s: np.median(errs[s]))
    to_pitch = spline(pix, pitch, smooth)
    calib = {"keypoints": len(pix), "smoothing": smooth,
             "loo_median_m": float(np.median(errs[smooth])), "loo_p90_m": float(np.percentile(errs[smooth], 90))}
    print("calibration:", json.dumps(calib))

    gt = pd.read_csv(GT, header=None, names=["frame", "id", "x", "y", "w", "h", "a", "b", "c", "d"])
    gt = gt.assign(x1=gt.x, y1=gt.y, x2=gt.x + gt.w, y2=gt.y + gt.h).sort_values(["frame", "id"])
    gt["px"], gt["py"] = to_pitch(boxes_to_feet(gt)).T
    frames = np.sort(gt.frame.unique())
    gt_xy = [g[["px", "py"]].to_numpy() for _, g in gt.groupby("frame")]

    det = pd.read_parquet("data/soccertrack/det_tiled.parquet")
    det = det[det.score >= SCORE].copy()
    det["px"], det["py"] = to_pitch(boxes_to_feet(det)).T
    inside = det.px.between(-MARGIN, L + MARGIN) & det.py.between(-MARGIN, W + MARGIN)
    # The spline extrapolates outside the keypoints' hull; also require the foot to be below the far touchline
    # in the image (stands and trees sit above it), using the far-touchline keypoints.
    far = pix[pitch[:, 1] == 0]
    far = far[np.argsort(far[:, 0])]
    feet = boxes_to_feet(det)
    far_v = np.interp(feet[:, 0], far[:, 0], far[:, 1])
    inside &= feet[:, 1] >= far_v - 8
    det_in = det[inside]
    mask = {"detections_per_frame_before": len(det) / len(frames), "detections_per_frame_after": len(det_in) / len(frames)}

    # player recall before and after the mask (pitch distance <= 1.5 m to an unused detection)
    def recall(d):
        by_f = {f: g[["px", "py"]].to_numpy() for f, g in d.groupby("frame")}
        hit = 0
        for f, g in zip(frames, gt_xy):
            dd = by_f.get(f, np.empty((0, 2)))
            if len(dd):
                c = np.linalg.norm(g[:, None] - dd[None], axis=2)
                r, cc = linear_sum_assignment(c)
                hit += (c[r, cc] <= 1.5).sum()
        return hit / sum(len(g) for g in gt_xy)
    mask["recall_before"], mask["recall_after"] = recall(det), recall(det_in)
    mask["extra_per_frame_after"] = mask["detections_per_frame_after"] - 22 * mask["recall_after"]
    print("mask:", json.dumps({k: round(v, 3) for k, v in mask.items()}))

    # Tracker settings were chosen on the first half of the clip (tune_tracker.py); score the second half only.
    chosen = json.loads((OUT / "tracker_tuning.json").read_text())["chosen"]
    trackers = {"No motion model": Tracker(motion="none", coast=5, gate_m=chosen["gate_m"]),
                "Kalman (simulation settings)": Tracker(motion="kalman", coast=5),
                "Kalman (tuned on first half)": Tracker(motion="kalman", coast=5, **chosen)}
    test = frames[len(frames) // 2:]
    gt_xy = gt_xy[len(frames) // 2:]
    by_f = {f: g[["px", "py"]].to_numpy() for f, g in det_in.groupby("frame")}
    outputs = {k: [] for k in trackers}
    for f in test:
        d = by_f.get(f, np.empty((0, 2)))
        for k, tr in trackers.items():
            outputs[k].append(tr.step(d))
    scores = {k: score(v, gt_xy) for k, v in outputs.items()}
    for k, v in scores.items():
        print(f"{k:26}", json.dumps({a: round(b, 3) for a, b in v.items()}))
    (OUT / "tracking_scores.json").write_text(json.dumps({"calibration": calib, "mask": mask, "tracking": scores}, indent=2))

    # figure: calibration error, the mask's effect, and the trackers
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    axes[0].bar(["Before mask", "After mask"], [mask["detections_per_frame_before"], mask["detections_per_frame_after"]],
                color=["#BBBBBB", "#1D3C6E"])
    axes[0].axhline(22, color="#C8102E", ls="--", lw=1)
    axes[0].text(1.45, 22.4, "22 players", color="#C8102E", fontsize=8, ha="right")
    for j, v in enumerate([mask["detections_per_frame_before"], mask["detections_per_frame_after"]]):
        axes[0].text(j, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_title(f"Detections per frame (recall {mask['recall_before']:.1%} → {mask['recall_after']:.1%})", fontsize=10, loc="left")
    names = list(scores)
    short = ["No motion\nmodel", "Kalman,\nsim. settings", "Kalman,\ntuned"]
    cols = ["#BBBBBB", "#7FA7D9", "#1D3C6E"]
    for ax, key, lab, fmt in ((axes[1], "id_switches_per_min", "Identity switches per minute (last 2 min)", "{:.0f}"),
                              (axes[2], "coverage_pct", "Players tracked within 2 m (%, last 2 min)", "{:.1f}")):
        vals = [scores[n][key] for n in names]
        ax.bar(short, vals, color=cols)
        for j, v in enumerate(vals):
            ax.text(j, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_title(lab, fontsize=10, loc="left")
    axes[2].set_ylim(80, 100)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.text(0.01, 0.01, f"SoccerTrack v2 match 117093, 4-minute clip · RF-DETR Medium, six tiles, score >= {SCORE} · "
             f"keypoint spline: median leave-one-out error {calib['loo_median_m']:.2f} m · data CC BY 4.0", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "tracking_scores.png", dpi=200)
    print(f"saved {OUT / 'tracking_scores.png'}")


if __name__ == "__main__":
    main()
