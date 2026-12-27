"""Choose tracker noise settings on the first half of the clip, report them on the untouched second half.

Grid: measurement noise (m), process noise (m/s^2) and gate (m). Selection: fewest identity switches per minute
on frames 0-2987 among settings that keep coverage within 1 point of the best. Run with the analysis environment.
"""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "04-broadcast-tracking"))
import track_and_score as T  # noqa: E402
from tracker import Tracker  # noqa: E402


def load():
    pix, pitch = T.keypoints()
    f2p = T.spline(pix, pitch, 0.0)
    gt = pd.read_csv(T.GT, header=None, names=["frame", "id", "x", "y", "w", "h", "a", "b", "c", "d"]).sort_values(["frame", "id"])
    gt = gt.assign(x1=gt.x, y1=gt.y, x2=gt.x + gt.w, y2=gt.y + gt.h)
    gt[["px", "py"]] = f2p(T.boxes_to_feet(gt))
    det = pd.read_parquet("data/soccertrack/det_tiled.parquet")
    det = det[det.score >= T.SCORE].copy()
    det[["px", "py"]] = f2p(T.boxes_to_feet(det))
    far = pix[pitch[:, 1] == 0]
    far = far[np.argsort(far[:, 0])]
    feet = T.boxes_to_feet(det)
    keep = (det.px.between(-T.MARGIN, T.L + T.MARGIN) & det.py.between(-T.MARGIN, T.W + T.MARGIN)
            & (feet[:, 1] >= np.interp(feet[:, 0], far[:, 0], far[:, 1]) - 8))
    return gt, det[keep]


def run(gt, det, frames, **kw):
    by_f = {f: g[["px", "py"]].to_numpy() for f, g in det[det.frame.isin(frames)].groupby("frame")}
    gt_xy = [g[["px", "py"]].to_numpy() for _, g in gt[gt.frame.isin(frames)].groupby("frame")]
    tr = Tracker(**kw)
    outs = [tr.step(by_f.get(f, np.empty((0, 2)))) for f in frames]
    return T.score(outs, gt_xy)


def main():
    gt, det = load()
    frames = np.sort(gt.frame.unique())
    tune, test = frames[: len(frames) // 2], frames[len(frames) // 2:]
    grid = list(product([0.3, 0.6, 1.0], [1.0, 3.0], [1.5, 2.5]))
    rows = []
    for sm, sa, gate in grid:
        s = run(gt, det, tune, motion="kalman", coast=5, sigma_meas=sm, sigma_acc=sa, gate_m=gate)
        rows.append(dict(sigma_meas=sm, sigma_acc=sa, gate=gate, **s))
        print(rows[-1], flush=True)
    tab = pd.DataFrame(rows)
    ok = tab[tab.coverage_pct >= tab.coverage_pct.max() - 1.0]
    best = ok.sort_values("id_switches_per_min").iloc[0]
    params = dict(sigma_meas=float(best.sigma_meas), sigma_acc=float(best.sigma_acc), gate_m=float(best.gate))
    print("chosen on the first half:", params)
    final = {
        "No motion model (defaults)": run(gt, det, test, motion="none"),
        "Kalman (simulation defaults)": run(gt, det, test, motion="kalman", coast=5),
        "Kalman (tuned on first half)": run(gt, det, test, motion="kalman", coast=5, **params),
        "No motion model (same gate)": run(gt, det, test, motion="none", coast=5, gate_m=params["gate_m"]),
    }
    for k, v in final.items():
        print(f"{k:32}", {a: round(b, 3) for a, b in v.items()})
    out = {"tuning_grid": rows, "chosen": params, "test_second_half": final,
           "frames_tune": [int(tune[0]), int(tune[-1])], "frames_test": [int(test[0]), int(test[-1])]}
    (HERE / "outputs" / "tracker_tuning.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
