"""Does shirt colour cut identity switches? Team probabilities from shirt colour, fed into the Kalman tracker.

1. Team classifier: logistic regression on the square root of the torso Lab histogram (shirt_colour.py).
   Trained on the ground-truth boxes of the first second only (25 frames, 22 players): the job an operator does
   once at kick-off by naming the two teams and the keepers. Three classes: team A, team B, goalkeepers.
2. Every masked detection gets team probabilities from that classifier.
3. The tracker adds w_team x P(different team) to the distance cost (tracker.py). w_team and the memory of the
   track's team estimate are chosen on the first half of the clip, like the motion settings; the second half is
   only used for the final numbers.
4. Ceiling: the same tracker with perfect team labels (each detection takes the team of the nearest ground-truth
   player within 1.5 m) shows how much any team signal could buy.
5. Half the switches are fragmentation: a track is lost and a new one is born. Offline tracklet stitching links
   a lost track's end to a later track's start (gap, reachable distance, same team); settings chosen on the first half.

Run with the analysis environment, after shirt_colour.py and tune_tracker.py:
    python 05-real-video/team_tracking.py
"""
from itertools import product
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "04-broadcast-tracking"))
import track_and_score as T  # noqa: E402
from tracker import Tracker  # noqa: E402

OUT = HERE / "outputs"
HCOLS = [f"h{i}" for i in range(48)]
LABEL_FRAMES = 25          # one second of labels at kick-off
# Teams read off the ground-truth ids by their shirt colour (blue / white / the two keepers); see README.
TEAM = {**{i: 0 for i in (4, 5, 11, 12, 13, 15, 18, 19, 20, 21)},
        **{i: 1 for i in (1, 3, 7, 8, 9, 10, 14, 16, 17, 22)}, 2: 2, 6: 2}


def features(df):
    return np.sqrt(np.nan_to_num(df[HCOLS].to_numpy(), nan=1 / 48))


def load():
    pix, pitch = T.keypoints()
    f2p = T.spline(pix, pitch, 0.0)
    gt = pd.read_parquet("data/soccertrack/colour_gt.parquet").sort_values(["frame", "id"]).reset_index(drop=True)
    gt[["px", "py"]] = f2p(T.boxes_to_feet(gt))
    gt["team"] = gt.id.map(TEAM)
    det = pd.read_parquet("data/soccertrack/colour_det.parquet")
    det[["px", "py"]] = f2p(T.boxes_to_feet(det))
    far = pix[pitch[:, 1] == 0]
    far = far[np.argsort(far[:, 0])]
    feet = T.boxes_to_feet(det)
    keep = (det.px.between(-T.MARGIN, T.L + T.MARGIN) & det.py.between(-T.MARGIN, T.W + T.MARGIN)
            & (feet[:, 1] >= np.interp(feet[:, 0], far[:, 0], far[:, 1]) - 8))
    return gt, det[keep].reset_index(drop=True)


def nearest_gt_team(gt, det, radius=1.5):
    """For each detection: team of the matched ground-truth player within `radius` m, else -1."""
    out = np.full(len(det), -1)
    gby = dict(tuple(gt.groupby("frame")))
    for f, d in det.groupby("frame"):
        g = gby.get(f)
        if g is None:
            continue
        c = np.linalg.norm(d[["px", "py"]].to_numpy()[:, None] - g[["px", "py"]].to_numpy()[None], axis=2)
        r, cc = linear_sum_assignment(c)
        ok = c[r, cc] <= radius
        out[d.index[r[ok]]] = g.team.to_numpy()[cc[ok]]
    return out


def stitch(outs, track_probs, max_gap_s=2.0, speed=7.0, slack=1.0, w_team=2.0):
    """Offline tracklet stitching: link the end of a lost track to the start of a track born later.

    Candidate pair (a ends, b starts after it): gap <= max_gap_s and distance <= slack + speed x gap. Cost =
    distance + w_team x P(different team); Hungarian over all ends and starts, so each track gets at most one
    successor and one predecessor and chains form by themselves. Needs the whole clip, so it is an analysis-time
    step, not a live one. Returns the outputs with ids relabelled to the chain's first id."""
    first, last = {}, {}
    for f, out in enumerate(outs):
        for t, v in out.items():
            first.setdefault(t, (f, np.array(v[:2])))
            last[t] = (f, np.array(v[:2]))
    ids = list(first)
    ends = np.array([last[t][0] for t in ids])
    starts = np.array([first[t][0] for t in ids])
    gap = (starts[None, :] - ends[:, None]) / T.FPS
    dist = np.linalg.norm(np.array([first[t][1] for t in ids])[None] - np.array([last[t][1] for t in ids])[:, None], axis=2)
    P = np.array([track_probs[t] for t in ids])
    cost = dist + w_team * (1 - P @ P.T)
    bad = (gap <= 0) | (gap > max_gap_s) | (dist > slack + speed * gap)
    cost[bad] = 1e6
    succ = {}
    for a, b in zip(*linear_sum_assignment(cost)):
        if cost[a, b] < 1e6:
            succ[ids[a]] = ids[b]
    root = {}
    for t in sorted(ids, key=lambda t: first[t][0]):
        root.setdefault(t, t)
        if t in succ:
            root[succ[t]] = root[t]
    return [{root[t]: v for t, v in out.items()} for out in outs]


def run(gt, det, probs, frames, stitch_kw=None, **kw):
    sel = det.frame.isin(frames).to_numpy()
    d, p = det[sel].reset_index(drop=True), probs[sel]
    by_f = {f: (g[["px", "py"]].to_numpy(), p[g.index.to_numpy()]) for f, g in d.groupby("frame")}
    gsel = gt[gt.frame.isin(frames)]
    gt_xy = [g[["px", "py"]].to_numpy() for _, g in gsel.groupby("frame")]
    gt_team = [g.team.to_numpy() for _, g in gsel.groupby("frame")]
    tr = Tracker(**kw)
    empty = (np.empty((0, 2)), np.empty((0, probs.shape[1])))
    outs, acc = [], {}
    for f in frames:
        dets, p_f = by_f.get(f, empty)
        out = tr.step(dets, p_f)
        for t, v in out.items():
            if v[4] >= 0:
                acc.setdefault(t, []).append(p_f[int(v[4])])
        outs.append(out)
    if stitch_kw is not None:
        track_probs = {t: np.mean(acc[t], axis=0) if t in acc else np.full(probs.shape[1], 1 / probs.shape[1])
                       for o in outs for t in o}
        outs = stitch(outs, track_probs, **stitch_kw)
    return T.score(outs, gt_xy, gt_team=gt_team)


def main():
    gt, det = load()
    frames = np.sort(gt.frame.unique())
    tune, test = frames[: len(frames) // 2], frames[len(frames) // 2:]

    # 1. classifier from one second of labels
    lab = gt.frame < LABEL_FRAMES
    clf = LogisticRegression(alpha=0.1, max_iter=3000).fit(features(gt[lab]), gt.team[lab])
    g_test = gt.frame.isin(test)
    acc_gt = float((clf.predict(features(gt[g_test])) == gt.team[g_test]).mean())
    probs = clf.predict_proba(features(det))
    probs[det.L.isna().to_numpy()] = 1 / 3
    det_team = nearest_gt_team(gt, det)
    m = (det_team >= 0) & det.frame.isin(test).to_numpy()
    acc_det = float((probs[m].argmax(1) == det_team[m]).mean())
    classifier = {"label_frames": LABEL_FRAMES, "accuracy_gt_boxes_second_half": acc_gt,
                  "accuracy_matched_detections_second_half": acc_det,
                  "non_player_detections_share": float((det_team < 0).mean())}
    print("classifier:", json.dumps({k: round(v, 3) for k, v in classifier.items()}))

    oracle = np.full((len(det), 3), 1 / 3)
    oracle[det_team >= 0] = np.eye(3)[det_team[det_team >= 0]]

    # 2. tune the team weight on the first half, with the motion settings already chosen there
    motion = json.loads((OUT / "tracker_tuning.json").read_text())["chosen"]
    base = dict(motion="kalman", coast=5, **motion)
    rows = []
    for w, mem in product([0.0, 0.5, 1.0, 2.0, 4.0], [0.05, 0.2]):
        if w == 0 and mem != 0.05:
            continue
        s = run(gt, det, probs, tune, w_team=w, team_memory=mem, **base)
        rows.append(dict(w_team=w, team_memory=mem, **s))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    tab = pd.DataFrame(rows)
    ok = tab[tab.coverage_pct >= tab.coverage_pct.max() - 1.0]
    best = ok.sort_values("id_switches_per_min").iloc[0]
    team_params = dict(w_team=float(best.w_team), team_memory=float(best.team_memory))
    print("chosen on the first half:", team_params)

    # stitching settings, also on the first half (team weight 0 = position only)
    srows = []
    for gap_s, speed, ws in product([1.0, 2.0, 4.0], [4.0, 7.0], [0.0, 2.0]):
        kw = dict(max_gap_s=gap_s, speed=speed, w_team=ws)
        s_ = run(gt, det, probs, tune, stitch_kw=kw, **base, **team_params)
        srows.append(dict(**kw, **s_))
        print({k: round(v, 3) for k, v in srows[-1].items()}, flush=True)
    stab = pd.DataFrame(srows)
    sok = stab[stab.coverage_pct >= stab.coverage_pct.max() - 1.0]
    sbest = sok.sort_values("id_switches_per_min").iloc[0]
    stitch_params = dict(max_gap_s=float(sbest.max_gap_s), speed=float(sbest.speed), w_team=float(sbest.w_team))
    print("stitching chosen on the first half:", stitch_params)

    # 3. final numbers on the second half
    final = {"Kalman, position only": run(gt, det, probs, test, **base),
             "Kalman + shirt colour": run(gt, det, probs, test, **base, **team_params),
             "Kalman + perfect team labels": run(gt, det, oracle, test, **base, **team_params),
             "Kalman + shirt colour + stitching": run(gt, det, probs, test, stitch_kw=stitch_params, **base, **team_params),
             "Stitching, position only": run(gt, det, probs, test, stitch_kw={**stitch_params, "w_team": 0.0}, **base)}
    for k, v in final.items():
        print(f"{k:30}", json.dumps({a: round(b, 3) for a, b in v.items()}))
    (OUT / "team_tracking.json").write_text(json.dumps(
        {"classifier": classifier, "tuning_grid": rows, "chosen": team_params, "stitching_grid": srows,
         "stitching_chosen": stitch_params, "test_second_half": final}, indent=2))

    # figure: all switches vs cross-team switches, and coverage
    names = ["Kalman, position only", "Kalman + shirt colour", "Kalman + perfect team labels",
             "Kalman + shirt colour + stitching"]
    short = ["Position\nonly", "+ shirt\ncolour", "+ perfect\nteam labels", "+ shirt colour\n+ stitching"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    allsw = [final[n]["id_switches_per_min"] for n in names]
    cross = [final[n]["cross_team_switches_per_min"] for n in names]
    axes[0].bar(short, allsw, color="#BBBBBB", label="All switches")
    axes[0].bar(short, cross, color="#C8102E", label="Track jumped to the other team")
    for j, (a, c) in enumerate(zip(allsw, cross)):
        axes[0].text(j, a, f"{a:.0f}", ha="center", va="bottom", fontsize=9)
        axes[0].text(j, c, f"{c:.0f}", ha="center", va="bottom", fontsize=9, color="white" if c > 8 else "#C8102E")
    axes[0].set_title("Identity switches per minute (last 2 min)", fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    cov = [final[n]["coverage_pct"] for n in names]
    axes[1].bar(short, cov, color=["#BBBBBB", "#7FA7D9", "#7FA7D9", "#1D3C6E"])
    for j, v in enumerate(cov):
        axes[1].text(j, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylim(80, 100)
    axes[1].set_title("Players tracked within 2 m (%, last 2 min)", fontsize=10, loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.text(0.01, 0.01, f"SoccerTrack v2 match 117093 · team classifier trained on the first second "
             f"({acc_det:.1%} correct on matched detections, second half) · data CC BY 4.0", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "team_tracking.png", dpi=200)
    print(f"saved {OUT / 'team_tracking.png'}")


if __name__ == "__main__":
    main()
