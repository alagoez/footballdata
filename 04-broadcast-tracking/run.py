"""Broadcast-to-pitch tracking with ground truth: a virtual broadcast camera films 3 minutes of Metrica game 2.

1. Camera: fixed position behind the near touchline (35 m back, 20 m up), panning to follow the ball.
2. Calibration: a homography per frame from visible pitch keypoints with 1.5 px detection noise (normalised DLT).
3. Detections: each visible player's foot point with 2 px noise, 8% misses, occasional false positives,
   team from shirt colour with 3% errors; mapped to the pitch through the estimated homography.
4. Tracking: Kalman + Hungarian vs the same tracker without a motion model, scored against the truth.
5. Pitch control: how far the broadcast view (visible players only) and the full pipeline move it from the truth.
Run from the repository root (after 03-tracking/velocity_study.py):  python 04-broadcast-tracking/run.py
"""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "03-tracking"))
import camera as C  # noqa: E402
import defensive_lines as DL  # noqa: E402
import metrica as M  # noqa: E402
import pitch_control as PC  # noqa: E402
from tracker import Tracker  # noqa: E402

OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(11)
START, SECONDS = 6000, 180
TAG = "main"  # set by --holdout
PC_TRACKER = "Kalman, coasting 5 frames"
CAM = np.array([52.5, -35.0, 20.0])
FOCAL = C.IMG_W / 2 / np.tan(np.radians(16))     # 32 degree horizontal field of view
PX_NOISE, KP_NOISE, MISS, FP_RATE, TEAM_ERR = 2.0, 1.5, 0.08, 0.2, 0.03
COL = {0: "#C8102E", 1: "#1D3C6E"}


def pitch_lines():
    L, W = M.L, M.W
    segs = [[(0, 0), (L, 0)], [(L, 0), (L, W)], [(L, W), (0, W)], [(0, W), (0, 0)], [(L / 2, 0), (L / 2, W)]]
    for x0, s in ((0, 1), (L, -1)):
        segs += [[(x0, 13.84), (x0 + s * 16.5, 13.84)], [(x0 + s * 16.5, 13.84), (x0 + s * 16.5, 54.16)],
                 [(x0 + s * 16.5, 54.16), (x0, 54.16)], [(x0, 24.84), (x0 + s * 5.5, 24.84)],
                 [(x0 + s * 5.5, 24.84), (x0 + s * 5.5, 43.16)], [(x0 + s * 5.5, 43.16), (x0, 43.16)]]
    a = np.linspace(0, 2 * np.pi, 60)
    segs.append(list(zip(L / 2 + 9.15 * np.cos(a), W / 2 + 9.15 * np.sin(a))))
    return [np.array(sg) for sg in segs]


def main():
    global START, TAG
    if "--holdout" in sys.argv:            # same settings, a different 3 minutes (second half)
        START, TAG = 80000, "holdout"
    d = M.load(2)
    frames = np.arange(START, START + SECONDS * int(M.FPS))
    gt = np.concatenate([d["home"], d["away"]], axis=1)[frames]              # (n, 26, 2)
    team = np.r_[np.zeros(d["home"].shape[1], int), np.ones(d["away"].shape[1], int)]
    ball = d["ball"][frames]
    v_true = np.load("data/metrica_g2_kalman_v.npy")[frames]

    # --- camera path: pan towards an exponentially smoothed ball position
    target = np.array([52.5, 34.0])
    Hs_true, Hs_est, calib_err, fallback, n_kp = [], [], [], 0, []
    gx, gy = np.meshgrid(np.arange(1, M.L, 2.0), np.arange(1, M.W, 2.0))
    grid = np.c_[gx.ravel(), gy.ravel()]
    H_est = None
    for i in range(len(frames)):
        if not np.isnan(ball[i, 0]):
            target = 0.95 * target + 0.05 * np.array([ball[i, 0], 34 + 0.5 * (ball[i, 1] - 34)])
        Ht = C.ground_homography(C.look_at(CAM, (*target, 0.0), FOCAL))
        uv_k = C.apply_h(Ht, C.KEYPOINTS)
        vis_k = C.visible(uv_k, C.in_front(Ht, C.KEYPOINTS), margin=5)
        n_kp.append(int(vis_k.sum()))
        if C.well_spread(C.KEYPOINTS[vis_k]):
            H_est = C.dlt(C.KEYPOINTS[vis_k], uv_k[vis_k] + rng.normal(scale=KP_NOISE, size=(vis_k.sum(), 2)))
        else:
            fallback += 1                                                     # keep the last good estimate
        Hs_true.append(Ht)
        Hs_est.append(H_est if H_est is not None else Ht)
        uv_g = C.apply_h(Ht, grid)
        in_view = C.visible(uv_g, C.in_front(Ht, grid))
        back = C.apply_h(np.linalg.inv(Hs_est[-1]), uv_g[in_view])
        calib_err.append(np.linalg.norm(back - grid[in_view], axis=1).mean())

    # --- detections, tracking
    trackers = {"Kalman + Hungarian": Tracker(motion="kalman"), "No motion model": Tracker(motion="none"),
                "Kalman, coasting 5 frames": Tracker(motion="kalman", coast=5)}
    outputs = {k: [] for k in trackers}
    vis_mask, det_err, votes, last_lab = [], [], {}, {}
    for i in range(len(frames)):
        Ht, He = Hs_true[i], Hs_est[i]
        uv = C.apply_h(Ht, np.nan_to_num(gt[i], nan=-1e3))
        vis = C.visible(uv, C.in_front(Ht, np.nan_to_num(gt[i], nan=-1e3))) & ~np.isnan(gt[i, :, 0])
        vis_mask.append(vis)
        keep = vis & (rng.random(len(vis)) > MISS)
        det_uv = uv[keep] + rng.normal(scale=PX_NOISE, size=(keep.sum(), 2))
        det_team = np.where(rng.random(keep.sum()) < TEAM_ERR, 1 - team[keep], team[keep])
        n_fp = rng.poisson(FP_RATE)
        fp_uv = np.c_[rng.uniform(0, C.IMG_W, n_fp), rng.uniform(C.IMG_H * 0.3, C.IMG_H, n_fp)]
        all_uv = np.r_[det_uv, fp_uv]
        all_team = np.r_[det_team, rng.integers(0, 2, n_fp)]
        dets = C.apply_h(np.linalg.inv(He), all_uv)
        det_err.extend(np.linalg.norm(dets[:keep.sum()] - gt[i, keep], axis=1))
        for name, tr in trackers.items():
            out = tr.step(dets)
            frame_out = {}
            for tid, v in out.items():
                c = votes.setdefault((name, tid), [0, 0])
                if v[4] >= 0:
                    c[all_team[v[4]]] += 1
                    lab = all_team[v[4]]
                else:
                    lab = last_lab[(name, tid)]
                last_lab[(name, tid)] = lab
                frame_out[tid] = (*v[:4], lab, int(np.argmax(c)))
            outputs[name].append(frame_out)
    vis_mask = np.array(vis_mask)

    # --- scoring against the truth
    def score(out_frames, thresh=2.0):
        matched = total = n_out = 0
        sq, last_id, switches, reentries, last_seen = [], {}, 0, 0, {}
        for i, out in enumerate(out_frames):
            g_idx = np.flatnonzero(vis_mask[i])
            total += len(g_idx)
            n_out += len(out)
            if not out or not len(g_idx):
                continue
            ids = list(out)
            tp = np.array([out[t][:2] for t in ids])
            cost = np.linalg.norm(tp[:, None] - gt[i, g_idx][None], axis=2)
            pairs = []
            taken = set()
            for b, g in enumerate(g_idx):                # 1) keep valid correspondences from the last frame
                t = last_id.get(g)
                if t in out and t not in taken and cost[ids.index(t), b] <= thresh:
                    pairs.append((ids.index(t), b))
                    taken.add(t)
            used_r, used_c = {a for a, _ in pairs}, {b for _, b in pairs}
            free_r = [a for a in range(len(ids)) if a not in used_r]
            free_c = [b for b in range(len(g_idx)) if b not in used_c]
            if free_r and free_c:                       # 2) Hungarian on the rest
                sub = cost[np.ix_(free_r, free_c)]
                for a, b in zip(*linear_sum_assignment(sub)):
                    if sub[a, b] <= thresh:
                        pairs.append((free_r[a], free_c[b]))
            for a, b in pairs:
                matched += 1
                sq.append(cost[a, b] ** 2)
                g = g_idx[b]
                if g in last_id and last_id[g] != ids[a]:
                    # a new identity after the player left the camera view is a re-entry, not a tracker error
                    if vis_mask[last_seen[g] + 1:i, g].all():
                        switches += 1
                    else:
                        reentries += 1
                last_id[g] = ids[a]
                last_seen[g] = i
        minutes = len(out_frames) / M.FPS / 60
        return {"coverage_pct": 100 * matched / total, "precision_pct": 100 * matched / max(n_out, 1),
                "position_rmse_m": float(np.sqrt(np.mean(sq))), "id_switches_per_min": switches / minutes,
                "reentries_per_min": reentries / minutes}

    track_scores = {k: score(v) for k, v in outputs.items()}
    calib = {"mean_error_m": float(np.mean(calib_err)), "p95_error_m": float(np.percentile(calib_err, 95)),
             "fallback_frames_pct": 100 * fallback / len(frames), "median_keypoints": float(np.median(n_kp))}
    vis_count = vis_mask.sum(1)
    view = {"players_visible_mean": float(vis_count.mean()), "players_total": int((~np.isnan(gt[0, :, 0])).sum()),
            "raw_detection_error_m": float(np.sqrt(np.mean(np.square(det_err))))}
    print("calibration:", json.dumps(calib))
    print("view:", json.dumps(view))
    for k, v in track_scores.items():
        print(f"{k:20}", json.dumps({a: round(b, 3) for a, b in v.items()}))

    # --- pitch control: truth vs visible-only vs pipeline, on cells inside the camera view
    poss = DL.possession(d["events"], len(d["frame"]))
    _, _, T = PC.grid()
    K_VIEW, K_NOCOAST, K_COAST, K_TRUEV = ("Camera view only", "Pipeline, no coasting", "Pipeline, 5-frame coasting",
                                           "Coasting pipeline, true velocities")
    errs = {K_VIEW: [], K_NOCOAST: [], K_COAST: [], K_TRUEV: []}

    def tracked(out, a_team):
        pa = np.array([v[:4] for v in out.values() if v[4] == a_team]).reshape(-1, 4)
        pd_ = np.array([v[:4] for v in out.values() if v[4] != a_team]).reshape(-1, 4)
        return pa, pd_

    def nearest_true_v(i, rows):
        dist = np.linalg.norm(rows[:, None, :2] - np.nan_to_num(gt[i], nan=1e6)[None], axis=2)
        return v_true[i][dist.argmin(1)]

    for i in range(0, len(frames), 25):
        att = poss[frames[i]]
        if att is None:
            continue
        a_team = 0 if att == "Home" else 1
        b = ball[i]
        on = ~np.isnan(gt[i, :, 0])
        A = (team == a_team) & on
        D = (team != a_team) & on
        vA, vD = A & vis_mask[i], D & vis_mask[i]
        pa_n, pd_n = tracked(outputs["Kalman + Hungarian"][i], a_team)
        pa_c, pd_c = tracked(outputs[PC_TRACKER][i], a_team)
        if min(vA.sum(), vD.sum(), len(pa_n), len(pd_n), len(pa_c), len(pd_c)) < 2:
            continue                                    # same frames for every variant
        truth = PC.control(gt[i, A], v_true[i, A], gt[i, D], v_true[i, D], b, T)
        cells = C.visible(C.apply_h(Hs_true[i], T), C.in_front(Hs_true[i], T))
        variants = {
            K_VIEW: PC.control(gt[i, vA], v_true[i, vA], gt[i, vD], v_true[i, vD], b, T),
            K_NOCOAST: PC.control(pa_n[:, :2], pa_n[:, 2:], pd_n[:, :2], pd_n[:, 2:], b, T),
            K_COAST: PC.control(pa_c[:, :2], pa_c[:, 2:], pd_c[:, :2], pd_c[:, 2:], b, T),
            K_TRUEV: PC.control(pa_c[:, :2], nearest_true_v(i, pa_c), pd_c[:, :2], nearest_true_v(i, pd_c), b, T),
        }
        for k, v in variants.items():
            errs[k].append(np.abs(v - truth)[cells].mean())
    pc = {k: float(np.mean(v)) for k, v in errs.items()}
    pc["frames"] = len(errs[K_VIEW])
    print("pitch control MAE in view:", json.dumps(pc))
    (OUT / f"results_{TAG}.json").write_text(json.dumps({"calibration": calib, "view": view, "tracking": track_scores,
                                                  "pitch_control_mae_in_view": pc}, indent=2))

    if TAG != "main":
        return
    # --- figure 1: one frame, image plane and pitch
    mid = np.arange(len(frames) // 4, 3 * len(frames) // 4)            # a typical frame: median players in view
    i = int(mid[np.argmin(np.abs(vis_count[mid] - np.median(vis_count)))])
    Ht = Hs_true[i]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    for sg in pitch_lines():
        uv = C.apply_h(Ht, sg)
        ok = C.in_front(Ht, sg)
        a1.plot(uv[ok, 0], uv[ok, 1], color="#999", lw=1)
    uv = C.apply_h(Ht, np.nan_to_num(gt[i], nan=-1e3))
    for tm in (0, 1):
        m = vis_mask[i] & (team == tm)
        a1.scatter(uv[m, 0], uv[m, 1], s=40, color=COL[tm], zorder=3)
    a1.set_xlim(0, C.IMG_W)
    a1.set_ylim(C.IMG_H, 0)
    a1.set_aspect("equal")
    a1.set_title(f"Virtual broadcast frame ({vis_count[i]} of {view['players_total']} players in view)", fontsize=11, loc="left")
    a1.set_xticks([])
    a1.set_yticks([])
    fine = np.c_[np.meshgrid(np.arange(0, M.L + 0.1, 0.5), np.arange(0, M.W + 0.1, 0.5))[0].ravel(),
                 np.meshgrid(np.arange(0, M.L + 0.1, 0.5), np.arange(0, M.W + 0.1, 0.5))[1].ravel()]
    seen = fine[C.visible(C.apply_h(Ht, fine), C.in_front(Ht, fine))]
    hull = ConvexHull(seen)
    for sg in pitch_lines():
        a2.plot(sg[:, 0], sg[:, 1], color="#999", lw=1)
    a2.fill(seen[hull.vertices, 0], seen[hull.vertices, 1], color="#E9EF9F", alpha=0.7, zorder=0,
            label="Pitch area in the camera view")
    for tm in (0, 1):
        m = (team == tm) & ~np.isnan(gt[i, :, 0])
        a2.scatter(gt[i, m, 0], gt[i, m, 1], s=28, facecolors="none", edgecolors=COL[tm], zorder=3)
    for v in outputs["Kalman + Hungarian"][i].values():
        a2.scatter(v[0], v[1], s=12, color=COL[v[4]], zorder=4)
    a2.set_xlim(-5, 110)
    a2.set_ylim(-5, 73)
    a2.set_aspect("equal")
    a2.axis("off")
    a2.set_title("Pitch: truth (rings) and tracked players (dots)", fontsize=11, loc="left")
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / "broadcast_frame.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- figure 2: tracker comparison and pitch-control error
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    names = list(track_scores)
    colors = ["#7FA7D9", "#BBBBBB", "#1D3C6E"]
    short = {"Kalman + Hungarian": "Kalman", "No motion model": "No motion\nmodel", "Kalman, coasting 5 frames": "Kalman +\ncoasting"}
    for ax, key, lab, fmt in ((axes[0], "id_switches_per_min", "ID switches per minute (in view)", "{:.0f}"),
                              (axes[1], "coverage_pct", "Visible players tracked (%)", "{:.1f}")):
        vals = [track_scores[n][key] for n in names]
        ax.bar([short[n] for n in names], vals, color=colors)
        for j, v in enumerate(vals):
            ax.text(j, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_title(lab, fontsize=11, loc="left")
        ax.tick_params(axis="x", labelsize=8)
    axes[1].set_ylim(80, 100)
    pk = [K_VIEW, K_NOCOAST, K_COAST, K_TRUEV]
    labels = ["Camera view\nonly", "Pipeline,\nno coasting", "Pipeline,\ncoasting", "Coasting,\ntrue velocities"]
    vals = [pc[k] for k in pk]
    axes[2].bar(labels, vals, color=["#E9EF9F", "#7FA7D9", "#1D3C6E", "#BBBBBB"])
    for j, v in enumerate(vals):
        axes[2].text(j, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    axes[2].set_title("Pitch-control error in view (mean abs.)", fontsize=11, loc="left")
    axes[2].tick_params(axis="x", labelsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, f"3 minutes of Metrica game 2 filmed by a virtual camera · 2 px detection noise, {MISS:.0%} misses, "
             f"{TEAM_ERR:.0%} team errors · scored against the true tracking", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "pipeline_scores.png", dpi=200)
    print(f"saved figures to {OUT}")


if __name__ == "__main__":
    main()
