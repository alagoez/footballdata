"""Which velocity estimate should feed pitch control? Three tests on Metrica sample game 2.

1. Noise: how far raw positions sit from a local polynomial fit, an estimate of measurement noise.
2. Synthetic runs with known true speed: speed error of finite differences, Savitzky-Golay and the Kalman smoother.
3. Gaps: hide 1-3 s of real, observed tracking and reconstruct it with linear interpolation or the Kalman smoother.
Run from the repository root:  python 03-tracking/velocity_study.py
"""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import filters as F  # noqa: E402
import metrica as M  # noqa: E402

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)
FPS = M.FPS
COL = {"Finite difference": "#BBBBBB", "Savitzky-Golay": "#7FA7D9", "Kalman + RTS": "#1D3C6E"}


def speed(v):
    return np.linalg.norm(v, axis=-1)


def synthetic(n_tracks=40, seconds=120):
    """Players moving with smoothly varying acceleration (std ~2 m/s^2) and speed capped at 9.5 m/s."""
    n = int(seconds * FPS)
    white = rng.normal(size=(n, n_tracks, 2))
    k = np.exp(-np.arange(0, 1.0, 1 / FPS) / 0.25)          # 0.25 s correlation time
    acc = np.apply_along_axis(lambda s: np.convolve(s, k / np.sqrt((k ** 2).sum()), "same"), 0, white) * 2.0
    v = np.zeros((n, n_tracks, 2))
    for t in range(1, n):
        v[t] = v[t - 1] * 0.995 + acc[t] / FPS               # mild drag keeps speeds realistic
        s = speed(v[t])[:, None]
        v[t] = np.where(s > 9.5, v[t] / s * 9.5, v[t])
    p = np.cumsum(v / FPS, axis=0) + rng.uniform([0, 0], [M.L, M.W], size=(n_tracks, 2))
    return p, v


def main():
    d = M.load(2)
    real = np.concatenate([d["home"], d["away"]], axis=1)

    # 1. measurement noise from the residual to a 0.5 s quadratic fit
    sg_p, _ = F.savitzky_golay(real, FPS, 0.5, 2)
    resid = (real - sg_p)[~np.isnan(sg_p)]
    sigma = float(np.std(resid))
    print(f"1. residual to a 0.5 s quadratic fit: {sigma * 100:.1f} cm (per axis)")

    # 2. synthetic test with known speeds; noise at the level measured above
    p_true, v_true = synthetic()
    noisy = p_true + rng.normal(scale=sigma, size=p_true.shape)
    s_true = speed(v_true)
    results = {}
    sa_grid = [1, 2, 3, 5, 8]
    kal = {sa: F.kalman_smoother(noisy, FPS, sigma_meas=sigma, sigma_acc=sa)[1] for sa in sa_grid}
    kal_rmse = {sa: float(np.sqrt(np.nanmean((speed(v) - s_true) ** 2))) for sa, v in kal.items()}
    best_sa = min(kal_rmse, key=kal_rmse.get)
    estimates = {"Finite difference": F.finite_difference(noisy, FPS)[1],
                 "Savitzky-Golay": F.savitzky_golay(noisy, FPS, 0.5, 2)[1],
                 "Kalman + RTS": kal[best_sa]}
    for name, v in estimates.items():
        err = speed(v) - s_true
        results[name] = {"speed_rmse_m_s": float(np.sqrt(np.nanmean(err ** 2))),
                         "p99_abs_error_m_s": float(np.nanpercentile(np.abs(err), 99))}
    print(f"2. synthetic speed error (Kalman sigma_acc={best_sa} m/s^2 chosen from {sa_grid}):")
    for k_, r in results.items():
        print(f"   {k_:18} RMSE {r['speed_rmse_m_s']:.3f} m/s, 99th pct {r['p99_abs_error_m_s']:.3f} m/s")

    # 3. gap filling on real data: hide 1-3 s stretches inside observed tracks
    sub = real[:30000]                                       # first 20 minutes keeps it quick
    hidden = sub.copy()
    truth = []
    for k_ in range(sub.shape[1]):
        obs = np.flatnonzero(~np.isnan(sub[:, k_, 0]))
        if len(obs) < 3000:
            continue
        for _ in range(12):
            g = int(rng.uniform(1, 3) * FPS)
            a = rng.integers(obs[0] + 50, obs[-1] - g - 50)
            if np.isnan(hidden[a - 2:a + g + 2, k_, 0]).any():  # no overlap with real or earlier hidden gaps
                continue
            hidden[a:a + g, k_] = np.nan
            truth.append((k_, a, g))
    kp, _ = F.kalman_smoother(hidden, FPS, sigma_meas=sigma, sigma_acc=best_sa)
    lin_err, kal_err = [], []
    for k_, a, g in truth:
        t = np.arange(a, a + g)
        for ax in (0, 1):
            lin = np.interp(t, [a - 1, a + g], [hidden[a - 1, k_, ax], hidden[a + g, k_, ax]])
            lin_err.append(lin - sub[t, k_, ax])
            kal_err.append(kp[t, k_, ax] - sub[t, k_, ax])
    gap = {"gaps": len(truth),
           "linear_rmse_m": float(np.sqrt(np.mean(np.concatenate(lin_err) ** 2))),
           "kalman_rmse_m": float(np.sqrt(np.mean(np.concatenate(kal_err) ** 2)))}
    print(f"3. {gap['gaps']} hidden gaps of 1-3 s: linear interpolation RMSE {gap['linear_rmse_m']:.3f} m, "
          f"Kalman smoother {gap['kalman_rmse_m']:.3f} m")

    # real-data plausibility of the three estimates
    plaus = {}
    real_est = {"Finite difference": F.finite_difference(real, FPS)[1],
                "Savitzky-Golay": F.savitzky_golay(real, FPS, 0.5, 2)[1],
                "Kalman + RTS": np.concatenate([F.kalman_smoother(d[s], FPS, sigma, best_sa)[1]
                                                for s in ("home", "away")], axis=1)}
    for name, v in real_est.items():
        s = speed(v)
        a = np.linalg.norm(np.diff(v, axis=0), axis=-1) * FPS
        plaus[name] = {"frames_over_12_m_s_pct": float(np.nanmean(s > 12) * 100),
                       "accel_over_10_m_s2_pct": float(np.nanmean(a > 10) * 100)}
    print("4. real data, share of implausible frames:", json.dumps(plaus, indent=1))
    np.save("data/metrica_g2_kalman_v.npy", real_est["Kalman + RTS"].astype("float32"))
    (OUT / "velocity_study.json").write_text(json.dumps(
        {"noise_sigma_m": sigma, "kalman_sigma_acc": best_sa, "kalman_grid_rmse": kal_rmse,
         "synthetic": results, "gaps": gap, "real_plausibility": plaus}, indent=2))

    # figure: one real player's speed over 20 s, three methods
    k_ = 3
    sl = slice(9000, 9500)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [2.2, 1]})
    tt = np.arange(sl.start, sl.stop) / FPS
    for name, v in real_est.items():
        a1.plot(tt, speed(v[sl, k_]), color=COL[name], lw=1.0 if name == "Finite difference" else 1.8, label=name)
    a1.set_xlabel("Match time (s)")
    a1.set_ylabel("Speed (m/s)")
    a1.set_title(f"One player, 20 s of Metrica game 2 ({d['home_ids'][k_]})", fontsize=11, loc="left")
    a1.legend(frameon=False, fontsize=9)
    names = list(results)
    a2.bar(names, [results[n]["speed_rmse_m_s"] for n in names], color=[COL[n] for n in names])
    for i, n in enumerate(names):
        a2.text(i, results[n]["speed_rmse_m_s"], f"{results[n]['speed_rmse_m_s']:.2f}", ha="center", va="bottom", fontsize=9)
    a2.set_ylabel("Speed RMSE (m/s)")
    a2.set_title("Synthetic runs, known true speed", fontsize=11, loc="left")
    a2.tick_params(axis="x", labelsize=8)
    for a_ in (a1, a2):
        a_.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, f"Noise level {sigma * 100:.1f} cm per axis, estimated from the data · Data: Metrica Sports sample game 2",
             fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "velocity_methods.png", dpi=200)
    print(f"saved {OUT / 'velocity_methods.png'}")


if __name__ == "__main__":
    main()
