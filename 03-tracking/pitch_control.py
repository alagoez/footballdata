"""Pitch control (Spearman 2018, "Beyond Expected Goals"), vectorised over a grid of target cells.

For every cell: each player's time to intercept (react, then run at top speed), the ball's travel time,
and a logistic arrival model integrated over time. Parameters follow the published model as implemented in
Laurie Shaw's LaurieOnTracking tutorials, including the keeper's faster control (3x lambda).
"""
import math

import numpy as np

PARAMS = dict(reaction=0.7, vmax=5.0, sigma=0.45, lam=4.3, lam_gk_factor=3.0, ball_speed=15.0,
              dt=0.04, max_t=10.0, tol=0.01)


def grid(L=105.0, W=68.0, nx=50, ny=32):
    xs = (np.arange(nx) + 0.5) * L / nx
    ys = (np.arange(ny) + 0.5) * W / ny
    gx, gy = np.meshgrid(xs, ys)
    return gx, gy, np.column_stack([gx.ravel(), gy.ravel()])


def control(att_p, att_v, def_p, def_v, ball, targets, def_gk=None, p=PARAMS):
    """Probability that the attacking team controls each target. NaN players are ignored; a missing ball
    means a zero ball travel time (control goes to whoever arrives first), as in the reference implementation."""
    att_ok, def_ok = ~np.isnan(att_p[:, 0]), ~np.isnan(def_p[:, 0])
    lam_def = np.full(def_ok.sum(), p["lam"])
    if def_gk is not None and def_ok[def_gk]:
        lam_def[np.flatnonzero(def_ok) == def_gk] = p["lam"] * p["lam_gk_factor"]
    pos = np.vstack([att_p[att_ok], def_p[def_ok]])
    vel = np.nan_to_num(np.vstack([att_v[att_ok], def_v[def_ok]]))
    na = att_ok.sum()
    lam = np.r_[np.full(na, p["lam"]), lam_def][:, None]

    r = pos + vel * p["reaction"]
    tti = p["reaction"] + np.linalg.norm(targets[None] - r[:, None], axis=2) / p["vmax"]   # (players, cells)
    tball = (np.zeros(len(targets)) if np.isnan(ball).any()
             else np.linalg.norm(targets - ball[None], axis=1) / p["ball_speed"])
    ta, td = tti[:na].min(0), tti[na:].min(0)
    k = math.sqrt(3) * p["sigma"] / math.pi
    ttc_att = 3 * math.log(10) * (k + 1 / p["lam"])
    ttc_def = 3 * math.log(10) * (k + 1 / p["lam"])        # outfield lambda, as in the reference

    out = np.full(len(targets), np.nan)
    out[(ta - np.maximum(tball, td)) >= ttc_def] = 0.0      # defence clearly there first
    out[(td - np.maximum(tball, ta)) >= ttc_att] = 1.0      # attack clearly there first
    idx = np.flatnonzero(np.isnan(out))
    if len(idx):
        tt = tti[:, idx]
        tmin = np.r_[np.repeat(ta[idx][None], na, 0), np.repeat(td[idx][None], len(pos) - na, 0)]
        use = (tt - tmin) < np.r_[np.full(na, ttc_att), np.full(len(pos) - na, ttc_def)][:, None]
        t0 = tball[idx]
        ppcf = np.zeros(tt.shape)
        scale = math.pi / math.sqrt(3) / p["sigma"]
        for step in range(1, int(p["max_t"] / p["dt"]) + 1):
            T = t0 + step * p["dt"]
            prob = use / (1 + np.exp(-scale * (T[None] - tt)))
            remaining = np.clip(1 - ppcf.sum(0), 0, 1)
            ppcf += remaining[None] * prob * lam * p["dt"]
            if remaining.max() < p["tol"]:
                break
        tot = ppcf.sum(0)
        out[idx] = ppcf[:na].sum(0) / np.maximum(tot, 1e-9)
    return out
