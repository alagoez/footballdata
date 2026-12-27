"""Velocity estimation for 2-D tracking data: finite differences, Savitzky-Golay, and a Kalman filter + RTS smoother.

All functions take positions of shape (frames, tracks, 2) with NaN where a track is not observed,
and return (positions, velocities) of the same shape in metres and metres per second.
"""
import numpy as np
from scipy.signal import savgol_filter


def finite_difference(pos, fps):
    """Central difference of the raw positions. Noise is divided by dt, so it is amplified."""
    vel = np.full_like(pos, np.nan)
    vel[1:-1] = (pos[2:] - pos[:-2]) * fps / 2
    return pos, vel


def _segments(valid):
    """(start, stop) index pairs of consecutive True runs."""
    edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    return zip(edges[::2], edges[1::2])


def savitzky_golay(pos, fps, window_s=0.5, order=2):
    """Local polynomial fit (Laurie Shaw's tutorials use this). Applied per observed segment."""
    w = int(round(window_s * fps)) | 1                  # odd window length
    out_p, out_v = np.full_like(pos, np.nan), np.full_like(pos, np.nan)
    for k in range(pos.shape[1]):
        valid = ~np.isnan(pos[:, k, 0])
        for a, b in _segments(valid):
            if b - a <= w:
                continue
            seg = pos[a:b, k]
            out_p[a:b, k] = savgol_filter(seg, w, order, axis=0)
            out_v[a:b, k] = savgol_filter(seg, w, order, deriv=1, delta=1 / fps, axis=0)
    return out_p, out_v


def kalman_smoother(pos, fps, sigma_meas=0.1, sigma_acc=3.0, max_gap_s=None):
    """Constant-velocity Kalman filter, then a Rauch-Tung-Striebel backward pass.

    State per axis: [position, velocity]. Process model: white-noise acceleration with std `sigma_acc` (m/s^2).
    Measurement: position with std `sigma_meas` (m). Missing frames skip the update, so the filter predicts
    through gaps; frames before a track's first and after its last observation stay NaN, and gaps longer
    than `max_gap_s` (if given) are left NaN.
    """
    dt = 1.0 / fps
    F = np.array([[1, dt], [0, 1]])
    Q = sigma_acc ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    R = sigma_meas ** 2
    n, k = pos.shape[:2]
    z = pos.reshape(n, k * 2)                            # one independent 1-D filter per track and axis
    m = k * 2
    x = np.zeros((n, m, 2))                              # filtered means
    P = np.zeros((n, m, 2, 2))                           # filtered covariances
    xp = np.zeros((n, m, 2))                             # predicted means
    Pp = np.zeros((n, m, 2, 2))                          # predicted covariances
    started = np.zeros(m, bool)
    cur_x, cur_P = np.zeros((m, 2)), np.tile(np.diag([R, 25.0]), (m, 1, 1))
    for t in range(n):
        if t:
            cur_x = cur_x @ F.T
            cur_P = F @ cur_P @ F.T + Q
        xp[t], Pp[t] = cur_x, cur_P
        obs = ~np.isnan(z[t])
        new = obs & ~started                             # initialise at the first observation
        cur_x[new, 0], cur_x[new, 1] = z[t, new], 0.0
        cur_P[new] = np.diag([R, 25.0])
        started |= new
        upd = obs & ~new
        if upd.any():
            S = cur_P[upd, 0, 0] + R
            K = cur_P[upd, :, 0] / S[:, None]           # gain, shape (u, 2)
            innov = z[t, upd] - cur_x[upd, 0]
            cur_x[upd] += K * innov[:, None]
            cur_P[upd] -= K[:, :, None] * cur_P[upd, 0, :][:, None, :]
        x[t], P[t] = cur_x, cur_P

    xs, Ps = x.copy(), P.copy()                          # RTS smoother
    for t in range(n - 2, -1, -1):
        C = P[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = x[t] + np.einsum("mij,mj->mi", C, xs[t + 1] - xp[t + 1])
        Ps[t] = P[t] + C @ (Ps[t + 1] - Pp[t + 1]) @ np.transpose(C, (0, 2, 1))

    # Blank out frames outside each track's observed span, and gaps longer than max_gap_s.
    obs = ~np.isnan(z)
    mask = np.zeros_like(obs)
    for j in range(m):
        idx = np.flatnonzero(obs[:, j])
        if len(idx):
            mask[idx[0]:idx[-1] + 1, j] = True
            if max_gap_s is not None:
                gaps = np.flatnonzero(np.diff(idx) > max_gap_s * fps)
                for g in gaps:
                    mask[idx[g] + 1:idx[g + 1], j] = False
    p_out = np.where(mask, xs[..., 0], np.nan).reshape(n, k, 2)
    v_out = np.where(mask, xs[..., 1], np.nan).reshape(n, k, 2)
    return p_out, v_out
