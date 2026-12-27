"""Expected Threat (xT) from scratch, following Karun Singh (2018), https://karun.in/blog/expected-threat.html

The pitch (105 x 68 m, SPADL) is split into 16 x 12 zones. For each zone z:
    s_z = P(shoot | ball in z)          m_z = P(move | ball in z) = 1 - s_z
    g_z = P(goal | shot from z)         T_zk = P(move from z ends, successfully, in zone k)
    xT_z = s_z * g_z + m_z * sum_k T_zk * xT_k        (iterated until it converges)
A failed move ends the chain (it counts in m_z but adds no transition), as in Singh's post.
Only open play: passes, crosses and carries ("dribble" in SPADL) as moves, open-play shots as shots.
"""
import numpy as np
import pandas as pd

L, W = 105.0, 68.0
COLS, ROWS = 16, 12
MOVES = ["pass", "cross", "dribble"]
SHOT = "shot"


def zone(x, y):
    """Flat zone index for coordinates (left-to-right attack)."""
    c = np.clip((np.asarray(x) / L * COLS).astype(int), 0, COLS - 1)
    r = np.clip((np.asarray(y) / W * ROWS).astype(int), 0, ROWS - 1)
    return r * COLS + c


def fit(actions: pd.DataFrame, tol=1e-6, max_iter=100):
    """Return (xt grid of shape ROWS x COLS, number of iterations, diagnostics dict)."""
    n = COLS * ROWS
    moves = actions[actions.type_name.isin(MOVES)]
    shots = actions[actions.type_name == SHOT]
    zm, zs = zone(moves.start_x, moves.start_y), zone(shots.start_x, shots.start_y)
    move_n = np.bincount(zm, minlength=n).astype(float)
    shot_n = np.bincount(zs, minlength=n).astype(float)
    goal_n = np.bincount(zs[shots.result_name.eq("success").to_numpy()], minlength=n).astype(float)
    total = move_n + shot_n
    s = np.divide(shot_n, total, out=np.zeros(n), where=total > 0)
    m = np.divide(move_n, total, out=np.zeros(n), where=total > 0)
    g = np.divide(goal_n, shot_n, out=np.zeros(n), where=shot_n > 0)

    ok = moves.result_name.eq("success").to_numpy()
    T = np.zeros((n, n))
    np.add.at(T, (zm[ok], zone(moves.end_x[ok], moves.end_y[ok])), 1.0)
    T = np.divide(T, move_n[:, None], out=np.zeros_like(T), where=move_n[:, None] > 0)

    xt = np.zeros(n)
    for it in range(1, max_iter + 1):
        new = s * g + m * (T @ xt)
        if np.abs(new - xt).max() < tol:
            xt = new
            break
        xt = new
    info = {"moves": int(len(moves)), "shots": int(len(shots)), "goals": int(goal_n.sum()), "iterations": it}
    return xt.reshape(ROWS, COLS), info


def rate(actions: pd.DataFrame, grid: np.ndarray) -> pd.Series:
    """xT added by each successful open-play move (end zone minus start zone); NaN for everything else."""
    flat = grid.ravel()
    out = pd.Series(np.nan, index=actions.index)
    mv = actions.type_name.isin(MOVES) & actions.result_name.eq("success")
    a = actions[mv]
    out[mv] = flat[zone(a.end_x, a.end_y)] - flat[zone(a.start_x, a.start_y)]
    return out
