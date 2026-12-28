"""Broadcast tracking and the back line: how much of it is seen, and does the line-to-ball finding of 03 hold?

SkillCorner open data, 4 A-League 2024/25 matches, one frame per second with a team in possession.
For each frame, as in 03-tracking: line height (deepest outfield defender's distance from his own goal), ball
distance from that goal, the gap between them, and the attacker-controlled area behind the line (pitch control
> 0.5, Spearman 2018, Savitzky-Golay velocities). New here: whether the four deepest defenders were on screen
(`is_detected`) or extrapolated by SkillCorner.

Also a plausibility check: share of player-frames whose raw speed between two frames exceeds 12 m/s (faster than
any sprinter), for detected and extrapolated positions.
Run from the repository root:  python 06-skillcorner-broadcast/back_line.py   (add --plot to redraw only)
"""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "03-tracking"))
import skillcorner as S  # noqa: E402
import pitch_control as PC  # noqa: E402
from filters import savitzky_golay  # noqa: E402

OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
STEP = int(S.FPS)            # one frame per second
EDGES = [0, 30, 45, 60, 75, 105]
IMPOSSIBLE = 12.0            # m/s


def goal_x(m, side, per):
    """Own goal of `side` in a period, from where its keeper stands on average."""
    gk = (m["team"] == side) & (m["role"] == "GK")
    x = np.nanmean(m["pos"][m["period"] == per][:, gk, 0])
    return S.L if x > S.L / 2 else 0.0


def frames(m):
    _, vel = savitzky_golay(m["pos"], S.FPS, window_s=0.7)
    gx, gy, T = PC.grid()
    cell = (S.L / gx.shape[1]) * (S.W / gx.shape[0])
    goals = {(s, p): goal_x(m, s, p) for s in ("home", "away") for p in (1, 2)}
    rows = []
    for f in range(0, len(m["frame"]), STEP):
        att = m["poss"][f]
        if att is None or np.isnan(m["ball"][f, 0]):
            continue
        dfn = "away" if att == "home" else "home"
        gxo = goals[(dfn, m["period"][f])]
        on = ~np.isnan(m["pos"][f, :, 0])
        d_idx = np.flatnonzero(on & (m["team"] == dfn))
        a_idx = np.flatnonzero(on & (m["team"] == att))
        out = d_idx[m["role"][d_idx] != "GK"]
        if len(out) < 8 or len(a_idx) < 8:
            continue
        depth = np.abs(m["pos"][f, out, 0] - gxo)
        order = np.argsort(depth)
        back4 = out[order[:4]]
        line = float(depth[order[0]])
        gk = [i for i, k in enumerate(d_idx) if m["role"][k] == "GK"]
        pc = PC.control(m["pos"][f, a_idx], vel[f, a_idx], m["pos"][f, d_idx], vel[f, d_idx], m["ball"][f], T,
                        def_gk=gk[0] if gk else None)
        behind = np.abs(T[:, 0] - gxo) < line
        rows.append(dict(match=m["id"], frame=int(m["frame"][f]), period=int(m["period"][f]), defending=dfn,
                         line_height=line, ball_depth=float(abs(m["ball"][f, 0] - gxo)),
                         deepest_detected=bool(m["det"][f, out[order[0]]]),
                         back4_detected=int(m["det"][f, back4].sum()),
                         space_behind_m2=float(((pc > 0.5) & behind).sum() * cell)))
    return rows


def speeds(m):
    p = m["pos"]
    v = np.linalg.norm(np.diff(p, axis=0), axis=2) * S.FPS          # (n-1, P)
    both = ~np.isnan(v) & (np.diff(m["frame"])[:, None] == 1)
    d = m["det"][1:] & m["det"][:-1]
    e = ~m["det"][1:] & ~m["det"][:-1]
    return {k: (int((both & mask & (v > IMPOSSIBLE)).sum()), int((both & mask).sum())) for k, mask in
            (("detected", d), ("extrapolated", e))}


def table(df):
    df = df.assign(gap=df.ball_depth - df.line_height, ball_bin=pd.cut(df.ball_depth, EDGES))
    rows = []
    for b, g in df.groupby("ball_bin", observed=True):
        med = g.gap.median()
        rows.append(dict(ball_depth=f"{b.left:.0f}-{b.right:.0f} m", seconds=len(g),
                         back4_all_on_screen_pct=100 * float((g.back4_detected == 4).mean()),
                         back4_none_on_screen_pct=100 * float((g.back4_detected == 0).mean()),
                         space_tight_m2=float(g[g.gap <= med].space_behind_m2.median()),
                         space_loose_m2=float(g[g.gap > med].space_behind_m2.median())))
    return pd.DataFrame(rows)


def plot(df, all_t, seen_t):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ticks = [f"{a}\nn={n}" for a, n in zip(all_t.ball_depth, all_t.seconds)]
    x = np.arange(len(all_t))
    axes[0].bar(x, all_t.back4_all_on_screen_pct, color="#1D3C6E", label="All four on screen")
    axes[0].bar(x, all_t.back4_none_on_screen_pct, bottom=100 - all_t.back4_none_on_screen_pct, color="#BBBBBB",
                label="All four extrapolated")
    for i, r in all_t.iterrows():
        axes[0].text(i, r.back4_all_on_screen_pct + 1, f"{r.back4_all_on_screen_pct:.0f}%", ha="center", fontsize=8)
    axes[0].set_ylim(0, 122)
    axes[0].set_yticks(range(0, 101, 20))
    axes[0].set_ylabel("% of seconds")
    axes[0].set_xticks(x, ticks, fontsize=8)
    axes[0].set_title("Four deepest defenders: on screen or extrapolated", fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    top = 1.3 * max(all_t.space_loose_m2.max(), seen_t.space_loose_m2.max(), seen_t.space_tight_m2.max())
    for ax, t, title in ((axes[1], all_t, "All seconds"), (axes[2], seen_t, "Only seconds with the back four on screen")):
        xx = np.arange(len(t))
        ax.bar(xx - 0.2, t.space_tight_m2, 0.4, color="#7FA7D9", label="Line close to the ball (gap ≤ median)")
        ax.bar(xx + 0.2, t.space_loose_m2, 0.4, color="#1D3C6E", label="Line further behind the ball")
        for i, r in t.iterrows():
            ax.text(i - 0.2, r.space_tight_m2 + 3, f"{r.space_tight_m2:.0f}", ha="center", fontsize=8)
            ax.text(i + 0.2, r.space_loose_m2 + 3, f"{r.space_loose_m2:.0f}", ha="center", fontsize=8)
        ax.set_xticks(xx, [f"{a}\nn={n}" for a, n in zip(t.ball_depth, t.seconds)], fontsize=8)
        ax.set_ylim(0, top)
        ax.set_ylabel("Median attacker-controlled area behind the line (m²)", fontsize=8)
        ax.set_title(title, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Ball distance from the defending goal", fontsize=8)
    fig.text(0.01, 0.01, f"SkillCorner open data (broadcast tracking), 4 A-League 2024/25 matches, {len(df):,} seconds in possession · "
             "pitch control: Spearman (2018) · data MIT licence, credit SkillCorner", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "back_line_broadcast.png", dpi=200)


def main():
    if "--plot" in sys.argv:
        df = pd.read_csv(OUT / "back_line_frames.csv")
        plot(df, table(df), table(df[df.back4_detected == 4]))
        return
    rows, spd, names = [], {"detected": [0, 0], "extrapolated": [0, 0]}, []
    for mid in S.MATCHES:
        m = S.load(mid)
        names.append(m["name"])
        rows += frames(m)
        for k, (a, b) in speeds(m).items():
            spd[k][0] += a
            spd[k][1] += b
        print(f"{mid} {m['name']}: {len(rows)} seconds so far", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "back_line_frames.csv", index=False, float_format="%.3f")

    rho = float(df[["line_height", "ball_depth"]].corr(method="spearman").iloc[0, 1])
    all_t = table(df)
    seen_t = table(df[df.back4_detected == 4])
    speed = {k: {"impossible": a, "pairs": b, "pct": 100 * a / b} for k, (a, b) in spd.items()}
    summary = {"matches": names, "seconds": len(df), "spearman_line_vs_ball_depth": rho,
               "all_frames": all_t.to_dict("records"), "back4_on_screen_only": seen_t.to_dict("records"),
               "raw_speed_over_12_ms": speed}
    (OUT / "back_line_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"line height vs ball depth: Spearman {rho:.2f}")
    print("all frames\n", all_t.round(1).to_string(index=False))
    print("back four on screen\n", seen_t.round(1).to_string(index=False))
    print("raw speed > 12 m/s:", json.dumps(speed))

    plot(df, all_t, seen_t)
    print(f"saved {OUT / 'back_line_broadcast.png'}")


if __name__ == "__main__":
    main()
