"""How much space does a back line leave behind it? Metrica sample game 2, every second the opponent has the ball.

For each sampled frame: line height (deepest outfield defender's distance from his own goal line), the width of the
four deepest outfield defenders, and the attacker-controlled area between that line and the goal (pitch control > 0.5).
Run from the repository root (after velocity_study.py):  python 03-tracking/defensive_lines.py
"""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

sys.path.insert(0, str(Path(__file__).parent))
import metrica as M  # noqa: E402
import pitch_control as PC  # noqa: E402

OUT = Path(__file__).parent / "outputs"
COL = {"Home": "#C8102E", "Away": "#1D3C6E"}
STEP = 25  # one frame per second


def possession(events, n):
    """Team in possession per frame (index = frame - 1), None when nobody clearly has the ball."""
    pos = np.full(n, None, dtype=object)
    sets = {"PASS", "SET PIECE", "SHOT", "RECOVERY"}
    clears = {"BALL OUT", "BALL LOST"}
    ev = events.sort_values("Start Frame")
    cur, start = None, 0
    for e in ev.itertuples():
        f = int(e._5) - 1                                  # "Start Frame"
        if e.Type in sets or e.Type in clears:
            pos[start:f] = cur
            cur, start = (e.Team if e.Type in sets else None), f
    pos[start:] = cur
    return pos


def keeper(players):
    mx = np.nanmean(players[..., 0], axis=0)
    gk = int(np.nanargmax(np.abs(mx - M.L / 2)))
    return gk, (M.L if mx[gk] > M.L / 2 else 0.0)


def main():
    d = M.load(2)
    v = np.load("data/metrica_g2_kalman_v.npy")
    nh = d["home"].shape[1]
    vel = {"Home": v[:, :nh], "Away": v[:, nh:]}
    pos = {"Home": d["home"], "Away": d["away"]}
    gks = {t: keeper(pos[t]) for t in pos}
    poss = possession(d["events"], len(d["frame"]))
    gx, gy, T = PC.grid()
    cell_area = (M.L / gx.shape[1]) * (M.W / gx.shape[0])

    rows = []
    for f in range(0, len(d["frame"]), STEP):
        att = poss[f]
        if att is None or np.isnan(d["ball"][f, 0]):
            continue
        dfn = "Away" if att == "Home" else "Home"
        gk, goal_x = gks[dfn]
        dp = pos[dfn][f]
        out_idx = [i for i in range(dp.shape[0]) if i != gk and not np.isnan(dp[i, 0])]
        if len(out_idx) < 8:
            continue
        depth = np.abs(dp[out_idx, 0] - goal_x)
        order = np.argsort(depth)
        line = float(depth[order[0]])
        back4 = dp[np.array(out_idx)[order[:4]]]
        pc = PC.control(pos[att][f], vel[att][f], dp, vel[dfn][f], d["ball"][f], T, def_gk=gk)
        behind = np.abs(T[:, 0] - goal_x) < line
        rows.append(dict(frame=f + 1, period=int(d["period"][f]), defending=dfn, line_height=line,
                         width=float(np.ptp(back4[:, 1])),
                         space_behind_m2=float(((pc > 0.5) & behind).sum() * cell_area),
                         ball_depth=float(abs(d["ball"][f, 0] - goal_x)),
                         attack_share=float(np.mean(pc))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "defensive_lines_game2.csv", index=False, float_format="%.3f")

    summary = {}
    for t, g in df.groupby("defending"):
        summary[t] = {"seconds": len(g), "median_line_height_m": g.line_height.median(),
                      "median_width_m": g.width.median(), "median_space_behind_m2": g.space_behind_m2.median(),
                      "corr_line_vs_space": float(g[["line_height", "space_behind_m2"]].corr(method="spearman").iloc[0, 1])}
    print(json.dumps(summary, indent=1))
    # The line follows the ball, so compare lines at the same ball position: how far behind the ball does it sit?
    df["gap"] = df.ball_depth - df.line_height
    rho_ball = float(df[["line_height", "ball_depth"]].corr(method="spearman").iloc[0, 1])
    edges = [0, 30, 45, 60, 75, 105]
    df["ball_bin"] = pd.cut(df.ball_depth, edges)
    rows = []
    for b, g in df.groupby("ball_bin", observed=True):
        med = g.gap.median()
        rows.append(dict(ball_depth=f"{b.left:.0f}-{b.right:.0f} m", seconds=len(g), median_gap_m=med,
                         spearman_gap_space=float(g[["gap", "space_behind_m2"]].corr(method="spearman").iloc[0, 1]),
                         space_tight_m2=float(g[g.gap <= med].space_behind_m2.median()),
                         space_loose_m2=float(g[g.gap > med].space_behind_m2.median())))
    table = pd.DataFrame(rows)
    print(f"line height vs ball distance from goal: Spearman {rho_ball:.2f}")
    print(table.round(2).to_string(index=False))
    summary["all"] = {"spearman_line_vs_ball_depth": rho_ball, "by_ball_depth": rows}
    (OUT / "defensive_lines_summary.json").write_text(json.dumps(summary, indent=2))

    # 1. left: the line follows the ball; right: at the same ball position, a looser line leaves more space behind
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.25]})
    for t in ("Home", "Away"):
        g = df[df.defending == t]
        a1.scatter(g.ball_depth, g.line_height, s=5, alpha=0.35, color=COL[t], edgecolors="none", label=f"{t} team defending")
    a1.set_xlabel("Ball distance from the defending goal (m)")
    a1.set_ylabel("Line height (m from own goal)")
    a1.set_title(f"The line follows the ball (Spearman ρ = {rho_ball:.2f})", fontsize=11, loc="left")
    a1.legend(frameon=False, fontsize=8, markerscale=3)
    x = np.arange(len(table))
    a2.bar(x - 0.2, table.space_tight_m2, 0.4, color="#7FA7D9", label="Line close to the ball (gap ≤ median)")
    a2.bar(x + 0.2, table.space_loose_m2, 0.4, color="#1D3C6E", label="Line further behind the ball (gap > median)")
    for i, r in table.iterrows():
        a2.text(i - 0.2, r.space_tight_m2 + 3, f"{r.space_tight_m2:.0f}", ha="center", fontsize=8)
        a2.text(i + 0.2, r.space_loose_m2 + 3, f"{r.space_loose_m2:.0f}", ha="center", fontsize=8)
    a2.set_xticks(x, table.ball_depth)
    a2.set_xlabel("Ball distance from the defending goal")
    a2.set_ylabel("Median attacker-controlled area behind the line (m²)")
    a2.set_title("Same ball position: a line further behind the ball has more space behind it", fontsize=11, loc="left")
    a2.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.8))
    for a_ in (a1, a2):
        a_.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, f"{len(df):,} seconds with one team in possession · pitch control: Spearman (2018), Kalman velocities · "
             "Data: Metrica Sports sample game 2", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "line_height_vs_space.png", dpi=200)
    plt.close(fig)

    # 2. a goal, 2 seconds before the shot: pitch control with the back line
    goals = d["events"][(d["events"].Type == "SHOT") & d["events"].Subtype.astype(str).str.contains("GOAL")]
    g = goals.iloc[0]
    f = int(g["Start Frame"]) - 1 - 50
    att, dfn = g.Team, ("Away" if g.Team == "Home" else "Home")
    gk, goal_x = gks[dfn]
    pc = PC.control(pos[att][f], vel[att][f], pos[dfn][f], vel[dfn][f], d["ball"][f], T, def_gk=gk).reshape(gx.shape)
    pitch = Pitch(pitch_type="custom", pitch_length=M.L, pitch_width=M.W, line_color="#555", linewidth=1, line_zorder=2)
    fig, ax = pitch.draw(figsize=(10, 6.8))
    ax.imshow(pc, extent=(0, M.L, 0, M.W), origin="lower", cmap="RdBu_r" if att == "Home" else "RdBu",
              vmin=0, vmax=1, alpha=0.55, zorder=1, interpolation="bilinear")
    for t in (att, dfn):
        p, vv = pos[t][f], vel[t][f]
        ok = ~np.isnan(p[:, 0])
        ax.scatter(p[ok, 0], p[ok, 1], s=70, color=COL[t], edgecolors="white", linewidths=1, zorder=4)
        ax.quiver(p[ok, 0], p[ok, 1], vv[ok, 0], vv[ok, 1], color=COL[t], scale=60, width=0.0025, zorder=4)
    ax.scatter(*d["ball"][f], s=40, color="#111", edgecolors="white", zorder=5)
    dp = pos[dfn][f]
    out_idx = [i for i in range(dp.shape[0]) if i != gk and not np.isnan(dp[i, 0])]
    line_x = dp[out_idx][np.argmin(np.abs(dp[out_idx, 0] - goal_x)), 0]
    ax.plot([line_x, line_x], [0, M.W], color="#111", ls="--", lw=1.2, zorder=3)
    ax.set_title(f"{att} goal by {g.From}, 2 s before the shot: pitch control (red = {att.lower()} team), "
                 f"dashed = {dfn.lower()} back line", fontsize=10)
    fig.savefig(OUT / "goal_pitch_control.png", dpi=200, bbox_inches="tight")
    print(f"saved figures; goal frame {g['Start Frame']}, snapshot frame {f + 1}")


if __name__ == "__main__":
    main()
