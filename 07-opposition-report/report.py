"""Opposition report: Spain, written for England's staff before the Euro 2024 final, then checked against the final.

Only Spain's six matches before the final are used to describe them. The final (14 July 2024) is held out and used
once, at the end, to check every metric in the report: is the final's value inside the range of the six matches?
Run from the repository root (after build_table.py):  python 07-opposition-report/report.py
Writes figures to outputs/ and the report to outputs/spain_opposition_report.pdf (Microsoft Edge, headless).
"""
from pathlib import Path
import json
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import metrics as M  # noqa: E402

OUT = HERE / "outputs"
RED, BLUE, GREY = "#C8102E", "#1D3C6E", "#BBBBBB"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# metric: (label, unit/format, higher-is-more-of-what)
PROFILE = {
    "pass_share": ("Share of passes", "{:.0%}"),
    "field_tilt": ("Field tilt (share of final-third passes)", "{:.0%}"),
    "ppda": ("PPDA (lower = more intense press)", "{:.1f}"),
    "high_turnovers": ("High turnovers per match", "{:.1f}"),
    "counterpressures": ("Counterpressures per match", "{:.0f}"),
    "np_xg_for": ("Non-penalty xG for", "{:.2f}"),
    "np_xg_against": ("Non-penalty xG against", "{:.2f}"),
    "setpiece_xg_against": ("xG against from corners and free kicks", "{:.2f}"),
    "goal_kicks_short_pct": ("Goal kicks played short (%)", "{:.0f}"),
    "line_gap_m": ("Gap between ball and back line (m)", "{:.1f}"),
}


def load():
    d = pd.read_csv(OUT / "team_matches.csv")
    pre = d[d.stage != "Final"]
    return d, pre, pre[pre.team == "Spain"], d[(d.stage == "Final") & (d.team == "Spain")].iloc[0]


def fig_profile(pre):
    team = pre.groupby("team")[list(PROFILE)].mean()
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    for i, (k, (lab, fmt)) in enumerate(PROFILE.items()):
        v = team[k]
        lo, hi = v.min(), v.max()
        z = (v - lo) / (hi - lo)
        ax.scatter(z, np.full(len(z), i), s=18, color=GREY, zorder=2)
        for t, c, dy in (("England", BLUE, 0.22), ("Spain", RED, -0.22)):
            ax.scatter(z[t], i, s=70, color=c, zorder=3, edgecolors="white")
            ax.text(z[t], i + dy * 1.6, fmt.format(v[t]), ha="center", va="center", fontsize=7.5, color=c)
        ax.text(-0.03, i, fmt.format(lo), ha="right", va="center", fontsize=7, color="#888")
        ax.text(1.03, i, fmt.format(hi), ha="left", va="center", fontsize=7, color="#888")
    ax.set_yticks(range(len(PROFILE)), [v[0] for v in PROFILE.values()], fontsize=8.5)
    ax.set_ylim(len(PROFILE) - 0.4, -0.6)
    ax.set_xlim(-0.12, 1.12)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.scatter([], [], color=RED, s=40, label="Spain")
    ax.scatter([], [], color=BLUE, s=40, label="England")
    ax.scatter([], [], color=GREY, s=15, label="Other teams")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    ax.set_title("Per-match averages before the final, 24 teams (left = lowest, right = highest)", fontsize=9, loc="left", pad=22)
    fig.tight_layout()
    fig.savefig(OUT / "profile.png", dpi=200)
    plt.close(fig)


def progressors(m):
    a = pd.read_parquet("data/euro2024_xt_actions.parquet")
    p = pd.read_parquet("data/players.parquet")
    sp_id = int(m.loc[m.home_team == "Spain", "home_team_id"].iloc[0])
    games = m[((m.home_team == "Spain") | (m.away_team == "Spain")) & (m.competition_stage != "Final")].match_id
    x = a[a.game_id.isin(games) & (a.team_id == sp_id) & (a.xt > 0)]
    mins = p[p.game_id.isin(games) & (p.team_id == sp_id)].groupby(["player_id", "player_name", "nickname"],
                                                                     dropna=False).minutes_played.sum().reset_index()
    t = mins.merge(x.groupby("player_id").xt.sum().rename("xt"), on="player_id", how="left").fillna({"xt": 0})
    t["xt90"] = t.xt / t.minutes_played * 90
    t["name"] = t.nickname.where(t.nickname.notna() & (t.nickname != ""), t.player_name)
    left = x[x.end_y > 68 * 2 / 3].groupby("player_id").xt.sum()
    right = x[x.end_y < 68 / 3].groupby("player_id").xt.sum()
    t["left"] = t.player_id.map(left).fillna(0) / t.xt.replace(0, np.nan)
    t["right"] = t.player_id.map(right).fillna(0) / t.xt.replace(0, np.nan)
    return t[t.minutes_played >= 180].sort_values("xt90", ascending=False)


def fig_progressors(t):
    top = t.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(top.name, top.xt90, color=RED)
    for i, r in enumerate(top.itertuples()):
        side = "left" if r.left > 0.45 else "right" if r.right > 0.45 else "mixed"
        ax.text(r.xt90 + 0.005, i, f"{r.xt90:.2f}  ({side} channel, {r.minutes_played:.0f} min)", va="center", fontsize=7.5)
    ax.set_xlim(0, top.xt90.max() * 1.75)
    ax.set_xlabel("xT added by successful passes, crosses and carries, per 90", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Who moves Spain's ball into danger (6 matches before the final)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "progressors.png", dpi=200)
    plt.close(fig)


def fig_line():
    L = pd.read_csv(OUT / "line_frames_prefinal.csv")
    L["gap"] = L.ball_m - L.line_m
    L["bin"] = pd.cut(L.ball_m, [0, 30, 45, 60, 75, 105])
    g = L.groupby(["bin", L.team == "Spain"], observed=True).agg(n=("gap", "size"), gap=("gap", "median"),
                                                                 line=("line_m", "median")).unstack()
    labels = ["0-30", "30-45", "45-60", "60-75", "75-105"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, g[("gap", False)], 0.4, color=GREY, label="Other 23 teams")
    ax.bar(x + 0.2, g[("gap", True)], 0.4, color=RED, label="Spain")
    for i in range(len(labels)):
        ax.text(i - 0.2, g[("gap", False)].iloc[i] + 0.4, f"{g[('gap', False)].iloc[i]:.0f}", ha="center", fontsize=7.5)
        ax.text(i + 0.2, g[("gap", True)].iloc[i] + 0.4, f"{g[('gap', True)].iloc[i]:.0f}", ha="center", fontsize=7.5, color=RED)
    ax.set_xticks(x, [f"{l} m\nn={int(n)}" for l, n in zip(labels, g[("n", True)])], fontsize=7.5)
    ax.set_xlabel("Ball distance from the defending goal (n = Spain frames)", fontsize=8)
    ax.set_ylabel("Median gap, ball to deepest defender (m)", fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Spain's back line stays closer to the ball (360 frames, opponent open-play passes)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "line_gap.png", dpi=200)
    plt.close(fig)
    return g


def fig_xga(sp, fin):
    rows = pd.concat([sp, fin.to_frame().T])
    short = {"Group Stage": "group", "Round of 16": "last 16", "Quarter-finals": "quarter", "Semi-finals": "semi", "Final": "final"}
    lab = [f"{o}\n{short.get(s, s)}" for o, s in zip(rows.opponent, rows.stage)]
    sp_x = rows.setpiece_xg_against.astype(float)
    op_x = rows.np_xg_against.astype(float) - sp_x
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = np.arange(len(rows))
    ax.bar(x, op_x, color=GREY, label="Open play and other")
    ax.bar(x, sp_x, bottom=op_x, color=BLUE, label="Corners and free kicks")
    ax.axvline(len(rows) - 1.5, color="#888", ls="--", lw=0.8)
    ax.text(len(rows) - 1.45, ax.get_ylim()[1] * 0.92, "held-out\nfinal", fontsize=7, color="#666")
    ax.set_xticks(x, lab, fontsize=7)
    ax.set_ylabel("Non-penalty xG conceded", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Where Spain's xG against came from", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "xg_against.png", dpi=200)
    plt.close(fig)


def validation(sp, fin, pre):
    """Two checks on the held-out final: is it inside the range of the six matches, and is Spain's six-match mean
    closer to the final than the tournament's median team (the forecast with no scouting)? Errors are in units of
    the spread between teams, so metrics on different scales can be counted together."""
    team = pre.groupby("team").mean(numeric_only=True)
    keys = list(PROFILE) + ["high_turnover_shots", "setpiece_xg_for", "xt_share_left", "xt_share_right", "shots_for",
                            "shots_against", "crosses"]
    rows = []
    for k in keys:
        lo, hi, mean, f = sp[k].min(), sp[k].max(), sp[k].mean(), float(fin[k])
        sd, med = team[k].std(), team[k].median()
        rows.append(dict(metric=k, pre_mean=mean, pre_min=lo, pre_max=hi, final=f, inside=bool(lo <= f <= hi),
                         tournament_median=med, err_scouting=abs(f - mean) / sd, err_no_scouting=abs(f - med) / sd))
    v = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for i, r in v.iterrows():
        span = (r.pre_max - r.pre_min) or 1
        norm = lambda z: (z - r.pre_min) / span  # noqa: E731
        ax.plot([0, 1], [i, i], color=GREY, lw=5, solid_capstyle="round")
        ax.scatter(norm(r.pre_mean), i, color="#555", s=25, zorder=3, marker="|")
        ax.scatter(norm(r.final), i, color=RED if r.inside else "#E69F00", s=45, zorder=4)
        ax.text(1.12, i, f"{r.pre_min:.2f} – {r.pre_max:.2f}   final {r.final:.2f}", va="center", fontsize=7)
    ax.set_yticks(range(len(v)), v.metric, fontsize=7.5)
    ax.set_ylim(len(v) - 0.5, -0.5)
    ax.set_xlim(-0.6, 2.1)
    ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    v["scouting_better"] = v.err_scouting < v.err_no_scouting
    ax.set_title(f"Grey: range of the six matches · tick: their mean · dot: the final "
                 f"({v.inside.sum()} of {len(v)} inside the range)",
                 fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "validation.png", dpi=200)
    plt.close(fig)
    return v


def main():
    m = M.matches()
    d, pre, sp, fin = load()
    fig_profile(pre)
    t = progressors(m)
    fig_progressors(t)
    g = fig_line()
    fig_xga(sp, fin)
    v = validation(sp, fin, pre)
    team = pre.groupby("team")[list(PROFILE) + ["high_turnover_shots"]].mean()
    strong = sp[sp.opponent.isin(["Croatia", "Italy", "Germany", "France"])]
    facts = {
        "ppda_rank_most_intense": int(team.ppda.rank().loc["Spain"]),
        "high_turnovers_rank": int(team.high_turnovers.rank(ascending=False).loc["Spain"]),
        "line_gap_rank_smallest": int(team.line_gap_m.rank().loc["Spain"]),
        "setpiece_share_of_xga": float(sp.setpiece_xg_against.sum() / sp.np_xg_against.sum()),
        "setpiece_share_of_xga_final": float(fin.setpiece_xg_against / fin.np_xg_against),
        "strong_opponents_np_xg_for": float(strong.np_xg_for.mean()), "strong_opponents_np_xg_against": float(strong.np_xg_against.mean()),
        "strong_opponents_pass_share": float(strong.pass_share.mean()),
        "line_gap_by_zone": {str(k): {"spain": float(r[("gap", True)]), "others": float(r[("gap", False)]),
                                      "spain_line_m": float(r[("line", True)]), "others_line_m": float(r[("line", False)]),
                                      "spain_frames": int(r[("n", True)])} for k, r in g.iterrows()},
        "top_progressors": t.head(5)[["name", "minutes_played", "xt90", "left", "right"]].to_dict("records"),
        "validation_inside": int(v.inside.sum()), "validation_total": len(v),
        "validation_scouting_better": int(v.scouting_better.sum()),
        "median_error_scouting_sd": float(v.err_scouting.median()), "median_error_no_scouting_sd": float(v.err_no_scouting.median()),
        "validation": v.to_dict("records"),
    }
    (OUT / "report_facts.json").write_text(json.dumps(facts, indent=2, default=float))
    print(json.dumps({k: v_ for k, v_ in facts.items() if k not in ("validation", "line_gap_by_zone")}, indent=1, default=float))
    print(v.round(2).to_string())


if __name__ == "__main__":
    main()
