"""Match analysis with my own xG model: the xG race of the Euro 2024 final (Spain 2-1 England).

Run from the repository root (after train_xg.py):  python 01-xg-model/match_report.py
"""
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import features as F  # noqa: E402

MATCH_ID = 3943043
OUT = Path(__file__).parent / "outputs"
COLOURS = {"Spain": "#C8102E", "England": "#1D3C6E"}

bundle = joblib.load(OUT / "xg_model.joblib")
shots = pd.read_parquet("data/shots.parquet")
m = F.build(shots[shots.match_id == MATCH_ID])
m[bundle["cols"]] = m[bundle["cols"]].fillna(bundle["medians"])
m["xg"] = bundle["model"].predict_proba(m[bundle["cols"]])[:, 1]
m["t"] = m["minute"] + m["second"] / 60
m = m.sort_values("t")
# Known names ("Nico Williams") instead of full registered names, from the official lineups.
import warnings  # noqa: E402
from statsbombpy import sb  # noqa: E402
warnings.filterwarnings("ignore", message="credentials were not supplied")
nick = {r.player_name: (r.player_nickname or r.player_name)
        for lu in sb.lineups(match_id=MATCH_ID).values() for r in lu.itertuples()}
m["name"] = m["player"].map(nick).fillna(m["player"])

fig, ax = plt.subplots(figsize=(10, 5))
end = max(95, m.t.max() + 2)
for team, c in COLOURS.items():
    t = m[m.team == team]
    xs = [0, *t.t, end]
    ys = [0, *t.xg.cumsum(), t.xg.sum()]
    ax.step(xs, ys, where="post", color=c, lw=2.2, label=f"{team}  {t.xg.sum():.2f} xG (StatsBomb {t.shot_statsbomb_xg.sum():.2f})")
    for _, g in t[t.goal == 1].iterrows():
        y = t.loc[t.t <= g.t, "xg"].sum()
        ax.scatter(g.t, y, s=70, color=c, zorder=3, edgecolors="white", linewidths=1.2)
        ax.annotate(f"{g['name']} {int(g.minute) + 1}'", (g.t, y), xytext=(6, 6),
                    textcoords="offset points", fontsize=9, color=c)
ax.axvline(45, color="#bbb", lw=0.8, ls=":")
ax.set_xlim(0, end)
ax.set_xlabel("Minute")
ax.set_ylabel("Cumulative non-penalty xG (my model)")
ax.set_title("Euro 2024 final, Spain 2–1 England: the xG race", fontsize=13, loc="left")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "xG: my logistic regression (trained on WC 2018/22, Euro 2020, Copa 2024, AFCON 2023) · Data: Hudl StatsBomb open data",
         fontsize=7, color="#666")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "final_xg_race.png", dpi=200)
for team in COLOURS:
    t = m[m.team == team]
    top = t.nlargest(3, "xg")[["minute", "name", "xg", "shot_statsbomb_xg", "shot_outcome"]]
    print(f"\n{team}: {len(t)} shots, {t.xg.sum():.2f} xG (StatsBomb {t.shot_statsbomb_xg.sum():.2f}), {t.goal.sum()} goals")
    print(top.round(2).to_string(index=False))
print(f"\nsaved {OUT / 'final_xg_race.png'}")
