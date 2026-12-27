"""First check of the setup: load one StatsBomb open-data match and draw a shot map.

Match: UEFA Euro 2024 final, Spain 2-1 England (14 July 2024).
Run from the repository root:  python 00-setup/first_shot_map.py
"""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from mplsoccer import VerticalPitch
from statsbombpy import sb

warnings.filterwarnings("ignore", message="credentials were not supplied")

MATCH_ID = 3943043  # Euro 2024 final (competition_id=55, season_id=282)
OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

events = sb.events(match_id=MATCH_ID)
shots = events[events["type"] == "Shot"].copy()
shots[["x", "y"]] = shots["location"].tolist()
shots["goal"] = shots["shot_outcome"] == "Goal"
# Penalty shoot-outs (period 5) are not open play; this match had none, but keep the guard.
shots = shots[shots["period"] < 5]

teams = ["Spain", "England"]
colours = {"Spain": "#C8102E", "England": "#1D3C6E"}

pitch = VerticalPitch(pitch_type="statsbomb", half=True, pad_bottom=-22, line_color="#9a9a9a", linewidth=1)
fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(11, 4.6))

for ax, team in zip(axes, teams):
    t = shots[shots["team"] == team]
    for goal, face in ((False, "none"), (True, colours[team])):
        s = t[t["goal"] == goal]
        pitch.scatter(s.x, s.y, s=s.shot_statsbomb_xg * 1800 + 30, ax=ax,
                      facecolors=face, edgecolors=colours[team], linewidths=1.6, alpha=0.9, zorder=3)
    ax.set_title(f"{team}\n{len(t)} shots · {t.shot_statsbomb_xg.sum():.2f} xG · {int(t.goal.sum())} goal{'' if t.goal.sum() == 1 else 's'}",
                 fontsize=12, color="#222")

fig.suptitle("Euro 2024 final: Spain 2–1 England, shot map", fontsize=15, x=0.5, y=0.98)
fig.text(0.5, 0.02, "Circle size = xG · filled = goal · Data: Hudl StatsBomb open data",
         ha="center", fontsize=9, color="#555")
path = OUT / "euro2024_final_shot_map.png"
fig.savefig(path, dpi=200, bbox_inches="tight")
print(f"saved {path}")
for team in teams:
    t = shots[shots["team"] == team]
    print(f"{team}: {len(t)} shots, {t.shot_statsbomb_xg.sum():.2f} xG, {int(t.goal.sum())} goals")
