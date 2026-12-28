"""Expected Threat (xT) for the SkillCorner events, using the grid fitted in project 02 (Karun Singh, 2018).

The 16 x 12 grid was learned from Euro 2020/2024, World Cup and other StatsBomb open data (02-value-models). It is
applied here unchanged: it was not refitted on A-League data, which has too few shots in 20 matches (about 500)
for a stable grid. Whether it transfers is checked against SkillCorner's own EPV model (validate()).

Coordinates. Dynamic-event x/y are in metres from the pitch centre. They are already oriented so the team in
possession attacks towards +x: goalkeepers' possessions sit at a median x of about -43 m and shots at about +38 m
whichever side the team attacks (checked in 4 matches). They are rescaled from each match's pitch size to the
105 x 68 m SPADL pitch of the grid.

Credit, as in 02 (successful moves only):
- carry: xT(possession end) - xT(possession start), for every player possession;
- pass: xT(reception) - xT(release), for successful passes with a reception location.
Run from the repository root:  python 09-scouting-system/xt_events.py  ->  data/skillcorner/xt_per_match.csv
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02-value-models"))
from xt import zone  # noqa: E402

DATA = Path("data/skillcorner")
GRID = np.load(ROOT / "02-value-models" / "outputs" / "xt_grid.npy").ravel()


def to_spadl(x, y, length, width):
    return (np.asarray(x, float) / length * 105 + 52.5, np.asarray(y, float) / width * 68 + 34)


def xt_at(x, y):
    out = np.full(len(x), np.nan)
    ok = ~(np.isnan(x) | np.isnan(y))
    out[ok] = GRID[zone(x[ok], y[ok])]
    return out


def possessions(folder):
    mid = int(folder.name)
    ev = pd.read_csv(folder / f"{mid}_dynamic_events.csv", low_memory=False)
    meta = json.loads((folder / f"{mid}_match.json").read_text(encoding="utf-8"))
    L, W = meta["pitch_length"], meta["pitch_width"]
    pp = ev[ev.event_type == "player_possession"].copy()
    xs, ys = to_spadl(pp.x_start, pp.y_start, L, W)
    xe, ye = to_spadl(pp.x_end, pp.y_end, L, W)
    xr, yr = to_spadl(pp.player_targeted_x_reception, pp.player_targeted_y_reception, L, W)
    pp["xt_carry"] = xt_at(xe, ye) - xt_at(xs, ys)
    ok = (pp.end_type == "pass") & (pp.pass_outcome == "successful")
    pp["xt_pass"] = np.where(ok, xt_at(xr, yr) - xt_at(xe, ye), 0.0)
    pp["xt_pass"] = pp.xt_pass.fillna(0.0)
    pp["xt"] = pp.xt_carry.fillna(0.0) + pp.xt_pass
    pp["match_id"] = mid
    return pp[["event_id", "match_id", "player_id", "frame_start", "frame_end", "period", "team_id", "end_type",
               "xt_carry", "xt_pass", "xt", "possession_epv_total", "possession_epv_delta_for"]]


def main():
    folders = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.isdigit())
    poss = pd.concat([possessions(f) for f in folders], ignore_index=True)
    poss.to_csv(DATA / "xt_possessions.csv", index=False)
    pm = poss.groupby(["player_id", "match_id"]).agg(
        xt=("xt", "sum"), xt_pass=("xt_pass", "sum"), xt_carry=("xt_carry", "sum"),
        epv=("possession_epv_total", "sum"), possessions=("xt", "size")).reset_index()
    pm.to_csv(DATA / "xt_per_match.csv", index=False)
    print(len(poss), "possessions,", len(pm), "player-matches; total xT", round(poss.xt.sum(), 1))
    ev_level = poss[["xt", "possession_epv_total"]].dropna()
    print("possession level: Spearman xT vs SkillCorner EPV", round(ev_level.xt.corr(ev_level.possession_epv_total, method="spearman"), 3),
          "n =", len(ev_level))


if __name__ == "__main__":
    main()
