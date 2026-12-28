"""Every team in every Euro 2024 match: one row of metrics (metrics.py). Writes 07-opposition-report/outputs/team_matches.csv.
Run from the repository root:  python 07-opposition-report/build_table.py
"""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import metrics as M  # noqa: E402


def main():
    (HERE / "outputs").mkdir(exist_ok=True)
    m = M.matches()
    xt = pd.read_parquet("data/euro2024_xt_actions.parquet")
    rows = []
    for g in m.itertuples():
        ev, f = M.events(g.match_id), M.frames360(g.match_id)
        for team, tid in ((g.home_team, g.home_team_id), (g.away_team, g.away_team_id)):
            r = M.team_match(ev, f, team, xt, g.match_id, tid)
            r.update(match_id=g.match_id, date=str(g.match_date), stage=g.competition_stage)
            rows.append(r)
        print(g.match_date, g.home_team, "-", g.away_team, flush=True)
    pd.DataFrame(rows).to_csv(HERE / "outputs" / "team_matches.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
