"""Convert every match of six tournaments to SPADL actions (socceraction), all attacking left to right.

Same tournaments and split as 01-xg-model. Train: WC 2018, WC 2022, Euro 2020, Copa America 2024, AFCON 2023.
Test: Euro 2024. Writes data/actions.parquet, data/players.parquet, data/games.parquet (gitignored).
Run from the repository root:  python 02-value-models/build_actions.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import warnings

import pandas as pd
import socceraction.spadl as spadl
from socceraction.data.statsbomb import StatsBombLoader

warnings.filterwarnings("ignore")  # statsbombpy NoAuthWarning for open data

TOURNAMENTS = {
    "World Cup 2018": (43, 3, "train"),
    "World Cup 2022": (43, 106, "train"),
    "Euro 2020": (55, 43, "train"),
    "Copa America 2024": (223, 282, "train"),
    "AFCON 2023": (1267, 107, "train"),
    "Euro 2024": (55, 282, "test"),
}
DATA = Path("data")
SBL = StatsBombLoader(getter="remote", creds=None)


def load_game(game):
    events = SBL.events(game.game_id)
    actions = spadl.statsbomb.convert_to_actions(events, home_team_id=game.home_team_id,
                                                 xy_fidelity_version=1, shot_fidelity_version=1)
    actions = spadl.add_names(spadl.play_left_to_right(actions, game.home_team_id))
    return actions, SBL.players(game.game_id)


def main():
    games_all, actions_all, players_all = [], [], []
    for name, (cid, sid, split) in TOURNAMENTS.items():
        games = SBL.games(competition_id=cid, season_id=sid)
        games["tournament"], games["split"] = name, split
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(load_game, games.itertuples()))
        actions_all += [r[0] for r in results]
        players_all += [r[1] for r in results]
        games_all.append(games)
        print(f"{name}: {len(games)} games, {sum(len(r[0]) for r in results):,} actions")
    DATA.mkdir(exist_ok=True)
    pd.concat(games_all, ignore_index=True).to_parquet(DATA / "games.parquet", index=False)
    pd.concat(actions_all, ignore_index=True).to_parquet(DATA / "actions.parquet", index=False)
    pd.concat(players_all, ignore_index=True).to_parquet(DATA / "players.parquet", index=False)
    print("saved data/games.parquet, data/actions.parquet, data/players.parquet")


if __name__ == "__main__":
    main()
