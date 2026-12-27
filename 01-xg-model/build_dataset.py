"""Download every shot from six men's international tournaments in Hudl StatsBomb open data.

Train: World Cup 2018, World Cup 2022, Euro 2020, Copa America 2024, AFCON 2023.
Test:  Euro 2024 (a whole tournament the model never sees).
Writes data/shots.parquet (gitignored). Run from the repository root:
    python 01-xg-model/build_dataset.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import warnings

import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore", message="credentials were not supplied")

TOURNAMENTS = {  # name: (competition_id, season_id, split)
    "World Cup 2018": (43, 3, "train"),
    "World Cup 2022": (43, 106, "train"),
    "Euro 2020": (55, 43, "train"),
    "Copa America 2024": (223, 282, "train"),
    "AFCON 2023": (1267, 107, "train"),
    "Euro 2024": (55, 282, "test"),
}
KEEP = ["id", "match_id", "period", "minute", "second", "team", "player", "location",
        "shot_statsbomb_xg", "shot_outcome", "shot_body_part", "shot_type", "shot_technique",
        "shot_first_time", "under_pressure", "shot_one_on_one", "shot_open_goal", "shot_freeze_frame"]
OUT = Path("data/shots.parquet")


def match_shots(match_id):
    ev = sb.events(match_id=match_id)
    shots = ev[ev["type"] == "Shot"]
    return shots.reindex(columns=KEEP)


def main():
    frames = []
    for name, (cid, sid, split) in TOURNAMENTS.items():
        matches = sb.matches(competition_id=cid, season_id=sid)
        with ThreadPoolExecutor(max_workers=8) as pool:
            shots = pd.concat(pool.map(match_shots, matches.match_id), ignore_index=True)
        shots["tournament"], shots["split"] = name, split
        print(f"{name}: {len(matches)} matches, {len(shots)} shots")
        frames.append(shots)
    df = pd.concat(frames, ignore_index=True)
    # Freeze frames are nested lists of dicts: keep only the count of defenders between ball and goal later;
    # store as JSON text so parquet can hold them.
    df["shot_freeze_frame"] = df["shot_freeze_frame"].map(lambda v: None if not isinstance(v, list) else pd.io.json.ujson_dumps(v))
    OUT.parent.mkdir(exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"saved {OUT}: {len(df)} shots")


if __name__ == "__main__":
    main()
