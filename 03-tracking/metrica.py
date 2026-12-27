"""Metrica Sports sample tracking data (25 Hz), loaded straight from the raw CSV files.

https://github.com/metrica-sports/sample-data · Coordinates: metres on a 105 x 68 pitch, origin bottom left,
x along the pitch. Second-half positions are rotated so each team attacks the same way all match.
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/Sample_Game_{g}/"
L, W, FPS = 105.0, 68.0, 25.0
DATA = Path("data/metrica")


def _download(game):
    DATA.mkdir(parents=True, exist_ok=True)
    names = {k: f"Sample_Game_{game}_{v}.csv" for k, v in
             (("home", "RawTrackingData_Home_Team"), ("away", "RawTrackingData_Away_Team"), ("events", "RawEventsData"))}
    for n in names.values():
        if not (DATA / n).exists():
            print("downloading", n, flush=True)
            urllib.request.urlretrieve(BASE.format(g=game) + n, DATA / n)
    return {k: DATA / n for k, n in names.items()}


def _team(path):
    header = pd.read_csv(path, header=None, skiprows=2, nrows=1).iloc[0].tolist()
    raw = pd.read_csv(path, header=None, skiprows=3, low_memory=False)
    ids = [str(h) for h in header[3:-2:2]]            # Player11, Player1, ... (Ball is last)
    xy = raw.iloc[:, 3:].to_numpy(dtype=float)
    return raw[0].to_numpy(), raw[1].to_numpy(), xy[:, :-2].reshape(len(raw), -1, 2), xy[:, -2:], ids


def load(game=2):
    """dict: period, frame, t, home/away (frames, players, 2) in metres, ball (frames, 2), ids, events."""
    p = _download(game)
    period, frame, home, ball, home_ids = _team(p["home"])
    _, _, away, _, away_ids = _team(p["away"])

    def to_m(a):
        a = a.copy()
        a[..., 0] *= L
        a[..., 1] = (1 - a[..., 1]) * W                 # Metrica y runs top to bottom
        flip = period == 2
        a[flip, ..., 0] = L - a[flip, ..., 0]
        a[flip, ..., 1] = W - a[flip, ..., 1]
        return a

    ev = pd.read_csv(p["events"])
    return dict(period=period, frame=frame, t=(frame - 1) / FPS, home=to_m(home), away=to_m(away),
                ball=to_m(ball), home_ids=home_ids, away_ids=away_ids, events=ev)
