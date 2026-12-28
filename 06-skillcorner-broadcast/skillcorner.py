"""Load SkillCorner open data (broadcast tracking, A-League 2024/25) into arrays.

Positions are moved from SkillCorner's centred frame (origin at the centre spot) to the corner frame used in
03-tracking: x in 0..105 along the long side, y in 0..68. Frames are at 10 fps. Each player position comes with
`is_detected`: True when the player was on screen, False when SkillCorner extrapolated the position.
"""
from pathlib import Path
import json

import numpy as np

DATA = Path("data/skillcorner")
FPS = 10.0
L, W = 105.0, 68.0
MATCHES = (1925299, 1953632, 1996435, 2006229)


def load(match_id):
    folder = DATA / str(match_id)
    meta = json.loads((folder / f"{match_id}_match.json").read_text(encoding="utf-8"))
    players = meta["players"]
    pid = [p["id"] for p in players]
    col = {p: i for i, p in enumerate(pid)}
    home_id = meta["home_team"]["id"]
    team = np.array(["home" if p["team_id"] == home_id else "away" for p in players])
    role = np.array([(p.get("player_role") or {}).get("acronym", "") for p in players])

    rows = []
    with open(folder / f"{match_id}_tracking_extrapolated.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["period"] is not None:
                rows.append(d)
    n, P = len(rows), len(pid)
    pos = np.full((n, P, 2), np.nan)
    det = np.zeros((n, P), bool)
    ball = np.full((n, 2), np.nan)
    period = np.zeros(n, int)
    frame = np.zeros(n, int)
    poss = np.full(n, None, dtype=object)
    for i, d in enumerate(rows):
        frame[i], period[i] = d["frame"], d["period"]
        b = d["ball_data"]
        if b["x"] is not None:
            ball[i] = b["x"] + L / 2, b["y"] + W / 2
        g = d["possession"]["group"]
        poss[i] = None if g is None else ("home" if g.startswith("home") else "away")
        for p in d["player_data"]:
            k = col.get(p["player_id"])
            if k is not None and p["x"] is not None:
                pos[i, k] = p["x"] + L / 2, p["y"] + W / 2
                det[i, k] = bool(p["is_detected"])
    name = f"{meta['home_team']['short_name']} - {meta['away_team']['short_name']}"
    return dict(id=match_id, name=name, pos=pos, det=det, ball=ball, period=period, frame=frame, poss=poss,
                team=team, role=role)
