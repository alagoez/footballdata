"""Tracking clips for the dashboard: each player's highest-xT possession in the four matches with open tracking data.

Open data has no video, so a scout cannot "watch the player". The broadcast tracking (10 frames per second) is the
next best thing: a short animation of all 22 players and the ball around the action. Players SkillCorner did not
see on screen and extrapolated (is_detected = false, see project 06) are drawn hollow, so the clip shows how much
of it is estimated.
Each clip: 3 s before the possession starts to 3 s after it ends, at most 9 s, flipped so the player's team attacks
to the right. Coordinates are stored in decimetres to keep the dashboard small.
Run from the repository root:  python 09-scouting-system/clips.py  ->  outputs/clips.json
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA = Path("data/skillcorner")
OUT = Path(__file__).parent / "outputs"
BEFORE, AFTER, MAX_LEN = 30, 30, 90           # frames at 10 fps


def frames_needed(windows):
    need = set()
    for a, b in windows:
        need.update(range(a, b + 1))
    return need


def read_frames(path, need):
    out = {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in need:
                r = json.loads(line)
                out[r["frame"]] = r
    return out


def main():
    poss = pd.read_csv(DATA / "xt_possessions.csv")
    clips = {}
    for folder in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.isdigit()):
        mid = int(folder.name)
        trk = folder / f"{mid}_tracking_extrapolated.jsonl"
        if not trk.exists():
            continue
        meta = json.loads((folder / f"{mid}_match.json").read_text(encoding="utf-8"))
        team_of = {p["id"]: p["team_id"] for p in meta["players"]}
        home = meta["home_team"]["id"]
        P = poss[(poss.match_id == mid) & poss.xt.notna()]
        best = P.loc[P.groupby("player_id").xt.idxmax()]
        best = best[best.xt > 0]
        wins = {}
        for r in best.itertuples():
            a = int(r.frame_start) - BEFORE
            b = min(int(r.frame_end) + AFTER, a + MAX_LEN)
            wins[r.player_id] = (a, b, r)
        frames = read_frames(trk, frames_needed([(a, b) for a, b, _ in wins.values()]))
        for pid, (a, b, r) in wins.items():
            team = team_of.get(pid)
            side = meta["home_team_side"][int(r.period) - 1]          # direction of the home team this period
            attacks_right = (side == "left_to_right") == (team == home)
            s = 1 if attacks_right else -1
            ids, seq, det, ball = None, [], [], []
            for fr in range(a, b + 1):
                f = frames.get(fr)
                if not f or not f["player_data"]:
                    continue
                pd_ = {q["player_id"]: q for q in f["player_data"]}
                if ids is None:
                    ids = sorted(pd_, key=lambda q: (team_of.get(q) != team, q))
                row, dm = [], ""
                for q in ids:
                    v = pd_.get(q)
                    row += [None, None] if v is None else [round(s * v["x"] * 10), round(s * v["y"] * 10)]
                    dm += "1" if v and v["is_detected"] else "0"
                bd = f["ball_data"]
                ball.append(None if bd["x"] is None else [round(s * bd["x"] * 10), round(s * bd["y"] * 10)])
                seq.append(row)
                det.append(dm)
            if not seq:
                continue
            clips[f"{pid}"] = dict(
                match=mid, label=f"{meta['home_team']['short_name']} {meta['home_team_score']}-{meta['away_team_score']} {meta['away_team']['short_name']}",
                clock=(frames[a + BEFORE]["timestamp"] or "")[3:8] if frames.get(a + BEFORE) else "",   # period clock
                period=int(r.period), xt=round(float(r.xt), 3), end=r.end_type,
                ids=ids, mate=[team_of.get(q) == team for q in ids], me=ids.index(pid) if pid in ids else -1,
                start=BEFORE, stop=BEFORE + int(r.frame_end) - int(r.frame_start), f=seq, d=det, b=ball,
                detected=round(float(np.mean([c == "1" for dm in det for c in dm])), 3))
        print(mid, len(wins), "clips")
    (OUT / "clips.json").write_text(json.dumps(clips, separators=(",", ":")), encoding="utf-8")
    sz = (OUT / "clips.json").stat().st_size / 1e6
    print(len(clips), "clips,", round(sz, 2), "MB; mean share of player positions detected",
          round(np.mean([c["detected"] for c in clips.values()]), 3))


if __name__ == "__main__":
    main()
