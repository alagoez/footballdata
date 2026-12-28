"""Team-match metrics from StatsBomb events and 360 frames, Euro 2024.

StatsBomb coordinates are 120 x 80 yards, and every event is oriented so that the acting team attacks towards
x = 120. Distances reported here are converted to metres (105 x 68 m pitch).

Definitions, with their sources:
- PPDA: opponent completed passes in their own 60% of the pitch / the team's tackles, interceptions, fouls,
  blocks and "dribbled past" events outside its own defending 40% (StatsBomb / Hudl glossary).
- High turnovers: possessions the team starts within 40 m of the opponent's goal (StatsBomb's definition).
- Counterpressing: pressure events within 5 s of losing the ball, which StatsBomb flags as `counterpress`.
  The tactical idea and its value are studied in Bauer & Anzer (2021, Data Mining and Knowledge Discovery).
- Field tilt: the team's share of all passes played in the final third by both teams.
- Progression: Expected Threat added by successful moves (02-value-models), by channel of the pitch.
- Line height (360): at the opponent's open-play passes, the deepest visible outfield defender's distance from
  his own goal. A frame is used only when the camera's visible area reaches at least 5 m behind that defender,
  so an unseen deeper defender cannot be missed (the broadcast-visibility issue of 06-skillcorner-broadcast).
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from matplotlib.path import Path as Poly

DATA = Path("data/sb_euro2024")
YD = 105 / 120                     # metres per StatsBomb x unit (y: 68/80 = 0.85, the same within 3%)
DEF_ACTIONS = {"Interception", "Foul Committed", "Block", "Dribbled Past"}


def matches():
    m = pd.read_parquet(DATA / "matches.parquet")
    return m.sort_values(["match_date", "kick_off"]).reset_index(drop=True)


def events(mid):
    raw = json.loads((DATA / f"events_{mid}.json").read_text(encoding="utf-8"))
    rows = []
    for e in raw:
        t = e["type"]["name"]
        loc = e.get("location") or [np.nan, np.nan]
        r = dict(id=e["id"], index=e["index"], period=e["period"], minute=e["minute"], second=e["second"],
                 type=t, team=e["team"]["name"], player=(e.get("player") or {}).get("name"),
                 possession=e["possession"], possession_team=e["possession_team"]["name"],
                 play_pattern=e["play_pattern"]["name"], x=loc[0], y=loc[1],
                 counterpress=bool(e.get("counterpress")), duration=e.get("duration") or 0.0)
        if t == "Pass":
            p = e["pass"]
            r.update(end_x=p["end_location"][0], end_y=p["end_location"][1], outcome=(p.get("outcome") or {}).get("name"),
                     pass_type=(p.get("type") or {}).get("name"), length=p.get("length"), cross=bool(p.get("cross")),
                     cut_back=bool(p.get("cut_back")))
        elif t == "Shot":
            s = e["shot"]
            r.update(xg=s.get("statsbomb_xg", 0.0), shot_type=s["type"]["name"], outcome=s["outcome"]["name"])
        elif t == "Duel":
            r.update(duel_type=e["duel"]["type"]["name"])
        rows.append(r)
    return pd.DataFrame(rows)


def frames360(mid):
    raw = json.loads((DATA / f"three-sixty_{mid}.json").read_text(encoding="utf-8"))
    return {f["event_uuid"]: f for f in raw}


def ppda(ev, team):
    opp = ev[(ev.team != team) & (ev.type == "Pass") & ev.outcome.isna() & (ev.x < 72)]
    da = ev[(ev.team == team) & (ev.x > 48) & ((ev.type.isin(DEF_ACTIONS)) |
                                               ((ev.type == "Duel") & (ev.get("duel_type") == "Tackle")))]
    return len(opp) / max(len(da), 1)


def high_turnovers(ev, team):
    first = ev[ev.type.isin(["Pass", "Carry", "Shot", "Dribble", "Ball Recovery", "Interception", "Duel"])]
    first = first.sort_values("index").groupby("possession").head(1)
    own = first[(first.possession_team == team) & (first.team == team) & (first.play_pattern == "Regular Play")]
    # 40 m from goal = 120 - 40/YD in StatsBomb units
    high = own[own.x >= 120 - 40 / YD]
    shots = ev[(ev.type == "Shot") & (ev.team == team)].possession.unique()
    return len(high), int(high.possession.isin(shots).sum())


def line_frames(ev, f360, team):
    """Line height and ball depth (m from the defending team's goal) at the opponent's open-play passes."""
    rows = []
    passes = ev[(ev.team != team) & (ev.type == "Pass") & (ev.play_pattern == "Regular Play")]
    for e in passes.itertuples():
        fr = f360.get(e.id)
        if fr is None:
            continue
        defs = np.array([p["location"] for p in fr["freeze_frame"] if not p["teammate"] and not p["keeper"]])
        if len(defs) < 4:
            continue
        deepest = defs[np.argmax(defs[:, 0])]
        va = np.array(fr["visible_area"]).reshape(-1, 2)
        behind = np.array([[min(deepest[0] + 5 / YD, 120), deepest[1]]])
        if not Poly(va).contains_points(behind)[0]:
            continue
        rows.append(dict(line_m=(120 - deepest[0]) * YD, ball_m=(120 - e.x) * YD))
    return pd.DataFrame(rows)


def channel(y_sb):
    """StatsBomb y (0 at the attacking team's left touchline) -> left / centre / right channel."""
    return np.where(y_sb < 80 / 3, "left", np.where(y_sb > 160 / 3, "right", "centre"))


def team_match(ev, f360, team, xt_actions=None, game_id=None, team_id=None):
    opp = [t for t in ev.team.dropna().unique() if t != team][0]
    passes = ev[ev.type == "Pass"]
    shots = ev[ev.type == "Shot"]
    ft = passes[passes.x >= 80]
    pens = shots.shot_type == "Penalty"
    sp = shots.play_pattern.isin(["From Corner", "From Free Kick"]) | (shots.shot_type == "Free Kick")   # corners and free kicks
    gk = passes[(passes.team == team) & (passes.pass_type == "Goal Kick")]
    ht, ht_shot = high_turnovers(ev, team)
    lf = line_frames(ev, f360, team)
    r = dict(team=team, opponent=opp,
             pass_share=float((passes.team == team).mean()),
             field_tilt=float((ft.team == team).mean()),
             ppda=ppda(ev, team),
             high_turnovers=ht, high_turnover_shots=ht_shot,
             counterpressures=int(((ev.type == "Pressure") & (ev.team == team) & ev.counterpress).sum()),
             np_xg_for=float(shots[(shots.team == team) & ~pens].xg.sum()),
             np_xg_against=float(shots[(shots.team != team) & ~pens].xg.sum()),
             shots_for=int(((shots.team == team) & ~pens).sum()),
             shots_against=int(((shots.team != team) & ~pens).sum()),
             setpiece_xg_for=float(shots[(shots.team == team) & sp & ~pens].xg.sum()),
             setpiece_xg_against=float(shots[(shots.team != team) & sp & ~pens].xg.sum()),
             counter_xg_against=float(shots[(shots.team != team) & (shots.play_pattern == "From Counter")].xg.sum()),
             crosses=int(((passes.team == team) & passes.cross).sum()),
             goal_kicks_short_pct=float(100 * (gk.length < 35).mean()) if len(gk) else np.nan,
             line_frames=len(lf),
             line_height_m=float(lf.line_m.median()) if len(lf) else np.nan,
             line_gap_m=float((lf.ball_m - lf.line_m).median()) if len(lf) else np.nan)
    if xt_actions is not None:
        a = xt_actions[(xt_actions.game_id == game_id) & (xt_actions.team_id == team_id) & (xt_actions.xt > 0)]
        tot = a.xt.sum()
        for ch in ("left", "centre", "right"):
            # SPADL y runs 0..68 with the attacking team's right touchline at 0 (left-to-right play)
            m = (a.end_y > 68 * 2 / 3) if ch == "left" else (a.end_y < 68 / 3) if ch == "right" else a.end_y.between(68 / 3, 68 * 2 / 3)
            r[f"xt_share_{ch}"] = float(a[m].xt.sum() / tot) if tot > 0 else np.nan
    return r
