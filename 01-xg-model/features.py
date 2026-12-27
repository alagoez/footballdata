"""Shot features for the xG model. StatsBomb pitch: 120 x 80 units, attacking goal at x = 120, posts at y = 36 and 44."""
import json

import numpy as np
import pandas as pd

GOAL_X, POST_L, POST_R = 120.0, 36.0, 44.0

BASE = ["distance", "angle"]
FULL = BASE + ["is_header", "is_free_kick", "first_time", "under_pressure",
               "defenders_in_cone", "gk_off_line"]


def _in_triangle(p, a, b, c):
    """True if point p lies inside triangle abc (sign test)."""
    def s(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
    neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (neg and pos)


def _freeze_features(frame_json, x, y):
    """Opponents (keeper included) inside the shooter-to-posts triangle, and keeper distance off the goal line."""
    if not isinstance(frame_json, str):
        return np.nan, np.nan
    players = json.loads(frame_json)
    shooter, left, right = (x, y), (GOAL_X, POST_L), (GOAL_X, POST_R)
    cone, gk = 0, np.nan
    for pl in players:
        if pl.get("teammate"):
            continue
        loc = pl["location"]
        if _in_triangle(loc, shooter, left, right):
            cone += 1
        if pl.get("position", {}).get("name") == "Goalkeeper":
            gk = GOAL_X - loc[0]
    return cone, gk


def build(shots: pd.DataFrame) -> pd.DataFrame:
    """Non-penalty shots in regular play, with features and the target `goal`."""
    df = shots[(shots["period"] < 5) & (~shots["shot_type"].isin(["Penalty", "Kick Off"]))].copy()
    df[["x", "y"]] = pd.DataFrame(df["location"].tolist(), index=df.index).iloc[:, :2]
    dx, dy = GOAL_X - df["x"], (POST_L + POST_R) / 2 - df["y"]
    df["distance"] = np.hypot(dx, dy)
    # Angle subtended by the two posts, seen from the shot location (radians).
    df["angle"] = np.arctan2(8 * dx, dx ** 2 + dy ** 2 - 16)
    df.loc[df["angle"] < 0, "angle"] += np.pi
    df["is_header"] = (df["shot_body_part"] == "Head").astype(int)
    df["is_free_kick"] = (df["shot_type"] == "Free Kick").astype(int)
    df["first_time"] = df["shot_first_time"].eq(True).astype(int)
    df["under_pressure"] = df["under_pressure"].eq(True).astype(int)
    ff = [_freeze_features(f, x, y) for f, x, y in zip(df["shot_freeze_frame"], df["x"], df["y"])]
    df["defenders_in_cone"], df["gk_off_line"] = zip(*ff)
    # A keeper far off his line is an open goal; beyond 30 units the extra distance adds nothing.
    df["gk_off_line"] = df["gk_off_line"].clip(0, 30)
    # Shots without a freeze frame get the training medians at fit time (see train_xg.py).
    df["goal"] = (df["shot_outcome"] == "Goal").astype(int)
    return df
