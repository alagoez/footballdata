"""Season stand-ins rebuilt match by match from the dynamic events of the 20 open matches.

Why: the season aggregates that supply a hybrid prior's covariate already contain the open matches. In the
version-3 test the covariate therefore "saw" the held-out matches (leakage). If the stand-in can be counted in each
open match, the held-out matches can be subtracted from the season total, which removes the leak.

The rules below are my reading of SkillCorner's aggregate names; calibration() compares the rebuilt counts with the
season rates, so the fit of each rule is measured, not assumed. Physical stand-ins (sprint distance, high-intensity
actions) need tracking data for every match and cannot be rebuilt here.
The season aggregates count only performances of 60+ minutes in one position group (their smallest per-match
average is 60.4 minutes), so only open matches of 60+ minutes in the same position group are subtracted
("included" below).
Run from the repository root:  python 09-scouting-system/standins.py  ->  data/skillcorner/standin_per_match.csv
"""
from pathlib import Path
import json

import pandas as pd

DATA = Path("data/skillcorner")
RUN_SUBTYPE = {"behind_runs": "behind", "cross_receiver_runs": "cross_receiver", "ahead_runs": "run_ahead_of_the_ball",
               "overlap_runs": "overlap", "underlap_runs": "underlap", "halfspace_runs": "pulling_half_space",
               "wide_runs": "pulling_wide", "dropping_runs": "dropping_off", "coming_short_runs": "coming_short",
               "support_runs": "support"}
LINE = ["first_line_break", "second_last_line_break", "last_line_break"]


def match_rows(folder):
    mid = int(folder.name)
    ev = pd.read_csv(folder / f"{mid}_dynamic_events.csv", low_memory=False)
    meta = json.loads((folder / f"{mid}_match.json").read_text(encoding="utf-8"))
    runs = ev[ev.event_type == "off_ball_run"]
    po = ev[ev.event_type == "passing_option"]
    passes = ev[(ev.event_type == "player_possession") & (ev.end_type == "pass")]
    tgt = po[po.targeted == True]  # noqa: E712   the option the pass went to, credited to the passer
    brk = po[LINE].eq(True).any(axis=1)
    counts = {k: runs[runs.event_subtype == v].groupby("player_id").size() for k, v in RUN_SUBTYPE.items()}
    counts.update({
        "box_runs": runs[runs.penalty_area_end == True].groupby("player_id").size(),  # noqa: E712
        "dangerous_runs_received": runs[(runs.dangerous == True) & (runs.received == True)].groupby("player_id").size(),  # noqa: E712
        "passes": passes.groupby("player_id").size(),
        "line_breaking_passes": passes[passes[LINE].eq(True).any(axis=1)].groupby("player_id").size(),
        "quick_passes": passes[passes.quick_pass == True].groupby("player_id").size(),  # noqa: E712
        "long_passes": passes[passes.pass_range == "long"].groupby("player_id").size(),
        "options_offered": po.groupby("player_id").size(),
        "options_through_lines": po[brk].groupby("player_id").size(),
        "passes_to_runs": tgt[tgt.associated_off_ball_run_event_id.notna()].groupby("player_in_possession_id").size(),
        "dangerous_passes": tgt[tgt.dangerous == True].groupby("player_in_possession_id").size(),  # noqa: E712
    })
    rows = []
    for p in meta["players"]:
        t = p["playing_time"]["total"]
        if not t:
            continue
        r = dict(player_id=p["id"], match_id=mid, tip=t.get("minutes_tip") or 0.0,
                 minutes=t.get("minutes_played") or 0.0, position_group=p["player_role"]["position_group"])
        for k, s in counts.items():
            r[k] = int(s.get(p["id"], 0))
        rows.append(r)
    return rows


def included(sp):
    """Open player-matches that the season aggregates would contain: 60+ minutes, keyed by position group."""
    return sp[sp.minutes >= 60]


def calibration(sp, season):
    """Rebuilt open-match count / count expected from the season rate over the same open minutes, pooled over
    player-position rows, and the Spearman correlation of the two rates (rows with 60+ open TIP minutes)."""
    key = ["player_id", "position_group"]
    tot = included(sp).groupby(key).sum(numeric_only=True)
    out = {}
    for m in [c for c in sp.columns if c not in ("player_id", "match_id", "tip", "minutes", "position_group")]:
        s = season[key + [m, "tip_season"]].dropna().set_index(key)
        j = tot[[m, "tip"]].join(s, rsuffix="_season", how="inner")
        j = j[j.tip >= 60]
        expected = (j[f"{m}_season"] / j.tip_season * j.tip).sum()
        out[m] = dict(ratio=round(float(j[m].sum() / expected), 2),
                      rho=round(float((j[m] / j.tip).corr(j[f"{m}_season"] / j.tip_season, method="spearman")), 2),
                      n=int(len(j)), open_share=round(float((j.tip / j.tip_season).median()), 2))
    return out


def season_counts():
    from roles import METRICS
    key = ["player_id", "position_group"]
    rows = []
    for f in ("obr", "passing"):
        df = pd.read_csv(DATA / "aggregates" / f"{f}.csv")
        df["tip_season"] = df.minutes_tip * df.performance_included_count
        keep = {m: col for m, (col, kind, *_ ) in METRICS.items() if kind == "count" and col in df.columns}
        for m, col in keep.items():
            df[m] = df[col] * df.tip_season / 30
        rows.append(df[key + ["tip_season", *keep]].groupby(key).sum())
    a, b = rows
    return a.drop(columns="tip_season").join(b, how="outer").reset_index()


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    rows = []
    for folder in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.isdigit()):
        rows += match_rows(folder)
    sp = pd.DataFrame(rows)
    sp.to_csv(DATA / "standin_per_match.csv", index=False)
    cal = calibration(sp, season_counts())
    (Path(__file__).parent / "outputs" / "standin_calibration.json").write_text(json.dumps(cal, indent=1))
    print(len(sp), "player-match rows")
    for m, c in cal.items():
        print(f"{m:26} ratio={c['ratio']:5} rho={c['rho']:5} n={c['n']} open share of season TIP={c['open_share']}")


if __name__ == "__main__":
    main()
