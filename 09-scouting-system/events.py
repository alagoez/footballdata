"""SkillCorner metrics that the open season aggregates do not contain, built from the dynamic events of the 20 open
A-League matches. One row per player: counts, exposures (team-possession and out-of-possession minutes from each
match file) and, for share metrics, numerators and denominators.

Definitions follow the metric names of SkillCorner's "Smarter Scouting" series; the exact rules below are mine and
are written out so they can be checked:
- Possessions in build-up / create / finish: player possessions in that team phase.
- Carries at speed: player possessions with a carry and an average speed above 15 km/h.
- Forward momentum: player possessions SkillCorner flags with forward momentum.
- Receptions in tight spaces: player possessions whose space constraint at the start is "hard" or "very hard".
- Passing options in build-up / through the first line / through the second-last line: passing-option events.
- Pass attempts through the first / second-last line: player possessions ending in a pass that breaks that line.
- Pass attempts to cross-receiver runs / runs in behind: targeted passing options on runs of that type, credited to
  the passer.
- Off-ball runs in transition: off-ball runs while the team is in a transition or quick-break phase.
- On-ball engagements (out of possession), in transition (defending a transition or a quick break), and recovery
  presses.
- Direct disruption or regain %, stop or reduce possession danger %: shares of on-ball engagements.
Run from the repository root:  python 09-scouting-system/events.py   ->  data/skillcorner/event_metrics.csv
"""
from pathlib import Path
import json

import pandas as pd

DATA = Path("data/skillcorner")
TIGHT = {"hard", "very_hard"}


def match_rows(folder):
    mid = int(folder.name)
    ev = pd.read_csv(folder / f"{mid}_dynamic_events.csv", low_memory=False)
    meta = json.loads((folder / f"{mid}_match.json").read_text(encoding="utf-8"))
    expo = {}
    for p in meta["players"]:
        t = p["playing_time"]["total"]
        if t:
            expo[p["id"]] = dict(tip=t.get("minutes_tip") or 0.0, otip=t.get("minutes_otip") or 0.0)
    pp = ev[ev.event_type == "player_possession"]
    po = ev[ev.event_type == "passing_option"]
    obe = ev[ev.event_type == "on_ball_engagement"]
    runs = ev[ev.event_type == "off_ball_run"]
    passes = pp[pp.end_type == "pass"]
    counts = {
        "poss_buildup": pp[pp.team_in_possession_phase_type == "build_up"].groupby("player_id").size(),
        "poss_create": pp[pp.team_in_possession_phase_type == "create"].groupby("player_id").size(),
        "poss_finish": pp[pp.team_in_possession_phase_type == "finish"].groupby("player_id").size(),
        "carries_at_speed": pp[(pp.carry == True) & (pp.speed_avg > 15)].groupby("player_id").size(),  # noqa: E712
        "forward_momentum": pp[pp.forward_momentum == True].groupby("player_id").size(),  # noqa: E712
        "tight_receptions": pp[pp.space_constraint_start.isin(TIGHT)].groupby("player_id").size(),
        "options_buildup": po[po.team_in_possession_phase_type == "build_up"].groupby("player_id").size(),
        "options_first_line": po[po.first_line_break == True].groupby("player_id").size(),  # noqa: E712
        "options_second_last": po[po.second_last_line_break == True].groupby("player_id").size(),  # noqa: E712
        "passes_first_line": passes[passes.first_line_break == True].groupby("player_id").size(),  # noqa: E712
        "passes_second_last": passes[passes.second_last_line_break == True].groupby("player_id").size(),  # noqa: E712
        "passes_to_cross_runs": po[(po.targeted == True) & (po.associated_off_ball_run_subtype == "cross_receiver")]  # noqa: E712
                                .groupby("player_in_possession_id").size(),
        "passes_to_behind_runs": po[(po.targeted == True) & (po.associated_off_ball_run_subtype == "behind")]  # noqa: E712
                                 .groupby("player_in_possession_id").size(),
        "runs_transition": runs[runs.team_in_possession_phase_type.isin(["transition", "quick_break"])].groupby("player_id").size(),
        "obe": obe.groupby("player_id").size(),
        "obe_transition": obe[obe.team_out_of_possession_phase_type.isin(["defending_transition", "defending_quick_break"])]
                          .groupby("player_id").size(),
        "recovery_press": obe[obe.event_subtype == "recovery_press"].groupby("player_id").size(),
        "obe_direct": obe[obe.end_type.isin(["direct_regain", "direct_disruption"])].groupby("player_id").size(),
        "obe_stop_reduce": obe[(obe.stop_possession_danger == True) | (obe.reduce_possession_danger == True)]  # noqa: E712
                           .groupby("player_id").size(),
    }
    rows = []
    for pid, e in expo.items():
        if e["tip"] + e["otip"] < 5:
            continue
        r = dict(player_id=pid, match_id=mid, tip=e["tip"], otip=e["otip"])
        for k, s in counts.items():
            r[k] = int(s.get(pid, 0))
        rows.append(r)
    return rows


def main():
    rows = []
    for folder in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name.isdigit()):
        if (folder / f"{folder.name}_dynamic_events.csv").exists():
            rows += match_rows(folder)
    per_match = pd.DataFrame(rows)
    per_match.to_csv(DATA / "event_metrics_per_match.csv", index=False)
    tot = per_match.drop(columns="match_id").groupby("player_id").sum()
    tot["matches_ev"] = per_match.groupby("player_id").size()
    tot.to_csv(DATA / "event_metrics.csv")
    print(per_match.match_id.nunique(), "matches,", len(tot), "players; median matches per player",
          tot.matches_ev.median(), "; median TIP minutes", round(tot.tip.median(), 1))


if __name__ == "__main__":
    main()
