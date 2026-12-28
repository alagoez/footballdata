"""Role definitions: ten archetypes from SkillCorner's "Smarter Scouting" series (Nov-Dec 2025).

Version 2 uses SkillCorner's own metric for every slot. Metrics missing from the open season aggregates are built
from the dynamic events of the 20 open matches (events.py, kinds "ev_*"). PROXIES keeps the stand-ins version 1
used, so model.py can measure how well each stand-in tracked the real metric.

Kinds and noise models (model.py):
- "count": season count per 30 min of team possession (P30 TIP), Gamma-Poisson.
- "ev_tip" / "ev_otip": event-data count per 30 min in / out of possession, Gamma-Poisson. A player with no event
  coverage keeps the prior: league average with the full between-player uncertainty.
- "ev_share": share of on-ball engagements, Beta-binomial.
- "ev_value": summed possession value per 30 min in possession (xT from project 02, SkillCorner's EPV), normal-normal
  with the within-player match-to-match variance estimated from the 20 matches (noise.value_noise).
- "phys" / "phys_otip": per-match physical average, normal-normal with a published match-to-match CV.
- "peak": season peak (PSV-99, time to sprint), not shrunk; needs 5+ matches.
"""

# key: (column, kind, label, direction, cv or denominator)   direction -1 = lower is better
METRICS = {
    # season aggregates: off-ball runs and passing, P30 TIP
    "behind_runs": ("behindrun_count_p30tip", "count", "Runs in behind", 1, None),
    "dangerous_behind_runs": ("behindrun_count_dangerous_p30tip", "count", "Dangerous runs in behind", 1, None),
    "cross_receiver_runs": ("crossreceiverrun_count_p30tip", "count", "Cross-receiver runs", 1, None),
    "ahead_runs": ("aheadoftheballrun_count_p30tip", "count", "Runs ahead of the ball", 1, None),
    "overlap_runs": ("overlaprun_count_p30tip", "count", "Overlap runs", 1, None),
    "underlap_runs": ("underlaprun_count_p30tip", "count", "Underlap runs", 1, None),
    "halfspace_runs": ("pullinghalfspacerun_count_p30tip", "count", "Runs into the half-space", 1, None),
    "wide_runs": ("pullingwiderun_count_p30tip", "count", "Runs pulling wide", 1, None),
    "dropping_runs": ("droppingoffrun_count_p30tip", "count", "Dropping-off runs", 1, None),
    "coming_short_runs": ("comingshortrun_count_p30tip", "count", "Coming-short runs", 1, None),
    "support_runs": ("supportrun_count_p30tip", "count", "Support runs", 1, None),
    "box_runs": ("offballrun_count_penaltyarea_p30tip", "count", "Runs into the box", 1, None),
    "dangerous_runs_received": ("offballrun_count_dangerous_received_p30tip", "count", "Dangerous runs found by a pass", 1, None),
    "passes": ("pass_count_attempted_p30tip", "count", "Passes attempted", 1, None),
    "options_offered": ("passopportunity_count_p30tip", "count", "Passing options offered", 1, None),
    "options_through_lines": ("passopportunity_count_linebreak_p30tip", "count", "Options offered through a line", 1, None),
    "line_breaking_passes": ("pass_count_linebreak_attempted_p30tip", "count", "Line-breaking passes", 1, None),
    "passes_to_runs": ("pass_count_torun_attempted_p30tip", "count", "Passes to runs", 1, None),
    "dangerous_passes": ("pass_count_dangerous_attempted_p30tip", "count", "Dangerous passes", 1, None),
    "quick_passes": ("pass_count_quickpass_attempted_p30tip", "count", "Quick passes", 1, None),
    "long_passes": ("pass_count_longrange_attempted_p30tip", "count", "Long passes", 1, None),
    # season aggregates: physical
    "hi_distance": ("hi_distance_full_all", "phys", "High-intensity distance per 90 (m)", 1, 0.162),
    "sprint_distance": ("sprint_distance_full_all", "phys", "Sprint distance per 90 (m)", 1, 0.308),
    "hi_count_otip": ("hi_count_full_otip", "phys_otip", "High-intensity actions per 30 OTIP", 1, 0.162),
    "high_decels": ("highdecel_count_full_all", "phys", "High decelerations per 90", 1, 0.162),
    "psv99": ("psv99", "peak", "PSV-99 (km/h)", 1, None),
    "time_to_sprint": ("timetosprint_top3", "peak", "Time to sprint, best 3 (s)", -1, None),
    # dynamic events of the 20 open matches (events.py)
    "poss_buildup": ("poss_buildup", "ev_tip", "Possessions in build-up", 1, None),
    "poss_create": ("poss_create", "ev_tip", "Possessions in create", 1, None),
    "poss_finish": ("poss_finish", "ev_tip", "Possessions in finish", 1, None),
    "carries_at_speed": ("carries_at_speed", "ev_tip", "Carries at speed", 1, None),
    "forward_momentum": ("forward_momentum", "ev_tip", "Forward momentum", 1, None),
    "tight_receptions": ("tight_receptions", "ev_tip", "Receptions in tight spaces", 1, None),
    "options_buildup": ("options_buildup", "ev_tip", "Passing options in build-up", 1, None),
    "options_first_line": ("options_first_line", "ev_tip", "Passing options through the first line", 1, None),
    "options_second_last": ("options_second_last", "ev_tip", "Passing options through the second-last line", 1, None),
    "passes_first_line": ("passes_first_line", "ev_tip", "Pass attempts through the first line", 1, None),
    "passes_second_last": ("passes_second_last", "ev_tip", "Pass attempts through the second-last line", 1, None),
    "passes_to_cross_runs": ("passes_to_cross_runs", "ev_tip", "Pass attempts to cross-receiver runs", 1, None),
    "passes_to_behind_runs": ("passes_to_behind_runs", "ev_tip", "Pass attempts to runs in behind", 1, None),
    "runs_transition": ("runs_transition", "ev_tip", "Off-ball runs in transition", 1, None),
    "obe": ("obe", "ev_otip", "On-ball engagements (P30 OTIP)", 1, None),
    "obe_transition": ("obe_transition", "ev_otip", "On-ball engagements in transition (P30 OTIP)", 1, None),
    "recovery_press": ("recovery_press", "ev_otip", "Recovery press engagements (P30 OTIP)", 1, None),
    # value models, not part of SkillCorner's role lists: shown as headline metrics (xt_events.py)
    "xt_added": ("xt", "ev_value", "xT added (P30 TIP)", 1, None),
    "epv_added": ("epv", "ev_value", "SkillCorner EPV added (P30 TIP)", 1, None),
    "direct_regain_pct": ("obe_direct", "ev_share", "Direct disruption or regain %", 1, "obe"),
    "stop_reduce_pct": ("obe_stop_reduce", "ev_share", "Stop or reduce possession danger %", 1, "obe"),
}

# role: (position group, SkillCorner archetype, [metrics])  -- the metric lists of the series
ROLES = {
    "Ball-playing centre-back": ("Central Defender", "Ball-Playing Centre-Back",
                                 ["poss_buildup", "passes_first_line", "passes_second_last", "dropping_runs", "support_runs"]),
    "Physical centre-back": ("Central Defender", "Physical and Aggressive Centre-Back",
                             ["psv99", "time_to_sprint", "recovery_press", "direct_regain_pct", "stop_reduce_pct"]),
    "Intense full-back": ("Full Back", "Intense Full-Back",
                          ["hi_distance", "overlap_runs", "ahead_runs", "passes_to_cross_runs", "recovery_press"]),
    "Inverted full-back": ("Full Back", "Inverted Full-Back",
                           ["options_first_line", "passes_second_last", "poss_create", "forward_momentum", "obe_transition"]),
    "Number 6": ("Midfield", "Number 6",
                 ["options_buildup", "poss_buildup", "options_first_line", "passes_second_last", "stop_reduce_pct"]),
    "Box-to-box midfielder": ("Midfield", "Box-to-Box",
                              ["hi_distance", "poss_buildup", "poss_finish", "carries_at_speed", "obe"]),
    "Wide winger": ("Wide Attacker", "Wide Winger",
                    ["psv99", "carries_at_speed", "ahead_runs", "behind_runs", "passes_to_cross_runs"]),
    "Inverted winger": ("Wide Attacker", "Inverted Winger",
                        ["options_second_last", "tight_receptions", "forward_momentum", "poss_finish", "passes_to_behind_runs"]),
    "Direct striker": ("Center Forward", "Direct Striker",
                       ["behind_runs", "cross_receiver_runs", "runs_transition", "psv99", "sprint_distance"]),
    "Link-up striker": ("Center Forward", "Link-Up Striker",
                        ["options_second_last", "coming_short_runs", "quick_passes", "passes_to_behind_runs", "passes_to_cross_runs"]),
}

# version 1 stand-ins: (position group, proxy used, real metric it stood for)
PROXIES = [
    ("Central Defender", "passes", "poss_buildup"), ("Central Defender", "line_breaking_passes", "passes_first_line"),
    ("Central Defender", "line_breaking_passes", "passes_second_last"), ("Central Defender", "hi_count_otip", "recovery_press"),
    ("Central Defender", "high_decels", "direct_regain_pct"),
    ("Full Back", "passes_to_runs", "passes_to_cross_runs"), ("Full Back", "hi_count_otip", "recovery_press"),
    ("Full Back", "options_through_lines", "options_first_line"), ("Full Back", "line_breaking_passes", "passes_second_last"),
    ("Full Back", "underlap_runs", "poss_create"), ("Full Back", "halfspace_runs", "forward_momentum"),
    ("Midfield", "options_offered", "options_buildup"), ("Midfield", "passes", "poss_buildup"),
    ("Midfield", "options_through_lines", "options_first_line"), ("Midfield", "line_breaking_passes", "passes_second_last"),
    ("Midfield", "ahead_runs", "poss_finish"), ("Midfield", "box_runs", "poss_finish"), ("Midfield", "hi_count_otip", "obe"),
    ("Wide Attacker", "sprint_distance", "carries_at_speed"), ("Wide Attacker", "wide_runs", "passes_to_cross_runs"),
    ("Wide Attacker", "halfspace_runs", "options_second_last"), ("Wide Attacker", "dangerous_runs_received", "tight_receptions"),
    ("Wide Attacker", "dangerous_passes", "poss_finish"), ("Wide Attacker", "passes_to_runs", "passes_to_behind_runs"),
    ("Center Forward", "dropping_runs", "options_second_last"), ("Center Forward", "passes_to_runs", "passes_to_behind_runs"),
]
