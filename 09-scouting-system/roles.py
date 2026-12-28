"""Role definitions: ten archetypes from SkillCorner's "Smarter Scouting" series (Nov-Dec 2025), mapped to the
columns of SkillCorner's open A-League 2024/25 season aggregates.

Not every metric of the series is in the open aggregates (possession phases, on-ball engagements, carries at speed,
forward momentum, receptions in tight spaces). Where one is missing, the closest available column is used and
marked `proxy`, so the README can list every substitution.

Metric kinds decide the noise model in model.py:
- "count": a count per 30 minutes of team possession (P30 TIP) or per 30 minutes out of possession (P30 OTIP),
  shrunk with a Gamma-Poisson model.
- "phys": a per-match physical average, shrunk with a normal model whose match-to-match noise is a published
  coefficient of variation.
- "peak": a season peak (PSV-99, time to sprint), not shrunk; needs 5+ matches.
"""

# key: (column, kind, label, direction, cv)   direction -1 = lower is better; cv only for "phys"
METRICS = {
    # off-ball runs, P30 TIP (obr.csv)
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
    # passing, P30 TIP (passing.csv)
    "passes": ("pass_count_attempted_p30tip", "count", "Passes attempted", 1, None),
    "options_offered": ("passopportunity_count_p30tip", "count", "Passing options offered", 1, None),
    "options_through_lines": ("passopportunity_count_linebreak_p30tip", "count", "Options offered through a line", 1, None),
    "line_breaking_passes": ("pass_count_linebreak_attempted_p30tip", "count", "Line-breaking passes", 1, None),
    "passes_to_runs": ("pass_count_torun_attempted_p30tip", "count", "Passes to runs", 1, None),
    "dangerous_passes": ("pass_count_dangerous_attempted_p30tip", "count", "Dangerous passes", 1, None),
    "quick_passes": ("pass_count_quickpass_attempted_p30tip", "count", "Quick passes", 1, None),
    "long_passes": ("pass_count_longrange_attempted_p30tip", "count", "Long passes", 1, None),
    # physical (physical.csv), per 90 unless stated
    "hi_distance": ("hi_distance_full_all", "phys", "High-intensity distance per 90 (m)", 1, 0.162),
    "sprint_distance": ("sprint_distance_full_all", "phys", "Sprint distance per 90 (m)", 1, 0.308),
    "hi_count_otip": ("hi_count_full_otip", "phys_otip", "High-intensity actions per 30 OTIP", 1, 0.162),
    "high_decels": ("highdecel_count_full_all", "phys", "High decelerations per 90", 1, 0.162),
    "psv99": ("psv99", "peak", "PSV-99 (km/h)", 1, None),
    "time_to_sprint": ("timetosprint_top3", "peak", "Time to sprint, best 3 (s)", -1, None),
}

# role: (position group in the data, SkillCorner archetype, [(metric, proxy-for or None)])
ROLES = {
    "Ball-playing centre-back": ("Central Defender", "Ball-Playing Centre-Back", [
        ("passes", "Possessions in build-up"), ("line_breaking_passes", "Pass attempts through first / second-last line"),
        ("long_passes", None), ("dropping_runs", None), ("support_runs", None)]),
    "Physical centre-back": ("Central Defender", "Physical and Aggressive Centre-Back", [
        ("psv99", None), ("time_to_sprint", None), ("hi_count_otip", "Recovery press engagements"),
        ("high_decels", "Direct disruption / regain %")]),
    "Intense full-back": ("Full Back", "Intense Full-Back", [
        ("hi_distance", None), ("overlap_runs", None), ("ahead_runs", None),
        ("passes_to_runs", "Pass attempts to cross-receiver runs"), ("hi_count_otip", "Recovery press engagements")]),
    "Inverted full-back": ("Full Back", "Inverted Full-Back", [
        ("options_through_lines", "Passing options through first line"), ("line_breaking_passes", "Pass attempts through second-last line"),
        ("underlap_runs", "Possessions in create"), ("halfspace_runs", "Forward momentum")]),
    "Number 6": ("Midfield", "Number 6", [
        ("options_offered", "Passing options in build-up"), ("passes", "Possessions in build-up"),
        ("options_through_lines", "Passing options through first line"), ("line_breaking_passes", "Pass attempts through second-last line")]),
    "Box-to-box midfielder": ("Midfield", "Box-to-Box", [
        ("hi_distance", None), ("ahead_runs", "Possessions in finish"), ("box_runs", "Possessions in finish"),
        ("hi_count_otip", "On-ball engagements, out of possession")]),
    "Wide winger": ("Wide Attacker", "Wide Winger", [
        ("psv99", None), ("sprint_distance", "Carries at speed"), ("ahead_runs", None), ("behind_runs", None),
        ("wide_runs", "Pass attempts to cross-receiver runs")]),
    "Inverted winger": ("Wide Attacker", "Inverted Winger", [
        ("halfspace_runs", "Passing options through second-last line"), ("dangerous_runs_received", "Receptions in tight spaces"),
        ("dangerous_passes", "Possessions in finish"), ("passes_to_runs", "Pass attempts to runs in behind")]),
    "Direct striker": ("Center Forward", "Direct Striker", [
        ("behind_runs", None), ("dangerous_behind_runs", None), ("cross_receiver_runs", None), ("psv99", None),
        ("sprint_distance", None)]),
    "Link-up striker": ("Center Forward", "Link-Up Striker", [
        ("coming_short_runs", None), ("dropping_runs", "Passing options through second-last line"), ("quick_passes", None),
        ("passes_to_runs", "Pass attempts to runs in behind / cross-receiver runs")]),
}
