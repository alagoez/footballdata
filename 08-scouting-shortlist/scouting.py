"""Scouting shortlist: a direct centre-forward, 24 or younger, from the A-League 2024/25 (SkillCorner open data).

The brief: a club that plays on the break needs a striker who attacks the space behind the last line. The profile
follows SkillCorner's own "Direct Striker" archetype (Passarotti, 2025): runs in behind and cross-receiver runs per
30 minutes of team possession (P30 TIP), peak speed (PSV-99) and sprint distance per 90. One quality term is added:
runs in behind that SkillCorner rates as dangerous.

What is done to make a season of numbers safe to rank:
1. Shrinkage. A player seen in one match can top a raw table by luck. Run counts are shrunk with an empirical-Bayes
   Gamma-Poisson model (rates per 30 TIP minutes, prior fitted to all centre-forwards), in the spirit of Efron &
   Morris (1975). Sprint distance is shrunk with a normal model whose match-to-match noise is the coefficient of
   variation reported for sprint distance in the Premier League, 30.8% (Gregson et al., 2010).
2. Uncertainty. 4,000 draws from each player's posterior give the probability that he belongs in the top five.
3. Weights. The same 4,000 draws also use random weights (flat Dirichlet) over the five metrics, so the shortlist
   does not hang on one weighting choice.
4. A check of the Poisson assumption on four matches of SkillCorner event data (dispersion of off-ball run counts).
Age: forwards peak around 25 (Dendir, 2016); the brief takes players 24 or younger on 30 June 2025.
Run from the repository root:  python 08-scouting-shortlist/scouting.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
AGG = Path("data/skillcorner/aggregates")
RNG = np.random.default_rng(7)
DRAWS = 4000
MAX_AGE = 24
SEASON_END = pd.Timestamp("2025-06-30")
SPRINT_CV = 0.308              # Gregson et al. (2010), total sprint distance, match to match
RUNS = {"behindrun": "Runs in behind", "crossreceiverrun": "Cross-receiver runs",
        "behindrun_dangerous": "Dangerous runs in behind"}
ALL = list(RUNS) + ["psv99", "sprint_p90"]
LABEL = {**RUNS, "psv99": "PSV-99 (km/h)", "sprint_p90": "Sprint distance per 90 (m)"}


def load():
    ob = pd.read_csv(AGG / "obr.csv")
    ph = pd.read_csv(AGG / "physical.csv")
    ob = ob[ob.position_group == "Center Forward"].copy()
    ph = ph[ph.position_group == "Center Forward"].copy()
    ob["tip"] = ob.minutes_tip * ob.performance_included_count          # total team-possession minutes observed
    cols = {"behindrun": "behindrun_count_p30tip", "crossreceiverrun": "crossreceiverrun_count_p30tip",
            "behindrun_dangerous": "behindrun_count_dangerous_p30tip"}
    for k, c in cols.items():
        ob[f"{k}_n"] = ob[c] * ob.tip / 30
    # a player can have several rows (team changes); pool them
    g = ob.groupby("player_id").agg(name=("player_short_name", "first"), team=("team_name", "last"),
                                    birth=("player_birthdate", "first"), tip=("tip", "sum"),
                                    obr_matches=("performance_included_count", "sum"),
                                    **{f"{k}_n": (f"{k}_n", "sum") for k in cols})
    ph["sprint_total"] = ph.sprint_distance_full_all * ph.count_match
    ph["minutes_total"] = ph.minutes_full_all * ph.count_match
    p = ph.groupby("player_id").agg(psv99=("psv99", "max"), sprint_total=("sprint_total", "sum"),
                                    minutes=("minutes_total", "sum"), phys_matches=("count_match", "sum"))
    d = g.join(p, how="inner")
    d["sprint_p90"] = d.sprint_total / d.minutes * 90
    d["age"] = ((SEASON_END - pd.to_datetime(d.birth)).dt.days / 365.25).round(1)
    return d.reset_index()


def gamma_poisson_prior(n, expo):
    """Method-of-moments Gamma(a, b) prior for rates lambda (per unit exposure) from counts n with exposures expo."""
    r = n / expo
    m = np.average(r, weights=expo)
    v = np.average((r - m) ** 2, weights=expo) - m / np.mean(expo)    # remove the Poisson part of the spread
    v = max(v, 1e-6)
    return m * m / v, m / v


def posterior(d):
    """Posterior draws (DRAWS x players) for every metric, plus the posterior means."""
    expo = d.tip.to_numpy() / 30                                       # in units of 30 TIP minutes
    draws, means = {}, {}
    for k in RUNS:
        n = d[f"{k}_n"].to_numpy()
        a, b = gamma_poisson_prior(n, expo)
        draws[k] = RNG.gamma(a + n, 1 / (b + expo), size=(DRAWS, len(d)))
        means[k] = (a + n) / (b + expo)
        d[f"{k}_raw"] = n / expo
    # sprint distance per 90: normal-normal, observation variance from the published match-to-match CV
    x = d.sprint_p90.to_numpy()
    se2 = (SPRINT_CV * x) ** 2 / d.phys_matches.to_numpy()
    mu, tau2 = np.average(x, weights=1 / se2), max(np.var(x) - np.mean(se2), 1e-6)
    w = tau2 / (tau2 + se2)
    pm, pv = mu + w * (x - mu), w * se2
    draws["sprint_p90"] = RNG.normal(pm, np.sqrt(pv), size=(DRAWS, len(d)))
    means["sprint_p90"] = pm
    # PSV-99 is a season peak: no shrinkage, but it needs enough matches (filter below)
    draws["psv99"] = np.repeat(d.psv99.to_numpy()[None], DRAWS, axis=0)
    means["psv99"] = d.psv99.to_numpy()
    for k, v in means.items():
        d[f"{k}_post"] = v
    return draws


def zscore(a, ref):
    return (a - ref.mean()) / ref.std()


def dispersion_check():
    """Pearson dispersion of per-match off-ball-run counts per player, given each player's pooled rate per
    team-possession minute. About 1 means Poisson; above 1 means extra match-to-match variation."""
    rows = []
    for mid in (1925299, 1953632, 1996435, 2006229):
        ev = pd.read_csv(f"data/skillcorner/{mid}/{mid}_dynamic_events.csv", low_memory=False)
        meta = json.loads(Path(f"data/skillcorner/{mid}/{mid}_match.json").read_text(encoding="utf-8"))
        tip = {p["id"]: (p["playing_time"]["total"] or {}).get("minutes_tip") for p in meta["players"]}
        runs = ev[ev.event_type == "off_ball_run"].groupby("player_id").size()
        for pid, t in tip.items():
            if t and t >= 10:
                rows.append(dict(match=mid, player_id=pid, tip=t, runs=int(runs.get(pid, 0))))
    r = pd.DataFrame(rows)
    rate = r.groupby("player_id").runs.sum() / r.groupby("player_id").tip.sum()
    r["exp"] = r.player_id.map(rate) * r.tip
    multi = r[r.player_id.map(r.player_id.value_counts()) >= 2]
    chi = ((multi.runs - multi.exp) ** 2 / multi.exp.clip(lower=1e-9)).sum()
    dof = len(multi) - multi.player_id.nunique()
    return {"player_matches": len(multi), "players": int(multi.player_id.nunique()), "dispersion": float(chi / dof)}


def main():
    d = load()
    draws = posterior(d)
    pool = d.phys_matches >= 5                                         # PSV-99 and the prior need a few matches
    young = (d.age <= MAX_AGE) & pool
    # z-scores against all centre-forwards with 5+ matches, so the bar is the league's strikers, not just the young
    ref = {k: d.loc[pool, f"{k}_post"] for k in ALL}
    Z = np.stack([zscore(draws[k], ref[k]) for k in ALL], axis=2)      # (DRAWS, players, metrics)
    W = RNG.dirichlet(np.ones(len(ALL)), size=DRAWS)                   # random weights per draw
    score_draws = np.einsum("dpm,dm->dp", Z, W)
    d["score"] = np.mean([zscore(d[f"{k}_post"], ref[k]) for k in ALL], axis=0)   # equal weights, posterior means
    idx = np.flatnonzero(young)
    sd = score_draws[:, idx]
    ranks = (-sd).argsort(axis=1).argsort(axis=1) + 1
    d.loc[idx, "p_top5"] = (ranks <= 5).mean(axis=0)
    d.loc[idx, "rank_lo"] = np.percentile(ranks, 10, axis=0)
    d.loc[idx, "rank_hi"] = np.percentile(ranks, 90, axis=0)
    d.loc[idx, "rank_median"] = np.median(ranks, axis=0)
    for k in ALL:
        d[f"{k}_pct"] = d[f"{k}_post"].rank(pct=True).where(pool)      # percentile among CFs with 5+ matches
    raw_rank = d[young].assign(raw=np.mean([zscore(d.loc[young, f"{k}_raw"] if k in RUNS else d.loc[young, k],
                                                    d.loc[pool, f"{k}_raw"] if k in RUNS else d.loc[pool, k]) for k in ALL], axis=0))
    shortlist = d[young].sort_values(["p_top5", "score"], ascending=False)
    disp = dispersion_check()
    d.to_csv(OUT / "centre_forwards.csv", index=False, float_format="%.4f")
    raw_top = raw_rank.sort_values("raw", ascending=False).head(5)
    summary = {"centre_forwards": int(len(d)), "with_5_matches": int(pool.sum()), "eligible_24_or_younger": int(young.sum()),
               "shortlist": shortlist.head(8)[["name", "team", "age", "obr_matches", "phys_matches", "p_top5", "rank_lo", "rank_hi",
                                               "score"] + [f"{k}_post" for k in ALL] + [f"{k}_pct" for k in ALL]].to_dict("records"),
               "raw_top5_all_cf": d.assign(raw=np.mean([zscore(d[f"{k}_raw"], d.loc[pool, f"{k}_raw"]) if k in RUNS else zscore(d[k], d.loc[pool, k]) for k in ALL], axis=0))
                   .sort_values("raw", ascending=False).head(5)[["name", "team", "obr_matches", "phys_matches", "raw"]].to_dict("records"),
               "raw_top5_young": raw_top[["name", "obr_matches", "phys_matches"]].to_dict("records"),
               "dispersion_check": disp}
    (OUT / "shortlist.json").write_text(json.dumps(summary, indent=2, default=float))
    pd.set_option("display.width", 220)
    print(shortlist.head(10)[["name", "team", "age", "obr_matches", "phys_matches", "p_top5", "rank_lo", "rank_hi", "score",
                              "behindrun_raw", "behindrun_post", "psv99", "sprint_p90_post"]].round(2).to_string())
    print("raw top 5, all CFs:", summary["raw_top5_all_cf"])
    print("dispersion:", disp)
    return d, shortlist, summary


if __name__ == "__main__":
    main()
