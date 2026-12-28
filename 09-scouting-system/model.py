"""Scouting model for every outfield position: shrunk metrics, metric reliability, role fit with uncertainty,
and similar players. SkillCorner open data, A-League 2024/25 season aggregates.

1. Exposure. Each count is turned back into a total with its exposure (team-possession minutes observed), so a
   player seen in one match and one seen in twenty are not treated alike.
2. Shrinkage, per position group and metric, in the spirit of Efron & Morris (1975):
   counts -> Gamma-Poisson; physical per-match averages -> normal-normal with the match-to-match coefficient of
   variation of Gregson et al. (2010), 16.2% for high-speed running and 30.8% for sprint distance; season peaks
   (PSV-99, time to sprint) are not shrunk but need 5+ matches.
3. Reliability. Franks et al. (2016) ask whether a metric discriminates between players: the share of the spread
   between players that is not sampling noise. It is computed for every metric and position group.
4. Role fit. Ten SkillCorner archetypes (roles.py). Fit = mean z-score of the role's metrics against the position
   group, in units of the estimated spread of true values between players, so a metric that is mostly noise
   (heavily shrunk) contributes little. 4,000 draws, each with posterior values and random (flat Dirichlet) weights, give P(top 5) and a rank range.
5. Similar players: cosine similarity of the shrunk profile within the position group, each metric weighted by its
   reliability.
Run from the repository root:  python 09-scouting-system/model.py   ->  outputs/scouting.json
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from roles import METRICS, ROLES  # noqa: E402

AGG = Path("data/skillcorner/aggregates")
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(11)
DRAWS = 4000
MIN_MATCHES = 5
SEASON_END = pd.Timestamp("2025-06-30")


def load():
    ob, pa, ph = (pd.read_csv(AGG / f"{f}.csv") for f in ("obr", "passing", "physical"))
    key = ["player_id", "position_group"]
    rows = {}
    for df, name in ((ob, "obr"), (pa, "pass")):
        df = df.copy()
        df["tip"] = df.minutes_tip * df.performance_included_count
        agg = {"tip": ("tip", "sum"), "matches": ("performance_included_count", "sum")}
        for m, (col, kind, *_ ) in METRICS.items():
            if kind == "count" and col in df.columns:
                df[m] = df[col] * df.tip / 30
                agg[m] = (m, "sum")
        rows[name] = df.groupby(key).agg(**agg).rename(columns={"tip": f"tip_{name}", "matches": f"matches_{name}"})
    ph = ph.copy()
    agg = {"phys_matches": ("count_match", "sum"), "name": ("player_short_name", "first"), "full_name": ("player_name", "first"),
           "team": ("team_name", "last"), "birth": ("player_birthdate", "first"), "minutes": ("min_total", "sum")}
    ph["min_total"] = ph.minutes_full_all * ph.count_match
    for m, (col, kind, *_ ) in METRICS.items():
        if kind == "phys":
            ph[m] = ph[col] / ph.minutes_full_all * 90 * ph.count_match          # weighted sum of per-90 values
            agg[m] = (m, "sum")
        elif kind == "phys_otip":
            ph[m] = ph[col] / ph.minutes_full_otip * 30 * ph.count_match
            agg[m] = (m, "sum")
        elif kind == "peak":
            agg[m] = (col, "max" if METRICS[m][3] > 0 else "min")
    p = ph.groupby(key).agg(**agg)
    for m, (col, kind, *_ ) in METRICS.items():
        if kind in ("phys", "phys_otip"):
            p[m] = p[m] / p.phys_matches
    d = p.join(rows["obr"], how="left").join(rows["pass"], how="left").reset_index()
    d["age"] = ((SEASON_END - pd.to_datetime(d.birth)).dt.days / 365.25).round(1)
    d["team"] = d.team.str.replace(" Football Club", "").str.replace(" FC", "")
    return d


def exposure(d, m):
    col = METRICS[m][0]
    return d.tip_obr if col.startswith(("behind", "cross", "ahead", "overlap", "underlap", "pulling", "dropping",
                                        "comingshort", "support", "offball")) else d.tip_pass


def shrink(g):
    """Posterior mean, posterior sd, sampling variance of the raw value, and draws, per metric, for one group."""
    res = {}
    ok = g.phys_matches >= MIN_MATCHES
    for m, (col, kind, label, sign, cv) in METRICS.items():
        if kind == "count":
            expo = (exposure(g, m) / 30).to_numpy()
            n = g[m].to_numpy()
            good = (expo > 0) & ~np.isnan(n)
            raw = np.where(good, n / np.where(expo > 0, expo, 1), np.nan)
            mean = np.average(raw[good], weights=expo[good])
            var = np.average((raw[good] - mean) ** 2, weights=expo[good]) - mean / np.mean(expo[good])
            var = max(var, 1e-6 * mean ** 2 + 1e-9)
            a, b = mean ** 2 / var, mean / var
            post_a, post_b = a + np.nan_to_num(n), b + np.where(good, expo, 0)
            pm, psd = post_a / post_b, np.sqrt(post_a) / post_b
            samp = np.where(good, raw / np.where(expo > 0, expo, 1), np.nan)    # Poisson variance of the raw rate
            draws = RNG.gamma(post_a, 1 / post_b, size=(DRAWS, len(g)))
            tau, centre = np.sqrt(var), mean
        elif kind in ("phys", "phys_otip"):
            raw = g[m].to_numpy()
            samp = (cv * raw) ** 2 / g.phys_matches.to_numpy()
            good = ~np.isnan(raw)
            mu = np.average(raw[good], weights=1 / samp[good])
            tau2 = max(np.var(raw[good]) - np.mean(samp[good]), 1e-6)
            w = tau2 / (tau2 + samp)
            pm, psd = mu + w * (raw - mu), np.sqrt(w * samp)
            draws = RNG.normal(np.nan_to_num(pm), np.nan_to_num(psd), size=(DRAWS, len(g)))
            tau, centre = np.sqrt(tau2), mu
        else:
            raw = g[m].to_numpy().astype(float)
            raw = np.where(g.phys_matches >= MIN_MATCHES, raw, np.nan)
            pm, psd, samp = raw, np.zeros(len(g)), np.full(len(g), np.nan)
            draws = np.repeat(raw[None], DRAWS, axis=0)
            tau, centre = np.nanstd(raw), np.nanmean(raw)
        res[m] = dict(raw=raw, post=pm, post_sd=psd, samp=samp, draws=draws, tau=float(tau), centre=float(centre))
    return res, ok.to_numpy()


def discrimination(res, ok):
    out = {}
    for m, r in res.items():
        raw, samp = r["raw"][ok], r["samp"][ok]
        good = ~np.isnan(raw)
        if METRICS[m][1] == "peak" or good.sum() < 10:
            out[m] = None
            continue
        out[m] = float(max(0.0, 1 - np.nanmean(samp[good]) / np.var(raw[good])))
    return out


def main():
    d = load()
    players, groups, eff = [], {}, {}
    for grp, g in d.groupby("position_group"):
        g = g.reset_index(drop=True)
        res, ok = shrink(g)
        disc = discrimination(res, ok)
        # Standardise by the estimated spread of true values between players (the prior sd), not by the spread of the
        # shrunk values: dividing by the latter would blow a noisy, heavily shrunk metric back up.
        ref = {m: (r["centre"], r["tau"]) for m, r in res.items()}
        z = {m: METRICS[m][3] * (r["post"] - ref[m][0]) / ref[m][1] for m, r in res.items()}
        zd = {m: METRICS[m][3] * (r["draws"] - ref[m][0]) / ref[m][1] for m, r in res.items()}
        pct = {m: pd.Series(METRICS[m][3] * r["post"]).where(ok).rank(pct=True).to_numpy() for m, r in res.items()}
        roles_here = {k: v for k, v in ROLES.items() if v[0] == grp}
        role_out = {}
        for role, (_, archetype, mets) in roles_here.items():
            ms = [m for m, _ in mets]
            fit = np.nanmean(np.stack([z[m] for m in ms]), axis=0)
            Z = np.stack([zd[m] for m in ms], axis=2)                          # (DRAWS, players, metrics)
            W = RNG.dirichlet(np.ones(len(ms)), size=DRAWS)
            valid = ~np.isnan(Z)
            Wv = W[:, None, :] * valid
            sd = np.nansum(np.nan_to_num(Z) * Wv, axis=2) / Wv.sum(axis=2).clip(1e-9)
            sd[:, ~ok] = -np.inf                                               # rank only players with 5+ matches
            ranks = (-sd).argsort(axis=1).argsort(axis=1) + 1
            Cr = pd.DataFrame({m: res[m]["post"][ok] for m in ms}).corr(method="spearman").to_numpy()
            ev = np.clip(np.linalg.eigvalsh(np.nan_to_num(Cr)), 0, None)
            eff[role] = float(ev.sum() ** 2 / (ev ** 2).sum())                   # effective number of independent metrics
            role_out[role] = dict(fit=fit, p_top5=(ranks <= 5).mean(0), lo=np.percentile(ranks, 10, axis=0),
                                  hi=np.percentile(ranks, 90, axis=0))
        # similarity on all metrics used by this group's roles, weighted by reliability
        ms = sorted({m for v in roles_here.values() for m, _ in v[2]})
        w = np.array([disc[m] if disc[m] is not None else 0.5 for m in ms])
        V = np.nan_to_num(np.stack([z[m] for m in ms], axis=1)) * np.sqrt(w)
        Vn = V / np.linalg.norm(V, axis=1, keepdims=True).clip(1e-9)
        S = Vn @ Vn.T
        # independence (Franks et al., 2016): pairs of metrics in this group that carry nearly the same information
        C = pd.DataFrame({m: res[m]["post"][ok] for m in ms}).corr(method="spearman")
        redundant = [dict(a=a, b=b, rho=round(float(C.loc[a, b]), 2)) for i, a in enumerate(ms) for b in ms[i + 1:]
                     if abs(C.loc[a, b]) >= 0.7]
        groups[grp] = dict(n=int(len(g)), n_ranked=int(ok.sum()), metrics=ms,
                           discrimination={m: disc[m] for m in ms}, redundant=redundant, roles=list(roles_here))
        for i, r in g.iterrows():
            sim = [int(j) for j in np.argsort(-S[i]) if j != i and ok[j]][:5]
            players.append(dict(
                id=f"{r.player_id}-{grp}", name=r["name"], full_name=r.full_name, team=r.team, age=r.age, group=grp,
                matches=int(r.phys_matches), ranked=bool(ok[i]),
                metrics={m: dict(raw=None if np.isnan(res[m]["raw"][i]) else round(float(res[m]["raw"][i]), 3),
                                 post=None if np.isnan(res[m]["post"][i]) else round(float(res[m]["post"][i]), 3),
                                 sd=round(float(np.nan_to_num(res[m]["post_sd"][i])), 3),
                                 pct=None if np.isnan(pct[m][i]) else round(float(pct[m][i]), 3)) for m in ms},
                roles={k: dict(fit=None if np.isnan(v["fit"][i]) else round(float(v["fit"][i]), 3),
                               p_top5=round(float(v["p_top5"][i]), 3) if ok[i] else None,
                               lo=float(v["lo"][i]) if ok[i] else None, hi=float(v["hi"][i]) if ok[i] else None)
                       for k, v in role_out.items()},
                similar=[f"{g.player_id[j]}-{grp}" for j in sim]))
    meta = dict(metrics={m: dict(label=v[2], kind=v[1], lower_is_better=v[3] < 0, cv=v[4], column=v[0]) for m, v in METRICS.items()},
                roles={k: dict(group=v[0], archetype=v[1], effective_metrics=round(eff[k], 2),
                                metrics=[dict(metric=m, proxy_for=p) for m, p in v[2]]) for k, v in ROLES.items()},
                groups=groups, min_matches=MIN_MATCHES, draws=DRAWS, season="A-League 2024/25")
    (OUT / "scouting.json").write_text(json.dumps(dict(meta=meta, players=players), separators=(",", ":")), encoding="utf-8")
    print(len(players), "player-position rows")
    for grp, v in groups.items():
        print(f"{grp:17} n={v['n']:3} ranked={v['n_ranked']:3}", {m: (None if x is None else round(x, 2)) for m, x in v["discrimination"].items()})
        print("   redundant:", v["redundant"])
    for role in ROLES:
        top = sorted([p for p in players if role in p["roles"] and p["roles"][role]["p_top5"] is not None],
                     key=lambda p: -p["roles"][role]["p_top5"])[:3]
        print(f"{role:26} eff={eff[role]:.1f}/{len(ROLES[role][2])}", [(p["name"], p["roles"][role]["p_top5"]) for p in top])


if __name__ == "__main__":
    main()
