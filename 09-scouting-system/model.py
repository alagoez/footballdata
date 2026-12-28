"""Scouting model for every outfield position: shrunk metrics, metric reliability, role fit with uncertainty,
and similar players. SkillCorner open data, A-League 2024/25: season aggregates plus the dynamic events of the
20 open matches for the metrics the aggregates lack (events.py).

1. Exposure. Each count is turned back into a total with its exposure (team-possession minutes observed), so a
   player seen in one match and one seen in twenty are not treated alike.
2. Shrinkage, per position group and metric, in the spirit of Efron & Morris (1975):
   counts -> Gamma-Poisson; physical per-match averages -> normal-normal with the match-to-match coefficient of
   variation of Gregson et al. (2010), 16.2% for high-speed running and 30.8% for sprint distance; season peaks
   (PSV-99, time to sprint) are not shrunk but need 5+ matches.
3. Reliability. Franks et al. (2016) ask whether a metric discriminates between players: the share of the spread
   between players that is not sampling noise. It is computed for every metric and position group.
   Version-1 stand-ins are checked against the real metric (Spearman rho, corrected for attenuation where both
   metrics are reliable enough).
   Hybrid priors (hybrid.py): for an event metric, a season stand-in may set the prior mean. Version 4 removes the
   held-out matches from the season covariate, repeats the test over SPLITS random match splits and resamples by
   team; the stand-in is used only if the lower end of its 90% interval is above zero. Set NO_HYBRID=1 to switch it off.
4. Role fit. Ten SkillCorner archetypes (roles.py). Fit = mean z-score of the role's metrics against the position
   group, in units of the estimated spread of true values between players, so a metric that is mostly noise
   (heavily shrunk) contributes little. 4,000 draws, each with posterior values and random (flat Dirichlet) weights, give P(top 5) and a rank range.
5. Similar players: cosine similarity of the shrunk profile within the position group, each metric weighted by its
   reliability.
Run from the repository root:  python 09-scouting-system/model.py   ->  outputs/scouting.json
"""
from pathlib import Path
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from roles import METRICS, PROXIES, ROLES  # noqa: E402
import hybrid as H  # noqa: E402
from noise import dispersion, value_noise  # noqa: E402

AGG = Path("data/skillcorner/aggregates")
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(11)
DRAWS = 4000
MIN_MATCHES = 5
SPLITS = int(os.environ.get("SPLITS", 200))   # random 10/10 splits of the open matches in the hybrid test
USE_HYBRID = os.environ.get("NO_HYBRID") is None
USE_DISPERSION = os.environ.get("NO_DISPERSION") is None   # version 5: quasi-likelihood noise (noise.py)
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
    ev = pd.read_csv("data/skillcorner/event_metrics.csv").set_index("player_id")
    ev = ev.rename(columns={"tip": "tip_ev", "otip": "otip_ev"}).add_prefix("ev_").rename(
        columns={"ev_tip_ev": "tip_ev", "ev_otip_ev": "otip_ev", "ev_matches_ev": "matches_ev"})
    d = d.join(ev, on="player_id")
    xt = pd.read_csv("data/skillcorner/xt_per_match.csv").groupby("player_id")[["xt", "epv"]].sum().add_prefix("ev_")
    d = d.join(xt, on="player_id")
    for c in ("tip_ev", "otip_ev", "matches_ev"):
        d[c] = d[c].fillna(0)
    d["age"] = ((SEASON_END - pd.to_datetime(d.birth)).dt.days / 365.25).round(1)
    d["team"] = d.team.str.replace(" Football Club", "").str.replace(" FC", "")
    return d


def group_dispersion(g, grp, per_match, standin_pm, rebuildable):
    """Dispersion D per metric for one position group, from per-match counts of all 20 open matches: event metrics
    from the dynamic events, season counts from their match-by-match rebuild (standins.py). A season count that
    cannot be rebuilt gets the median D of the group's season counts. Physical metrics already use published
    match-to-match CVs and peaks are not shrunk."""
    ev = per_match[per_match.player_id.isin(g.player_id)]
    sp = standin_pm[(standin_pm.position_group == grp) & standin_pm.player_id.isin(g.player_id)]
    D, season = {}, []
    xt = pd.read_csv("data/skillcorner/xt_per_match.csv").merge(per_match[["player_id", "match_id", "tip"]])
    xt = xt[xt.player_id.isin(g.player_id)]
    for m, (col, kind, _, _, den) in METRICS.items():
        if kind == "ev_value":
            D[m] = value_noise(xt, col)                   # a variance, not a ratio: see shrink()
        elif kind.startswith("ev"):
            D[m] = dispersion(ev, col, den, kind)
        elif kind == "count" and m in rebuildable:
            D[m] = dispersion(sp, m, None, "ev_tip")
            season.append(D[m])
    for m, (col, kind, *_ ) in METRICS.items():
        if kind == "count" and m not in D:
            D[m] = float(np.median(season)) if season else 1.0
    return D


def exposure(d, m):
    col = METRICS[m][0]
    return d.tip_obr if col.startswith(("behind", "cross", "ahead", "overlap", "underlap", "pulling", "dropping",
                                        "comingshort", "support", "offball")) else d.tip_pass


def shrink(g, D=None):
    """Posterior mean, posterior sd, sampling variance of the raw value, and draws, per metric, for one group.
    D: dispersion per metric (noise.py); counts and shares are treated as D times Poisson or binomial noise."""
    D = D or {}
    res = {}
    ok = g.phys_matches >= MIN_MATCHES
    for m, (col, kind, label, sign, cv) in METRICS.items():
        Dm = D.get(m, 1.0)
        if kind in ("count", "ev_tip", "ev_otip"):
            if kind == "count":
                expo, n = (exposure(g, m) / 30).to_numpy(), g[m].to_numpy()
            else:
                expo = (g.tip_ev if kind == "ev_tip" else g.otip_ev).to_numpy() / 30
                n = np.where(expo > 0, g[f"ev_{col}"].to_numpy(), np.nan)
            good = (expo > 0) & ~np.isnan(n)
            raw = np.where(good, n / np.where(expo > 0, expo, 1), np.nan)
            mean = np.average(raw[good], weights=expo[good])
            var = np.average((raw[good] - mean) ** 2, weights=expo[good]) - Dm * mean / np.mean(expo[good])
            var = max(var, 1e-6 * mean ** 2 + 1e-9)
            a, b = mean ** 2 / var, mean / var
            post_a, post_b = a + np.nan_to_num(n) / Dm, b + np.where(good, expo, 0) / Dm
            pm, psd = post_a / post_b, np.sqrt(post_a) / post_b
            samp = np.where(good, Dm * raw / np.where(expo > 0, expo, 1), np.nan)    # noise variance of the raw rate
            draws = RNG.gamma(post_a, 1 / post_b, size=(DRAWS, len(g)))
            tau, centre = np.sqrt(var), mean
        elif kind == "ev_share":
            k = g[f"ev_{col}"].to_numpy()
            nn = g[f"ev_{cv}"].to_numpy()
            good = ~np.isnan(k) & (np.nan_to_num(nn) > 0)
            raw = np.where(good, k / np.where(good, nn, 1), np.nan)
            mean = np.sum(k[good]) / np.sum(nn[good])
            var = max(np.var(raw[good]) - Dm * np.mean(mean * (1 - mean) / nn[good]), 1e-6)
            conc = max(mean * (1 - mean) / var - 1, 1.0)                        # Beta prior a + b
            a, b = mean * conc, (1 - mean) * conc
            pa, pb = a + np.where(good, k, 0) / Dm, b + np.where(good, nn - k, 0) / Dm
            pm, psd = pa / (pa + pb), np.sqrt(pa * pb / ((pa + pb) ** 2 * (pa + pb + 1)))
            samp = np.where(good, Dm * mean * (1 - mean) / np.where(good, nn, 1), np.nan)
            draws = RNG.beta(pa, pb, size=(DRAWS, len(g)))
            tau, centre = np.sqrt(var), mean
        elif kind == "ev_value":
            expo = g.tip_ev.to_numpy() / 30
            good = expo > 0
            raw = np.where(good, np.nan_to_num(g[f"ev_{col}"].to_numpy(float)) / np.where(good, expo, 1), np.nan)
            s2 = D.get(m)
            if s2 is None or np.isnan(s2):                # no per-match data given: noise unknown, do not shrink
                s2 = 1e-9
            samp = np.where(good, s2 / np.where(good, expo, 1), np.nan)
            mu = np.average(raw[good], weights=expo[good])
            # exposure-weighted moments, as for counts: E[weighted variance] = tau^2 + s2 / mean exposure
            tau2 = max(np.average((raw[good] - mu) ** 2, weights=expo[good]) - s2 / np.mean(expo[good]), 1e-9)
            w = np.where(good, tau2 / (tau2 + np.nan_to_num(samp, nan=1.0)), 0.0)
            pm = mu + w * (np.nan_to_num(raw) - mu)
            psd = np.sqrt(np.where(good, w * np.nan_to_num(samp), tau2))
            draws = RNG.normal(pm, psd, size=(DRAWS, len(g)))
            tau, centre = np.sqrt(tau2), mu
            rel = float(tau2 / (tau2 + s2 / np.median(expo[good])))   # reliability at the median event exposure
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
        res[m] = dict(raw=raw, post=pm, post_sd=psd, samp=samp, draws=draws, tau=float(tau), centre=float(centre), D=Dm)
        if kind == "ev_value":
            res[m]["rel"] = rel
    return res, ok.to_numpy()


def apply_hybrid(g, res, grp, per_match, standin_pm, rebuildable):
    """For each event count metric with a candidate stand-in in this group, run the version-4 held-out test
    (hybrid.repeated_test) and, if the stand-in wins with the leak removed, replace the league prior with it.
    Adoption rule: the stand-in can be rebuilt match by match (no leak left) and the lower end of the 90%
    team-bootstrap interval of its held-out gain is above zero. Returns one record per test."""
    records = []
    pm = per_match[per_match.player_id.isin(g.player_id)]
    team = pd.Series(g.team.to_numpy(), index=g.player_id)
    # only the open matches the season aggregates contain: 60+ minutes in this position group (standins.py)
    standin_pm = standin_pm[(standin_pm.position_group == grp) & (standin_pm.minutes >= 60)]
    open_tot = standin_pm[standin_pm.player_id.isin(g.player_id)].groupby("player_id").sum(numeric_only=True)
    for m, (col, kind, *_ ) in METRICS.items():
        if kind not in ("ev_tip", "ev_otip"):
            continue
        cands = [proxy for pg, proxy, real in PROXIES if pg == grp and real == m]
        expo_col = "tip" if kind == "ev_tip" else "otip"
        best = None
        for i, proxy in enumerate(cands):
            pkind = METRICS[proxy][1]
            if pkind == "count":
                c, t = res[proxy]["centre"], res[proxy]["tau"]
                a0, b0 = c ** 2 / t ** 2, c / t ** 2
                sn = pd.Series(g[proxy].to_numpy(float), index=g.player_id)
                se = pd.Series(exposure(g, proxy).to_numpy(float) / 30, index=g.player_id)
            else:                                   # physical: the shrunk per-match average, no exposure to remove
                a0 = b0 = 0.0
                sn = pd.Series(np.clip(res[proxy]["post"], 1e-6, None), index=g.player_id)
                se = pd.Series(1.0, index=g.player_id)
            sp = None
            if proxy in rebuildable:
                sp = standin_pm[["player_id", "match_id", "tip", proxy]].rename(columns={proxy: "count"})
            r = H.repeated_test(pm, col, expo_col, sn, se, a0, b0, sp, team, splits=SPLITS, seed=len(records))
            rec = dict(group=grp, metric=m, standin=proxy, rebuildable=sp is not None, players=r["players"],
                       teams=r["teams"], leaky=r["leaky"], minus_test=r.get("minus_test"), minus_open=r.get("minus_open"))
            rec["leak"] = None if sp is None else round(r["leaky"]["gain"] - r["minus_test"]["gain"], 2)
            records.append(rec)
            if sp is not None and r["minus_test"]["lo"] > 0 and (best is None or r["minus_test"]["gain"] > best[1]):
                best = (proxy, r["minus_test"]["gain"], a0, b0)
        if best is None:
            continue
        proxy, gain, a0, b0 = best
        # Deployment covariate: the season count with all open matches taken out, so the open-match events are
        # not counted twice (once in the prior, once in the likelihood).
        ot = open_tot.reindex(g.player_id)
        cnt = g[proxy].to_numpy(float) - np.nan_to_num(ot[proxy].to_numpy(float))
        exp_ = exposure(g, proxy).to_numpy(float) / 30 - np.nan_to_num(ot["tip"].to_numpy(float)) / 30
        xv = H.covariate(cnt, exp_, a0, b0)
        Dm = res[m].get("D", 1.0)
        n = np.nan_to_num(g[f"ev_{col}"].to_numpy(float)) / Dm
        e = (g.tip_ev if kind == "ev_tip" else g.otip_ev).to_numpy(float) / 30 / Dm
        a, b, k = H.fit(n, e, np.nan_to_num(xv))
        sh, rt = H.prior(a, b, k, xv)
        ps, pr = sh + n, rt + e
        mu = sh / rt
        r = res[m]
        r["post"], r["post_sd"] = ps / pr, np.sqrt(ps) / pr
        r["draws"] = RNG.gamma(ps, 1 / pr, size=(DRAWS, len(g)))
        r["centre"] = float(np.mean(mu))
        r["tau"] = float(np.sqrt(np.var(mu) + np.mean(mu ** 2 / k)))
        r["hybrid"] = dict(standin=proxy, b=round(float(b), 3), shape=round(k, 2))
        for rec in records:
            if rec["metric"] == m and rec["standin"] == proxy:
                rec["adopted"] = True
    return records


VALUE = [m for m, v in METRICS.items() if v[1] == "ev_value"]


def value_agreement(res, ok, g):
    """Spearman rho between the shrunk xT and SkillCorner EPV rates, players with 5+ matches and 60+ event minutes."""
    sel = ok & (g.tip_ev.to_numpy() >= 60)
    if sel.sum() < 8:
        return None
    a, b = (pd.Series(res[m]["post"][sel]) for m in VALUE)
    return dict(rho=round(float(a.corr(b, method="spearman")), 2), n=int(sel.sum()))


def discrimination(res, ok):
    out = {}
    for m, r in res.items():
        if "rel" in r:
            out[m] = r["rel"]
            continue
        raw, samp = r["raw"][ok], r["samp"][ok]
        good = ~np.isnan(raw)
        if METRICS[m][1] == "peak" or good.sum() < 10:
            out[m] = None
            continue
        out[m] = float(max(0.0, 1 - np.nanmean(samp[good]) / np.var(raw[good])))
    return out


def main():
    d = load()
    players, groups, eff, hybrid_log = [], {}, {}, []
    per_match = pd.read_csv("data/skillcorner/event_metrics_per_match.csv")
    standin_pm = pd.read_csv("data/skillcorner/standin_per_match.csv")
    cal = json.loads((OUT / "standin_calibration.json").read_text())
    # a stand-in counts as rebuilt only if the event rule reproduces the season rate (pooled ratio within 15%) and
    # ranks players the same way (Spearman 0.7+)
    rebuildable = {m for m, c in cal.items() if abs(c["ratio"] - 1) <= 0.15 and c["rho"] >= 0.7}
    disp_log = {}
    for grp, g in d.groupby("position_group"):
        g = g.reset_index(drop=True)
        Dg = group_dispersion(g, grp, per_match, standin_pm, rebuildable)
        if not USE_DISPERSION:                            # version 4: Poisson noise; value metrics still need theirs
            Dg = {m: v for m, v in Dg.items() if METRICS[m][1] == "ev_value"}
        disp_log[grp] = {m: (round(v, 6) if METRICS[m][1] == "ev_value" else round(v, 2)) for m, v in Dg.items()}
        res, ok = shrink(g, Dg)
        disc = discrimination(res, ok)
        pre = {m: r["post"].copy() for m, r in res.items()}       # version-2 posteriors, for the stand-in check
        if USE_HYBRID:
            hybrid_log += apply_hybrid(g, res, grp, per_match, standin_pm, rebuildable)
        # Standardise by the estimated spread of true values between players (the prior sd), not by the spread of the
        # shrunk values: dividing by the latter would blow a noisy, heavily shrunk metric back up.
        ref = {m: (r["centre"], r["tau"]) for m, r in res.items()}
        z = {m: METRICS[m][3] * (r["post"] - ref[m][0]) / ref[m][1] for m, r in res.items()}
        zd = {m: METRICS[m][3] * (r["draws"] - ref[m][0]) / ref[m][1] for m, r in res.items()}
        pct = {m: pd.Series(METRICS[m][3] * r["post"]).where(ok).rank(pct=True).to_numpy() for m, r in res.items()}
        roles_here = {k: v for k, v in ROLES.items() if v[0] == grp}
        role_out = {}
        for role, (_, archetype, mets) in roles_here.items():
            ms = list(mets)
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
        ms = sorted({m for v in roles_here.values() for m in v[2]})
        w = np.array([disc[m] if disc[m] is not None else 0.5 for m in ms])
        V = np.nan_to_num(np.stack([z[m] for m in ms], axis=1)) * np.sqrt(w)
        Vn = V / np.linalg.norm(V, axis=1, keepdims=True).clip(1e-9)
        S = Vn @ Vn.T
        # independence (Franks et al., 2016): pairs of metrics in this group that carry nearly the same information
        C = pd.DataFrame({m: res[m]["post"][ok] for m in ms}).corr(method="spearman")
        redundant = [dict(a=a, b=b, rho=round(float(C.loc[a, b]), 2)) for i, a in enumerate(ms) for b in ms[i + 1:]
                     if abs(C.loc[a, b]) >= 0.7]
        # how well did each version-1 stand-in track the real metric? players with 5+ matches and 60+ event minutes
        validity = []
        for pg, proxy, real in PROXIES:
            if pg != grp:
                continue
            expo_col = "otip_ev" if METRICS[real][1] == "ev_otip" else "tip_ev"
            sel = ok & (g[expo_col].to_numpy() >= 60) & ~np.isnan(res[proxy]["post"]) & ~np.isnan(res[real]["raw"])
            if sel.sum() >= 8:
                # version-2 posteriors: a hybrid prior built from the stand-in would make this check circular
                rho = pd.Series(pre[proxy][sel]).corr(pd.Series(pre[real][sel]), method="spearman")
                # Spearman's (1904) correction for attenuation: divide by the root of both reliabilities. Only where
                # both are at least 0.3; below that the real metric is too noisy to judge the stand-in.
                rp, rr = disc.get(proxy), disc.get(real)
                corr = (float(np.clip(rho / np.sqrt(rp * rr), -1, 1)) if rp and rr and rp >= 0.3 and rr >= 0.3 else None)
                # 90% interval on Fisher's z scale, with the Spearman variance 1.06 / (n - 3) of Fieller, Hartley and
                # Pearson (1957); the corrected interval divides both ends by the same reliability factor.
                nn = int(sel.sum())
                half = 1.645 * np.sqrt(1.06 / (nn - 3))
                ci = [float(np.tanh(np.arctanh(np.clip(rho, -0.999, 0.999)) + s_ * half)) for s_ in (-1, 1)]
                cci = None if corr is None else [round(float(np.clip(c_ / np.sqrt(rp * rr), -1, 1)), 2) for c_ in ci]
                validity.append(dict(proxy=proxy, real=real, rho=round(float(rho), 2), n=int(sel.sum()),
                                     rho_ci=[round(c_, 2) for c_ in ci], rho_corrected_ci=cci,
                                     rel_proxy=None if rp is None else round(rp, 2), rel_real=None if rr is None else round(rr, 2),
                                     rho_corrected=None if corr is None else round(corr, 2)))
        groups[grp] = dict(n=int(len(g)), n_ranked=int(ok.sum()), metrics=ms, proxy_validity=validity,
                           hybrid={m: res[m]["hybrid"]["standin"] for m in ms if "hybrid" in res[m]},
                           event_coverage=dict(players_with_events=int((g.matches_ev > 0).sum()),
                                               median_event_tip_minutes=float(np.median(g.tip_ev[g.matches_ev > 0])) if (g.matches_ev > 0).any() else 0.0),
                           discrimination={m: disc[m] for m in ms}, redundant=redundant, roles=list(roles_here),
                           value_reliability={m: None if disc[m] is None else round(disc[m], 3) for m in VALUE},
                           value_rho=value_agreement(res, ok, g))
        for i, r in g.iterrows():
            sim = [int(j) for j in np.argsort(-S[i]) if j != i and ok[j]][:5]
            players.append(dict(
                id=f"{r.player_id}-{grp}", name=r["name"], full_name=r.full_name, team=r.team, age=r.age, group=grp,
                matches=int(r.phys_matches), ranked=bool(ok[i]), event_matches=int(r.matches_ev),
                event_tip=round(float(r.tip_ev), 1),
                metrics={m: dict(raw=None if np.isnan(res[m]["raw"][i]) else round(float(res[m]["raw"][i]), 3),
                                 post=None if np.isnan(res[m]["post"][i]) else round(float(res[m]["post"][i]), 3),
                                 sd=round(float(np.nan_to_num(res[m]["post_sd"][i])), 3),
                                 pct=None if np.isnan(pct[m][i]) else round(float(pct[m][i]), 3)) for m in ms},
                roles={k: dict(fit=None if np.isnan(v["fit"][i]) else round(float(v["fit"][i]), 3),
                               p_top5=round(float(v["p_top5"][i]), 3) if ok[i] else None,
                               lo=float(v["lo"][i]) if ok[i] else None, hi=float(v["hi"][i]) if ok[i] else None)
                       for k, v in role_out.items()},
                similar=[f"{g.player_id[j]}-{grp}" for j in sim],
                value={m: dict(raw=None if np.isnan(res[m]["raw"][i]) else round(float(res[m]["raw"][i]), 4),
                               post=round(float(res[m]["post"][i]), 4), sd=round(float(res[m]["post_sd"][i]), 4),
                               pct=None if np.isnan(pct[m][i]) else round(float(pct[m][i]), 3))
                       for m in VALUE}))
    meta = dict(metrics={m: dict(label=v[2], kind=v[1], lower_is_better=v[3] < 0, cv=v[4], column=v[0]) for m, v in METRICS.items()},
                roles={k: dict(group=v[0], archetype=v[1], effective_metrics=round(eff[k], 2),
                                metrics=[dict(metric=m, proxy_for=None, source="events" if METRICS[m][1].startswith("ev") else "season")
                                         for m in v[2]]) for k, v in ROLES.items()},
                groups=groups, dispersion=disp_log, min_matches=MIN_MATCHES, draws=DRAWS, season="A-League 2024/25", hybrid=hybrid_log)
    (OUT / "scouting.json").write_text(json.dumps(dict(meta=meta, players=players), separators=(",", ":")), encoding="utf-8")
    print(len(players), "player-position rows")
    for grp, v in groups.items():
        print(f"{grp:17} n={v['n']:3} ranked={v['n_ranked']:3}", {m: (None if x is None else round(x, 2)) for m, x in v["discrimination"].items()})
        print("   redundant:", v["redundant"])
        print("   proxy validity:", v["proxy_validity"], v["event_coverage"])
    for h in hybrid_log:
        if h.get("adopted"):
            print("hybrid adopted:", h)
    spread = {}
    for role in ROLES:
        P = [p["roles"][role] for p in players if role in p["roles"] and p["roles"][role]["p_top5"] is not None]
        spread[role] = dict(top_p=max(x["p_top5"] for x in P), mean_range=float(np.mean([x["hi"] - x["lo"] for x in P])))
    tag = ("hybrid" if USE_HYBRID else "v2") + ("" if USE_DISPERSION else "_poisson")
    (OUT / f"role_certainty_{tag}.json").write_text(json.dumps(spread, indent=1))
    for role in ROLES:
        top = sorted([p for p in players if role in p["roles"] and p["roles"][role]["p_top5"] is not None],
                     key=lambda p: -p["roles"][role]["p_top5"])[:3]
        print(f"{role:26} eff={eff[role]:.1f}/{len(ROLES[role][2])}", [(p["name"], p["roles"][role]["p_top5"]) for p in top])


if __name__ == "__main__":
    main()
