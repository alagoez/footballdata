"""Calibration: do the model's intervals and top-5 probabilities hold on matches it has not seen?

The model's uncertainty claims are only useful if they are calibrated: an 80% interval should contain the truth
about 80% of the time, and of the players given P(top 5) = 0.3, about 30% should end up there. The true rates are
never seen, but held-out matches are, so the test is on the posterior predictive:

1. Split the 20 open matches at random into 10 training and 10 held-out matches (200 splits).
2. On the training matches, fit each event metric exactly as model.py does (method-of-moments Gamma-Poisson for
   counts, Beta-binomial for shares, per position group) and form each player's posterior.
3. Predict the held-out matches from the posterior, given each player's held-out minutes:
   - Interval coverage and the PIT (randomised probability integral transform for counts, Czado, Gneiting & Held,
     2009): if the model is calibrated, PIT values are uniform, so 80% of them fall in [0.1, 0.9].
   - Top 5: simulate the held-out counts 1,000 times, rank players by held-out rate, and compare the predicted
     P(top 5) with how often each player was in the held-out top 5. Brier score against two baselines: the base
     rate (every player 5 / n) and the naive scout (top 5 by raw training rate, probability 1, others 0).
   - Rank range: does the 80% predicted range of the held-out rank contain the observed held-out rank?
   Done per metric and for the three roles whose metrics all come from event data (inverted full-back, Number 6,
   inverted winger), scored as the equal-weight mean z-score.
Season aggregates have no per-match data, so season and physical metrics, and the roles that use them, cannot be
checked this way. Held-out ranking needs 30+ held-out minutes (in or out of possession, by metric).
Run from the repository root:  python 09-scouting-system/calibration.py  ->  outputs/calibration.json
"""
from pathlib import Path
import json
import os
import sys

import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from roles import METRICS, ROLES  # noqa: E402
import model as M  # noqa: E402
from noise import dispersion  # noqa: E402

SPLITS = int(os.environ.get("SPLITS", 200))
SIMS = 1000
MIN_E = 1.0                     # held-out exposure in 30-minute units needed to be ranked
EVENT_ROLES = [r for r, (_, _, ms) in ROLES.items() if all(METRICS[m][1].startswith("ev") for m in ms)]
RNG = np.random.default_rng(5)
warnings.filterwarnings("ignore", message="Mean of empty slice")


def gamma_prior(n, e, D=1.0):
    """model.shrink's method of moments for counts; n counts, e exposure (30-min units); noise D * Poisson."""
    good = e > 0
    raw = n[good] / e[good]
    mean = np.average(raw, weights=e[good])
    var = np.average((raw - mean) ** 2, weights=e[good]) - D * mean / np.mean(e[good])
    var = max(var, 1e-6 * mean ** 2 + 1e-9)
    return mean ** 2 / var, mean / var, mean, np.sqrt(var)


def beta_prior(k, nn, D=1.0):
    good = nn > 0
    raw = k[good] / nn[good]
    mean = k[good].sum() / nn[good].sum()
    var = max(np.var(raw) - D * np.mean(mean * (1 - mean) / nn[good]), 1e-6)
    conc = max(mean * (1 - mean) / var - 1, 1.0)
    return mean * conc, (1 - mean) * conc, mean, np.sqrt(var)


def sim_pit(sim_counts, y):
    """Randomised PIT from simulated counts: P(X < y) + V * P(X = y)."""
    below = (sim_counts < y).mean(0)
    at = (sim_counts == y).mean(0)
    return below + RNG.random(len(y)) * at


def metric_split(m, ids, tr, te, D=1.0):
    """Posterior on training rows, prediction for held-out rows, with noise D times the Poisson or binomial noise
    (D = 1 is model.py as deployed). The quasi-likelihood update divides counts and exposures by D; the held-out
    count given the rate is negative binomial with variance D times its mean. Returns PIT values, simulated
    held-out rates (SIMS x players), observed rates, eligibility for ranking, and the prior centre and spread."""
    col, kind, _, sign, den = METRICS[m]
    if kind == "ev_share":
        k_tr, n_tr = tr[col].to_numpy(float), tr[den].to_numpy(float)
        k_te, n_te = te[col].to_numpy(float), te[den].to_numpy(float)
        a, b, centre, tau = beta_prior(k_tr, n_tr, D)
        pa, pb = a + k_tr / D, b + (n_tr - k_tr) / D
        ok = n_te > 0
        p = RNG.beta(pa, pb, size=(SIMS, len(ids)))
        if D > 1:                                   # beta-binomial noise matching the inflation at the mean n
            nbar = max(np.mean(n_te[ok]), 2.0)
            c = max((nbar - 1) / (D - 1) - 1, 0.5)
            p = RNG.beta(np.clip(p * c, 1e-6, None), np.clip((1 - p) * c, 1e-6, None))
        cnt = RNG.binomial(n_te.astype(int), p)
        u = sim_pit(cnt[:, ok], k_te[ok])
        sim = cnt / np.where(ok, n_te, 1)
        obs = np.where(ok, k_te / np.where(ok, n_te, 1), np.nan)
        elig = n_te >= 5                                          # a share needs a few engagements to rank on
    else:
        ecol = "tip" if kind == "ev_tip" else "otip"
        n_tr, e_tr = tr[col].to_numpy(float), tr[ecol].to_numpy(float) / 30
        n_te, e_te = te[col].to_numpy(float), te[ecol].to_numpy(float) / 30
        a, b, centre, tau = gamma_prior(n_tr, e_tr, D)
        ps, pr = a + n_tr / D, b + e_tr / D
        ok = e_te > 0
        lam = RNG.gamma(ps, 1 / pr, size=(SIMS, len(ids)))
        mu = lam * e_te
        cnt = (RNG.poisson(mu) if D <= 1 else
               RNG.negative_binomial(np.clip(mu / (D - 1), 1e-9, None), 1 / D))
        u = sim_pit(cnt[:, ok], n_te[ok])
        sim = cnt / np.where(ok, e_te, 1)
        obs = np.where(ok, n_te / np.where(ok, e_te, 1), np.nan)
        elig = e_te >= MIN_E
        k_tr, n_tr = n_tr, e_tr
    naive = np.where(n_tr > 0, k_tr / np.where(n_tr > 0, n_tr, 1), np.nan)
    return dict(pit=u, sim=sign * sim, obs=sign * obs, elig=elig, centre=sign * centre, tau=tau,
                naive=sign * naive)


def top5_scores(score_sim, score_obs, score_naive, elig):
    """Predicted P(top 5), observed top 5, naive top 5, and rank-range coverage among eligible players."""
    S, O, N = score_sim[:, elig], score_obs[elig], score_naive[elig]
    n = elig.sum()
    if n < 10:
        return None
    jit = RNG.random(S.shape) * 1e-9
    rk = (-(S + jit)).argsort(1).argsort(1) + 1
    p = (rk <= 5).mean(0)
    obs_rank = (-(O + RNG.random(n) * 1e-9)).argsort().argsort() + 1
    y = obs_rank <= 5
    naive_rank = (-(np.nan_to_num(N, nan=-np.inf) + RNG.random(n) * 1e-9)).argsort().argsort() + 1
    lo, hi = np.percentile(rk, 10, axis=0), np.percentile(rk, 90, axis=0)
    return dict(p=p, y=y, naive=(naive_rank <= 5).astype(float), base=np.full(n, 5 / n),
                covered=(obs_rank >= lo) & (obs_rank <= hi), width=hi - lo)


def summarise(top):
    p, y = np.concatenate([t["p"] for t in top]), np.concatenate([t["y"] for t in top]).astype(float)
    nv, base = np.concatenate([t["naive"] for t in top]), np.concatenate([t["base"] for t in top])
    cov = np.concatenate([t["covered"] for t in top])
    bins = [0, 0.05, 0.15, 0.3, 0.5, 0.7, 1.0001]
    rel = []
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        s = (p >= lo_) & (p < hi_)
        if s.sum():
            rel.append(dict(bin=[lo_, round(min(hi_, 1), 2)], n=int(s.sum()), predicted=round(float(p[s].mean()), 3),
                            observed=round(float(y[s].mean()), 3)))
    brier = float(np.mean((p - y) ** 2))
    b_base, b_naive = float(np.mean((base - y) ** 2)), float(np.mean((nv - y) ** 2))
    per_split = [np.mean((t["p"] - t["y"]) ** 2) for t in top]
    per_split_base = [np.mean((t["base"] - t["y"]) ** 2) for t in top]
    skill = 1 - np.array(per_split) / np.array(per_split_base)
    return dict(n=int(len(p)), reliability=rel, brier=round(brier, 4), brier_base=round(b_base, 4),
                brier_naive=round(b_naive, 4), skill_vs_base=round(1 - brier / b_base, 3),
                skill_split_10_90=[round(float(np.percentile(skill, 10)), 3), round(float(np.percentile(skill, 90)), 3)],
                ece=round(float(sum(r["n"] * abs(r["predicted"] - r["observed"]) for r in rel) / len(p)), 4),
                rank80_coverage=round(float(cov.mean()), 3),
                mean_predicted_in_top5=round(float(p.sum() / len(top)), 2))


VARIANTS = ("poisson", "quasi")     # model.py as deployed; with the dispersion estimated on training matches


def main():
    d = M.load()
    pm = pd.read_csv("data/skillcorner/event_metrics_per_match.csv")
    matches = np.sort(pm.match_id.unique())
    cols = [c for c in pm.columns if c not in ("player_id", "match_id")]
    groups = {}
    for grp, g in d.groupby("position_group"):
        if grp == "Goalkeeper":
            continue
        ms = sorted({m for r, (pg, _, mets) in ROLES.items() if pg == grp for m in mets if METRICS[m][1].startswith("ev")})
        roles = [r for r in EVENT_ROLES if ROLES[r][0] == grp]
        P = pm[pm.player_id.isin(g.player_id)]
        groups[grp] = (ms, roles, P, np.sort(P.player_id.unique()))
    store, disp = {}, {}
    for s in range(SPLITS):
        te_m = RNG.choice(matches, len(matches) // 2, replace=False)
        for grp, (ms, roles, P, ids) in groups.items():
            rows_tr = P[~P.match_id.isin(te_m)]
            tr = rows_tr.groupby("player_id")[cols].sum().reindex(ids, fill_value=0)
            te = P[P.match_id.isin(te_m)].groupby("player_id")[cols].sum().reindex(ids, fill_value=0)
            for v in VARIANTS:
                res = {}
                for m in ms:
                    D = 1.0
                    if v == "quasi":
                        D = dispersion(rows_tr, METRICS[m][0], METRICS[m][4], METRICS[m][1])
                        disp.setdefault((grp, m), []).append(D)
                    res[m] = metric_split(m, ids, tr, te, D)
                for m, r in res.items():
                    st = store.setdefault((v, "metric", grp, m), dict(pit=[], top=[]))
                    st["pit"].append(r["pit"])
                    t = top5_scores(r["sim"], r["obs"], r["naive"], r["elig"])
                    if t:
                        st["top"].append(t)
                for role in roles:
                    mets = ROLES[role][2]
                    z = lambda key: np.nanmean(np.stack([(res[m][key] - res[m]["centre"]) / res[m]["tau"] for m in mets]), axis=0)  # noqa: E731
                    elig = np.all(np.stack([res[m]["elig"] | (METRICS[m][1] == "ev_share") for m in mets]), axis=0)
                    t = top5_scores(z("sim"), z("obs"), z("naive"), elig)
                    if t:
                        store.setdefault((v, "role", grp, role), dict(pit=[], top=[]))["top"].append(t)
        if (s + 1) % 50 == 0:
            print("split", s + 1)
    out = dict(splits=SPLITS, sims=SIMS, dispersion={f"{g}|{m}": round(float(np.median(x)), 2) for (g, m), x in disp.items()})
    for v in VARIANTS:
        o = dict(metrics=[], roles=[])
        for (vv, kind, grp, name), st in store.items():
            if vv != v:
                continue
            rec = dict(group=grp, name=name)
            if st["pit"]:
                u = np.concatenate(st["pit"])
                rec.update(pit_n=int(len(u)), cover80=round(float(np.mean((u > 0.1) & (u < 0.9))), 3),
                           cover50=round(float(np.mean((u > 0.25) & (u < 0.75))), 3),
                           pit_hist=np.histogram(u, bins=10, range=(0, 1))[0].tolist())
            if st["top"]:
                rec.update(summarise(st["top"]))
            o["metrics" if kind == "metric" else "roles"].append(rec)
        o["pooled_metrics"] = summarise([t for k, st in store.items() if k[0] == v and k[1] == "metric" for t in st["top"]])
        c80 = [r["cover80"] for r in o["metrics"]]
        o["cover80"] = dict(mean=round(float(np.mean(c80)), 3), min=min(c80), max=max(c80))
        o["cover50_mean"] = round(float(np.mean([r["cover50"] for r in o["metrics"]])), 3)
        out[v] = o
        print(f"== {v}: interval coverage, nominal 80%: {o['cover80']}, nominal 50%: {o['cover50_mean']}")
        print("   pooled top-5:", {k: x for k, x in o["pooled_metrics"].items() if k != "reliability"})
        print("   reliability:", [(r["predicted"], r["observed"], r["n"]) for r in o["pooled_metrics"]["reliability"]])
        for r in o["roles"]:
            print("   ROLE", r["name"], {k: r[k] for k in ("brier", "brier_base", "brier_naive", "skill_vs_base", "skill_split_10_90", "ece", "rank80_coverage")})
            print("       ", [(x["predicted"], x["observed"], x["n"]) for x in r["reliability"]])
    print("dispersion D (median over splits):", out["dispersion"])
    (HERE / "outputs" / "calibration.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
