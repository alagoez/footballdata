"""Hybrid priors: let a season-data stand-in set the prior of an event metric, and keep it only if it predicts
held-out matches better.

Version 2 shrinks every event metric towards the league average. With a median of 2 matches per player, that prior
does most of the work. Here the prior mean depends on the player's season value of a stand-in metric S:

    lambda_i ~ Gamma(shape k, mean mu_i),   log mu_i = a + b * z(log S_i)

with counts n_i ~ Poisson(e_i * lambda_i), so n_i is negative binomial. a, b and k are fitted by maximum likelihood
within the position group: empirical Bayes with a covariate (the Fay-Herriot idea, with counts). b = 0 gives back
the league prior of version 2.

Version 4 test (repeated_test), replacing the single alternating split of version 3:
- Leakage. The season aggregates contain the 20 open matches, so a season covariate has already seen the held-out
  matches. Where the stand-in can be rebuilt match by match (standins.py), the held-out matches are subtracted from
  the season total before the covariate is formed ("minus_test"). The version-3 covariate ("leaky") is run on the
  same splits, so the difference measures the leak.
- Splits. S random splits of the 20 matches into 10 training and 10 held-out matches. Priors (a, b, k) are fitted
  on the training matches only; every player with held-out minutes is scored, including players with no training
  minutes, who are scored on the prior alone.
- Uncertainty. Each player's gain is averaged over the splits; the sum is resampled by team (players of one team
  share matches, so they are not independent), giving a 90% interval.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln


def nb_loglik(n, e, mu, k):
    """log P(n) for n ~ Poisson(e * lambda), lambda ~ Gamma(shape k, mean mu)."""
    p = k / (k + e * mu)
    return gammaln(n + k) - gammaln(k) - gammaln(n + 1) + k * np.log(p) + n * np.log1p(-p)


def fit(n, e, x=None):
    """Maximum-likelihood (a, b, k); x is the standardised covariate or None for the league prior."""
    use = e > 0
    n, e = n[use], e[use]
    xx = np.zeros(len(n)) if x is None else x[use]
    m0 = max(n.sum() / e.sum(), 1e-6)

    def neg(theta):
        a, b, lk = theta
        mu = np.exp(a + (b * xx if x is not None else 0))
        return -nb_loglik(n, e, mu, np.exp(lk)).sum()

    r = minimize(neg, x0=[np.log(m0), 0.0, 0.0], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-6))
    a, b, lk = r.x
    return a, (b if x is not None else 0.0), float(np.exp(np.clip(lk, -8, 8)))


def prior(a, b, k, x):
    mu = np.exp(a + b * np.nan_to_num(x))
    return k, k / mu                      # Gamma(shape, rate)


def covariate(count, expo, a0, b0):
    """Standardised log of the Gamma-Poisson-shrunk season rate; expo in 30-minute units."""
    rate = (a0 + np.clip(count, 0, None)) / (b0 + np.clip(expo, 0, None))
    lx = np.log(rate)
    return (lx - np.nanmean(lx)) / np.nanstd(lx)


def score(n_tr, e_tr, n_te, e_te, x):
    """Held-out log-likelihood per player: prior fitted on the training counts, posterior scored on held-out."""
    a, b, k = fit(n_tr, e_tr, x)
    sh, rt = prior(a, b, k, np.zeros(len(n_tr)) if x is None else x)
    ps, pr = sh + n_tr, rt + e_tr
    return nb_loglik(n_te, e_te, ps / pr, ps)


def repeated_test(pm, metric, expo_col, season_n, season_e, a0, b0, open_sp, team, splits=100, seed=0, boot=2000):
    """pm: per-match event rows of the group (player_id, match_id, metric, expo_col).
    season_n, season_e: season stand-in count and exposure (30-min units), indexed by player_id.
    open_sp: per-match stand-in counts rebuilt from events (columns player_id, match_id, count, tip) or None when the
    stand-in cannot be rebuilt (then only the leaky covariate exists). team: player_id -> team.
    Returns a dict with mean gain, team-bootstrap interval and share of splits won, per covariate variant."""
    rng = np.random.default_rng(seed)
    ids = season_n.index[season_n.notna() & (season_e > 0)]
    ids = ids[ids.isin(pm.player_id.unique())]
    matches = np.sort(pm.match_id.unique())
    P = pm[pm.player_id.isin(ids)]
    N = P.pivot_table(index="player_id", columns="match_id", values=metric, aggfunc="sum").reindex(ids).fillna(0)
    E = P.pivot_table(index="player_id", columns="match_id", values=expo_col, aggfunc="sum").reindex(ids).fillna(0) / 30
    N, E = N.reindex(columns=matches, fill_value=0).to_numpy(), E.reindex(columns=matches, fill_value=0).to_numpy()
    sn, se = season_n.reindex(ids).to_numpy(float), season_e.reindex(ids).to_numpy(float)
    variants = ["leaky"]
    if open_sp is not None:
        SN = open_sp.pivot_table(index="player_id", columns="match_id", values="count", aggfunc="sum")
        SE = open_sp.pivot_table(index="player_id", columns="match_id", values="tip", aggfunc="sum") / 30
        SN = SN.reindex(index=ids, columns=matches).fillna(0).to_numpy()
        SE = SE.reindex(index=ids, columns=matches).fillna(0).to_numpy()
        variants += ["minus_test", "minus_open"]
        x_open = covariate(sn - SN.sum(1), se - SE.sum(1), a0, b0)
    x_leaky = covariate(sn, se, a0, b0)
    contrib = {v: np.zeros(len(ids)) for v in variants}
    split_tot = {v: [] for v in variants}
    for _ in range(splits):
        te = np.zeros(len(matches), bool)
        te[rng.choice(len(matches), len(matches) // 2, replace=False)] = True
        n_tr, e_tr, n_te, e_te = N[:, ~te].sum(1), E[:, ~te].sum(1), N[:, te].sum(1), E[:, te].sum(1)
        scored = e_te > 0
        base = score(n_tr, e_tr, n_te, e_te, None)
        for v in variants:
            if v == "leaky":
                x = x_leaky
            elif v == "minus_open":
                x = x_open
            else:
                x = covariate(sn - SN[:, te].sum(1), se - SE[:, te].sum(1), a0, b0)
            d = np.where(scored, score(n_tr, e_tr, n_te, e_te, np.nan_to_num(x)) - base, 0.0)
            contrib[v] += d / splits
            split_tot[v].append(d.sum())
    teams = pd.Series(team.reindex(ids).fillna("?").to_numpy())
    codes, uniq = pd.factorize(teams)
    out = dict(players=int(len(ids)), teams=int(len(uniq)))
    for v in variants:
        per_team = np.bincount(codes, weights=contrib[v], minlength=len(uniq))
        draws = per_team[rng.integers(0, len(uniq), size=(boot, len(uniq)))].sum(1)
        out[v] = dict(gain=round(float(contrib[v].sum()), 2),
                      lo=round(float(np.percentile(draws, 5)), 2), hi=round(float(np.percentile(draws, 95)), 2),
                      won=round(float(np.mean(np.array(split_tot[v]) > 0)), 2))
    out["x_minus_open"] = None if open_sp is None else pd.Series(x_open, index=ids)
    return out
