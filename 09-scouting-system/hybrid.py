"""Hybrid priors: let a season-data stand-in set the prior of an event metric, and keep it only if it predicts
held-out matches better.

Version 2 shrinks every event metric towards the league average. With a median of 2 matches per player, that prior
does most of the work. Here the prior mean depends on the player's season value of a stand-in metric S:

    lambda_i ~ Gamma(shape k, mean mu_i),   log mu_i = a + b * z(log S_i)

with counts n_i ~ Poisson(e_i * lambda_i), so n_i is negative binomial. a, b and k are fitted by maximum likelihood
within the position group: empirical Bayes with a covariate (the Fay-Herriot idea, with counts). b = 0 gives back
the league prior of version 2.

Validation: each player's event matches are split into two halves (alternating by date). The prior is fitted, and
each player's posterior formed, on one half; the other half is scored by its posterior predictive (negative
binomial) log-likelihood; then the halves swap. A stand-in is adopted for a metric only if it improves the held-out
log-likelihood over the league prior.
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


def heldout_gain(per_match, metric, expo_col, x_by_player):
    """Held-out log-likelihood of the stand-in prior minus the league prior, summed over both halves.
    per_match: rows of one position group (player_id, match_id, tip, otip, counts); x_by_player: covariate."""
    pm = per_match.sort_values(["player_id", "match_id"]).copy()
    pm["half"] = pm.groupby("player_id").cumcount() % 2
    total = {"league": 0.0, "standin": 0.0}
    n_scored = 0
    for train, test in ((0, 1), (1, 0)):
        tr = pm[pm.half == train].groupby("player_id")[[metric, expo_col]].sum()
        te = pm[pm.half == test].groupby("player_id")[[metric, expo_col]].sum()
        ids = tr.index
        x = x_by_player.reindex(ids).to_numpy()
        ok = ~np.isnan(x)
        ids, x = ids[ok], x[ok]
        n_tr, e_tr = tr.loc[ids, metric].to_numpy(float), tr.loc[ids, expo_col].to_numpy(float) / 30
        both = te.index.intersection(ids)
        if len(both) < 5:
            continue
        for name, cov in (("league", None), ("standin", x)):
            a, b, k = fit(n_tr, e_tr, cov)
            sh, rt = prior(a, b, k, np.zeros(len(ids)) if cov is None else cov)
            post_sh, post_rt = sh + n_tr, rt + e_tr
            pos = pd.Index(ids).get_indexer(both)
            n_te, e_te = te.loc[both, metric].to_numpy(float), te.loc[both, expo_col].to_numpy(float) / 30
            mu_te = post_sh[pos] / post_rt[pos]
            total[name] += float(nb_loglik(n_te, e_te, mu_te, post_sh[pos]).sum())
        n_scored += len(both)
    return total["standin"] - total["league"], n_scored
