"""Match-to-match noise beyond Poisson or binomial, estimated from per-match counts.

calibration.py found that the Gamma-Poisson and Beta-binomial models of version 4 were overconfident on held-out
matches: a player's counts vary from match to match more than a Poisson count would (opponent, score, role). The
fix is quasi-likelihood (McCullagh & Nelder, 1989): estimate a dispersion D per metric and position group, treat
the noise as D times the Poisson (or binomial) variance, and divide counts and exposures by D in the update.
"""
import pandas as pd


def dispersion(rows, col, den, kind):
    """Quasi-likelihood dispersion D on training player-matches (McCullagh & Nelder, 1989): Pearson chi-square
    of each match against the player's own rate, over its degrees of freedom. D = 1 is the Poisson (or binomial)
    noise model.py assumes; D > 1 means matches vary more than that."""
    if kind == "ev_share":
        n, k = rows[den].to_numpy(float), rows[col].to_numpy(float)
        use = n > 0
        df = pd.DataFrame(dict(pid=rows.player_id.to_numpy()[use], n=n[use], k=k[use]))
        tot = df.groupby("pid")[["n", "k"]].transform("sum")
        p = (tot.k / tot.n).clip(1e-3, 1 - 1e-3)
        chi = ((df.k - df.n * p) ** 2 / (df.n * p * (1 - p))).sum()
    else:
        ecol = "tip" if kind == "ev_tip" else "otip"
        e, n = rows[ecol].to_numpy(float) / 30, rows[col].to_numpy(float)
        use = e > 0.1
        df = pd.DataFrame(dict(pid=rows.player_id.to_numpy()[use], e=e[use], n=n[use]))
        tot = df.groupby("pid")[["e", "n"]].transform("sum")
        mu = df.e * tot.n / tot.e
        ok = mu > 0
        chi = ((df.n - mu) ** 2 / mu)[ok].sum()
        df = df[ok]
    dof = len(df) - df.pid.nunique()
    return max(float(chi / dof), 1.0) if dof > 0 else 1.0
