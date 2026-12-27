# 02 · Who moved the ball into danger at Euro 2024? xT vs VAEP

**Question:** which Euro 2024 players added the most threat with the ball, and do two standard valuation models agree on it?

**Answer:** by Expected Threat (xT), the top five per 90 minutes are Jérémy Doku, Lamine Yamal, Cody Gakpo, Ousmane Dembélé and Nico Williams. That ranking barely moves when the model is refitted on resampled data. VAEP, which values every on-ball action, agrees with xT on the same passes, crosses and carries (Spearman ρ = 0.75), but its overall ranking is led by goalscorers. Getting a VAEP ranking that does not change on every refit took regularisation: see the stability check below.

## Data and split

- **Actions:** all events of six men's tournaments in [Hudl StatsBomb open data](https://github.com/statsbomb/open-data), converted to SPADL actions with [socceraction](https://github.com/ML-KULeuven/socceraction). Every team attacks left to right on a 105 × 68 m pitch.
- **Train:** World Cup 2018, World Cup 2022, Euro 2020, Copa América 2024, AFCON 2023 (263 matches, 530,028 actions).
- **Test:** Euro 2024 (51 matches, 109,984 actions). Both models are fitted without it.
- **Ranking:** 190 Euro 2024 players with at least 270 minutes (three full matches); minutes come from the StatsBomb lineups.

## Expected Threat, written from scratch

[`xt.py`](xt.py) follows [Karun Singh's original post](https://karun.in/blog/expected-threat.html). The pitch is split into 16 × 12 zones. For each zone it estimates how often the ball is shot or moved, how often a shot from there scores, and where successful moves end. It then iterates `xT = shoot × score + move × Σ transition × xT` until the values stop changing (66 iterations at a 10⁻⁶ tolerance). Moves are open-play passes, crosses and carries; set pieces and penalties are excluded.

Fitted on 449,756 moves and 5,929 shots, a zone in the middle of your own half is worth 0.01, the edge of the opponent's box 0.06, and the zone right in front of goal 0.25.

![xT grid](outputs/xt_grid.png)

An action's xT is the value of the zone it ends in minus the zone it starts in. Only successful moves are rated, as in Singh's post. At Euro 2024 that is 88,361 passes, crosses and carries.

![Top 15 by xT per 90](outputs/euro2024_xt_top15.png)

| Player | Minutes | Passes and crosses, xT per 90 | Carries, xT per 90 | Total xT per 90 |
|---|---|---|---|---|
| Jérémy Doku | 329 | 0.182 | 0.196 | 0.378 |
| Lamine Yamal | 526 | 0.203 | 0.105 | 0.307 |
| Cody Gakpo | 558 | 0.183 | 0.112 | 0.294 |
| Ousmane Dembélé | 370 | 0.115 | 0.134 | 0.248 |
| Nico Williams | 514 | 0.092 | 0.133 | 0.225 |
| Joshua Kimmich | 519 | 0.213 | 0.010 | 0.224 |

Doku adds more threat by carrying than by passing; Kimmich, from right back, almost all of it by passing.

## VAEP, and how much to trust it

[`vaep_model.py`](vaep_model.py) implements VAEP ([Decroos et al., KDD 2019](https://arxiv.org/abs/1802.07127)) with socceraction's features and labels. An action's value is the change in the probability that its team scores within the next 10 actions, minus the change in the probability that it concedes. I fitted both probabilities with scikit-learn's `HistGradientBoostingClassifier` on the training tournaments. On Euro 2024 the ROC AUC is 0.80 for scoring and 0.84 for conceding. Penalty shoot-outs are excluded: they break the scoring sequence and gave one shoot-out kick a value of −1.0.

**Stability check.** [`vaep_stability.py`](vaep_stability.py) resamples the 263 training matches five times, refits everything and compares the 190-player rankings between runs.

| Model | Mean Spearman between runs | Lowest pair |
|---|---|---|
| VAEP, default learner (`learning_rate=0.1`, no leaf limits) | 0.27 | 0.16 |
| VAEP, regularised learner (used below) | 0.88 | 0.86 |
| xT | 0.99 | 0.98 |

With the default learner, Lamine Yamal ranked anywhere from 3rd to 117th depending on the resample. The conceding label is rare (0.15% of actions), and an unconstrained model fits noise in it. A slower learning rate, at least 500 actions per leaf, L2 regularisation and early stopping fixed most of it. The published VAEP was trained on 11,565 matches; this one has 263.

**VAEP vs xT on Euro 2024.**

![xT vs VAEP](outputs/xt_vs_vaep.png)

- **On the same actions, the two models agree.** Rated on passes, crosses and carries only, VAEP and xT rank players with ρ = 0.75. Nine of VAEP's top ten by that measure are in xT's top 17.
- **Totals are a different question.** Over every action, ρ drops to 0.39, because VAEP also values shots and goals. All nine players at the top of total VAEP per 90 scored at least once: Ivan Schranz (3 goals in 349 minutes, ranked 102nd by xT), Florian Wirtz, Jamal Musiala and Cody Gakpo lead. Toni Kroos, 10th, is the first without a goal.

| Player | Minutes | Goals | VAEP per 90 | VAEP per 90, passes and carries | xT per 90 (rank) |
|---|---|---|---|---|---|
| Ivan Schranz | 349 | 3 | 0.763 | 0.085 | 0.055 (102) |
| Florian Wirtz | 303 | 2 | 0.683 | 0.288 | 0.169 (17) |
| Jamal Musiala | 443 | 3 | 0.610 | 0.240 | 0.123 (35) |
| Cody Gakpo | 558 | 3 | 0.531 | 0.268 | 0.294 (3) |
| Lamine Yamal | 526 | 1 | 0.336 | 0.485 | 0.307 (2) |

**What to use which for:** xT answers "who moves the ball into dangerous areas?" and is stable even with a few hundred matches. VAEP answers "whose actions changed the score?", which over 300 to 600 minutes is dominated by a handful of goals.

## Limitations

- Per-90 rates over 270 to 660 minutes are small samples; a single goal moves a VAEP ranking a lot.
- xT here ignores failed moves, and neither model sees off-ball positions.
- One tournament for testing; club data would change both models.

## Run it

```bash
python 02-value-models/build_actions.py    # ~3 minutes, writes data/actions.parquet etc.
python 02-value-models/rank_xt.py          # xT grid, ranking, figures
python 02-value-models/vaep_model.py       # VAEP values, xT comparison
python 02-value-models/vaep_stability.py   # bootstrap stability check (slow)
```

Data: Hudl StatsBomb open data.
