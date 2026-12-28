# 09 · A scouting system for every outfield position

**Question:** project 08 built one shortlist for one role. Can the same care (small samples, uncertainty, weights) run for every position, and which of the metrics are worth trusting in the first place?

**Answer:** [`model.py`](model.py) scores all 403 player-position rows of SkillCorner's open A-League 2024/25 data against **ten role archetypes**. [`outputs/dashboard.html`](outputs/dashboard.html) is a single-file dashboard: download it and open it in a browser, with no server and no internet needed. It lets you pick a role, filter by age and matches, see P(top 5) with a rank range, open a player's profile and find similar players.

The model also checks its own inputs, and two findings matter as much as the rankings:

- **Some metrics are mostly noise.** For full-backs, runs into the half-space have a reliability of **0.13**. Most of the spread between players is sampling luck. For wingers, three run types sit between 0.54 and 0.59.
- **Some roles measure less than their names promise.** The Number 6's four metrics behave like **1.1** independent metrics: they all measure how involved a player is in possession. The direct striker's five behave like 2.0, because runs in behind and dangerous runs in behind correlate at ρ 0.97, and PSV-99 and sprint distance at 0.90.

![Dashboard](outputs/dashboard.png)

## Roles

Each archetype comes from SkillCorner's "Smarter Scouting" series (Nov–Dec 2025), two per position group. The metric lists are in [`roles.py`](roles.py).

| Role | SkillCorner archetype | Metrics | Behave like | Proxies | Top three, P(top 5) |
|---|---|---|---|---|---|
| Ball-playing centre-back | Ball-Playing Centre-Back | 5 | 3.4 | 2 | K. Trewin (87%), A. Šušnjar (71%), D. Leonard (60%) |
| Physical centre-back | Physical and Aggressive Centre-Back | 4 | 2.4 | 2 | R. Grant (100%), B. Hamill (97%), H. Matthews (88%) |
| Intense full-back | Intense Full-Back | 5 | 3.0 | 2 | W. Scott (66%), Z. de Jesus (66%), J. Inserra (55%) |
| Inverted full-back | Inverted Full-Back | 4 | 2.9 | 4 | R. Kitto (82%), A. Hamzaoui (62%), A. Behich (54%) |
| Number 6 | Number 6 | 4 | **1.1** | 4 | Léo Sena, J. O'Shea, J. Brimmer (all 100%) |
| Box-to-box midfielder | Box-to-Box | 4 | 2.0 | 3 | A. Kuen (96%), A. Lopane (84%), S. Mauk (71%) |
| Wide winger | Wide Winger | 5 | 3.1 | 2 | J. Drew (85%), N. Mileusnić (68%), D. Arzani (62%) |
| Inverted winger | Inverted Winger | 4 | 2.8 | 4 | D. Arzani (99%), B. Folami (53%), J. Lolley (49%) |
| Direct striker | Direct Striker | 5 | 2.0 | 0 | L. Rose (100%), A. Goodwin (98%), P. Klimala (84%) |
| Link-up striker | Link-Up Striker | 4 | 1.8 | 2 | G. May (93%), A. Kuen (74%), Mikael Doka (74%) |

- **Behave like:** the effective number of independent metrics, (Σλ)² / Σλ² over the eigenvalues of the metrics' rank correlations.
- **Proxies:** SkillCorner metrics that the open aggregates do not contain (possession phases, on-ball engagements, carries at speed, forward momentum, receptions in tight spaces), with the closest available column in their place. The dashboard lists every substitution.

These rankings are over all ages. Project 08's under-24 shortlist is the Direct striker role filtered by age.

## Method

1. **Exposure.** Every count per 30 minutes of team possession is turned back into a total with its exposure, so a player seen in one match and one seen in twenty are not treated alike.
2. **Shrinkage, per position group and metric** (empirical Bayes, Efron & Morris 1975):
   - Counts use a Gamma-Poisson model, with the prior fitted by the method of moments.
   - Physical per-match averages use a normal-normal model. The match-to-match noise comes from Gregson et al. (2010): a coefficient of variation of 16.2% for high-speed running and 30.8% for sprint distance. 16.2% is also used, as an approximation, for high-intensity counts and decelerations, for which I have no published figure.
   - Season peaks (PSV-99, time to sprint) are not shrunk, but need 5+ matches.
3. **Reliability and redundancy**, following Franks et al. (2016):
   - **Discrimination:** 1 − mean sampling variance / variance between players. It shows how much of the spread is real.
   - **Independence:** metric pairs with Spearman ρ ≥ 0.7, and the effective number of metrics per role.
   - For physical metrics, reliability depends on the assumed coefficient of variation, so treat those values as model-based.
4. **Role fit:** the mean z-score of the role's metrics. A z-score here is in units of the **estimated spread of true values between players** (the prior's standard deviation), not the spread of the shrunk values. Dividing by the shrunk spread would blow a noisy, heavily shrunk metric back up; my first version did exactly that, and I fixed it.
5. **Uncertainty:** 4,000 draws, each with posterior values and random (flat Dirichlet) weights, give P(top 5) and an 80% rank range within the position group.
6. **Similar players:** the cosine similarity of the shrunk profile within the position group. Each metric is weighted by its reliability.

## Reliability by position group

| Group | Lowest reliability | Strongly redundant pairs |
|---|---|---|
| Centre-forwards | dropping-off runs 0.47 | runs in behind ~ dangerous runs in behind (0.97); PSV-99 ~ sprint distance (0.90) |
| Centre-backs | support runs 0.74 | none |
| Full-backs | **runs into the half-space 0.13** | line-breaking passes ~ options through a line (0.83) |
| Midfielders | all ≥ 0.91 | passes, options offered, options through a line and line-breaking passes all correlate at 0.88–0.94 |
| Wide attackers | runs into the half-space 0.54, pulling wide 0.56, ahead of the ball 0.59 | PSV-99 ~ sprint distance (0.79) |

## What would make it better

- **Two seasons**, for Franks et al.'s third meta-metric, stability: does a player's value carry over to the next season?
- **An outcome**, such as moves to bigger clubs or minutes the next season, to test whether the role fit predicts anything. Today it ranks profiles and does not predict success.
- **The missing metrics.** Possession phases and on-ball engagements are in SkillCorner's match-level dynamic events. Building them for all 20 open matches would replace some proxies, but 20 matches cover only a fraction of each player's season.
- **Drop or merge redundant metrics** in the Number 6 and Direct striker roles, so the remaining weights say something new.

## Run it

```bash
python 09-scouting-system/model.py            # -> outputs/scouting.json (a few seconds)
python 09-scouting-system/build_dashboard.py  # -> outputs/dashboard.html
```

Data: the three season-aggregate CSVs of [SkillCorner open data](https://github.com/SkillCorner/opendata) in `data/skillcorner/aggregates/` (see [08](../08-scouting-shortlist/)).

## Sources

- SkillCorner open data, A-League 2024/25 season aggregates (MIT licence), and the "Smarter Scouting: Profiling Players Beyond the Position Group" series (centre-backs, full-backs, midfielders, wingers, strikers; SkillCorner, 2025).
- Efron, B. & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association* 70, 311–319.
- Franks, A., D'Amour, A., Cervone, D. & Bornn, L. (2016). Meta-analytics: tools for understanding the statistical properties of sports metrics. *Journal of Quantitative Analysis in Sports* 12(4), 151–165.
- Gregson, W., Drust, B., Atkinson, G. & Di Salvo, V. (2010). Match-to-match variability of high-speed activities in Premier League soccer. *International Journal of Sports Medicine* 31(4), 237–242.
- Pappalardo, L. et al. (2019). PlayeRank. *ACM Transactions on Intelligent Systems and Technology* 10(5), 59.
