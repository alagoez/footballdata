# 09 · A scouting system for every outfield position

**Question:** project 08 built one shortlist for one role. Can the same care (small samples, uncertainty, weights) run for every position, using the metrics that SkillCorner itself recommends? And which of those metrics are worth trusting?

**Answer:** [`model.py`](model.py) scores all 403 player-position rows of SkillCorner's open A-League 2024/25 data against **ten role archetypes**. [`outputs/dashboard.html`](outputs/dashboard.html) is a single-file dashboard: download it and open it in a browser, with no server and no internet needed. Pick a role, filter by age and matches, see P(top 5) with a rank range, open a player's profile and find similar players.

Every role uses **SkillCorner's own metric list**. The open season aggregates lack about half of those metrics, such as possession phases, on-ball engagements, carries at speed and line-breaking options. Those are built from the **dynamic events of the 20 open matches** in [`events.py`](events.py). Four findings come out of that:

1. **The stand-ins I used first were mostly wrong.** Version 1 filled the gaps with the closest season column. Measured against the real metric, only five of the 26 stand-ins held up, with a noise-corrected ρ ≥ 0.7. Several pointed the wrong way: for full-backs, "options offered through a line" against SkillCorner's "passing options through the first line" gives **ρ = −0.47**.
2. **Twenty matches is not enough for some metrics.** A player has a median of 2 matches of event data. Forward momentum for full-backs (reliability **0.01**) and direct disruption or regain % for centre-backs (**0.05**) are almost pure noise at that sample size. The model shrinks them to the league average, so they barely move a ranking.
3. **Roles built mostly on event data cannot rank with confidence.** For inverted full-backs, no player has more than a **37%** chance of being in the top five. The model says so instead of pretending.
4. **Roles built on season data still separate players.** In the Direct striker role, L. Rose (90%) and A. Goodwin (87%) stand out, as they did in [08](../08-scouting-shortlist/).

![Dashboard](outputs/dashboard.png)

## Roles (version 2)

The metric lists come from SkillCorner's "Smarter Scouting" series (Nov–Dec 2025); see [`roles.py`](roles.py). Metrics marked * come from the 20-match event data.

| Role | Metrics | Behave like | Top three, P(top 5) |
|---|---|---|---|
| Ball-playing centre-back | Possessions in build-up*, pass attempts through the first line*, through the second-last line*, dropping-off runs, support runs | 3.9 | B. Vriends (89%), D. Leonard (69%), B. Warland (52%) |
| Physical centre-back | PSV-99, time to sprint, recovery press engagements*, direct disruption or regain %*, stop or reduce possession danger %* | 3.9 | D. Hall (77%), I. Hughes (46%), A. Lebib (34%) |
| Intense full-back | High-intensity distance, overlap runs, runs ahead of the ball, pass attempts to cross-receiver runs*, recovery press engagements* | 3.3 | D. Pierias (71%), Z. de Jesus (70%), W. Scott (69%) |
| Inverted full-back | Passing options through the first line*, pass attempts through the second-last line*, possessions in create*, forward momentum*, on-ball engagements in transition* | 4.1 | Dane Ingham (37%), S. Roux (33%), T. Aquilina (32%) |
| Number 6 | Passing options in build-up*, possessions in build-up*, passing options through the first line*, pass attempts through the second-last line*, stop or reduce danger %* | 3.3 | Léo Sena (76%), C. Timmins (67%), J. Brillante (50%) |
| Box-to-box midfielder | High-intensity distance, possessions in build-up*, possessions in finish*, carries at speed*, on-ball engagements* | 3.8 | F. Gallegos (54%), A. Ouahim (51%), Léo Sena (47%) |
| Wide winger | PSV-99, carries at speed*, runs ahead of the ball, runs in behind, pass attempts to cross-receiver runs* | 4.1 | N. Mileusnić (67%), J. Drew (63%), L. Gillion (57%) |
| Inverted winger | Passing options through the second-last line*, receptions in tight spaces*, forward momentum*, possessions in finish*, pass attempts to runs in behind* | 4.3 | D. Arzani (53%), R. Piscopo (53%), N. Mileusnić (50%) |
| Direct striker | Runs in behind, cross-receiver runs, off-ball runs in transition*, PSV-99, sprint distance | 2.8 | L. Rose (90%), A. Goodwin (87%), M. Ruhs (66%) |
| Link-up striker | Passing options through the second-last line*, coming-short runs, quick passes, pass attempts to runs in behind*, pass attempts to cross-receiver runs* | 3.8 | H. Ishige (77%), G. May (74%), A. Kuen (61%) |

**Behave like** is the effective number of independent metrics. Version 1's Number 6 behaved like 1.1, because all four of its stand-ins measured involvement in possession; with SkillCorner's own metrics it is 3.3. Part of that rise is noise: noisy metrics also look independent.

## Did the version-1 stand-ins track the real metrics?

Each row compares a season-data stand-in with SkillCorner's metric from the 20 matches, among players with 5+ matches and at least 60 event minutes. *Corrected* is Spearman's (1904) correction for attenuation, ρ / √(reliability × reliability). It is shown only when both reliabilities are at least 0.3. With 8–20 players per row, treat single values loosely.

| Group | Stand-in | Real metric | n | ρ | Corrected |
|---|---|---|---|---|---|
| Centre-backs | Line-breaking passes | Pass attempts through the second-last line | 20 | +0.83 | **+1.00** |
| Centre-backs | Line-breaking passes | Pass attempts through the first line | 20 | +0.58 | **+0.76** |
| Centre-backs | Passes attempted | Possessions in build-up | 20 | +0.42 | +0.52 |
| Centre-backs | High-intensity actions out of possession | Recovery press engagements | 16 | +0.33 | +0.41 |
| Centre-backs | High decelerations | Direct disruption or regain % | 20 | +0.15 | real metric too noisy |
| Full-backs | Passes to runs | Pass attempts to cross-receiver runs | 16 | +0.51 | **+0.86** |
| Full-backs | Options offered through a line | Passing options through the first line | 16 | −0.41 | **−0.47** |
| Full-backs | Line-breaking passes | Pass attempts through the second-last line | 16 | +0.27 | +0.46 |
| Full-backs | Underlap runs | Possessions in create | 16 | +0.25 | +0.38 |
| Full-backs | High-intensity actions out of possession | Recovery press engagements | 12 | +0.63 | real metric too noisy |
| Full-backs | Runs into the half-space | Forward momentum | 16 | +0.02 | both too noisy |
| Midfielders | Line-breaking passes | Pass attempts through the second-last line | 16 | +0.69 | **+0.81** |
| Midfielders | High-intensity actions out of possession | On-ball engagements | 17 | +0.46 | +0.54 |
| Midfielders | Passes attempted | Possessions in build-up | 16 | +0.19 | +0.23 |
| Midfielders | Passing options offered | Passing options in build-up | 16 | −0.19 | −0.21 |
| Midfielders | Options offered through a line | Passing options through the first line | 16 | −0.08 | −0.10 |
| Midfielders | Runs ahead of the ball / runs into the box | Possessions in finish | 16 | +0.04 / −0.02 | +0.05 / −0.02 |
| Wide attackers | Dangerous passes | Possessions in finish | 11 | +0.74 | **+1.00** |
| Wide attackers | Runs into the half-space | Passing options through the second-last line | 11 | +0.28 | +0.64 |
| Wide attackers | Runs pulling wide | Pass attempts to cross-receiver runs | 11 | +0.23 | +0.46 |
| Wide attackers | Sprint distance | Carries at speed | 11 | +0.15 | +0.26 |
| Wide attackers | Dangerous runs found / passes to runs | Tight receptions / passes to runs in behind | 11 | +0.58 / +0.26 | real metric too noisy |
| Centre-forwards | Dropping-off runs | Passing options through the second-last line | 8 | −0.14 | −0.28 |
| Centre-forwards | Passes to runs | Pass attempts to runs in behind | 8 | +0.55 | real metric too noisy |

The pattern is clear. Where the stand-in counts the same kind of action, it works: line-breaking passes, passes to runs, dangerous passes. Where it counts a related but different action, for example a run instead of a possession, or any line instead of the first line, it does not.

## Method

1. **Exposure.** Every count is turned back into a total with its exposure: minutes of team possession for P30 TIP, minutes out of possession for P30 OTIP. Event-data exposures come from each match file.
2. **Shrinkage, per position group and metric** (empirical Bayes; Efron & Morris, 1975):
   - Counts use a Gamma-Poisson model.
   - Shares of on-ball engagements use a Beta-binomial model.
   - Physical per-match averages use a normal-normal model. The match-to-match noise is 16.2% for high-speed running and 30.8% for sprint distance (Gregson et al., 2010). 16.2% is also used, as an approximation, for high-intensity distance and counts.
   - Season peaks (PSV-99, time to sprint) are not shrunk, but need 5+ matches.
   - A player with no event coverage keeps the prior for event metrics: the league average with its full uncertainty.
3. **Reliability and redundancy** (Franks et al., 2016):
   - **Discrimination:** 1 − mean sampling variance / variance between players.
   - **Independence:** metric pairs with Spearman ρ ≥ 0.7, and the effective number of metrics per role, (Σλ)² / Σλ².
4. **Role fit:** the mean z-score of the role's metrics, in units of the estimated spread of true values between players (the prior's standard deviation). Dividing by the spread of the shrunk values instead would blow a noisy, heavily shrunk metric back up. My first version did that, and I fixed it.
5. **Uncertainty:** 4,000 draws, each with posterior values and random (flat Dirichlet) weights, give P(top 5) and an 80% rank range within the position group.
6. **Similar players:** the cosine similarity of the shrunk profile within the position group. Each metric is weighted by its reliability.

## Event metric definitions

SkillCorner names its metrics but does not publish the exact rules, so these are mine:

| Metric | Rule on the dynamic events |
|---|---|
| Possessions in build-up / create / finish | player possessions in that team phase |
| Carries at speed | player possessions with a carry and an average speed above 15 km/h |
| Forward momentum | player possessions flagged `forward_momentum` |
| Receptions in tight spaces | player possessions starting with a space constraint of "hard" or "very hard" |
| Passing options in build-up / through the first / second-last line | passing-option events with that phase or line-break flag |
| Pass attempts through the first / second-last line | player possessions ending in a pass with that line-break flag |
| Pass attempts to cross-receiver runs / runs in behind | targeted passing options on runs of that type, credited to the passer |
| Off-ball runs in transition | off-ball runs during a transition or quick-break phase |
| On-ball engagements, in transition, recovery presses | on-ball engagement events, in total, while defending a transition or quick break, and of subtype `recovery_press` |
| Direct disruption or regain %, stop or reduce danger % | share of on-ball engagements ending in a direct regain or disruption, or flagged as stopping or reducing danger |

## What would make it better

- **More matches of event data.** Twenty matches give a median of 2 per player. A full season of dynamic events, which SkillCorner sells, would make the event-heavy roles usable.
- **Two seasons**, for Franks et al.'s third meta-metric, stability.
- **An outcome**, such as next season's minutes or a move to a bigger club, to test whether role fit predicts anything. Today it ranks profiles and does not predict success.
- **A hybrid** for event-heavy roles: where a season stand-in is validated (corrected ρ ≥ 0.7), it could be combined with the event metric instead of replacing it.

## Run it

```bash
python 09-scouting-system/events.py           # -> data/skillcorner/event_metrics.csv (20 matches)
python 09-scouting-system/model.py            # -> outputs/scouting.json
python 09-scouting-system/build_dashboard.py  # -> outputs/dashboard.html
```

Data, from [SkillCorner open data](https://github.com/SkillCorner/opendata):
- the three season-aggregate CSVs, in `data/skillcorner/aggregates/` (see [08](../08-scouting-shortlist/));
- `{id}_dynamic_events.csv` and `{id}_match.json` for all 20 matches, in `data/skillcorner/{id}/` (about 90 MB).

## Sources

- SkillCorner open data, A-League 2024/25 (MIT licence), and the "Smarter Scouting: Profiling Players Beyond the Position Group" series (centre-backs, full-backs, midfielders, wingers, strikers; SkillCorner, 2025).
- Efron, B. & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association* 70, 311–319.
- Franks, A., D'Amour, A., Cervone, D. & Bornn, L. (2016). Meta-analytics: tools for understanding the statistical properties of sports metrics. *Journal of Quantitative Analysis in Sports* 12(4), 151–165.
- Gregson, W., Drust, B., Atkinson, G. & Di Salvo, V. (2010). Match-to-match variability of high-speed activities in Premier League soccer. *International Journal of Sports Medicine* 31(4), 237–242.
- Pappalardo, L. et al. (2019). PlayeRank. *ACM Transactions on Intelligent Systems and Technology* 10(5), 59.
- Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology* 15(1), 72–101.
