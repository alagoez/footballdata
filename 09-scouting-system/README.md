# 09 · A scouting system for every outfield position

**Question:** project 08 built one shortlist for one role. Can the same care (small samples, uncertainty, weights) run for every position, using the metrics that SkillCorner itself recommends? And which of those metrics are worth trusting?

**Answer:** [`model.py`](model.py) scores all 403 player-position rows of SkillCorner's open A-League 2024/25 data against **ten role archetypes**. [`outputs/dashboard.html`](outputs/dashboard.html) is a single-file dashboard: download it and open it in a browser, with no server and no internet needed. Pick a role, filter by age and matches, see P(top 5) with a rank range, open a player's profile and find similar players.

Every role uses **SkillCorner's own metric list**. The open season aggregates lack about half of those metrics, such as possession phases, on-ball engagements, carries at speed and line-breaking options. Those are built from the **dynamic events of the 20 open matches** in [`events.py`](events.py). Four findings come out of that:

1. **The stand-ins I used first were mostly wrong.** Version 1 filled the gaps with the closest season column. Measured against the real metric, only five of the 26 stand-ins held up, with a noise-corrected ρ ≥ 0.7. Several pointed the wrong way: for full-backs, "options offered through a line" against SkillCorner's "passing options through the first line" gives **ρ = −0.47**.
2. **Twenty matches is not enough for some metrics.** A player has a median of 2 matches of event data. Forward momentum for full-backs (reliability **0.01**) and direct disruption or regain % for centre-backs (**0.05**) are almost pure noise at that sample size. The model shrinks them to the league average, so they barely move a ranking.
3. **Roles built mostly on event data cannot rank with confidence.** For inverted full-backs, no player has more than a **28%** chance of being in the top five. The model says so instead of pretending.
4. **Roles built on season data still separate players.** In the Direct striker role, L. Rose (90%) and A. Goodwin (86%) stand out, as they did in [08](../08-scouting-shortlist/).
5. **My version-3 result was mostly leakage.** Version 3 let a season metric set the prior of an event metric and kept 9 of 25 stand-ins because they "predicted held-out matches". But the season totals already contain those matches: by group, a median 17–23% of a player's season possession minutes come from the 20 open matches. Version 4 rebuilds each stand-in match by match, takes the held-out matches out of the season total, and repeats the test over 200 random splits with a team-level bootstrap. **One stand-in survives**: passes attempted as the prior for midfielders' possessions in build-up. The rank ranges are back to version 2's (ball-playing centre-back 20.5 places, link-up striker 17.0), so the version-3 narrowing (to 17.9 and 14.1) was not real.
6. **Version 4 was overconfident, and version 5 fixes most of it.** On held-out matches, its 80% intervals contained only 72% of the outcomes, and top-5 calls made at 0.84 came true half the time. Players' counts vary from match to match up to 4.5 times more than the Poisson model assumed. Version 5 estimates that noise per metric. Coverage rises to 77%, and the calibration error of P(top 5) falls from 0.047 to 0.015. The price is wider rank ranges, most of all for event-heavy roles (Number 6: 22.8 → 28.4 places).
7. **A value metric and clips, as context.** Version 6 adds xT added (the grid from project 02) and SkillCorner's EPV to every profile. It also adds 110 tracking clips of a player's best action. At 2 matches per player both value metrics are mostly noise (reliability 0.00–0.51), and they agree only moderately with each other (Spearman 0.40). So they inform a scout rather than rank players.

![Dashboard: the Direct striker ranking, with A. Goodwin's profile, value metrics and a frame from his tracking clip](outputs/dashboard.png)

## Roles (version 5: SkillCorner's metrics, estimated match-to-match noise, one tested hybrid prior)

The metric lists come from SkillCorner's "Smarter Scouting" series (Nov–Dec 2025); see [`roles.py`](roles.py). Metrics marked * come from the 20-match event data.

| Role | Metrics | Behave like | Top three, P(top 5) |
|---|---|---|---|
| Ball-playing centre-back | Possessions in build-up*, pass attempts through the first line*, through the second-last line*, dropping-off runs, support runs | 3.8 | B. Vriends (84%), D. Leonard (65%), B. Warland (36%) |
| Physical centre-back | PSV-99, time to sprint, recovery press engagements*, direct disruption or regain %*, stop or reduce possession danger %* | 3.9 | D. Hall (72%), I. Hughes (44%), R. Grant (32%) |
| Intense full-back | High-intensity distance, overlap runs, runs ahead of the ball, pass attempts to cross-receiver runs*, recovery press engagements* | 3.3 | D. Pierias (71%), W. Scott (67%), Z. de Jesus (62%) |
| Inverted full-back | Passing options through the first line*, pass attempts through the second-last line*, possessions in create*, forward momentum*, on-ball engagements in transition* | 4.0 | S. Roux (26%), Dane Ingham (26%), T. Aquilina (25%) |
| Number 6 | Passing options in build-up*, possessions in build-up*, passing options through the first line*, pass attempts through the second-last line*, stop or reduce danger %* | 3.4 | Léo Sena (76%), J. Brillante (42%), K. Grozos (32%) |
| Box-to-box midfielder | High-intensity distance, possessions in build-up*, possessions in finish*, carries at speed*, on-ball engagements* | 3.8 | F. Gallegos (53%), Léo Sena (45%), A. Cáceres (42%) |
| Wide winger | PSV-99, carries at speed*, runs ahead of the ball, runs in behind, pass attempts to cross-receiver runs* | 4.1 | N. Mileusnić (61%), J. Drew (59%), Clarismario Rodrigues (53%) |
| Inverted winger | Passing options through the second-last line*, receptions in tight spaces*, forward momentum*, possessions in finish*, pass attempts to runs in behind* | 4.3 | D. Arzani (44%), R. Piscopo (44%), Z. Clough (32%) |
| Direct striker | Runs in behind, cross-receiver runs, off-ball runs in transition*, PSV-99, sprint distance | 2.8 | L. Rose (89%), A. Goodwin (85%), M. Ruhs (62%) |
| Link-up striker | Passing options through the second-last line*, coming-short runs, quick passes, pass attempts to runs in behind*, pass attempts to cross-receiver runs* | 3.8 | H. Ishige (72%), G. May (72%), A. Kuen (60%) |

**Behave like** is the effective number of independent metrics. Version 1's Number 6 behaved like 1.1, because all four of its stand-ins measured involvement in possession; with SkillCorner's own metrics it is 3.3. Part of that rise is noise: noisy metrics also look independent.

## Version 4: the hybrid test, repaired

Version 2 shrinks every event metric towards the league average. With 2 matches per player, that prior does most of the work. [`hybrid.py`](hybrid.py) lets a season stand-in set the prior instead:

- λ_i ~ Gamma(shape k, mean μ_i), log μ_i = a + b·z(log S_i), where S_i is the player's season value of the stand-in. Counts are Poisson given λ, so the marginal is negative binomial; a, b and k are fitted by maximum likelihood within the position group. This is empirical Bayes with a covariate, the Fay–Herriot idea applied to counts. With b = 0 it reduces to version 2.

**What was wrong with version 3.** Its test split each player's event matches into two halves, fitted on one and scored the other. But the covariate S_i came from the season aggregates, and those already include the held-out matches. The aggregates count only performances of 60+ minutes in one position group, and by that rule the 20 open matches make up a median 17–23% of a player's season possession minutes (by group). A stand-in that counts the same passes as the event metric was therefore partly predicting the matches it had already seen. One split and a fixed threshold of 2 log-likelihood units added more room for luck.

**Version 4:**

1. **Remove the leak.** [`standins.py`](standins.py) rebuilds 20 season stand-ins match by match from the dynamic events. Against the season rates over the same minutes, 17 of them come back within 15% with the same ranking (pooled ratio 0.91–1.11, Spearman 0.77–0.97). The three that do not are overlap runs (ratio 1.17), options offered (ρ 0.08) and options offered through a line (ratio 0.58, ρ −0.75); the last probably explains version 1's negative result for that stand-in. For each split, the held-out matches are subtracted from the season total before the covariate is formed. Physical stand-ins (sprint distance, high-intensity actions) need tracking data for every match, so they cannot be cleaned and are not eligible.
2. **Repeat the split.** 200 random splits of the 20 matches into 10 training and 10 held-out matches. Priors are fitted on the training matches only. Every player with held-out minutes is scored, including those with no training minutes, who are scored on the prior alone, which is where a prior matters most.
3. **Resample by team.** Players of one team share matches, so they are not independent. Each player's gain is averaged over the splits and the total is bootstrapped over the 13 teams, giving a 90% interval.
4. **Rule, fixed before the run:** a stand-in is used only if it can be cleaned and the lower end of its cleaned 90% interval is above zero.

| Group | Event metric | Stand-in | v3 gain | v4, leak left in | v4, leak removed | Used |
|---|---|---|---|---|---|---|
| Midfielders | Possessions in build-up | Passes attempted | +3.9 | +4.2 [+1.8, +6.7] | **+4.2 [+1.4, +6.9]** | **yes** |
| Midfielders | Pass attempts through the second-last line | Line-breaking passes | +3.1 | +6.6 [+3.0, +10.2] | +4.2 [−0.3, +8.7] | no |
| Centre-backs | Pass attempts through the second-last line | Line-breaking passes | +10.9 | +7.0 [+3.3, +10.4] | +3.4 [−1.5, +7.5] | no |
| Centre-forwards | Pass attempts to runs in behind | Passes to runs | +3.3 | +2.5 [+0.7, +4.3] | +1.5 [−0.3, +3.3] | no |
| Centre-backs | Pass attempts through the first line | Line-breaking passes | +3.6 | +2.2 [+1.0, +3.4] | +0.3 [−1.1, +1.6] | no |
| Wide attackers | Possessions in finish | Dangerous passes | +3.5 | +1.6 [+0.1, +3.0] | +0.6 [−0.5, +1.8] | no |
| Wide attackers | Pass attempts to runs in behind | Passes to runs | +2.4 | +1.0 [−0.8, +2.7] | −0.1 [−1.4, +1.2] | no |
| Full-backs | Pass attempts through the second-last line | Line-breaking passes | +2.6 | +1.2 [−1.0, +3.3] | −1.3 [−4.2, +1.4] | no |
| Wide attackers | Carries at speed | Sprint distance | +2.8 | +1.3 [+0.4, +2.4] | cannot be cleaned | no |
| 16 other pairs | | | −2.4 to +1.4 | −1.5 to +0.4 | −1.2 to +0.4 | no |

Gains are held-out log-likelihood over the league prior, averaged over the splits; brackets are 90% team-bootstrap intervals.

- **The leak was most of the effect.** With the leak left in, 7 stand-ins pass the same interval rule; with it removed, 1 does. The leak is largest where the stand-in and the event metric count the same passes: line-breaking passes for midfielders (+6.6 → +4.2) and centre-backs (+7.0 → +3.4). Where they count different things, such as runs against possessions, it is near zero.
- **The one survivor is modest.** Passes attempted and possessions in build-up both count how often a midfielder is on the ball, and the gain barely moves when the leak is removed (+4.2 → +4.2). But among the 16 midfielders with 5+ matches its rank correlation with the real metric is only +0.19 [−0.28, +0.58], so it sharpens the prior more than it ranks players.
- **Two near-misses stay near-misses.** Line-breaking passes for midfielders and centre-backs have positive means but intervals that cross zero. A covariate with all 20 open matches removed (what the deployed model uses, so the same events are not counted in both prior and likelihood) puts both above zero, but that rule was not the one fixed before the run, so I do not adopt them on it.

| Role | Top P(top 5), v2 → v3 → v4 | Mean 80% rank range, v2 → v3 → v4 |
|---|---|---|
| Ball-playing centre-back | 0.89 → 0.88 → 0.89 | 20.5 → 17.9 → 20.5 |
| Link-up striker | 0.77 → 0.80 → 0.77 | 17.0 → 14.1 → 17.0 |
| Inverted winger | 0.53 → 0.68 → 0.52 | 23.4 → 23.5 → 23.3 |
| Number 6 | 0.76 → 0.82 → 0.78 | 22.6 → 22.1 → 22.8 |
| Box-to-box midfielder | 0.54 → 0.55 → 0.57 | 27.9 → 27.4 → 27.2 |
| Inverted full-back | 0.37 → 0.38 → 0.37 | 32.6 → 31.8 → 32.6 |
| Direct striker | 0.90 → 0.90 → 0.90 | 11.1 → 11.1 → 11.1 |

The version-3 narrowing of the ball-playing centre-back and link-up striker ranges was produced by the leak. Every number in this table comes from one run with fixed seeds; the first two columns are the committed version-2 and version-3 outputs.

Run with `NO_HYBRID=1` to get version 2, and `SPLITS=20` for a quick run.

## Version 5: are the intervals and P(top 5) calibrated?

The model's selling point is that it says how sure it is. That is only worth something if it is right about it: an 80% interval should contain the outcome about 80% of the time, and of the players given P(top 5) = 0.3, about 30% should end up there. The true rates are never seen, but held-out matches are. [`calibration.py`](calibration.py) runs this test on the posterior predictive:

1. 200 random splits of the 20 open matches into 10 training and 10 held-out matches.
2. On the training matches, each event metric is fitted exactly as `model.py` fits it, per position group, and each player's posterior is formed.
3. The held-out matches are predicted from the posterior, given each player's held-out minutes. The checks:
   - **Interval coverage and PIT.** This uses the randomised probability integral transform for counts (Czado, Gneiting & Held, 2009). If the model is calibrated, the PIT values are uniform, so 80% of them fall between 0.1 and 0.9.
   - **Top 5.** The held-out counts are simulated 1,000 times, and players are ranked by held-out rate. The predicted P(top 5) is then compared with how often each player really was in the held-out top 5, with the Brier score (Brier, 1950) as the measure. There are two baselines. One gives every player 5 / n. The other is a naive scout who picks the top 5 by raw training rate.
   - **Rank range.** Does the predicted 80% range of the held-out rank contain the observed rank?

The test covers 32 event metric × position group pairs. It also covers the three roles built only from event data: inverted full-back, Number 6 and inverted winger, each scored as the equal-weight mean z-score. Players are ranked if they have 30+ held-out minutes.

**Version 4 was overconfident.** Its 80% intervals contained a mean of **72%** of the held-out counts, and the worst metric only 57%. Its most confident top-5 calls, predicted at 0.84, came true half the time (0.50). The cause is the noise model. Version 4 assumes a player's counts vary from match to match like Poisson counts. They vary more than that, because the opponent, the score and the player's job change from match to match.

**The fix: estimate the noise** ([`noise.py`](noise.py)). For each metric and position group, the dispersion D is the Pearson χ² of each match against the player's own rate, over its degrees of freedom. This is the quasi-likelihood approach (McCullagh & Nelder, 1989). D = 1 is Poisson. The model then treats the noise as D times Poisson: counts and exposures are divided by D in the update. In the test, D is estimated on the training matches only.

| Check, 200 splits | Version 4, Poisson noise | Version 5, estimated noise | Calibrated |
|---|---|---|---|
| Held-out counts inside the 80% interval (mean, 32 rows) | 72% (57–80%) | **77%** (71–83%) | 80% |
| Inside the 50% interval | 44% | **48%** | 50% |
| Top 5: expected calibration error | 0.047 | **0.015** | 0 |
| Top 5: the most confident calls (predicted ≈ 0.8) | 0.84 → 0.50 | 0.81 → 0.58 | equal |
| Top 5: Brier score (base rate 0.162, naive scout 0.279) | 0.162 | **0.157** | lower is better |
| Observed held-out rank inside the 80% rank range | 78% | **83%** | 80% |
| Number 6 role: calibration error / rank-range coverage | 0.116 / 68% | **0.027 / 81%** | 0 / 80% |

![Calibration](outputs/calibration.png)

- **D is far from 1.** For event metrics it ranges from 1.0 to 4.5 when estimated on all 20 matches. It is highest for passing options and on-ball engagements, which depend heavily on the opponent. For the season counts it ranges from 1.0 to 2.1, measured on their match-by-match rebuild ([`standins.py`](standins.py)). Physical metrics keep their published match-to-match CVs.
- **Calibrated is not the same as sharp.** With about one held-out match per player, the held-out top 5 is mostly noise. Even the calibrated model beats the base rate by only 3% in Brier score (0.157 vs 0.162). The naive scout, who trusts raw rates, does much worse, at 0.279. That gap is the point of the shrinkage. The model's main value on this sample is to say correctly that it does not know, rather than to pick the top 5.
- **The highest probabilities are still too high** (0.81 → 0.58). About 1% of predictions fall in that bin. The test covers only event metrics; season and physical metrics have no per-match data, so they cannot be checked this way.

What it changes in the rankings: every role is less certain, and most so the event-heavy ones.

| Role | Top P(top 5), v4 → v5 | Mean 80% rank range, v4 → v5 |
|---|---|---|
| Number 6 | 0.78 → 0.76 | 22.8 → 28.4 |
| Inverted winger | 0.52 → 0.44 | 23.3 → 26.6 |
| Ball-playing centre-back | 0.89 → 0.85 | 20.5 → 23.8 |
| Box-to-box midfielder | 0.57 → 0.54 | 27.2 → 30.7 |
| Inverted full-back | 0.37 → 0.28 | 32.6 → 35.0 |
| Link-up striker | 0.77 → 0.73 | 17.0 → 19.0 |
| Direct striker | 0.90 → 0.89 | 11.1 → 12.0 |

Run with `NO_DISPERSION=1` for version 4's Poisson noise. The hybrid test of version 4 still uses Poisson noise; the one adopted stand-in passes again in version 5 (+4.1 [+1.4, +6.8]).

## Version 6: value added (xT) and tracking clips

The research behind version 4 found that clubs agree on one headline value metric, and that a scout wants to see the player, not only his numbers. Version 6 adds both, as context beside the role fit rather than inside it.

**xT added** ([`xt_events.py`](xt_events.py)). The expected-threat grid from [project 02](../02-value-models/) (Singh, 2018), fitted on StatsBomb open data, is applied to every SkillCorner player possession. A carry is credited from where the possession starts to where it ends; a successful pass from release to reception, as in project 02. The grid is not refitted on A-League data: 20 matches have about 500 shots, too few for a stable grid.
- **Coordinates checked, not assumed.** SkillCorner's event coordinates are already turned so the team in possession attacks towards +x: goalkeepers' possessions sit at a median of about −43 m and shots at about +38 m, whichever way the team plays. In the tracking clips, the player's position at the start of the possession matches the event location to a median of 0.19 m.
- **Checked against SkillCorner's own model.** The open events also carry SkillCorner's EPV (expected possession value). Per player, xT and EPV agree only moderately: Spearman 0.40 over 71 players with 60+ minutes in possession. A version of xT that also charges lost balls agrees less (0.34), so I kept project 02's definition.
- **Both shrunk.** Each is a sum of values, not a count, so it uses a normal model. The match-to-match variance within a player is estimated from the 20 matches ([`noise.py`](noise.py)).

| Group | Reliability, xT | Reliability, EPV | xT vs EPV, Spearman (players) |
|---|---|---|---|
| Centre-forwards | 0.05 | 0.08 | +0.05 (8) |
| Centre-backs | 0.51 | 0.23 | +0.59 (20) |
| Full-backs | 0.00 | 0.07 | +0.30 (16) |
| Midfielders | 0.24 | 0.18 | +0.52 (16) |
| Wide attackers | 0.17 | 0.03 | +0.63 (11) |

Reliability is at the median event exposure, about 2 matches. It is low almost everywhere. For full-backs the spread between players is not distinguishable from noise, so the dashboard shows no percentile. A value model needs more matches than the 20 open ones before it can rank players; here it is context.

**Tracking clips** ([`clips.py`](clips.py)). For the four matches with open tracking data, the dashboard plays each player's highest-xT possession as a short animation of all 22 players and the ball: 3 s before to 3 s after, at 10 frames per second, turned so his team attacks right. That gives 110 clips, 1.9 MB inside the single-file dashboard. Players SkillCorner did not see on screen and extrapolated are drawn hollow, the same flag project 06 measured. Across the clips, 67% of player positions were seen on screen.

## Did the version-1 stand-ins track the real metrics?

Each row compares a season-data stand-in with SkillCorner's metric from the 20 matches, among players with 5+ matches and at least 60 event minutes. **Caveat found in version 4:** the season stand-in also contains those 20 matches, so these correlations share the overlap that inflated the version-3 test and are probably too high; a cleaned table is still to do. The table uses version 4's Poisson noise (`NO_DISPERSION=1`). With version 5's estimated noise the raw ρ values barely move, but the reliabilities fall, so fewer rows pass the 0.3 bar for a corrected value. *Corrected* is Spearman's (1904) correction for attenuation, ρ / √(reliability × reliability). It is shown only when both reliabilities are at least 0.3. With 8–20 players per row, treat single values loosely: the 90% intervals (Fisher z, with the Spearman variance of Fieller, Hartley & Pearson, 1957) are in `outputs/scouting.json` and are wide, for example +0.58 [+0.25, +0.79] for centre-backs' line-breaking passes against passes through the first line.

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
   - Counts use a Gamma-Poisson model, with the noise scaled by an estimated dispersion D per metric and group (quasi-likelihood, version 5).
   - Shares of on-ball engagements use a Beta-binomial model, scaled the same way.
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
- **More event matches, not better stand-ins.** With the leak removed, season stand-ins add almost nothing to 2 matches of event data. Only more event data will make the event-heavy roles (inverted full-back, inverted winger) usable.
- **A leak-free proxy-validity table**, built the same way as the version-4 test.

## Run it

```bash
python 09-scouting-system/events.py           # -> data/skillcorner/event_metrics.csv (20 matches)
python 09-scouting-system/standins.py         # -> season stand-ins rebuilt per match, with their calibration
python 09-scouting-system/xt_events.py        # -> xT per possession (grid from project 02)
python 09-scouting-system/clips.py            # -> outputs/clips.json (needs the four tracking files)
python 09-scouting-system/model.py            # -> outputs/scouting.json (NO_HYBRID=1 for version 2; about 2 minutes)
python 09-scouting-system/build_dashboard.py  # -> outputs/dashboard.html
python 09-scouting-system/calibration.py      # -> outputs/calibration.json (about 4 minutes)
python 09-scouting-system/plot_calibration.py # -> outputs/calibration.png
```

Data, from [SkillCorner open data](https://github.com/SkillCorner/opendata):
- the three season-aggregate CSVs, in `data/skillcorner/aggregates/` (see [08](../08-scouting-shortlist/));
- `{id}_dynamic_events.csv` and `{id}_match.json` for all 20 matches, in `data/skillcorner/{id}/` (about 90 MB).
- `{id}_tracking_extrapolated.jsonl` for matches 1925299, 1953632, 1996435 and 2006229 (about 100 MB each), for the clips (as in [06](../06-skillcorner-broadcast/)).

## Sources

- SkillCorner open data, A-League 2024/25 (MIT licence), and the "Smarter Scouting: Profiling Players Beyond the Position Group" series (centre-backs, full-backs, midfielders, wingers, strikers; SkillCorner, 2025).
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78(1), 1–3.
- Czado, C., Gneiting, T. & Held, L. (2009). Predictive model assessment for count data. *Biometrics* 65(4), 1254–1261.
- Efron, B. & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association* 70, 311–319.
- Franks, A., D'Amour, A., Cervone, D. & Bornn, L. (2016). Meta-analytics: tools for understanding the statistical properties of sports metrics. *Journal of Quantitative Analysis in Sports* 12(4), 151–165.
- Gregson, W., Drust, B., Atkinson, G. & Di Salvo, V. (2010). Match-to-match variability of high-speed activities in Premier League soccer. *International Journal of Sports Medicine* 31(4), 237–242.
- McCullagh, P. & Nelder, J. A. (1989). *Generalized Linear Models*, 2nd ed. Chapman & Hall.
- Pappalardo, L. et al. (2019). PlayeRank. *ACM Transactions on Intelligent Systems and Technology* 10(5), 59.
- Fay, R. E. & Herriot, R. A. (1979). Estimates of income for small places: an application of James-Stein procedures to census data. *Journal of the American Statistical Association* 74, 269–277.
- Fieller, E. C., Hartley, H. O. & Pearson, E. S. (1957). Tests for rank correlation coefficients. I. *Biometrika* 44(3/4), 470–481.
- Singh, K. (2018). Introducing Expected Threat (xT). https://karun.in/blog/expected-threat.html
- Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology* 15(1), 72–101.
