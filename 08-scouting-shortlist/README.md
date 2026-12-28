# 08 · Scouting shortlist: a direct centre-forward, 24 or younger

**Question:** a team that plays on the break wants a young striker who attacks the space behind the last line. Who in the A-League 2024/25 fits, and how sure can we be?

**Answer:** the 2-page report is at [`outputs/shortlist_report.pdf`](outputs/shortlist_report.pdf).

| Player | Team | Age | Matches (runs / physical) | P(top 5) | Rank range (80%) |
|---|---|---|---|---|---|
| **A. Goodwin** | Adelaide United | 20.6 | 14 / 16 | 100% | 1–2 |
| A. Piol | Macarthur | 20.7 | 4 / 5 | 90% | 2–6 |
| M. Ruhs | Western United | 22.8 | 5 / 5 | 89% | 1–6 |
| N. Botić | Western United | 23.5 | 18 / 24 | 68% | 3–7 |
| B. Gibson | Newcastle Jets | 22.5 | 7 / 8 | 67% | 3–7 |

Goodwin is the only clear pick: he is in the top five in every one of 4,000 draws, and at the 88th percentile or higher on all five metrics. Piol and Ruhs have strong numbers from only 4–5 matches, so they need more viewing before a decision.

## The profile

The metrics follow SkillCorner's own **Direct Striker** archetype (Passarotti, 2025). One quality term is added.

| Metric | Normalisation | Why |
|---|---|---|
| Runs in behind | per 30 min of team possession (P30 TIP) | the core of the role |
| Runs in behind rated dangerous | P30 TIP | quality, not only volume |
| Cross-receiver runs | P30 TIP | part of SkillCorner's archetype |
| PSV-99 | season, km/h | peak speed SkillCorner can repeat, the 99th percentile of a player's speeds |
| Sprint distance | per 90 | repeated high-speed work |

**P30 TIP** puts every player on the same 30 minutes of his team's possession. A striker in a dominant team is not favoured just because his team has the ball more.

**Age.** Forwards peak around 25 in the big five leagues (Dendir, 2016), so the brief takes players who are 24 or younger on 30 June 2025.

**Comparison group.** Players are compared only with centre-forwards (69 in the data, 32 with 5+ matches), as role-aware ranking does (Pappalardo et al., 2019).

## Making a season table safe to rank

![Shrinkage](outputs/shrinkage.png)

Sorted raw, the season's top five centre-forwards include three players seen in a **single match**. [`scouting.py`](scouting.py) does four things about that.

1. **Shrinkage.** Run counts get an empirical-Bayes Gamma-Poisson model, with rates per 30 TIP minutes and a prior fitted to all centre-forwards by the method of moments. The fewer matches, the stronger the pull to the league average, as in Efron & Morris (1975).
2. **Physical noise from the literature.** Sprint distance gets a normal-normal model. Its match-to-match noise is the coefficient of variation of sprint distance measured in the Premier League, 30.8% (Gregson et al., 2010).
3. **Uncertainty.** 4,000 draws from each player's posterior give P(top 5) and a rank range.
4. **Weights.** SkillCorner gives the archetype's metrics but no weights. Each draw uses random (flat Dirichlet) weights, so the shortlist does not depend on one choice.

PSV-99 is a season peak and is not shrunk. Instead, the ranking needs at least 5 matches with physical data.

![Shortlist](outputs/shortlist.png)

## What was not settled

- **The Poisson assumption.** I tested it on the four matches with SkillCorner event data, but only 5 players appear in more than one of them, which is too few (dispersion 0.92). If runs vary more from match to match than Poisson allows, the rank ranges are too narrow. The other 16 matches' event files (about 95 MB) would settle it.
- **No outcome test.** Nothing here shows that the shortlisted players go on to do better; that would need a later season.
- **Data quality.** SkillCorner states that about 97% of player identities are correct, and off-screen positions are extrapolated. [06](../06-skillcorner-broadcast/) measures how often that happens.
- **Not covered:** finishing, heading, injuries, contracts and price. Those come from video, medical staff and the market.

## Run it

```bash
python 08-scouting-shortlist/scouting.py   # table and numbers
python 08-scouting-shortlist/report.py     # figures and the PDF (Microsoft Edge)
```

Data: the three season-aggregate CSVs from [SkillCorner open data](https://github.com/SkillCorner/opendata) (`data/aggregates/`), saved to `data/skillcorner/aggregates/` as `obr.csv`, `physical.csv` and `passing.csv`. The dispersion check also uses the dynamic events of matches 1925299, 1953632, 1996435 and 2006229.

## Sources

- SkillCorner open data, A-League 2024/25 season aggregates (MIT licence). Passarotti, L. (2025). [Smarter Scouting: Profiling Players Beyond the Position Group: Strikers](https://skillcorner.com/us/articles/smarter-scouting---profiling-players-beyond-the-position-group-strikers). SkillCorner.
- Dendir, S. (2016). When do soccer players peak? A note. *Journal of Sports Analytics* 2(2), 89–105.
- Efron, B. & Morris, C. (1975). Data analysis using Stein's estimator and its generalizations. *Journal of the American Statistical Association* 70, 311–319.
- Gregson, W., Drust, B., Atkinson, G. & Di Salvo, V. (2010). Match-to-match variability of high-speed activities in Premier League soccer. *International Journal of Sports Medicine* 31(4), 237–242.
- Pappalardo, L., Cintia, P., Ferragina, P., Massucco, E., Pedreschi, D. & Giannotti, F. (2019). PlayeRank. *ACM Transactions on Intelligent Systems and Technology* 10(5), 59.
