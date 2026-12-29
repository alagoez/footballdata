# 10 · Testing a viral tactics guide with data

A 6-page guide, "How Modern Football Actually Works" by **@sneakho_**, went round social media. It lists nine off-ball mechanics that "top coaches" use. It is a coaching text, not a study, and it gives no data. This project checks the three claims that open data can test most directly. The guide's credit stays with its author; only the tests are mine.

**Data:** SkillCorner A-League open data (MIT): 20 matches of dynamic events, 3,998 team possessions, 13 teams. Tracking for 4 of the matches is used to check one count. **Outcome:** a shot in the possession. The open data has no xG per shot, so this counts chances, not their quality. **Uncertainty:** 90% intervals from a cluster bootstrap over the 13 teams (2,000 resamples, 300 for the regressions), because one team's possessions are not independent.

![Three claims](outputs/claims.png)

## Verdicts

| # | Claim in the guide | What the data says | Verdict |
|---|---|---|---|
| 09 | The first 5 seconds after winning the ball are the window | After an open-play regain, the shot rate is lowest in the first 5 s (0.28 shots per minute of live possession [0.21, 0.34]) and highest at 5-15 s (0.50 and 0.55). Only 14% [11, 17] of the shots after a regain come within 5 s. The part of the claim about counter-pressing holds: winning the ball back within 5 s of losing it gives a shot in 16.0% of those possessions, against 10.7% for later regains, +5.3 points [+2.2, +8.6]. Most of the gap is where the ball is won: in the opponent half alone it shrinks to +2.4 [−2.3, +7.4]. | **Half true.** Winning it back fast pays, mostly because it happens high up. The 5 seconds after winning it are not when the shots come. |
| 05 | Rest defence (3+2 behind the ball) stops the counter | Losses in the opponent half: with fewer than 5 outfield players behind the ball the opponent shoots in 9.7% [7.3, 13.0] of its counters, with 5 or more in 7.5% [5.9, 8.9]. That is +2.2 points [0.0, +5.5], or +1.7 [+0.4, +3.4] for shots within 15 s. Across all 2,794 open-play losses, once the ball's position is held fixed, each extra player behind the ball changes the odds of a counter shot by a factor of 1.05 [0.99, 1.11]. | **Not shown.** The gap is small and goes away once the ball's position is held fixed. That does not prove rest defence is useless; see the limits. |
| 01 | Half-spaces expose every defence | Attacking third, passes aimed at a teammate: a pass into the half-space leads to a shot within 10 s in 16.7% [14.5, 18.6] of attempts, against 8.3% [7.0, 9.7] out wide. That is +8.5 points [+6.6, +9.9], about twice the wide rate. Holding the ball's x position fixed, a half-space reception has 2.4 times the odds of a wide one [2.1, 2.8]. The centre is still more dangerous per attempt (21.1%), but only 55% of those passes arrive, against 77% into the half-space. In the middle third there is no gap (+0.4 [−0.3, +1.2]). | **True in the final third.** Half-spaces are the best trade between access and danger there, though "every defence" goes too far. |

The other six mechanics, and what the same data could do with them:

| # | Mechanic | Can it be tested here? |
|---|---|---|
| 02 | Pressing traps | Yes: SkillCorner engagements have `angle_of_engagement`, `force_backward` and `pressing_chain`. |
| 03 | Possession is not control | Yes, and the literature already supports it: once team strength is accounted for, possession share relates weakly to results (Collet, 2013). |
| 04 | Third-man runs | Partly: A→B→C pass chains and the `give_and_go` flag. |
| 06 | Roles over positions | Already used: the role archetypes in [09](../09-scouting-system/) follow this idea. |
| 07 | Scanning | No. Broadcast tracking has no head orientation. The evidence comes from video coding (Jordet et al., 2013). |
| 08 | Overload one side, switch against a low block | Yes: switches, `n_opponents_bypassed` and line breaks against SkillCorner's `low_block` phase. |

## How each test is built

- **Team possession:** a run of player possessions by one team (SkillCorner `first_player_possession_in_team_possession`). An **open-play regain** starts with `recovery` or `pass_interception`, with no stoppage before it, right after an opponent possession. **Restarts** are throw-in, goal-kick, free-kick and corner receptions.
- **09 hazard:** shots per minute of possession still alive in each time bin since the regain. Time at risk ends at the first shot or when the ball is lost. A **counter-press regain** is one in which the team wins the ball back within 5 s of losing it, with only an opponent possession in between. The 5 s comes from the guide; Bauer & Anzer (2021) describe it as a coaching rule attributed to Guardiola, not a definition.
- **05 rest defence:** SkillCorner's `n_teammates_ahead_end` on the last possession before an open-play loss. Outfield players behind the ball = 9 − teammates ahead, since the goalkeeper is always behind. The counter is the opponent's next possession. **Check against tracking:** in the 4 matches with tracking, I counted outfield players goal-side of the ball at the same frame. For 531 losses, Spearman is 0.97, 87% agree within one player, and 89% fall on the same side of the 5-player rule. 76% of those player positions were detected rather than extrapolated (see 06).
- **01 half-spaces:** SkillCorner's five channels (wide left/right, half-space left/right, centre). For completion, a pass counts by where its target stood when the pass was played: the reception channel exists only for completed passes, so using it would make every completion rate 100%. A shot counts if it comes in the same possession within 10 s.

## Limits

- **One league, 20 matches, 13 teams.** The intervals are wide, and the team bootstrap has only 13 clusters.
- **Shots, not xG.** A half-space chance and a wide cross both count as one shot.
- **Observational.** Teams choose when to keep five players back. A side that keeps few behind the ball may do it because it is pinning the opponent deep, so fewer counters are possible to begin with. The test shows no association, not no effect. A fair test of 05 would compare teams' plans, which needs more data than this.
- **Rest defence is counted by depth only.** "3+2" in the guide is also about where those players stand relative to the opponent's forwards. Event data cannot see that; tracking could, but only 4 matches have it.
- **Which counter-press is meant.** In 09, "within 5 s of losing it" is my reading of the guide. With 3 or 7 seconds the numbers would move.

## Run

```bash
python 10-tactics-claims/claims.py        # -> outputs/results.json   (a few minutes; reads the 4 tracking files)
python 10-tactics-claims/plot_claims.py   # -> outputs/claims.png
```

Data as in [06](../06-skillcorner-broadcast/) and [09](../09-scouting-system/): SkillCorner open data under `data/skillcorner/`.

## Sources

- @sneakho_, *How Modern Football Actually Works* (social media guide, 6 pages). The claims tested here are quoted from it in summary.
- Bauer, P. & Anzer, G. (2021). Data-driven detection of counterpressing in professional football. *Data Mining and Knowledge Discovery*, 35, 2009-2049. https://doi.org/10.1007/s10618-021-00763-7
- Collet, C. (2013). The possession game? A comparative analysis of ball retention and team success in European and international football, 2007-2010. *Journal of Sports Sciences*, 31(2), 123-136.
- Jordet, G., Bloomfield, J. & Heijmerikx, J. (2013). The hidden foundation of field vision in English Premier League (EPL) soccer players. *MIT Sloan Sports Analytics Conference*.
- SkillCorner open data and dynamic events documentation: https://github.com/SkillCorner/opendata
