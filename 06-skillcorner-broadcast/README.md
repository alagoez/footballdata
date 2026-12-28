# 06 · Broadcast tracking and the back line

**Question:** project 03 found, in Metrica's sample game, that the gap between the ball and the back line matters more than line height. Does that hold in broadcast tracking data from another league, and how much of the back line does a broadcast camera actually see?

**Answer:** the first half holds: the line follows the ball here too (Spearman ρ = 0.90, against 0.92 in Metrica). A line further behind the ball has more space behind it in every zone of the pitch. But the zone where the effect was strongest in 03, with the ball 75 m or more from goal, is the zone the camera barely sees: the four deepest defenders are all on screen in **5%** of those seconds and all extrapolated in **58%**. There, the result rests mostly on SkillCorner's extrapolated positions.

## Data

[SkillCorner open data](https://github.com/SkillCorner/opendata) (MIT licence, a joint release with PySport): broadcast tracking at 10 fps from A-League 2024/25 matches. Each player position comes with `is_detected`, which says whether the player was on screen or extrapolated. Four of the twenty matches are used here (about 90 MB each):

- 1925299 Brisbane - Perth Glory
- 1953632 Central Coast Mariners - Melbourne City
- 1996435 Sydney FC - Adelaide United
- 2006229 Melbourne City - Macarthur FC

They give 13,148 seconds with a team in possession. The data is not committed; download it from the repository above into `data/skillcorner/<match id>/`.

## Method

[`back_line.py`](back_line.py) follows [`03-tracking/defensive_lines.py`](../03-tracking/defensive_lines.py), one frame per second while a team has the ball:

- **Line height:** the deepest outfield defender's distance from his own goal. The goal side comes from where the keeper stands in each period.
- **Gap:** the ball's distance from that goal minus the line height.
- **Space behind the line:** attacker-controlled area (pitch control > 0.5) between the line and the goal. Pitch control is the Spearman (2018) model from project 03, with Savitzky-Golay velocities.
- **On screen:** for each second, how many of the four deepest defenders have `is_detected` = True.

## Results

| Ball distance from goal | Seconds | Back four all on screen | All extrapolated | Space behind, line close to the ball | Line further behind |
|---|---|---|---|---|---|
| 0–30 m | 2,607 | 83% | 5% | 152 m² | 223 m² |
| 30–45 m | 2,084 | 77% | 3% | 223 m² | 268 m² |
| 45–60 m | 2,794 | 55% | 10% | 187 m² | 303 m² |
| 60–75 m | 2,793 | 29% | 28% | 183 m² | 312 m² |
| 75–105 m | 2,868 | **5%** | **58%** | 176 m² | 241 m² |

Close and further behind are split at the median gap within each zone, as in 03.

Restricted to the seconds when the whole back four is on screen, the effect stays clear up to 60 m: 170 against 308 m² at 45–60 m. Beyond 75 m only 146 such seconds are left, and the difference disappears (299 against 304 m²).

![Back line in broadcast tracking](outputs/back_line_broadcast.png)

**What this says, and what it does not:**

- The line-follows-the-ball result replicates in a second league and a second data source.
- The line-to-ball gap goes with more space behind in every zone, but less sharply than in Metrica's single game: 176 against 241 m² beyond 75 m here, 18 against 152 m² there. The leagues, the number of matches (4 here, 1 there) and the data source all differ, so I can't say which one drives the difference.
- The on-screen-only subset is not a clean test. The camera shows the back line when the ball is far from goal only in particular situations, for example a long ball in flight, so those 146 seconds are not typical ones. They show how little of that zone is observed, not that the effect is absent.
- Extrapolated positions are not visibly noisy: raw speeds above 12 m/s between consecutive frames occur in 0.0005% of detected and 0.0007% of extrapolated player-frames. The positions arrive already smoothed.

## What would help next

1. All twenty matches, and the split by team, to see whether the gap–space relation differs between teams.
2. A validation of extrapolated back-line positions against detected ones: hide detected frames, extrapolate them, and measure the error by distance from the camera's view.

## Run it

```bash
python 06-skillcorner-broadcast/back_line.py          # ~7 minutes for 4 matches
python 06-skillcorner-broadcast/back_line.py --plot   # redraw the figure only
```

Data: SkillCorner open data (MIT licence). Credit SkillCorner.
