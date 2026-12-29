# Football analytics portfolio

Mechatronics engineer moving into football data analysis. Each folder answers one question with open data, is scored against a baseline or the ground truth, and says where it went wrong.

## In one minute

- **Chance quality (xG):** a model with 8 features closes **73%** of the gap between a constant guess and the commercial StatsBomb xG on Euro 2024, a tournament it never saw. Applied to the final: Spain 1.82, England 0.63.
- **Ball progression (xT, VAEP):** Doku, Yamal and Gakpo moved the ball into danger most at Euro 2024. The default VAEP setup ranks players differently each time it is refit (rank agreement between refits 0.27); regularised, 0.88.
- **Defensive lines (tracking):** the line follows the ball (Spearman 0.92). With the ball 75 m or more from goal, a line that stays close to the ball leaves a median 18 m² of attacker-controlled space behind it; one that sits far behind the ball leaves 152 m².
- **Video to tracking data:** on a real 4K panorama, tiled detection finds **93.5%** of players against 56.7% in one pass. Keeping identities is the hard part. Shirt colour and track stitching cut identity switches from 78 to 66 a minute. Most of those left are between teammates.
- **Broadcast tracking (SkillCorner):** the line-follows-the-ball result replicates in 4 A-League matches (Spearman 0.90). But with the ball 75 m or more from goal, the four deepest defenders are all on screen in only 5% of seconds; in 58% all four are extrapolated.
- **Opposition report:** a 4-page report on Spain written before the Euro 2024 final. On the held-out final, its six-match profile beat the no-scouting forecast on 11 of 17 metrics; style measures held, small counts did not.
- **Scouting:** a shortlist of young direct centre-forwards in the A-League. Sorted raw, three of the season's top five strikers were seen in one match; after shrinkage, one pick is in the top five in all 4,000 draws.
- **Scouting system:** ten roles across all outfield positions in a dashboard, each with SkillCorner's own metric list; the missing half is built from 20 matches of event data. Checked against those real metrics, only 5 of my 26 first stand-ins held up, and roles built mostly on event data cannot yet rank players with confidence. A hybrid step lets a season stand-in set the prior only where it predicts held-out matches better. My first test passed 9 of 25, but the season data already contained the held-out matches; with that leak removed and the test repeated over 200 splits, 1 passes. A held-out calibration test then showed the intervals were too narrow (80% intervals held 72% of outcomes); estimating match-to-match noise brings that to 77%. Each profile also shows xT added and SkillCorner's EPV, and 110 players have a tracking clip of their best action.
- **Testing a viral tactics guide:** three claims from a widely shared coaching guide (@sneakho_), checked on 3,998 A-League possessions. Half-spaces hold up: in the final third, a pass into the half-space leads to a shot twice as often as one out wide. Rest defence (5+ players behind the ball) shows no clear effect once the ball's position is held fixed. On transitions, winning the ball back within 5 s pays (+5.3 points shot rate), mostly because it happens high up, and the shots come 5-15 s after a regain, not in the first 5.

![Euro 2024 final: cumulative xG](01-xg-model/outputs/final_xg_race.png)

## Projects

| Folder | Question | Data |
|---|---|---|
| [`00-setup`](00-setup/) | Does the toolchain work end to end? A shot map of the Euro 2024 final. | Hudl StatsBomb open data |
| [`01-xg-model`](01-xg-model/) | How close can a simple logistic regression get to StatsBomb xG? | Hudl StatsBomb open data |
| [`02-value-models`](02-value-models/) | Who moved the ball into danger at Euro 2024? xT from scratch, compared with VAEP and checked for stability. | Hudl StatsBomb open data |
| [`03-tracking`](03-tracking/) | How much space does a back line leave behind it? Kalman velocities, pitch control from scratch, line-to-ball gap. | Metrica open data |
| [`04-broadcast-tracking`](04-broadcast-tracking/) | Which stage of a broadcast tracking pipeline costs pitch control the most? Virtual camera, calibration and a Kalman tracker, scored against the truth. | Metrica open data (simulated broadcast) |
| [`05-real-video`](05-real-video/) | Does the pipeline hold up on real footage? RF-DETR with tiling, a pitch mask, a tuned tracker, shirt colour and track stitching. | SoccerTrack v2 (CC BY 4.0) |
| [`06-skillcorner-broadcast`](06-skillcorner-broadcast/) | How much of the back line does a broadcast camera see, and does the line-to-ball finding of 03 hold in another league? | SkillCorner open data (MIT) |
| [`07-opposition-report`](07-opposition-report/) | A 4-page opposition report on Spain for England before the Euro 2024 final, checked against the held-out final. | Hudl StatsBomb open data, events and 360 |
| [`08-scouting-shortlist`](08-scouting-shortlist/) | A shortlist of young direct centre-forwards in the A-League, with shrinkage for small samples and the probability of each pick. | SkillCorner open data, season aggregates |
| [`09-scouting-system`](09-scouting-system/) | Ten role archetypes for every outfield position, with shrinkage, metric reliability checks, P(top 5) and similar players, in a single-file dashboard. | SkillCorner open data, season aggregates and 20 matches of events |
| [`10-tactics-claims`](10-tactics-claims/) | Do three claims from a viral tactics guide (transition window, rest defence, half-spaces) hold up in data? | SkillCorner open data, 20 matches of events, 4 of tracking |

| | |
|---|---|
| ![xT top 15](02-value-models/outputs/euro2024_xt_top15.png) | ![Line height and space](03-tracking/outputs/line_height_vs_space.png) |
| ![Pitch control at a goal](03-tracking/outputs/goal_pitch_control.png) | ![Team-aware tracking](05-real-video/outputs/team_tracking.png) |

## How the work is done

- **Held-out tests.** Models are trained on one set of tournaments or minutes and reported on another: Euro 2024 for xG, the second half of the clip for tracking.
- **Baselines.** Every result is compared with something simpler: a constant guess, a model without a motion filter, or the commercial number.
- **Wrong turns are kept.** Each README has a section on the assumptions that turned out wrong, such as the line-height hypothesis in 03 or the noise hypothesis in 05.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python 00-setup/first_shot_map.py
```

Event and tracking data are streamed from the public sources on first run. Project 05 needs a separate CV environment and the SoccerTrack v2 files; see its README. No data is stored in this repository.

## Data credits

- Event data: [Hudl StatsBomb open data](https://github.com/statsbomb/open-data)
- Tracking data: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data)
- Broadcast tracking: [SkillCorner open data](https://github.com/SkillCorner/opendata) (MIT licence)
- Video: [SoccerTrack v2](https://atomscott.github.io/SoccerTrack-v2/) (CC BY 4.0), Scott et al., 2025
