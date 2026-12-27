# Football analytics portfolio

Mechatronics engineer moving into football data analysis. Each folder answers one question with open data and ends in a published output.

| Folder | Question | Data | Status |
|---|---|---|---|
| [`00-setup`](00-setup/) | Does the toolchain work end to end? A shot map of the Euro 2024 final. | Hudl StatsBomb open data | Done |
| [`01-xg-model`](01-xg-model/) | How close can a simple logistic regression get to StatsBomb xG? It closes 73% of the gap on Euro 2024. | Hudl StatsBomb open data | Done |
| [`02-value-models`](02-value-models/) | Who moved the ball into danger at Euro 2024? xT from scratch, compared with VAEP and checked for stability. | Hudl StatsBomb open data | Done |
| [`03-tracking`](03-tracking/) | How much space does a back line leave behind it? Kalman velocities, pitch control from scratch, line-to-ball gap. | Metrica open data | Done |
| [`04-broadcast-tracking`](04-broadcast-tracking/) | Which stage of a broadcast tracking pipeline costs pitch control the most? A virtual camera, DLT calibration and a Kalman tracker, scored against the truth. | Metrica open data (simulated broadcast) | Done |
| [`05-real-video`](05-real-video/) | Does the pipeline hold up on real footage? RF-DETR with tiling finds 93.5% of players; tracking identities remains the weak point. | SoccerTrack v2 (CC BY 4.0) | Done |

![Euro 2024 final shot map](00-setup/outputs/euro2024_final_shot_map.png)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python 00-setup/first_shot_map.py
```

Data is streamed from the public sources on first run; nothing is stored in this repository.

## Data credits

- Event data: [Hudl StatsBomb open data](https://github.com/statsbomb/open-data)
- Tracking data: [Metrica Sports sample data](https://github.com/metrica-sports/sample-data)
- Video: [SoccerTrack v2](https://atomscott.github.io/SoccerTrack-v2/) (CC BY 4.0), Scott et al., 2025
