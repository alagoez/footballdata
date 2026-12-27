# 01 · An xG model from scratch

**Question:** how close can a simple, explainable logistic regression get to StatsBomb's commercial xG model?

**Answer:** on a tournament it never saw (Euro 2024), my model closes **73% of the gap** between knowing nothing and StatsBomb xG. Measured by log loss, it improves 0.0316 on a constant-rate baseline, against 0.0434 for StatsBomb. Shot by shot, its values correlate with StatsBomb's at r = 0.89.

## Data and split

- **Shots:** every non-penalty shot from six men's international tournaments in [Hudl StatsBomb open data](https://github.com/statsbomb/open-data). Penalty shoot-outs and kick-off shots are excluded.
- **Train:** World Cup 2018, World Cup 2022, Euro 2020, Copa América 2024, AFCON 2023. That is 6,205 shots and 570 goals.
- **Test:** Euro 2024, held out as a whole tournament: 1,304 shots and 98 goals. Splitting by tournament rather than by random shot keeps matches, teams and referees out of both sides at once.

## Features

| Feature | How it is computed |
|---|---|
| `distance` | From the shot location to the centre of the goal (StatsBomb units, 120 × 80 pitch) |
| `angle` | Angle subtended by the two posts, seen from the shot location |
| `is_header`, `is_free_kick`, `first_time`, `under_pressure` | StatsBomb event attributes |
| `defenders_in_cone` | Opponents, keeper included, inside the triangle formed by the shooter and the two posts, from the shot's freeze frame |
| `gk_off_line` | How far the keeper stands off his goal line, from the freeze frame (capped at 30) |

Model A uses distance and angle only. Model B uses all eight features. Both are standardised and fitted with `LogisticRegression(alpha=0.01)` in scikit-learn 1.10.

## Results on Euro 2024

| Model | Log loss ↓ | Brier ↓ | ROC AUC ↑ | Total xG (98 goals) |
|---|---|---|---|---|
| Constant (training goal rate) | 0.2685 | 0.0698 | 0.500 | 119.8 |
| A: distance + angle | 0.2482 | 0.0666 | 0.705 | 116.1 |
| B: + six context features | 0.2369 | 0.0642 | 0.750 | 109.2 |
| StatsBomb xG | 0.2251 | 0.0615 | 0.787 | 111.4 |

![Calibration](outputs/calibration.png) ![Model vs StatsBomb](outputs/model_vs_statsbomb.png)

**Reading the model:** coefficients are per standard deviation of each feature.

| Feature | Coefficient | Effect on goal probability |
|---|---|---|
| distance | −0.81 | Lowers it; distance matters most |
| angle | +0.38 | Raises it |
| keeper off his line | +0.36 | Raises it |
| defenders in the cone | −0.35 | Lowers it |
| free kick | +0.33 | Raises it, relative to open play from the same spot |
| header | −0.29 | Lowers it |
| under pressure | −0.14 | Lowers it |
| first time | +0.02 | Roughly no effect |

![xG surface](outputs/xg_surface.png)

## Match analysis: the Euro 2024 final

Spain created **1.82 non-penalty xG** to England's **0.63** with my model. StatsBomb gives 1.79 and 0.73. Spain's winner, Oyarzabal in the 86th minute, was also their best chance of the night: 0.35 in my model and 0.28 in StatsBomb's. The 2–1 scoreline flattered England: their best chance was worth 0.14 xG in my model.

![xG race](outputs/final_xg_race.png)

## Limitations

- About 6,000 training shots, all from international tournaments. Club football and a larger sample would change the coefficients.
- Freeze frames record where players stood, not where they were moving or how they were facing.
- The model is linear in its features. Interactions, such as a header from close range, would need a tree model or explicit interaction terms.

## Run it

```bash
python 01-xg-model/build_dataset.py   # ~2 minutes, writes data/shots.parquet
python 01-xg-model/train_xg.py        # metrics, figures, model
python 01-xg-model/match_report.py    # the xG race of the final
```

Data: Hudl StatsBomb open data.
