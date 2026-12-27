# 03 · Tracking data: velocities, pitch control and the space behind a back line

**Question:** when a team defends, how much space does it leave behind its back line, and what decides it?

**Answer:** in Metrica's sample game 2, line height on its own says little: the line follows the ball (Spearman ρ = 0.92). At the same ball position, the gap between the ball and the line is what goes with space behind it. With the ball 75 m or more from goal, seconds where the line sat further behind the ball had a median of **152 m²** of attacker-controlled space behind it, against **18 m²** when it stayed close.

Getting there needed clean velocities first. A Kalman filter with an RTS smoother, written from scratch, estimates speeds about as well as Savitzky-Golay. It fills tracking gaps with **60% less error** than linear interpolation.

## Data

[Metrica Sports sample game 2](https://github.com/metrica-sports/sample-data): one anonymised match, 25 Hz, every player and the ball. That is 141,156 frames, about 94 minutes. [`metrica.py`](metrica.py) reads the raw CSVs into metres on a 105 × 68 pitch and rotates the second half so each team attacks the same way all match.

## 1. Velocities: three estimators, tested where the truth is known

[`filters.py`](filters.py) holds three estimators:

- **Finite difference:** central difference of the raw positions.
- **Savitzky-Golay:** a 0.5 s quadratic fit, as in Laurie Shaw's tutorials.
- **Kalman + RTS:** a constant-velocity Kalman filter with a white-noise-acceleration process model, followed by a Rauch-Tung-Striebel backward pass. Missing frames skip the update step, so the filter predicts straight through gaps.

[`velocity_study.py`](velocity_study.py) runs three tests:

1. **Noise level.** Raw positions sit **4.0 cm** (per axis) from a local quadratic fit. That is the measurement noise the filters are set to.
2. **Synthetic runs with known speed.** I simulated 40 players for 2 minutes with realistic, smoothly varying acceleration and added 4 cm of noise. The Kalman process noise (3 m/s²) was picked from five values on this test.

   | Method | Speed RMSE | 99th percentile error |
   |---|---|---|
   | Finite difference | 0.70 m/s | 1.80 m/s |
   | Savitzky-Golay | 0.105 m/s | 0.27 m/s |
   | Kalman + RTS | 0.094 m/s | 0.24 m/s |

   Differencing raw positions multiplies the noise by the frame rate. Both smoothers fix that; the Kalman smoother is about 10% better.

3. **Gaps in real data.** I hid 260 stretches of 1–3 s inside observed tracks and reconstructed them. The error against the hidden positions was **0.38 m** for linear interpolation and **0.15 m** for the Kalman smoother. This matters most for broadcast tracking such as [SkillCorner's](https://skillcorner.github.io/opendata/), where players leave the frame all the time.

![Velocity methods](outputs/velocity_methods.png)

## 2. Pitch control

[`pitch_control.py`](pitch_control.py) implements Spearman's model (*Beyond Expected Goals*, MIT Sloan 2018) on a 50 × 32 grid, vectorised over cells. For each cell it computes every player's time to intercept (0.7 s reaction, then 5 m/s), the ball's travel time at 15 m/s, and a logistic arrival model integrated in 0.04 s steps. Parameters follow the published model as implemented in Laurie Shaw's tutorials. That includes the keeper controlling the ball three times faster, and a zero ball travel time when the ball position is missing. One frame takes about 0.02 s. Velocities come from the Kalman smoother.

![Pitch control before a goal](outputs/goal_pitch_control.png)

## 3. The space behind a back line

[`defensive_lines.py`](defensive_lines.py) samples one frame per second while a team is in possession. Possession comes from Metrica's event data: passes, set pieces, shots and recoveries set it; ball-out and ball-lost events clear it. That gives 2,907 seconds. For the defending team:

- **Line height:** the deepest outfield defender's distance from his own goal line, which is the offside line in practice.
- **Width:** the y-range of the four deepest outfield defenders.
- **Space behind:** the area between that line and the goal where the attacking team's pitch control is above 0.5.

Both teams defended with a median line height of about 30 m (29.8 and 30.5) and a back line about 31–33 m wide.

![Line height and space behind](outputs/line_height_vs_space.png)

| Ball distance from the defending goal | Seconds | Median gap between ball and line | Space behind, line close to the ball | Space behind, line further behind the ball |
|---|---|---|---|---|
| 0–30 m | 463 | 7 m | 194 m² | 201 m² |
| 30–45 m | 684 | 16 m | 192 m² | 219 m² |
| 45–60 m | 718 | 22 m | 116 m² | 223 m² |
| 60–75 m | 569 | 28 m | 49 m² | 138 m² |
| 75–105 m | 473 | 39 m | 18 m² | 152 m² |

"Close" and "further behind" split each row at its median gap. With the ball near the defending box, the gap makes no difference. From 45 m out, the gap matters more the further away the ball is.

**This is an association, not a cause.** A line also drops *because* attackers are running in behind it, so part of this effect may run the other way.

## Limitations

- One match, anonymised teams. The relationship should be checked on more games before anyone coaches from it.
- Possession is inferred from events, and the pitch-control parameters are the published defaults, not refitted to this data.
- Space behind uses a 0.5 control threshold; the areas depend on that choice, which I have not varied.

## Run it

```bash
python 03-tracking/velocity_study.py     # downloads the data (~3 minutes), runs the three tests
python 03-tracking/defensive_lines.py    # pitch control and back-line analysis (~2 minutes)
```

Data: Metrica Sports sample data.
