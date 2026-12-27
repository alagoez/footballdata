# 04 · From a broadcast camera to pitch coordinates, scored against the truth

**Question:** how accurate does a broadcast tracking pipeline need to be before pitch control from it can be trusted, and which stage loses the most?

**Answer:** in a simulation where the truth is known, the camera's narrow view is not the main problem. Missing the players who are off screen changes in-view pitch control by only 0.01–0.02 (mean absolute difference in control probability). The biggest loss was in the tracker: dropping a visible player for the single frame his detection was missed. Letting tracks coast for up to five frames on their Kalman prediction cut the pipeline's pitch-control error from **0.104 to 0.062–0.067**, on both test clips.

## Why a simulation

Real broadcast footage needs rights, and a detector needs labelled frames to be checked against. This project instead films Metrica's open tracking data with a **virtual broadcast camera**, so every stage can be scored against the true positions. Moving to real video later replaces one step, the detector; calibration, tracking and evaluation stay.

| Stage | How it is simulated | Code |
|---|---|---|
| Camera | Pinhole camera 35 m behind the near touchline, 20 m up, 32° field of view, panning to follow a smoothed ball position | [`camera.py`](camera.py) |
| Calibration | 37 pitch keypoints (line intersections, spots, centre circle, penalty arcs), detected with 1.5 px noise; a homography per frame by normalised DLT; frames whose visible points are nearly collinear keep the last good estimate | [`camera.py`](camera.py) |
| Detection | Each visible player's foot point with 2 px noise, 8% missed detections, 0.2 false positives per frame, team from shirt colour with 3% errors | [`run.py`](run.py) |
| Tracking | Online, in pitch coordinates: constant-velocity Kalman prediction, 1.5 m gate, Hungarian assignment, matching cascade, duplicate suppression, 1 s track memory | [`tracker.py`](tracker.py) |
| Evaluation | CLEAR-MOT-style matching to the truth (2 m threshold); re-entries after leaving the view counted separately from identity switches | [`run.py`](run.py) |

![A virtual broadcast frame](outputs/broadcast_frame.png)

## Results

Two 3-minute clips of Metrica game 2. The tracker settings (gate, duplicate threshold) were tuned while debugging the first clip; the second clip, from the second half, was run afterwards without changes as a hold-out check.

| | First clip (tuning) | Second clip (hold-out) |
|---|---|---|
| Players in view, mean of 22 | 14.7 | 18.4 |
| Calibration error in view, mean / 95th percentile | 0.16 / 0.31 m | 0.16 / 0.30 m |
| Raw detection error | 0.34 m | 0.36 m |

**Tracking**

| Tracker | Clip | Visible players tracked | Position error | Identity switches per minute |
|---|---|---|---|---|
| No motion model | first | 90.0% | 0.37 m | 79 |
| Kalman | first | 90.7% | 0.22 m | 31 |
| Kalman, 5-frame coasting | first | 98.8% | 0.22 m | 25 |
| No motion model | hold-out | 88.3% | 0.43 m | 230 |
| Kalman | hold-out | 89.7% | 0.28 m | 67 |
| Kalman, 5-frame coasting | hold-out | 97.3% | 0.29 m | 66 |

The Kalman prediction cuts position error by 35–40% and identity switches by 2.5 to 3.4 times. More players in view means more crossings and more switches; the hold-out clip is the harder one. Re-entries, where a player leaves the view and comes back with a new identity, run at 24–32 per minute for every tracker. Keeping identity through them would need appearance features such as shirt numbers.

**Pitch control.** Mean absolute difference from pitch control on the true positions of all 22 players, over the cells in the camera view, once per second:

| Input | First clip | Hold-out |
|---|---|---|
| True positions of the players in view | 0.021 | 0.014 |
| Pipeline, Kalman tracker | 0.104 | 0.104 |
| Pipeline, Kalman tracker with 5-frame coasting | 0.067 | 0.062 |
| Same, with the true velocities | 0.054 | 0.050 |

![Pipeline scores](outputs/pipeline_scores.png)

The remaining 0.06 comes partly from velocity estimates: swapping in the true velocities removes about a fifth of it. The rest is position error and frame-level team-label errors. A running majority vote of each track's team labels helped on one clip and hurt on the other, so it is not used.

## Debugging notes

The first versions reported 128 identity switches per minute. Two causes, both fixed above:

1. **Scoring.** Re-matching tracks to the truth from scratch every frame swapped nearby players back and forth. The fix keeps last frame's correspondences while they stay valid, as CLEAR-MOT does.
2. **Tracker.** Two tracks were alternating on one player. Tentative tracks now die on their first miss, confirmed tracks get first pick of the detections, and duplicates are suppressed.

## Limitations

- Simulated detections: no occlusions, motion blur or crowded boxes, which make real detectors miss players in clusters exactly where pitch control matters most.
- The ball position is taken from the truth, and the camera intrinsics are fixed (no zoom).
- Settings were tuned on the first clip; one hold-out clip from the same match is a weak test.

## Next step

Replace the simulated detections with a real detector (for example RF-DETR or YOLO from [roboflow/sports](https://github.com/roboflow/sports)) on footage with clear usage rights. Calibration, tracking and evaluation stay as they are.

## Run it

```bash
python 03-tracking/velocity_study.py           # once: Metrica data and true velocities
python 04-broadcast-tracking/run.py            # first clip, figures
python 04-broadcast-tracking/run.py --holdout  # second clip, numbers only
```

Data: Metrica Sports sample data.
