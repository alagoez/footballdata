# 05 · Real video: detection and tracking scored against ground truth

**Question:** does the pipeline from project 04 hold up on real footage, and where does it break?

**Answer:** detection works once the frame is tiled. RF-DETR Medium finds **93.5%** of players in six overlapping tiles, against 56.7% in one pass, because most players are only 30–60 px tall in a 4K panorama. Tracking is the weak point. Even tuned, the tracker swaps identities **78 times a minute** on held-out footage; that is 20% fewer than the same tracker without a motion model, far from the 2.5–3.4× gap seen in simulation. Shirt colour and offline tracklet stitching bring it to **66** (−15%). Perfect team labels alone would only reach 69: most of the remaining switches are between teammates, which colour cannot separate.

## Data

[SoccerTrack v2](https://atomscott.github.io/SoccerTrack-v2/) (CC BY 4.0, videos and annotations; Scott et al., 2025), match 117093 ("M2", the benchmark's validation split). The material is a 4-minute clip: 4096 × 1080 px at 25 fps, 5,976 frames. Every frame has boxes and persistent IDs for all 22 players; referees and the ball are not labelled. The pitch is filmed by a fixed panoramic camera, so every player is always in view; the off-screen problem of project 04 does not apply here.

Not committed: the video and labels (download them from Hugging Face after accepting the dataset's terms). The calibration file `camera_intrinsics.npz` was not opened: it contains pickled Python objects, which can run code when loaded.

## 1. Detection: one pass vs tiles

[`detect.py`](detect.py) runs RF-DETR Medium (COCO "person", not fine-tuned; Apache 2.0 weights) on every frame in two ways:

- **Whole frame:** one pass; the model shrinks the 4096 px image to its input size.
- **Six tiles:** 1100 px wide, stride 768 px. Boxes cut by an inner tile edge are dropped, then class-agnostic NMS at IoU 0.5 removes duplicates.

[`evaluate_detection.py`](evaluate_detection.py) matches detections to the 131,472 ground-truth boxes, IoU ≥ 0.5.

| Score ≥ 0.3 | Whole frame | Six tiles |
|---|---|---|
| Players found (recall) | 56.7% | **93.5%** |
| Detections with no player, per frame | 6.2 | 15.7 |
| Time per frame on an RTX 4060 Laptop | ~0.05 s | ~0.26 s |

| Player height in the image | Share of boxes | Whole frame | Six tiles |
|---|---|---|---|
| under 30 px | 3% | 2% | 69% |
| 30–45 px | 45% | 29% | 90% |
| 45–60 px | 33% | 75% | 98% |
| 60 px and taller | 20% | 96–98% | 99–100% |

![Detection comparison](outputs/detection_comparison.png)

The extra detections are not duplicates of players: only 0.14 per frame overlap a player's box. They are referees, substitutes, staff and spectators, all of whom the panorama shows.

## 2. From pixels to the pitch

The video frames are fisheye-distorted, and the dataset's homography belongs to the undistorted image: after `cv2.fisheye.undistortPoints` with the `K`, `D` and `Knew` in `117093_camera_intrinsics.npz`, the 65 keypoints sit a median 2.8 px from the homography's projection. (An earlier version of this page called that a mismatch; I had applied the homography to the raw frame.) Here I worked in raw-frame pixels and fitted a **thin-plate spline** through the 65 labelled keypoints instead, mapping each foot point to metres. Its leave-one-out error is 1.85 m (median) and 5.4 m (90th percentile), but that test removes points on the pitch boundary and forces the spline to extrapolate, so it overstates the error inside the pitch. Detections and ground truth go through the same spline, so tracking is scored in the same frame either way. Checking the absolute accuracy needs the dataset's metre-level game-state annotations (2.7 GB per half), not downloaded yet.

A pitch mask (foot point within 1.5 m of the pitch and below the far touchline) cut detections from 36.3 to 28.6 per frame. Recall fell by only 0.5 points, from 89.4% to 88.9%; these recall figures use a 1.5 m pitch-distance match rather than IoU. About 9 non-player detections per frame remain on or next to the pitch: referees, assistants and people at the touchline.

## 3. Tracking

The tracker is the one from [project 04](../04-broadcast-tracking/): Kalman prediction, Hungarian assignment, matching cascade, duplicate suppression, 5-frame coasting. [`tune_tracker.py`](tune_tracker.py) picks its settings on the **first 2 minutes**, from 12 combinations of measurement noise, process noise and gate. [`track_and_score.py`](track_and_score.py) reports on the **last 2 minutes**, which were not used for tuning.

| Tracker, last 2 minutes | Players tracked within 2 m | Position error | Identity switches per minute |
|---|---|---|---|
| Kalman, settings from the simulation (gate 1.5 m) | 96.8% | 0.55 m | 212 |
| No motion model, gate 2.5 m | 96.3% | 0.51 m | 97 |
| **Kalman, tuned (gate 2.5 m, σ_meas 0.3 m, σ_acc 3 m/s²)** | **96.9%** | 0.56 m | **78** |

![Tracking scores](outputs/tracking_scores.png)

**What I got wrong on the way:**

- I first expected larger measurement noise to be the problem, since a single 0.9 m jump in a detection reads as a 20 m/s sprint to a filter that trusts it. The noise turned out to be modest: detections sit a median 0.27 m and a 90th-percentile 0.88 m from the true foot point. On the tuning half, raising the filter's measurement noise made switches worse.
- The setting that mattered was the gate. Widening it from 1.5 m to 2.5 m halved the switches. After a few missed detections, a player can reappear further away on real footage than in the simulation.

## 4. Shirt colour and tracklet stitching

Players are 15–30 px wide here, too small for a learned re-identification model or for reading shirt numbers. Shirt colour is still visible.

- [`shirt_colour.py`](shirt_colour.py) takes the torso of every box (20–50% of its height, middle 60% of its width), drops grass pixels, and keeps a coarse 3 × 4 × 4 Lab colour histogram. A median colour was not enough: it pulled white shirts in shadow towards blue, and 20–39% of the frames of each white-shirted player fell in the blue cluster.
- [`team_tracking.py`](team_tracking.py) trains a logistic regression on the ground-truth boxes of the **first second only** (25 frames). That stands for what an operator does once at kick-off: name the two teams and the keepers. Three classes: blue, white, goalkeepers. On the second half it is right for **94.8%** of the detections that sit on a player.
- The tracker adds `w_team` × P(different team) to the distance cost. The gate still uses distance alone, so colour can reorder nearby candidates but never pulls a track across the pitch. `w_team` = 2 m was chosen on the first half.

Splitting the switches showed two different failures. In about half of them, the track is lost and a new one is born (fragmentation); in the other half, two existing tracks swap players. Colour targets the swaps between teams. For fragmentation, an offline **stitching** step links the end of a lost track to the start of a later one: within 2 s, within reach at 7 m/s, with the same team cost. It needs the whole clip, so it is for analysis after the match, not for live use. Its settings were also chosen on the first half.

| Last 2 minutes | Switches per minute | of which to the other team | to a newly born track | Players within 2 m |
|---|---|---|---|---|
| Kalman, position only | 78 | 26 | 39 | 96.9% |
| + shirt colour | 75 | **18** | 44 | 96.8% |
| + perfect team labels (ceiling) | 69 | 16 | 43 | 97.1% |
| Stitching, position only | 70 | 29 | 23 | 96.9% |
| **+ shirt colour + stitching** | **66** | 24 | **23** | 96.8% |

![Team tracking](outputs/team_tracking.png)

**What this says:**

- Colour cut switches to the other team by 31%, from 26 to 18 a minute, close to the 16 that perfect team labels give. The classifier is not the bottleneck.
- Even perfect team labels leave 69 switches a minute. The rest are between teammates in the same shirt, so team colour cannot fix them, whatever the classifier.
- Stitching halved the fragmentation, from 39 to 23 a minute. It also made some wrong links across teams (18 → 24); the team cost in stitching is soft, and a hard rule for confident labels is an obvious next try.
- The first 2 minutes are much harder than the last 2 (about 145 switches a minute on the tuning half against 66–78 on the test half), so these numbers come from one clip and one match.

## What would help next

1. **Separate teammates:** the remaining switches are within a team. That needs either a higher-resolution view (to read shirt numbers) or a stronger motion model in crowds, for example one that keeps a player's direction through a collision.
2. **Fine-tune the detector** on the six training matches of SoccerTrack v2, with classes for players, goalkeepers and referees. That removes most non-player detections, and the score can stay on the benchmark's own split.
3. **Check the mapping** against the dataset's game-state annotations in metres, and score on a second match.

## Run it

```bash
# CV environment (PyTorch CUDA, rfdetr, opencv)
.venv-cv/Scripts/python 05-real-video/check_frame.py 0
.venv-cv/Scripts/python 05-real-video/detect.py          # ~15 minutes on an RTX 4060 Laptop
# analysis environment
python 05-real-video/evaluate_detection.py
python 05-real-video/tune_tracker.py
python 05-real-video/track_and_score.py
.venv-cv/Scripts/python 05-real-video/shirt_colour.py   # ~2 minutes
python 05-real-video/team_tracking.py                    # ~8 minutes
```

Data: SoccerTrack v2 (CC BY 4.0), Scott et al., 2025.
