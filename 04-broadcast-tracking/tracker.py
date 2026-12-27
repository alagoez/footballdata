"""Online multi-object tracker in pitch coordinates: predict, gate, Hungarian assignment, birth and death.

Track management follows common practice (DeepSORT, ByteTrack): a matching cascade where confirmed tracks are
matched first, tentative tracks that die on their first miss, and suppression of duplicate tracks on one player.

`motion="kalman"` predicts each track with a constant-velocity Kalman filter; `motion="none"` uses the last
position (the naive baseline). Both use the same assignment, gate and track management, so the comparison
isolates the motion model.

Optional appearance (05-real-video): pass `probs`, an (n, K) array of per-detection team probabilities, to `step`.
Each track keeps a running team estimate; the assignment cost becomes distance + `w_team` x the probability that
track and detection belong to different teams. The gate still applies to distance alone, so appearance can only
reorder candidates that are already close, never pull a track across the pitch.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


class Tracker:
    def __init__(self, fps=25.0, motion="kalman", gate_m=1.5, max_missed_s=1.0, sigma_meas=0.3, sigma_acc=3.0,
                 confirm=3, dup_m=0.5, coast=0, w_team=0.0, team_memory=0.1):
        self.dt, self.motion, self.gate = 1 / fps, motion, gate_m
        self.max_missed = int(max_missed_s * fps)
        self.confirm, self.dup_m = confirm, dup_m
        self.coast = coast          # also output confirmed tracks missed for up to this many frames (predicted)
        self.w_team, self.team_memory = w_team, team_memory   # metres per unit of P(different team); EMA rate
        dt = self.dt
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        q = sigma_acc ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        self.Q = np.zeros((4, 4))
        self.Q[np.ix_([0, 2], [0, 2])] = q
        self.Q[np.ix_([1, 3], [1, 3])] = q
        self.H = np.eye(2, 4)
        self.R = sigma_meas ** 2 * np.eye(2)
        self.tracks = []            # dicts: id, x (4,), P (4,4), missed, hits
        self.next_id = 1

    def step(self, dets, probs=None):
        """dets: (n, 2) pitch positions; probs: optional (n, K) team probabilities.
        Returns {track_id: (x, y, vx, vy, detection_index)} for confirmed
        tracks matched this frame, plus (with `coast`) briefly missed ones at their predicted state (index -1)."""
        dets = np.asarray(dets, float).reshape(-1, 2)
        use_team = probs is not None and self.w_team > 0 and len(dets)
        for t in self.tracks:
            if self.motion == "kalman":
                t["x"] = self.F @ t["x"]
                t["P"] = self.F @ t["P"] @ self.F.T + self.Q
        # Matching cascade: confirmed tracks get first pick of the detections, tentative ones the rest.
        matched_t, matched_d = set(), set()
        confirmed = [i for i, t in enumerate(self.tracks) if t["hits"] >= self.confirm]
        tentative = [i for i, t in enumerate(self.tracks) if t["hits"] < self.confirm]
        for group in (confirmed, tentative):
            free_d = [j for j in range(len(dets)) if j not in matched_d]
            if not group or not free_d:
                continue
            pred = np.array([self.tracks[i]["x"][:2] for i in group])
            cost = np.linalg.norm(pred[:, None] - dets[free_d][None], axis=2)
            outside = cost > self.gate
            if use_team:
                tp = np.array([self.tracks[i]["team"] for i in group])
                cost = cost + self.w_team * (1 - tp @ probs[free_d].T)
            cost[outside] = 1e6
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] < 1e6:
                    ti, dj = group[r], free_d[c]
                    matched_t.add(ti)
                    matched_d.add(dj)
                    self._update(self.tracks[ti], dets[dj])
                    if use_team:
                        tm = self.tracks[ti]
                        tm["team"] = (1 - self.team_memory) * tm["team"] + self.team_memory * probs[dj]
                    self.tracks[ti]["det"] = dj
        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t["missed"] += 1
        # Tentative tracks die on their first miss; confirmed ones coast for up to max_missed frames.
        self.tracks = [t for t in self.tracks
                       if t["missed"] <= (self.max_missed if t["hits"] >= self.confirm else 0)]
        # Duplicate suppression: two confirmed tracks on one player -> keep the older one.
        conf = [t for t in self.tracks if t["hits"] >= self.confirm]
        drop = set()
        for a in range(len(conf)):
            for b in range(a + 1, len(conf)):
                if np.linalg.norm(conf[a]["x"][:2] - conf[b]["x"][:2]) < self.dup_m:
                    drop.add(max(conf[a]["id"], conf[b]["id"]))
        self.tracks = [t for t in self.tracks if t["id"] not in drop]
        for j in range(len(dets)):
            if j not in matched_d:
                self.tracks.append(dict(id=self.next_id, x=np.r_[dets[j], 0, 0], P=np.diag([0.1, 0.1, 25, 25]),
                                        missed=0, hits=1, det=j,
                                        team=probs[j].copy() if use_team else None))
                self.next_id += 1
        return {t["id"]: (*t["x"], t["det"] if t["missed"] == 0 else -1) for t in self.tracks
                if t["hits"] >= self.confirm and t["missed"] <= self.coast}

    def _update(self, t, z):
        t["missed"], t["hits"] = 0, t["hits"] + 1
        if self.motion == "kalman":
            S = self.H @ t["P"] @ self.H.T + self.R
            K = t["P"] @ self.H.T @ np.linalg.inv(S)
            t["x"] = t["x"] + K @ (z - self.H @ t["x"])
            t["P"] = (np.eye(4) - K @ self.H) @ t["P"]
        else:
            t["x"] = np.r_[z, 0, 0]
