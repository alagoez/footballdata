"""Pinhole camera, ground-plane homography and a normalised DLT estimator (Hartley & Zisserman, ch. 4).

World frame: pitch x along the length (0-105 m), y across (0-68 m), z up. Image: pixels, u right, v down.
"""
import numpy as np

IMG_W, IMG_H = 1280, 720

# Pitch keypoints a broadcast calibration would detect: line intersections and spots (metres).
KEYPOINTS = np.array([
    (0, 0), (105, 0), (0, 68), (105, 68), (52.5, 0), (52.5, 68), (52.5, 34),
    (0, 13.84), (16.5, 13.84), (16.5, 54.16), (0, 54.16), (105, 13.84), (88.5, 13.84), (88.5, 54.16), (105, 54.16),
    (0, 24.84), (5.5, 24.84), (5.5, 43.16), (0, 43.16), (105, 24.84), (99.5, 24.84), (99.5, 43.16), (105, 43.16),
    (11, 34), (94, 34),
    (16.5, 34 - 7.31), (16.5, 34 + 7.31), (88.5, 34 - 7.31), (88.5, 34 + 7.31),       # penalty arc meets box line
] + [(52.5 + 9.15 * np.cos(a), 34 + 9.15 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)],
    dtype=float)                                                                    # centre circle (ellipse fit)


def look_at(cam, target, f):
    """3x4 projection matrix of a camera at `cam` (x, y, z) looking at `target`, focal length f in pixels."""
    fwd = np.asarray(target, float) - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])                 # rows: camera x (right), y (down), z (forward)
    K = np.array([[f, 0, IMG_W / 2], [0, f, IMG_H / 2], [0, 0, 1]])
    return K @ np.hstack([R, -R @ np.asarray(cam, float)[:, None]])


def ground_homography(P):
    """Homography pitch (x, y, 1) -> image for points on z = 0: columns 1, 2 and 4 of P."""
    H = P[:, [0, 1, 3]]
    return H / H[2, 2]


def apply_h(H, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3]


def in_front(H, pts):
    """True where a ground point projects in front of the camera (positive depth)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    return (np.c_[pts, np.ones(len(pts))] @ H.T)[:, 2] > 0


def visible(uv, front, margin=0):
    return front & (uv[:, 0] >= margin) & (uv[:, 0] < IMG_W - margin) & (uv[:, 1] >= margin) & (uv[:, 1] < IMG_H - margin)


def _normaliser(p):
    c = p.mean(0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(p - c, axis=1))
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def dlt(src, dst):
    """Homography mapping src -> dst from >= 4 point pairs, with Hartley normalisation."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    Ts, Td = _normaliser(src), _normaliser(dst)
    s = apply_h(Ts, src)
    d = apply_h(Td, dst)
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def well_spread(pts, min_spread_m=3.0):
    """True if >= 4 points are far from collinear: their RMS spread across the narrowest direction exceeds
    `min_spread_m`. Points along one line (the halfway line alone) cannot fix a homography."""
    pts = np.asarray(pts, float)
    if len(pts) < 4:
        return False
    sv = np.linalg.svd(pts - pts.mean(0), compute_uv=False)
    return sv[-1] / np.sqrt(len(pts)) > min_spread_m
