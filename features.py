"""Turning MediaPipe's 21 hand points into the numbers the model reads.

Used by train.py, live_test.py and export_web.py. docs/classifier.js does the
exact same maths in JavaScript, in the same order: if you change anything
here, change it there too and run the checks in web_check/.

Each hand becomes 63 + 30 = 93 numbers:
  - 63 normalized coordinates (x, y, z of each point), as before
  - 15 joint angles: how bent each finger is at each of its 3 joints
  - 10 distances between every pair of fingertips
  -  5 distances from each fingertip to the wrist
The angles and distances describe the hand's shape directly ("is the index
finger bent?"), and they don't change when the hand is turned.
"""
import numpy as np

FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
TIPS = [4, 8, 12, 16, 20]


def normalize(P, width, height):
    """P: (frames, 21, 3) in MediaPipe's 0-1 coordinates -> normalized copy.

    1. multiply by the frame size, so x and y use the same units
    2. move the wrist (point 0) to the origin
    3. divide by the wrist-to-middle-knuckle length (point 9), so hand size
       and distance from the camera don't matter
    """
    P = np.array(P, dtype=float).copy()
    width = np.broadcast_to(np.asarray(width, dtype=float), (len(P),))[:, None]
    height = np.broadcast_to(np.asarray(height, dtype=float), (len(P),))[:, None]
    P[:, :, 0] *= width
    P[:, :, 1] *= height
    P[:, :, 2] *= width                    # MediaPipe's z uses x's scale
    return rescale(P)


def rescale(P):
    """Wrist to the origin, then divide by the wrist-to-knuckle length."""
    P = P - P[:, 0:1, :]
    return P / np.linalg.norm(P[:, 9, :2], axis=1)[:, None, None]


def _angle(a, b, c):
    """Angle at point b (radians) between b->a and b->c. 3.14 = straight."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.arccos(np.clip(cos, -1, 1))


def shape_features(P):
    """P: normalized (frames, 21, 3) -> (frames, 30) angles and distances."""
    f = []
    for finger in FINGERS:                 # 15 joint angles
        chain = [0] + finger               # wrist, then the finger's 4 points
        for k in range(1, 4):
            f.append(_angle(P[:, chain[k - 1]], P[:, chain[k]], P[:, chain[k + 1]]))
    for i in range(5):                     # 10 fingertip-to-fingertip distances
        for j in range(i + 1, 5):
            f.append(np.linalg.norm(P[:, TIPS[i]] - P[:, TIPS[j]], axis=1))
    for t in TIPS:                         # 5 fingertip-to-wrist distances
        f.append(np.linalg.norm(P[:, t], axis=1))
    return np.stack(f, axis=1)


def features(P):
    """Normalized (frames, 21, 3) -> (frames, 93): coordinates + shape."""
    return np.hstack([P.reshape(len(P), -1), shape_features(P)])


def _rotation(angle_y, angle_x):
    """3D rotation matrices: turn around the vertical axis (y), then tilt (x)."""
    cy, sy, cx, sx = np.cos(angle_y), np.sin(angle_y), np.cos(angle_x), np.sin(angle_x)
    R = np.zeros((len(angle_y), 3, 3))
    # turn (around y)
    Ry = np.zeros_like(R)
    Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 1, 1], Ry[:, 2, 0], Ry[:, 2, 2] = cy, sy, 1, -sy, cy
    # tilt (around x)
    Rx = np.zeros_like(R)
    Rx[:, 0, 0], Rx[:, 1, 1], Rx[:, 1, 2], Rx[:, 2, 1], Rx[:, 2, 2] = 1, cx, -sx, sx, cx
    return Rx @ Ry


def augment(P, y, copies=4, turns=4, seed=0):
    """Make extra training examples: changed copies of each hand.

    `copies` small changes: rotated a little in the picture plane (about 10
    degrees), stretched a little (about 5%) and nudged by a little noise.
    These teach the model that small differences in angle and size don't
    change the mudra.

    `turns` turned hands: the 3D hand is spun around the vertical axis by any
    amount, up to turning it right around so the back of the hand faces the
    camera, and tilted a little (about 15 degrees). MediaPipe gives every
    point a depth (z), so this is a reasonable stand-in for recording the
    mudras from every side. It is what lets a turned-around Mushti still read
    as Mushti.

    Only ever used on training data.
    """
    rng = np.random.default_rng(seed)
    out, labels = [P], [y]
    for _ in range(copies):
        theta = rng.normal(0, np.deg2rad(10), len(P))
        c, s = np.cos(theta), np.sin(theta)
        R = np.zeros((len(P), 3, 3))
        R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1
        Q = np.einsum("nij,nkj->nki", R, P)                    # rotate
        Q = Q * rng.normal(1, 0.05, (len(P), 1, 3))            # stretch
        Q = Q + rng.normal(0, 0.02, P.shape)                   # jitter
        out.append(rescale(Q))
        labels.append(y)
    for _ in range(turns):
        R = _rotation(rng.uniform(-np.pi, np.pi, len(P)), rng.normal(0, np.deg2rad(15), len(P)))
        out.append(rescale(np.einsum("nij,nkj->nki", R, P)))
        labels.append(y)
    return np.concatenate(out), np.concatenate(labels)
