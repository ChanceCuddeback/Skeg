"""What the feet of a robot say about the ground, for `Feel` in `skeg-body`.

`Feel` adds up foot by foot how sure each of them is. This does it the other way round: it writes down how far off all heights may be, and which of them are off together, and solves that at once
(generalized least squares, or kriging). Both have to find the same plane.

    pip install numpy
    python py/feel_reference.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers

rng = np.random.default_rng(11)
# Which points are on the same foot: a flat one with 4 corners, one with 3, and the tips of two legs.
FEET = [range(0, 4), range(4, 7), range(7, 8), range(8, 9)]


def ground(points, place, noise, steep, bends):
    """The plane at a place: how high it is, how steep along x and y, and how far off its height may be."""
    n = len(points)
    off = np.eye(n) * noise**2
    for foot in FEET:
        foot = list(foot)
        middle = points[foot, :2].mean(axis=0)
        way = middle - place
        far = np.linalg.norm(way)
        # The slope is a random walk from one to the other, and the height its integral. Seen from the foot, so the way goes back.
        change = np.zeros((3, 3))
        change[0, 0] = far**3 / 3
        change[0, 1:] = change[1:, 0] = far * way / 2
        change[1:, 1:] = np.eye(2) * far
        rows = np.c_[np.ones(len(foot)), points[foot, :2] - middle]
        off[np.ix_(foot, foot)] += rows @ change @ rows.T * bends**2
    rows = np.c_[np.ones(n), points[:, :2] - place]
    # Usual slopes are like two more measurements of 0.
    rows = np.vstack([rows, [[0, 1, 0], [0, 0, 1]]])
    off = np.block([[off, np.zeros((n, 2))], [np.zeros((2, n)), np.eye(2) * steep**2]])
    heights = np.r_[points[:, 2], 0, 0]
    weights = np.linalg.inv(off)
    unsure = np.linalg.inv(rows.T @ weights @ rows)
    return np.r_[unsure @ rows.T @ weights @ heights, np.sqrt(unsure[0, 0])]


answers = Answers("feel", __file__, crate="skeg-body")
kept = {}
for case in range(40):
    slope = rng.uniform(-0.3, 0.3, size=2)
    middles = rng.uniform(-0.3, 0.3, size=(4, 2))
    away = np.concatenate([middles[i] + rng.uniform(-0.1, 0.1, size=(len(foot), 2)) for i, foot in enumerate(FEET)])
    points = np.c_[away, away @ slope + rng.uniform(-0.5, 0.5) + rng.normal(size=9) * 0.01]
    noise, steep, bends = rng.uniform(0.001, 0.01), rng.uniform(0.05, 0.3), rng.uniform(0.02, 0.3)
    place = rng.uniform(-0.5, 0.5, size=2)
    row = dict(points=points, guess=[noise, steep, bends], place=place, ground=ground(points, place, noise, steep, bends))
    for name, value in row.items():
        kept.setdefault(name, []).append(np.ravel(value))
answers.update({f"plane.{name}": np.array(value) for name, value in kept.items()})
answers.save()
