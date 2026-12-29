"""How large flat pieces of ground can be, for `steps/pieces.rs` in `skeg-body`: Drake's `Iris` looks for the largest ellipse without anything in the way, over many rounds.

    pip install drake numpy
    python py/pieces_reference.py [--check]
"""
import sys
from pathlib import Path

import numpy as np
from pydrake.geometry.optimization import HPolyhedron, Hyperrectangle, Iris, IrisOptions, VPolytope

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers

WIDE, CELL, WINDOW, ROUGH = 40, 0.04, 0.72, 0.02
rng = np.random.default_rng(3)


def ground(kind):
    """How high each cell is."""
    middle = (np.arange(WIDE) - WIDE / 2 + 0.5) * CELL
    x, y = np.meshgrid(middle, middle, indexing="ij")
    if kind == "stairs":
        angle, deep = rng.uniform(-np.pi, np.pi), rng.uniform(0.24, 0.4)
        return np.floor((x * np.cos(angle) + y * np.sin(angle) + rng.uniform(0, 1)) / deep) * 0.1
    height = np.zeros_like(x)
    for _ in range(8):
        # Boxes that stand on the floor.
        at, size, angle = rng.uniform(-0.7, 0.7, size=2), rng.uniform(0.1, 0.25, size=2), rng.uniform(-np.pi, np.pi)
        u, v = (x - at[0]) * np.cos(angle) + (y - at[1]) * np.sin(angle), (y - at[1]) * np.cos(angle) - (x - at[0]) * np.sin(angle)
        height = np.maximum(height, np.where((abs(u) < size[0]) & (abs(v) < size[1]), rng.uniform(0.05, 0.3), 0))
    return height


def area(region):
    corners = VPolytope(region).vertices()
    corners = corners[:, np.argsort(np.arctan2(*(corners - corners.mean(axis=1, keepdims=True))[::-1]))]
    return abs(np.sum(corners[0] * np.roll(corners[1], -1) - corners[1] * np.roll(corners[0], -1))) / 2


kept = dict(heights=[], seeds=[], areas=[])
for case in range(24):
    height = ground("stairs" if case % 2 else "boxes")
    middle = lambda i: (np.array(i) - WIDE / 2 + 0.5) * CELL
    # Somewhere with some room, not at the end of the window.
    while True:
        i, j = rng.integers(8, WIDE - 8, size=2)
        if np.ptp(height[i - 1:i + 2, j - 1:j + 2]) == 0:
            break
    off = [index for index in np.ndindex(WIDE, WIDE) if abs(height[index] - height[i, j]) > ROUGH and np.abs(middle(index)).max() < WINDOW]
    things = [Hyperrectangle(middle(index) - CELL / 2, middle(index) + CELL / 2) for index in off]
    options = IrisOptions()
    options.require_sample_point_is_contained = True
    region = Iris(things, middle((i, j)), HPolyhedron.MakeBox([-WINDOW] * 2, [WINDOW] * 2), options)
    for name, value in dict(heights=height, seeds=middle((i, j)), areas=area(region)).items():
        kept[name].append(np.ravel(value))
print("m\u00b2:", np.round(np.ravel(kept["areas"]), 2))
answers = Answers("regions", __file__, crate="skeg-body")
answers.update({name: np.concatenate(value) for name, value in kept.items()})
answers.save()
