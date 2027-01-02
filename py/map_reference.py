"""What `HeightMap` of `skeg-body` should find, worked out in other ways with numpy and scipy.

    python py/map_reference.py
    python py/map_reference.py --check

- One cell sees a height many times and gets less sure in between. Here, that is one large problem of least squares with all readings at once, and not a filter.
- A foot stands on one of some cells that somebody saw at different times. Here, all of them are one normal distribution.
- Patches of ground with a slope, with noise, some with a step, and with cells that nobody saw. Here, scipy finds the plane, and all places are tried one by one.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers

CASES, READINGS = 24, 8
# As in the tests: the width of a cell, the circle of a foot, how rough and how steep, and how fast it gets less sure.
CELL, FOOT, ROUGH, STEEP, WANDER, SIDE = 0.04, 0.1, 0.02, 0.3, 0.01, 16
# How many cells a foot corrects, and how sharp the eyes are then. (The map takes the noise of the eyes for drift too. That makes no difference if they are sharp.)
CELLS, SHARP = 6, 1e-6
rng = np.random.default_rng(11)


def fusion(answers):
    """The height is a random walk: `h[i] = h[0] + walk[i]`, and nobody knows `h[0]`. Each reading is `h[i] + noise`."""
    kept = {name: [] for name in ("seen", "noises", "waits", "height", "sigma")}
    for _ in range(CASES):
        noises, waits = rng.uniform(0.005, 0.03, READINGS), rng.uniform(0, 2, READINGS)
        when = np.cumsum(waits) - waits[0]
        walk = WANDER**2 * np.minimum.outer(when, when)
        seen = 0.3 + np.linalg.cholesky(walk + 1e-12 * np.eye(READINGS)) @ rng.normal(size=READINGS) + 0.6 * noises * rng.normal(size=READINGS)
        # The unknowns are h[0] and all steps of the walk. What one knows about each step before is one more equation.
        readings = np.tril(np.ones((READINGS, READINGS)))
        rows = np.vstack([readings, np.eye(READINGS)[1:]]) / np.r_[noises, WANDER * np.sqrt(waits[1:])][:, None]
        wanted = np.r_[seen / noises, np.zeros(READINGS - 1)]
        last = readings[-1]
        for name, x in dict(seen=seen, noises=noises, waits=waits, height=last @ np.linalg.lstsq(rows, wanted, rcond=None)[0], sigma=np.sqrt(last @ np.linalg.inv(rows.T @ rows) @ last)).items():
            kept[name].append(x)
    answers |= {f"fusion.{name}": np.array(x) for name, x in kept.items()}


def feet(answers):
    """Somebody sees some cells at different times, and the robot drifts, up to a foot that stands on one of them. What is each cell most likely, now that all of them drifted along the same walk?"""
    kept = {name: [] for name in ("heights", "waits", "below", "felt", "after", "sigmas")}
    for case in range(CASES):
        heights, waits, below = rng.uniform(-0.1, 0.1, CELLS), rng.uniform(0.1, 1, CELLS), case % CELLS
        # How long ago somebody saw each, and what they have in common.
        ages = np.cumsum(waits[::-1])[::-1]
        spread = WANDER**2 * np.minimum.outer(ages, ages) + SHARP**2 * np.eye(CELLS)
        felt = heights[below] + 1.5 * np.sqrt(spread[below, below]) * rng.uniform(-1, 1)
        # The usual formula for a part of a normal distribution if one knows another.
        gain = spread[:, below] / (spread[below, below] + 0.005**2)
        after = np.array(heights + gain * (felt - heights[below]))
        sigmas = np.sqrt(np.diag(spread - np.outer(gain, spread[below])))
        for name, x in dict(heights=heights, waits=waits, below=below, felt=felt, after=after, sigmas=sigmas).items():
            kept[name].append(x)
    answers |= {f"feet.{name}": np.array(x) for name, x in kept.items()}


def patches(answers):
    middles = (np.arange(SIDE) - SIDE // 2 + 0.5) * CELL
    places = np.stack(np.meshgrid(middles, middles, indexing="ij"), axis=-1).reshape(-1, 2)
    kept = {name: [] for name in ("heights", "noises", "places", "found", "safe")}
    for case in range(CASES):
        # Some are about as steep or as rough as they may be.
        rise, noise = rng.uniform(-0.12, 0.12, 2), rng.uniform(0, 0.012)
        if case % 3 == 1:
            rise *= 0.31 / np.linalg.norm(rise)
        if case % 3 == 2:
            noise = 0.023
        heights = 0.1 + places @ rise + noise * rng.uniform(-1, 1, len(places))
        if case % 3 == 0:
            heights += 0.08 * (places[:, 0] + 0.3 * places[:, 1] > rng.uniform(-0.08, 0.08))
        noises = rng.uniform(0.004, 0.03, len(places))
        # 0 stands for a cell that nobody saw.
        noises[rng.uniform(size=len(places)) < (0.12 if case % 4 == 0 else 0.01)] = 0
        place = rng.uniform(-0.12, 0.12, 2)

        def plane(place):
            far = np.linalg.norm(places - place, axis=1)
            its = far <= FOOT
            known = its & (noises > 0)
            if known.sum() < 0.75 * its.sum():
                return None
            weights = 1 / np.sqrt(noises[known] ** 2 + ROUGH**2)
            off = lambda x: x[0] + (places[known] - place) @ x[1:] - heights[known]
            x = least_squares(lambda x: off(x) * weights, np.zeros(3), xtol=1e-15, ftol=1e-15, gtol=1e-15).x
            up = np.r_[-x[1:], 1] / np.linalg.norm(np.r_[x[1:], 1])
            # Each cell that the circle touches, about. All of them have to be known.
            touched = far <= FOOT + CELL / 2
            rest = x[0] + (places[touched] - place) @ x[1:] - heights[touched]
            return x[0], up, np.all(noises[touched] > 0) and np.abs(rest).max() <= ROUGH and np.arccos(up[2]) <= STEEP

        def is_good(place):
            found = plane(place)
            return found is not None and found[2]

        found = plane(place)
        others = [other for other in places if np.linalg.norm(other - place) <= 0.2 and is_good(other)]
        # Far away means that there is none.
        safe = place if is_good(place) else min(others, key=lambda other: np.linalg.norm(other - place), default=np.full(2, 99.0))
        kept["heights"].append(heights)
        kept["noises"].append(noises)
        kept["places"].append(place)
        kept["found"].append(np.zeros(4) if found is None else np.r_[found[0], found[1]])
        kept["safe"].append(safe)
        print(f"patch {case}: {'unknown' if found is None else 'good' if found[2] else 'bad'}, and the closest good place is {np.linalg.norm(safe - place):.3f} m away")
    answers |= {f"patch.{name}": np.array(x) for name, x in kept.items()}


if __name__ == "__main__":
    answers = Answers("map", __file__, crate="skeg-body")
    fusion(answers)
    feet(answers)
    patches(answers)
    answers.save()
