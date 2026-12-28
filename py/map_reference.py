"""What `HeightMap` of `skeg-body` should find, worked out in other ways with numpy and scipy.

    python py/map_reference.py
    python py/map_reference.py --check

- One cell sees a height many times, gets less sure in between, and then a foot stands on it. Here, that is one large problem of generalized least squares with all readings at once, and not a filter.
- Patches of ground with a slope, with noise, some with a step, and with cells that nobody saw. Here, scipy finds the plane, and all places are tried one by one.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers

CASES, READINGS = 24, 8
# As in the tests: the width of a cell, the circle of a foot, how rough and how steep, how fast it gets less sure, and how far off the eyes may be at the start.
CELL, FOOT, ROUGH, STEEP, WANDER, LIFT, SIDE = 0.04, 0.1, 0.02, 0.3, 0.01, 0.02, 16
rng = np.random.default_rng(11)


def fusion(answers):
    """The height is a random walk: `h[i] = h[0] + walk[i]`, and nobody knows `h[0]`. Each reading is `h[i] + noise`, and that of the foot is `h[-1] + lift + noise`."""
    kept = {name: [] for name in ("seen", "noises", "waits", "height", "sigma", "felt", "after", "lift")}
    for _ in range(CASES):
        noises, waits = rng.uniform(0.005, 0.03, READINGS), rng.uniform(0, 2, READINGS)
        when = np.cumsum(waits) - waits[0]
        walk = WANDER**2 * np.minimum.outer(when, when)
        seen = 0.3 + np.linalg.cholesky(walk + 1e-12 * np.eye(READINGS)) @ rng.normal(size=READINGS) + 0.6 * noises * rng.normal(size=READINGS)
        # The unknowns are h[0], all walks and the lift. What one knows about each before is one more equation.
        n = READINGS + 2
        steps = WANDER**2 * waits
        rows, wanted, variances = [], [], []
        for i in range(READINGS):
            rows.append(np.r_[1, np.arange(1, READINGS) <= i, 0, 0])
            wanted.append(seen[i])
            variances.append(noises[i] ** 2)
        for i in range(1, READINGS):
            rows.append(np.eye(n)[i])
            wanted.append(0)
            variances.append(steps[i])
        # The lift walks as well, all the time.
        rows.append(np.eye(n)[READINGS])
        wanted.append(0)
        variances.append(LIFT**2 + steps.sum())
        rows.append(np.eye(n)[READINGS + 1])
        wanted.append(0)
        variances.append(1)

        def solve(rows, wanted, variances):
            a, b = np.array(rows, dtype=float) / np.sqrt(variances)[:, None], np.array(wanted) / np.sqrt(variances)
            return np.linalg.lstsq(a, b, rcond=None)[0], np.linalg.inv(a.T @ a)

        ends = np.r_[np.ones(READINGS), 0, 0]
        best, spread = solve(rows, wanted, variances)
        height, sigma = ends @ best, np.sqrt(ends @ spread @ ends)
        felt = height + 0.02 * rng.normal()
        rows.append(ends + np.eye(n)[READINGS])
        wanted.append(felt)
        variances.append(0.005**2)
        best, _ = solve(rows, wanted, variances)
        for name, x in dict(seen=seen, noises=noises, waits=waits, height=height, sigma=sigma, felt=felt, after=ends @ best, lift=best[READINGS]).items():
            kept[name].append(x)
    answers |= {f"fusion.{name}": np.array(x) for name, x in kept.items()}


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
        noises[rng.uniform(size=len(places)) < 0.12] = 0
        place = rng.uniform(-0.12, 0.12, 2)

        def plane(place):
            its = np.linalg.norm(places - place, axis=1) <= FOOT
            known = its & (noises > 0)
            if known.sum() < 0.75 * its.sum():
                return None
            weights = 1 / np.sqrt(noises[known] ** 2 + ROUGH**2)
            off = lambda x: x[0] + (places[known] - place) @ x[1:] - heights[known]
            x = least_squares(lambda x: off(x) * weights, np.zeros(3), xtol=1e-15, ftol=1e-15, gtol=1e-15).x
            up = np.r_[-x[1:], 1] / np.linalg.norm(np.r_[x[1:], 1])
            return x[0], up, np.abs(off(x)).max() <= ROUGH and np.arccos(up[2]) <= STEEP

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
    patches(answers)
    answers.save()
