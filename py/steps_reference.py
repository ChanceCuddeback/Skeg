"""Where the next three groups of feet should land, for `plan.rs` in `skeg-body`, worked out in another way.

Here, SciPy moves the pendulum with a matrix exponential, all later steps are added up one after the other instead of by a formula, and Clarabel solves the quadratic program. So this shares only
the question with the Rust code: what counts how much, and what the limits are.

    pip install clarabel numpy scipy
    python py/steps_reference.py [--check]
"""
import sys
from pathlib import Path

import clarabel
import numpy as np
from scipy import sparse
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers

CASES, GROUPS, STEPS, PAIRS = 60, 4, 3, 4
# As in `plan.rs`.
LAST, SOLID, PULL = 10.0, 1000.0, 1e-3
rng = np.random.default_rng(5)


def turned(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def fall(center, speed, feet, rate, seconds):
    """An upside-down pendulum that these feet carry."""
    after = expm(np.array([[0, 1], [rate**2, 0]]) * seconds) @ np.array([center - feet, speed])
    return after[0] + feet, after[1]


def happens(steps, case):
    """What is wanted (should be 0), and what has limits, if the feet land there."""
    c = case
    count, rate = c["count"], c["rate"]
    places, group = c["places"].copy(), c["group"]
    carry = lambda: np.average(np.delete(places[:count], group, axis=0), axis=0, weights=np.delete(c["sizes"][:count], group))
    center, speed = fall(c["center"], (c["rest"] - c["center"]) * rate, carry(), rate, c["left"])
    wanted, limits = [], []
    for i, lands in enumerate(steps):
        turn = turned(c["heading"] + i * c["turning"] * c["seconds"])
        others = [other for other in range(count) if other != group]
        usual = [c["homes"][group] - c["homes"][other] + c["moving"] * c["seconds"] * ((group - other) % count) for other in others]
        wanted.append(lands - carry() - turn @ np.average(usual, axis=0, weights=c["sizes"][others]))
        far = turn.T @ (lands - center) - c["homes"][group]
        x, y = far / c["reach"]
        limits += [1 - x, 1 + x, 1 - y, 1 + y, *(1 - np.array([x + y, x - y, -x - y, -x + y]) / np.sqrt(2))]
        for on, other, angle, least in c["pairs"][group]:
            if on:
                limits.append((lands - places[int(other)]) @ turn @ [np.cos(angle), np.sin(angle)] - least)
        places[group], group = lands, (group + 1) % count
        if i + 1 < STEPS:
            center, speed = fall(center, speed, carry(), rate, c["seconds"])
    # What comes much later hardly matters any more.
    grows, share, ends = np.exp(rate * c["seconds"]), 1.0, 0
    goes = turn @ c["moving"] * c["seconds"] * count
    for _ in range(150):
        ends, share = ends + share * (1 - 1 / grows) * carry(), share / grows
        places[group], group = places[group] + goes, (group + 1) % count
    return np.concatenate(wanted), center + speed / rate - ends, np.array(limits)


def best(case):
    size = 2 * STEPS
    at = lambda x: happens(x.reshape(STEPS, 2), case)
    # All of it is a constant and a part of each unknown.
    fixed, units = at(np.zeros(size)), [at(x) for x in np.eye(size)]
    (shape, end, limits), (by_shape, by_end, by_limits) = fixed, (np.array([unit[i] - fixed[i] for unit in units]).T for i in range(3))
    rows, demand = np.vstack([by_shape, LAST * by_end, PULL * np.eye(size)]), -np.r_[shape, LAST * end, np.zeros(size)]
    n = len(limits)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-11
    solution = clarabel.DefaultSolver(
        sparse.triu(sparse.block_diag([2 * rows.T @ rows, sparse.csc_matrix((n, n))])).tocsc(), np.r_[-2 * rows.T @ demand, np.full(n, 2 * SOLID)],
        sparse.csc_matrix(np.block([[-by_limits, -np.eye(n)], [np.zeros((n, size)), -np.eye(n)]])), np.r_[limits, np.zeros(n)],
        [clarabel.NonnegativeConeT(2 * n)], settings).solve()
    assert str(solution.status) == "Solved", solution.status
    x = np.array(solution.x)[:size]
    shape, end, limits = at(x)
    return x, np.linalg.norm(end), np.linalg.norm(np.r_[shape, LAST * end]), limits


answers, kept, held, beyond = Answers("steps", __file__, crate="skeg-body"), {}, 0, 0
for number in range(CASES):
    count = int(rng.integers(2, GROUPS + 1))
    homes = rng.uniform(-0.2, 0.2, size=(GROUPS, 2))
    center = rng.normal(size=2)
    # Some are close to what they should do, and some are far from it.
    trouble = [0.02, 0.1, 0.3][number % 3]
    pairs = np.zeros((GROUPS, PAIRS, 4))
    for group in range(count):
        for pair in range(int(rng.integers(0, PAIRS + 1))):
            other = (group + int(rng.integers(1, count))) % count
            way = homes[group] - homes[other]
            pairs[group, pair] = 1, other, np.arctan2(way[1], way[0]) + rng.normal() * 0.5, np.linalg.norm(way) * rng.uniform(-0.5, 0.7)
    seconds = rng.uniform(0.15, 0.4)
    case = dict(
        center=center, rest=center + rng.normal(size=2) * trouble, rate=rng.uniform(3, 6), group=int(rng.integers(count)), left=rng.uniform(0, 1) * seconds, seconds=seconds, count=count,
        sizes=rng.integers(1, 5, size=GROUPS), homes=homes, places=center + homes + rng.normal(size=homes.shape) * trouble / 2, heading=rng.uniform(-3, 3), turning=rng.uniform(-1, 1),
        moving=rng.normal(size=2) * 0.3, reach=rng.uniform(0.1, 0.4, size=2), pairs=pairs)
    x, off, effort, limits = best(case)
    held, beyond = held + np.sum(np.abs(limits) < 1e-6), beyond + np.sum(limits < -1e-6)
    for name, value in dict(case, steps=x, off=off, effort=effort).items():
        kept.setdefault(name, []).append(np.ravel(value))
print(f"{held} limits hold a step back, and {beyond} give way")
answers.update({name: np.array(value) for name, value in kept.items()})
answers.save()
