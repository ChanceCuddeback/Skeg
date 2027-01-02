"""Where the next three groups of feet should land, for `steps/situation.rs` in `skeg-body`, worked out in another way: `steps.txt` if every place is fine, and `pieces.txt` if each one has to land on a
piece of ground, and it may also choose when, and push with flat feet.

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

CASES, GROUPS, STEPS, PAIRS, EDGES = 60, 4, 3, 4, 5
# As in `situation.rs`.
LAST, SOLID, PULL, HASTE, TIPTOE = 10.0, 1000.0, 1e-3, 0.1, 0.2
rng = np.random.default_rng(5)


def turned(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def fall(center, speed, feet, rate, seconds):
    """An upside-down pendulum that these feet carry."""
    after = expm(np.array([[0, 1], [rate**2, 0]]) * seconds) @ np.array([center - feet, speed])
    return after[0] + feet, after[1]


def happens(steps, case, longer=0, push=np.zeros(2)):
    """What is wanted (should be 0), and what has limits, if the feet land there. The first step takes so much longer that an error grows by `longer` more, and the feet push that far off their middle."""
    c = case
    count, rate = c["count"], c["rate"]
    places, group = c["places"].copy(), c["group"]
    carry = lambda: np.average(np.delete(places[:count], group, axis=0), axis=0, weights=np.delete(c["sizes"][:count], group))
    center, speed = fall(c["center"], (c["rest"] - c["center"]) * rate, carry() + push, rate, c["left"] + np.log1p(longer / np.exp(rate * c["left"])) / rate)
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
        limits += [most - lands @ [np.cos(angle), np.sin(angle)] for on, angle, most in c["edges"][i] if on]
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


def sharper(x, square, pull, by_limits, limits, force, most):
    """Clarabel says which limits hold, and which ones give way. With that, the rest is a linear system, and its answer shows whether that was right."""
    holds, gives = (force > 1e-3) & (force < most - 1e-3), force >= most - 1e-3
    n = holds.sum()
    pull = pull + by_limits[gives].T @ most[gives]
    both = np.linalg.solve(np.block([[square, -by_limits[holds].T], [by_limits[holds], np.zeros((n, n))]]), np.r_[pull, -limits[holds]])
    better, force = both[:len(x)], both[len(x):]
    left = limits + by_limits @ better
    assert (force > 0).all() and (force < most[holds]).all() and (left[gives] < 1e-9).all() and (left[~holds & ~gives] > -1e-9).all() and np.abs(better - x).max() < 1e-2
    return better


def best(case):
    size = 2 * STEPS + 3
    at = lambda x: happens(x[:-3].reshape(STEPS, 2), case, x[-3], x[-2:])
    # All of it is a constant and a part of each unknown. Time is not quite like that, so what counts there is how it begins to change.
    fixed, small = at(np.zeros(size)), np.r_[np.ones(size - 3), 1e-5, 1, 1]
    units = [[(a - b) / (2 * h) for a, b in zip(at(x * h), at(-x * h))] for x, h in zip(np.eye(size), small)]
    (shape, end, limits), (by_shape, by_end, by_limits) = fixed, (np.array([unit[i] for unit in units]).T for i in range(3))
    pull = np.diag(np.r_[np.full(size - 3, PULL), HASTE, TIPTOE, TIPTOE])
    rows, demand = np.vstack([by_shape, LAST * by_end, pull]), -np.r_[shape, LAST * end, np.zeros(size)]
    # These limits always hold.
    grows = [np.exp(case["rate"] * time) - np.exp(case["rate"] * case["left"]) for time in case["time"]]
    own = np.zeros((3, size))
    own[0, -3], own[1:, -2:] = 1, turned(case["heading"]).T
    low, high = np.r_[grows[0], -case["ankle"]], np.r_[grows[1], case["ankle"]]
    # What it cannot choose is not in the problem.
    free = np.r_[np.full(size - 3, True), np.full(3, bool(case["ankle"].any()))]
    rows, by_limits, own, low, high = rows[:, free], by_limits[:, free], own[free[-3:]][:, free], low[free[-3:]], high[free[-3:]]
    size, n, m = int(free.sum()), len(limits), len(low)
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-11
    solution = clarabel.DefaultSolver(
        sparse.triu(sparse.block_diag([2 * rows.T @ rows, sparse.csc_matrix((n, n))])).tocsc(), np.r_[-2 * rows.T @ demand, np.full(n, 2 * SOLID)],
        sparse.csc_matrix(np.block([[-by_limits, -np.eye(n)], [np.zeros((n, size)), -np.eye(n)], [own, np.zeros((m, n))], [-own, np.zeros((m, n))]])), np.r_[limits, np.zeros(n), high, -low],
        [clarabel.NonnegativeConeT(2 * (n + m))], settings).solve()
    assert str(solution.status) in ["Solved", "AlmostSolved"], solution.status
    x, force = np.array(solution.x)[:size], np.array(solution.z)
    if m:
        x = sharper(x, 2 * rows.T @ rows, 2 * rows.T @ demand, np.vstack([by_limits, -own, own]), np.r_[limits, high, -low], np.r_[force[:n], force[2 * n:]], np.r_[np.full(n, 2 * SOLID), np.full(2 * m, np.inf)])
    limits, off = limits + by_limits @ x, rows @ x - demand
    x = np.r_[x, np.zeros(len(free) - size)]
    left = np.log(np.exp(case["rate"] * case["left"]) + x[-3]) / case["rate"]
    return dict(steps=x[:-3], off=np.linalg.norm(end + by_end @ x), left_then=left, cost=off @ off + 2 * SOLID * np.sum(np.maximum(-limits, 0))), limits


def some(number, chooses):
    """Some robot that has to step."""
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
    case.update(time=np.full(2, case["left"]), ankle=np.zeros(2), edges=np.zeros((STEPS, EDGES, 3)))
    if chooses:
        case.update(time=case["left"] * np.sort(rng.uniform(0.3, 1.8, size=2)), ankle=rng.uniform(0.01, 0.1, size=2))
        for i, edges in enumerate(case["edges"]):
            # Somewhere around where it would step.
            middle = center + turned(case["heading"]) @ homes[(case["group"] + i) % count] + rng.normal(size=2) * 0.1
            for edge in edges[:int(rng.integers(0, EDGES + 1))]:
                angle = rng.uniform(-np.pi, np.pi)
                edge[:] = 1, angle, middle @ [np.cos(angle), np.sin(angle)] + rng.uniform(0.01, 0.15)
    return case


for name, chooses in [("steps", False), ("pieces", True)]:
    answers, kept, held, beyond = Answers(name, __file__, crate="skeg-body"), {}, 0, 0
    for number in range(CASES):
        case = some(number, chooses)
        found, limits = best(case)
        held, beyond = held + np.sum(np.abs(limits) < 1e-6), beyond + np.sum(limits < -1e-6)
        if not chooses:
            for name in ["time", "ankle", "edges"]:
                case.pop(name)
            found = {name: found[name] for name in ["steps", "off"]}
        for name, value in dict(case, **found).items():
            kept.setdefault(name, []).append(np.ravel(value))
    print(f"{held} limits hold a step back, and {beyond} give way")
    answers.update({name: np.array(value) for name, value in kept.items()})
    answers.save()
