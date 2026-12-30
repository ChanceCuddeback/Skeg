"""The best plans for robots that stand, walk, run and get pushed, for `tests/foresight.rs` in `skeg-body`, worked out in another way.

Here, everything is in N, N m and kg m², a turn is a rotation matrix, JAX finds the slopes through the whole motion at once, and SciPy looks for the best inputs with L-BFGS-B. The Rust code goes step by step,
with each kg of the robot and with quaternions. So both share only the question: what counts how much, and what the limits are.

    pip install jax numpy scipy
    python py/foresight_reference.py [--check]
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers

jax.config.update("jax_enable_x64", True)
CASES, STEPS, SECONDS, SOLES, GRAVITY, FRICTION = 8, 12, 0.05, 2, 9.81, 0.5
# What counts how much, as `TASTES` in `foresight.rs`.
MOVING, RISING, HEIGHT, TURN, TURNING, FEET = 0.5, 1.0, 200.0, 4.0, 8.0, 2.0
LEAN, PUSH, SHIFT, SWING, HASTE, END = 0.1, 0.05, 0.05, 0.002, 2.0, 10.0
rng = np.random.default_rng(12)


def skew(x):
    return jnp.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])


def turned(way):
    """The turn about an axis by its length. (The formula of Rodrigues, with series that are also right at 0.)"""
    square = way @ way
    small = square < 1e-12
    size = jnp.sqrt(jnp.where(small, 1.0, square))
    a = jnp.where(small, 1 - square / 6, jnp.sin(size) / size)
    b = jnp.where(small, 0.5 - square / 24, (1 - jnp.cos(size)) / size**2)
    return jnp.eye(3) + a * skew(way) + b * skew(way) @ skew(way)


def missing(case, beat, state, last):
    """How bad a state is."""
    center, turn, moving, spin, soles = state
    look = beat["heading"]
    flat = jnp.array([[jnp.cos(look), -jnp.sin(look)], [jnp.sin(look), jnp.cos(look)]])
    upright = jax.scipy.linalg.block_diag(flat, jnp.eye(1))
    # The angle between two turns follows from the trace.
    half = jnp.sqrt(jnp.maximum(1 + jnp.trace(upright.T @ turn), 1e-9)) / 2
    away = soles - center[:2] - case["homes"] @ flat.T
    bad = MOVING * jnp.sum((moving[:2] - beat["moving"]) ** 2) + RISING * moving[2] ** 2 + HEIGHT * (center[2] - beat["height"]) ** 2
    bad += 8 * TURN * (1 - half) + TURNING * jnp.sum((spin / case["mass"]) ** 2) + FEET * jnp.sum(away**2)
    return bad * (END if last else 1.0)


def cost(inputs, case, looks=False):
    inputs = inputs.reshape(STEPS, 8 * SOLES + 1)
    mass, weight = case["mass"], case["mass"] * GRAVITY
    center, turn, moving, spin, soles = case["start"]
    total, tilts = 0.0, []
    for k in range(STEPS):
        beat, each, haste = {name: values[k] for name, values in case["beats"].items()}, inputs[k, :-1].reshape(SOLES, 8), inputs[k, -1]
        total += missing(case, beat, (center, turn, moving, spin, soles), False) + HASTE * haste**2
        total += jnp.sum(each**2 @ np.array([LEAN, LEAN, PUSH, SHIFT, SHIFT, SHIFT, SWING, SWING]))
        seconds = SECONDS * (1 + haste * beat["bends"])
        look = beat["heading"]
        ahead, left = jnp.array([jnp.cos(look), jnp.sin(look)]), jnp.array([-jnp.sin(look), jnp.cos(look)])
        force, moment = jnp.array([0, 0, -weight]), jnp.zeros(3)
        for sole in range(SOLES):
            u = each[sole]
            up = weight * beat["shares"][sole] * (1 + u[2])
            at = jnp.append(soles[sole] + ahead * u[3] * case["sole"][0] + left * u[4] * case["sole"][1], case["ground"])
            arm = at - center
            most = FRICTION / jnp.sqrt(2)
            push = jnp.append(most * jnp.tanh(arm[:2] / arm[2] / most + u[:2]), 1.0) * up
            force += push
            moment += jnp.cross(arm, push) + jnp.array([0, 0, u[5] * FRICTION * case["sole"][0] / 2 * up])
        center = center + moving * seconds + force / mass * seconds**2 / 2
        # On average over the step.
        between = spin + moment * seconds / 2
        about = turn @ case["inertia"] @ turn.T
        turn = turned(jnp.linalg.solve(about, between) * seconds) @ turn
        tilts.append(turn[2, 2])
        moving, spin = moving + force / mass * seconds, spin + moment * seconds
        soles = soles + each[:, 6:] * seconds * (1 - beat["stands"])[:, None]
    if looks:
        return min(tilts)
    return total + missing(case, {name: values[-1] for name, values in case["beats"].items()}, (center, turn, moving, spin, soles), True)


def situation(number):
    """A robot that stands (0 and 1), walks (2 to 5) or runs (6 and 7), and that something has pushed."""
    mass = rng.uniform(15, 80)
    height, wide = rng.uniform(0.5, 1.0), rng.uniform(0.08, 0.15)
    # Where its mass is, and how hard that is to turn. A robot is higher than it is wide.
    root = rng.uniform(-0.05, 0.05, (3, 3)) + np.diag([0.12, 0.14, 0.27])
    spread = root @ root.T
    homes = np.array([[0, wide], [0, -wide]])
    ground = rng.uniform(-0.2, 0.2)
    each = 4 if number < 6 else 3
    stands = np.ones((STEPS, SOLES))
    if number >= 2:
        for k in range(STEPS):
            stands[k, (k // each + 1) % 2] = 0
            # Both stand for a moment, or both fly.
            if k % each == each - 1:
                stands[k] = 0.5 if number < 6 else [0.25 * (s == (k // each) % 2) for s in range(2)]
    count = np.maximum(stands.sum(axis=1, keepdims=True), 1)
    shares = stands / count * (1.0 if number < 6 else 1.3)
    look, turning = rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5) * (number >= 2)
    heading = look + turning * SECONDS * np.arange(1, STEPS + 1)
    speed = rng.uniform(-0.3, 0.6, 2) * [1, 0.3] * (number >= 2)
    moving = np.stack([np.cos(heading) * speed[0] - np.sin(heading) * speed[1], np.sin(heading) * speed[0] + np.cos(heading) * speed[1]], axis=1)
    beats = dict(stands=stands, shares=shares, moving=moving, heading=heading, height=np.full(STEPS, ground + height), bends=np.full(STEPS, float(number >= 2)))
    way = rng.uniform(-0.1, 0.1, 3) + [0, 0, look]
    start = (np.array([0.1, -0.2, ground + height + rng.uniform(-0.03, 0.03)]), np.array(turned(way)), rng.uniform(-0.35, 0.35, 3) * [1, 1, 0.5] * (1 if number < 6 else 0.4), rng.uniform(-0.05, 0.05, 3) * mass, np.array([0.1, -0.2]) + homes + rng.uniform(-0.04, 0.04, (2, 2)))
    case = dict(mass=mass, inertia=(np.eye(3) * np.trace(spread) - spread) * mass, sole=np.array([rng.uniform(0.03, 0.1), rng.uniform(0.01, 0.04)]), homes=homes, ground=ground, beats=beats, start=start)
    robot = np.r_[mass, case["inertia"].ravel(), case["sole"], homes.ravel(), height, ground]
    return case, robot, np.r_[start[0], way, start[2], start[3] / mass, start[4].ravel()]


if __name__ == "__main__":
    answers = Answers("foresight", __file__, "skeg-body")
    rows = {name: [] for name in ("robots", "starts", "stands", "shares", "moving", "heading", "best", "inputs")}
    low, high = np.array([-3, -3, -1, -1, -1, -1, -4, -4.0]), np.array([3, 3, 1.5, 1, 1, 1, 4, 4.0])
    bounds = [*zip(np.tile(low, SOLES), np.tile(high, SOLES)), (-0.45, 0.3)] * STEPS
    both = jax.jit(jax.value_and_grad(cost))
    for number in range(CASES):
        case, robot, start = situation(number)
        x = np.zeros(STEPS * (8 * SOLES + 1))
        for _ in range(3):
            found = minimize(lambda x: tuple(map(np.asarray, both(x, case))), x, jac=True, bounds=bounds, method="L-BFGS-B", options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-9, maxcor=50))
            x = found.x
        print(number, found.fun, found.nit, np.abs(np.clip(x - found.jac, *np.array(bounds).T) - x).max(), file=sys.stderr)
        # From a matrix alone, nobody can tell a somersault from no turn at all. The Rust code can, so there must not be one.
        assert cost(x, case, True) > 0.5, "it falls over"
        beats = case["beats"]
        for name, values in dict(robots=robot, starts=start, best=found.fun, inputs=x, **{name: beats[name] for name in ("stands", "shares", "moving", "heading")}).items():
            rows[name].append(np.ravel(values))
    for name, values in rows.items():
        answers[name] = np.array(values)
    answers.save(1e-4)
