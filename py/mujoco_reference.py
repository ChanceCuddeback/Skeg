"""What MuJoCo says about the free robots that `body_reference.py` made up, for `skeg-body`.

It is a second opinion: MuJoCo shares no code with Drake or with us. Here, two forces push at points of the robot, as the ground does.

And which accelerations come closest to what somebody wants, if a robot stands on up to four feet? MuJoCo gives the numbers of the usual quadratic
program, with accelerations, torques and pushes as unknowns, and Clarabel solves it.
Run `body_reference.py` first if its robots have changed.
"""
import sys
from pathlib import Path

import clarabel
import mujoco
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers
from mujoco_robot import Robot

CASES = 25
POINT = np.array([0.1, -0.05, 0.2])
rng = np.random.default_rng(11)

robots = {}
for line in (Path(__file__).parent.parent / "crates/skeg-body/tests/reference/floating.txt").read_text().splitlines():
    if not line.startswith("#"):
        name, values = line.split(" = ")
        robots[name] = np.array(values.split(), dtype=float).reshape(CASES, -1)

pushed = Answers("pushed", __file__, crate="skeg-body")
for n in (1, 3, 12):
    kept = {}
    for case in range(CASES):
        get = lambda name: robots[f"{n}.{name}"][case]
        robot = Robot(get("links"), get("base"), get("gravity"))
        model, data = robot.model, robot.data
        robot.put(get("place"), get("turn"), get("q"), get("v"))
        torques, on_base, on_last = rng.uniform(-5, 5, size=n), rng.uniform(-50, 50, size=3), rng.uniform(-50, 50, size=3)
        data.qfrc_applied[robot.order[6:]] = torques
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        last = robot.body(n - 1)
        for link, force in ((robot.body(-1), on_base), (last, on_last)):
            at = data.xpos[link] + data.xmat[link].reshape(3, 3) @ POINT
            mujoco.mj_applyFT(model, data, force, np.zeros(3), at, link, data.qfrc_applied)
        mujoco.mj_forward(model, data)
        # How the point speeds up: its Jacobian times the accelerations, and how the Jacobian changes.
        jacobian, change = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jacobian, None, at, last)
        mujoco.mj_jacDot(model, data, change, None, at, last)
        speeding = jacobian @ data.qacc + change @ data.qvel
        for name, value in dict(torques=torques, on_base=on_base, on_last=on_last, a=data.qacc[robot.order], speeding=speeding).items():
            kept.setdefault(name, []).append(np.ravel(value))
    pushed.update({f"{n}.{name}": np.array(value) for name, value in kept.items()})
pushed.save()


def cone(up, friction):
    """Four edges, in the same directions as in `whole_body.rs`, because that matters a bit."""
    ahead = np.cross(up, np.eye(3)[np.argmin(np.abs(up))])
    ahead *= friction / np.linalg.norm(ahead)
    aside = np.cross(up, ahead)
    return np.array([up + ahead, up + aside, up - ahead, up - aside]).T


def closest(cost, demand, equal, right, rows, limits, scale, soft):
    """min |cost x - demand|^2 with equal x = right and rows x <= limits. `scale` says how large each number usually is.
    The last `soft[0]` limits may give way, and each bit of that costs `2 soft[1]`."""
    cost, equal, rows = cost * scale, equal * scale, rows * scale
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-9
    settings.tol_ktratio = 1e-9
    # What is left of each demand is an unknown, too. Squaring the cost would lose half of the digits.
    k, n = cost.shape
    (more, price), hard = soft, len(rows) - soft[0]
    given = np.vstack([np.zeros((hard, more)), -np.eye(more)])
    all_rows = np.block([[cost, -np.eye(k), np.zeros((k, more))], [equal, np.zeros((len(equal), k + more))],
                         [rows, np.zeros((len(rows), k)), given], [np.zeros((more, n + k)), -np.eye(more)]])
    solution = clarabel.DefaultSolver(
        sparse.diags(np.r_[np.zeros(n), np.ones(k), np.zeros(more)]).tocsc(), np.r_[np.zeros(n + k), np.full(more, price)], sparse.csc_matrix(all_rows),
        np.r_[demand, right, limits, np.zeros(more)],
        [clarabel.ZeroConeT(k + len(right)), clarabel.NonnegativeConeT(len(limits) + more)], settings).solve()
    assert str(solution.status) == "Solved", solution.status
    return np.array(solution.x)[:n] * scale


FEET, WEIGHTS = 4, dict(moving=np.array([1.0, 0.8, 3.0]), turning=0.5, joints=0.1, feet=5.0)
# As in `whole_body.rs`.
TINY, HOLD = 0.05, 50.0
balance = Answers("balance", __file__, crate="skeg-body")
for n in (3, 12):
    kept = {}
    for case in range(CASES):
        get = lambda name: robots[f"{n}.{name}"][case]
        robot = Robot(get("links"), get("base"), get("gravity"))
        model, data, order = robot.model, robot.data, robot.order
        robot.put(get("place"), get("turn"), get("q"), get("v") * 0.3)
        mujoco.mj_forward(model, data)
        size = 6 + n
        mass = np.zeros((size, size))
        mujoco.mj_fullM(model, data, mass)
        mass, rest = mass[np.ix_(order, order)], data.qfrc_bias[order]
        links, at = rng.integers(-1, n, size=FEET), rng.normal(size=(FEET, 3)) * 0.2
        ups = rng.normal(size=(FEET, 3)) + [0, 0, 3]
        ups /= np.linalg.norm(ups, axis=1, keepdims=True)
        friction, strongest = rng.uniform(0.3, 1.2, size=FEET), rng.uniform(20, 200, size=FEET)
        motors, stands = rng.uniform(5, 50, size=n), rng.random(size=FEET) < 0.8
        wanted, swings = rng.uniform(-3, 3, size=size), rng.uniform(-5, 5, size=(FEET, 3))
        # Unknown: accelerations, torques, and four pushes for each foot.
        unknown = size + n + 4 * FEET
        laws, tasks, demands = np.zeros((size, unknown)), [], []
        laws[:, :size], laws[6:, size:size + n] = mass, -np.eye(n)
        for f in range(FEET):
            link = robot.body(links[f])
            point = data.xpos[link] + data.xmat[link].reshape(3, 3) @ at[f]
            jacobian, change = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jacobian, None, point, link)
            mujoco.mj_jacDot(model, data, change, None, point, link)
            first = size + n + 4 * f
            laws[:, first:first + 4] = -jacobian[:, order].T @ cone(ups[f], friction[f])
            tasks.append(WEIGHTS["feet"] * np.pad(jacobian[:, order], ((0, 0), (0, unknown - size))))
            demands.append(WEIGHTS["feet"] * ((-HOLD * jacobian @ data.qvel if stands[f] else swings[f]) - change @ data.qvel))
        # Among pushes that do the same, the smallest.
        for f in range(FEET):
            first = size + n + 4 * f
            tasks.append(np.zeros((3, unknown)))
            tasks[-1][:, first:first + 4] = TINY * WEIGHTS["moving"].max() / mass[0, 0] * cone(ups[f], friction[f])
            demands.append(np.zeros(3))
        weights = np.r_[WEIGHTS["moving"], np.repeat(WEIGHTS["turning"], 3), np.full(n, WEIGHTS["joints"])]
        own, target = np.eye(size), wanted.copy()
        if case % 2 == 1:
            # It is about the center of mass. What pushes the whole robot is its mass times how that speeds up.
            own[:3], target[:3] = mass[:3] / mass[0, 0], wanted[:3] - rest[:3] / mass[0, 0] - get("gravity")
        tasks.append(np.pad(weights[:, None] * own, ((0, 0), (0, unknown - size))))
        demands.append(weights * target)
        # Each edge of the cone has a part of 1 against the ground.
        most = np.where(stands, strongest, 0)
        rows = np.vstack([np.eye(unknown)[size:size + n], -np.eye(unknown)[size:size + n], -np.eye(unknown)[size + n:],
                          np.pad(np.kron(np.eye(FEET), np.ones(4)), ((0, 0), (size + n, 0)))])
        limits = np.r_[motors, motors, np.zeros(4 * FEET), most]
        # Every joint has ends, and some are beyond them. A spring and a damper that end there say how fast it may speed up.
        q, speeds = get("q"), data.qvel[order[6:]]
        ends_low, ends_high = q - rng.uniform(-0.01, 0.3, size=n), q + rng.uniform(0.011, 0.3, size=n)
        rows = np.vstack([rows, np.eye(unknown)[6:size], -np.eye(unknown)[6:size]])
        limits = np.r_[limits, -100 * speeds + 2500 * (ends_high - q), 100 * speeds - 2500 * (ends_low - q)]
        # And two bounds in any direction, of the base and all joints.
        along = rng.normal(size=(2, size)) * 0.5
        least = along @ wanted + rng.uniform(-3, 5, size=2)
        rows = np.vstack([rows, np.pad(-along, ((0, 0), (0, unknown - size)))])
        limits = np.r_[limits, -least]
        x = closest(np.vstack(tasks), np.hstack(demands), laws, -rest, rows, limits,
                    np.r_[np.ones(size), np.full(n + 4 * FEET, mass[0, 0])], (2 * n + 2, WEIGHTS["feet"] ** 2))
        at_limit = (limits - rows @ x < 1e-6)[np.r_[np.full(2 * n, True), np.repeat(stands, 4), stands, np.full(2 * n + 2, True)]]
        for name, value in dict(link=links, at=at, up=ups, friction=friction, strongest=strongest, motors=motors, low=ends_low, high=ends_high, stands=stands, center=case % 2, wanted=wanted, swings=swings, along=along, least=least,
                                a=x[:size], pushes=np.array([cone(ups[f], friction[f]) @ x[size + n + 4 * f:][:4] for f in range(FEET)]), cost=np.sum((np.vstack(tasks) @ x - np.hstack(demands)) ** 2) + 2 * WEIGHTS["feet"] ** 2 * np.maximum(rows @ x - limits, 0)[-2 * n - 2:].sum(), at_limit=at_limit.sum()).items():
            kept.setdefault(name, []).append(np.ravel(np.asarray(value, dtype=float)))
    balance.update({f"{n}.{name}": np.array(value) for name, value in kept.items()})
    print(f"with {n} joints, up to {int(np.max(kept['at_limit']))} numbers are at a limit, {np.mean(kept['at_limit']):.1f} on average")
balance.save()
