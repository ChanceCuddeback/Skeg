"""What MuJoCo says about the free robots that `body_reference.py` made up, for `skeg-body`.

It is a second opinion: MuJoCo shares no code with Drake or with us. Here, two forces push at points of the robot, as the ground does.
Run `body_reference.py` first if its robots have changed.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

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
