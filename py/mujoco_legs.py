"""A robot with four legs in MuJoCo, steered by `skeg-body`.

`cargo run --release -p ua-legs --bin in_mujoco` is the controller. It runs in `f32`, 500 times per second. MuJoCo simulates the robot with friction and round feet,
and somebody pushes it. The controller does not know that.

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_legs.py

Writes the run to `examples/ua-legs/tests/reference/stand.txt`, which a test and the example `four_legs` read.
"""
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers
from mujoco_robot import Robot

ROOT = Path(__file__).resolve().parent.parent
RADIUS = 0.02
SECONDS, EVERY, STEP = 10.5, 2, 0.001
# When, for how long, and with which force on the body (in N, in the axes of the room).
SHOVES = [(6.8, 0.1, (0, 50, 0)), (8.0, 0.1, (80, 0, 0)), (9.2, 0.1, (-40, -40, 40))]


class Controller:
    def __init__(self, friction, what="stand"):
        self.program = subprocess.Popen([ROOT / "target/release/in_mujoco", what, str(friction)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.links, self.base, self.feet, self.ends, self.start = (self.read(name) for name in ("links", "base", "feet", "ends", "start"))
        self.feet = self.feet.reshape(-1, 4)

    def read(self, name):
        first, *numbers = self.program.stdout.readline().split()
        assert first == name, first
        return np.array(numbers, dtype=float)

    def ask(self, numbers):
        self.program.stdin.write(" ".join(f"{x:.9g}" for x in numbers) + "\n")
        self.program.stdin.flush()
        return self.read("do")


def simulate(believed, friction, what="stand", shoves=SHOVES, seconds=SECONDS, noise=0.0, load=0.0, rough=0.0, late=0):
    """Returns one row for each step: the time, what the controller saw, what it answered, and the real forces and places of the feet.

    The controller knows nothing of these: `noise` in what it sees (1 is like sensors that you can buy), a `load` in kg on its back, plates on the floor
    that are up to `rough` m high, and that it sees everything so many steps too `late`.
    """
    rng = np.random.default_rng(3)
    control = Controller(believed, what)
    tip = {int(foot[0]): foot[1:] for foot in control.feet}

    def shapes(link):
        ball = f'friction="{friction} 0.005 0.0001"'
        if link < 0 and load > 0:
            # A body of its own, because the masses of shapes do not count if a body says its own.
            size = load * 0.004
            return f'<body name="load" pos="0 0 0.08"><inertial pos="0 0 0" mass="{load}" diaginertia="{size} {size} {size}"/></body>'
        return f'<geom name="foot{link}" type="sphere" size="{RADIUS}" pos="{" ".join(map(str, tip[link]))}" mass="0" {ball}/>' if link in tip else ""

    ground = f'friction="{friction} 0.005 0.0001"'
    world = f'<geom name="floor" type="plane" size="5 5 1" {ground}/>'
    if rough > 0:
        for x, y in np.ndindex(36, 36):
            high = rng.uniform(0, rough) / 2
            place = np.array([x - 9.5, y - 13.5]) * 0.1
            if high > 1e-4 and np.abs(place).max() > 0.35:
                world += f'<geom type="box" size="0.05 0.05 {high}" pos="{place[0]} {place[1]} {high}" {ground}/>'
    robot = Robot(control.links, control.base, [0, 0, -9.81], extra=shapes, world=world, ends=control.ends.reshape(-1, 2),
                  options=f'timestep="{STEP}" cone="elliptic" impratio="10" integrator="implicitfast"')
    model, data = robot.model, robot.data
    robot.put(control.start[:3] + [0, 0, RADIUS], [1, 0, 0, 0], control.start[3:], np.zeros(18))
    feet = [model.geom(f"foot{int(foot[0])}").id for foot in control.feet]
    rows, touching, saw = [], np.zeros(4), []
    for k in range(int(seconds / STEP)):
        time = k * STEP
        if k % EVERY == 0:
            seen = np.r_[time, data.qpos[:7], data.qpos[robot.positions], data.qvel[robot.order]]
            off = np.r_[0, np.full(3, 0.002), np.full(4, 0.002), np.full(12, 0.002), np.full(3, 0.03), np.full(3, 0.02), np.full(12, 0.05)]
            saw.append(np.r_[seen + noise * off * rng.normal(size=38), touching])
            answer = control.ask(saw[max(len(saw) - 1 - late, 0)])
        data.qfrc_applied[robot.order[6:]] = answer[:12]
        data.xfrc_applied[robot.body(-1), :3] = sum(np.array(force) * (start <= time < start + length) for start, length, force in shoves)
        mujoco.mj_step(model, data)
        if k % EVERY == 0:
            pushes, speeds = np.zeros((4, 3)), np.zeros(4)
            for i in range(data.ncon):
                contact, force = data.contact[i], np.zeros(6)
                mujoco.mj_contactForce(model, data, i, force)
                for f, geom in enumerate(feet):
                    if geom in contact.geom:
                        pushes[f] += contact.frame.reshape(3, 3).T @ force[:3] * (1 if contact.geom[1] == geom else -1)
            places = np.array([data.geom_xpos[geom].copy() for geom in feet])
            touching = pushes[:, 2] > 1.0
            rows.append(np.r_[seen, answer, pushes.ravel(), places.ravel()])
        if data.qpos[2] < 0.1:
            break
    control.program.stdin.close()
    return np.array(rows)


def slid(places):
    """How far any foot is from where it stood at first, in m."""
    return np.linalg.norm(places[:, :, :2] - places[0, :, :2], axis=2).max(axis=1)


if __name__ == "__main__":
    answers = Answers("stand", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/stand.txt"
    # It is 0.6. Somebody who is careful, somebody who believes the measurement almost, and somebody who does not care.
    for name, believed in (("careful", 0.3), ("bold", 0.5), ("careless", 5.0)):
        run = simulate(believed, 0.6)
        parts = dict(time=run[:, :1], seen=run[:, 1:38], torques=run[:, 38:50], wanted=run[:, 50:62], pushes=run[:, 63:75], feet=run[:, 75:87])
        far = slid(parts["feet"].reshape(-1, 4, 3))
        print(f"{name}: {'stands' if parts['time'][-1] > SECONDS - 0.01 else 'fell'} after {parts['time'][-1, 0]:.1f} s, and a foot slid by up to {1000 * far.max():.0f} mm")
        for part, values in parts.items():
            if name == "careful" or part in ("time", "seen", "feet"):
                # The controller works in `f32`, so more digits would not mean anything.
                answers[f"{name}.{part}"] = [float(f"{x:.7g}") for x in np.ravel(values[::20])]
    # A fall is chaotic, so with another version of MuJoCo, that part may differ.
    answers.save(tolerance=1e-3)
