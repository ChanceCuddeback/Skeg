"""A robot with four legs in MuJoCo, steered by `skeg-body`.

`cargo run --release -p ua-legs --bin in_mujoco` is the controller. It runs in `f32`, 500 times per second. MuJoCo simulates the robot with friction and round feet,
and somebody pushes it. The controller does not know that.

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_legs.py
    python py/mujoco_legs.py --table

Writes two runs to `examples/ua-legs/tests/reference`: it stands (`stand.txt`), and it walks (`trot.txt`). Tests and the examples `four_legs` and `trot` read them. With `--table`, it only
counts how many shoves it survives, which takes a few minutes.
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
    def __init__(self, friction, what="stand", alone=False):
        self.program = subprocess.Popen([ROOT / "target/release/in_mujoco", what, str(friction), "alone" if alone else "told"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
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


def simulate(believed, friction, what="stand", shoves=SHOVES, seconds=SECONDS, noise=0.0, load=0.0, rough=0.0, late=0, alone=False, seed=4):
    """Returns one row for each step: the time, what the controller saw, what it answered, and the real forces and places of the feet.

    The controller knows nothing of these: `noise` in what it sees (1 is like sensors that you can buy), a `load` in kg on its back, plates on the floor
    that are up to `rough` m high, and that it sees everything so many steps too `late`.
    If it is `alone`, nobody tells it where it is and how it moves. It only has a gyroscope and an accelerometer with noise and with constant errors, its joints, which are not
    calibrated perfectly, and its feet.
    """
    rng = np.random.default_rng(3)
    control = Controller(believed, what, alone)
    tip = {int(foot[0]): foot[1:] for foot in control.feet}

    def shapes(link):
        if link < 0:
            return '<site name="sensor" pos="0.02 0 0.03"/>' + carries()
        ball = f'friction="{friction} 0.005 0.0001"'
        return f'<geom name="foot{link}" type="sphere" size="{RADIUS}" pos="{" ".join(map(str, tip[link]))}" mass="0" {ball}/>' if link in tip else ""

    def carries():
        if load == 0:
            return ""
        # A body of its own, because the masses of shapes do not count if a body says its own.
        size = load * 0.004
        return f'<body name="load" pos="0 0 0.08"><inertial pos="0 0 0" mass="{load}" diaginertia="{size} {size} {size}"/></body>'

    ground = f'friction="{friction} 0.005 0.0001"'
    world = f'<geom name="floor" type="plane" size="5 5 1" {ground}/>'
    if rough > 0:
        for x, y in np.ndindex(36, 36):
            high = rng.uniform(0, rough) / 2
            place = np.array([x - 9.5, y - 13.5]) * 0.1
            if high > 1e-4 and np.abs(place).max() > 0.35:
                world += f'<geom type="box" size="0.05 0.05 {high}" pos="{place[0]} {place[1]} {high}" {ground}/>'
    robot = Robot(control.links, control.base, [0, 0, -9.81], extra=shapes, world=world, ends=control.ends.reshape(-1, 2), sensors='<gyro site="sensor"/><accelerometer site="sensor"/>',
                  options=f'timestep="{STEP}" cone="elliptic" impratio="10" integrator="implicitfast"')
    model, data = robot.model, robot.data
    robot.put(control.start[:3] + [0, 0, RADIUS], [1, 0, 0, 0], control.start[3:], np.zeros(18))
    feet = [model.geom(f"foot{int(foot[0])}").id for foot in control.feet]
    rows, touching, saw = [], np.zeros(4), []
    # Somebody holds it still until it starts.
    felt = [np.r_[0, 0, 0, 0, 0, 9.81]]
    own = np.random.default_rng(seed)
    offsets = np.r_[own.normal(size=3) * 0.01, own.normal(size=3) * 0.05], own.normal(size=12) * 0.005
    for k in range(int(seconds / STEP)):
        time = k * STEP
        if k % EVERY == 0:
            seen = np.r_[time, data.qpos[:7], data.qpos[robot.positions], data.qvel[robot.order]]
            off = np.r_[0, np.full(3, 0.002), np.full(4, 0.002), np.full(12, 0.002), np.full(3, 0.03), np.full(3, 0.02), np.full(12, 0.05)]
            sees, feels = seen + noise * off * rng.normal(size=38), np.mean(felt, axis=0)
            if alone:
                # In rad/s per √Hz, and in m/s² per √Hz.
                feels = feels + offsets[0] + np.repeat([5e-4, 3e-3], 3) * own.normal(size=6) / np.sqrt(EVERY * STEP)
                sees = np.r_[time, np.full(7, np.nan), seen[8:20] + offsets[1] + 0.001 * own.normal(size=12), np.full(6, np.nan), seen[26:] + 0.05 * own.normal(size=12)]
            saw.append(np.r_[sees, touching, feels])
            felt = []
            answer = control.ask(saw[max(len(saw) - 1 - late, 0)])
        data.qfrc_applied[robot.order[6:]] = answer[:12]
        data.xfrc_applied[robot.body(-1), :3] = sum(np.array(force) * (start <= time < start + length) for start, length, force in shoves)
        mujoco.mj_step(model, data)
        felt.append(data.sensordata.copy())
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
            rows.append(np.r_[seen, answer[:25], pushes.ravel(), places.ravel(), answer[25:]])
        if data.qpos[2] < 0.1:
            break
    control.program.stdin.close()
    return np.array(rows)


def slid(places):
    """How far any foot is from where it stood at first, in m."""
    return np.linalg.norm(places[:, :, :2] - places[0, :, :2], axis=2).max(axis=1)


# Somebody tries hard: real sensors, a delay, 2 kg that the controller does not know about, plates of up to 2 cm, and shoves.
HARD = dict(noise=1.0, late=1, load=2.0, rough=0.02)
# The same, but with nothing but sensors that a robot can have. They have their own noise.
ALONE = dict(HARD, noise=0, alone=True)
HARD_SHOVES = [(1.0, 0.1, (0, 150, 0)), (5.0, 0.1, (-150, 0, 0)), (9.5, 0.1, (110, -110, 0)), (12.0, 0.1, (150, 0, 0))]


def survives(job):
    what, moment, force, more = job
    run = simulate(0.3, 0.6, what, [(moment, 0.1, force)], moment + 2.5, **more)
    return run[-1, 0] > moment + 2.4 and run[-1, 3] > 0.27


def table():
    """How many shoves it survives: 15 each in five directions and at three moments, and 60 each in six directions while everything is hard."""
    from multiprocessing import Pool
    ways = [(1, 0), (-1, 0), (0, 1), (0, -1), (0.7071, 0.7071)]
    forces = range(60, 301, 30)
    with Pool() as pool:
        told, alone = {}, dict(alone=True)
        for name, what, moments, how in (("stands and may not step", "stand", (6.8, 6.9, 7.0), told), ("stands and may step", "trot", (1.0, 1.1, 1.2), told),
                                         ("trots", "trot", (4.0, 4.05, 4.1), told), ("stands and may step, alone", "trot", (1.0, 1.1, 1.2), alone),
                                         ("trots, alone", "trot", (4.0, 4.05, 4.1), alone)):
            jobs = [(what, moment, (force * x, force * y, 0), dict(how, seed=10 * i + j)) for force in forces for i, moment in enumerate(moments)
                    for j, (x, y) in enumerate(ways)]
            counts = np.array(pool.map(survives, jobs)).reshape(len(forces), -1).sum(axis=1)
            print(f"{name}: " + ", ".join(f"{force} N: {count}" for force, count in zip(forces, counts)))
        ways = [(np.cos(a), np.sin(a)) for a in 0.3 + np.arange(6) * np.pi / 3]
        for name, how in (("", HARD), (", alone", ALONE)):
            for force in (90, 120, 150, 180):
                jobs = [("trot", moment, (force * x, force * y, 0), dict(how, seed=10 * i + j)) for i, moment in enumerate(np.linspace(1, 11.5, 10))
                        for j, (x, y) in enumerate(ways)]
                print(f"trots, and everything is hard{name}: {force} N: {sum(pool.map(survives, jobs))} of {len(jobs)}")


def record(answers, name, run, parts):
    """Every 40 ms. The controller works in `f32`, so more digits would not mean anything."""
    for part in parts:
        columns = dict(time=(0, 1), seen=(1, 38), torques=(38, 50), wanted=(50, 62), pushes=(63, 75), feet=(75, 87), pose=(1, 8), moving=(20, 23), thinks=(87, 97))[part]
        answers[f"{name}.{part}"] = [float(f"{x:.7g}") for x in np.ravel(run[::20, slice(*columns)])]


if __name__ == "__main__":
    if "--table" in sys.argv:
        sys.exit(table())
    answers = Answers("stand", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/stand.txt"
    # It is 0.6. Somebody who is careful, somebody who believes the measurement almost, and somebody who does not care.
    for name, believed in (("careful", 0.3), ("bold", 0.5), ("careless", 5.0)):
        run = simulate(believed, 0.6)
        far = slid(run[:, 75:87].reshape(-1, 4, 3))
        print(f"{name}: {'stands' if run[-1, 0] > SECONDS - 0.01 else 'fell'} after {run[-1, 0]:.1f} s, and a foot slid by up to {1000 * far.max():.0f} mm")
        record(answers, name, run, ("time", "seen", "torques", "wanted", "pushes", "feet") if name == "careful" else ("time", "feet"))
    # A fall is chaotic, so with another version of MuJoCo, that part may differ.
    answers.save(tolerance=1e-3)

    answers = Answers("trot", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/trot.txt"
    run = simulate(0.3, 0.6, "trot", HARD_SHOVES, 13.5, **HARD)
    print(f"trot: {'fine' if run[-1, 0] > 13.4 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "hard", run, ("time", "pose", "feet", "pushes"))
    run = simulate(0.3, 0.6, "trot", HARD_SHOVES, 13.5, **ALONE)
    print(f"trot, alone: {'fine' if run[-1, 0] > 13.4 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "alone", run, ("time", "pose", "moving", "thinks"))
    answers.save(tolerance=1e-3)
