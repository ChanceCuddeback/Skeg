"""A robot with four legs and a humanoid in MuJoCo, steered by `skeg-body`.

`cargo run --release -p ua-legs --bin in_mujoco` is the controller. It runs in `f32`, 500 times per second. MuJoCo simulates the robot with friction and round feet,
and somebody pushes it. The controller does not know that. Arms and legs are solid: those of the humanoid have their published shapes (`g1_shapes.txt`, from `g1_links.py`).

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_legs.py
    python py/mujoco_legs.py --table

Writes runs to `examples/ua-legs/tests/reference`: it stands (`stand.txt`), it walks (`trot.txt`), and a humanoid does (`walk.txt`). Tests and the examples `four_legs`, `trot`, `alone` and
`humanoid` read them. With `--table`, it only
counts how many shoves it survives. For the robot with four legs, that takes a few minutes, and for the humanoid half an hour. `--table humanoid` counts only those.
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
SECONDS, EVERY, STEP = 10.5, 2, 0.001
# When, for how long, and with which force on the body (in N, in the axes of the room).
SHOVES = [(6.8, 0.1, (0, 50, 0)), (8.0, 0.1, (80, 0, 0)), (9.2, 0.1, (-40, -40, 40))]


class Controller:
    def __init__(self, friction, what="stand", alone=False, careless=False):
        self.program = subprocess.Popen([ROOT / "target/release/in_mujoco", what, str(friction), alone if isinstance(alone, str) else "alone" if alone else "told", "careless" if careless else "careful"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.links, self.base, self.feet, self.ends, self.start = (self.read(name) for name in ("links", "base", "feet", "ends", "start"))
        self.radius, self.sticky, *self.sensor = self.read("more")
        self.feet = self.feet.reshape(-1, 4)

    def read(self, name):
        first, *numbers = self.program.stdout.readline().split()
        assert first == name, first
        return np.array(numbers, dtype=float)

    def ask(self, numbers):
        self.program.stdin.write(" ".join(f"{x:.9g}" for x in numbers) + "\n")
        self.program.stdin.flush()
        return self.read("do")


def simulate(believed, friction, what="stand", shoves=SHOVES, seconds=SECONDS, noise=0.0, load=0.0, rough=0.0, late=0, alone=False, seed=4, solid=True, careless=False):
    """Returns one row for each step: the time, what the controller saw, what it answered, and the real forces and places of the feet.

    The controller knows nothing of these: `noise` in what it sees (1 is like sensors that you can buy), a `load` in kg on its back, plates on the floor
    that are up to `rough` m high, and that it sees everything so many steps too `late`.
    If it is `alone`, nobody tells it where it is and how it moves. It only has a gyroscope and an accelerometer with noise and with constant errors, its joints, which are not
    calibrated perfectly, and its feet. If `alone` is "numb", there are no switches in its feet either.
    If it is not `solid`, its limbs go through each other. If it is `careless`, its controller does not know that they are solid.
    """
    rng = np.random.default_rng(3)
    control = Controller(believed, what, alone, careless)
    n, f = len(control.links) // 25, len(control.feet)
    radius = control.radius

    # What can hit something, other than the feet: for each shape, its link and points around it.
    hulls = []
    if what == "walk" and solid:
        lines = (Path(__file__).parent / "g1_shapes.txt").read_text().splitlines()[1:]
        hulls = [(int(link), " ".join(points)) for link, *points in map(str.split, lines)]
    assets = "".join(f'<mesh name="hull{i}" vertex="{points}"/>' for i, (_, points) in enumerate(hulls))

    def shapes(link):
        hits = "".join(f'<geom name="limb{i}" type="mesh" mesh="hull{i}" mass="0" friction="0.4"/>' for i, (its, _) in enumerate(hulls) if its == link)
        if radius > 0 and solid:
            # Thin legs: from each knee to its foot, and from the joint above to the knee. And a trunk between the hips.
            for foot in control.feet:
                shin = int(foot[0])
                thigh = int(control.links[25 * shin])
                line = {shin: 0.85 * foot[1:], thigh: control.links[25 * shin + 2 : 25 * shin + 5]}.get(link)
                if line is not None:
                    hits += f'<geom name="limb{link}" type="capsule" size="0.015" fromto="0 0 0 {" ".join(map(str, line))}" mass="0" friction="0.4"/>'
            if link < 0:
                hits += '<geom name="trunk" type="box" size="0.2 0.05 0.05" mass="0" friction="0.4"/>'
        return hits + feet_and_sensor(link)

    def feet_and_sensor(link):
        if link < 0:
            return f'<site name="sensor" pos="{" ".join(map(str, control.sensor))}"/>' + carries()
        ball = f'friction="{friction} 0.005 0.0001"'
        if radius == 0:
            # A flat sole, 5 mm larger than what the controller believes.
            its = control.feet[control.feet[:, 0] == link][:, 1:]
            if len(its) == 0:
                return ""
            low, high = its.min(axis=0) - 0.005, its.max(axis=0) + 0.005
            # x points down.
            low[0], high[0] = its[:, 0].max() - 0.02, its[:, 0].max()
            return f'<geom name="sole{link}" type="box" size="{" ".join(map(str, (high - low) / 2))}" pos="{" ".join(map(str, (high + low) / 2))}" mass="0" {ball}/>'
        return "".join(f'<geom name="foot{i}" type="sphere" size="{radius}" pos="{" ".join(map(str, foot[1:]))}" mass="0" {ball}/>'
                       for i, foot in enumerate(control.feet) if foot[0] == link)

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
    robot = Robot(control.links, control.base, [0, 0, -9.81], extra=shapes, world=world, ends=control.ends.reshape(-1, 2), sticky=control.sticky, assets=assets, sensors='<gyro site="sensor"/><accelerometer site="sensor"/>',
                  options=f'timestep="{STEP}" cone="elliptic" impratio="10" integrator="implicitfast"')
    model, data = robot.model, robot.data
    robot.put(control.start[:3] + [0, 0, radius], [1, 0, 0, 0], control.start[3:], np.zeros(6 + n))
    feet = [model.geom(f"sole{int(foot[0])}" if radius == 0 else f"foot{i}").id for i, foot in enumerate(control.feet)]
    links, spots = [robot.body(int(foot[0])) for foot in control.feet], control.feet[:, 1:]
    rows, touching, saw = [], np.zeros(f), []
    # Somebody holds it still until it starts.
    felt = [np.r_[0, 0, 0, 0, 0, 9.81]]
    own = np.random.default_rng(seed)
    offsets = np.r_[own.normal(size=3) * 0.01, own.normal(size=3) * 0.05], own.normal(size=n) * 0.005
    for k in range(int(seconds / STEP)):
        time = k * STEP
        if k % EVERY == 0:
            seen = np.r_[time, data.qpos[:7], data.qpos[robot.positions], data.qvel[robot.order]]
            off = np.r_[0, np.full(3, 0.002), np.full(4, 0.002), np.full(n, 0.002), np.full(3, 0.03), np.full(3, 0.02), np.full(n, 0.05)]
            sees, feels = seen + noise * off * rng.normal(size=len(seen)), np.mean(felt, axis=0)
            if alone:
                # In rad/s per √Hz, and in m/s² per √Hz.
                feels = feels + offsets[0] + np.repeat([5e-4, 3e-3], 3) * own.normal(size=6) / np.sqrt(EVERY * STEP)
                sees = np.r_[time, np.full(7, np.nan), seen[8 : 8 + n] + offsets[1] + 0.001 * own.normal(size=n), np.full(6, np.nan), seen[14 + n :] + 0.05 * own.normal(size=n)]
            saw.append(np.r_[sees, touching, feels])
            felt = []
            answer = control.ask(saw[max(len(saw) - 1 - late, 0)])
        data.qfrc_applied[robot.order[6:]] = answer[:n]
        data.xfrc_applied[robot.body(-1), :3] = sum(np.array(force) * (start <= time < start + length) for start, length, force in shoves)
        mujoco.mj_step(model, data)
        felt.append(data.sensordata.copy())
        if k % EVERY == 0:
            pushes = np.zeros((f, 3))
            places = np.array([data.xpos[link] + data.xmat[link].reshape(3, 3) @ spot for link, spot in zip(links, spots)])
            for i in range(data.ncon):
                contact, force = data.contact[i], np.zeros(6)
                mujoco.mj_contactForce(model, data, i, force)
                ours = [i_foot for i_foot, geom in enumerate(feet) if geom in contact.geom]
                if ours:
                    # The closest corner of a sole gets it.
                    i_foot = min(ours, key=lambda i: np.sum((places[i] - contact.pos) ** 2))
                    pushes[i_foot] += contact.frame.reshape(3, 3).T @ force[:3] * (1 if contact.geom[1] == feet[i_foot] else -1)
            # Nobody can tell which corner of a sole touches the ground.
            touching = np.array([sum(pushes[i, 2] for i in range(f) if links[i] == link) > 1.0 for link in links])
            rows.append(np.r_[seen, answer[: n + 3 * f + 1], pushes.ravel(), places.ravel(), answer[n + 3 * f + 1 : n + 3 * f + 11]])
        if data.qpos[2] < 0.3 * control.start[2]:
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
    run = simulate(0.4 if what == "walk" else 0.3, 0.6, what, [(moment, 0.1, force)], moment + 2.5, **more)
    return run[-1, 0] > moment + 2.4 and run[-1, 3] > 0.8 * run[0, 3]


def table(which=""):
    """How many shoves they survive: 15 each in five directions and at three moments, and 60 each in six directions while everything is hard.
    Only the rows that begin with `which`."""
    from multiprocessing import Pool
    ways, more_ways = [(1, 0), (-1, 0), (0, 1), (0, -1), (0.7071, 0.7071)], [(np.cos(a), np.sin(a)) for a in 0.3 + np.arange(6) * np.pi / 3]
    alone = dict(alone=True)
    robots = dict(trot=("four legs", (1.0, 1.1, 1.2), (4.0, 4.05, 4.1), np.linspace(1, 11.5, 10)), walk=("humanoid", (1.0, 1.1, 1.2), (5.0, 5.1, 5.2), np.linspace(1, 14.5, 10)))
    with Pool() as pool:
        def count(name, what, forces, moments, ways, how):
            for force in forces if name.startswith(which) else ():
                jobs = [(what, moment, (force * x, force * y, 0), dict(how, seed=10 * i + j)) for i, moment in enumerate(moments) for j, (x, y) in enumerate(ways)]
                print(f"{name}: {force} N: {sum(pool.map(survives, jobs))} of {len(jobs)}", flush=True)

        count("four legs, stands and may not step", "stand", (90, 120, 150), (6.8, 6.9, 7.0), ways, {})
        for what, (name, stands, walks, moments) in robots.items():
            for how, given in (("", {}), (", alone", alone)):
                count(f"{name}{how}, stands", what, (150, 180, 210, 240, 270), stands, ways, given)
                count(f"{name}{how}, walks", what, (150, 180, 210, 240, 270), walks, ways, given)
            for how, given in (("", HARD), (", alone", ALONE), (", without switches", dict(ALONE, alone="numb"))):
                count(f"{name}{how}, everything is hard", what, (90, 120, 150, 180), moments, more_ways, given)


def record(answers, name, run, parts):
    """Every 40 ms. The controller works in `f32`, so more digits would not mean anything."""
    for part in parts:
        # Those of the robot with four legs, or of the humanoid.
        columns = dict(time=(0, 1), pose=(1, 8), moving=(37, 40), feet=(150, 174), thinks=(174, 184))[part] if name == "walk" else dict(time=(0, 1), seen=(1, 38), torques=(38, 50), wanted=(50, 62), pushes=(63, 75), feet=(75, 87), pose=(1, 8), moving=(20, 23), thinks=(87, 97))[part]
        answers[f"{name}.{part}"] = [float(f"{x:.7g}") for x in np.ravel(run[::20, slice(*columns)])]


if __name__ == "__main__":
    if "--table" in sys.argv:
        sys.exit(table(*sys.argv[2:]))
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

    # The Unitree G1.
    answers = Answers("walk", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/walk.txt"
    run = simulate(0.4, 0.6, "walk", [(1.0, 0.1, (0, 150, 0)), (6.0, 0.1, (-150, 0, 0)), (9.0, 0.1, (0, -150, 0)), (13.0, 0.1, (106, 106, 0))], 18, **ALONE)
    print(f"walk: {'fine' if run[-1, 0] > 17.9 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "walk", run, ("time", "pose", "moving", "feet", "thinks"))
    answers.save(tolerance=1e-3)
