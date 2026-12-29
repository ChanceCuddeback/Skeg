"""A robot with four legs, a Go2 and a humanoid in MuJoCo, steered by `skeg-body`.

`cargo run --release -p ua-legs --bin in_mujoco` is the controller. It runs in `f32`, 500 times per second. MuJoCo simulates the robot with friction and round feet,
and somebody pushes it. The controller does not know that. Arms and legs are solid: those of the humanoid have their published shapes (`g1_shapes.txt`, from `g1_links.py`).

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_legs.py
    python py/mujoco_legs.py --table
    python py/mujoco_legs.py --terrain

Writes runs to `examples/ua-legs/tests/reference`: it stands (`stand.txt`), it walks (`trot.txt`), a Go2 does (`go2.txt`), a humanoid does (`walk.txt`), and both jump and reach for something (`whole.txt`). Tests and the examples `four_legs`, `trot`, `alone`,
`humanoid`, `jump` and `reach` read them. With `--table`, it only
counts how many shoves it survives. For the robot with four legs, that takes a few minutes, and for the humanoid half an hour. `--table humanoid` counts only those, and `--table go2` only the Go2.
With `--terrain`, nobody pushes, but it walks on slopes, on slippery ground and in snow. `--terrain humanoid --assume 0.2` does that for the humanoid only, and tells its controller that friction.
With `--how`, it has more than that, and you can put these together with a `+`: `knows` (somebody tells it the slope), `feels` (its feet feel how steep, how slippery and how soft the ground is, and the friction
is only what it believes at first), `looks` (it has eyes, and a map of the ground), `plans` (it plans three steps ahead), and `exact`, `tree`, `nearest`, `sparse`, `route` or `grid` (that planner chooses
where to step on stairs, see `docs/FOOTHOLDS.md`). So a robot with everything that it can find out alone is `--how feels+looks`.

With `--motors real`, the motors get weaker the faster they turn, and with `--motors known`, the controller knows that, too. That is for `--table` and `--terrain`. Of the runs that it writes down, those of the Go2 always have real ones, and the others never.

With `--controller path`, all of that uses another program. It gets the same arguments and has to speak like `in_mujoco`, so different kinds of controllers can be compared on the same ground.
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
PROGRAM = sys.argv[sys.argv.index("--controller") + 1] if "--controller" in sys.argv else ROOT / "target/release/in_mujoco"
# What the controller has for `--terrain`, see above.
HOW = sys.argv[sys.argv.index("--how") + 1] if "--how" in sys.argv else "alone"
# For `--table` and `--terrain`, see `does`.
MOTORS = sys.argv[sys.argv.index("--motors") + 1] if "--motors" in sys.argv else "ideal"
IS_KNOWN = MOTORS == "known"
if IS_KNOWN:
    MOTORS = "real"
# Where a slope begins, in m ahead.
EDGE = 0.4
# How many stairs there are. Behind them, it is level.
STAIRS = 12
SECONDS, EVERY, STEP = 10.5, 2, 0.001
# When, for how long, and with which force on the body (in N, in the axes of the room).
SHOVES = [(6.8, 0.1, (0, 50, 0)), (8.0, 0.1, (80, 0, 0)), (9.2, 0.1, (-40, -40, 40))]


class Controller:
    def __init__(self, friction, what="stand", alone=False, careless=False):
        self.program = subprocess.Popen([PROGRAM, what, str(friction), alone if isinstance(alone, str) else "alone" if alone else "told", "careless" if careless else "careful"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.links, self.base, self.feet, self.ends, self.start = (self.read(name) for name in ("links", "base", "feet", "ends", "start"))
        self.radius, self.sticky, *more = self.read("more")
        # For each motor: how hard it pushes and brakes, up to which speed, and the speed where nothing is left. A controller by somebody else may not say that.
        self.sensor, self.motors = more[:3], np.reshape(more[3:], (-1, 4))
        self.feet = self.feet.reshape(-1, 4)

    def read(self, name):
        first, *numbers = self.program.stdout.readline().split()
        assert first == name, first
        return np.array(numbers, dtype=float)

    def ask(self, numbers):
        self.program.stdin.write(" ".join(f"{x:.9g}" for x in numbers) + "\n")
        self.program.stdin.flush()
        return self.read("do")


def does(motors, asked, speed):
    """What the motors do if somebody asks for these torques while the joints turn at these speeds, as `Motor::does` in `skeg-body`. A test in `tests/go2.rs` compares both."""
    pushing, braking, full, fastest = motors.T
    left = np.clip((fastest - np.abs(speed)) / np.maximum(fastest - full, 1e-9), 0, 1)
    most = np.where(asked * speed > 0, pushing, braking) * left
    return np.clip(asked, -most, most)


def height(ahead, slope, stairs=None, edge=EDGE):
    """How high the ground is there, if it goes up by `slope` degrees after the first bit, or by `stairs`: how high and how deep each one is."""
    if stairs:
        return stairs[0] * min(max(np.floor((ahead - edge) / stairs[1]) + 1, 0), STAIRS)
    return np.tan(np.radians(slope)) * max(ahead - edge, 0)


def simulate(believed, friction, what="stand", shoves=SHOVES, seconds=SECONDS, noise=0.0, load=0.0, rough=0.0, late=0, alone=False, seed=4, solid=True, careless=False, slope=0.0, sink=0.0, stairs=None, edge=EDGE, sight=None, motors="ideal"):
    """Returns one row for each step: the time, what the controller saw, what it answered, and the real forces and places of the feet.

    The controller knows nothing of these: `noise` in what it sees (1 is like sensors that you can buy), a `load` in kg on its back, plates on the floor
    that are up to `rough` m high, and that it sees everything so many steps too `late`. The ground can go up by `slope` degrees (down if it is below 0), or give way like
    snow: a pressure of 32 kPa, as below a humanoid on one foot, makes a hole of `sink` m that stays. That is a simple model, and nobody compared it with real snow.
    With `stairs`, it goes up by so many m every so many m, or down. Slopes and stairs begin at `edge`.
    If it is `alone`, nobody tells it where it is and how it moves. It only has a gyroscope and an accelerometer with noise and with constant errors, its joints, which are not
    calibrated perfectly, and its feet. If `alone` is "numb", there are no switches in its feet either. See `in_mujoco.rs` for all that it can be, such as "feels+looks".
    With "told", somebody tells it all the same, so that "told+motors" is a robot that knows its state and its motors.
    If it "sees" or "looks", it also needs the eyes of `sight`, a `Sight` from `mujoco_sight.py`.
    With "real" `motors`, they get weaker the faster they turn, as those of the maker do. With "ideal" ones, they do all that the controller asks for.
    If it is not `solid`, its limbs go through each other. If it is `careless`, its controller does not know that they are solid.
    """
    rng = np.random.default_rng(3)
    control = Controller(believed, what, alone, careless)
    n, f = len(control.links) // 25, len(control.feet)
    radius = control.radius

    # What can hit something, other than the feet: for each shape, its link and points around it.
    hulls = []
    if radius == 0 and solid:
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
    snow = ""
    if slope != 0:
        angle, thick = np.radians(slope), 0.2
        ahead, up = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        middle = np.array([edge, 0]) + 5 * ahead - thick * up
        world = (f'<geom name="floor" type="box" size="2.5 5 {thick}" pos="{edge - 2.5} 0 {-thick}" {ground}/>'
                 f'<geom name="slope" type="box" size="5 5 {thick}" pos="{middle[0]} 0 {middle[1]}" quat="{np.cos(angle / 2)} 0 {-np.sin(angle / 2)} 0" {ground}/>')
    if stairs:
        rise, deep, low = *stairs, min(0, STAIRS * stairs[0]) - 0.2
        world = "".join(f'<geom name="{name}" type="box" size="{(to - since) / 2} 5 {(top - low) / 2}" pos="{(to + since) / 2} 0 {(top + low) / 2}" {ground}/>' for name, since, to, top in [
            ("floor", edge - 5, edge, 0), *((f"stair{i}", edge + i * deep, edge + (i + 1) * deep, (i + 1) * rise) for i in range(STAIRS - 1)), ("top", edge + (STAIRS - 1) * deep, edge + (STAIRS - 1) * deep + 5, STAIRS * rise)])
    if sink > 0:
        # Columns that slide down if something presses harder than their friction, and stay there. The usual friction of MuJoCo creeps, so this one is as hard as it gets.
        size = 0.05
        world = f'<geom name="floor" type="plane" size="5 5 1" pos="0 0 -0.4" {ground}/>'
        hard = 'solreffriction="0.002 1" solimpfriction="0.9999 0.9999 0.001"'
        for i, x in enumerate(np.arange(-0.6, 2.6, size)):
            for j, y in enumerate(np.arange(-0.9, 0.9, size)):
                snow += (f'<body gravcomp="1" pos="{x + size / 2} {y + size / 2} -0.1"><joint name="snow{i}_{j}" type="slide" axis="0 0 1" damping="20" frictionloss="1" {hard}/>'
                         f'<geom type="box" size="{size / 2} {size / 2} 0.1" mass="0.3" contype="2" conaffinity="1" {ground}/></body>')
    if rough > 0:
        for x, y in np.ndindex(36, 36):
            high = rng.uniform(0, rough) / 2
            place = np.array([x - 9.5, y - 13.5]) * 0.1
            if high > 1e-4 and np.abs(place).max() > 0.35:
                world += f'<geom type="box" size="0.05 0.05 {high}" pos="{place[0]} {place[1]} {high}" {ground}/>'
    robot = Robot(control.links, control.base, [0, 0, -9.81], extra=shapes, world=world, ends=control.ends.reshape(-1, 2), sticky=control.sticky, assets=assets, after=snow, sensors='<gyro site="sensor"/><accelerometer site="sensor"/>',
                  options=f'timestep="{STEP}" cone="elliptic" impratio="10" integrator="implicitfast"')
    model, data = robot.model, robot.data
    robot.put(control.start[:3] + [0, 0, radius], [1, 0, 0, 0], control.start[3:], np.zeros(6 + n))
    feet = [model.geom(f"sole{int(foot[0])}" if radius == 0 else f"foot{i}").id for i, foot in enumerate(control.feet)]
    links, spots = [robot.body(int(foot[0])) for foot in control.feet], control.feet[:, 1:]
    rows, touching, saw = [], np.zeros(f), []
    columns = [i for i in range(model.njnt) if model.joint(i).name.startswith("snow")]
    pressed, slides = model.jnt_qposadr[columns], model.jnt_dofadr[columns]
    # Somebody holds it still until it starts.
    felt = [np.r_[0, 0, 0, 0, 0, 9.81]]
    own = np.random.default_rng(seed)
    offsets = np.r_[own.normal(size=3) * 0.01, own.normal(size=3) * 0.05], own.normal(size=n) * 0.005
    if sight:
        sight.begin(control, robot)
    for k in range(int(seconds / STEP)):
        time = k * STEP
        if k % EVERY == 0:
            seen = np.r_[time, data.qpos[:7], data.qpos[robot.positions], data.qvel[robot.order]]
            off = np.r_[0, np.full(3, 0.002), np.full(4, 0.002), np.full(n, 0.002), np.full(3, 0.03), np.full(3, 0.02), np.full(n, 0.05)]
            sees, feels = seen + noise * off * rng.normal(size=len(seen)), np.mean(felt, axis=0)
            if alone and "told" not in str(alone).split("+"):
                # In rad/s per √Hz, and in m/s² per √Hz.
                feels = feels + offsets[0] + np.repeat([5e-4, 3e-3], 3) * own.normal(size=6) / np.sqrt(EVERY * STEP)
                sees = np.r_[time, np.full(7, np.nan), seen[8 : 8 + n] + offsets[1] + 0.001 * own.normal(size=n), np.full(6, np.nan), seen[14 + n :] + 0.05 * own.normal(size=n)]
            saw.append(np.r_[sees, touching, feels])
            felt = []
            if sight:
                sight.look(k)
            answer = control.ask(saw[max(len(saw) - 1 - late, 0)])
            if sight:
                sight.check(k, answer, touching > 0, np.array([data.xpos[link] + data.xmat[link].reshape(3, 3) @ spot for link, spot in zip(links, spots)]))
        gives = does(control.motors, answer[:n], data.qvel[robot.order[6:]]) if motors == "real" else answer[:n]
        data.qfrc_applied[robot.order[6:]] = gives
        data.xfrc_applied[robot.body(-1), :3] = sum(np.array(force) * (start <= time < start + length) for start, length, force in shoves)
        if sink > 0:
            # The deeper, the harder. In N for each column.
            model.dof_frictionloss[slides] = 1 + 32e3 * size**2 * np.maximum(-data.qpos[pressed], 0) / sink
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
            rows.append(np.r_[seen, answer[: n + 3 * f + 1], pushes.ravel(), places.ravel(), answer[n + 3 * f + 1 : n + 3 * f + 11], gives])
        if data.qpos[2] - height(data.qpos[0], slope, stairs, edge) < 0.3 * control.start[2]:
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


def also(alone):
    """The same, but with `--motors known`, the controller also knows its motors."""
    return f"{alone if isinstance(alone, str) else 'alone' if alone else 'told'}+motors" if IS_KNOWN else alone


def survives(job):
    """Whether it does, and how often a motor could not do what it should, of all steps and all motors."""
    what, moment, force, more = job
    run = simulate(0.4 if what == "walk" else 0.3, 0.6, what, [(moment, 0.1, force)], moment + 2.5, motors=MOTORS, **dict(more, alone=also(more.get("alone", False))))
    n = 29 if what == "walk" else 12
    asked, gave = run[:, 14 + 2 * n : 14 + 3 * n], run[:, -n:]
    return run[-1, 0] > moment + 2.4 and run[-1, 3] > 0.8 * run[0, 3], np.mean(np.abs(asked - gave) > 1e-6)


def table(which=""):
    """How many shoves they survive: 15 each in five directions and at three moments, and 60 each in six directions while everything is hard.
    Only the rows that begin with `which`."""
    from multiprocessing import Pool
    ways, more_ways = [(1, 0), (-1, 0), (0, 1), (0, -1), (0.7071, 0.7071)], [(np.cos(a), np.sin(a)) for a in 0.3 + np.arange(6) * np.pi / 3]
    alone = dict(alone=True)
    robots = dict(trot=("four legs", (1.0, 1.1, 1.2), (4.0, 4.05, 4.1), np.linspace(1, 11.5, 10)), go2=("go2", (1.0, 1.1, 1.2), (4.0, 4.05, 4.1), np.linspace(1, 11.5, 10)), walk=("humanoid", (1.0, 1.1, 1.2), (5.0, 5.1, 5.2), np.linspace(1, 14.5, 10)))
    with Pool() as pool:
        def count(name, what, forces, moments, ways, how):
            for force in forces if name.startswith(which) else ():
                jobs = [(what, moment, (force * x, force * y, 0), dict(how, seed=10 * i + j)) for i, moment in enumerate(moments) for j, (x, y) in enumerate(ways)]
                fine, weak = np.transpose(pool.map(survives, jobs))
                print(f"{name}: {force} N: {int(sum(fine))} of {len(jobs)}" + (f", and a motor was too weak {100 * np.mean(weak):.1f} % of the time" if MOTORS == "real" else ""), flush=True)

        count("four legs, stands and may not step", "stand", (90, 120, 150), (6.8, 6.9, 7.0), ways, {})
        for what, (name, stands, walks, moments) in robots.items():
            for how, given in (("", {}), (", alone", alone)):
                count(f"{name}{how}, stands", what, (150, 180, 210, 240, 270), stands, ways, given)
                count(f"{name}{how}, walks", what, (150, 180, 210, 240, 270), walks, ways, given)
            for how, given in (("", HARD), (", alone", ALONE), (", without switches", dict(ALONE, alone="numb"))):
                count(f"{name}{how}, everything is hard", what, (90, 120, 150, 180), moments, more_ways, given)


def stays_up(job):
    what, believed, seconds, more = job
    more = dict(more)
    told = "/".join(map(str, (*more["stairs"], more.get("edge", EDGE)))) if "stairs" in more else more.get("slope", 0)
    alone = more.pop("alone", HOW).replace("knows", f"knows:{told}")
    if "looks" in alone or "sees" in alone:
        from mujoco_sight import Sight
        more["sight"] = Sight(seed=more["seed"], foot=0.1 if what == "walk" else 0.06)
    run = simulate(believed, more.pop("friction"), what, [], seconds, alone=also(alone), motors=MOTORS, **more)
    return run[-1, 0] > seconds - 0.1 and run[-1, 3] - height(run[-1, 1], more.get("slope", 0), more.get("stairs"), more.get("edge", EDGE)) > 0.8 * run[0, 3]


def terrain(which="", believed=0.4, count=8):
    """How often they are still up after they walked ahead, to the side and round a curve, with nothing but their own sensors. In snow, they only walk ahead."""
    from multiprocessing import Pool
    grounds = {"level": {}}
    grounds |= {f"{abs(slope)}° {'up' if slope > 0 else 'down'}": dict(slope=slope) for slope in (5, -5, 8, -8, 10, -10, 15, -15)}
    grounds |= {f"stairs of {100 * abs(rise):.0f} cm, {'up' if rise > 0 else 'down'}": dict(stairs=(rise, 0.3)) for rise in (0.05, -0.05, 0.1, -0.1)}
    grounds |= {f"friction of {friction}": dict(friction=friction) for friction in (0.3, 0.2, 0.15, 0.1)}
    grounds |= {f"snow, {100 * sink:.0f} cm": dict(friction=0.4, sink=sink) for sink in (0.01, 0.02, 0.03, 0.04)}
    grounds |= {"packed snow (friction of 0.2, 1 cm)": dict(friction=0.2, sink=0.01)}
    with Pool() as pool:
        for what, name in (("trot", "four legs"), ("walk", "humanoid")):
            for ground, more in grounds.items() if name.startswith(which) else ():
                jobs = [(what, believed, 7.0 if "sink" in more else 18.0, dict(dict(friction=0.6, seed=seed), **more)) for seed in range(100, 100 + count)]
                print(f"{name}, assumes {believed}, {ground}: {sum(pool.map(stays_up, jobs, chunksize=1))} of {count}", flush=True)


def record(answers, name, run, parts):
    """Every 40 ms. The controller works in `f32`, so more digits would not mean anything."""
    for part in parts:
        # Those of the robot with four legs, or of the humanoid.
        columns = dict(time=(0, 1), pose=(1, 8), moving=(37, 40), feet=(150, 174), thinks=(174, 184))[part] if name == "walk" else dict(time=(0, 1), seen=(1, 38), torques=(38, 50), wanted=(50, 62), pushes=(63, 75), feet=(75, 87), pose=(1, 8), moving=(20, 23), thinks=(87, 97), turning=(26, 38), gives=(97, 109))[part]
        answers[f"{name}.{part}"] = [float(f"{x:.7g}") for x in np.ravel(run[::20, slice(*columns)])]


if __name__ == "__main__":
    if "--table" in sys.argv:
        sys.exit(table(*sys.argv[2:3]))
    if "--terrain" in sys.argv:
        which = [x for x in sys.argv[2:3] if not x.startswith("-")]
        sys.exit(terrain(*which, believed=float(sys.argv[sys.argv.index("--assume") + 1]) if "--assume" in sys.argv else 0.4))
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

    # The Unitree Go2.
    answers = Answers("go2", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/go2.txt"
    run = simulate(0.3, 0.6, "go2", [], 13.5, motors="real")
    print(f"go2: {'fine' if run[-1, 0] > 13.4 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "strolls", run, ("time", "seen", "torques"))
    run = simulate(0.3, 0.6, "go2", HARD_SHOVES, 13.5, motors="real", **ALONE)
    print(f"go2, alone: {'fine' if run[-1, 0] > 13.4 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "alone", run, ("time", "pose", "moving", "thinks", "turning", "torques", "gives"))
    # The same jump, with a controller that does not know its motors and with one that does.
    for name, how in (("naive", "told+plan:go2.0.44.naive"), ("knows", "told+motors+plan:go2.0.44.naive")):
        run = simulate(0.4, 0.6, "go2-leap", [], 3, alone=how, motors="real")
        print(f"go2 jumps, {name}: it rises by {100 * (run[:, 3].max() - run[0, 3]):.1f} cm")
        record(answers, name, run, ("time", "pose", "turning", "torques", "gives"))
    answers.save(tolerance=1e-3)

    # The Unitree G1.
    answers = Answers("walk", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/walk.txt"
    run = simulate(0.4, 0.6, "walk", [(1.0, 0.1, (0, 150, 0)), (6.0, 0.1, (-150, 0, 0)), (9.0, 0.1, (0, -150, 0)), (13.0, 0.1, (106, 106, 0))], 18, **ALONE)
    print(f"walk: {'fine' if run[-1, 0] > 17.9 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "walk", run, ("time", "pose", "moving", "feet", "thinks"))
    answers.save(tolerance=1e-3)

    # Both robots jump as the example `jump` has planned, and the humanoid draws a circle with its hand while somebody shoves it.
    answers = Answers("whole", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/whole.txt"
    for what, n, f, seconds, shoves in (("leap", 12, 4, 3, []), ("jump", 29, 8, 3, []), ("reach", 29, 8, 12, [(5.0, 0.1, (0, 120, 0)), (8.0, 0.1, (-120, 0, 0))])):
        run = simulate(0.4, 0.6, what, shoves, seconds)
        print(f"{what}: {'fine' if run[-1, 0] > seconds - 0.1 else 'fell'} after {run[-1, 0]:.1f} s")
        first = 14 + 2 * n + n + 3 * f + 1
        kept = dict(time=(0, 1), seen=(1, 8 + n), pushes=(first, first + 3 * f), feet=(first + 3 * f, first + 6 * f))
        for part, columns in kept.items():
            answers[f"{what}.{part}"] = [float(f"{x:.5g}") for x in np.ravel(run[::10, slice(*columns)])]
    answers.save(tolerance=1e-2)
