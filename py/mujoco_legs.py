"""A robot with four legs, a Go2 and a humanoid in MuJoCo, steered by `skeg-body`.

`cargo run --release -p ua-legs --bin in_mujoco` is the controller. It runs in `f32`, 500 times per second. MuJoCo simulates the robot with friction and round feet,
and somebody pushes it. Arms and legs are solid: those of the humanoid have their published shapes (`g1_shapes.txt`, from `g1_links.py`).

**The robots only have their own sensors.** Nobody tells the controller where it is, how fast it moves, what the ground is like, or that somebody pushes. It gets a gyroscope and an accelerometer with noise and with
constant errors, joints that are not calibrated perfectly, what its motors do from their currents, and, if it has eyes, points that a lidar and a depth camera see, late, with noise, and with its own legs in the picture. There are no switches in its feet,
because the humanoid does not have any. All that this program knows better is only there to judge the robot.

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_legs.py
    python py/mujoco_legs.py --table
    python py/mujoco_legs.py --terrain

Writes runs to `examples/ua-legs/tests/reference`: it stands (`stand.txt`), it walks (`trot.txt`), a Go2 does (`go2.txt`), a humanoid does (`walk.txt`), and both jump and reach for something (`whole.txt`). Tests and the examples `four_legs`, `trot`, `alone`,
`humanoid`, `jump` and `reach` read them. With `--table`, it only
counts how many shoves it survives. For the robot with four legs, that takes a few minutes, and for the humanoid half an hour. `--table humanoid` counts only those, and `--table go2` only the Go2.

With `--terrain`, nobody pushes, but it walks on slopes, on slippery ground, on stairs and in snow, and **no two runs are the same** (see `varied`). `--terrain humanoid` does that for the humanoid only, and
`--count 20` does it so often on each ground. With `--how`, you choose what it does with its sensors, and you can put these together with a `+`: `feels` (its feet feel how steep, how slippery and how soft the
ground is), `looks` (it has eyes, and a map of the ground), `plans` (it plans three steps ahead), and `exact`, `tree`, `nearest`, `sparse`, `route` or `grid` (that planner chooses where to step, see
`docs/FOOTHOLDS.md`). `--assume 0.2` is the friction that it believes in at first.

The motors get weaker the faster they turn, as real ones do. With `--motors ideal`, they do not. With `--motors known`, the controller knows how strong they are at each speed, too.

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
# What the controller does with its sensors for `--terrain`, see above.
HOW = sys.argv[sys.argv.index("--how") + 1] if "--how" in sys.argv else "feels+looks+exact"
# See `does`.
MOTORS = sys.argv[sys.argv.index("--motors") + 1] if "--motors" in sys.argv else "real"
IS_KNOWN = MOTORS == "known"
if IS_KNOWN:
    MOTORS = "real"
# Where a slope begins, in m ahead.
EDGE = 0.4
# How many stairs there are. Behind them, it is level.
STAIRS = 12
SECONDS, EVERY, STEP = 10.5, 2, 0.001
# How long the ground gives way, in s (`solref`). This is MuJoCo's own number. For a robot that lands from a jump, it is too soft: `docs/real/LANDINGS.md` finds 0.008, and `mujoco_ahead.py` has that.
GROUND = 0.02
# If somebody measured the friction in its joints: so much more or less can it be on the day of the test.
RUBS = 0.2
# Robots that are not the G1, although they have flat feet: whose shapes they have.
BIG = dict(atlas="atlas")
# The shapes of its hips are inside of that of its pelvis. The description also lets them go through each other.
THROUGH = dict(atlas=[(-1, 1), (-1, 2), (-1, 7), (-1, 8)])
# When, for how long, and with which force on the body (in N, in the axes of the room).
SHOVES = [(6.8, 0.1, (0, 50, 0)), (8.0, 0.1, (80, 0, 0)), (9.2, 0.1, (-40, -40, 40))]


class Controller:
    def __init__(self, friction, what="stand", how="", careless=False):
        self.program = subprocess.Popen([PROGRAM, what, str(friction), how, "careless" if careless else "careful"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.links, self.base, self.feet, self.ends, self.start = (self.read(name) for name in ("links", "base", "feet", "ends", "start"))
        self.radius, self.sticky, *more = self.read("more")
        # For each motor: how hard it pushes and brakes, up to which speed, and the speed where nothing is left. A controller by somebody else may not say that.
        n = len(self.links) // 25
        self.sensor, self.motors, more = more[:3], np.reshape(more[3 : 3 + 4 * n], (-1, 4)), more[3 + 4 * n :]
        # If somebody measured it, the friction of each joint. And joints that share two motors, two by two.
        self.pairs = np.reshape(more[n:], (-1, 2)).astype(int)
        if more:
            self.sticky = np.array(more[:n])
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


def flight(rise, deep, edge=EDGE, off=0.0, rng=None):
    """Some stairs: where each one begins, and how high it is. With `off`, each is up to so many m higher and longer than it should be, or less."""
    off = np.zeros((STAIRS, 2)) if rng is None else rng.uniform(-off, off, size=(STAIRS, 2))
    begins = edge + np.r_[0, np.cumsum(deep + off[:-1, 0])]
    return list(zip(begins, np.cumsum(rise + off[:, 1])))


def height(ahead, slope=0.0, stairs=None, edge=EDGE):
    """How high the ground is there, if it goes up by `slope` degrees after the first bit, or if there are `stairs`, as from `flight`."""
    if stairs:
        return ([0.0] + [top for since, top in stairs if since <= ahead])[-1]
    return np.tan(np.radians(slope)) * max(ahead - edge, 0)


class Stage:
    """What else can be in the room, for `simulate`: things, and parts that only some robots have. This one is empty."""

    # Shapes of hands, like the lines in `g1_shapes.txt`. And more of the model, as text for MuJoCo: its meshes, what does not move, and what does.
    hands, assets, world, things = [], "", "", ""

    def inside(self, link):
        """More that is a part of this link, as text for MuJoCo."""
        return ""

    def begin(self, robot):
        """Everything is in its place."""

    def tell(self, control, late):
        """Before the controller decides, it can hear more. It should hear that so many steps too late."""

    def look(self, time, answer):
        """After the controller decided."""

    def push(self):
        """Before each step of the simulation, which are more than those of the controller."""


def simulate(believed, friction, what="stand", shoves=SHOVES, seconds=SECONDS, how="", load=0.0, rough=0.0, late=0, switches=False, unlike=0.0, seed=4, solid=True, careless=False,
             slope=0.0, sink=0.0, stairs=None, edge=EDGE, heading=0.0, sight=None, heard=None, motors=None, stage=None):
    """Returns one row for each step: the time, where everything really is and how it moves, what the controller answered, the real forces and places of the feet, and where it thinks that it is, how fast it moves and which feet stand.

    The controller only gets what its sensors say. It has a gyroscope and an accelerometer with noise and with constant errors, its joints, which are not calibrated perfectly, and the currents of its motors. If it `looks`, it also needs
    the eyes of `sight`, a `Sight` from `mujoco_sight.py`. With `switches`, its feet tell whether they touch something. See `in_mujoco.rs` for `how` it can use all that.

    Nobody tells it about anything else: a `load` in kg on its back, plates on the floor that are up to `rough` m high, that it gets everything so many steps too `late`, and that each of its parts is up to `unlike`
    heavier than it believes, and each motor as much stronger (0.05 is 5 %), or less. The ground can go up by `slope` degrees (down if it is below 0), or give way like snow: a pressure of 32 kPa, as below a humanoid on
    one foot, makes a hole of `sink` m that stays. That is a simple model, and nobody compared it with real snow. `stairs` are from `flight`. Slopes begin at `edge`. All of that lies along the x axis of the room, and at
    first, the robot looks to the left of that by `heading`, in rad.
    With "real" `motors`, they get weaker the faster they turn, as those of the maker do. With "ideal" ones, they do all that the controller asks for. Without a word, it is what `--motors` says.
    A `Stage` can have more to stand on or to hold, see `mujoco_carry.py`.
    What the controller gets to hear in each step ends up in `heard`, if that is a list. If it is not `solid`, its limbs go through each other. If it is `careless`, its controller does not know that they are solid.
    """
    rng = np.random.default_rng(3)
    control = Controller(believed, what, how, careless)
    n, f = len(control.links) // 25, len(control.feet)
    radius = control.radius

    # What can hit something, other than the feet: for each shape, its link and points around it.
    hulls = []
    if radius == 0 and solid:
        lines = (Path(__file__).parent / f"{BIG.get(what, 'g1')}_shapes.txt").read_text().splitlines()[1:]
        if stage:
            lines += stage.hands
        hulls = [(int(link), " ".join(points)) for link, *points in map(str.split, lines)]
    assets = "".join(f'<mesh name="hull{i}" vertex="{points}"/>' for i, (_, points) in enumerate(hulls)) + (stage.assets if stage else "")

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
        return hits + feet_and_sensor(link) + (stage.inside(link) if stage else "")

    def feet_and_sensor(link):
        if link < 0:
            return f'<site name="sensor" pos="{" ".join(map(str, control.sensor))}"/>' + carries()
        ball = f'friction="{friction} 0.005 0.0001"'
        if radius == 0:
            # A flat sole, 5 mm larger than what the controller believes, and 1 cm for the large one.
            more = 0.01 if what in BIG else 0.005
            its = control.feet[control.feet[:, 0] == link][:, 1:]
            if len(its) == 0:
                return ""
            low, high = its.min(axis=0) - more, its.max(axis=0) + more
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
        low = min(0, stairs[-1][1]) - 0.2
        ends = [since for since, _ in stairs[1:]] + [stairs[-1][0] + 5]
        parts = [("floor", stairs[0][0] - 5, stairs[0][0], 0), *((f"stair{i}", since, to, top) for i, ((since, top), to) in enumerate(zip(stairs, ends)))]
        world = "".join(f'<geom name="{name}" type="box" size="{(to - since) / 2} 5 {(top - low) / 2}" pos="{(to + since) / 2} 0 {(top + low) / 2}" {ground}/>' for name, since, to, top in parts)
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
    if stage:
        world += stage.world
        snow += stage.things
    robot = Robot(control.links, control.base, [0, 0, -9.81], extra=shapes, world=world, ends=control.ends.reshape(-1, 2), sticky=control.sticky, pairs=control.pairs, assets=assets, after=snow, through=THROUGH.get(what, ()), sensors='<gyro site="sensor"/><accelerometer site="sensor"/>',
                  options=f'timestep="{STEP}" cone="elliptic" impratio="10" integrator="implicitfast"')
    model, data = robot.model, robot.data
    own = np.random.default_rng(seed)
    offsets = np.r_[own.normal(size=3) * 0.01, own.normal(size=3) * 0.05], own.normal(size=n) * 0.005
    other = np.random.default_rng([seed, 1])
    parts = [robot.body(i) for i in range(-1, n)]
    scales = other.uniform(1 - unlike, 1 + unlike, size=len(parts))
    model.body_mass[parts] *= scales
    model.body_inertia[parts] *= scales[:, None]
    strength = other.uniform(1 - unlike, 1 + unlike, size=n)
    if unlike > 0 and np.ndim(control.sticky) > 0:
        # The robot measured how much its joints rub, but that changes with the load and the cold.
        rubs = np.random.default_rng([seed, 2]).uniform(1 - RUBS, 1 + RUBS, size=n)
        model.dof_frictionloss[robot.order[6:]] *= rubs
        for a, b in control.pairs:
            for way in (1, -1):
                model.tendon_frictionloss[model.tendon(f"motor{a}_{b}_{way}").id] *= rubs[a]
    model.geom_solref[model.geom_solref[:, 0] == 0.02, 0] = GROUND
    # In N m. A robot that is five times as heavy has motors that are as many times stronger, and so is their noise.
    rough_motors = 1.6 if what in BIG else 0.3
    mujoco.mj_setConst(model, data)
    robot.put(control.start[:3] + [0, 0, radius], [np.cos(heading / 2), 0, 0, np.sin(heading / 2)], control.start[3:], np.zeros(6 + n))
    # So that its eyes are where they should be from the beginning.
    mujoco.mj_forward(model, data)
    feet = [model.geom(f"sole{int(foot[0])}" if radius == 0 else f"foot{i}").id for i, foot in enumerate(control.feet)]
    links, spots = [robot.body(int(foot[0])) for foot in control.feet], control.feet[:, 1:]
    rows, touching, saw = [], np.zeros(f), [] if heard is None else heard
    columns = [i for i in range(model.njnt) if model.joint(i).name.startswith("snow")]
    pressed, slides = model.jnt_qposadr[columns], model.jnt_dofadr[columns]
    # Somebody holds it still until it starts.
    felt, gives = [np.r_[0, 0, 0, 0, 0, 9.81]], np.zeros(n)
    if sight:
        sight.begin(control, robot)
    if stage:
        stage.begin(robot)
    for k in range(int(seconds / STEP)):
        time = k * STEP
        if k % EVERY == 0:
            seen = np.r_[time, data.qpos[:7], data.qpos[robot.positions], data.qvel[robot.order]]
            # In rad/s per √Hz, and in m/s² per √Hz.
            feels = np.mean(felt, axis=0) + offsets[0] + np.repeat([5e-4, 3e-3], 3) * own.normal(size=6) / np.sqrt(EVERY * STEP)
            joints = np.r_[seen[8 : 8 + n] + offsets[1] + 0.001 * own.normal(size=n), seen[14 + n :] + 0.05 * own.normal(size=n)]
            # From their currents, a motor knows what it did since the last time. It does not know that it is stronger or weaker than it should be.
            did = gives + rough_motors * own.normal(size=n)
            # A foot without a switch says nothing.
            saw.append(np.r_[time, joints, did, touching if switches else np.full(f, np.nan), feels])
            felt = []
            if sight:
                sight.look(k)
            if stage:
                stage.tell(control, late)
            answer = control.ask(saw[max(len(saw) - 1 - late, 0)])
            if stage:
                stage.look(time, answer)
            if sight:
                sight.check(k, answer, touching > 0, np.array([data.xpos[link] + data.xmat[link].reshape(3, 3) @ spot for link, spot in zip(links, spots)]))
        gives = does(control.motors, answer[:n], data.qvel[robot.order[6:]]) if (motors or MOTORS) == "real" else answer[:n]
        data.qfrc_applied[robot.order[6:]] = gives * strength
        if stage:
            stage.push()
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
            rows.append(np.r_[seen, answer[: n + 3 * f + 1], pushes.ravel(), places.ravel(), answer[n + 3 * f + 1 : n + 4 * f + 11], gives])
        if data.qpos[2] - height(data.qpos[0], slope, stairs, edge) < 0.3 * control.start[2]:
            break
    control.program.stdin.close()
    return np.array(rows)


def slid(places):
    """How far any foot is from where it stood at first, in m."""
    return np.linalg.norm(places[:, :, :2] - places[0, :, :2], axis=2).max(axis=1)


# Somebody tries hard: a delay, 2 kg that the controller does not know about, plates of up to 2 cm, and shoves.
HARD = dict(late=1, load=2.0, rough=0.02)
HARD_SHOVES = [(1.0, 0.1, (0, 150, 0)), (5.0, 0.1, (-150, 0, 0)), (9.5, 0.1, (110, -110, 0)), (12.0, 0.1, (150, 0, 0))]


def also(how):
    """The same, but with `--motors known`, the controller also knows its motors."""
    return f"{how}+motors" if IS_KNOWN else how


def survives(job):
    """Whether it does, and how often a motor could not do what it should, of all steps and all motors."""
    what, moment, force, more = job
    run = simulate(0.4 if what == "walk" else 0.3, 0.6, what, [(moment, 0.1, force)], moment + 2.5, **dict(more, how=also(more.get("how", ""))))
    n = 29 if what == "walk" else 12
    asked, gave = run[:, 14 + 2 * n : 14 + 3 * n], run[:, -n:]
    return is_upright(run) and run[-1, 0] > moment + 2.4 and run[-1, 3] > 0.8 * run[0, 3], np.mean(np.abs(asked - gave) > 1e-6)


def table(which=""):
    """How many shoves they survive: 15 each in five directions and at three moments, and 60 each in six directions while everything is hard.
    Only the rows that begin with `which`."""
    from multiprocessing import Pool
    ways, more_ways = [(1, 0), (-1, 0), (0, 1), (0, -1), (0.7071, 0.7071)], [(np.cos(a), np.sin(a)) for a in 0.3 + np.arange(6) * np.pi / 3]
    robots = dict(trot=("four legs", (1.0, 1.1, 1.2), (4.0, 4.05, 4.1), np.linspace(1, 11.5, 10)), go2=("go2", (1.0, 1.1, 1.2), (4.0, 4.05, 4.1), np.linspace(1, 11.5, 10)), walk=("humanoid", (1.0, 1.1, 1.2), (5.0, 5.1, 5.2), np.linspace(1, 14.5, 10)))
    with Pool() as pool:
        def count(name, what, forces, moments, ways, more):
            for force in forces if name.startswith(which) else ():
                jobs = [(what, moment, (force * x, force * y, 0), dict(more, seed=10 * i + j)) for i, moment in enumerate(moments) for j, (x, y) in enumerate(ways)]
                fine, weak = np.transpose(pool.map(survives, jobs))
                print(f"{name}: {force} N: {int(sum(fine))} of {len(jobs)}" + (f", and a motor was too weak {100 * np.mean(weak):.1f} % of the time" if MOTORS == "real" else ""), flush=True)

        count("four legs, stands and may not step", "stand", (90, 120, 150), (6.8, 6.9, 7.0), ways, {})
        for what, (name, stands, walks, moments) in robots.items():
            count(f"{name}, stands", what, (150, 180, 210, 240, 270), stands, ways, {})
            count(f"{name}, walks", what, (150, 180, 210, 240, 270), walks, ways, {})
            for more, given in (("", HARD), (", with switches", dict(HARD, switches=True))):
                count(f"{name}{more}, everything is hard", what, (90, 120, 150, 180), moments, more_ways, given)


def varied(seed, friction=0.6, slope=0.0, stairs=None, sink=0.0):
    """The same kind of ground, but another one for each seed, and another robot on it. The controller knows nothing about any of that."""
    rng = np.random.default_rng([seed, 2])
    more = dict(friction=friction * rng.uniform(0.9, 1.1), slope=slope * rng.uniform(0.9, 1.1), sink=sink * rng.uniform(0.9, 1.1), edge=rng.uniform(0.3, 1.0), heading=np.radians(rng.uniform(-15, 15)))
    more |= dict(load=rng.uniform(0, 2), unlike=0.05, late=1, seed=seed)
    if stairs:
        # As somebody built them: the whole flight is a bit different, and each stair is off by up to 5 mm.
        rise, deep = stairs[0] * rng.uniform(0.9, 1.1), stairs[1] * rng.uniform(0.9, 1.1)
        more["stairs"] = flight(rise, deep, more["edge"], 0.005, rng)
    return more


def is_upright(run):
    """Whether it leans over by less than 45° in the last half second. Its height alone does not tell: a robot that lies on its hands may have its pelvis nearly as high as one that stands.
    Before that, it may lean as far as it wants: after a leap down, a G1 can lean over by 65° and still catch itself."""
    end = run[run[:, 0] > run[-1, 0] - 0.5]
    return bool((1 - 2 * (end[:, 5] ** 2 + end[:, 6] ** 2)).min() > 0.7)


def stays_up(job):
    """Whether it is still up at the end, and for how long it was."""
    what, believed, seconds, how, ground, seed = job
    more = varied(seed, **ground)
    if what in BIG:
        # As much of its own weight.
        more["load"] *= 5.25
    if "looks" in how or "sees" in how:
        from mujoco_sight import Sight
        more["sight"] = Sight(seed=seed, foot=dict(walk=0.1, atlas=0.14).get(what, 0.06), head=BIG.get(what, "g1"))
    run = simulate(believed, more.pop("friction"), what, [], seconds, how=also(how), **more)
    is_up = is_upright(run) and run[-1, 0] > seconds - 0.1 and run[-1, 3] - height(run[-1, 1], more["slope"], more.get("stairs"), more["edge"]) > 0.8 * run[0, 3]
    return is_up, run[-1, 0]


def grounds():
    all = {"level": {}}
    all |= {f"{abs(slope)}° {'up' if slope > 0 else 'down'}": dict(slope=slope) for slope in (5, -5, 8, -8, 10, -10, 15, -15)}
    all |= {f"stairs of {100 * abs(rise):.0f} cm, {'up' if rise > 0 else 'down'}": dict(stairs=(rise, 0.3)) for rise in (0.05, -0.05, 0.1, -0.1)}
    all |= {f"friction of {friction}": dict(friction=friction) for friction in (0.3, 0.2, 0.15, 0.1)}
    all |= {f"snow, {100 * sink:.0f} cm": dict(friction=0.4, sink=sink) for sink in (0.01, 0.02, 0.03, 0.04)}
    return all | {"packed snow (friction of 0.2, 1 cm)": dict(friction=0.2, sink=0.01)}


def terrain(which="", believed=0.4, count=8, only=""):
    """How often they are still up after they walked ahead, to the side and round a curve. In snow, they only walk ahead."""
    from multiprocessing import Pool
    with Pool() as pool:
        for what, name in (("trot", "four legs"), ("go2", "go2"), ("walk", "humanoid")):
            everything = [0, 0]
            for ground, more in grounds().items() if name.startswith(which) else ():
                if only not in ground:
                    continue
                jobs = [(what, believed, 7.0 if "sink" in more else 18.0, HOW, more, seed) for seed in range(100, 100 + count)]
                results = pool.map(stays_up, jobs, chunksize=1)
                everything = everything[0] + sum(up for up, _ in results), everything[1] + count
                print(f"{name}, {HOW}, {ground}: {sum(up for up, _ in results)} of {count}, up for {np.mean([seconds for _, seconds in results]):.1f} s", flush=True)
            if everything[1]:
                print(f"{name}, {HOW}, all: {everything[0]} of {everything[1]}")


def record(answers, name, run, parts):
    """Every 40 ms. The controller works in `f32`, so more digits would not mean anything."""
    for part in parts:
        # Those of the robot with four legs, or of the humanoid.
        columns = dict(time=(0, 1), pose=(1, 8), moving=(37, 40), feet=(150, 174), thinks=(174, 184))[part] if name == "walk" else dict(time=(0, 1), wanted=(50, 62), pushes=(63, 75), feet=(75, 87), pose=(1, 8), moving=(20, 23), thinks=(87, 97), torques=(38, 50), turning=(26, 38), gives=(101, 113))[part]
        answers[f"{name}.{part}"] = [float(f"{x:.7g}") for x in np.ravel(run[::20, slice(*columns)])]


if __name__ == "__main__":
    if "--table" in sys.argv:
        sys.exit(table(*sys.argv[2:3]))
    if "--terrain" in sys.argv:
        which = [x for x in sys.argv[2:3] if not x.startswith("-")]
        given = lambda name, usual: type(usual)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else usual
        sys.exit(terrain(*which, believed=given("--assume", 0.4), count=given("--count", 8), only=given("--only", "")))
    answers = Answers("stand", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/stand.txt"
    # It is 0.6. Somebody who is careful, somebody who believes the measurement almost, and somebody who does not care.
    for name, believed in (("careful", 0.3), ("bold", 0.5), ("careless", 5.0)):
        heard = []
        run = simulate(believed, 0.6, heard=heard)
        far = slid(run[:, 75:87].reshape(-1, 4, 3))
        print(f"{name}: {'stands' if run[-1, 0] > SECONDS - 0.01 else 'fell'} after {run[-1, 0]:.1f} s, and a foot slid by up to {1000 * far.max():.0f} mm")
        record(answers, name, run, ("time", "pose", "moving", "wanted", "pushes", "feet", "thinks") if name == "careful" else ("time", "feet"))
        if name == "careful":
            # The first second, so that a test can say the same to the controller again. -1 is for feet that say nothing.
            for part, rows in (("heard", np.nan_to_num(heard[:500], nan=-1)), ("torques", run[:500, 38:50])):
                answers[f"{name}.{part}"] = [float(f"{x:.7g}") for x in np.ravel(rows)]
    # A fall is chaotic, so with another version of MuJoCo, that part may differ.
    answers.save(tolerance=1e-3)

    answers = Answers("trot", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/trot.txt"
    run = simulate(0.3, 0.6, "trot", HARD_SHOVES, 13.5, **HARD)
    print(f"trot: {'fine' if run[-1, 0] > 13.4 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "hard", run, ("time", "pose", "moving", "feet", "pushes", "thinks"))
    answers.save(tolerance=1e-3)

    # The Unitree Go2.
    answers = Answers("go2", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/go2.txt"
    run = simulate(0.3, 0.6, "go2", [], 13.5)
    print(f"go2: {'fine' if run[-1, 0] > 13.4 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "strolls", run, ("time", "pose", "turning", "torques"))
    run = simulate(0.3, 0.6, "go2", HARD_SHOVES, 13.5, **HARD)
    print(f"go2, alone: {'fine' if run[-1, 0] > 13.4 else 'fell'} after {run[-1, 0]:.1f} s")
    record(answers, "alone", run, ("time", "pose", "moving", "thinks", "turning", "torques", "gives"))
    # The same jump, with a controller that does not know its motors and with one that does.
    for name, how in (("naive", "plan:go2.0.44.naive"), ("knows", "motors+plan:go2.0.44.naive")):
        run = simulate(0.4, 0.6, "go2-leap", [], 3, how=how, motors="real")
        print(f"go2 jumps, {name}: it rises by {100 * (run[:, 3].max() - run[0, 3]):.1f} cm")
        record(answers, name, run, ("time", "pose", "turning", "torques", "gives"))
    answers.save(tolerance=1e-3)

    # The Unitree G1.
    answers = Answers("walk", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/walk.txt"
    run = simulate(0.4, 0.6, "walk", [(1.0, 0.1, (0, 150, 0)), (6.0, 0.1, (-150, 0, 0)), (9.0, 0.1, (0, -150, 0)), (13.0, 0.1, (106, 106, 0))], 18, **HARD)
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
