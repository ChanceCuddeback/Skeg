"""How well does the ground in our simulations catch a real robot? 29 landings of Cassie, measured, against MuJoCo.

    pip install mujoco numpy scipy drake
    python py/cassie_landings.py
    python py/cassie_landings.py /tmp/cassie_data /tmp/dairlib/examples/Cassie/urdf/cassie_v2.urdf

Without folders, it loads what it needs into a cache outside of this repo (about 1.5 MB). `docs/real/LANDINGS.md` says what comes out and where the data is from.

Each landing is 50 ms long. The simulation starts from the first measured state, about 5 ms before the first foot touches the ground, and gets the measured torques of the motors. Nothing else holds it
to the measurement, so all that differs afterwards is a mistake of the model, of the ground or of the measurement.

- `--check` looks at one thing after the other that could be read wrongly: axes, the order of the joints, the rods, and the feet.
- `--detail 12` shows one landing over time.
- `--doubts` changes something else in the robot and looks whether another ground is best then.
- `--drake` also runs the landings in Drake, with the numbers of the ground from the paper.
- `--write` writes `examples/ua-legs/tests/reference/cassie.txt`: what Drake says about the forces in this robot at measured states, for a test of `skeg-body`.
"""
import re
import sys
import urllib.request
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from mujoco_robot import describe

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".cache/skeg/cassie"
DATA = "https://raw.githubusercontent.com/DAIRLab/cassie_impact_dataset/fcf6423/jumping_data/data"
MODEL = "https://raw.githubusercontent.com/DAIRLab/dairlib/0364a6f0303f41067793d0b77af2896134fe97aa/examples/Cassie/urdf/cassie_v2.urdf"
COUNT, WINDOW = 29, 0.05

# In the order of the measurement. That is also one in which each joint comes after the one that holds it.
JOINTS = ("hip_roll_left hip_roll_right hip_yaw_left hip_yaw_right hip_pitch_left hip_pitch_right knee_left knee_right knee_joint_left knee_joint_right "
          "ankle_joint_left ankle_joint_right ankle_spring_joint_left toe_left ankle_spring_joint_right toe_right").split()
N = len(JOINTS)
MOTORS = [JOINTS.index(name) for name in "hip_roll_left hip_roll_right hip_yaw_left hip_yaw_right hip_pitch_left hip_pitch_right knee_left knee_right toe_left toe_right".split()]
# From `AddCassieMultibody` in dairlib: the inertia of each rotor in kg m², its gear, and how stiff the leaf springs are, in N m/rad.
ROTORS, GEARS = np.array([61, 61, 61, 61, 365, 365, 365, 365, 4.9, 4.9]) * 1e-6, np.array([25, 25, 25, 25, 16, 16, 16, 16, 50, 50])
SPRINGS = {"knee_joint_left": 1500, "knee_joint_right": 1500, "ankle_spring_joint_left": 1250, "ankle_spring_joint_right": 1250}
# The rod from the thigh to the heel spring closes a loop: its length in m, and for each leg, the joints of both ends and where they are.
ROD = 0.5012
RODS = [(4, (0, 0, 0.045), 12, (0.11877, -0.01, 0)), (5, (0, 0, -0.045), 14, (0.11877, -0.01, 0))]
# What dairlib has instead of a rod that is really stiff.
SOFT = (1e6, 2e3)
# Each foot is a blade that touches the ground with two points.
FEET = [(link, at) for link in (13, 15) for at in ((-0.0457, 0.112, 0), (0.088, 0, 0))]
# MuJoCo has no points, so these are tiny balls.
TINY = 1e-5

# The columns of a measured state: the quaternion (w first) and the place of the pelvis, joints, how the pelvis turns and moves in the axes of the room, and how the joints turn.
TURN, PLACE, ANGLES, TURNS, MOVES, SPEEDS = slice(0, 4), slice(4, 7), slice(7, 23), slice(23, 26), slice(26, 29), slice(29, 45)
# How much each error counts, from the paper (part IV.A.2). Nobody measured how fast the heel springs move.
WEIGHTS = np.r_[np.full(23, 10.0), np.full(3, 5.0), np.full(3, 100.0), np.ones(N)]
for name in JOINTS:
    if name.startswith(("hip_roll", "knee_joint", "toe")):
        WEIGHTS[29 + JOINTS.index(name)] = 0.01
    if name.startswith("ankle_spring"):
        WEIGHTS[29 + JOINTS.index(name)] = 0
# Those that carry the robot: hip pitch, knee and ankle.
CARRY = [29 + i for i, name in enumerate(JOINTS) if name.startswith(("hip_pitch", "knee_left", "knee_right", "ankle_joint"))]

# As in `mujoco_legs.py`: the solver, the friction, and what MuJoCo does with a contact if nobody says anything else.
OURS = dict(ground=(0.02, 1), friction=0.6, step=0.001)
# The same numbers in the other way to write them: how stiff in 1/s² and how damped in 1/s, both with a minus.
# From table VI of the paper.
PAPER = dict(ground=(-1600, -270), friction=0.43, step=0.0005)
PAPER_DRAKE = dict(stiff=9400.0, damped=3.0, friction=0.45)


def fetch(url, to):
    if not to.exists():
        to.parent.mkdir(parents=True, exist_ok=True)
        part = to.with_suffix(".part")
        part.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        part.rename(to)
    return to


def landings(folder=None):
    """For each landing: the times, the torques, and the measured states."""
    if folder:
        folder = Path(folder)
        folder = next((x for x in (folder / "jumping_data/data", folder / "data") if x.is_dir()), folder)
    all = []
    for i in range(COUNT):
        names = [f"{kind}_{i:02d}.npy" for kind in "tux"]
        # Without pickles, a file can only hold numbers.
        t, u, x = (np.load(folder / name if folder else fetch(f"{DATA}/{name}", CACHE / name), allow_pickle=False).astype(float) for name in names)
        assert t.shape == (100,) and u.shape == (100, len(MOTORS)) and x.shape == (100, 45)
        all.append((t, u, x))
    return all


def turned(roll, pitch, yaw):
    """As in a URDF: first about x, then y, then z of the axes that stay."""
    (a, b, c), (d, e, f) = np.cos([roll, pitch, yaw]), np.sin([roll, pitch, yaw])
    return np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]]) @ np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]]) @ np.array([[1, 0, 0], [0, a, -d], [0, d, a]])


def matrix(q):
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, q)
    return out.reshape(3, 3)


def read(path):
    """The robot in our format: a row of 25 numbers for each link and 10 for the pelvis, as `describe` wants them, and the friction of each joint in N m s/rad. What is fixed to a link is a part of it."""
    robot = ElementTree.parse(path).getroot()
    numbers = lambda element, name: np.array(element.get(name, "0 0 0").split(), dtype=float) if element is not None else np.zeros(3)
    parts, joints = {}, {joint.get("name"): joint for joint in robot.findall("joint")}
    for link in robot.findall("link"):
        inertial = link.find("inertial")
        origin, its = inertial.find("origin"), inertial.find("inertia")
        full = np.zeros((3, 3))
        if its is not None:
            for name in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                a, b = ("xyz".index(axis) for axis in name[1:])
                full[a, b] = full[b, a] = float(its.get(name))
        turn = turned(*numbers(origin, "rpy"))
        parts[link.get("name")] = [(float(inertial.find("mass").get("value")), numbers(origin, "xyz"), turn @ full @ turn.T)]
    ends = lambda joint: (joint.find("parent").get("link"), joint.find("child").get("link"))
    for joint in joints.values():
        if joint.get("type") == "fixed":
            holds, held = ends(joint)
            place, turn = numbers(joint.find("origin"), "xyz"), turned(*numbers(joint.find("origin"), "rpy"))
            parts[holds] += [(mass, place + turn @ center, turn @ full @ turn.T) for mass, center, full in parts[held]]

    def together(name):
        mass = sum(part[0] for part in parts[name])
        center = sum(part[0] * part[1] for part in parts[name]) / mass
        full = sum(its + m * ((c - center) @ (c - center) * np.eye(3) - np.outer(c - center, c - center)) for m, c, its in parts[name])
        return np.r_[mass, center, full[[0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]]

    order = {ends(joints[name])[1]: i for i, name in enumerate(JOINTS)}
    rotors = np.zeros(N)
    rotors[MOTORS] = ROTORS * GEARS**2
    links = []
    for name, rotor in zip(JOINTS, rotors):
        joint = joints[name]
        assert np.array_equal(numbers(joint.find("axis"), "xyz"), [0, 0, 1])
        holds, held = ends(joint)
        links.append(np.r_[order.get(holds, -1), 0, numbers(joint.find("origin"), "xyz"), turned(*numbers(joint.find("origin"), "rpy")).ravel(), together(held), rotor])
    return np.array(links), together("pelvis"), np.array([float(joints[name].find("dynamics").get("damping")) for name in JOINTS])


class Cassie:
    """The robot in MuJoCo, with its springs and rods. `ground` is what MuJoCo calls `solref`."""

    def __init__(self, robot, ground=(0.02, 1), friction=0.6, step=0.0005, is_there=True, soft_rods=False):
        links, base, rubs = robot
        text = lambda x: " ".join(map(str, x))
        touch = f'friction="{friction} 0.005 0.0001" solref="{text(ground)}"' + ("" if is_there else ' contype="0" conaffinity="0"')

        def extra(link):
            return ("".join(f'<geom name="foot{i}" type="sphere" size="{TINY}" pos="{text(at)}" mass="0" {touch}/>' for i, (its, at) in enumerate(FEET) if its == link)
                    + "".join(f'<site name="rod{i}{end}" pos="{text(at)}"/>' for i, (a, at_a, b, at_b) in enumerate(RODS) for end, its, at in (("a", a, at_a), ("b", b, at_b)) if its == link))

        # The solver of `mujoco_legs.py`.
        its = describe(links, base, [0, 0, -9.81], extra=extra, world=f'<geom name="floor" type="plane" size="5 5 1" {touch}/>',
                       options=f'timestep="{step}" cone="elliptic" impratio="10" integrator="implicitfast"')
        # A rod is a tendon that cannot get longer or shorter. It has no mass, as in Drake.
        rods = "".join(f'<spatial name="rod{i}"><site site="rod{i}a"/><site site="rod{i}b"/></spatial>' for i in range(2))
        stiff = "".join(f'<tendon tendon1="rod{i}" solref="{2 * step} 1" solimp="0.9999 0.9999 0.001 0.5 2"/>' for i in range(2))
        self.model = model = mujoco.MjModel.from_xml_string(its.replace("</mujoco>", f"<tendon>{rods}</tendon><equality>{stiff}</equality></mujoco>"))
        self.data = mujoco.MjData(model)
        joints = [model.joint(f"j{i}") for i in range(N)]
        self.angles, self.speeds = (np.array([getattr(joint, name)[0] for joint in joints]) for name in ("qposadr", "dofadr"))
        model.dof_damping[self.speeds] = rubs
        for name, stiffness in SPRINGS.items():
            model.jnt_stiffness[model.joint(f"j{JOINTS.index(name)}").id] = stiffness
        model.tendon_length0[:] = ROD
        if soft_rods:
            # As in Drake: a stiff spring with a damper, in N/m and N s/m.
            model.eq_active0[:], model.tendon_stiffness[:], model.tendon_damping[:], model.tendon_lengthspring[:] = 0, *SOFT, ROD
        self.feet = [model.geom(f"foot{i}").id for i in range(len(FEET))]

    def put(self, state):
        """As measured, but for the speed of the heel springs. Nobody measured it, but the rods tell: they do not get longer."""
        model, data = self.model, self.data
        mujoco.mj_resetData(model, data)
        turn = state[TURN] / np.linalg.norm(state[TURN])
        data.qpos[:3], data.qpos[3:7], data.qpos[self.angles] = state[PLACE], turn, state[ANGLES]
        # MuJoCo counts turning about the own axes of the pelvis.
        data.qvel[:3], data.qvel[3:6], data.qvel[self.speeds] = state[MOVES], matrix(turn).T @ state[TURNS], state[SPEEDS]
        mujoco.mj_fwdPosition(model, data)
        for i, (*_, spring, _) in enumerate(RODS):
            ends, slopes = [data.site(f"rod{i}{end}") for end in "ab"], np.zeros((2, 3, model.nv))
            for end, slope in zip(ends, slopes):
                mujoco.mj_jacSite(model, data, slope, None, end.id)
            longer, own = (ends[1].xpos - ends[0].xpos) @ (slopes[1] - slopes[0]), self.speeds[spring]
            data.qvel[own] = 0
            data.qvel[own] = -(longer @ data.qvel) / longer[own]
        mujoco.mj_forward(model, data)

    def state(self):
        q, v = self.data.qpos, self.data.qvel
        return np.r_[q[3:7], q[:3], q[self.angles], matrix(q[3:7]) @ v[3:6], v[:3], v[self.speeds]]

    def falls(self):
        """How fast the center of mass moves up, in m/s."""
        mujoco.mj_subtreeVel(self.model, self.data)
        return self.data.subtree_linvel[self.model.body("base").id][2]

    def foot_speeds(self):
        """Of each point of the feet, in m/s in the axes of the room."""
        out = np.zeros((len(self.feet), 3))
        for i, foot in enumerate(self.feet):
            slope = np.zeros((3, self.model.nv))
            mujoco.mj_jacGeom(self.model, self.data, slope, None, foot)
            out[i] = slope @ self.data.qvel
        return out

    def places(self):
        return self.data.geom_xpos[self.feet].copy()

    def push(self):
        """How hard the ground pushes up, in N."""
        force, up = np.zeros(6), 0.0
        for i in range(self.data.ncon):
            mujoco.mj_contactForce(self.model, self.data, i, force)
            up += (self.data.contact[i].frame.reshape(3, 3).T @ force[:3])[2]
        return up

    def fall(self, landing, watch=None):
        """The states that come out of the measured torques, at the measured times. `watch` is called before each step and may return numbers, which come back as well, at the same times."""
        t, u, x = landing
        self.put(x[0])
        step = self.model.opt.timestep
        times = np.arange(int(np.ceil(t[-1] / step)) + 1) * step
        states, seen = [], []
        for time in times:
            states.append(self.state())
            now = np.searchsorted(t, time + 1e-9, side="right") - 1
            self.data.qfrc_applied[self.speeds[MOTORS]] = u[now]
            if watch:
                mujoco.mj_forward(self.model, self.data)
                seen.append(np.ravel(watch(self)))
            mujoco.mj_step(self.model, self.data)
        at = lambda rows: np.array([np.interp(t, times, column) for column in np.transpose(rows)]).T
        return (at(states), at(seen)) if watch else at(states)


def loss(states, landing):
    """The error of the paper (equation 4), but for each sample on average. Its text says that it is the sum over all 100, but its numbers only fit the average. See the document."""
    return np.sum((states - landing[2]) ** 2 * WEIGHTS) / len(states)


def losses(cassie, all):
    return np.array([loss(cassie.fall(landing), landing) for landing in all])


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def stays(landing):
    """Everything keeps the speed that it has at the beginning."""
    t, _, x = landing
    out = np.repeat(x[:1], len(t), axis=0)
    out[:, 4:23] += t[:, None] * x[0, 26:45]
    turn = np.array([[0, *-x[0, TURNS]]])
    # Half of the turn about the axes of the room, as a quaternion on the left side.
    w, v = x[0, 0], x[0, 1:4]
    out[:, TURN] += 0.5 * t[:, None] * np.r_[turn[0, 1:] @ v, w * x[0, TURNS] + np.cross(x[0, TURNS], v)]
    out[:, TURN] /= np.linalg.norm(out[:, TURN], axis=1, keepdims=True)
    return out


def judge(name, robot, all, how):
    """One row of the table. `how` is the ground, or a function that returns states for a landing."""
    cassie, real = (None if callable(how) else Cassie(robot, **how)), Cassie(robot, is_there=False)
    rows, falls, sinks, pushes = [], [], [], []
    for landing in all:
        watch = lambda its: np.r_[its.falls(), its.places()[:, 2].min(), its.push()]
        states, seen = cassie.fall(landing, watch) if cassie else (how(landing), None)
        off = states - landing[2]
        rows.append([loss(states, landing), rms(off[:, 28]), rms(off[:, TURNS]), rms(off[:, CARRY])])
        ups = []
        for state in (landing[2][-1], states[-1]):
            real.put(state)
            ups.append(real.falls())
        falls.append(ups[1] - ups[0])
        if seen is not None:
            sinks.append(-1000 * seen[:, 1].min())
            pushes.append(seen[:, 2].max())
    rows = np.array(rows)
    more = f" {np.mean(falls):+8.2f} {np.mean(sinks):8.1f} {np.mean(pushes):8.0f}" if sinks else f" {np.mean(falls):+8.2f}"
    print(f"{name:44s} {rows[:, 0].mean():7.1f} {np.median(rows[:, 0]):7.1f} {rows[:, 1].mean():8.3f} {rows[:, 2].mean():8.2f} {rows[:, 3].mean():8.2f}{more}", flush=True)
    return rows[:, 0]


STIFF, DAMPED, ROUGH = (100, 1000, 2500, 6400, 16000), np.geomspace(50, 2000, 17).round().tolist(), (0.3, 0.45, 0.6, 0.9, 1.4)


def grid(robot, all, step, rough=ROUGH, stiff=STIFF):
    """The loss for each kind of ground and each landing."""
    kinds = [(k, b, f) for k in stiff for b in DAMPED for f in rough]
    return kinds, np.array([losses(Cassie(robot, (-k, -b), f, step), all) for k, b, f in kinds])


def tables(robot, all):
    print(f"{'':44s} {'loss':>7s} {'median':>7s} {'pelvis':>8s} {'turning':>8s} {'joints':>8s} {'c.o.m.':>8s} {'deepest':>8s} {'hardest':>8s}")
    print(f"{'':44s} {'':>7s} {'':>7s} {'m/s':>8s} {'rad/s':>8s} {'rad/s':>8s} {'m/s':>8s} {'mm':>8s} {'N':>8s}")
    judge("everything keeps its speed", robot, all, stays)
    judge("no ground", robot, all, dict(is_there=False))
    ours = judge("our ground, as in mujoco_legs.py", robot, all, OURS)
    finer = judge("our ground, steps of 0.5 ms", robot, all, OURS | dict(step=0.0005))
    judge("the ground of the paper", robot, all, PAPER)
    judge("the hardest: nothing bounces or gives way", robot, all, dict(ground=(-2500, -2000), friction=0.6, step=0.0005))
    odd = np.arange(len(all)) % 2 == 1
    for step, before in ((0.0005, finer), (0.001, ours)):
        kinds, table = grid(robot, all, step)
        held, says = np.zeros(len(all)), []
        for test in (odd, ~odd):
            best = np.argmin(table[:, ~test].mean(axis=1))
            held[test] = table[best, test]
            says.append(kinds[best])
        print(f"\nsteps of {1000 * step} ms, fitted on one half and judged on the other: {held.mean():.1f} instead of {before.mean():.1f}, better in {np.sum(held < before)} of {len(all)}")
        print("  fitted on the even and on the odd ones (stiffness, damping, friction):", *says)
        day = np.repeat([0, 1, 2], [10, 14, 5])
        for d in range(3):
            best = np.argmin(table[:, day != d].mean(axis=1))
            print(f"  day {d + 1}, fitted on the other two: {table[best, day == d].mean():.1f} instead of {before[day == d].mean():.1f}, with {kinds[best]}")
        rng, picks = np.random.default_rng(0), []
        for _ in range(2000):
            picks.append(kinds[np.argmin(table[:, rng.integers(0, len(all), size=len(all))].mean(axis=1))])
        picks = np.array(picks)
        print("  if other landings had been measured (bootstrap), the best numbers, 5 %, 50 % and 95 %:", *(f"{name} {np.percentile(x, (5, 50, 95)).round(2)}" for name, x in zip(("stiffness", "damping", "friction"), picks.T)))
        best = np.argmin(table.mean(axis=1))
        print(f"  on all: {kinds[best]}, {table[best].mean():.1f}")
        if step == 0.0005:
            keep = [i for i, (k, _, f) in enumerate(kinds) if k == 2500 and f == 0.6]
            print("  only the damping changes, stiffness 2500 and friction 0.6:", *(f"{kinds[i][1]:.0f}: {table[i].mean():.1f}" for i in keep))
            keep = [i for i, (k, b, _) in enumerate(kinds) if k == 2500 and b == DAMPED[np.argmin(np.abs(np.array(DAMPED) - 250))]]
            print("  only the friction changes:", *(f"{kinds[i][2]}: {table[i].mean():.1f}" for i in keep))
            keep = [i for i, (_, b, f) in enumerate(kinds) if f == 0.6 and b == DAMPED[np.argmin(np.abs(np.array(DAMPED) - 250))]]
            print("  only the stiffness changes:", *(f"{kinds[i][0]}: {table[i].mean():.1f}" for i in keep))
    print()
    judge("our ground with a damping of 250", robot, all, dict(ground=(-2500, -250), friction=0.6, step=0.001))
    # The usual way to write it: how long it takes in s, and 1 for as fast as possible without a bounce.
    for seconds in (0.03, 0.02, 0.012, 0.008, 0.006, 0.004):
        judge(f'solref="{seconds} 1", steps of 1 ms', robot, all, dict(ground=(seconds, 1), friction=0.6, step=0.001))
    print("\nif the feet had been higher or lower than the authors say (steps of 0.5 ms, stiffness 2500, friction 0.6):")
    for off in (-0.006, -0.003, 0.003, 0.006):
        moved = [(t, u, x + off * (np.arange(45) == 6)) for t, u, x in all]
        kinds, table = grid(robot, moved, 0.0005, (0.6,), (2500,))
        table = table.mean(axis=1)
        print(f"  {1000 * off:+.0f} mm: ours {losses(Cassie(robot, (0.02, 1)), moved).mean():.1f}, best damping {kinds[np.argmin(table)][1]:.0f} with {table.min():.1f}", flush=True)


def doubts(robot, all):
    """Something else than the ground may be wrong, too. Which ground is best then, and how fast is the center of mass at the end, compared to the measurement?"""
    real = Cassie(robot, is_there=False)

    def run(damped, torques=1.0, springs=1.0, rubs=1.0, rotors=1.0, sticks=0.0, late=0):
        cassie = Cassie(robot, (-2500, -damped), 0.6)
        model = cassie.model
        model.jnt_stiffness[:] *= springs
        model.dof_damping[:] *= rubs
        model.dof_armature[:] *= rotors
        model.dof_frictionloss[cassie.speeds[MOTORS]] = sticks
        worst, ups = [], []
        for t, u, x in all:
            states = cassie.fall((t, torques * np.r_[np.repeat(u[:1], late, axis=0), u[: len(u) - late]], x))
            worst.append(loss(states, (t, u, x)))
            for state, sign in ((states[-1], 1), (x[-1], -1)):
                real.put(state)
                ups.append(sign * real.falls())
        return np.mean(worst), 2 * np.mean(ups)

    dampings = (100, 160, 200, 250, 320, 400, 630)
    print(f"{'the loss, for a damping of':44s}" + "".join(f"{b:7d}" for b in dampings) + "   c.o.m. too fast up by, m/s")
    for name, more in (("as in dairlib", {}), ("torques of 80 %", dict(torques=0.8)), ("springs of 70 %", dict(springs=0.7)), ("springs of 150 %", dict(springs=1.5)), ("no friction in the joints", dict(rubs=0.0)),
                       ("three times as much", dict(rubs=3.0)), ("stiction of 8 N m in the motors", dict(sticks=8.0)), ("rotors of 130 %", dict(rotors=1.3)), ("torques 2 ms later", dict(late=4)), ("torques 4 ms later", dict(late=8))):
        found = np.array([run(b, **more) for b in dampings])
        print(f"{name:44s}" + "".join(f"{x:7.1f}" for x in found[:, 0]) + f"   {found[np.argmin(found[:, 0]), 1]:+.2f}", flush=True)


def check(robot, all):
    """Could we have read something wrongly? Each line compares two things that do not know of each other."""
    real = Cassie(robot, is_there=False)
    world, own, moves, moves_own, joints, rods = [], [], [], [], [], []
    for t, _, x in all:
        rate = lambda y: np.gradient(y, t, axis=0)
        q, change = x[:, TURN], rate(x[:, TURN])
        turning = 2 * np.array([d[1:] * a[0] - d[0] * a[1:] - np.cross(d[1:], a[1:]) for a, d in zip(q, change)])
        turns = np.array([matrix(a) for a in q])
        back = lambda v: np.einsum("tji,tj->ti", turns, v)
        world.append(rms(turning - x[:, TURNS]))
        own.append(rms(back(turning) - x[:, TURNS]))
        moves.append(rms(rate(x[:, PLACE]) - x[:, MOVES]))
        moves_own.append(rms(back(rate(x[:, PLACE])) - x[:, MOVES]))
        joints.append([np.sum(a * b) / max(np.sum(b * b), 1e-12) for a, b in zip(rate(x[:, ANGLES]).T, x[:, SPEEDS].T)])
        for state in x[::9]:
            real.put(state)
            rods.append(real.data.ten_length.copy())
    print(f"how the pelvis turns, against its quaternion: off by {np.median(world):.2f} rad/s in the axes of the room, by {np.median(own):.2f} in its own")
    print(f"how it moves, against its place: off by {np.median(moves):.3f} m/s in the axes of the room, by {np.median(moves_own):.3f} in its own")
    print("measured angles, turned into speeds, over measured speeds (0 where nobody measured any):", dict(zip(JOINTS, np.median(joints, axis=0).round(2).tolist())))
    print(f"the rods, from the measured angles: {1000 * np.min(rods):.2f} to {1000 * np.max(rods):.2f} mm, and they should have {1000 * ROD:.2f}")
    swapped = []
    for _, _, x in all:
        other = x[0].copy()
        other[[7 + 13, 7 + 14]] = other[[7 + 14, 7 + 13]]
        real.put(other)
        swapped.append(real.data.ten_length.copy())
    print(f"  with toe_left and ankle_spring_joint_right swapped: {1000 * np.min(swapped):.0f} to {1000 * np.max(swapped):.0f} mm")
    before, after, lowest = [], [], []
    for t, _, x in all:
        heights, speeds = [], []
        for state in x:
            real.put(state)
            heights.append(real.places()[:, 2])
            speeds.append(real.foot_speeds())
        heights, speeds = np.array(heights), np.array(speeds)
        # The point that comes down first, as it falls and in the last 20 ms.
        first = np.argmin(heights[:15].min(axis=0))
        before.append(np.abs(speeds[:5, first, 2]).mean())
        after.append(np.abs(speeds[-40:, first, 2]).mean())
        lowest.append(1000 * heights.min())
    print(f"the point of a foot that lands first moves down with {np.mean(before):.2f} m/s, and up or down with {np.mean(after):.2f} m/s in the last 20 ms")
    print(f"the lowest that any point gets, from the measured state: {np.mean(lowest):.1f} mm on average, {np.min(lowest):.1f} to {np.max(lowest):.1f}")


def detail(robot, landing):
    t, _, x = landing
    real, runs = Cassie(robot, is_there=False), {}
    watch = lambda its: np.r_[its.places()[:, 2].min(), its.push()]
    for name, how in (("ours", OURS), ("damping 250", dict(ground=(-2500, -250), friction=0.6, step=0.0005))):
        runs[name] = Cassie(robot, **how).fall(landing, watch)
    low, ups = [], {name: [] for name in ("real", *runs)}
    for k in range(len(t)):
        real.put(x[k])
        low.append(real.places()[:, 2].min())
        for name, state in (("real", x[k]), *((name, states[k]) for name, (states, _) in runs.items())):
            real.put(state)
            ups[name].append(real.falls())
    print(f"{'ms':>5s} | {'lowest foot, mm':>26s} | {'center of mass, m/s up':>26s} | {'pelvis, m/s up':>26s} | {'left knee, rad/s':>26s} | {'push, N':>14s}")
    print(" " * 5 + (" | " + "".join(f"{name[:8]:>9s}" for name in ("real", *runs))) * 4)
    for k in range(0, len(t), 5):
        row = lambda first, others: " | " + "".join(f"{value:9.2f}" for value in (first, *others))
        print(f"{1000 * t[k]:5.1f}" + row(1000 * low[k], [1000 * seen[k, 0] for _, seen in runs.values()]) + row(ups["real"][k], [ups[name][k] for name in runs])
              + row(x[k, 28], [states[k, 28] for states, _ in runs.values()]) + row(x[k, 35], [states[k, 35] for states, _ in runs.values()])
              + " | " + "".join(f"{seen[k, 1]:7.0f}" for _, seen in runs.values()))


def in_drake(path, step, stiff=None, damped=0.0, friction=0.0, is_there=True):
    """The robot as the authors of the paper made it: Drake reads the original description, and the springs, rods and rotors come from dairlib. Without `stiff`, it is only the tree, without a ground, springs and rods."""
    from pydrake.geometry import AddContactMaterial, HalfSpace, ProximityProperties, Sphere
    from pydrake.math import RigidTransform
    from pydrake.multibody.parsing import Parser
    from pydrake.multibody.plant import AddMultibodyPlantSceneGraph, CoulombFriction, DiscreteContactApproximation
    from pydrake.multibody.tree import JointActuatorIndex, RevoluteSpring
    from pydrake.systems.framework import DiagramBuilder

    text = Path(path).read_text()
    for name in ("visual", "collision", "force_element"):
        text = re.sub(rf"<{name}\b.*?</{name}>", "", text, flags=re.S)
    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, step)
    Parser(plant).AddModelsFromString(text, "urdf")
    for i, (rotor, gear) in enumerate(zip(ROTORS, GEARS)):
        motor = plant.get_joint_actuator(JointActuatorIndex(i))
        assert motor.name() == f"{JOINTS[MOTORS[i]]}_motor"
        motor.set_default_rotor_inertia(rotor)
        motor.set_default_gear_ratio(gear)
    if stiff:
        # The paper used TAMSI, which Drake does not have any more. This one follows the same law.
        plant.set_discrete_contact_approximation(DiscreteContactApproximation.kLagged)
        for name, stiffness in SPRINGS.items():
            plant.AddForceElement(RevoluteSpring(plant.GetJointByName(name), 0, stiffness))
        for side, (_, on_thigh, _, on_spring) in zip(("left", "right"), RODS):
            plant.AddDistanceConstraint(plant.GetBodyByName(f"heel_spring_{side}"), on_spring, plant.GetBodyByName(f"thigh_{side}"), on_thigh, ROD, *SOFT)

        def rough():
            # Two equal springs in a row are half as stiff.
            its = ProximityProperties()
            AddContactMaterial(damped, 2 * stiff, CoulombFriction(friction, friction), its)
            return its

        if is_there:
            plant.RegisterCollisionGeometry(plant.world_body(), RigidTransform(), HalfSpace(), "floor", rough())
        for i, (link, at) in enumerate(FEET if is_there else ()):
            plant.RegisterCollisionGeometry(plant.GetBodyByName(JOINTS[link]), RigidTransform(np.array(at)), Sphere(TINY), f"foot{i}", rough())
    plant.Finalize()
    return builder.Build(), plant


def set_drake(plant, context, state):
    from pydrake.common.eigen_geometry import Quaternion
    from pydrake.math import RigidTransform
    from pydrake.multibody.math import SpatialVelocity
    pelvis = plant.GetBodyByName("pelvis")
    plant.SetFreeBodyPose(context, pelvis, RigidTransform(Quaternion(state[TURN] / np.linalg.norm(state[TURN])), state[PLACE]))
    plant.SetFreeBodySpatialVelocity(context, pelvis, SpatialVelocity(state[TURNS], state[MOVES]))
    for name, angle, speed in zip(JOINTS, state[ANGLES], state[SPEEDS]):
        plant.GetJointByName(name).set_angle(context, angle)
        plant.GetJointByName(name).set_angular_rate(context, speed)


def falls_in_drake(path, robot, all, step=0.0005, **how):
    """What comes out of the measured torques in Drake, at the measured times."""
    from pydrake.systems.analysis import Simulator
    diagram, plant = in_drake(path, step, **PAPER_DRAKE, **how)
    pelvis, joints, start = plant.GetBodyByName("pelvis"), [plant.GetJointByName(name) for name in JOINTS], Cassie(robot)
    out = []
    for landing in all:
        t, u, x = landing
        simulator = Simulator(diagram)
        context = plant.GetMyMutableContextFromRoot(simulator.get_mutable_context())
        # With the same speeds of the heel springs.
        start.put(x[0])
        set_drake(plant, context, start.state())
        times, states = np.arange(int(np.ceil(t[-1] / step)) + 1) * step, []
        for time in times:
            pose, speed = plant.EvalBodyPoseInWorld(context, pelvis), plant.EvalBodySpatialVelocityInWorld(context, pelvis)
            turn = pose.rotation().ToQuaternion().wxyz()
            states.append(np.r_[turn * np.sign(turn @ x[0, TURN]), pose.translation(), [joint.get_angle(context) for joint in joints],
                                speed.rotational(), speed.translational(), [joint.get_angular_rate(context) for joint in joints]])
            plant.get_actuation_input_port().FixValue(context, u[np.searchsorted(t, time + 1e-9, side="right") - 1])
            simulator.AdvanceTo(time + step)
        out.append(np.array([np.interp(t, times, column) for column in np.transpose(states)]).T)
    return out


def write(path, robot, all):
    """The links as we read them, and which forces Drake finds for them at measured states of ten landings, half of them in the air and half on the ground, with made up accelerations.
    Only the tree: no rods, springs, friction or ground."""
    from common import Answers
    from pydrake.multibody.tree import MultibodyForces
    diagram, plant = in_drake(path, 0.0)
    context = plant.GetMyMutableContextFromRoot(diagram.CreateDefaultContext())
    rng, start = np.random.default_rng(1), Cassie(robot)
    order = [plant.GetJointByName(name).velocity_start() for name in JOINTS]
    kept = {name: [] for name in ("place", "turn", "q", "v", "a", "forces", "center")}
    rubs = robot[2]
    for i in range(10):
        start.put(all[3 * i % COUNT][2][0 if i % 2 else 60])
        state = start.state()
        set_drake(plant, context, state)
        its, a = matrix(state[TURN]), 50 * rng.normal(size=6 + N)
        # Ours: the base moves in the axes of the room and turns about its own axes, and so do forces.
        faster = np.zeros(plant.num_velocities())
        faster[:3], faster[3:6], faster[order] = its @ a[3:6], a[:3], a[6:]
        none = MultibodyForces(plant)
        plant.CalcForceElementsContribution(context, none)
        # Drake counts the friction of the joints as such a force. It is not a part of the tree.
        found = plant.CalcInverseDynamics(context, faster, none)
        forces = np.r_[found[3:6], its.T @ found[:3], found[order] - rubs * state[SPEEDS]]
        row = dict(place=state[PLACE], turn=state[TURN], q=state[ANGLES], v=np.r_[state[MOVES], its.T @ state[TURNS], state[SPEEDS]], a=a, forces=forces, center=plant.CalcCenterOfMassPositionInWorld(context))
        for name, value in row.items():
            kept[name].append(np.ravel(value))
    answers = Answers("cassie", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/cassie.txt"
    answers["links"], answers["base"] = robot[0], robot[1]
    answers.update({name: np.array(rows) for name, rows in kept.items()})
    answers.save(tolerance=1e-9)


if __name__ == "__main__":
    given = [x for i, x in enumerate(sys.argv[1:], 1) if not x.startswith("-") and sys.argv[i - 1] != "--detail"]
    ALL = landings(given[0] if given else None)
    PATH = given[1] if len(given) > 1 else fetch(MODEL, CACHE / "cassie_v2.urdf")
    ROBOT = read(PATH)
    np.set_printoptions(linewidth=200, suppress=True)
    if "--write" in sys.argv:
        # With `--check` as well, it only compares.
        write(PATH, ROBOT, ALL)
    elif "--check" in sys.argv:
        check(ROBOT, ALL)
    elif "--detail" in sys.argv:
        detail(ROBOT, ALL[int(sys.argv[sys.argv.index("--detail") + 1])])
    elif "--drake" in sys.argv:
        its = np.array([loss(states, landing) for states, landing in zip(falls_in_drake(PATH, ROBOT, ALL), ALL)])
        print(f"Drake, with the ground of the paper: {its.mean():.1f} (median {np.median(its):.1f})")
        its = losses(Cassie(ROBOT, **PAPER), ALL)
        print(f"MuJoCo, with the ground of the paper: {its.mean():.1f} (median {np.median(its):.1f})")
        # The robot alone. Drake also stops joints at their ends, and MuJoCo does not here, so only the first 25 ms.
        soft = Cassie(ROBOT, step=1e-4, is_there=False, soft_rods=True)
        off = np.array([np.abs(states - soft.fall(landing))[:50, 23:] for states, landing in zip(falls_in_drake(PATH, ROBOT, ALL, 1e-4, is_there=False), ALL)])
        print(f"without ground, both differ by at most {off[:, :, :3].max():.3f} rad/s and {off[:, :, 3:6].max():.4f} m/s in how the pelvis moves, and in the joints by {off[:, :, 6:].max():.2f} rad/s, but in half of the landings by less than {np.median(off[:, :, 6:].max(axis=(1, 2))):.2f}")
        print(f"  the joints turn with up to {max(np.abs(x[:50, SPEEDS]).max() for _, _, x in ALL):.0f} rad/s in the measurement")
    elif "--doubts" in sys.argv:
        doubts(ROBOT, ALL)
    else:
        tables(ROBOT, ALL)
