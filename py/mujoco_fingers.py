"""A humanoid finds something on a table, walks to it, picks it up with the fingers of its right hand and walks away with it, in MuJoCo.

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_fingers.py --count 20
    MUJOCO_GL=egl python py/mujoco_fingers.py --film mujoco_menagerie/unitree_g1/g1_with_hands.xml --seed 3

**It only has its own sensors,** as in `mujoco_carry.py`. Its fingers only know how far each joint is bent, how fast that changes, and the currents of their motors. No two runs are the same: another thing, somewhere else, on another table.

The hands are in `g1_fingers.txt`: `python py/mujoco_fingers.py --shapes mujoco_menagerie/unitree_g1` writes that. They are the ones with three fingers and seven motors that Unitree sells for the G1 (Dex3).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from mujoco_carry import HANDS, HARD, draw
from mujoco_legs import ROOT, Stage, simulate
from mujoco_sight import Sight

SECONDS = 32
HAND = Path(__file__).parent / "g1_fingers.txt"
FINGERS = [f"{finger}_{i}" for finger, count in (("thumb", 3), ("middle", 2), ("index", 2)) for i in range(count)]
# What fingers hit: only things and the floor or a table. They go through each other and the rest of the robot.
TOUCHES = 'contype="4" conaffinity="0"'


def points_around(points, count=60):
    """Those of the points that are furthest out."""
    z = 1 - (2 * np.arange(count) + 1) / count
    angle = np.arange(count) * np.pi * (3 - np.sqrt(5))
    ways = np.c_[np.sqrt(1 - z * z) * np.cos(angle), np.sqrt(1 - z * z) * np.sin(angle), z]
    return points[np.unique(np.argmax(points @ ways.T, axis=0))]


def shapes(folder):
    """Writes down the right hand: its palm in the axes of the last link of the arm, and each finger."""
    model = mujoco.MjModel.from_xml_path(str(Path(folder) / "g1_with_hands.xml"))

    def hull(body):
        for geom in np.flatnonzero((model.geom_bodyid == body.id) & (model.geom_contype > 0)):
            turn = np.zeros(9)
            mujoco.mju_quat2Mat(turn, model.geom_quat[geom])
            mesh = model.geom_dataid[geom]
            if mesh < 0:
                points = np.array(list(np.ndindex(2, 2, 2))) * 2.0 - 1
                points = points * model.geom_size[geom]
            else:
                if "wrist" in model.mesh(mesh).name:
                    continue
                points = model.mesh_vert[model.mesh_vertadr[mesh] :][: model.mesh_vertnum[mesh]]
            return points_around(model.geom_pos[geom] + points @ turn.reshape(3, 3).T)

    row = lambda *numbers: " ".join(f"{x:.6g}" for x in np.concatenate([np.ravel(x) for x in numbers]))
    palm = model.body("right_wrist_yaw_link")
    rows = [
        "# py/mujoco_fingers.py wrote this from the Unitree G1 with hands in MuJoCo Menagerie. In m, kg, rad and N m.",
        "# palm: mass, center, turn of its axes, inertia about these",
        "palm " + row(palm.mass, palm.ipos, palm.iquat, palm.inertia),
        "palm.shape " + row(hull(palm)),
        "# each joint: the same, and then its place on the one before, its axis, how far it goes, and how strong it is",
    ]
    for name in FINGERS:
        body, joint = model.body(f"right_hand_{name}_link"), model.joint(f"right_hand_{name}_joint")
        rows.append(f"{name} " + row(body.mass, body.ipos, body.iquat, body.inertia, body.pos, joint.axis, joint.range, model.actuator(f"right_hand_{name}_joint").forcerange[1]))
        rows.append(f"{name}.shape " + row(hull(body)))
    HAND.write_text("\n".join(rows) + "\n")


class Hand:
    """The fingers of the right hand, as parts of a model for MuJoCo."""

    def __init__(self):
        rows = [line.split() for line in HAND.read_text().splitlines() if line[0] != "#"]
        self.rows = {name: np.array(numbers, dtype=float) for name, *numbers in rows}
        self.strongest = np.array([self.rows[name][19] for name in FINGERS])
        text = lambda x: " ".join(f"{x:.6g}" for x in np.ravel(x))
        self.assets = "".join(f'<mesh name="{name}" vertex="{text(self.rows[f"{name}.shape"])}"/>' for name in ["palm", *FINGERS])

        def body(name):
            mass, center, turn, inertia, place, axis, ends = np.split(self.rows[name][:19], [1, 4, 8, 11, 14, 17])
            finger, i = name.split("_")
            after = f"{finger}_{int(i) + 1}"
            return (f'<body name="{name}" pos="{text(place)}"><inertial pos="{text(center)}" quat="{text(turn)}" mass="{text(mass)}" diaginertia="{text(inertia)}"/>'
                    f'<joint name="{name}" axis="{text(axis)}" range="{text(ends)}" limited="true" armature="0.01" frictionloss="0.3"/>'
                    f'<geom name="{name}" type="mesh" mesh="{name}" mass="0" friction="0.8" {TOUCHES}/>{body(after) if after in FINGERS else ""}</body>')

        self.fingers = f'<geom name="palm" type="mesh" mesh="palm" mass="0" friction="0.8" {TOUCHES}/>' + "".join(body(f"{finger}_0") for finger in ("thumb", "middle", "index"))

    def begin(self, model):
        joints = [model.joint(name) for name in FINGERS]
        self.positions, self.order = np.array([j.qposadr[0] for j in joints]), np.array([j.dofadr[0] for j in joints])


class Table(Stage):
    """A table with something upright on it, another one for each seed. And the robot has fingers on its right hand."""

    def __init__(self, seed):
        rng = np.random.default_rng([seed, 5])
        self.hand = Hand()
        self.hands, self.assets = HANDS.read_text().splitlines()[1:2], self.hand.assets
        self.is_round = rng.random() < 0.6
        # Half of its width, and its height.
        self.half, self.tall = rng.uniform(0.02, 0.036), rng.uniform(0.1, 0.22)
        self.mass, self.friction = rng.uniform(0.1, 0.6), rng.uniform(0.4, 0.9)
        self.far, self.high = rng.uniform(0.6, 1.0), rng.uniform(0.65, 0.85)
        turn = rng.uniform(-np.pi, np.pi) / 2
        self.start = np.array([self.far + self.half + rng.uniform(0.02, 0.12), rng.uniform(-0.2, 0.2), self.high + self.tall / 2])
        self.shape = ("cylinder", [self.half, self.tall / 2]) if self.is_round else ("box", [0.9 * self.half, 0.9 * self.half, self.tall / 2])
        text = lambda x: " ".join(map(str, x))
        hit = 'contype="1" conaffinity="5"'
        legs = "".join(f'<geom type="box" size="0.02 0.02 {self.high / 2 - 0.02}" pos="{self.far + x} {y} {self.high / 2 - 0.02}" friction="0.6"/>' for x in (0.04, 0.56) for y in (-0.55, 0.55))
        self.world = f'<geom name="table" type="box" size="0.3 0.6 0.02" pos="{self.far + 0.3} 0 {self.high - 0.02}" friction="0.6" {hit}/>' + legs
        self.things = (f'<body name="thing" pos="{text(self.start)}" quat="{np.cos(turn / 2)} 0 0 {np.sin(turn / 2)}"><freejoint name="thing"/>'
                       f'<geom name="thing" type="{self.shape[0]}" size="{text(self.shape[1])}" mass="{self.mass}" friction="{self.friction} 0.005 0.0001" priority="1" condim="4" solref="{HARD} 1" {hit}/></body>')
        self.rows, self.told, self.pulls = [], [], np.zeros(len(FINGERS))
        self.noise = np.random.default_rng([seed, 6])
        self.offsets = self.noise.normal(size=len(FINGERS)) * 0.01

    def inside(self, link):
        return self.hand.fingers if link == 28 else ""

    def begin(self, robot):
        self.robot = robot
        self.hand.begin(robot.model)
        self.thing = robot.model.joint("thing").qposadr[0]

    def tell(self, control, late):
        data, n = self.robot.data, len(FINGERS)
        bent = data.qpos[self.hand.positions] + self.offsets + 0.002 * self.noise.normal(size=n)
        self.told.append(np.r_[bent, data.qvel[self.hand.order] + 0.05 * self.noise.normal(size=n)])
        control.program.stdin.write("fingers " + " ".join(f"{x:.6g}" for x in self.told[max(len(self.told) - 1 - late, 0)]) + "\n")

    def look(self, time, answer):
        self.pulls = np.clip(answer[-len(FINGERS) :], -self.hand.strongest, self.hand.strongest)
        data = self.robot.data
        self.rows.append(np.r_[time, data.qpos[self.thing :][:7], data.qpos[:7], data.qpos[self.robot.positions], data.qpos[self.hand.positions]])

    def push(self):
        self.robot.data.qfrc_applied[self.hand.order] = self.pulls

    def held(self):
        """Whether the thing is in the hand at the end, and away from where it was."""
        last = np.array(self.rows[-1])
        return bool(last[3] > 0.5 and np.linalg.norm(last[1:3] - self.start[:2]) > 0.3 and np.linalg.norm(last[1:3] - last[8:10]) < 0.7)


def run(seed, seconds=SECONDS):
    stage = Table(seed)
    return stage, simulate(0.4, 0.6, "pick", [], seconds, how="feels+sees", late=1, unlike=0.05, seed=seed, sight=Sight(seed=seed, foot=0.1), stage=stage)


def film(seed, looks):
    """The run as it was, with the robot as it looks in MuJoCo Menagerie."""
    stage, _ = run(seed)
    return show(stage, looks, ROOT / "output/fingers.mp4")


def show(stage, looks, out, follows=False):
    """Writes a video of what a table remembers."""
    model = mujoco.MjModel.from_xml_path(looks)
    names = [model.joint(i).name for i in range(1, model.njnt)]
    kind = mujoco.mjtGeom.mjGEOM_CYLINDER if stage.is_round else mujoco.mjtGeom.mjGEOM_BOX
    size = [*stage.shape[1], 0, 0][:3]
    # First its body, and then the fingers of its right hand.
    joints = [name for name in names if "hand" not in name] + [f"right_hand_{name}_joint" for name in FINGERS]
    return draw(stage, looks, out, (kind, size), joints, close=2.0, follows=follows)


def judge(seed):
    stage, rows = run(seed)
    up = rows[-1, 0] > SECONDS - 0.1 and rows[-1, 3] > 0.6
    return seed, up, stage.held() and up, rows[-1, 0], stage


if __name__ == "__main__":
    given = lambda name, usual: type(usual)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else usual
    if "--shapes" in sys.argv:
        sys.exit(shapes(given("--shapes", "")))
    if "--film" in sys.argv:
        sys.exit(print(film(given("--seed", 300), given("--film", ""))))
    with Pool() as pool:
        results = pool.map(judge, range(given("--from", 100), given("--from", 100) + given("--count", 20)), chunksize=1)
    for seed, up, held, until, stage in results:
        what = "round" if stage.is_round else "square"
        print(f"{seed}: {'carries it' if held else 'does not' if up else f'FELL after {until:.1f} s'}; {what}, {1000 * stage.mass:.0f} g, {200 * stage.half:.1f} x {100 * stage.tall:.0f} cm, friction {stage.friction:.2f}, table {100 * stage.high:.0f} cm")
    print(f"carried: {sum(held for _, _, held, *_ in results)} of {len(results)}, and up at the end: {sum(up for _, up, *_ in results)}")
