"""A humanoid finds a box on a table, walks to it, lifts it between its hands and walks away with it, in MuJoCo.

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_carry.py --count 20
    MUJOCO_GL=egl python py/mujoco_carry.py --film mujoco_menagerie/unitree_g1/g1.xml --seed 3

**It only has its own sensors,** as in `mujoco_legs.py`, and its feet and hands have no sensors. No two runs are the same: how far away the table is, how high, how the box lies on it, how large, how heavy and how slippery it is. The controller
(`examples/ua-legs/src/carry.rs`) knows nothing about that.

The shapes of its hands are in `g1_hands.txt`: `python py/mujoco_carry.py --shapes mujoco_menagerie/unitree_g1` writes that.
"""
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from mujoco_legs import ROOT, Stage, simulate
from mujoco_sight import Sight

HANDS = Path(__file__).parent / "g1_hands.txt"
SECONDS = 32
# How fast MuJoCo stops something that slides although it should not, in s. It leaves out how contacts speed up in a hand that turns, so there, things always slide a bit, however hard somebody holds them.
# With the usual 0.02, that was 1 cm in 2 s while the robot walked, with 0.01 3 mm, and with 0.005 less than 1 mm.
HARD = 0.004


class Table(Stage):
    """A table with a box on it, another one for each seed."""

    def __init__(self, seed):
        rng = np.random.default_rng([seed, 3])
        self.hands = HANDS.read_text().splitlines()[1:]
        self.size = np.array([rng.uniform(0.15, 0.28), rng.uniform(0.2, 0.36), rng.uniform(0.14, 0.26)])
        self.mass, self.friction = rng.uniform(0.5, 3.0), rng.uniform(0.4, 0.8)
        # How far the table is away, how high, where the box is on it, and how it is turned there.
        self.far, self.high = rng.uniform(0.6, 1.0), rng.uniform(0.65, 0.85)
        self.turn = np.radians(rng.uniform(-15, 15))
        inwards = self.size[0] / 2 * np.cos(self.turn) + self.size[1] / 2 * abs(np.sin(self.turn)) + rng.uniform(0.01, 0.06)
        place = np.array([self.far + inwards, rng.uniform(-0.15, 0.15), self.high + self.size[2] / 2])
        half = " ".join(map(str, self.size / 2))
        legs = "".join(f'<geom type="box" size="0.02 0.02 {self.high / 2 - 0.02}" pos="{self.far + x} {y} {self.high / 2 - 0.02}" friction="0.6"/>' for x in (0.04, 0.56) for y in (-0.55, 0.55))
        self.world = f'<geom name="table" type="box" size="0.3 0.6 0.02" pos="{self.far + 0.3} 0 {self.high - 0.02}" friction="0.6"/>' + legs
        # The friction of the box counts, whatever touches it.
        self.things = (f'<body name="box" pos="{" ".join(map(str, place))}" quat="{np.cos(self.turn / 2)} 0 0 {np.sin(self.turn / 2)}"><freejoint name="box"/>'
                       f'<geom name="box" type="box" size="{half}" mass="{self.mass}" friction="{self.friction} 0.005 0.0001" priority="1" condim="4" solref="{HARD} 1" rgba="0.8 0.5 0.2 1"/></body>')
        self.start, self.rows = place, []

    def begin(self, robot):
        self.robot = robot
        self.box = robot.model.joint("box").qposadr[0]

    def look(self, time, answer):
        self.rows.append(np.r_[time, self.robot.data.qpos[self.box :][:7], self.robot.data.qpos[:7], self.robot.data.qpos[self.robot.positions]])

    def held(self):
        """Whether the box is off the table and off the floor at the end, and away from where it was."""
        last = np.array(self.rows[-1])
        return bool(last[3] > 0.5 and np.linalg.norm(last[1:3] - self.start[:2]) > 0.3 and np.linalg.norm(last[1:3] - last[8:10]) < 0.7)


def run(seed, seconds=SECONDS, how="feels+sees"):
    stage = Table(seed)
    run = simulate(0.4, 0.6, "carry", [], seconds, how=how, late=1, unlike=0.05, seed=seed, sight=Sight(seed=seed, foot=0.1), stage=stage)
    return stage, run


def judge(seed):
    stage, run_ = run(seed)
    rows = np.array(stage.rows)
    up = run_[-1, 0] > SECONDS - 0.1 and run_[-1, 3] > 0.6
    return seed, up, stage.held() and up, rows[:, 3].max() - stage.start[2], run_[-1, 0], stage


def shapes(folder):
    """The hands of rubber as points around them, in the axes of the last links of both arms."""
    model = mujoco.MjModel.from_xml_path(str(Path(folder) / "g1.xml"))
    count = 60
    z = 1 - (2 * np.arange(count) + 1) / count
    angle = np.arange(count) * np.pi * (3 - np.sqrt(5))
    ways = np.c_[np.sqrt(1 - z * z) * np.cos(angle), np.sqrt(1 - z * z) * np.sin(angle), z]
    rows = []
    for geom in range(model.ngeom):
        mesh = model.geom_dataid[geom]
        if mesh < 0 or "rubber_hand" not in model.mesh(mesh).name:
            continue
        points, turn = model.mesh_vert[model.mesh_vertadr[mesh] :][: model.mesh_vertnum[mesh]], np.zeros(9)
        mujoco.mju_quat2Mat(turn, model.geom_quat[geom])
        points = model.geom_pos[geom] + points @ turn.reshape(3, 3).T
        kept = points[np.unique(np.argmax(points @ ways.T, axis=0))]
        rows.append(f"{model.body_jntadr[model.geom_bodyid[geom]] - 1} " + " ".join(f"{x:.4f}" for x in kept.ravel()))
    HANDS.write_text("# py/mujoco_carry.py wrote this from the Unitree G1 in MuJoCo Menagerie. For each hand: its link, and x, y, z of points around it, in m.\n" + "\n".join(rows) + "\n")


def film(seed, looks):
    """The run as it was, with the robot as it looks in MuJoCo Menagerie."""
    stage, _ = run(seed)
    return draw(stage, looks, ROOT / "output/carry.mp4", (mujoco.mjtGeom.mjGEOM_BOX, stage.size / 2))


def draw(stage, looks, out, thing_shape, joints=None, speed=2.0, close=2.6, follows=False):
    """Writes a video of what a stage remembers: in each row the time, the place of the thing, and the state of the robot. `joints` says which joints of the model these are, if not all of them in order. If the camera `follows` the robot, it stays beside it."""
    rows = np.array(stage.rows)
    spec = mujoco.MjSpec.from_file(looks)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.4] * 3, [0.4] * 3
    world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
    spec.add_texture(name="tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.27, 0.28, 0.3], rgb2=[0.23, 0.24, 0.26], width=512, height=512)
    floor = spec.add_material(name="tiles", texrepeat=[2, 2], texuniform=True)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[0.16, 0.17, 0.19], rgb2=[0.16, 0.17, 0.19], width=64, height=384)
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1], material="tiles")
    world.add_light(pos=[-1, -2, 4], dir=[0.3, 0.5, -1], diffuse=[0.7] * 3)
    world.add_geom(type=box, size=[0.3, 0.6, 0.02], pos=[stage.far + 0.3, 0, stage.high - 0.02], rgba=[0.45, 0.36, 0.28, 1])
    for x in (0.04, 0.56):
        for y in (-0.55, 0.55):
            world.add_geom(type=box, size=[0.02, 0.02, stage.high / 2 - 0.02], pos=[stage.far + x, y, stage.high / 2 - 0.02], rgba=[0.3, 0.3, 0.32, 1])
    for size, place, turn, _, color in getattr(stage, "parts", ()):
        world.add_geom(type=box, size=size, pos=place, quat=[np.cos(turn / 2), np.sin(turn / 2), 0, 0], rgba=color)
    thing = world.add_body(name="thing")
    thing.add_freejoint()
    thing.add_geom(type=thing_shape[0], size=thing_shape[1], rgba=[0.85, 0.55, 0.2, 1])
    model = spec.compile()
    data, pen, eye = mujoco.MjData(model), mujoco.Renderer(model, 720, 960), mujoco.MjvCamera()
    names = joints or [model.joint(i).name for i in range(1, model.njnt - 1)]
    order = [model.joint(name).qposadr[0] for name in names]
    out.parent.mkdir(exist_ok=True)
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x720", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "22", str(out)], stdin=subprocess.PIPE)
    for time in np.arange(0, rows[-1, 0], speed / 30):
        row = rows[min(np.searchsorted(rows[:, 0], time), len(rows) - 1)]
        data.qpos[:7], data.qpos[order], data.qpos[-7:] = row[8:15], row[15:], row[1:8]
        mujoco.mj_forward(model, data)
        eye.lookat[:], eye.distance, eye.azimuth, eye.elevation = [row[8] * 0.5 + stage.far * 0.4, row[9] * 0.7, 0.75], close, 125, -14
        if follows:
            # It swings around to the side of the robot while that walks away from the table.
            part = np.clip(row[9] / 1.5, 0, 1)
            eye.lookat[:], eye.distance, eye.azimuth, eye.elevation = [row[8] * (0.5 + 0.5 * part) + stage.far * 0.4 * (1 - part), row[9] * (0.7 + 0.3 * part), 0.75 + part * (row[10] - 0.85)], close + 0.8 * part, 125 + 55 * part, -14 - 4 * part
        pen.update_scene(data, eye)
        pipe.stdin.write(pen.render().tobytes())
    pipe.stdin.close()
    pipe.wait()
    return out


if __name__ == "__main__":
    given = lambda name, usual: type(usual)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else usual
    if "--shapes" in sys.argv:
        sys.exit(shapes(given("--shapes", "")))
    if "--film" in sys.argv:
        sys.exit(print(film(given("--seed", 100), given("--film", ""))))
    with Pool() as pool:
        results = pool.map(judge, range(given("--from", 100), given("--from", 100) + given("--count", 20)), chunksize=1)
    for seed, up, held, rose, until, stage in results:
        print(f"{seed}: {'carries it' if held else 'does not' if up else f'FELL after {until:.1f} s'}, it rose by {100 * rose:.0f} cm; {stage.mass:.1f} kg, {' x '.join(f'{100 * x:.0f}' for x in stage.size)} cm, friction {stage.friction:.2f}, table {100 * stage.high:.0f} cm")
    print(f"carried: {sum(held for _, _, held, *_ in results)} of {len(results)}, and up at the end: {sum(up for _, up, *_ in results)}")
