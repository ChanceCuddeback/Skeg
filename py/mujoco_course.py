"""The humanoid picks something up, as in `mujoco_fingers.py`, and carries it over loose plates, up and down a ramp, over ice and over low steps.

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_course.py --count 8
    MUJOCO_GL=egl python py/mujoco_course.py --film mujoco_menagerie/unitree_g1/g1_with_hands.xml --seed 100

Nobody tells it that there is anything but a floor. It walks by what its feet feel.
"""
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

import mujoco_fingers
from mujoco_carry import draw
from mujoco_legs import ROOT, simulate
from mujoco_sight import Sight

SECONDS = 62
# Where each part of the course begins, along the y axis of the room, in m, and what it is like.
BEGINS = 0.9
PLATES, HIGHEST = (0.9, 2.6), 0.02
STEEP, RAMP, TOP = np.radians(8), 1.4, 0.7
ICE, SLIPPERY = 1.0, 0.3
STEPS, RISE, DEEP = 3, 0.03, 0.45
WIDE = 1.6


def course(rng):
    """Each part: what it is, half of its size, its middle, how far it leans back about x, its friction, and its color."""
    parts, grey, light, blue, sand = [], (0.42, 0.4, 0.38, 1), (0.5, 0.48, 0.44, 1), (0.55, 0.75, 0.9, 1), (0.5, 0.42, 0.32, 1)
    middle = -0.2

    def slab(since, to, low, high, friction, color):
        """A piece whose top goes from one height to another. It is thick, so nothing gets below it."""
        angle, thick = np.arctan2(high - low, to - since), 0.1
        length = np.hypot(to - since, high - low)
        up = np.array([-np.sin(angle), np.cos(angle)])
        y, z = np.array([(since + to) / 2, (low + high) / 2]) - thick * up
        parts.append(([WIDE, length / 2, thick], [middle, y, z], angle, friction, color))

    y = PLATES[0]
    while y < PLATES[1] - 1e-6:
        x = middle - WIDE
        while x < middle + WIDE - 1e-6:
            high = rng.uniform(0.002, HIGHEST) / 2
            parts.append(([0.098, 0.098, high], [x + 0.1, y + 0.1, high], 0.0, 0.6, grey if rng.random() < 0.5 else light))
            x += 0.2
        y += 0.2
    y, high = PLATES[1] + 0.3, RAMP * np.tan(STEEP)
    slab(y, y + RAMP, 0, high, 0.6, sand)
    slab(y + RAMP, y + RAMP + TOP, high, high, 0.6, sand)
    slab(y + RAMP + TOP, y + 2 * RAMP + TOP, high, 0, 0.6, sand)
    y += 2 * RAMP + TOP + 0.3
    parts.append(([WIDE, ICE / 2, 0.002], [middle, y + ICE / 2, 0.002], 0.0, SLIPPERY, blue))
    y += ICE + 0.3
    for i in range(STEPS):
        parts.append(([WIDE, DEEP * (STEPS - i) / 2 + 1.0, RISE / 2], [middle, y + DEEP * i + DEEP * (STEPS - i) / 2 + 1.0, RISE * (i + 0.5)], 0.0, 0.6, light if i % 2 else grey))
    return parts, y + DEEP * STEPS


class Course(mujoco_fingers.Table):
    def __init__(self, seed):
        super().__init__(seed)
        self.parts, self.goal = course(np.random.default_rng([seed, 9]))
        text = lambda x: " ".join(map(str, x))
        # The friction of ice counts, whatever stands on it.
        self.world += "".join(f'<geom type="box" size="{text(size)}" pos="{text(place)}" quat="{np.cos(turn / 2)} {np.sin(turn / 2)} 0 0" friction="{friction} 0.005 0.0001" priority="{2 if friction < 0.5 else 0}"/>' for size, place, turn, friction, _ in self.parts)


def run(seed, seconds=SECONDS):
    stage = Course(seed)
    return stage, simulate(0.4, 0.6, "pick", [], seconds, how="feels+sees+far", late=1, unlike=0.05, seed=seed, sight=Sight(seed=seed, foot=0.1), stage=stage)


def judge(seed):
    stage, rows = run(seed)
    last = np.array(stage.rows[-1])
    return seed, rows[-1, 0], last[9], np.linalg.norm(last[1:4] - last[8:11]) < 0.7, stage


def film(seed, looks):
    stage, _ = run(seed)
    return mujoco_fingers.show(stage, looks, ROOT / "output/course.mp4", follows=True)


if __name__ == "__main__":
    given = lambda name, usual: type(usual)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else usual
    if "--film" in sys.argv:
        sys.exit(print(film(given("--seed", 100), given("--film", ""))))
    with Pool(given("--jobs", 2)) as pool:
        for seed, until, far, has_it, stage in pool.imap(judge, range(given("--from", 100), given("--from", 100) + given("--count", 8)), chunksize=1):
            print(f"{seed}: {'still up' if until > SECONDS - 0.1 else f'FELL after {until:.1f} s'}, {far:.1f} of {stage.goal:.1f} m, {'with' if has_it else 'WITHOUT'} the thing", flush=True)
