"""The controller that looks ahead (`feels+ahead`) and the usual walk (`feels`), with the same shoves and on the same ground, and how well the humanoid jogs. Neither knows more than what its sensors say.

    pip install mujoco==4.2.0 numpy
    cargo build --release -p ua-legs
    python py/mujoco_ahead.py [--count 8] [--from 9000] [--how feels,feels+ahead]
    python py/mujoco_ahead.py --leaps [--count 8] [--from 9000]                             # it jumps, up and down, too, and explores a course of boxes
    MUJOCO_GL=egl python py/mujoco_ahead.py --film mujoco_menagerie/unitree_g1/g1.xml      # it walks, jogs and walks again, needs `ffmpeg`

Each run has another seed: another robot (each of its parts is up to 5 % heavier or lighter than it believes, and so are its motors), another load of up to 2 kg, another way and other noise. A shove lasts for 0.1 s,
while plates of up to 2 cm lie around. The jog takes 14 s: it walks with 0.5 m/s, jogs with 1 m/s for 4 s, walks again and stops.

With `--robot atlas`, it is the hydraulic Atlas of 2015 instead of the G1. It is 5.25 times as heavy, so shoves and loads are, too. Everything else is the same.

Boxes and edges it only knows from its own camera and lidar (`Sight`). On the course, each one is up to 15 cm closer or further away and 3 cm higher or lower, and nobody tells it when to jump.
"""
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import mujoco_legs
from mujoco_legs import ROOT, is_upright, simulate, stays_up
from mujoco_sight import Sight

# As hard as the ground was for a real robot that landed, see `docs/real/LANDINGS.md`. `--ground 0.02` is the soft one of MuJoCo.
mujoco_legs.GROUND = float(sys.argv[sys.argv.index("--ground") + 1]) if "--ground" in sys.argv else 0.008
SHOVES = (300, 360, 450)
GROUNDS = {"level": {}, "8° up": dict(slope=8), "10° down": dict(slope=-10), "12° up": dict(slope=12), "friction of 0.2": dict(friction=0.2), "snow, 3 cm": dict(friction=0.4, sink=0.03)}

ROBOT = sys.argv[sys.argv.index("--robot") + 1] if "--robot" in sys.argv else "g1"
WHAT, HEAVY, FOOT = dict(g1=("walk", 1.0, 0.1), atlas=("atlas", 175.12 / 33.34, 0.14))[ROBOT]

# What it does, how much higher the ground is 30 cm ahead, and how far it should come and turn, in m and degrees.
LEAPS = {
    "ahead": ("jumps", 0, 0.4, 0), "a quarter turn": ("turns", 0, 0, 90), "back": ("hops-back", 0, -0.3, 0), "as high as it can": ("hops-up", 0, 0, 0),
    "up 20 cm": ("climbs", 0.2, None, 0), "up 30 cm": ("climbs", 0.3, None, 0), "down 10 cm": ("drops", -0.1, None, 0), "down 20 cm": ("drops", -0.2, None, 0), "down 30 cm": ("drops", -0.3, None, 0),
}  # fmt: skip
COURSE = [(1.2, 0.15), (2.8, 0), (4.4, 0.2), (6.0, 0)]


def leap(job):
    """Whether it stays up, how far its feet went, how far it turned, and for how long it flew."""
    name, seed = job
    how, rises, _, _ = LEAPS[name]
    more = dict(stairs=[(0.3, rises)], edge=0.3, sight=Sight(seed=seed, foot=FOOT, head=ROBOT)) if rises else dict(load=HEAVY * np.random.default_rng(seed).uniform(0, 2))
    run = simulate(0.4, 0.6, WHAT, [], 6, how=("looks+" if rises else "") + f"ahead+{how}", late=1, unlike=0.05, seed=seed, **more)
    feet, (w, x, y, z) = run[:, 150:174].reshape(len(run), 8, 3).mean(axis=1), run[-1, 4:8]
    flies = run[:, 126:150].reshape(len(run), 8, 3)[:, :, 2].sum(axis=1) < 1
    calm = run[:, 0] < 3.5
    # Whoever never jumped down stays up, too, so its feet have to be where they should be.
    is_there = abs(feet[-1, 2] - feet[0, 2] - rises) < 0.05
    return is_there and is_upright(run) and run[-1, 0] > 5.9 and run[-1, 3] > 0.79 * run[0, 3] + rises, feet[-1, 0] - feet[0, 0], np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))), flies[calm].sum() * 1e-3 * round((run[1, 0] - run[0, 0]) * 1e3)


def explore(seed):
    """How many of the edges it passed, and whether it still stands or walks."""
    rng = np.random.default_rng(seed)
    course = [(edge + rng.uniform(-0.15, 0.15), high + rng.uniform(-0.03, 0.03) if high else 0) for edge, high in COURSE]
    run = simulate(0.4, 0.6, WHAT, [], 45, how="looks+ahead+explores", late=1, unlike=0.05, seed=seed, stairs=[*course, (10.5, 0), (15.0, 0)], edge=course[0][0], sight=Sight(seed=seed, foot=FOOT, head=ROBOT))
    return sum(run[-1, 1] > edge for edge, _ in course), is_upright(run) and run[-1, 0] > 44.9


def judge(job):
    how, what, seed = job
    if what == "jog":
        run = simulate(0.4, 0.6, WHAT, [], 14, how=f"{how}+jogs", late=1, load=HEAVY * np.random.default_rng(seed).uniform(0, 2), unlike=0.05, seed=seed)
        time, middle = run[:, 0], (run[:, 0] > 6) & (run[:, 0] < 9)
        flies = run[:, 126:150].reshape(len(run), 8, 3)[:, :, 2].sum(axis=1) < 1
        if not middle.any():
            return False, 0, 0
        return is_upright(run) and time[-1] > 13.9 and run[-1, 3] > 0.8 * run[0, 3], np.ptp(run[middle, 1]) / 3, flies[middle].mean()
    if what in GROUNDS:
        return stays_up((WHAT, 0.4, 18.0, how, GROUNDS[what], seed))[0], 0, 0
    rng = np.random.default_rng([seed, 7])
    moment, way = rng.uniform(3, 9), rng.uniform(0, 2 * np.pi)
    run = simulate(0.4, 0.6, WHAT, [(moment, 0.1, (HEAVY * what * np.cos(way), HEAVY * what * np.sin(way), 0))], moment + 2.5, how=how, late=1, load=2.0 * HEAVY, rough=0.02, unlike=0.05, seed=seed)
    return is_upright(run) and run[-1, 0] > moment + 2.4 and run[-1, 3] > 0.8 * run[0, 3], 0, 0


def film(looks, seed):
    """The jog as it was, with the robot as it looks in MuJoCo Menagerie."""
    import mujoco

    run = simulate(0.4, 0.6, WHAT, [], 14, how="feels+ahead+jogs", late=1, unlike=0.05, seed=seed)
    spec = mujoco.MjSpec.from_file(looks)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720
    spec.add_texture(name="tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.27, 0.28, 0.3], rgb2=[0.23, 0.24, 0.26], width=512, height=512)
    floor = spec.add_material(name="tiles", texrepeat=[2, 2], texuniform=True)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[40, 40, 0.1], material="tiles")
    spec.worldbody.add_light(pos=[1, -3, 6], dir=[0.1, 0.45, -1], diffuse=[0.75] * 3, castshadow=True, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    model = spec.compile()
    data, pen, eye, out = mujoco.MjData(model), mujoco.Renderer(model, 720, 960), mujoco.MjvCamera(), ROOT / "output/ahead.mp4"
    out.parent.mkdir(exist_ok=True)
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x720", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "22", str(out)], stdin=subprocess.PIPE)
    for time in np.arange(0, run[-1, 0], 1 / 30):
        row = run[min(np.searchsorted(run[:, 0], time), len(run) - 1)]
        data.qpos[:] = row[1:37]
        mujoco.mj_forward(model, data)
        eye.lookat[:], eye.distance, eye.azimuth, eye.elevation = [row[1], row[2], 0.7], 3.2, -65, -10
        pen.update_scene(data, eye)
        pipe.stdin.write(pen.render().tobytes())
    pipe.stdin.close()
    pipe.wait()
    return out


if __name__ == "__main__":
    given = lambda name, usual: type(usual)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else usual
    first, count = given("--from", 9000), given("--count", 8)
    if "--film" in sys.argv:
        sys.exit(print(film(given("--film", ""), first)))
    if "--leaps" in sys.argv:
        with Pool() as pool:
            for name in LEAPS:
                found = pool.map(leap, [(name, seed) for seed in range(first, first + count)], chunksize=1)
                good = np.array([run[1:] for run in found if run[0]]).reshape(-1, 3)
                more = f"feet {good[:, 0].mean():.2f} m ahead, turned by {good[:, 1].mean():.0f}°, {good[:, 2].mean():.2f} s in the air" if len(good) else ""
                # Whoever stumbles on after it landed stays up, too.
                _, _, ahead, turns = LEAPS[name]
                its = f", {sum(abs(good[:, 0] - ahead) + abs(good[:, 1] - turns) / 100 < 0.15)} of them end where they should" if ahead is not None and len(good) else ""
                print(f"{name:>17}  {len(good)} of {len(found)}  {more}{its}", flush=True)
            found = pool.map(explore, range(first, first + count), chunksize=1)
            print(f"{'course':>17}  {sum(passed == len(COURSE) and stays for passed, stays in found)} of {len(found)}  edges passed: {[int(passed) for passed, _ in found]}")
        sys.exit()
    hows = given("--how", "feels,feels+ahead").split(",")
    with Pool() as pool:
        for what in ("jog", *SHOVES, *GROUNDS):
            # Shoves come from all sides, so they need more runs.
            runs = range(first, first + count * (3 if what in SHOVES else 1))
            for how in hows if what != "jog" else [how for how in hows if "ahead" in how]:
                found = pool.map(judge, [(how, what, seed) for seed in runs], chunksize=1)
                good = [run for run in found if run[0]]
                more = f", {np.mean([run[1] for run in good]):.2f} m/s, no foot on the ground {100 * np.mean([run[2] for run in good]):.0f} % of the time" if what == "jog" and good else ""
                print(f"{what if what not in SHOVES else f'{what} N':>16}  {how:12} {len(good)} of {len(found)}{more}", flush=True)
