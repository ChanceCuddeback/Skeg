"""The controller that looks ahead (`feels+ahead`) and the usual walk (`feels`), with the same shoves and on the same ground, and how well the humanoid jogs. Neither knows more than what its sensors say.

    pip install mujoco==4.2.0 numpy
    cargo build --release -p ua-legs
    python py/mujoco_ahead.py [--count 8] [--from 9000] [--how feels,feels+ahead]
    MUJOCO_GL=egl python py/mujoco_ahead.py --film mujoco_menagerie/unitree_g1/g1.xml      # it walks, jogs and walks again, needs `ffmpeg`

Each run has another seed: another robot (each of its parts is up to 5 % heavier or lighter than it believes, and so are its motors), another load of up to 2 kg, another way and other noise. A shove lasts for 0.1 s,
while plates of up to 2 cm lie around. The jog takes 14 s: it walks with 0.5 m/s, jogs with 1 m/s for 4 s, walks again and stops.
"""
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mujoco_legs import ROOT, simulate, stays_up

SHOVES = (300, 360, 450)
GROUNDS = {"level": {}, "8° up": dict(slope=8), "10° down": dict(slope=-10), "12° up": dict(slope=12), "friction of 0.2": dict(friction=0.2), "snow, 3 cm": dict(friction=0.4, sink=0.03)}


def judge(job):
    how, what, seed = job
    if what == "jog":
        run = simulate(0.4, 0.6, "walk", [], 14, how=f"{how}+jogs", late=1, load=np.random.default_rng(seed).uniform(0, 2), unlike=0.05, seed=seed)
        time, middle = run[:, 0], (run[:, 0] > 6) & (run[:, 0] < 9)
        flies = run[:, 126:150].reshape(len(run), 8, 3)[:, :, 2].sum(axis=1) < 1
        return time[-1] > 13.9 and run[-1, 3] > 0.8 * run[0, 3], np.ptp(run[middle, 1]) / 3, flies[middle].mean()
    if what in GROUNDS:
        return stays_up(("walk", 0.4, 18.0, how, GROUNDS[what], seed))[0], 0, 0
    rng = np.random.default_rng([seed, 7])
    moment, way = rng.uniform(3, 9), rng.uniform(0, 2 * np.pi)
    run = simulate(0.4, 0.6, "walk", [(moment, 0.1, (what * np.cos(way), what * np.sin(way), 0))], moment + 2.5, how=how, late=1, load=2.0, rough=0.02, unlike=0.05, seed=seed)
    return run[-1, 0] > moment + 2.4 and run[-1, 3] > 0.8 * run[0, 3], 0, 0


def film(looks, seed):
    """The jog as it was, with the robot as it looks in MuJoCo Menagerie."""
    import mujoco

    run = simulate(0.4, 0.6, "walk", [], 14, how="feels+ahead+jogs", late=1, unlike=0.05, seed=seed)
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
