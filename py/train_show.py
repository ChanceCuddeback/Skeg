"""Shows what a robot learned: a run that `exam --to walk.csv` wrote.

    python py/train_show.py go2 walk.csv             # in a window
    python py/train_show.py go2 walk.csv walk.mp4    # as a film. Needs imageio and imageio-ffmpeg
    python py/train_show.py g1 walk.csv --look mujoco_menagerie/unitree_g1/scene.xml

The robot only has balls as feet in its file, so its limbs are drawn as lines between its joints. `--look` takes another file of the same robot that has its real shape, with the same joints in the same order.
If it has a lidar, the dots are what it believes about the ground.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from train_ground import lay, read

STEP = 0.02


def drawn(robot):
    """The same robot with something to look at: a line from each joint to the next one, and a box for its trunk. None of that touches anything."""
    spec = mujoco.MjSpec.from_file(str(Path(__file__).resolve().parent.parent / f"examples/train/robots/{robot}.xml"))
    look = dict(contype=0, conaffinity=0, mass=0, rgba=[0.75, 0.77, 0.8, 1])

    def draw(body):
        ends = [child.pos for child in body.bodies] + [geom.pos for geom in body.geoms if geom.name.startswith("foot")]
        for end in ends:
            if body.name != "base" and np.linalg.norm(end) > 0.02:
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.018, 0, 0], fromto=[0, 0, 0, *end], **look)
        for child in body.bodies:
            draw(child)

    base = spec.body("base")
    places = np.array([child.pos for child in base.bodies])
    base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[*np.maximum(np.abs(places[:, :2]).max(axis=0), 0.05), 0.05], **look)
    draw(base)
    spec.add_texture(name="tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.27, 0.28, 0.3], rgb2=[0.22, 0.23, 0.25], width=512, height=512)
    spec.add_material(name="tiles", texrepeat=[2, 2], texuniform=True).textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    spec.geom("floor").material = "tiles"
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0.2, 0.3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False)
    return spec


def scenes(words, rows):
    """Each ground with its name, a model, and where the robot was on it."""
    def spec():
        return mujoco.MjSpec.from_file(words.look) if words.look else drawn(words.robot)

    def of(model, rows):
        if rows.shape[1] != model.nq + 3:
            raise SystemExit(f"{words.look} has {model.nq} places, and the robot in {words.run} has {rows.shape[1] - 3}")
        model.vis.global_.offwidth, model.vis.global_.offheight = 960, 720
        return model, rows

    grounds = Path(words.run + ".grounds")
    if not grounds.exists():
        yield "", *of(spec().compile(), rows)
        return
    with open(grounds, "rb") as file:
        names = json.loads(file.readline())
        for name, rows in zip(names, np.split(rows, len(names))):
            yield name + ", ", *of(lay(spec(), *read(file)), rows)


def dots(scene, points):
    """What the robot believes about the ground, as dots."""
    for point in points.reshape(-1, 3):
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.016), point, np.eye(3).ravel(), np.array([1, 0.72, 0.2, 1], dtype=np.float32))
        scene.ngeom += 1


def main():
    words = argparse.ArgumentParser()
    words.add_argument("robot")
    words.add_argument("run")
    words.add_argument("film", nargs="?")
    words.add_argument("--look")
    words = words.parse_args()
    rows = np.loadtxt(words.run, delimiter=",", ndmin=2)
    seen = Path(words.run + ".seen")
    seen = np.loadtxt(seen, delimiter=",", ndmin=2) if seen.exists() else np.zeros((len(rows), 0))
    # So many steps are over.
    past = 0
    # From so far away one sees all of it. Its back is its first body.
    size = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parent.parent / f"examples/train/robots/{words.robot}.xml")).key_qpos[0][2]
    far, back = (2.3 if size > 0.45 else 1.8), 1

    def put(model, data, row):
        data.qpos[:] = row[: model.nq]
        mujoco.mj_forward(model, data)

    if not words.film:
        from mujoco import viewer

        for _, model, rows in scenes(words, rows):
            data = mujoco.MjData(model)
            with viewer.launch_passive(model, data) as window:
                window.cam.type, window.cam.trackbodyid, window.cam.distance = mujoco.mjtCamera.mjCAMERA_TRACKING, back, far
                for row, points in zip(rows, seen[past:]):
                    if not window.is_running():
                        return
                    put(model, data, row)
                    window.user_scn.ngeom = 0
                    dots(window.user_scn, points)
                    window.sync()
                    time.sleep(STEP)
            past += len(rows)
        return
    import imageio
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(28)
    eye = mujoco.MjvCamera()
    eye.type, eye.trackbodyid, eye.distance, eye.azimuth, eye.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, back, far, 130, -12 if far > 2 else -18
    with imageio.get_writer(words.film, fps=25) as film:
        for name, model, rows in scenes(words, rows):
            data = mujoco.MjData(model)
            with mujoco.Renderer(model, 720, 960) as pen:
                for row, points in zip(rows[::2], seen[past::2]):
                    put(model, data, row)
                    pen.update_scene(data, eye)
                    dots(pen.scene, points)
                    # Without a graphics card, the shadows of a robot with its real shape take longer than all the rest.
                    for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                        pen.scene.flags[flag] = not words.look
                    picture = Image.fromarray(pen.render())
                    ahead, left, turning = row[model.nq :]
                    ImageDraw.Draw(picture).text((24, 20), f"{name}told: {ahead:+.1f} m/s ahead, {left:+.1f} m/s left, {turning:+.1f} rad/s turning", font=font, fill="white")
                    film.append_data(np.asarray(picture))
            past += len(rows)


if __name__ == "__main__":
    main()
