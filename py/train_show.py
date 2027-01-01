"""Shows what a robot learned: a run that `exam --to walk.csv` wrote.

    python py/train_show.py go2 walk.csv             # in a window
    python py/train_show.py go2 walk.csv walk.mp4    # as a film. Needs imageio and imageio-ffmpeg
    python py/train_show.py g1 walk.csv --look mujoco_menagerie/unitree_g1/scene.xml

The robot only has balls as feet in its file, so its limbs are drawn as lines between its joints. `--look` takes another file of the same robot that has its real shape, with the same joints in the same order.
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

STEP = 0.02


def model(robot):
    """The same robot with something to look at: a line from each joint to the next one, and a box for its trunk. None of that touches anything."""
    spec = mujoco.MjSpec.from_file(str(Path(__file__).resolve().parent.parent / f"examples/train/robots/{robot}.xml"))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 720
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
    return spec.compile()


def main():
    words = argparse.ArgumentParser()
    words.add_argument("robot")
    words.add_argument("run")
    words.add_argument("film", nargs="?")
    words.add_argument("--look")
    words = words.parse_args()
    robot, rows = model(words.robot), np.loadtxt(words.run, delimiter=",")
    if words.look:
        other = mujoco.MjModel.from_xml_path(words.look)
        if other.nq != robot.nq:
            raise SystemExit(f"{words.look} has {other.nq} places, and {words.robot} has {robot.nq}")
        other.vis.global_.offwidth, other.vis.global_.offheight = 960, 720
        robot = other
    # From so far away one sees all of it. Its back is its first body.
    far, back = (2.3 if rows[0, 2] > 0.5 else 1.8), 1
    data = mujoco.MjData(robot)

    def put(row):
        data.qpos[:] = row[: robot.nq]
        mujoco.mj_forward(robot, data)

    if not words.film:
        from mujoco import viewer

        with viewer.launch_passive(robot, data) as window:
            window.cam.type, window.cam.trackbodyid, window.cam.distance = mujoco.mjtCamera.mjCAMERA_TRACKING, back, far
            for row in rows:
                if not window.is_running():
                    return
                put(row)
                window.sync()
                time.sleep(STEP)
        return
    import imageio
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(28)

    eye = mujoco.MjvCamera()
    eye.type, eye.trackbodyid, eye.distance, eye.azimuth, eye.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, back, far, 130, -12 if far > 2 else -18
    with mujoco.Renderer(robot, 720, 960) as pen, imageio.get_writer(words.film, fps=25) as film:
        for row in rows[::2]:
            put(row)
            pen.update_scene(data, eye)
            # Without a graphics card, the shadows of a robot with its real shape take longer than all the rest.
            for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                pen.scene.flags[flag] = not words.look
            picture = Image.fromarray(pen.render())
            ahead, left, turning = row[robot.nq :]
            ImageDraw.Draw(picture).text((24, 20), f"told: {ahead:+.1f} m/s ahead, {left:+.1f} m/s left, {turning:+.1f} rad/s turning", font=font, fill="white")
            film.append_data(np.asarray(picture))


if __name__ == "__main__":
    main()
