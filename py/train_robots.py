"""Writes the robots that learn, as files that MuJoCo and MuJoCo Warp can read. They are the same as in our other simulations.

    cargo build --release -p ua-legs --bin in_mujoco
    python py/train_robots.py

Each joint has a motor that pulls it to where the robot wants it, like a spring with a damper, and no harder than the real one can. (Position control, PD.) Only the feet touch the ground: that is faster, and whoever falls starts again anyway.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mujoco_legs import Controller, does
from mujoco_robot import describe

TO = Path(__file__).resolve().parent.parent / "examples/train/robots"
# For each joint of a leg: how hard it pulls, in N m/rad, and how much it damps, in N m s/rad. Those of `unitree_rl_gym` of Unitree for its Go2 are 20 and 0.5. Ours is a bit stiffer, because its knees carry it with little to spare.
GO2 = [30.0] * 12, [0.8] * 12
# Hip (pitch, roll, yaw), knee and ankle (pitch, roll) as in `unitree_rl_gym` for the G1. Waist and arms are stiff enough to stay where they are.
LEG = [100.0, 100.0, 100.0, 150.0, 40.0, 40.0], [2.0, 2.0, 2.0, 4.0, 2.0, 2.0]
G1 = LEG[0] * 2 + [200.0] * 3 + [60.0] * 14, LEG[1] * 2 + [5.0] * 3 + [2.0] * 14

# Those of `legged_gym` of ETH Zürich for an older ANYmal are 80 and 2. This one is a bit heavier.
ANYMAL = [100.0] * 12, [3.0] * 12


def write(name, what, gains, high=None, eyes=()):
    """`high`: how big the balls below the soles are, if it has flat feet. `eyes`: what kind of eye each of its first ones is, see `Sort` in `examples/train/src/sight.rs`."""
    robot = Controller(0.6, what, "sees" if eyes else "")
    # For each: on which link, where, and how it is turned.
    places = robot.read("eyes").reshape(-1, 13) if eyes else []
    robot.program.stdin.close()
    n, text = len(robot.links) // 25, lambda numbers: " ".join(f"{x:.9g}" for x in numbers)

    # A flat foot stands on four small balls, one in each corner. Its x points down.
    radius = high or robot.radius
    spots = robot.feet - ([0, radius, 0, 0] if high else 0)
    soles = list(dict.fromkeys(int(foot[0]) for foot in spots))

    def extra(link):
        balls = ""
        for i, foot in enumerate(spots):
            if foot[0] == link:
                balls += f'<geom name="foot{i}" type="sphere" size="{radius}" pos="{text(foot[1:])}" mass="0" friction="0.8 0.005 0.0001"/>'
                balls += f'<site name="foot{i}" type="sphere" size="{2 * radius}" pos="{text(foot[1:])}"/>'
        for i, (kind, eye) in enumerate(zip(eyes, places)):
            if link == int(eye[0]):
                turn = np.zeros(4)
                mujoco.mju_mat2Quat(turn, eye[4:])
                balls += f'<site name="eye{i}_{kind}" pos="{text(eye[1:4])}" quat="{text(turn)}"/>'
        if link in soles:
            balls += f'<site name="sole{link}" pos="{text(robot.feet[robot.feet[:, 0] == link][:, 1:].mean(axis=0))}"/>'
        return balls + (f'<site name="sensor" pos="{text(robot.sensor)}"/>' if link < 0 else "")

    touch = "".join(f'<touch name="foot{i}" site="foot{i}"/>' for i in range(len(robot.feet)))
    # Where the middle of each sole is (or of a ball that is a foot), and how it moves. Only the teacher knows that.
    touch += "".join(f'<framepos objtype="site" objname="sole{link}"/><framelinvel objtype="site" objname="sole{link}"/>' for link in soles)
    xml = describe(robot.links.reshape(-1, 25), robot.base, [0, 0, -9.81], extra=extra, sensors=touch, ends=robot.ends.reshape(-1, 2), sticky=robot.sticky, pairs=robot.pairs,
                   world='<geom name="floor" type="plane" size="0 0 1" friction="0.8 0.005 0.0001"/>',
                   options='timestep="0.005" iterations="10" ls_iterations="20" integrator="implicitfast"')
    # How strong each motor is while it stands still. That it gets weaker if it turns fast is not in here, but the numbers for that are, see `Motor` in `skeg-body`: `skeg-train` does not like robots that turn faster than they can, and an exam can take the motors as they are.
    strong = [does(robot.motors, np.full(n, 1e9), np.zeros(n)), does(robot.motors, np.full(n, -1e9), np.zeros(n))]
    most = np.minimum(strong[0], -strong[1])
    pulls = "".join(f'<position name="j{i}" joint="j{i}" kp="{kp}" kv="{kd}" forcelimited="true" forcerange="{text([-f, f])}"/>' for i, (kp, kd, f) in enumerate(zip(*gains, most)))
    q = np.r_[robot.start[:2], robot.start[2] + (0 if high else robot.radius), [1, 0, 0, 0], robot.start[3:]]
    xml = xml.replace("</mujoco>", f'<actuator>{pulls}</actuator><custom><numeric name="motors" data="{text(robot.motors.ravel())}"/></custom><keyframe><key name="stands" qpos="{text(q)}"/></keyframe></mujoco>')
    (TO / f"{name}.xml").write_text(f"<!-- `py/train_robots.py` wrote this. -->\n{xml}\n")
    print(name, n, "joints, strongest", np.round(most, 1))


if __name__ == "__main__":
    TO.mkdir(exist_ok=True)
    write("go2", "go2", GO2)
    write("anymal", "anymal", ANYMAL, eyes=["puck"] + ["depth"] * 6)
    write("g1", "walk", G1, high=0.005, eyes=["mid360"])
