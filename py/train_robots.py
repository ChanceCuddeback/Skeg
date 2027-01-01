"""Writes the robots that learn, as files that MuJoCo and MuJoCo Warp can read. They are the same as in our other simulations.

    cargo build --release -p ua-legs --bin in_mujoco
    python py/train_robots.py

Each joint has a motor that pulls it to where the robot wants it, like a spring with a damper, and no harder than the real one can. (Position control, PD.) Only the feet touch the ground: that is faster, and whoever falls starts again anyway.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mujoco_legs import Controller, does
from mujoco_robot import describe

TO = Path(__file__).resolve().parent.parent / "examples/train/robots"
# For each joint of a leg: how hard it pulls, in N m/rad, and how much it damps, in N m s/rad. Those of `unitree_rl_gym` of Unitree for its Go2 are 20 and 0.5. Ours is a bit stiffer, because its knees carry it with little to spare.
GO2 = [30.0] * 12, [0.8] * 12


def write(name, what, gains):
    robot = Controller(0.6, what)
    robot.program.stdin.close()
    n, text = len(robot.links) // 25, lambda numbers: " ".join(f"{x:.9g}" for x in numbers)

    def extra(link):
        balls = ""
        for i, foot in enumerate(robot.feet):
            if foot[0] == link:
                balls += f'<geom name="foot{i}" type="sphere" size="{robot.radius}" pos="{text(foot[1:])}" mass="0" friction="0.8 0.005 0.0001"/>'
                balls += f'<site name="foot{i}" type="sphere" size="{2 * robot.radius}" pos="{text(foot[1:])}"/>'
        return balls + (f'<site name="sensor" pos="{text(robot.sensor)}"/>' if link < 0 else "")

    touch = "".join(f'<touch name="foot{i}" site="foot{i}"/>' for i in range(len(robot.feet)))
    xml = describe(robot.links.reshape(-1, 25), robot.base, [0, 0, -9.81], extra=extra, sensors=touch, ends=robot.ends.reshape(-1, 2), sticky=robot.sticky,
                   world='<geom name="floor" type="plane" size="0 0 1" friction="0.8 0.005 0.0001"/>',
                   options='timestep="0.005" iterations="10" ls_iterations="20" integrator="implicitfast"')
    # How strong each motor is while it stands still. That it gets weaker if it turns fast is not in here.
    strong = [does(robot.motors, np.full(n, 1e9), np.zeros(n)), does(robot.motors, np.full(n, -1e9), np.zeros(n))]
    most = np.minimum(strong[0], -strong[1])
    pulls = "".join(f'<position name="j{i}" joint="j{i}" kp="{kp}" kv="{kd}" forcelimited="true" forcerange="{text([-f, f])}"/>' for i, (kp, kd, f) in enumerate(zip(*gains, most)))
    q = np.r_[robot.start[:2], robot.start[2] + robot.radius, [1, 0, 0, 0], robot.start[3:]]
    xml = xml.replace("</mujoco>", f'<actuator>{pulls}</actuator><keyframe><key name="stands" qpos="{text(q)}"/></keyframe></mujoco>')
    (TO / f"{name}.xml").write_text(f"<!-- `py/train_robots.py` wrote this. -->\n{xml}\n")
    print(name, n, "joints, strongest", np.round(most, 1))


if __name__ == "__main__":
    TO.mkdir(exist_ok=True)
    write("go2", "go2", GO2)
