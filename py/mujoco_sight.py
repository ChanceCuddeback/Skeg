"""Eyes for the robots in `mujoco_legs.py`: a lidar and a depth camera that look at the ground by casting rays in MuJoCo, on the CPU.

    pip install mujoco numpy
    cargo build --release -p ua-legs
    python py/mujoco_sight.py                 # how good the map of `skeg-body` is while robots walk
    python py/mujoco_sight.py --count 1       # quicker

Where the eyes are, the controller says (`eyes` in `examples/ua-legs/src/g1.rs` has the numbers of Unitree). What they are like is here:

- A Livox MID-360: 360° around, from 7° below to 52° above the horizon in its own axes, 200000 points per second, off by 2 cm at 10 m and by 0.15° (one sigma), blind below 0.1 m. That is from its data sheet.
  It has a pattern that never repeats. Here, the directions are random.
  Its rays also hit the robot itself. Which points are ground, the controller has to find out.
- For Atlas, a MultiSense SL: a Hokuyo UTM-30LX-EW (43000 points per second in a plane of 270°, off by at most 3 cm, which is two sigmas) on a spindle that turns by 3 rad/s, and a camera with two lenses 7 cm apart, which sees 80° x 49°. How far that is off is a guess: 0.3 of a pixel.
- An Intel RealSense D435i: 87° x 58°. Its maker says "less than 2 % at 2 m". Here, that is two sigmas, and it grows with the square of the distance, as for all cameras that compare two pictures.

These are guesses: how late both are, that 1 % of the points of the camera are somewhere in the air (as at edges, where it mixes near and far), and how well somebody mounted them (0.3°).
Both see far more points than this casts rays. Fewer make the map worse and not better, so that is on the safe side.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

# Rays for each look of the lidar, and columns and rows of those of the camera.
LIDAR, CAMERA = 1000, (32, 24)
# How often each looks, how late the points come, both in steps of 1 ms, and how close is too close, in m.
KINDS = dict(lidar=dict(every=20, late=100, least=0.1), camera=dict(every=34, late=50, least=0.3))
# How those of Atlas see (a MultiSense SL): the lidar in one plane that turns about the way it looks, in rad/s, and how wide the camera sees, in degrees. For both, how far off they are.
HEADS = dict(g1=dict(spins=None, wide=(87, 58), off=(0.02, 0.005)), atlas=dict(spins=3.0, wide=(80, 49), off=(0.015, 0.007)))
# How far they matter for the map, in m.
MOST = 2.5
# How often somebody asks the map what it knows, in steps of 1 ms, and where: so far ahead of the pelvis and to its left, in m.
ASKS = 200
PLACES = np.array([(ahead, left) for ahead in np.arange(-0.1, 1.01, 0.1) for left in (-0.2, 0, 0.2)])
# The eyes see from there on. What is closer, the robot has to remember.
AHEAD = 0.29


class Sight:
    """Hooks for `simulate`: `begin` when the robot exists, `look` before each step of the controller, and `check` after it."""

    def __init__(self, seed=4, foot=0.1, head="g1"):
        self.rng, self.foot, self.head = np.random.default_rng(1000 + seed), foot, HEADS[head]
        self.waits, self.rows = [], []

    def begin(self, control, robot):
        self.control, self.robot = control, robot
        eyes = control.read("eyes").reshape(-1, 13)
        self.eyes = []
        for eye, kind in zip(eyes, KINDS):
            # The controller believes that they are mounted exactly.
            off = np.zeros(9)
            mujoco.mju_quat2Mat(off, mujoco_turn(0.005 * self.rng.normal(size=3)))
            self.eyes.append((robot.body(int(eye[0])), eye[1:4], eye[4:].reshape(3, 3) @ off.reshape(3, 3), kind))

    def cast(self, start, rays, skip):
        """How far each ray goes, -1 if it hits nothing, what it hits, and which way that looks."""
        n = len(rays)
        what, far, up = np.zeros(n, dtype=np.int32), np.zeros(n), np.zeros(3 * n)
        mujoco.mj_multiRay(self.robot.model, self.robot.data, start, rays.ravel(), None, True, skip, what, far, up, n, mujoco.mjMAXVAL)
        return far, what, up.reshape(n, 3)

    def is_robot(self, what):
        body = self.robot.model.geom_bodyid[what]
        return (what >= 0) & (self.robot.model.body_rootid[body] == self.robot.body(-1))

    def rays(self, kind, k):
        """In the axes of the eye: x is where it looks, and z is up."""
        if kind == "lidar" and self.head["spins"]:
            # Half of its circle, and 45° more on each side.
            along, turned = np.radians(self.rng.uniform(-135, 135, LIDAR)), self.head["spins"] * (k + self.rng.uniform(0, KINDS[kind]["every"], LIDAR)) * 1e-3
            return np.stack([np.cos(along), np.sin(along) * np.cos(turned), np.sin(along) * np.sin(turned)], axis=1)
        if kind == "lidar":
            around, up = self.rng.uniform(-np.pi, np.pi, LIDAR), np.radians(self.rng.uniform(-7, 52, LIDAR))
            return np.stack([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)], axis=1)
        across, down = CAMERA
        # Another part of the picture each time.
        y = ((np.arange(across) + self.rng.uniform()) / across * 2 - 1) * np.tan(np.radians(self.head["wide"][0] / 2))
        z = ((np.arange(down) + self.rng.uniform()) / down * 2 - 1) * np.tan(np.radians(self.head["wide"][1] / 2))
        y, z = map(np.ravel, np.meshgrid(y, z))
        rays = np.stack([np.ones(len(y)), y, z], axis=1)
        return rays / np.linalg.norm(rays, axis=1)[:, None]

    def look(self, k):
        """After `k` steps. Whatever has come by now goes to the controller."""
        for which, (body, place, turn, kind) in enumerate(self.eyes):
            how = KINDS[kind]
            if k % how["every"] < 2:
                axes = self.robot.data.xmat[body].reshape(3, 3)
                rays = self.rays(kind, k)
                # The link with the eye has a window for it.
                far, what, _ = self.cast(self.robot.data.xpos[body] + axes @ place, rays @ (axes @ turn).T, body)
                deep = far * rays[:, 0] if kind == "camera" else far
                good = (far > 0) & (deep > how["least"]) & (far < MOST)
                rays, far, deep = rays[good], far[good], deep[good]
                n = len(far)
                if kind == "camera":
                    far = far * (1 + self.head["off"][1] * deep * self.rng.normal(size=n))
                    far = np.where(self.rng.uniform(size=n) < 0.01, far * self.rng.uniform(0.3, 1, n), far)
                else:
                    far = far + self.head["off"][0] * self.rng.normal(size=n)
                    rays = rays + np.radians(0.15) * self.rng.normal(size=(n, 3))
                self.waits.append((k + how["late"], f"points {which} {k * 0.001:.4f} " + " ".join(f"{x:.4f}" for x in (rays * far[:, None]).ravel())))
        for due, line in self.waits:
            if due <= k:
                self.control.program.stdin.write(line + "\n")
        self.waits = [wait for wait in self.waits if wait[0] > k]

    def truth(self, places):
        """How high the ground really is, and which way it looks."""
        heights, ups = np.zeros(len(places)), np.zeros((len(places), 3))
        for i, place in enumerate(places):
            z = 5.0
            while True:
                far, what, up = self.cast(np.r_[place, z], np.array([[0, 0, -1.0]]), -1)
                z -= far[0]
                if not self.is_robot(what)[0]:
                    break
                z -= 1e-4
            heights[i], ups[i] = z, up[0]
        return heights, ups

    def is_good(self, places):
        """Whether a foot could really stand there: the ground is a plane within the circle that it needs."""
        circle = [(r * np.cos(a), r * np.sin(a)) for r in (0.5 * self.foot, self.foot) for a in np.arange(8) * np.pi / 4]
        good = []
        for place in places:
            around = np.vstack([[(0, 0)], circle])
            heights, _ = self.truth(place + around)
            rows = np.c_[np.ones(len(around)), around]
            good.append(np.abs(rows @ np.linalg.lstsq(rows, heights, rcond=None)[0] - heights).max() < 0.02)
        return np.array(good)

    def check(self, k, answer, touching, feet):
        """Compares the map with the ground. `answer` is what the controller said, `touching` and `feet` are which feet stand and where they really are."""
        if k % ASKS or k < 1000 or not touching.any():
            return
        n, f = len(self.control.links) // 25, len(self.control.feet)
        believed = answer[n + 3 * f + 1 : n + 3 * f + 8]
        real = self.robot.data.qpos[:7]

        def around(pose, away):
            w, x, y, z = pose[3:7]
            heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            c, s = np.cos(heading), np.sin(heading)
            return pose[:2] + away @ np.array([[c, s], [-s, c]])

        asked = around(believed, PLACES)
        self.control.program.stdin.write("ask " + " ".join(f"{x:.9g}" for x in asked.ravel()) + "\n")
        self.control.program.stdin.flush()
        stands, *told = self.control.read("map")
        told = np.reshape(told, (-1, 7))
        places = around(real, PLACES)
        heights, ups = self.truth(places)
        # What counts is how high the ground is above the feet that stand. The robot does not have to know where it is in the room.
        floor = feet[touching][:, 2].mean() - self.control.radius
        errors = (told[:, 0] - stands) - (heights - floor)
        # Both in the axes of the robot.
        tilts = np.degrees(np.arccos(np.clip(np.sum(turned(told[:, 1:4], believed) * turned(ups, real), axis=1), -1, 1)))
        # Where it wants to put a foot instead, as seen from where it believes to be.
        c = around(believed, np.eye(2)) - believed[:2]
        safe = (told[:, 5:7] - believed[:2]) @ c.T
        is_safe = np.zeros(len(PLACES))
        known = np.isfinite(safe[:, 0])
        if known.any():
            is_safe[known] = self.is_good(around(real, safe[known]))
        drift = (believed[:3] - real[:3])
        for i in range(len(PLACES)):
            self.rows.append([k * 0.001, *PLACES[i], errors[i], tilts[i], self.is_good(places[i : i + 1])[0], known[i], is_safe[i], np.linalg.norm(safe[i] - PLACES[i]), told[i, 4], *drift])


def mujoco_turn(axis):
    out = np.zeros(4)
    angle = np.linalg.norm(axis)
    mujoco.mju_axisAngle2Quat(out, axis / max(angle, 1e-12), angle)
    return out


def turned(vectors, pose):
    """From the axes of the room to those of a robot with this pose, but only by its heading."""
    w, x, y, z = pose[3:7]
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(heading), np.sin(heading)
    return vectors @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def walks(job):
    """All rows of one run, and how long it stayed up."""
    from mujoco_legs import simulate
    what, how, seconds, more = job
    sight = Sight(seed=more["seed"], foot=0.1 if what == "walk" else 0.06)
    run = simulate(0.4 if what == "walk" else 0.3, 0.6, what, [], seconds, how=how, sight=sight, **more)
    return np.reshape(sight.rows, (-1, 13)), run[-1, 0]


def tell(name, results):
    """Only what the feet need: how high the ground is where one can stand, and whether it is right about where that is."""
    rows = np.vstack([rows for rows, _ in results])
    print(f"{name}: up for {' '.join(f'{seconds:.0f}' for _, seconds in results)} s, and its height drifts by up to {1000 * np.abs(rows[:, 12]).max():.0f} mm")
    for zone, its in (("around the feet", rows[:, 1] < AHEAD), ("ahead", rows[:, 1] > AHEAD)):
        some = rows[its]
        known, flat, found = np.isfinite(some[:, 3]), some[:, 5] == 1, some[:, 6] == 1
        fine = some[known & flat]
        errors, tilts = 1000 * np.abs(fine[:, 3]), fine[:, 4]
        print(f"  {zone:15}: knows {100 * known.mean():3.0f} %, height off by {np.median(errors):4.1f} mm (95 %: {np.percentile(errors, 95):5.1f}), normal by {np.median(tilts):3.1f}° (95 %: {np.percentile(tilts, 95):4.1f}), "
              f"calls {100 * (fine[:, 8] < 1e-3).mean():3.0f} % of the good places good, and {100 * (some[found, 7] == 0).mean():4.1f} % of its {found.sum()} safe places are not", flush=True)


def main():
    count = int(sys.argv[sys.argv.index("--count") + 1]) if "--count" in sys.argv else 2
    which = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else ""
    stairs = dict(stairs=(0.1, 0.3), edge=1.9)
    grounds = [("humanoid, level", "walk", {}), ("humanoid, 5° up", "walk", dict(slope=5)), ("humanoid, 10° up, begins at 1.9 m", "walk", dict(slope=10, edge=1.9)),
               ("humanoid, stairs up, begin at 1.9 m", "walk", stairs), ("humanoid, stairs down, begin at 1.9 m", "walk", dict(stairs=(-0.1, 0.3), edge=1.9)),
               ("humanoid, plates of up to 2 cm", "walk", dict(rough=0.02)), ("humanoid, snow of 2 cm", "walk", dict(sink=0.02)),
               ("four legs, 10° up", "trot", dict(slope=10)), ("four legs, stairs up, begin at 1.9 m", "trot", stairs)]
    for name, what, more in grounds:
        if name.startswith(which):
            for how in ("sees-only", "sees"):
                tell(f"{name}, {'with feet' if how == 'sees' else 'only eyes'}", [walks((what, how, 7.0 if "sink" in more else 18.0, dict(more, seed=seed))) for seed in range(count)])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
