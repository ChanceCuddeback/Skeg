"""Do our estimators work on a real robot? An ANYmal D walked through snow and over stairs, and carried a very good satellite receiver.

    pip install numpy numcodecs scipy
    cargo build --release -p ua-legs --bin anymal_real
    python py/anymal_real.py
    python py/anymal_real.py /tmp/grandtour --mission SPX-1

It takes three missions of the GrandTour dataset of ETH Zürich, and loads them into a cache outside of this repo if they are not there yet (about 1.2 GB). `docs/real/ANYMAL.md` says what comes out and where the data is from.

Our code only gets what the sensors of the robot say: a gyroscope, an accelerometer, and angles, speeds and torques of 12 joints. It has to find out itself which feet stand. The satellites, a surveyor's laser
and the robot's own estimator are only there to judge it.

- `--check` looks at one thing after the other that could be read wrongly: axes, the order of the joints, and clocks.
- `--try` changes the numbers of our estimator one after the other.
- `--write` writes `examples/ua-legs/tests/reference/anymal.txt`: 4 s in which it starts to walk, for a test.
"""
import json
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from numcodecs import get_codec
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = ROOT / "target/release/anymal_real"
CACHE = Path.home() / ".cache/skeg/grandtour"
FILES = "https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve/af6b6dd6f91696f8ec8c98134e195514834911b2"
# What the dataset calls them, and the date that is their folder.
MISSIONS = {"SNOW-1": "2024-11-03-07-52-45", "SPX-1": "2024-11-02-17-10-25", "PIL-2": "2024-11-11-12-42-47"}
TOPICS = ("anymal_imu", "anymal_state_actuator", "anymal_state_state_estimator", "cpt7_ie_tc_odometry", "prism_position")
FEET = ("LF", "RF", "LH", "RH")
# In 1/s.
RATE = 400.0
# Where the receiver is on the robot, in m, and that it is upside down. From `tf.yaml` of the missions, and `--check` measures it.
RECEIVER, FLIPPED = np.array([0.0764, -0.0361, 0.2803]), Rotation.from_quat([1, 0, 0, 0])
# Where the prism for the laser is, in m. The files here do not say it, so this is what fits best to the receiver in SPX-1, see `--check`.
PRISM = np.array([0.346, -0.050, 0.439])
# From the maker's description: the gyroscope and accelerometer are turned by half a turn about y.
IMU = Rotation.from_quat([0, 1, 0, 0])


def array(folder):
    """One array of numbers in the format zarr 2, without any code from the file."""
    its = json.loads((folder / ".zarray").read_text())
    kind, (count, *rest), (chunk, *_) = np.dtype(its["dtype"]), its["shape"], its["chunks"]
    assert kind.kind in "fiu" and not its["filters"] and its["order"] == "C" and its["chunks"][1:] == rest
    codec, parts = get_codec(its["compressor"]) if its["compressor"] else None, []
    for i in range(-(-count // chunk)):
        raw = (folder / ".".join([str(i)] + ["0"] * len(rest))).read_bytes()
        # They are much longer than what is in them.
        parts.append(np.frombuffer(codec.decode(raw) if codec else raw, kind).reshape([-1, *rest])[: count - i * chunk].astype(float))
    return np.concatenate(parts)


def fetch(folder, mission, topic):
    place = folder / MISSIONS[mission] / topic
    if not place.is_dir():
        place.parent.mkdir(parents=True, exist_ok=True)
        print(f"loading {mission}, {topic} ...", file=sys.stderr, flush=True)
        with urllib.request.urlopen(f"{FILES}/{MISSIONS[mission]}/data/{topic}.tar", timeout=60) as answer, tarfile.open(fileobj=answer, mode="r|") as tar:
            tar.extractall(place.parent, filter="data")
    return place


class Mission:
    """Everything at the same times, 400 per second. Each sensor has a clock of its own, so what it says is interpolated."""

    def __init__(self, folder, name):
        imu, motors, own, sky, prism = (fetch(folder, name, topic) for topic in TOPICS)
        since = array(imu / "timestamp")
        self.name, start = name, since[0]
        t_motors, t_own, self.t_sky = (array(topic / "timestamp") - start for topic in (motors, own, sky))
        since -= start
        self.t = t = np.arange(max(t_motors[0], t_own[0], 0), min(since[-1], t_motors[-1], t_own[-1]), 1 / RATE)
        at = lambda times, rows: np.array([np.interp(t, times, column) for column in np.atleast_2d(rows.T)]).T
        turns = lambda times, rows: smooth_turns(t, times, rows)
        joints = [at(t_motors, np.array([array(motors / f"{i:02d}_state_joint_{what}") for i in range(12)]).T) for what in ("position", "velocity", "torque")]
        self.angles, self.speeds, self.torques = joints
        # In their own axes.
        self.gyro, self.pull = at(since, array(imu / "ang_vel")), at(since, array(imu / "lin_acc"))
        # What the robot's own estimator says: where it is, how it is turned, how it moves in its own axes, and which feet stand.
        self.own_place, self.own_turn = at(t_own, array(own / "pose_pos")), turns(t_own, array(own / "pose_orien"))
        self.own_speed, self.own_turning = at(t_own, array(own / "twist_lin")), at(t_own, array(own / "twist_ang"))
        nearest = np.clip(np.searchsorted(t_own, t), 0, len(t_own) - 1)
        # Not `_contact`, which is 1 all the time. This one is 0 in the air, 1 on the ground, and 2 if it slides.
        self.own_stands = np.array([array(own / f"{foot}_FOOT_state")[nearest] for foot in FEET]).T > 0.5
        self.own_pushes = at(t_own, np.array([array(own / f"{foot}_FOOT_wrench_force")[:, 2] for foot in FEET]).T)
        self.own_angles = at(t_own, array(own / "joint_positions"))
        # What the satellites say: where the receiver is, and how it is turned.
        self.sky_place, self.sky_turn = array(sky / "pose_pos"), Rotation.from_quat(array(sky / "pose_orien"))
        self.t_prism, self.prism = array(prism / "timestamp") - start, array(prism / "point")

    def feels(self):
        return np.c_[self.t, self.angles, self.speeds, self.torques, self.gyro, self.pull]


def smooth_turns(t, times, quaternions):
    """At other times. Quaternions have x, y, z, w here, as in ROS."""
    fixed = quaternions * np.sign(np.r_[1, np.cumprod(np.sign(np.sum(quaternions[1:] * quaternions[:-1], axis=1)))])[:, None]
    return Rotation.from_quat(np.array([np.interp(t, times, column) for column in fixed.T]).T)


class Path3:
    """Where the base is and how it is turned, at the times of a mission."""

    def __init__(self, place, turn, stands=None):
        self.place, self.turn, self.stands = place, turn, stands


def ours(mission, told=None, options=(), since=0.0):
    rows = mission.feels() if told is None else np.c_[mission.feels(), told]
    first = np.searchsorted(mission.t, since)
    text = "\n".join(" ".join(f"{x:.9g}" for x in row) for row in rows[first:]) + "\n"
    out = subprocess.run([PROGRAM, *map(str, options)], input=text, capture_output=True, text=True, check=True).stdout
    out = np.array([line.split() for line in out.splitlines()], dtype=float)
    # Before it starts, it stays where it is.
    out = np.r_[np.repeat(out[:1], first, axis=0), out]
    path = Path3(out[:, :3], Rotation.from_quat(out[:, [4, 5, 6, 3]]), out[:, 14:18] > 0.5)
    path.speed, path.pushes, path.offset = out[:, 7:10], out[:, 10:14], out[:, 18:21]
    return path


# So many steps are 0.2 s.
SMOOTH = 81
# From this speed on, it walks, in m/s.
WALKS = 0.15


def moves(place, step):
    """How fast something moves, over about 0.2 s, because the steps of a robot shake whatever it carries."""
    return savgol_filter(place, SMOOTH, 2, deriv=1, delta=step, axis=0)


class Judge:
    """The truth: where the receiver on the back of the robot is, at the times of the mission, as long as satellites say so."""

    def __init__(self, mission):
        t, first, last = mission.t, *mission.t_sky[[0, -1]]
        self.within = np.flatnonzero((t >= first) & (t <= last))
        self.t = t[self.within]
        self.place = np.array([np.interp(self.t, mission.t_sky, column) for column in mission.sky_place.T]).T
        self.turn = smooth_turns(self.t, mission.t_sky, mission.sky_turn.as_quat()) * FLIPPED.inv()
        self.speed = self.turn.inv().apply(moves(self.place, 1 / RATE))
        # How far it walked, from its smooth speed, so that shaking does not count.
        flat = moves(self.place, 1 / RATE)
        fast = np.linalg.norm(flat, axis=1)
        self.far = np.r_[0, np.cumsum(np.where(fast > 0.05, fast, 0))[:-1]] / RATE
        # It rests a lot, and at the end, it lies on its belly. That is easy, so speeds only count while it walks, and not next to a gap.
        self.walks = (fast > WALKS) & (np.arange(len(fast)) >= SMOOTH) & (np.arange(len(fast)) < len(fast) - SMOOTH)
        self.mission = mission

    def of(self, path):
        """Where a path puts the receiver, and how the base is turned."""
        turn = path.turn[self.within]
        return path.place[self.within] + turn.apply(RECEIVER), turn

    def speeds(self, path):
        """How far off the speed is in the axes of the robot: ahead, to the side and up. Nobody knows which way is north, so that does not matter here."""
        place, turn = self.of(path)
        off = turn.inv().apply(moves(place, 1 / RATE)) - self.speed
        return off[self.walks]

    def drifts(self, path, length):
        """After so many m, how far off is it? Each piece begins at the right place and looks the right way. Returns how far it is off on the level and up, in m, and how far it is turned, in rad."""
        place, turn = self.of(path)
        yaw = lambda turn: Rotation.from_euler("z", turn.as_euler("ZYX")[..., 0])
        out = []
        for begin in np.searchsorted(self.far, np.arange(0, self.far[-1] - length, 1.0)):
            end = np.searchsorted(self.far, self.far[begin] + length)
            right, its = (yaw(turns[begin]).inv() for turns in (self.turn, turn))
            off = its.apply(place[end] - place[begin]) - right.apply(self.place[end] - self.place[begin])
            turned = yaw(self.turn[begin]).inv() * yaw(self.turn[end]) * (yaw(turn[begin]).inv() * yaw(turn[end])).inv()
            out.append([np.linalg.norm(off[:2]), off[2], turned.magnitude()])
        return np.array(out)

    def whole(self, path):
        """How far off the whole path is on average (RMS), if it is moved and turned about the vertical so that it fits best. (Absolute trajectory error.)"""
        return fitted(self.of(path)[0], self.place)

    def by_laser(self, path):
        """The same, against the prism that a surveyor's instrument followed. That has gaps, but it is there for more of the way."""
        t, at = self.mission.t, self.mission.t_prism
        both = (at > self.t[0]) & (at < self.t[-1])
        here = np.array([np.interp(at[both], self.t, column) for column in (self.place + self.turn.apply(PRISM - RECEIVER)).T]).T
        if fitted(here, self.mission.prism[both]) > 0.2:
            # In SNOW-1, the laser and the satellites do not agree, so one of them is wrong.
            return np.nan
        place = path.place + path.turn.apply(PRISM)
        return fitted(np.array([np.interp(at, t, column) for column in place.T]).T, self.mission.prism)

    def tilts(self, path):
        """How far off what is up is, in rad."""
        _, turn = self.of(path)
        up = lambda turns: turns.inv().apply([0, 0, 1])
        return np.linalg.norm(up(turn) - up(self.turn), axis=1)


def fitted(places, truth):
    """How far off a path is (RMS), after it is moved and turned about the vertical so that it fits best."""
    a, b = places - places.mean(axis=0), truth - truth.mean(axis=0)
    angle = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a[:, :2] * b[:, :2]))
    return np.sqrt(np.mean(np.sum((Rotation.from_euler("z", angle).apply(a) - b) ** 2, axis=1)))


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=0))


def head():
    print(f"{'':44s}{'speed is off by, m/s':>32s}{'after 10 m, it is off by':>27s}{'whole path, m':>16s}{'up':>7s}{'feet as':>9s}")
    print(f"{'':44s}{'ahead':>8s}{'aside':>8s}{'up':>8s}{'mean':>8s}{'level, %':>10s}{'up, %':>8s}{'turned °':>9s}{'sky':>8s}{'laser':>8s}{'°':>7s}{'theirs, %':>10s}")


def row(name, judge, path):
    speeds, drifts, feet = judge.speeds(path), judge.drifts(path, 10.0), ""
    if path.stands is not None:
        # Only while it walks.
        there = judge.within[judge.walks]
        feet = f"{100 * np.mean(path.stands[there] == judge.mission.own_stands[there]):10.1f}"
    # Off by 1 m after 10 m is 10 %.
    print(f"{name:44s}" + "".join(f"{x:8.3f}" for x in rms(speeds)) + f"{speeds[:, 0].mean():+8.3f}{10 * rms(drifts[:, 0]):10.2f}{10 * drifts[:, 1].mean():+8.2f}{np.degrees(rms(drifts[:, 2])):9.2f}"
          + f"{judge.whole(path):8.2f}{judge.by_laser(path):8.2f}{np.degrees(rms(judge.tilts(path)[judge.walks])):7.2f}{feet}", flush=True)
    return 10 * rms(drifts[:, 0])


def knees(mission):
    """The simplest guess of which feet stand: those whose knee has to hold something, 10 N m or more."""
    return np.abs(mission.torques[:, 2::3]) > 10.0


# In the order of `Numbers` in `anymal.rs`: the radius of the feet, how fast a standing foot seems to be, the offset of the gyroscope and how fast it changes, and which push counts.
USUAL = (0.031455, 0.05, 0.02, 1e-4, 28)
# Only the gyroscope is trusted more. We saw what that does on SNOW-1 and SPX-1 before we chose it, and never tried anything else on PIL-2.
CHOSEN = (0.031455, 0.05, 0.0005, 1e-6, 28)


def compare(mission):
    judge = Judge(mission)
    walked = np.sum(judge.walks) / RATE
    print(f"\n{mission.name}: {judge.far[-1]:.0f} m under satellites, {judge.t[-1] - judge.t[0]:.0f} s, of which it walks {walked:.0f} s with {np.linalg.norm(judge.speed[judge.walks], axis=1).mean():.2f} m/s")
    head()
    row("the robot's own estimator", judge, Path3(mission.own_place, mission.own_turn, mission.own_stands))
    row("ours, as for the Go2", judge, ours(mission, options=USUAL))
    row("ours, trusts the gyroscope more", judge, ours(mission, options=CHOSEN))
    path = ours(mission, mission.own_stands, CHOSEN)
    path.stands = mission.own_stands
    row("  and hears from the robot which feet stand", judge, path)
    path = ours(mission, knees(mission), CHOSEN)
    path.stands = knees(mission)
    row("  and guesses it from the knees", judge, path)
    path = ours(mission, np.ones((len(mission.t), 4)), CHOSEN)
    path.stands = np.ones((len(mission.t), 4), dtype=bool)
    row("  and believes that all feet stand", judge, path)
    print(f"{'always as fast as on average':44s}" + "".join(f"{x:8.3f}" for x in rms(judge.speed[judge.walks] - judge.speed[judge.walks].mean(axis=0))))


def vary(mission):
    """One number after the other."""
    judge, found = Judge(mission), {}
    print(f"\n{mission.name}")
    head()
    for offset, drift in ((0.02, 1e-4), (0.002, 1e-5), (0.0005, 1e-6)):
        for slip in (0.02, 0.05, 0.1):
            numbers = (USUAL[0], slip, offset, drift, USUAL[4])
            found[numbers] = row(f"slip {slip}, offset {offset}, drift {drift}", judge, ours(mission, options=numbers))
    print("the best one:", min(found, key=found.get))
    for name, i, values in (("feet with a radius of", 0, (0.0, 0.02, 0.04)), ("a foot counts from", 4, (14, 42, 60))):
        for value in values:
            row(f"{name} {value}", judge, ours(mission, options=CHOSEN[:i] + (value,) + CHOSEN[i + 1 :]))


def check(mission):
    from scipy.ndimage import uniform_filter1d
    from scipy.optimize import least_squares
    print(f"\n{mission.name}")
    calm = lambda rows, count=40: uniform_filter1d(rows, count, axis=0)
    # How the receiver turns, in the axes of the robot.
    turn = mission.sky_turn * FLIPPED.inv()
    times, sky = mission.t_sky[:-1] + 0.0025, calm((turn[:-1].inv() * turn[1:]).as_rotvec() / 0.005, 20)
    at = lambda late, rows: np.array([np.interp(times + late, mission.t, column) for column in calm(rows).T]).T
    gyro = IMU.apply(mission.gyro)
    print("the gyroscope against the satellites, in the axes of the base, for each axis (correlation):", *(f"{np.corrcoef(a, b)[0, 1]:.2f}" for a, b in zip(sky.T, at(0, gyro).T)))
    print("  without turning it by half a turn:", *(f"{np.corrcoef(a, b)[0, 1]:.2f}" for a, b in zip(sky.T, at(0, mission.gyro).T)))
    lags = np.arange(-0.05, 0.0501, 0.0025)
    print(f"  they fit best if the clock of the robot is {1000 * lags[np.argmin([rms((sky - at(late, gyro)).ravel()) for late in lags])]:.1f} ms late")
    rest = uniform_filter1d(np.linalg.norm(mission.gyro, axis=1), 400) < 0.02
    print("the accelerometer at rest, in the axes of the base:", IMU.apply(mission.pull[rest]).mean(axis=0).round(2), "m/s²")
    print("measured angles, turned into speeds, over measured speeds:", np.round([np.sum(np.gradient(calm(a, 8)) * RATE * b) / np.sum(b * b) for a, b in zip(mission.angles.T, mission.speeds.T)], 2))
    print(f"angles of the motors against those that its estimator writes down, joint by joint: off by {np.abs(np.median(mission.angles - mission.own_angles, axis=0)).max():.4f} rad at most (median)")
    judge = Judge(mission)
    path = ours(mission, options=CHOSEN)
    print("how hard the ground pushes each foot, ours against theirs (correlation):", *(f"{np.corrcoef(a, b)[0, 1]:.3f}" for a, b in zip(path.pushes[800:].T, mission.own_pushes[800:].T)))
    stands = mission.own_stands.all(axis=1) & rest & (path.pushes.sum(axis=1) > 400)
    if stands.any():
        print(f"  all feet at rest: {path.pushes[stands].sum(axis=1).mean() / 9.81:.1f} kg for us, {mission.own_pushes[stands].sum(axis=1).mean() / 9.81:.1f} kg for them. The description has 57.0")
    # Where the receiver is: it moves as fast as the base, and more if the robot turns.
    off = calm(judge.speed - np.array([np.interp(judge.t, mission.t, column) for column in mission.own_speed.T]).T)[::10]
    rates = calm(gyro)[judge.within][::10]
    rows = np.concatenate([np.c_[[[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], np.eye(3)] for w in rates])
    print("the receiver, from how it moves if the robot turns:", np.linalg.lstsq(rows, off.ravel(), rcond=None)[0][:3].round(3), "m, and the dataset says", RECEIVER)
    seen = (mission.t_prism > judge.t[0]) & (mission.t_prism < judge.t[-1])
    times, prism = mission.t_prism[seen], mission.prism[seen]
    place, turn = np.array([np.interp(times, judge.t, column) for column in judge.place.T]).T, smooth_turns(times, judge.t, judge.turn.as_quat())
    off = lambda x: (Rotation.from_euler("z", x[0]).apply(place + turn.apply(x[1:4])) + x[4:7] - prism).ravel()
    starts = [np.r_[angle, 0, 0, 0.1, prism.mean(axis=0) - Rotation.from_euler("z", angle).apply(place).mean(axis=0)] for angle in range(7)]
    best = min((least_squares(off, start, loss="soft_l1", f_scale=0.05) for start in starts), key=lambda found: found.cost)
    print("the prism, from how it moves compared to the receiver:", (best.x[1:4] + RECEIVER).round(3), f"m. With ours, both are {100 * fitted(place + turn.apply(PRISM - RECEIVER), prism):.0f} cm apart (RMS)")


def write(mission):
    """A second at rest and the first three of a walk, 200 times per second. And how fast the base moves in its own axes, on average over each 0.2 s, from the satellites."""
    sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
    from common import Answers
    judge = Judge(mission)
    fast = np.linalg.norm(judge.speed, axis=1)
    begin = next(i for i in np.flatnonzero(judge.walks) if fast[i - 400 : i - 80].max() < 0.02) - 400
    rows = np.arange(begin, begin + 1600)
    # The base, below the receiver.
    speed = judge.turn.inv().apply(np.gradient(judge.place - judge.turn.apply(RECEIVER), 1 / RATE, axis=0))[rows]
    answers = Answers("anymal", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/anymal.txt"
    short = lambda x: [float(f"{v:.5g}") for v in np.ravel(x)]
    answers["feels"], answers["speeds"] = short(mission.feels()[judge.within[rows]][::2, 1:]), short(speed.reshape(-1, 80, 3).mean(axis=1))
    answers["stands"] = mission.own_stands[judge.within[rows]][::2]
    answers.save(tolerance=1e-4)


if __name__ == "__main__":
    given = [x for i, x in enumerate(sys.argv[1:], 1) if not x.startswith("-") and sys.argv[i - 1] != "--mission"]
    np.set_printoptions(linewidth=200, suppress=True)
    if "--write" in sys.argv:
        sys.exit(write(Mission(Path(given[0]) if given else CACHE, "PIL-2")))
    for name in [sys.argv[sys.argv.index("--mission") + 1]] if "--mission" in sys.argv else MISSIONS:
        mission = Mission(Path(given[0]) if given else CACHE, name)
        (check if "--check" in sys.argv else vary if "--try" in sys.argv else compare)(mission)
