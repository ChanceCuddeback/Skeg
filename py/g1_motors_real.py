"""The motors of our simulated G1 against those of a real one, from recordings by NVIDIA.

    pip install mujoco==4.2.0 numpy scipy pyarrow
    cargo build --release -p ua-legs --bin in_mujoco
    python py/g1_motors_real.py [folder]              # what the recordings say by themselves, and how far off the simulation is
    python py/g1_motors_real.py [folder] --write      # also writes `tests/reference/g1_motors.txt` for the tests in Rust
    python py/g1_motors_real.py [folder] --fit        # finds the numbers again, takes some 3 minutes

The recordings are from [Anchor-Lab](https://huggingface.co/datasets/nvidia/Anchor-Lab) (NVIDIA, Apache License 2.0). It downloads what it needs, some 120 MB, into `folder`, or else into `~/.cache/skeg/anchor-lab`.

A real G1 hangs from straps around its chest, and moves its right leg. For each joint, we know what somebody asked for, where it was and how fast it moved, 500 times per second. `tau_est` is what the robot itself makes of the
currents of its motors. **Nobody measured a torque.** The robot gets the same commands in MuJoCo here, and then both are compared.

It fits with the leg in two poses (`FITTED`), and judges with the third pose and with kinds of motion that it never fitted (`JUDGED`). `docs/real/G1.md` says what came out.
"""
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers
from mujoco_legs import Controller
from mujoco_robot import describe

ROOT = Path(__file__).resolve().parent.parent
FROM = "https://huggingface.co/datasets/nvidia/Anchor-Lab/resolve/main/data"
JOINTS = ["hip pitch", "hip roll", "hip yaw", "knee", "ankle pitch", "ankle roll"]

# Each with the time when somebody recorded it.
SLOW = {
    "hip-pitch": ("a-neutral-20260407-143149", "b-forward-bent-20260407-152101", "c-back-extended-20260407-171442"),
    "hip-roll": ("a-neutral-20260407-184452", "b-forward-bent-20260408-102518", "c-back-extended-20260408-104330"),
    "hip-yaw": ("a-neutral-20260408-112510", "b-forward-bent-20260408-114239", "c-back-extended-20260408-115858"),
    "knee": ("a-neutral-20260408-124809", "b-forward-bent-20260408-130516", "c-back-extended-20260408-132153"),
    "ankle-pitch": ("a-neutral-20260408-141645", "b-forward-bent-20260408-143752", "c-back-extended-20260408-145544"),
    "ankle-roll": ("a-neutral-20260408-151801", "b-forward-bent-20260408-153710", "c-back-extended-20260408-155507"),
}
STEPS = {
    "hip-pitch": ("a-neutral-20260407-142507", "b-forward-bent-20260407-151629", "c-back-extended-20260407-171049"),
    "hip-roll": ("a-neutral-20260407-184110", "b-forward-bent-20260408-102126", "c-back-extended-20260408-103936"),
    "hip-yaw": ("a-neutral-20260408-111515", "b-forward-bent-20260408-113807", "c-back-extended-20260408-115441"),
    "knee": ("a-neutral-20260408-124417", "b-forward-bent-20260408-130052", "c-back-extended-20260408-131809"),
    "ankle-pitch": ("a-neutral-20260408-141256", "b-forward-bent-20260408-143342", "c-back-extended-20260408-145147"),
    "ankle-roll": ("a-neutral-20260408-151409", "b-forward-bent-20260408-153259", "c-back-extended-20260408-155122"),
}
alone = lambda kind, which, pose: [f"g1_leg_single_joint/g1-leg-single-joint-{joint}-{kind}-pose-{names[pose]}" for joint, names in which.items()]
together = lambda *names: [f"g1_leg_multijoint/g1-leg-multijoint-{name}" for name in names]
FITTED = [
    together("independent-multisine-pose-a-trial-004-20260408-174312", "slow-wave-pose-a-trial-005-20260408-174507", "wave-sine-pose-a-trial-001-20260408-173950"),
    together("independent-multisine-pose-b-trial-009-20260408-174900", "slow-wave-pose-b-trial-010-20260408-174959", "wave-sine-pose-b-trial-006-20260408-174604"),
]
# Another pose, and two kinds of motion that are not above. In all of these, the whole leg moves.
JUDGED = together("multi-freq-pose-c-trial-012-20260408-175205", "wave-chirp-pose-c-trial-013-20260408-175255")
# Another pose, one joint at a time, and it jumps from place to place.
JUDGED_ALONE = alone("step", STEPS, 2)

# In N m/rad and N m s/rad, for all joints: those of `g1_ankle_swing_example.cpp` in `unitree_sdk2` of Unitree. The recordings do not say which gains they used, but `gains` finds these for the right leg.
STIFF = np.array([60, 60, 60, 100, 40, 40] * 2 + [60, 40, 40] + [40] * 14, dtype=float)
DAMPS = np.array([1, 1, 1, 2, 1, 1] * 2 + [1] * 17, dtype=float)
LEG = slice(6, 12)

# What the motors of the leg are like: the inertia behind their gears in kg m², friction in N m, and how late they hear a command in s. One number for the friction is the usual one of MuJoCo, which creeps.
# That is how our simulation was before we had these recordings:
BEFORE = dict(inertia=[0.01] * 6, friction=0.3, late=0.002)
# Of the maker: `unitree_actuators.py` in `unitree_rl_lab`, at commit `4960b84732b0`. Each joint of the ankle has two motors.
INERTIA = [0.01017752, 0.025101925, 0.01017752, 0.025101925, 0.00721945, 0.00721945]
MAKER = dict(inertia=INERTIA, friction=np.array([1.6, 2.4, 1.6, 2.4, 1.2, 1.2]), late=0.005)
# Joints that share two motors: the ankles and the waist, first pitch and then roll. See `shared` in `mujoco_robot.py`.
PAIRS = [(4, 5), (10, 11), (14, 13)]


def record(name, folder):
    """A recording: what somebody asked for, where the joints were, how fast they moved, and the torques that the robot believed in, each with a column for each joint, every 2 ms."""
    import pyarrow.parquet as parquet

    file = folder / f"{name.split('/')[-1]}.parquet"
    if not file.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(part), f"{FROM}/{name}.parquet"], check=True)
        part.rename(file)
    table = parquet.read_table(file)
    fields, times, values = (table[column].to_numpy(zero_copy_only=False) for column in ("field", "time_ns", "value"))
    times = (times - times.min()) / 1e9
    now = np.arange(times.min() + 0.02, times.max() - 0.02, 0.002)

    def column(joint, what):
        its = fields == f"right_{joint.replace(' ', '_')}/{what}"
        order = np.argsort(times[its], kind="stable")
        return np.interp(now, times[its][order], values[its][order])

    return [np.array([column(joint, what) for joint in JOINTS]).T for what in ("command_q", "actual_q", "dq", "tau_est")]


def ours():
    """Our G1, from the program that steers it: its links, its base, and its motors."""
    program = Controller(0.4, "walk")
    program.program.stdin.close()
    program.program.wait()
    rows = program.links.reshape(-1, 25)
    return (rows, program.base), dict(inertia=rows[LEG, 24], friction=np.broadcast_to(program.sticky, 29)[LEG], late=0.005)


def hanging(robot, motors, hold="chest"):
    """The whole robot in the air. `hold`: "pelvis" or "chest" if that cannot move at all, or how far above the joint of the chest two straps hold it, in m. They go up to one hook, 80 cm higher."""
    rows, base = robot[0].copy(), robot[1]
    inertia, friction = np.array(motors["inertia"]), motors["friction"]
    # Both legs have the same motors, the waist turns with one like the hip, and it leans with two like those of the ankle. Those of the arms hardly move here.
    rows[:, 24] = np.r_[inertia, inertia, inertia[2], inertia[[5, 4]], [0.0036] * 14]
    is_measured = np.ndim(friction) > 0
    if is_measured:
        friction = np.r_[friction, friction, friction[2], friction[[5, 4]], [0.5] * 14]
    is_strap = not isinstance(hold, str)
    # The y axis of the chest points down here, and z to the left.
    wide, long = 0.15, 0.8
    spots = "".join(f'<site name="strap{i}" pos="0 {-hold} {z}"/>' for i, z in enumerate((-wide, wide))) if is_strap else ""
    text = describe(rows, base, [0, 0, -9.81], options='timestep="0.001" integrator="implicitfast"', extra=lambda link: spots if link == 14 else "", sticky=friction, pairs=PAIRS if is_measured else ())
    if hold == "pelvis":
        text = text.replace('<freejoint name="base"/>', "")
    pulls = "".join(f'<position joint="j{i}" kp="{stiff}" kv="{damps}"/>' for i, (stiff, damps) in enumerate(zip(STIFF, DAMPS)))
    more = f"<actuator>{pulls}</actuator>"
    if hold == "chest":
        more += '<equality><weld body1="b14" solref="0.004 1"/></equality>'
    if is_strap:
        plain = mujoco.MjModel.from_xml_string(text)
        data = mujoco.MjData(plain)
        mujoco.mj_forward(plain, data)
        x, y, z = data.body("b14").xpos + [0, 0, hold + long]
        text = text.replace("<worldbody>", f'<worldbody><site name="hook" pos="{x} {y} {z}"/>', 1)
        more += "<tendon>" + "".join(f'<spatial stiffness="20000" damping="200" springlength="0 {np.hypot(wide, long)}"><site site="strap{i}"/><site site="hook"/></spatial>' for i in range(2)) + "</tendon>"
    return mujoco.MjModel.from_xml_string(text.replace("</mujoco>", more + "</mujoco>"))


def play(model, asked, late, settles=2.0):
    """What the right leg does in the simulation with these commands: where its joints are, how fast they move, and what the motors do."""
    time = np.arange(len(asked)) * 0.002
    heard = np.array([np.interp(time - late, time, column) for column in asked.T]).T
    before = int(settles / 0.002)
    controls = np.zeros((2 * (before + len(asked)), 29))
    controls[:, LEG] = np.repeat(np.r_[np.repeat(heard[:1], before, axis=0), heard], 2, axis=0)
    data = mujoco.MjData(model)
    places, speeds = ([int(getattr(model.joint(f"j{i}"), what)[0]) for i in range(6, 12)] for what in ("qposadr", "dofadr"))
    data.qpos[places] = asked[0]
    kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
    start = np.zeros(mujoco.mj_stateSize(model, kind))
    mujoco.mj_getState(model, data, start, kind)
    states = rollout.rollout(model, data, start[None], controls[None])[0][0, 2 * before :: 2]
    q, v = states[:, 1 + np.array(places)], states[:, 1 + model.nq + np.array(speeds)]
    return q, v, STIFF[LEG] * (heard - q) - DAMPS[LEG] * v


def off(a, b):
    """The error of each joint. (Root mean square.)"""
    return np.sqrt(np.mean((a - b) ** 2, axis=0))


def gains(run):
    """What gains the robot used, from `tau_est` = stiffness · (command - place) - damping · speed + an offset. The last number is how late it heard the command, in ms."""
    asked, q, v, torque = run
    rows = []
    for j in range(6):
        columns = np.c_[asked[:, j] - q[:, j], -v[:, j], np.gradient(asked[:, j], 0.002), np.ones(len(q))]
        found = np.linalg.lstsq(columns, torque[:, j], rcond=None)[0]
        rows.append([found[0], found[1], found[3], np.std(torque[:, j] - columns @ found), -1e3 * found[2] / found[0]])
    return np.array(rows)


def still(robot, q):
    """What the motors of the right leg need so that it stays where it is, for each row of `q`, if the pelvis is upright."""
    model = hanging(robot, BEFORE, "pelvis")
    data, needs = mujoco.MjData(model), []
    places, speeds = ([int(getattr(model.joint(f"j{i}"), what)[0]) for i in range(6, 12)] for what in ("qposadr", "dofadr"))
    for place in q:
        data.qpos[places] = place
        mujoco.mj_forward(model, data)
        needs.append(data.qfrc_bias[speeds])
    return np.array(needs)


def slowly(run, robot, j):
    """While a joint goes up and down slowly: the torque in the middle between both ways, which holds the leg, what the weight of our leg says, and half of what is between them, which is friction."""
    _, q, _, torque = run
    calm = butter(4, 3, fs=500, output="sos")
    q, torque = (sosfiltfilt(calm, x, axis=0) for x in (q, torque))
    speed = np.gradient(q[:, j], 0.002)
    weight = still(robot, q[::5])[:, j]
    rows = []
    edges = np.linspace(*np.quantile(q[:, j], [0.15, 0.85]), 7)
    for low, high in zip(edges[:-1], edges[1:]):
        here = (q[:, j] >= low) & (q[:, j] < high)
        up, down = here & (speed > 0.03), here & (speed < -0.03)
        if min(up.sum(), down.sum()) > 10:
            both = torque[up, j].mean(), torque[down, j].mean()
            rows.append([np.mean(both), weight[here[::5]].mean(), (both[0] - both[1]) / 2])
    return np.mean(rows, axis=0)


FACTORS = np.array([0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0])


def errors(robot, motors, runs, hold="chest"):
    """How far off the simulation is, for each joint over all of these runs: places in mrad, and torques in N m."""
    model = hanging(robot, motors, hold)
    found = [play(model, run[0], motors["late"]) for run in runs]
    join = lambda of, i: np.concatenate([x[i] for x in of])
    return 1e3 * off(join(found, 0), join(runs, 1)), off(join(found, 2), join(runs, 3))


def try_out(robot, start, name, factors, runs, hold="chest"):
    """The errors of the places, for each joint and with each of these factors on one of the numbers. A joint cares little about the numbers of the others, so all of them change at once."""
    return np.array([errors(robot, start | {name: np.array(start[name]) * factor}, runs, hold)[0] for factor in factors]).T


def fit_friction(robot, start, runs, hold="chest"):
    """The friction with which the simulation is closest to `runs`: the lowest point of a parabola through the best factor and those next to it. Twice."""
    motors = start
    for _ in range(2):
        found = []
        for row in try_out(robot, motors, "friction", FACTORS, runs, hold):
            i = np.clip(np.argmin(row), 1, len(row) - 2)
            a, b, _ = np.polyfit(FACTORS[i - 1 : i + 2], row[i - 1 : i + 2] ** 2, 2)
            found.append(np.clip(-b / (2 * a), FACTORS[i - 1], FACTORS[i + 1]) if a > 0 else FACTORS[np.argmin(row)])
        motors = motors | dict(friction=motors["friction"] * np.array(found))
    return motors


def naive(robot, runs):
    """Somebody without a simulation: each joint is where it should be, and the motors only hold the leg."""
    holds = np.concatenate([np.repeat(still(robot, run[0][::5]), 5, axis=0)[: len(run[0])] for run in runs])
    asked, real, torques = (np.concatenate([run[i] for run in runs]) for i in (0, 1, 3))
    return 1e3 * off(asked, real), off(holds, torques)


def show(name, numbers, digits=1):
    print(f"{name:>40} " + " ".join(f"{x:11.{digits}f}" for x in numbers), flush=True)


def compare(robot, now, folder):
    """The main result: recordings that nobody fitted."""
    runs = [record(name, folder) for name in JUDGED]
    ways = {"without a simulation": naive(robot, runs), "before": errors(robot, BEFORE, runs), "all numbers of the maker": errors(robot, MAKER, runs), "now": errors(robot, now, runs)}
    ways |= {"before, on straps": errors(robot, BEFORE, runs, 0.45), "now, on straps": errors(robot, now, runs, 0.45), "now, if the pelvis could not move": errors(robot, now, runs, "pelvis")}
    for i, (unit, digits) in enumerate((("places, mrad", 1), ("torques, N m", 2))):
        print(f"\nThe whole leg moves, {unit}")
        for name, both in ways.items():
            show(name, both[i], digits)
    # Here, only one joint of each run counts.
    alone = [record(name, folder) for name in JUDGED_ALONE]
    of = lambda f: np.array([[both[j] for both in f([run])] for j, run in enumerate(alone)]).T
    ways = {"without a simulation": of(lambda runs: naive(robot, runs)), "before": of(lambda runs: errors(robot, BEFORE, runs)), "all numbers of the maker": of(lambda runs: errors(robot, MAKER, runs)), "now": of(lambda runs: errors(robot, now, runs))}
    for i, (unit, digits) in enumerate((("places, mrad", 1), ("torques, N m", 2))):
        print(f"\nOne joint moves from place to place, {unit}")
        for name, both in ways.items():
            show(name, both[i], digits)


def check():
    """Friction in the simulation is what it should be. Somebody pushes a leg that hangs without weight."""
    robot = (np.array([[-1 if i in (0, 6, 12) else i - 1, 0, 0, 0, -0.1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0.1, 0, 0, 0, 1e-3, 0, 0, 1e-3, 0, 1e-3, 0.005] for i in range(29)], dtype=float), np.array([1.0, 0, 0, 0, 1, 0, 0, 1, 0, 1]))
    robot[0][15:, 0] = 14
    sticky = np.ones(29)
    sticky[5] = sticky[11] = 0.5

    def turns(pitch, roll, sticky=sticky, pairs=PAIRS, joints=(4, 5)):
        model = mujoco.MjModel.from_xml_string(describe(*robot, [0, 0, 0], options='timestep="0.001" integrator="implicitfast"', sticky=sticky, pairs=pairs).replace('<freejoint name="base"/>', ""))
        data = mujoco.MjData(model)
        (first, then), (a, b) = ([int(getattr(model.joint(f"j{i}"), what)[0]) for i in joints] for what in ("dofadr", "qposadr"))
        for _ in range(300):
            data.qfrc_applied[first], data.qfrc_applied[then] = pitch, roll
            mujoco.mj_step(model, data)
        return abs(data.qpos[a]), abs(data.qpos[b])

    assert max(turns(0.9, 0)) < 1e-3 and turns(1.2, 0)[0] > 0.01, "each joint sticks up to its own friction"
    assert max(turns(0, 0.45)) < 1e-3 and turns(0, 0.6)[1] > 0.01, "and the other one of a pair, too"
    assert max(turns(0.9, 0, joints=(3, 2))) < 1e-3 and turns(1.2, 0, joints=(3, 2))[0] > 0.01, "a joint with a motor of its own sticks, too"
    assert turns(1.5, 0.2)[1] > 10 * max(turns(0, 0.2)[1], 1e-5), "while one of a pair turns, the other one is free"
    assert turns(0.25, 0, 0.3, ())[0] > 1e-3, "the usual friction of MuJoCo creeps"


def write(folder):
    """A bit of these recordings for `tests/g1_motors.rs`: 20 s for each joint, every 20 ms, and where the other joints were meanwhile."""
    answers = Answers("g1_motors", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/g1_motors.txt"
    for j, name in enumerate(JUDGED_ALONE):
        asked, q, _, _ = record(name, folder)
        joint = JOINTS[j].replace(" ", "_")
        for what, x in (("others", q.mean(axis=0)), ("asked", asked[:10000:10, j]), ("real", q[:10000:10, j])):
            answers[f"{joint}.{what}"] = x.round(4)
    answers.save(tolerance=1e-9)
    text = answers.file.read_text().split("\n", 1)[1]
    answers.file.write_text("# Written by py/g1_motors_real.py. Do not edit. Parts of recordings from Anchor-Lab, https://huggingface.co/datasets/nvidia/Anchor-Lab, by NVIDIA, under the Apache License 2.0. We kept every tenth step and four digits.\n" + text)


if __name__ == "__main__":
    check()
    given = [x for x in sys.argv[1:] if not x.startswith("-")]
    folder = Path(given[0]) if given else Path.home() / ".cache/skeg/anchor-lab"
    robot, now = ours()
    show_names = lambda: print(" " * 41 + " ".join(f"{joint:>11}" for joint in JOINTS))
    show_names()
    found = np.mean([gains(record(name, folder)) for name in FITTED[0][:1] + FITTED[1][:1] + JUDGED], axis=0).T
    for name, row in zip(("stiffness, N m/rad", "damping, N m s/rad", "offset of tau_est, N m", "what is left, N m", "command is late by, ms"), found):
        show(name, row, 2)
    slow = np.array([[slowly(record(name, folder), robot, j) for j, name in enumerate(alone("slow-ramp", SLOW, pose))] for pose in range(3)]).transpose(0, 2, 1)
    for pose, rows in zip("abc", slow):
        for name, row in zip(("holds, N m", "weight of our leg, N m", "friction, N m"), rows):
            show(f"pose {pose}: {name}", row, 2)
    if "--write" in sys.argv:
        write(folder)
    if "--fit" in sys.argv:
        runs = [[record(name, folder) for name in names] for names in FITTED]
        start = dict(inertia=INERTIA, friction=slow[:2, 2].mean(axis=0), late=0.005)
        print()
        for name, its, hold in (("poses a and b", runs[0] + runs[1], "chest"), ("only pose a", runs[0], "chest"), ("only pose b", runs[1], "chest"), ("on straps", runs[0] + runs[1], 0.45)):
            found = fit_friction(robot, start, its, hold)
            show(f"friction, {name}, N m", found["friction"], 2)
            if name == "poses a and b":
                best = found
        for factor, row in zip((0.01, 0.5, 1, 2, 4, 8), try_out(robot, best, "inertia", (0.01, 0.5, 1, 2, 4, 8), runs[0] + runs[1]).T):
            show(f"inertia of the maker · {factor}, mrad", row, 1)
        for late in (0, 0.0025, 0.005, 0.0075, 0.01):
            show(f"{1e3 * late:.1f} ms late, mrad", errors(robot, best | dict(late=late), runs[0] + runs[1])[0], 1)
    if "--no-table" not in sys.argv:
        show_names()
        compare(robot, now, folder)
