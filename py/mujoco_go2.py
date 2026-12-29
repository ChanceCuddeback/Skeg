"""What a Go2 gains from planners on stairs, and from a controller that knows its motors, in MuJoCo.

    pip install mujoco==4.2.0
    cargo build --release -p ua-legs
    python py/mujoco_go2.py jumps         # with a controller that knows its motors, and with one that does not
    python py/mujoco_go2.py loads         # the same with something heavy on its back that nobody told it about
    python py/mujoco_go2.py stairs        # with each planner of `skeg_body::steps`, and without one. The stairs are others in each case, and it has to see them.
                                          # With names behind it, such as `none exact`, only those

It only has its own sensors, and its motors are always real ones here, see `does` in `mujoco_legs.py`. All that are compared get the same cases, and all cases are the same each time. Each table also goes to `output/go2`, as JSON.
"""
import json
import re
import sys
import time
from multiprocessing import Pool

import numpy as np

from mujoco_legs import ROOT, height, simulate, varied
from mujoco_sight import Sight

PLANS = ROOT / "examples/ua-legs/tests/reference/go2_jump.txt"
OUT = ROOT / "output/go2"
# How far it may sink, compared to how high it stood.
FELL = 0.7


def weak(run):
    """How often a motor could not do what it should, of all steps and all motors."""
    return float(np.mean(np.abs(run[:, 38:50] - run[:, -12:]) > 1e-6))


def told(knows, *more):
    return "+".join((*more, *(["motors"] if knows else [])))


def jump(job, **more):
    flight, plan, knows, load = job
    return simulate(0.4, 0.6, "go2-leap", [], 3, how=told(knows, f"plan:go2.{flight}.{plan}"), motors="real", load=load, **more)


def carry(job, **more):
    """It stands, trots ahead and to the side, and somebody shoves it with 120 N for 0.1 s: each time in another direction."""
    load, knows, case = job
    angle, moment = 0.3 + case * np.pi * (3 - 5**0.5), (1.0, 4.0, 7.0)[case % 3]
    shove = (moment, 0.1, (120 * np.cos(angle), 120 * np.sin(angle), 0))
    return simulate(0.3, 0.6, "go2", [shove], 9, how=told(knows), motors="real", load=load, **more)


def world(job):
    """Other stairs and another load in each case, see `varied`. The Go2 knows nothing about that."""
    rise, _, _, case, _ = job
    return varied(100 + case, stairs=(rise, 0.3))


def climb(job, **more):
    rise, planner, knows, case, seconds = job
    its = world(job)
    how = told(knows, "feels", "looks", *([planner] if planner != "none" else []))
    return simulate(0.4, its.pop("friction"), "go2", [], seconds, how=how, motors="real", sight=Sight(seed=100 + case, foot=0.06), **its, **more)


def is_up(run, seconds, stairs=None):
    return bool(run[-1, 0] > seconds - 0.1 and run[-1, 3] - height(run[-1, 1], 0, stairs) > FELL * run[0, 3])


def jumped(job):
    run = jump(job)
    return dict(up=is_up(run, 3), rise=float(run[:, 3].max() - run[0, 3]), far=float(run[-1, 1] - run[0, 1]), weak=weak(run))


def carried(job):
    """How high its body is and how far it leans in the last second. A load makes it sink little by little, so to count who is "up" would mostly show where one puts the limit."""
    run = carry(job)
    last = run[-500:]
    lean = np.degrees(np.arccos(np.clip(1 - 2 * (last[:, 5] ** 2 + last[:, 6] ** 2), -1, 1)))
    return dict(until=float(run[-1, 0]), high=float(last[:, 3].mean()), lean=float(lean.max()), weak=weak(run))


def climbed(job):
    run = climb(job)
    return dict(up=is_up(run, job[-1], world(job)["stairs"]), until=float(run[-1, 0]), weak=weak(run))


def count(pool, run, name, jobs):
    """One row of a table: how many of the jobs are still up."""
    start, found = time.time(), pool.map(run, jobs, chunksize=1)
    up = sum(x["up"] for x in found)
    print(f"{name}: {up} of {len(jobs)} are up, and a motor was too weak {100 * np.mean([x['weak'] for x in found]):.2f} % of the time ({time.time() - start:.0f} s)", flush=True)
    return dict(name=name, up=up, of=len(jobs), cases=found)


def jumps(pool):
    # In s in the air, and who planned it: somebody who knows the motors (if there is such a plan), or somebody who does not.
    names = re.findall(r"^go2\.([\d.]+)\.(\w+)\.air", PLANS.read_text(), re.M)
    rows = []
    for flight, plan in names:
        for load in (0, 3, 6):
            before, after = pool.map(jumped, [(flight, plan, knows, load) for knows in (False, True)])
            print(f"{flight} s, planned by {plan}, {load} kg: " + ", ".join(f"{who} rises {100 * x['rise']:.1f} cm and lands {100 * x['far']:.0f} cm ahead{'' if x['up'] else ', but FALLS'}" for who, x in (("without", before), ("with", after))), flush=True)
            rows.append(dict(flight=float(flight), plan=plan, load=load, naive=before, knows=after))
    return rows


def loads(pool, cases=30):
    rows = []
    for load in (0, 5, 10, 15, 18, 20, 21, 22, 23, 24, 26):
        for knows in (False, True):
            found = pool.map(carried, [(load, knows, case) for case in range(cases)], chunksize=1)
            high, lean = (np.array([x[what] for x in found]) for what in ("high", "lean"))
            down = sum(x["until"] < 8.9 for x in found)
            print(f"{load} kg, {'knows its motors' if knows else 'does not'}: {100 * np.median(high):.1f} cm high ({100 * high.min():.1f} to {100 * high.max():.1f}), leans {np.median(lean):.0f}° ({lean.min():.0f} to {lean.max():.0f}), "
                  f"{down} of {cases} lie on the floor, and a motor was too weak {100 * np.mean([x['weak'] for x in found]):.2f} % of the time", flush=True)
            rows.append(dict(load=load, knows=knows, cases=found))
    return rows


PLANNERS = ("none", "exact", "tree", "nearest", "sparse", "grid", "route")


def stairs(pool, cases=20):
    chosen = [name for name in PLANNERS if name in sys.argv] or PLANNERS
    rows = [dict(count(pool, climbed, f"{100 * rise:.0f} cm, planner: {planner}", [(rise, planner, False, case, 18) for case in range(cases)]), rise=rise, planner=planner, knows=False)
            for rise in (0.05, 0.1, 0.15, -0.05, -0.1) for planner in chosen]
    rows += [dict(count(pool, climbed, f"{100 * rise:.0f} cm, without planner, knows its motors", [(rise, "none", True, case, 18) for case in range(cases)]), rise=rise, planner="none", knows=True)
             for rise in (0.05, 0.1, 0.15, -0.05, -0.1)]
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        for what, work in (("jumps", jumps), ("loads", loads), ("stairs", stairs)):
            if what in sys.argv[1:]:
                (OUT / f"{what}.json").write_text(json.dumps(work(pool), indent=1))
