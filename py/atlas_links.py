"""Writes down the hydraulic Atlas of 2015 as links of `skeg-body`, and what Drake says about it.

    git clone --depth 1 https://github.com/RobotLocomotion/models
    pip install drake mujoco scipy
    python py/atlas_links.py models/atlas [--check]

It is the Atlas ("v5", or "unplugged") that Boston Dynamics built for the DARPA Robotics Challenge: 1.9 m, 175 kg, and hydraulic motors in its legs, its back and its upper arms. MIT described it. The smaller one that did
backflips from 2017 on is another robot, and nobody published its numbers.

The first file, `examples/ua-legs/src/atlas_links.rs`, has the numbers of the robot. The second one, `examples/ua-legs/tests/reference/atlas.txt`, has answers of Drake for the original description, so that a test can tell
whether something got lost on the way. The third one, `py/atlas_shapes.txt`, has the shapes that can hit each other, for `py/mujoco_legs.py`.

Its neck does not move here. It looks down by `LOOKS`. So it has 29 joints, as many as the G1.
"""
import re
import sys
import xml.etree.ElementTree as Xml
from pathlib import Path

import numpy as np

from g1_links import ROOT, Answers, capsule, quaternion, show, turned

COMMIT = "da07bdf71c42d8b37055de871fe83811c4d9a42d"
LOOKS = 0.85
LEG, BACK, ARM = ("hpz", "hpx", "hpy", "kny", "aky", "akx"), ("bkz", "bky", "bkx"), ("shz", "shx", "ely", "elx", "uwy", "mwx", "lwy")
JOINTS = [f"{side}_leg_{name}" for side in "lr" for name in LEG] + [f"back_{name}" for name in BACK] + [f"{side}_arm_{name}" for side in "lr" for name in ARM]
WORDS = dict(hpz="hip yaw", hpx="hip roll", hpy="hip pitch", kny="knee", aky="ankle pitch", akx="ankle roll", bkz="waist yaw", bky="waist pitch", bkx="waist roll",
             shz="shoulder yaw", shx="shoulder roll", ely="elbow pitch", elx="elbow roll", uwy="upper wrist", mwx="middle wrist", lwy="lower wrist")
# In kg m². Hydraulic motors have no gears and no rotors, but some oil and a piston. Nobody published that, so this is a guess, and a small one.
ROTOR = 0.02


def numbers(text):
    return np.array(text.split(), dtype=float)


def rolled(rpy):
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def origin(element):
    its = element.find("origin") if element is not None else None
    get = lambda name: numbers(its.get(name, "0 0 0")) if its is not None else np.zeros(3)
    return get("xyz"), rolled(get("rpy"))


def description(folder):
    """The original, but its neck cannot move, and it has no pictures."""
    text = (Path(folder) / "atlas_convex_hull.urdf").read_text()
    robot = Xml.fromstring(text)
    for joint in robot.findall("joint"):
        if joint.get("name") == "neck_ay":
            joint.set("type", "fixed")
            joint.find("origin").set("rpy", f"0 {LOOKS} 0")
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    return robot


def corners(folder, name):
    """The points of a mesh."""
    lines = (Path(folder) / "meshes" / name).read_text().splitlines()
    return np.array([line.split()[1:4] for line in lines if line.startswith("v ")], dtype=float)


class Lump:
    """Some links that are fixed to each other, in the axes of the first one."""

    def __init__(self):
        self.mass, self.first, self.second, self.shapes = 0.0, np.zeros(3), np.zeros((3, 3)), []

    def add(self, link, place, turn, folder):
        inertial = link.find("inertial")
        if inertial is not None:
            mass, (at, own) = float(inertial.find("mass").get("value")), origin(inertial)
            i = {key: float(value) for key, value in inertial.find("inertia").attrib.items()}
            full = np.array([[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]])
            center, axes = place + turn @ at, turn @ own
            self.mass += mass
            self.first += mass * center
            self.second += axes @ full @ axes.T + mass * (center @ center * np.eye(3) - np.outer(center, center))
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is not None:
                at, own = origin(collision)
                points = corners(folder, mesh.get("filename").split("/")[-1])
                self.shapes.append((link.get("name"), place + (at + points @ own.T) @ turn.T))

    def center(self):
        return self.first / self.mass

    def inertia(self):
        center = self.center()
        return self.second - self.mass * (center @ center * np.eye(3) - np.outer(center, center))


def lumps(robot, folder):
    """The pelvis, and one lump for each joint. And for each joint: its parent, its place and its turn there, its axis and its limits."""
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = {joint.find("child").get("link"): joint for joint in robot.findall("joint")}
    children = {}
    for joint in joints.values():
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    found = {}

    def collect(lump, name, place, turn, holder):
        lump.add(links[name], place, turn, folder)
        for joint in children.get(name, []):
            at, own = origin(joint)
            there, axes, child = place + turn @ at, turn @ own, joint.find("child").get("link")
            if joint.get("type") == "fixed":
                collect(lump, child, there, axes, holder)
            else:
                its = Lump()
                found[joint.get("name")] = (its, holder, there, axes, numbers(joint.find("axis").get("xyz")), {key: float(value) for key, value in joint.find("limit").attrib.items()})
                collect(its, child, np.zeros(3), np.eye(3), joint.get("name"))

    base = Lump()
    collect(base, "pelvis", np.zeros(3), np.eye(3), None)
    assert sorted(found) == sorted(JOINTS)
    return base, found


def axes(axis):
    """Axes whose z is the axis of the joint, as for the G1. Some joints of this one turn about -x or -y."""
    axis = np.round(axis)
    return turned(np.abs(axis)) @ (np.diag([1.0, -1, -1]) if axis.sum() < 0 else np.eye(3))


def six(inertia, own):
    return (own.T @ inertia @ own)[[0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]


def words(joint):
    side = {"l": "left ", "r": "right ", "b": ""}[joint[0]]
    return side + WORDS[joint.split("_")[-1]]


def table(base, found):
    own = {None: np.eye(3)} | {name: axes(found[name][4]) for name in JOINTS}
    rows = []
    for name in JOINTS:
        lump, holder, place, turn, _, limit = found[name]
        rows.append(f'''    Part {{
        name: "{words(name)}",
        parent: {f"Some({JOINTS.index(holder)})" if holder else "None"},
        place: {show(own[holder].T @ place)},
        turn: {show(quaternion(own[holder].T @ turn @ own[name]))},
        mass: {show(lump.mass)[1:-1]},
        center: {show(own[name].T @ lump.center())},
        inertia: {show(six(lump.inertia(), own[name]))},
        ends: {show([limit["lower"], limit["upper"]])},
        strongest: {show(limit["effort"])[1:-1]},
    }},''')
    speeds = ", ".join(repr(found[name][5]["velocity"]) for name in JOINTS)
    return f'''//! The numbers of the Atlas of 2015. `py/atlas_links.py` wrote this, so do not change it here.
//!
//! They come from `atlas/atlas_convex_hull.urdf` in the models of Drake, at commit `{COMMIT[:12]}`. That is `Copyright 2012-2022 Robot Locomotion Group @ CSAIL`,
//! under the BSD 3-Clause License, which is in `atlas_license.txt`.

use crate::g1_links::Part;

/// The pelvis: its mass, its center and its inertia.
pub const PELVIS: (f64, [f64; 3], [f64; 6]) = ({show(base.mass)[1:-1]}, {show(base.center())}, {show(six(base.inertia(), np.eye(3)))});

/// What a motor adds to the inertia of its joint, in kg m². That is a guess.
pub const ROTOR: f64 = {ROTOR!r};

/// Legs, back and arms, and left before right. Its neck is a part of its back.
pub const PARTS: [Part; {len(rows)}] = [
''' + "\n".join(rows) + f'''
];

/// How fast each joint can turn, in rad/s.
pub const FASTEST: [f64; {len(rows)}] = [{speeds}];
'''


def shapes(base, found):
    """The convex shapes of the original that can hit something, but for its feet: for each, its link and points around it, in the axes of that link."""
    count = 100
    z = 1 - (2 * np.arange(count) + 1) / count
    angle = np.arange(count) * np.pi * (3 - np.sqrt(5))
    ways = np.c_[np.sqrt(1 - z * z) * np.cos(angle), np.sqrt(1 - z * z) * np.sin(angle), z]
    rows = []
    for link, name in enumerate([None, *JOINTS], -1):
        lump = found[name][0] if name else base
        for its, points in lump.shapes:
            if "foot" in its:
                continue
            points = points @ axes(found[name][4]) if name else points
            kept = points[np.unique(np.argmax(points @ ways.T, axis=0))]
            rows.append(f"{link} " + " ".join(f"{x:.4f}" for x in kept.ravel()))
    return "# py/atlas_links.py wrote this from the Atlas in the models of Drake. For each shape: its link (-1 is the pelvis), and x, y, z of points around it, in m.\n" + "\n".join(rows) + "\n"


def limbs(text):
    """Capsules around these shapes, as for the G1."""
    small = {link + 6 * leg: f"{side} {name}" for leg, side in enumerate(("left", "right")) for link, name in ((0, "upper hip"),)}
    small |= {link + 7 * arm: f"{side} {name}" for arm, side in enumerate(("left", "right")) for link, name in ((15, "collar"), (20, "inner wrist"))}
    names = {-1: "pelvis"} | {6 * leg + i: f"{side} {name}" for leg, side in enumerate(("left", "right")) for i, name in ((1, "hip"), (2, "thigh"), (3, "shin"))}
    names |= {7 * arm + i: f"{side} {name}" for arm, side in enumerate(("left", "right")) for i, name in ((16, "shoulder"), (17, "upper arm"), (18, "elbow"), (19, "forearm"), (21, "hand"))}
    rows, rest, torso = [], [], iter(("torso", "head", "lidar"))
    for line in text.splitlines()[1:]:
        link, *its = line.split()
        link, points = int(link), np.array(its, dtype=float).reshape(-1, 3)
        name = next(torso) if link == 14 else small.get(link) or names[link]
        (rest if link in small or name == "lidar" else rows).append((name, link, *capsule(points)))
    for leg, side in enumerate(("left", "right")):
        # The sole is 26 cm long and 13 cm wide, and x points down.
        rows.append((f"{side} foot", 6 * leg + 5, np.array([0.02, 0, -0.03, 0.02, 0, 0.115]), 0.065))
    order = [row[0] for row in rows]
    pairs = []
    both = lambda a, b: pairs.append([order.index(a), order.index(b)])
    for side, other in (("left", "right"), ("right", "left")):
        for arm in ("elbow", "forearm", "hand"):
            both(f"{side} {arm}", "torso")
            both(f"{side} {arm}", "pelvis")
            for its in (side, other):
                for leg in ("hip", "thigh", "shin"):
                    both(f"{side} {arm}", f"{its} {leg}")
        for arm in ("forearm", "hand"):
            both(f"{side} {arm}", "head")
            for its in ("upper arm", "elbow"):
                both(f"{side} {arm}", f"{other} {its}")
        both(f"{side} shin", f"{other} foot")
    for name in ("forearm", "hand", "thigh", "shin", "foot"):
        both(f"left {name}", f"right {name}")
    both("left forearm", "right hand")
    both("left hand", "right forearm")
    lines = lambda rows: "\n".join(f"    // {i}: {name}\n    ({f'Some({link})' if link >= 0 else 'None'}, [{show(ends[:3].round(4))}, {show(ends[3:].round(4))}], {show(np.round(radius, 4))[1:-1]})," for i, (name, link, ends, radius) in enumerate(rows))
    for name, _, ends, radius in rows + rest:
        print(f"{name:18} {np.linalg.norm(ends[3:] - ends[:3]):.2f} m long, radius {radius:.3f} m")
    return f"""
/// The shapes of its parts, a bit larger than they are. See `LIMBS` of the G1.
pub const LIMBS: [(Option<usize>, [[f64; 3]; 2], f64); {len(rows)}] = [
{lines(rows)}
];

/// The rest of its parts. They are so small or so far inside that nothing hits them, but its eyes see them.
pub const REST: [(Option<usize>, [[f64; 3]; 2], f64); {len(rest)}] = [
{lines(rest)}
];

/// Those that could hit each other.
pub const PAIRS: [[usize; 2]; {len(pairs)}] = [
{chr(10).join(f"    [{a}, {b}]," for a, b in pairs)}
];
"""


def answers(robot, folder):
    """What Drake says about the original in ten postures. It reads the description on its own."""
    from pydrake.math import RigidTransform
    from pydrake.multibody.parsing import Parser
    from pydrake.multibody.plant import MultibodyPlant
    from pydrake.multibody.tree import JacobianWrtVariable, MultibodyForces  # noqa: F401
    from pydrake.common.eigen_geometry import Quaternion

    for link in robot.findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
    for other in [child for child in robot if "collision_filter_group" in child.tag]:
        robot.remove(other)
    plant = MultibodyPlant(0.0)
    Parser(plant).AddModelsFromString(Xml.tostring(robot, encoding="unicode"), "urdf")
    plant.Finalize()
    context, rng = plant.CreateDefaultContext(), np.random.default_rng(1)
    joints = [plant.GetJointByName(name) for name in JOINTS]
    pelvis = plant.GetBodyByName("pelvis")
    out = Answers("atlas", __file__)
    out.file = ROOT / "examples/ua-legs/tests/reference/atlas.txt"
    kept = {name: [] for name in ("place", "turn", "q", "v", "a", "forces", "center", "corners")}
    at = np.array([[x, y, -0.07645] for x in (-0.0876, 0.1728) for y in (0.0626, -0.0626)])
    spots = [joint.velocity_start() for joint in joints]
    for _ in range(10):
        turn, place = rng.normal(size=4), rng.normal(size=3)
        turn /= np.linalg.norm(turn)
        q = np.array([rng.uniform(joint.position_lower_limits()[0], joint.position_upper_limits()[0]) for joint in joints])
        v, a = rng.normal(size=6 + len(joints)), 5 * rng.normal(size=6 + len(joints))
        plant.SetFreeBodyPose(context, pelvis, RigidTransform(Quaternion(turn), place))
        for joint, angle, speed in zip(joints, q, v[6:]):
            joint.set_angle(context, angle)
            joint.set_angular_rate(context, speed)
        # Here, the speed of turning is in the axes of the pelvis. In Drake, it is in those of the room, and before the other one.
        room = plant.EvalBodyPoseInWorld(context, pelvis).rotation().matrix()
        speeds, faster = np.zeros(plant.num_velocities()), np.zeros(plant.num_velocities())
        start = pelvis.floating_velocities_start_in_v()
        speeds[start : start + 6], faster[start : start + 6] = np.r_[room @ v[3:6], v[:3]], np.r_[room @ a[3:6], a[:3]]
        speeds[spots], faster[spots] = v[6:], a[6:]
        plant.SetVelocities(context, speeds)
        forces = MultibodyForces(plant)
        plant.CalcForceElementsContribution(context, forces)
        # Without the damping of the joints, which our robot does not know.
        damping = np.zeros(plant.num_velocities())
        damping[spots] = [0.1] * len(spots)
        found = plant.CalcInverseDynamics(context, faster, forces) - damping * speeds
        found = np.r_[found[start + 3 : start + 6], room.T @ found[start : start + 3], found[spots] + ROTOR * a[6:]]
        feet = [plant.EvalBodyPoseInWorld(context, plant.GetBodyByName(name)) for name in ("l_foot", "r_foot")]
        row = dict(place=place, turn=turn, q=q, v=v, a=a, forces=found, center=plant.CalcCenterOfMassPositionInWorld(context), corners=np.array([foot @ point for foot in feet for point in at]))
        for name, value in row.items():
            kept[name].append(np.array(value).ravel())
    for name, rows in kept.items():
        out[name] = np.array(rows)
    out.save(tolerance=1e-9)


if __name__ == "__main__":
    folder = next(x for x in sys.argv[1:] if not x.startswith("-"))
    robot = description(folder)
    base, found = lumps(robot, folder)
    texts = {"py/atlas_shapes.txt": shapes(base, found)}
    texts["examples/ua-legs/src/atlas_links.rs"] = table(base, found) + limbs(texts["py/atlas_shapes.txt"])
    texts["examples/ua-legs/src/atlas_license.txt"] = (Path(folder) / "LICENSE.TXT").read_text()
    same = lambda text: re.sub(r"\s|,(?=\s*[\])}])", "", text)
    for name, text in texts.items():
        if "--check" in sys.argv:
            assert same(text) == same((ROOT / name).read_text()), f"{name} is not the same"
        else:
            (ROOT / name).write_text(text)
    answers(robot, folder)
