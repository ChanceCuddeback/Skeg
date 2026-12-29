"""What Drake makes of URDF files, for `skeg-urdf`. Here, Drake reads the same files on its own.

    pip install drake==1.60.0
    python py/urdf_reference.py                 # the robots in crates/skeg-urdf/tests/robots

And for many real robots, whose files are not in this repository:

    pip install example-robot-data==6.0.0
    python py/urdf_reference.py --real "$(python -c 'import site; print(site.getsitepackages()[0])')"
    cargo test -p skeg-urdf -- --ignored --nocapture

That copies each `*.urdf` below the folder to `output/urdf`, with the answers next to it.

An answer has one line for each joint that moves: its name, position, speed, acceleration and the torque that it needs if the base is fixed. Then a line for each link of the file: its name and
where it is, first the place and then the turn as a matrix. `free` has the same motion on a base that is free, in the order of `skeg_body::Whole`. A tab is between the numbers and names.
"""
import re
import sys
import zlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pydrake.all import MultibodyForces, MultibodyPlant, Parser, Quaternion, RigidTransform, RollPitchYaw, SpatialInertia, UnitInertia

ROOT = Path(__file__).resolve().parents[1]
WORLD = "world of the file"


def bare(text):
    """Only what moves and weighs something. Drake would look for the files of shapes, and count damping and the inertia of motors."""
    robot = ET.fromstring(text)
    for child in list(robot):
        if child.tag not in ("link", "joint"):
            robot.remove(child)
        child.attrib.pop("drake_ignore", None)
        for part in list(child):
            if part.tag in ("visual", "collision", "dynamics", "mimic", "safety_controller", "calibration"):
                child.remove(part)
    # Drake's own files do not list the world as a link.
    if all(link.get("name") != "world" for link in robot.findall("link")) and any(joint.find("parent").get("link") == "world" for joint in robot.findall("joint")):
        ET.SubElement(robot, "link", name="world")
    # Whoever ties the first link to the world with a floating joint means that it is free, and Drake does that by itself.
    children = {joint.find("child").get("link") for joint in robot.findall("joint")}
    roots = [link for link in robot.findall("link") if link.get("name") not in children]
    for joint in [joint for joint in robot.findall("joint") if joint.get("type") == "floating"]:
        assert len(roots) == 1 and joint.find("parent").get("link") == roots[0].get("name"), "a floating joint in the middle"
        robot.remove(joint)
        robot.remove(roots[0])
        roots = [link for link in robot.findall("link") if link.get("name") == joint.find("child").get("link")]
    assert len(roots) == 1, "not one root"
    # Drake takes a link with this name for the room itself.
    for element in robot.iter():
        for key in ("name", "link"):
            if element.tag in ("link", "parent", "child") and element.get(key) == "world":
                element.set(key, WORLD)
    return ET.tostring(robot, encoding="unicode"), roots[0].get("name")


def build(text, root, is_free):
    plant = MultibodyPlant(0.0)
    parser = Parser(plant)
    parser.AddModelsFromString(text, "urdf")
    if not is_free:
        plant.WeldFrames(plant.world_frame(), plant.GetBodyByName(root).body_frame())
    plant.Finalize()
    return plant


def weigh(plant, context, text):
    """Gives Drake the masses and inertias of the file. If no body has them, its parser takes others, with no more than a warning."""
    for link in ET.fromstring(text).findall("link"):
        inertial = link.find("inertial")
        if inertial is None or inertial.find("inertia") is None:
            continue
        moments = [float(inertial.find("inertia").get(name, 0)) for name in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
        origin = inertial.find("origin")
        numbers = lambda name: [float(x) for x in (origin.get(name) if origin is not None and origin.get(name) else "0 0 0").split()]
        mass, center = float(inertial.find("mass").get("value")), np.array(numbers("xyz"))
        # Drake counts inertias per kg, so nothing cannot have one. This is close enough to nothing.
        mass = mass if mass > 0 else 1e-15 * (max(moments) > 0)
        if mass == 0:
            continue
        xx, yy, zz, xy, xz, yz = np.array(moments) / mass
        turn = RollPitchYaw(numbers("rpy")).ToRotationMatrix().matrix()
        about = turn @ np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) @ turn.T + center @ center * np.eye(3) - np.outer(center, center)
        unit = UnitInertia(about[0, 0], about[1, 1], about[2, 2], about[0, 1], about[0, 2], about[1, 2])
        plant.GetBodyByName(link.get("name")).SetSpatialInertiaInBodyFrame(context, SpatialInertia(mass, center, unit, skip_validity_check=True))


def torques(plant, context, a):
    forces = MultibodyForces(plant)
    plant.CalcForceElementsContribution(context, forces)
    return plant.CalcInverseDynamics(context, a, forces)


def answer(text, seed):
    follows = {joint.get("name") for joint in ET.fromstring(text).findall("joint") if joint.find("mimic") is not None}
    text, root = bare(text)
    rng = np.random.default_rng(seed)
    kinds = ("revolute", "continuous", "prismatic")
    names = [joint.get("name") for joint in ET.fromstring(text).findall("joint") if joint.get("type") in kinds]
    motion = {name: rng.uniform(-1, 1, 3) * [1, 2, 5] for name in names}
    for name in follows & motion.keys():
        # The test holds it where it is.
        motion[name][1:] = 0

    plant = build(text, root, is_free=False)
    context = plant.CreateDefaultContext()
    weigh(plant, context, text)
    q, v, a = np.zeros(plant.num_positions()), np.zeros(plant.num_velocities()), np.zeros(plant.num_velocities())
    for name, (position, speed, change) in motion.items():
        joint = plant.GetJointByName(name)
        q[joint.position_start()], v[joint.velocity_start()], a[joint.velocity_start()] = position, speed, change
    plant.SetPositions(context, q)
    plant.SetVelocities(context, v)
    found = torques(plant, context, a)
    lines = []
    row = lambda *parts: lines.append("\t".join(x.replace(WORLD, "world") if isinstance(x, str) else f"{x:.15g}" for x in parts))
    for name in names:
        row("joint", name, *motion[name], found[plant.GetJointByName(name).velocity_start()])
    for link in ET.fromstring(text).findall("link"):
        pose = plant.GetBodyByName(link.get("name")).EvalPoseInWorld(context)
        row("link", link.get("name"), *pose.translation(), *pose.rotation().matrix().ravel())

    plant = build(text, root, is_free=True)
    context, base = plant.CreateDefaultContext(), plant.GetBodyByName(root)
    weigh(plant, context, text)
    place, turn = rng.normal(size=3), rng.normal(size=4)
    turn /= np.linalg.norm(turn)
    speeds, changes = rng.uniform(-2, 2, 6), rng.uniform(-5, 5, 6)
    q, v, a = plant.GetPositions(context).copy(), np.zeros(plant.num_velocities()), np.zeros(plant.num_velocities())
    for name, (position, speed, change) in motion.items():
        joint = plant.GetJointByName(name)
        q[joint.position_start()], v[joint.velocity_start()], a[joint.velocity_start()] = position, speed, change
    plant.SetPositions(context, q)
    plant.SetFreeBodyPose(context, base, RigidTransform(Quaternion(turn), place))
    # Drake has turning before moving, and both in the axes of the room. Ours turns about its own.
    rotation = Quaternion(turn).rotation()
    first = base.floating_velocities_start_in_v()
    for ours, theirs in ((speeds, v), (changes, a)):
        theirs[first:first + 3], theirs[first + 3:first + 6] = rotation @ ours[3:], ours[:3]
    plant.SetVelocities(context, v)
    found = torques(plant, context, a)
    row("free", root, *place, *turn, *speeds, *changes, *found[first + 3:first + 6], *(rotation.T @ found[first:first + 3]))
    for name in names:
        row("torque", name, found[plant.GetJointByName(name).velocity_start()])
    total = plant.CalcTotalMass(context)
    weight = [total, *(plant.CalcCenterOfMassPositionInWorld(context) if total > 0 else np.zeros(3))]
    row("center", root, *weight)
    return "\n".join(["# py/urdf_reference.py wrote this. Do not edit.", *lines]) + "\n"


if "--real" in sys.argv:
    out = ROOT / "output/urdf"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        old.unlink()
    for path in sorted(Path(sys.argv[sys.argv.index("--real") + 1]).rglob("*.urdf")):
        text = path.read_text()
        name = re.sub(r"\W", "_", path.stem)
        while (out / f"{name}.urdf").exists():
            name += "_"
        (out / f"{name}.urdf").write_text(text)
        try:
            (out / f"{name}.txt").write_text(answer(text, zlib.crc32(name.encode())))
        except Exception as error:
            print(f"Drake refuses {name}: {str(error).splitlines()[0][:200]}")
else:
    for path in sorted((ROOT / "crates/skeg-urdf/tests/robots").glob("*.urdf")):
        path.with_suffix(".txt").write_text(answer(path.read_text(), zlib.crc32(path.stem.encode())))
        print(f"wrote {path.with_suffix('.txt')}")
