"""Writes down the Unitree G1 as links of `skeg-body`, and what MuJoCo says about it.

    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
    python py/g1_links.py mujoco_menagerie/unitree_g1

The first file, `examples/ua-legs/src/g1_links.rs`, has the numbers of the robot. The second one, `examples/ua-legs/tests/reference/g1.txt`, has answers of MuJoCo for the
original description, so that a test can tell whether something got lost on the way. The third one, `py/g1_shapes.txt`, has the shapes that can hit each other, for `py/mujoco_legs.py`.
"""
import re
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers

ROOT = Path(__file__).resolve().parent.parent
COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"


def shapes(folder):
    """The convex shapes of the original that can hit something, but for its feet: for each, its link and points around it, in the axes of that link."""
    model = mujoco.MjModel.from_xml_path(str(Path(folder) / "g1.xml"))
    # Points in all directions, about evenly. (A Fibonacci sphere.)
    count = 100
    z = 1 - (2 * np.arange(count) + 1) / count
    angle = np.arange(count) * np.pi * (3 - np.sqrt(5))
    ways = np.c_[np.sqrt(1 - z * z) * np.cos(angle), np.sqrt(1 - z * z) * np.sin(angle), z]
    rows = []
    for geom in range(model.ngeom):
        kind, body = model.geom_type[geom], int(model.geom_bodyid[geom])
        if not model.geom_contype[geom] or kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            continue
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            points = model.mesh_vert[model.mesh_vertadr[mesh] :][: model.mesh_vertnum[mesh]]
        else:
            assert kind == mujoco.mjtGeom.mjGEOM_CYLINDER
            around = np.arange(24) * np.pi / 12
            radius, half = model.geom_size[geom][:2]
            points = np.array([[radius * np.cos(a), radius * np.sin(a), end] for a in around for end in (-half, half)])
        points = model.geom_pos[geom] + points @ matrix(model.geom_quat[geom]).T
        joints = model.body_jntnum[body]
        link = int(model.body_jntadr[body]) - 1
        assert joints == 1 and link >= -1
        if link >= 0:
            points = points @ turned(model.jnt_axis[link + 1])
        kept = points[np.unique(np.argmax(points @ ways.T, axis=0))]
        rows.append(f"{link} " + " ".join(f"{x:.4f}" for x in kept.ravel()))
    return "# py/g1_links.py wrote this from the Unitree G1 in MuJoCo Menagerie. For each shape: its link (-1 is the pelvis), and x, y, z of points around it, in m.\n" + "\n".join(rows) + "\n"


def capsule(points):
    """The smallest capsule around some points: both ends of its line, and its radius."""
    def radius(x):
        a, b = x[:3], x[3:]
        along = np.clip((points - a) @ (b - a) / max(np.sum((b - a) ** 2), 1e-12), 0, 1)
        return np.linalg.norm(points - a - along[:, None] * (b - a), axis=1).max()

    def size(x):
        r = radius(x)
        return np.pi * r * r * np.linalg.norm(x[3:] - x[:3]) + 4 / 3 * np.pi * r**3

    middle = points.mean(axis=0)
    ways = np.linalg.svd(points - middle)[2]
    best = None
    for way in ways:
        half = np.abs((points - middle) @ way).max() * way * 0.6
        found = minimize(size, np.r_[middle - half, middle + half], method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-5, fatol=1e-10))
        best = found if best is None or found.fun < best.fun else best
    # A bit more, because the points themselves have only 4 digits.
    return best.x, radius(best.x) + 2e-4


def limbs(text):
    """Capsules around these shapes. What is always inside of others or too small to hit anything is in a list of its own."""
    small = {4: "left ankle", 10: "right ankle", 15: "left inner shoulder", 22: "right inner shoulder", 19: "left inner wrist", 26: "right inner wrist"}
    names = {-1: "pelvis", 14: "torso"} | {6 * leg + i: f"{side} {name}" for leg, side in enumerate(("left", "right")) for i, name in enumerate(("hip", "upper thigh", "thigh", "shin"))}
    names |= {15 + 7 * arm + i: f"{side} {name}" for arm, side in enumerate(("left", "right")) for i, name in ((1, "shoulder"), (2, "upper arm"), (3, "forearm"), (5, "wrist"), (6, "hand"))}
    around, rows, rest = {}, [], []
    for line in text.splitlines()[1:]:
        link, *numbers = line.split()
        points = np.array(numbers, dtype=float).reshape(-1, 3)
        if int(link) in small:
            rest.append((small[int(link)], int(link), *capsule(points)))
            continue
        name = names[int(link)]
        if name == "torso" and name in around:
            # The logo is on the torso, and the head is a shape of its own.
            name = "logo" if "logo" not in around else "head"
        if name and name != "logo":
            around[name] = (int(link), points)
        elif name:
            around["logo"] = (int(link), points)
    around["torso"] = (14, np.r_[around["torso"][1], around.pop("logo")[1]])
    for name, (link, points) in around.items():
        ends, radius = capsule(points)
        rows.append((name, link, ends, radius))
    for leg, side in enumerate(("left", "right")):
        # The sole is 17 cm long and 6 cm wide, and x points down.
        rows.append((f"{side} foot", 6 * leg + 5, np.array([0.01, 0, -0.03, 0.01, 0, 0.1]), 0.04))
    pairs = []
    both = lambda a, b: pairs.append([[row[0] for row in rows].index(name) for name in (a, b)])
    for side, other in (("left", "right"), ("right", "left")):
        for arm in ("shoulder", "upper arm", "forearm", "wrist", "hand"):
            both(f"{side} {arm}", "torso")
            if arm != "shoulder":
                both(f"{side} {arm}", f"{side} shin")
                both(f"{side} {arm}", f"{other} shin")
            if arm not in ("shoulder", "upper arm"):
                both(f"{side} {arm}", "pelvis")
                for its in (side, other):
                    for leg in ("hip", "upper thigh", "thigh"):
                        both(f"{side} {arm}", f"{its} {leg}")
        for arm in ("wrist", "hand"):
            both(f"{side} {arm}", "head")
            for its in ("upper arm", "forearm"):
                both(f"{side} {arm}", f"{other} {its}")
        both(f"{side} shin", f"{other} foot")
    for name in ("forearm", "wrist", "hand", "thigh", "shin", "foot"):
        both(f"left {name}", f"right {name}")
    both("left wrist", "right hand")
    both("left hand", "right wrist")
    lines = lambda rows: "\n".join(f"    // {i}: {name}\n    ({f'Some({link})' if link >= 0 else 'None'}, [{show(ends[:3].round(4))}, {show(ends[3:].round(4))}], {show(radius.round(4) if hasattr(radius, 'round') else radius)[1:-1]})," for i, (name, link, ends, radius) in enumerate(rows))
    return f"""
/// The shapes of its parts, a bit larger than they are: their link, both ends of a line in the axes of that link, and how far they reach from that, in m. See [`Limb`](skeg_body::Limb).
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


def original(folder):
    # The pictures of its parts are large, and nobody needs them here.
    text = (Path(folder) / "g1.xml").read_text()
    text = re.sub(r'<geom[^>]*mesh="[^"]*"[^>]*/>', "", text)
    return mujoco.MjModel.from_xml_string(re.sub(r"<mesh[^>]*/>", "", text))


def turned(axis):
    """Axes whose z is the axis of the joint. That is x, y or z here."""
    i = int(np.argmax(np.abs(axis)))
    assert np.allclose(axis, np.eye(3)[i])
    return np.array([[[0, 0, 1], [0, 1, 0], [-1, 0, 0]], [[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.eye(3)][i], dtype=float)


def matrix(q):
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, q)
    return out.reshape(3, 3)


def quaternion(turn):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, turn.ravel())
    return q


def show(x):
    return "[" + ", ".join(repr(float(f"{v:.10g}") + 0.0) for v in np.ravel(x)) + "]"


def inertia(model, body, own):
    turn = own.T @ matrix(model.body_iquat[body])
    full = turn @ np.diag(model.body_inertia[body]) @ turn.T
    return full[[0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]


def table(model):
    joints = [int(model.dof_jntid[dof]) for dof in range(6, model.nv)]
    bodies = [int(model.jnt_bodyid[j]) for j in joints]
    base = int(model.jnt_bodyid[0])
    own = {base: np.eye(3)} | {body: turned(model.jnt_axis[j]) for body, j in zip(bodies, joints)}
    rows = []
    for j, body in zip(joints, bodies):
        parent = int(model.body_parentid[body])
        assert not np.any(model.jnt_pos[j])
        name = model.joint(j).name.removesuffix("_joint").replace("_", " ")
        turn = own[parent].T @ matrix(model.body_quat[body]) @ own[body]
        rows.append(f'''    Part {{
        name: "{name}",
        parent: {f"Some({bodies.index(parent)})" if parent in bodies else "None"},
        place: {show(own[parent].T @ model.body_pos[body])},
        turn: {show(quaternion(turn))},
        mass: {show(model.body_mass[body])[1:-1]},
        center: {show(own[body].T @ model.body_ipos[body])},
        inertia: {show(inertia(model, body, own[body]))},
        ends: {show(model.jnt_range[j])},
        strongest: {show(model.actuator_forcerange[[int(i) for i in model.actuator_trnid[:, 0]].index(j)][1])[1:-1]},
    }},''')
    return f'''//! The numbers of the Unitree G1. `py/g1_links.py` wrote this, so do not change it here.
//!
//! They come from `unitree_g1/g1.xml` in `MuJoCo` Menagerie, at commit `{COMMIT[:12]}`. That is `Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY
//! CO.,LTD. ("Unitree Robotics")`, under the BSD 3-Clause License, which is in `g1_license.txt`.

/// One link, and the joint that holds it. See [`Link`](skeg_body::Link).
#[derive(Clone, Copy, Debug)]
pub struct Part {{
    /// What Unitree calls the joint.
    pub name: &'static str,
    /// The link that holds it, or `None` for the pelvis.
    pub parent: Option<usize>,
    /// In m.
    pub place: [f64; 3],
    /// As a quaternion: w, x, y, z.
    pub turn: [f64; 4],
    /// In kg.
    pub mass: f64,
    /// In m.
    pub center: [f64; 3],
    /// xx, xy, xz, yy, yz, zz, in kg m².
    pub inertia: [f64; 6],
    /// How far the joint can turn, in rad.
    pub ends: [f64; 2],
    /// The most that its motor can do, in N m.
    pub strongest: f64,
}}

/// The pelvis: its mass, its center and its inertia.
pub const PELVIS: (f64, [f64; 3], [f64; 6]) = ({show(model.body_mass[base])[1:-1]}, {show(model.body_ipos[base])}, {show(inertia(model, base, np.eye(3)))});

/// What a motor adds to the inertia of its joint, in kg m².
pub const ROTOR: f64 = {float(model.dof_armature[6])!r};

/// Legs, waist and arms, and left before right.
pub const PARTS: [Part; {len(rows)}] = [
''' + "\n".join(rows) + "\n];\n"


if __name__ == "__main__":
    folder = next(x for x in sys.argv[1:] if not x.startswith("-"))
    model = original(folder)
    points = ROOT / "py/g1_shapes.txt"
    if "--check" in sys.argv:
        assert shapes(folder) == points.read_text(), "the shapes are not the same"
    else:
        points.write_text(shapes(folder))
    out = ROOT / "examples/ua-legs/src/g1_links.rs"
    text = table(model) + limbs(points.read_text())
    if "--check" in sys.argv:
        assert re.sub(r"\s|,(?=\s*[\])}])", "", text) == re.sub(r"\s|,(?=\s*[\])}])", "", out.read_text()), "the links are not the same"
    else:
        out.write_text(text)

    answers = Answers("g1", __file__)
    answers.file = ROOT / "examples/ua-legs/tests/reference/g1.txt"
    rng = np.random.default_rng(1)
    data = mujoco.MjData(model)
    kept = {name: [] for name in ("place", "turn", "q", "v", "a", "forces", "center", "corners")}
    spheres = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and "ankle_roll" in model.body(model.geom_bodyid[g]).name]
    for _ in range(10):
        turn = rng.normal(size=4)
        data.qpos[:3], data.qpos[3:7] = rng.normal(size=3), turn / np.linalg.norm(turn)
        data.qpos[7:] = rng.uniform(*model.jnt_range[1:].T)
        data.qvel[:], data.qacc[:] = rng.normal(size=model.nv), 5 * rng.normal(size=model.nv)
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_fwdVelocity(model, data)
        forces = np.zeros(model.nv)
        mujoco.mj_rne(model, data, 1, forces)
        row = dict(place=data.qpos[:3], turn=data.qpos[3:7], q=data.qpos[7:], v=data.qvel, a=data.qacc, forces=forces + model.dof_armature * data.qacc,
                   center=data.subtree_com[0], corners=data.geom_xpos[spheres])
        for name, value in row.items():
            kept[name].append(np.array(value).ravel())
    for name, rows in kept.items():
        answers[name] = np.array(rows)
    answers.save(tolerance=1e-9)
