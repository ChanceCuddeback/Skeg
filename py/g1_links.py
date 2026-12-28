"""Writes down the Unitree G1 as links of `skeg-body`, and what MuJoCo says about it.

    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie
    python py/g1_links.py mujoco_menagerie/unitree_g1

The first file, `examples/ua-legs/src/g1_links.rs`, has the numbers of the robot. The second one, `examples/ua-legs/tests/reference/g1.txt`, has answers of MuJoCo for the
original description, so that a test can tell whether something got lost on the way.
"""
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers

ROOT = Path(__file__).resolve().parent.parent
COMMIT = "0b8773ab17a2472e819ac366cd9f73d4df352435"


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
    model = original(next(x for x in sys.argv[1:] if not x.startswith("-")))
    out = ROOT / "examples/ua-legs/src/g1_links.rs"
    text = table(model)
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
