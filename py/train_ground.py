"""Rough ground from `skeg-train` in MuJoCo: a map of heights."""
import mujoco
import numpy as np


def read(file):
    """The next map in an open file: how far its points are apart, and their heights, one row along x after the other."""
    (wide, long), cell = np.frombuffer(file.read(8), "<u4"), np.frombuffer(file.read(4), "<f4")[0]
    return cell, np.frombuffer(file.read(4 * int(wide) * int(long)), "<f4").reshape(long, wide)


def lay(spec, cell, heights, **look):
    """Puts it below a robot, in place of its level floor. Its first corner is at 0, 0."""
    low, high = heights.min(), max(heights.max(), heights.min() + 1e-3)
    half = [(n - 1) * cell / 2 for n in heights.shape[::-1]]
    # MuJoCo wants the heights from 0 to 1, and how much ground there is below the lowest of them.
    parts = (heights.ravel() - low) / (high - low)
    spec.add_hfield(name="ground", nrow=heights.shape[0], ncol=heights.shape[1], size=[*half, high - low, 1.0], userdata=parts)
    floor = spec.geom("floor")
    floor.type, floor.hfieldname, floor.pos = mujoco.mjtGeom.mjGEOM_HFIELD, "ground", [*half, low]
    for name, what in look.items():
        setattr(floor, name, what)
    model = spec.compile()
    model.hfield_data[:] = parts
    return model
