"""How robots move according to Drake, for `skeg-body` and `skeg-ur`.

Random trees of hinges and sliders, on a base that does not move and on one that does, and a UR5e with the numbers of its maker, some of them with a load and on a ceiling. Drake gets
the same links as the Rust tests, so nothing depends on how a file is read. It also finds postures for some of them.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "underactuated"))
from common import Answers
from pydrake.all import (FixedOffsetFrame, InverseKinematics, JacobianWrtVariable, MultibodyForces, MultibodyPlant, PrismaticJoint, Quaternion, RevoluteJoint, RigidTransform,
                         RollPitchYaw, RotationalInertia, RotationMatrix, SnoptSolver, SolverOptions, SpatialInertia)

rng = np.random.default_rng(5)
POINT = np.array([0.1, -0.05, 0.2])
UP = np.array([0, 0, 1.0])


def build(links, gravity, base=None):
    """`links`: parent, is it a slider, place, turn (a matrix), mass, center, inertia, rotor. `base`: mass, center, inertia, if it is free."""
    plant = MultibodyPlant(0.0)
    plant.mutable_gravity_field().set_gravity_vector(gravity)
    bodies, first = [], plant.world_frame()
    if base is not None:
        mass, center, inertia = base
        moments = RotationalInertia(*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2])
        first = plant.AddRigidBody("base", SpatialInertia.MakeFromCentralInertia(mass, center, moments)).body_frame()
    for i, (parent, slides, place, turn, mass, center, inertia, rotor) in enumerate(links):
        moments = RotationalInertia(*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2])
        body = plant.AddRigidBody(f"b{i}", SpatialInertia.MakeFromCentralInertia(mass, center, moments))
        before = first if parent < 0 else bodies[parent].body_frame()
        frame = plant.AddFrame(FixedOffsetFrame(f"f{i}", before, RigidTransform(RotationMatrix(turn), place)))
        joint = plant.AddJoint((PrismaticJoint if slides else RevoluteJoint)(f"j{i}", frame, body.body_frame(), UP))
        actuator = plant.AddJointActuator(f"a{i}", joint)
        actuator.set_default_rotor_inertia(rotor)
        actuator.set_default_gear_ratio(1.0)
        bodies.append(body)
    plant.Finalize()
    # Drake counts joints branch by branch, and not in the order in which they were added.
    order = np.array([plant.GetJointByName(f"j{i}").velocity_start() for i in range(len(links))])
    return plant, bodies, order


def answer(plant, bodies, order, q, v, a):
    q, v, a = (x[np.argsort(order)] for x in (q, v, a))
    context = plant.CreateDefaultContext()
    plant.SetPositions(context, q)
    plant.SetVelocities(context, v)
    forces = MultibodyForces(plant)
    plant.CalcForceElementsContribution(context, forces)
    world, last = plant.world_frame(), bodies[-1].body_frame()
    pose = last.CalcPoseInWorld(context)
    turning_first = plant.CalcJacobianSpatialVelocity(context, JacobianWrtVariable.kV, last, POINT, world, world)
    return dict(
        torques=plant.CalcInverseDynamics(context, a, forces)[order], mass=plant.CalcMassMatrix(context)[np.ix_(order, order)], point=pose @ POINT,
        turn=pose.rotation().matrix(), jacobian=np.vstack([turning_first[3:], turning_first[:3]])[:, order],
        center=plant.CalcCenterOfMassPositionInWorld(context),
        energy=[plant.CalcKineticEnergy(context), plant.CalcPotentialEnergy(context)])


def flat(links):
    """In the order in which the tests read them: 25 numbers per link."""
    return np.array([np.r_[parent, slides, place, np.ravel(turn), mass, center,
                           inertia[np.triu_indices(3)], rotor] for parent, slides, place, turn, mass, center, inertia, rotor in links])


def body(size):
    """The inertia of a few random points."""
    points = rng.normal(size=(5, 3)) * size
    weights = rng.uniform(0.1, 1, size=5)
    points -= weights @ points / weights.sum()
    return sum(m * (p @ p * np.eye(3) - np.outer(p, p)) for m, p in zip(weights, points))


trees = Answers("trees", __file__, crate="skeg-body")
for n in (1, 2, 5, 12):
    kept, largest = {}, []
    for case in range(25):
        links = []
        for i in range(n):
            parent = int(rng.integers(-1, i)) if rng.random() < 0.4 else i - 1
            turn = RollPitchYaw(rng.uniform(-3, 3, size=3)).ToRotationMatrix().matrix()
            rotor = rng.uniform(0, 0.3) if case % 2 else 0.0
            links.append((parent, rng.random() < 0.3, rng.normal(size=3) * 0.3, turn, rng.uniform(0.2, 3), rng.normal(size=3) * 0.1, body(0.1), rotor))
        gravity = np.array([0, 0, -9.81]) if case % 5 else rng.normal(size=3) * 5
        q, v, a = rng.uniform(-3, 3, size=n), rng.uniform(-3, 3, size=n), rng.uniform(-10, 10, size=n)
        largest.append(links)
        found = answer(*build(links, gravity), q, v, a)
        for name, value in dict(links=flat(links), gravity=gravity, q=q, v=v, a=a, **found).items():
            kept.setdefault(name, []).append(np.ravel(value))
    trees.update({f"{n}.{name}": np.array(value) for name, value in kept.items()})
trees.save()

# From `config/ur5e` of https://github.com/UniversalRobots/Universal_Robots_ROS2_Description, as in `crates/skeg-ur/src/ur5e.rs`.
H = np.pi / 2
UR5E = [
    ([0, 0, 0.1625], [0, 0, 0], 3.761, [0, -0.00193, -0.02561], H, [0.00700210, 0.00000073, -0.00001053, 0.00648091, 0.00049994, 0.00657286]),
    ([0, 0, 0], [H, 0, 0], 8.058, [-0.2125, 0, 0.11336], 0, [0.01505885, -0.00005400, 0.00000563, 0.33388086, -0.00000181, 0.33247207]),
    ([-0.425, 0, 0], [0, 0, 0], 2.846, [-0.2422, 0, 0.0265], 0, [0.00399632, -0.00001365, 0.00137272, 0.07879254, -0.00000660, 0.07848510]),
    ([-0.3922, 0, 0.1333], [0, 0, 0], 1.37, [0, -0.01634, -0.0018], H, [0.00165491, -0.00000282, -0.00000438, 0.00135962, 0.00010157, 0.00126279]),
    ([0, -0.0997, 0], [H, 0, 0], 1.3, [0, 0.01634, -0.0018], -H, [0.00135617, -0.00000274, 0.00000444, 0.00127827, -0.00005048, 0.00096614]),
    ([0, 0.0996, 0], [H, np.pi, np.pi], 0.365, [0, 0, -0.001159], 0, [0.00018694, 0.00000006, -0.00000017, 0.00018908, -0.00000092, 0.00025756]),
]
LOAD, AT = 5.0, np.array([0, 0.02, 0.05])
LOAD_INERTIA = np.diag([0.01, 0.02, 0.015])


def ur5e(is_loaded):
    links = []
    for i, (place, rpy, mass, center, roll, tensor) in enumerate(UR5E):
        r = RollPitchYaw(roll, 0, 0).ToRotationMatrix().matrix()
        inertia = np.zeros((3, 3))
        inertia[np.triu_indices(3)] = tensor
        inertia = r @ (inertia + np.triu(inertia, 1).T) @ r.T
        center = np.array(center, float)
        if i == 5 and is_loaded:
            both, middle = mass + LOAD, (mass * center + LOAD * AT) / (mass + LOAD)
            for m, c in ((mass, center - middle), (LOAD, AT - middle)):
                inertia = inertia + m * (c @ c * np.eye(3) - np.outer(c, c))
            mass, center, inertia = both, middle, inertia + LOAD_INERTIA
        links.append((i - 1, False, np.array(place, float), RollPitchYaw(rpy).ToRotationMatrix().matrix(), mass, center, inertia, 0.0))
    return links


arm = Answers("ur5e", __file__, crate="skeg-ur")
kept = {}
for case in range(100):
    is_loaded, is_hanging = case % 4 == 3, case % 5 == 4
    q, v, a = rng.uniform(-2 * np.pi, 2 * np.pi, size=6), rng.uniform(-np.pi, np.pi, size=6), rng.uniform(-10, 10, size=6)
    found = answer(*build(ur5e(is_loaded), np.array([0, 0, 9.81 if is_hanging else -9.81])), q, v, a)
    for name, value in dict(loaded=is_loaded, hanging=is_hanging, q=q, v=v, a=a, **found).items():
        kept.setdefault(name, []).append(np.ravel(np.asarray(value, dtype=float)))
arm.update({f"arm.{name}": np.array(value) for name, value in kept.items()})
print("the largest torque of the UR5e is", np.abs(arm["arm.torques"]).max(), "N m")
arm.save()


def floating(plant, bodies, order, place, turn, q, v, a):
    """`v` and `a`: the base moves (in the axes of the room) and turns (in its own), and then the joints. The same for forces."""
    n, joints = len(q), order - 6
    context = plant.CreateDefaultContext()
    base = plant.GetBodyByName("base")
    plant.SetFreeBodyPose(context, base, RigidTransform(Quaternion(turn), place))
    rotation = plant.CalcRelativeTransform(context, plant.world_frame(), base.body_frame()).rotation().matrix()
    # Drake has turning before moving, and both in the axes of the room: its numbers are `swap` times ours.
    swap = np.zeros((6 + n, 6 + n))
    swap[:3, 3:6], swap[3:6, :3] = rotation, np.eye(3)
    swap[order, 6 + np.arange(n)] = 1
    positions = plant.GetPositions(context)
    positions[7:] = q[np.argsort(joints)]
    plant.SetPositions(context, positions)
    plant.SetVelocities(context, swap @ v)
    forces = MultibodyForces(plant)
    plant.CalcForceElementsContribution(context, forces)
    world, last = plant.world_frame(), bodies[-1].body_frame()
    turning_first = plant.CalcJacobianSpatialVelocity(context, JacobianWrtVariable.kV, last, POINT, world, world) @ swap
    center = plant.CalcCenterOfMassPositionInWorld(context)
    momentum = plant.CalcSpatialMomentumInWorldAboutPoint(context, center)
    return dict(
        forces=swap.T @ plant.CalcInverseDynamics(context, swap @ a, forces), mass=swap.T @ plant.CalcMassMatrix(context) @ swap,
        point=last.CalcPoseInWorld(context) @ POINT, jacobian=np.vstack([turning_first[3:], turning_first[:3]]), center=center,
        momentum=np.r_[momentum.translational(), momentum.rotational()],
        energy=[plant.CalcKineticEnergy(context), plant.CalcPotentialEnergy(context)])


free = Answers("floating", __file__, crate="skeg-body")
for n in (1, 3, 12):
    kept = {}
    for case in range(25):
        links = []
        for i in range(n):
            # Often several links are on the base itself.
            parent = int(rng.integers(-1, i)) if rng.random() < 0.5 else i - 1
            turn = RollPitchYaw(rng.uniform(-3, 3, size=3)).ToRotationMatrix().matrix()
            links.append((parent, rng.random() < 0.3, rng.normal(size=3) * 0.3, turn, rng.uniform(0.2, 3), rng.normal(size=3) * 0.1, body(0.1),
                          rng.uniform(0, 0.3) if case % 2 else 0.0))
        base = (rng.uniform(1, 10), rng.normal(size=3) * 0.1, body(0.2))
        gravity = np.array([0, 0, -9.81]) if case % 5 else np.zeros(3)
        place, turn = rng.normal(size=3), rng.normal(size=4)
        turn /= np.linalg.norm(turn)
        q, v, a = rng.uniform(-3, 3, size=n), rng.uniform(-3, 3, size=6 + n), rng.uniform(-10, 10, size=6 + n)
        found = floating(*build(links, gravity, base), place, turn, q, v, a)
        own = np.r_[base[0], base[1], base[2][np.triu_indices(3)]]
        for name, value in dict(links=flat(links), base=own, gravity=gravity, place=place, turn=turn, q=q, v=v, a=a, **found).items():
            kept.setdefault(name, []).append(np.ravel(value))
    free.update({f"{n}.{name}": np.array(value) for name, value in kept.items()})
free.save()


def posture(links, rest, low, high, goal):
    """The joints closest to `rest`, and within their ends, for which the point of the last link is at `goal`. Drake solves that with SNOPT."""
    plant, bodies, order = build(links, [0, 0, -9.81])
    problem = InverseKinematics(plant, with_joint_limits=False)
    q, program = problem.q()[order], problem.prog()
    program.AddBoundingBoxConstraint(low, high, q)
    program.AddQuadraticErrorCost(np.eye(len(q)), rest, q)
    problem.AddPositionConstraint(bodies[-1].body_frame(), POINT, plant.world_frame(), goal, goal)
    options = SolverOptions()
    options.SetOption(SnoptSolver.id(), "Major optimality tolerance", 1e-9)
    options.SetOption(SnoptSolver.id(), "Major feasibility tolerance", 1e-10)
    result = SnoptSolver().Solve(program, rest[np.argsort(order)], options)
    return result.is_success(), result.GetSolution(q)


# The trees with 12 joints from above.
reach, kept = Answers("reach", __file__, crate="skeg-body"), {}
for links in largest:
    rest = rng.uniform(-1, 1, 12)
    low, high = rest - rng.uniform(0.05, 0.6, 12), rest + rng.uniform(0.05, 0.6, 12)
    # Somewhere that it can get to.
    somewhere = rng.uniform(low, high)
    goal = answer(*build(links, [0, 0, -9.81]), somewhere, np.zeros(12), np.zeros(12))["point"]
    solved, q = posture(links, rest, low, high, goal)
    for name, value in dict(rest=rest, low=low, high=high, goal=goal, solved=float(solved), q=q).items():
        kept.setdefault(name, []).append(value)
for name, values in kept.items():
    reach[name] = np.array(values)
reach.save(tolerance=1e-5)
