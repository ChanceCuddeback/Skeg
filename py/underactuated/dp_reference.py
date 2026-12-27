"""Value iteration on a mesh according to Drake, with the examples of the chapter on dynamic programming.

Drake numbers the nodes of a mesh along the first axis first, and `skeg::mesh` along the last. All tables here
are written in the order of `skeg`.

`FittedValueIteration` moves each state with a simulator. Its integrator is told to be accurate to 1e-10, so what
remains between the two implementations is when they stop.
"""
import numpy as np
from common import Answers
from pydrake.all import (
    BarycentricMesh,
    DiagramBuilder,
    DiscreteAlgebraicRiccatiEquation,
    DynamicProgrammingOptions,
    FittedValueIteration,
    LinearProgrammingApproximateDynamicProgramming,
    LinearSystem,
    LogVectorOutput,
    PeriodicBoundaryCondition,
    Simulator,
    WrapToSystem,
    ZeroOrderHold,
)
from pydrake.examples import PendulumPlant

answers = Answers("dp", __file__)


def rounded(values, digits=9):
    """So that the file stays small."""
    return np.round(np.asarray(values, dtype=float), digits) + 0.0


def accurate(system):
    simulator = Simulator(system)
    integrator = simulator.get_mutable_integrator()
    integrator.set_target_accuracy(1e-10)
    integrator.set_maximum_step_size(0.01)
    return simulator


def double_integrator():
    return LinearSystem(A=[[0, 1], [0, 0]], B=[[0], [1]], C=np.eye(2), D=np.zeros((2, 1)))


def quadratic_cost(plant):
    def cost(context):
        x = state(context)
        u = plant.EvalVectorInput(context, 0).CopyToVector()
        return x @ x + u @ u

    return cost


def in_order_of_skeg(values, grids):
    """From first axis first to last axis first."""
    return np.reshape(values, [len(g) for g in grids], order="F").reshape(-1)


def mesh_value_iteration(name, plant, cost, grids, inputs, time_step, discount, tolerance, periodic=None):
    options = DynamicProgrammingOptions()
    options.discount_factor = discount
    options.convergence_tol = tolerance
    if periodic is not None:
        options.periodic_boundary_conditions = [PeriodicBoundaryCondition(*periodic)]
    policy, cost_to_go = FittedValueIteration(
        accurate(plant), cost, [set(g) for g in grids], [set(inputs)], time_step, options
    )
    answers[f"{name}.cost"] = rounded(in_order_of_skeg(cost_to_go, grids))
    answers[f"{name}.policy"] = rounded(in_order_of_skeg(policy.get_output_values(), grids))
    return policy


def state(context):
    return context.get_continuous_state_vector().CopyToVector()


# How Drake looks things up, in three dimensions with one that starts over.
rng = np.random.default_rng(1)
grids = [np.linspace(-1, 2, 4), np.linspace(0, 3, 6), np.linspace(-2, 2, 5)]
mesh = BarycentricMesh([set(g) for g in grids])
table = rng.uniform(-1, 1, (2, mesh.get_num_mesh_points()))
states = rng.uniform(-3, 4, (3, 60))
answers["lookup.table"] = np.stack([in_order_of_skeg(row, grids) for row in table], axis=1)
answers["lookup.states"] = states.T
answers["lookup.values"] = np.stack([mesh.Eval(table, x) for x in states.T])

# The double integrator, with the meshes and costs of `on_a_mesh.ipynb`.
plant = double_integrator()
grids = [np.linspace(-3, 3, 31), np.linspace(-4, 4, 51)]
inputs = np.linspace(-1, 1, 9)
mesh_value_iteration(
    "minimum_time",
    plant,
    lambda c: 0.0 if state(c) @ state(c) < 0.05 else 1.0,
    grids,
    inputs,
    0.01,
    1.0,
    1e-10,
)
mesh_value_iteration(
    "quadratic",
    plant,
    quadratic_cost(plant),
    grids,
    inputs,
    0.01,
    1.0,
    1e-10,
)

# A small one, for the linear program.
mesh_value_iteration(
    "small",
    plant,
    quadratic_cost(plant),
    [np.linspace(-2, 2, 9), np.linspace(-1.5, 1.5, 7)],
    np.linspace(-1, 1, 5),
    0.2,
    1.0,
    1e-12,
)

# The pendulum with 3 N m, of the same notebook.
pendulum = PendulumPlant()


def swing_up_cost(context):
    x = state(context) - [np.pi, 0]
    u = pendulum.EvalVectorInput(context, 0).CopyToVector()
    return 2 * x @ x + u @ u


grids = [np.linspace(0, 2 * np.pi, 51), np.linspace(-10, 10, 51)]
policy = mesh_value_iteration(
    "pendulum",
    pendulum,
    swing_up_cost,
    grids,
    np.linspace(-3, 3, 9),
    0.01,
    0.999,
    1e-10,
    periodic=(0, 0.0, 2 * np.pi),
)

# Drake's policy on Drake's pendulum: the policy acts every 10 ms, and everything in between is accurate.
builder = DiagramBuilder()
plant = builder.AddSystem(PendulumPlant())
wrap = builder.AddSystem(WrapToSystem(2))
wrap.set_interval(0, 0, 2 * np.pi)
policy = builder.AddSystem(policy)
hold = builder.AddSystem(ZeroOrderHold(0.01, 1))
builder.Connect(plant.get_output_port(0), wrap.get_input_port(0))
builder.Connect(wrap.get_output_port(0), policy.get_input_port(0))
builder.Connect(policy.get_output_port(0), hold.get_input_port(0))
builder.Connect(hold.get_output_port(0), plant.get_input_port(0))
log = LogVectorOutput(plant.get_output_port(0), builder, 0.5)
diagram = builder.Build()
starts = np.array([[0.1, 0.0], [1.0, -2.0], [4.0, 3.0], [np.pi - 0.5, 0.0]])
answers["swing_up.starts"] = starts
for k, start in enumerate(starts):
    simulator = accurate(diagram)
    context = simulator.get_mutable_context()
    context.SetContinuousState(start)
    simulator.Initialize()
    simulator.AdvanceTo(8.0)
    # Every half second from 0 to 8, one state per row.
    answers[f"swing_up.states{k}"] = log.FindLog(context).data().T

# The best cost-to-go x' S x of the double integrator with a held input, by the Riccati equation.
# Discounted: the cost is dt * (x'x + u'u), and each step counts `discount` times the one before.
for name, time_step, discount in [("a", 0.1, 1.0), ("b", 0.05, 1.0), ("c", 0.1, 0.9)]:
    A = np.array([[1, time_step], [0, 1]])
    B = np.array([[time_step**2 / 2], [time_step]])
    S = DiscreteAlgebraicRiccatiEquation(
        np.sqrt(discount) * A, B, time_step * np.eye(2), time_step * np.eye(1) / discount
    )
    answers[f"riccati_{name}.setup"] = [time_step, discount]
    answers[f"riccati_{name}.s"] = S

# The linear program with a cost-to-go that is a quadratic function of the state (which is not the best one, because
# of the limits of the input).
plant = double_integrator()
q, v, u = np.meshgrid(np.linspace(-2, 2, 7), np.linspace(-2, 2, 7), [0.0], indexing="ij")
samples = np.stack([q.reshape(-1), v.reshape(-1)])
options = DynamicProgrammingOptions()
options.discount_factor = 0.95


def quadratic(x, p):
    return p[0] * x[0] * x[0] + p[1] * x[0] * x[1] + p[2] * x[1] * x[1] + p[3]


answers["features.parameters"] = LinearProgrammingApproximateDynamicProgramming(
    accurate(plant),
    quadratic_cost(plant),
    quadratic,
    4,
    samples,
    np.linspace(-1, 1, 5).reshape(1, -1),
    0.1,
    options,
)

answers.save()
