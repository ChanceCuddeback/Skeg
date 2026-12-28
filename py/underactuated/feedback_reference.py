"""Swing-ups, partial feedback linearization, regions of attraction and shortest paths, according to Drake and SciPy.

The laws are written here from Drake's own mass matrices, bias terms and energies, and not from the formulas of the Rust
code. Simulations use Drake's integrator with an accuracy of 1e-10.
"""
import numpy as np
from common import Answers
from pydrake.all import (
    BasicVector,
    DiagramBuilder,
    InputPortIndex,
    LeafSystem,
    LinearQuadraticRegulator,
    Linearize,
    MathematicalProgram,
    ClarabelSolver,
    MultibodyForces,
    MultibodyPlant,
    OutputPortIndex,
    Parser,
    Simulator,
    SolverOptions,
)
from pydrake.examples import AcrobotPlant, AcrobotSpongController, PendulumPlant
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import beta
from underactuated import ConfigureParser

rng = np.random.default_rng(4)
answers = Answers("feedback", __file__)


def multibody(url):
    plant = MultibodyPlant(0.0)
    parser = Parser(plant)
    ConfigureParser(parser)
    parser.AddModelsFromUrl(url)
    plant.Finalize()
    return plant


class Law(LeafSystem):
    """u = law(x)"""

    def __init__(self, n, law):
        super().__init__()
        self.DeclareVectorInputPort("x", BasicVector(n))
        self.DeclareVectorOutputPort(
            "u", 1, lambda c, out: out.SetFromVector([law(self.get_input_port().Eval(c))])
        )


def simulate(plant, controller, x0, times, input_port=0, state_port=0):
    """The states of the closed loop at these times."""
    builder = DiagramBuilder()
    plant = builder.AddSystem(plant)
    controller = builder.AddSystem(controller)
    builder.Connect(plant.get_output_port(state_port), controller.get_input_port(0))
    builder.Connect(controller.get_output_port(0), plant.get_input_port(input_port))
    simulator = Simulator(builder.Build())
    integrator = simulator.get_mutable_integrator()
    integrator.set_target_accuracy(1e-10)
    integrator.set_maximum_step_size(1e-2)
    simulator.get_mutable_context().SetContinuousState(x0)
    simulator.Initialize()
    states = []
    for t in times:
        simulator.AdvanceTo(t)
        states.append(simulator.get_context().get_continuous_state_vector().CopyToVector())
    return np.array(states)


# ---- LQR at the top, with the weights of the notes.
def lqr(name, plant, top, Q, port=0, state_port=0):
    context = plant.CreateDefaultContext()
    plant.get_input_port(port).FixValue(context, [0.0])
    context.SetContinuousState(top)
    linear = Linearize(plant, context, InputPortIndex(port), OutputPortIndex(state_port))
    K, S = LinearQuadraticRegulator(linear.A(), linear.B(), Q, np.eye(1))
    answers[f"{name}.gain"], answers[f"{name}.cost"] = K, S
    return K, S


four = np.diag([10.0, 10.0, 1.0, 1.0])
K1, S1 = lqr("pendulum", PendulumPlant(), [np.pi, 0], np.diag([10.0, 1.0]))
cart = multibody("package://underactuated/models/cartpole.urdf")
cart_port = int(cart.get_actuation_input_port().get_index())
cart_state = int(cart.get_state_output_port().get_index())
lqr("cart_pole", cart, [0, np.pi, 0, 0], four, cart_port, cart_state)
lqr("acrobot", AcrobotPlant(), [np.pi, 0, 0, 0], four)

# ---- Energy shaping for the pendulum, as in the notes' notebook `energy_shaping`: gain 0.1, 3 N m.
pendulum = PendulumPlant()
pc = pendulum.CreateDefaultContext()
pc.SetContinuousState([np.pi, 0])
top_energy = pendulum.EvalPotentialEnergy(pc)


def pump(x, limit=3.0):
    pc.SetContinuousState(x)
    excess = pendulum.EvalPotentialEnergy(pc) + pendulum.EvalKineticEnergy(pc) - top_energy
    return np.clip(0.1 * x[1] - 0.1 * x[1] * excess, -limit, limit)


times = np.arange(1, 9) * 0.5
for i, x0 in enumerate([[0.1, 0.0], [-1.0, 0.5], [0.0, 9.0]]):
    answers[f"pump{i}.start"] = x0
    answers[f"pump{i}.path"] = simulate(PendulumPlant(), Law(2, pump), x0, times)

# ---- The cart-pole: collocated linearization and energy shaping of the pole, with M, C and gravity from Drake.
cc = cart.CreateDefaultContext()


def parts(plant, context, x):
    """M and tau of M a = tau + B u."""
    plant.SetPositionsAndVelocities(context, x)
    forces = MultibodyForces(plant)
    plant.CalcForceElementsContribution(context, forces)
    # tau_id = M a + C v - (what the force elements, gravity and damping do)
    return (
        plant.CalcMassMatrix(context),
        -plant.CalcInverseDynamics(context, np.zeros(plant.num_velocities()), forces),
    )


def achieve(M, tau, B, H, drift, wanted):
    """The input with H a + drift = wanted, from one linear system for a and u."""
    n, p = len(tau), len(wanted)
    A = np.block([[M, -B], [H, np.zeros((p, B.shape[1]))]])
    return np.linalg.solve(A, np.concatenate([tau, wanted - drift]))[n:]


def cart_law(x):
    M, tau = parts(cart, cc, x)
    m, l, g = 1.0, 0.5, 9.81
    excess = 0.5 * m * (l * x[3]) ** 2 - m * g * l * np.cos(x[1]) - m * g * l
    wanted = 20.0 * x[3] * np.cos(x[1]) * excess - 1.0 * x[0] - 1.0 * x[2]
    u = achieve(M, tau, np.array([[1.0], [0.0]]), np.array([[1.0, 0.0]]), 0.0, np.array([wanted]))
    return np.clip(u[0], -100.0, 100.0)


for i, x0 in enumerate([[0.0, 0.3, 0.0, 0.0], [0.5, -2.0, 0.0, 1.0]]):
    plant = multibody("package://underactuated/models/cartpole.urdf")
    answers[f"cart_pump{i}.start"] = x0
    answers[f"cart_pump{i}.path"] = simulate(
        plant, Law(4, cart_law), x0, times, cart_port, cart_state
    )

# ---- Partial feedback linearization: the input that achieves an acceleration, checked in Drake's plant.
acrobot = AcrobotPlant()
ac = acrobot.CreateDefaultContext()


def acrobot_parts(x):
    acrobot.get_input_port(0).FixValue(ac, [0.0])
    ac.SetContinuousState(x)
    M = acrobot.MassMatrix(ac)
    return M, -acrobot.DynamicsBiasTerm(ac)


def tip(length):
    """Height of the tip of a pole, y = -l cos q2."""
    return lambda x: (np.array([[0.0, length * np.sin(x[1])]]), length * np.cos(x[1]) * x[3] ** 2)


def hand(x):
    """Height of the hand of the acrobot, whose second link is taken as 2 m, as in Drake's drawing."""
    s1, s12 = np.sin(x[0]), np.sin(x[0] + x[1])
    c1, c12 = np.cos(x[0]), np.cos(x[0] + x[1])
    w = x[2] + x[3]
    return np.array([[s1 + 2 * s12, 2 * s12]]), c1 * x[2] ** 2 + 2 * c12 * w**2


def rates(name, x, u):
    plant, context, port = (cart, cc, cart_port) if name == "cart_pole" else (acrobot, ac, 0)
    plant.get_input_port(port).FixValue(context, u)
    context.SetContinuousState(x)
    return plant.EvalTimeDerivatives(context).CopyToVector()


for name, B, get, task in [
    ("cart_pole", [[1.0], [0.0]], lambda x: parts(cart, cc, x), tip(0.5)),
    ("acrobot", [[0.0], [1.0]], acrobot_parts, hand),
]:
    B = np.array(B)
    X, W, U = [], [], []
    for _ in range(10):
        x, wanted = rng.uniform(-3, 3, 4), rng.uniform(-5, 5)
        M, tau = get(x)
        row = []
        for H, drift in [(B.T, 0.0), (1 - B.T, 0.0), task(x)]:
            u = achieve(M, tau, B, H, drift, np.array([wanted]))
            a = rates(name, x, u)[2:]
            assert abs(H @ a + drift - wanted)[0] < 1e-9 * (1 + abs(u[0])), "Drake does not do that"
            row.append(u[0])
        X.append(x), W.append(wanted), U.append(row)
    answers[f"{name}.states"], answers[f"{name}.wanted"], answers[f"{name}.inputs"] = X, W, U

# ---- Spong's controller in Drake, without and with its balancing.
spong = AcrobotSpongController()
sc = spong.CreateDefaultContext()


def spong_output(x, threshold):
    sc.get_mutable_numeric_parameter(0).set_balancing_threshold(threshold)
    spong.get_input_port(0).FixValue(sc, x)
    return spong.get_output_port(0).Eval(sc)[0]


X = np.vstack([
    rng.uniform(-1, 1, (15, 4)) * [np.pi, 0.4, 1.0, 0.3],  # often within the limit
    rng.uniform(-1, 1, (15, 4)) * [2 * np.pi, 2 * np.pi, 3.0, 3.0],
])
answers["spong.states"] = X
answers["spong.pump"] = [spong_output(x, 0.0) for x in X]
near = np.array([np.pi, 0, 0, 0]) + rng.uniform(-0.05, 0.05, (10, 4)) + np.outer(range(-5, 5), [2 * np.pi, 0, 0, 0])
answers["spong.near"] = near
answers["spong.balance"] = [spong_output(x, 1e3) for x in near]

# With Drake's gains, a change of the start by 1e-9 can change the path by 1 within 0.25 s: the pump feeds the speed of the elbow back
# with 200 N m s, so the elbow runs away from rest at 600/s. So compare one path for 1 s that is not sensitive, whole paths with a
# hundredth of the pump, and whether it stands in the end.
def acrobot_path(x0, times, k_e=5.0):
    builder = DiagramBuilder()
    plant, controller = builder.AddSystem(AcrobotPlant()), builder.AddSystem(AcrobotSpongController())
    builder.Connect(plant.get_output_port(0), controller.get_input_port(0))
    builder.Connect(controller.get_output_port(0), plant.get_input_port(0))
    simulator = Simulator(builder.Build())
    context = simulator.get_mutable_context()
    controller.GetMyMutableContextFromRoot(context).get_mutable_numeric_parameter(0).set_k_e(k_e)
    simulator.get_mutable_integrator().set_target_accuracy(1e-10)
    simulator.get_mutable_integrator().set_maximum_step_size(1e-2)
    context.SetContinuousState(x0)
    states = []
    for t in times:
        simulator.AdvanceTo(t)
        states.append(context.get_continuous_state_vector().CopyToVector())
    return np.array(states)


starts = [[0.1, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [-0.4, 0.3, 0.0, 0.0]]
answers["swing.path"] = acrobot_path(starts[2], np.arange(1, 5) * 0.25)
for i, x0 in enumerate(starts):
    answers[f"swing{i}.start"] = x0
    answers[f"swing{i}.soft"] = acrobot_path(x0, np.arange(1, 11) * 0.5, 0.05)
    answers[f"swing{i}.end"] = acrobot_path(x0, [30.0])
    height = -np.cos(answers[f"swing{i}.end"][0, 0]) - np.cos(answers[f"swing{i}.end"][0, :2].sum())
    assert height > 2 - 1e-8, "Drake's acrobot does not stand"

# ---- How far up x'Sx the LQR of the pendulum works with 3 N m. In two dimensions the largest invariant level is the lowest
# value at which dV/dt = 0, which only takes a search over all directions.
m, l, b, g, limit = 1.0, 0.5, 0.1, 9.81, 3.0


def closed(d):
    u = np.clip(-(K1 @ d)[0], -limit, limit)
    return np.array([d[1], (u - b * d[1] + m * g * l * np.sin(d[0])) / (m * l * l)])


def decrease(level, direction):
    d = direction * np.sqrt(level / (direction @ S1 @ direction))
    return d @ S1 @ closed(d)


levels = np.linspace(0.05, 30, 600)
lowest = np.inf
for angle in np.linspace(0, np.pi, 4001):
    direction = np.array([np.cos(angle), np.sin(angle)])
    values = np.array([decrease(v, direction) for v in levels[levels < lowest + 0.1]])
    if (values >= 0).any():
        k = int(np.argmax(values >= 0))
        assert k > 0
        lowest = min(lowest, brentq(decrease, levels[k - 1], levels[k], args=(direction,), xtol=1e-10))
# Just below, all starts at the edge arrive. Just above, one of them goes further out.
for part, inside in [(0.995, True), (1.005, False)]:
    worst = 0.0
    for angle in np.linspace(0, 2 * np.pi, 400, endpoint=False):
        d = np.array([np.cos(angle), np.sin(angle)])
        d *= np.sqrt(part * lowest / (d @ S1 @ d))
        path = solve_ivp(lambda _, d: closed(d), [0, 3], d, rtol=1e-9, atol=1e-10, max_step=0.01).y
        worst = max(worst, np.einsum("ik,ij,jk->k", path, S1, path).max() / (part * lowest))
    assert (worst < 1 + 1e-7) == inside, (part, worst)
print("largest invariant level of the pendulum's LQR:", lowest)
answers["pendulum.level"] = lowest

# ---- The largest value of one quadratic function on an ellipsoid (S-procedure, with Clarabel).
for n in (2, 4):
    for i in range(5):
        roots = rng.uniform(-1, 1, (2, n, n))
        inner, outer = roots[0] @ roots[0].T + 0.1 * np.eye(n), roots[1] @ roots[1].T
        offset, level = rng.uniform(-1, 1, n) * (i > 0), rng.uniform(0.2, 2)
        # max (offset + e)' outer (offset + e) with e' inner e <= level
        prog = MathematicalProgram()
        t, s = prog.NewContinuousVariables(1, "t")[0], prog.NewContinuousVariables(1, "s")[0]
        block = np.zeros((n + 1, n + 1), dtype=object)
        block[:n, :n] = s * inner - outer
        block[:n, n] = block[n, :n] = -outer @ offset
        block[n, n] = t - s * level - offset @ outer @ offset
        prog.AddPositiveSemidefiniteConstraint(block)
        prog.AddLinearConstraint(s >= 0)
        prog.AddLinearCost(t)
        options = SolverOptions()
        for tolerance in ("tol_gap_abs", "tol_gap_rel", "tol_feas"):
            options.SetOption(ClarabelSolver.id(), tolerance, 1e-11)
        result = ClarabelSolver().Solve(prog, None, options)
        assert result.is_success()
        name = f"fit{n}{i}"
        answers[f"{name}.inner"], answers[f"{name}.outer"] = inner, outer
        answers[f"{name}.offset"], answers[f"{name}.level"] = offset, level
        answers[f"{name}.value"] = result.get_optimal_cost()

# ---- Bounds on a share from samples (Clopper and Pearson), and shortest paths.
cases = [(1000, 0, 0.99), (5000, 0, 0.95), (1000, 3, 0.99), (50, 20, 0.9)]
answers["bounds"] = [[n, k, c, beta.ppf(c, k + 1, n - k)] for n, k, c in cases]

points = rng.uniform(0, 1, (60, 2))
distance = np.linalg.norm(points[:, None] - points[None], axis=2)
graph = np.where((distance < 0.2) & (distance > 0), distance * rng.uniform(1.0, 1.5, (60, 60)), 0.0)
lengths = dijkstra(csr_matrix(graph))
lengths[np.isinf(lengths)] = -1
answers["graph.points"], answers["graph.edges"] = points, graph
answers["graph.lengths"] = lengths[:10]
answers.save()
