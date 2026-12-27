"""Linear quadratic regulators according to Drake, and according to SciPy where Drake has none."""
import numpy as np
from common import Answers
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    ClarabelSolver,
    DiagramBuilder,
    DiscreteTimeLinearQuadraticRegulator,
    FiniteHorizonLinearQuadraticRegulator,
    FiniteHorizonLinearQuadraticRegulatorOptions,
    InputPortIndex,
    Linearize,
    LinearQuadraticRegulator,
    LinearSystem,
    MathematicalProgram,
    MultibodyPlant,
    OutputPortSelection,
    Parser,
    PiecewisePolynomial,
    SolverOptions,
)
from pydrake.examples import AcrobotPlant, PendulumPlant, QuadrotorPlant, StabilizingLQRController
from scipy.integrate import quad_vec, solve_ivp
from scipy.linalg import expm, solve_continuous_are
from underactuated import ConfigureParser
from underactuated.quadrotor2d import Quadrotor2D

answers = Answers("lqr", __file__)


def positive(rng, n, floor=0.1):
    root = rng.uniform(-1, 1, (n, n))
    return root @ root.T + floor * np.eye(n)


def cart_pole():
    plant = MultibodyPlant(0.0)
    parser = Parser(plant)
    ConfigureParser(parser)
    parser.AddModelsFromUrl("package://underactuated/models/cartpole.urdf")
    plant.Finalize()
    return plant


def check_riccati(A, B, Q, R, K, S, N=0.0):
    """Drake's own answer has to solve the equation."""
    left = A.T @ S + S @ A - K.T @ R @ K + Q
    assert np.abs(left).max() < 1e-8 * np.abs(S).max(), np.abs(left).max()


# Balancing, with the costs of the notes' notebooks.
def balance(name, plant, x0, u0, Q, R, port=0):
    context = plant.CreateDefaultContext()
    plant.get_input_port(port).FixValue(context, u0)
    context.SetContinuousState(x0)
    linear = Linearize(plant, context, InputPortIndex(port), OutputPortSelection.kNoOutput)
    K, S = LinearQuadraticRegulator(linear.A(), linear.B(), Q, R)
    check_riccati(linear.A(), linear.B(), Q, R, K, S)
    policy = LinearQuadraticRegulator(plant, context, Q, R, input_port_index=InputPortIndex(port))
    assert np.allclose(policy.D(), -K)
    answers[f"{name}.K"] = K
    answers[f"{name}.S"] = S


balance("acrobot", AcrobotPlant(), [np.pi, 0, 0, 0], [0.0], np.diag([10.0, 10, 1, 1]), np.eye(1))
plant = cart_pole()
port = int(plant.get_actuation_input_port().get_index())
balance("cart_pole", plant, [0, np.pi, 0, 0], [0.0], np.diag([10.0, 10, 1, 1]), np.eye(1), port)
planar = Quadrotor2D()
balance(
    "planar_quadrotor",
    planar,
    np.zeros(6),
    planar.mass * planar.gravity / 2 * np.ones(2),
    np.diag([10, 10, 10, 1, 1, planar.length / 2 / np.pi]),
    np.array([[0.1, 0.05], [0.05, 0.1]]),
)

# The quadrotor in three dimensions.
quadrotor = QuadrotorPlant()
hover = quadrotor.m() * quadrotor.g() / 4 / quadrotor.force_constant() * np.ones(4)
answers["quadrotor.parameters"] = [
    quadrotor.m(),
    quadrotor.length(),
    *np.diag(quadrotor.inertia()),
    quadrotor.force_constant(),
    quadrotor.moment_constant(),
    quadrotor.g(),
]
rng = np.random.default_rng(3)
context = quadrotor.CreateDefaultContext()
for i in range(6):
    x, u = rng.uniform(-1.3, 1.3, 12), rng.uniform(0, 4, 4)
    x[5] *= 2
    x[6:] *= 3
    quadrotor.get_input_port(0).FixValue(context, u)
    context.SetContinuousState(x)
    answers[f"quadrotor{i}.x"] = x
    answers[f"quadrotor{i}.u"] = u
    answers[f"quadrotor{i}.rates"] = quadrotor.EvalTimeDerivatives(context).CopyToVector()
balance("quadrotor", quadrotor, np.zeros(12), hover, np.diag([10.0] * 6 + [1.0] * 6), np.eye(4))
drake = StabilizingLQRController(quadrotor, [0, 0, 1])
answers["quadrotor.stabilizing"] = drake.D()

# Systems at random, with a cross term, a constraint, an implicit form and a discount.
for i, (n, m) in enumerate([(3, 1), (4, 2), (6, 3)]):
    rng = np.random.default_rng(10 + i)
    A, B, E = rng.uniform(-2, 2, (n, n)), rng.uniform(-2, 2, (n, m)), rng.uniform(-1, 1, (n, n))
    E += 3 * np.eye(n)
    whole = positive(rng, n + m)
    Q, R, N = whole[:n, :n], whole[n:, n:], whole[:n, n:]
    F = rng.uniform(-1, 1, (n // 2, n))
    for name, value in dict(A=A, B=B, E=E, Q=Q, R=R, N=N, F=F).items():
        answers[f"random{i}.{name}"] = value

    def put(name, K, S):
        answers[f"random{i}.{name}.K"] = K
        answers[f"random{i}.{name}.S"] = S

    put("plain", *LinearQuadraticRegulator(A, B, Q, R))
    put("cross", *LinearQuadraticRegulator(A, B, Q, R, N))
    put("manifold", *LinearQuadraticRegulator(A, B, Q, R, F=F))
    put("discrete", *DiscreteTimeLinearQuadraticRegulator(A, B, Q, R))
    put("discrete_cross", *DiscreteTimeLinearQuadraticRegulator(A, B, Q, R, N))
    S = solve_continuous_are(A, B, Q, R, e=E)
    put("implicit", np.linalg.solve(R, B.T @ S @ E), S)
    # Drake's advice for a discount, and the gain from the definition.
    gamma = 0.7
    _, S = DiscreteTimeLinearQuadraticRegulator(np.sqrt(gamma) * A, B, Q, R / gamma)
    put("discounted", gamma * np.linalg.solve(R + gamma * B.T @ S @ B, B.T @ S @ A), S)

    # The projection written out for discrete time, which Drake leaves to its user.
    P = np.linalg.svd(F)[2][n // 2 :]
    K, S = DiscreteTimeLinearQuadraticRegulator(P @ A @ P.T, P @ B, P @ Q @ P.T, R)
    put("discrete_manifold", K @ P, P.T @ S @ P)

    # What one step of 0.3 s does and costs, by quadrature.
    joint = np.block([[A, B], [np.zeros((m, n + m))]])
    weight = np.block([[Q, np.zeros((n, m))], [np.zeros((m, n)), R]])
    cost, error = quad_vec(
        lambda t: expm(joint * t).T @ weight @ expm(joint * t), 0, 0.3, epsabs=1e-13, epsrel=1e-13
    )
    assert error < 1e-10
    answers[f"random{i}.sampled.moved"] = expm(joint * 0.3)[:n]
    answers[f"random{i}.sampled.cost"] = cost

# The ballbot of the notes' notebook, on a rail so that it cannot leave the ground.
BALLBOT = """<robot name="ballbot">
  <link name="ground"><collision><origin xyz="0 0 -5"/><geometry><box size="1000 1000 10"/></geometry>
    <drake:proximity_properties><drake:mu_dynamic value="100"/><drake:mu_static value="100"/>
    </drake:proximity_properties></collision></link>
  <joint name="weld" type="fixed"><parent link="world"/><child link="ground"/></joint>
  <link name="rail"/>
  <link name="ball"><inertial><mass value="5"/>
    <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    <collision><geometry><sphere radius="0.1"/></geometry>
    <drake:proximity_properties><drake:mu_dynamic value="100"/><drake:mu_static value="100"/>
    </drake:proximity_properties></collision></link>
  <link name="bot"><inertial><origin xyz="0 0 0.05"/><mass value="4"/>
    <inertia ixx="0.018" ixy="0" ixz="0" iyy="0.018" iyz="0" izz="0.0288"/></inertial></link>
  <joint name="x" type="prismatic"><parent link="world"/><child link="rail"/>
    <origin xyz="0 0 0.099"/><axis xyz="1 0 0"/></joint>
  <joint name="ball" type="continuous"><parent link="rail"/><child link="ball"/><axis xyz="0 -1 0"/></joint>
  <joint name="bot" type="continuous"><parent link="ball"/><child link="bot"/><axis xyz="0 -1 0"/></joint>
  <transmission type="SimpleTransmission" name="t"><actuator name="t"/><joint name="bot"/></transmission>
</robot>""".replace('name="ballbot"', 'name="ballbot" xmlns:drake="http://drake.mit.edu"')

# Rolling as a constraint: x = -r ball.
r = 0.1
free = MultibodyPlant(0.0)
Parser(free).AddModelsFromString(BALLBOT, "urdf")
free.Finalize()
context = free.CreateDefaultContext()
rng = np.random.default_rng(7)
for i in range(4):
    x, u = rng.uniform(-1.5, 1.5, 6), rng.uniform(-3, 3, 1)
    free.SetPositionsAndVelocities(context, x)
    J = np.array([[1, r, 0]])
    whole = np.block([[free.CalcMassMatrix(context), -J.T], [J, np.zeros((1, 1))]])
    force = free.CalcGravityGeneralizedForces(context) - free.CalcBiasTerm(context)
    force = force + free.MakeActuationMatrix() @ u
    answers[f"ballbot{i}.x"] = x
    answers[f"ballbot{i}.u"] = u
    answers[f"ballbot{i}.rates"] = np.concatenate([x[3:], np.linalg.solve(whole, [*force, 0])[:3]])

# Rolling because of friction, as in the notebook: with the radius that the soft ground leaves of the ball.
builder = DiagramBuilder()
contact, _ = AddMultibodyPlantSceneGraph(builder, 0.001)
contact.SetUseSampledOutputPorts(False)
Parser(contact).AddModelsFromString(BALLBOT, "urdf")
contact.Finalize()
builder.ExportInput(contact.get_actuation_input_port(), "torque")
diagram = builder.Build()
context = diagram.CreateDefaultContext()
diagram.get_input_port().FixValue(context, [0])
context.SetDiscreteState(np.zeros(6))
linear = Linearize(diagram, context, output_port_index=OutputPortSelection.kNoOutput)
r = 0.0995
n = np.sqrt(1 + r**2)
P = np.array(
    [[r / n, -1 / n, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, r / n, -1 / n, 0], [0, 0, 0, 0, 0, 1]]
)
K, S = DiscreteTimeLinearQuadraticRegulator(
    P @ linear.A() @ P.T, P @ linear.B(), np.diag([10.0, 10, 1, 1]), np.eye(1)
)
answers["ballbot.A"], answers["ballbot.B"], answers["ballbot.P"] = linear.A(), linear.B(), P
answers["ballbot.K"], answers["ballbot.S"] = K @ P, P.T @ S @ P

# LQR as a convex problem: the largest S for which no input beats the cost-to-go x'Sx.
A, B, Q, R = (np.array(answers[f"random1.{k}"]) for k in "ABQR")
prog = MathematicalProgram()
S = prog.NewSymmetricContinuousVariables(4)
prog.AddPositiveSemidefiniteConstraint(np.block([[A.T @ S + S @ A + Q, S @ B], [B.T @ S, R]]))
prog.AddLinearCost(-np.trace(S))
options = SolverOptions()
for name in ["tol_gap_abs", "tol_gap_rel", "tol_feas"]:
    options.SetOption(ClarabelSolver.id(), name, 1e-11)
result = ClarabelSolver().Solve(prog, None, options)
assert result.is_success()
answers["convex.S"] = result.GetSolution(S).astype(float)

# The notes' notebook that compares discrete with continuous time.
for h in [1.0, 0.1, 0.01]:
    A, B = np.array([[1, h], [0, 1]]), np.array([[0], [h]])
    K, S = DiscreteTimeLinearQuadraticRegulator(A, B, h * np.eye(2), h * np.eye(1))
    answers[f"steps{h}.K"] = K
    answers[f"steps{h}.S"] = S


# Along trajectories: a cubic for the states and a straight line for the inputs between the times, as in `Trajectory`.
def track(name, plant, times, states, inputs, goal, Q, R, N, Qf, port=0, root=False):
    n, m = states.shape[1], inputs.shape[1]
    context = plant.CreateDefaultContext()

    def f(x, u):
        plant.get_input_port(port).FixValue(context, u)
        context.SetContinuousState(x)
        return plant.EvalTimeDerivatives(context).CopyToVector()

    def curve(x, u):
        rates = np.array([f(*xu) for xu in zip(x, u)])
        return (
            PiecewisePolynomial.CubicHermite(times, x.T, rates.T),
            PiecewisePolynomial.FirstOrderHold(times, u.T),
        )

    options = FiniteHorizonLinearQuadraticRegulatorOptions()
    options.x0, options.u0 = curve(states, inputs)
    answers[f"{name}.times"] = times
    answers[f"{name}.states"] = states
    answers[f"{name}.inputs"] = inputs
    options.xd, options.ud = options.x0, options.u0
    if goal is not None:
        options.xd, options.ud = curve(*goal)
        answers[f"{name}.goal_states"], answers[f"{name}.goal_inputs"] = goal
    options.Qf, options.N = Qf, N
    options.input_port_index = InputPortIndex(port)
    options.use_square_root_method = root
    options.simulator_config.accuracy = 1e-10
    options.simulator_config.max_step_size = 1e-3
    f(states[0], inputs[0])
    result = FiniteHorizonLinearQuadraticRegulator(plant, context, times[0], times[-1], Q, R, options)

    # The same from the equations in the notes, with another integrator that stops at each of the times.
    rate = options.x0.derivative()

    def backward(t, y):
        S, s = y[: n * n].reshape(n, n), y[n * n : -1]
        x, u = options.x0.value(t)[:, 0], options.u0.value(t)[:, 0]
        c = f(x, u) - rate.value(t)[:, 0]
        linear = Linearize(
            plant, context, InputPortIndex(port), OutputPortSelection.kNoOutput, equilibrium_check_tolerance=1e9
        )
        A, B = linear.A(), linear.B()
        xd, ud = options.xd.value(t)[:, 0] - x, options.ud.value(t)[:, 0] - u
        q, r = -Q @ xd - N @ ud, -R @ ud - N.T @ xd
        gain = np.linalg.solve(R, (N + S @ B).T)
        push = np.linalg.solve(R, r + B.T @ s)
        return -np.concatenate(
            [
                (Q - gain.T @ R @ gain + S @ A + A.T @ S).ravel(),
                q - gain.T @ R @ push + A.T @ s + S @ c,
                [xd @ Q @ xd + ud @ R @ ud + 2 * xd @ N @ ud - push @ R @ push + 2 * s @ c],
            ]
        )

    end = options.xd.value(times[-1])[:, 0] - states[-1]
    y = np.concatenate([Qf.ravel(), -Qf @ end, [end @ Qf @ end]])
    exact = {times[-1]: y}
    for after, before in zip(times[:0:-1], times[-2::-1]):
        y = solve_ivp(backward, (after - 1e-13, before), y, "DOP853", rtol=1e-11, atol=1e-13).y[:, -1]
        exact[before] = y

    for i, t in enumerate(times[:-1:2]):
        S, s, c = result.S.value(t), result.sx.value(t)[:, 0], result.s0.value(t)[0, 0]
        y = exact[t]
        gap = [np.abs(S.ravel() - y[: n * n]).max(), np.abs(s - y[n * n : -1]).max(), abs(c - y[-1])]
        print(f"{name} at {t:.2f}: Drake and SciPy differ by", np.array(gap) / np.abs(S).max())
        for what, value in dict(t=t, S=S, s=s, c=c, K=result.K.value(t), k=result.k0.value(t)).items():
            answers[f"{name}{i}.{what}"] = value


# A swing-up that nobody could fly: the states do not follow from the inputs. And the goal is somewhere else.
times = np.array([0, 0.3, 0.5, 0.9, 1.2, 1.6, 2.0])
phase = times / times[-1]
angle = np.pi * phase**2 * (3 - 2 * phase)
speed = np.pi * 6 * phase * (1 - phase) / times[-1]
states, inputs = np.column_stack([angle, speed]), 3 * np.sin(3 * times)[:, None]
goal = (np.column_stack([angle + 0.2 * phase, 1.1 * speed]), inputs + 0.5)
Q, R, N = np.diag([3.0, 0.5]), np.array([[0.4]]), np.array([[0.2], [-0.1]])
track("swing", PendulumPlant(), times, states, inputs, goal, Q, R, N, 2 * Q)
# From no cost at all at the end, the square root of the cost does not exist.
track("swing_free", PendulumPlant(), times, states, inputs, None, Q, R, 0 * N, 0 * Q)

# The cart-pole under a wave of pushes, with a square root as the notes recommend.
context = plant.CreateDefaultContext()


def rates(t, x, u):
    plant.get_input_port(port).FixValue(context, u)
    context.SetContinuousState(x)
    return plant.EvalTimeDerivatives(context).CopyToVector()


times = np.linspace(0, 1.5, 16)
inputs = 20 * np.cos(4 * times)[:, None]
states = [np.array([0, 2.5, 0, 0.5])]
for k in range(15):
    part = lambda t, x: rates(t, x, inputs[k] + (inputs[k + 1] - inputs[k]) * (t - times[k]) / 0.1)
    states.append(solve_ivp(part, times[k : k + 2], states[-1], "DOP853", rtol=1e-12, atol=1e-12).y[:, -1])
Q = np.diag([10.0, 10, 1, 1])
track("cart", plant, times, np.array(states), inputs, None, Q, np.eye(1), np.zeros((4, 1)), Q, port, True)

# In discrete time, with everything that can change changing.
rng = np.random.default_rng(20)
n, m, steps, h = 3, 2, 8, 0.25
A, B = rng.uniform(-1, 1, (n, n)), rng.uniform(-1, 1, (n, m))
whole = positive(rng, n + m)
Q, R, N, Qf = whole[:n, :n], whole[n:, n:], whole[:n, n:], positive(rng, n)
clock = h * np.arange(steps + 1)
paths = {name: rng.uniform(-1, 1, (steps + 1, size)) for name, size in dict(x0=n, u0=m, xd=n, ud=m).items()}
options = FiniteHorizonLinearQuadraticRegulatorOptions()
for name, path in paths.items():
    setattr(options, name, PiecewisePolynomial.FirstOrderHold(clock, path.T))
    answers[f"steps.{name}"] = path
options.Qf, options.N = Qf, N
for name, value in dict(A=A, B=B, Q=Q, R=R, N=N, Qf=Qf).items():
    answers[f"steps.{name}"] = value
system = LinearSystem(A, B, np.eye(n), np.zeros((n, m)), h)
context = system.CreateDefaultContext()
system.get_input_port().FixValue(context, np.zeros(m))
result = FiniteHorizonLinearQuadraticRegulator(system, context, 0, steps * h, Q, R, options)
for k in range(steps):
    for what, value in dict(S=result.S, s=result.sx, c=result.s0, K=result.K, k=result.k0).items():
        answers[f"steps{k}.{what}"] = value.value(clock[k])

# For a limited time, and to be somewhere at its end.
A, B, Q, R = (np.array(answers[f"random0.{k}"]) for k in "ABQR")
hamilton = np.block([[A, -B @ np.linalg.solve(R, B.T)], [-Q, -A.T]])
Qf = positive(np.random.default_rng(5), 3)
start, target = np.array([1.0, -2.0, 0.5]), np.array([0.3, 0.8, -1.0])
answers["limited.Qf"], answers["limited.start"], answers["limited.target"] = Qf, start, target
for i, duration in enumerate([0.05, 0.4, 1.5]):
    moved = expm(hamilton * duration)
    F, G, P, L = moved[:3, :3], moved[:3, 3:], moved[3:, :3], moved[3:, 3:]
    # The slope of the cost is Qf x at the end.
    S = np.linalg.solve(L - Qf @ G, Qf @ F - P)
    answers[f"limited{i}.duration"] = duration
    answers[f"limited{i}.S"] = S
    answers[f"limited{i}.K"] = np.linalg.solve(R, B.T @ S)
    slope = np.linalg.solve(G, target - F @ start)
    answers[f"limited{i}.arrival"] = -np.linalg.solve(R, B.T @ slope)
    answers[f"limited{i}.cost"] = start @ slope - target @ (P @ start + L @ slope)

answers.save()
