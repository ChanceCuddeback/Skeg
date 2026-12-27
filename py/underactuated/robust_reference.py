"""Reference answers for robust, tube, stochastic, output_feedback and identify, each by another method than the Rust code."""
from decimal import Decimal, getcontext

import numpy as np
from common import Answers
from pydrake.all import (ClarabelSolver, DiagramBuilder, FirstOrderLowPassFilter, Gain, LinearQuadraticRegulator,
                         LogVectorOutput, MathematicalProgram, MultibodyPlant, Multiplexer, Parser, PiecewisePolynomial,
                         Simulator, SteadyStateKalmanFilter, TrajectorySource, Linearize)
from pydrake.examples import AcrobotPlant, AcrobotWEncoder, PendulumPlant
from scipy import linalg, optimize
from scipy.integrate import solve_ivp
from underactuated import ConfigureParser
from underactuated.quadrotor2d import Quadrotor2D

answers = Answers("robust", __file__)
rng = np.random.default_rng(7)


# ---------------------------------------------------------------- robust
def smallest_gamma(A, B, G, Q, R, discrete):
    """The best possible gain, from a linear matrix inequality (bounded real lemma, with Y = P⁻¹ and X = K Y)."""
    n, m, w = A.shape[0], B.shape[1], G.shape[1]
    prog = MathematicalProgram()
    Y, X = prog.NewSymmetricContinuousVariables(n), prog.NewContinuousVariables(m, n)
    g = prog.NewContinuousVariables(1)[0]
    C = np.vstack([linalg.sqrtm(Q).real, np.zeros((m, n))])
    D = np.vstack([np.zeros((n, m)), linalg.sqrtm(R).real])
    F, Z = A @ Y - B @ X, C @ Y - D @ X
    p = n + m
    O = np.zeros
    if discrete:
        M = np.block([[Y, O((n, w)), F.T, Z.T], [O((w, n)), g * np.eye(w), G.T, O((w, p))],
                      [F, G, Y, O((n, p))], [Z, O((p, w)), O((p, n)), np.eye(p)]])
    else:
        M = -np.block([[F + F.T, G, Z.T], [G.T, -g * np.eye(w), O((w, p))], [Z, O((p, w)), -np.eye(p)]])
    prog.AddPositiveSemidefiniteConstraint(M)
    prog.AddPositiveSemidefiniteConstraint(Y)
    prog.AddLinearCost(g)
    result = ClarabelSolver().Solve(prog)
    assert result.is_success()
    return np.sqrt(result.GetSolution(g))


def norm(A, G, C, discrete):
    """The largest singular value over all frequencies: a grid, then a search around its best points."""
    def gain(w):
        s = np.exp(1j * w) if discrete else 1j * w
        return np.linalg.svd(C @ np.linalg.solve(s * np.eye(len(A)) - A, G), compute_uv=False)[0]
    grid = np.linspace(0, np.pi, 4001) if discrete else np.concatenate([[0], np.logspace(-4, 4, 8001)])
    values = np.array([gain(w) for w in grid])
    k = values.argmax()
    span = (grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)])
    best = optimize.minimize_scalar(lambda w: -gain(w), bounds=span, method="bounded", options=dict(xatol=1e-12))
    return max(values[k], -best.fun)


def outputs(Q, R, K):
    return np.vstack([linalg.sqrtm(Q).real, linalg.sqrtm(R).real @ K])


def robust_case(name, A, B, G, Q, R, discrete):
    for key, value in dict(a=A, b=B, g=G, q=Q, r=R).items():
        answers[f"{name}.{key}"] = value
    best = smallest_gamma(A, B, G, Q, R, discrete)
    gamma = 1.2 * best
    if discrete:
        # Play the game for many steps.
        S = Q
        for _ in range(3000):
            H = np.block([[R + B.T @ S @ B, B.T @ S @ G], [G.T @ S @ B, G.T @ S @ G - gamma**2 * np.eye(G.shape[1])]])
            both = np.hstack([B, G]).T @ S @ A
            S = Q + A.T @ S @ A - both.T @ np.linalg.solve(H, both)
            S = (S + S.T) / 2  # or rounding grows with the unstable part of A
        K = np.linalg.solve(H, both)[:B.shape[1]]
        lqr = linalg.solve_discrete_are(A, B, Q, R)
        L = np.linalg.solve(R + B.T @ lqr @ B, B.T @ lqr @ A)
        X = linalg.solve_discrete_lyapunov(A - B @ L, G @ G.T)
    else:
        S = linalg.solve_continuous_are(A, np.hstack([B, G]), Q, linalg.block_diag(R, -gamma**2 * np.eye(G.shape[1])))
        K = np.linalg.solve(R, B.T @ S)
        L, _ = LinearQuadraticRegulator(A, B, Q, R)
        X = linalg.solve_continuous_lyapunov(A - B @ L, -G @ G.T)
    answers[f"{name}.best"] = best
    answers[f"{name}.value"], answers[f"{name}.gain"], answers[f"{name}.lqr"] = S, K, L
    answers[f"{name}.norm"] = norm(A - B @ K, G, outputs(Q, R, K), discrete)
    answers[f"{name}.lqr_norm"] = norm(A - B @ L, G, outputs(Q, R, L), discrete)
    answers[f"{name}.lqr_average"] = np.trace((Q + L.T @ R @ L) @ X)


acrobot = AcrobotPlant()
context = acrobot.CreateDefaultContext()
acrobot.get_input_port(0).FixValue(context, [0.0])
context.SetContinuousState([np.pi, 0, 0, 0])
line = Linearize(acrobot, context)
robust_case("flow", line.A(), line.B(), np.array([[0, 0], [0, 0], [1, 0.2], [0, 0.7]]), np.diag([10.0, 10, 1, 1]), np.eye(1), False)
robust_case("step", np.array([[1, 0.1, 0], [0.2, 1.05, 0.1], [0, -0.1, 0.9]]), np.array([[0, 0.05], [0.1, 0], [0, 0.2]]),
            np.array([[0.1, 0], [0, 0.05], [0.02, 0.1]]), np.diag([1.0, 2, 0.5]), np.array([[0.5, 0.1], [0.1, 0.3]]), True)


def risk_sensitive():
    """Finds the gain by descent on the risk-sensitive cost of a fixed gain, without a Riccati equation for the game."""
    A, B, G = (answers[f"step.{k}"] for k in "abg")
    Q, R, L = answers["step.q"], answers["step.r"], answers["step.lqr"]
    theta = 0.2 / answers["step.best"]**2

    def cost(k, t):
        K = k.reshape(L.shape)
        F, S = A - B @ K, 0 * Q
        if np.abs(np.linalg.eigvals(F)).max() >= 1:
            return 1e6
        for _ in range(400):
            M = np.eye(G.shape[1]) - t * G.T @ S @ G
            if np.linalg.eigvalsh(M)[0] <= 0:
                return 1e6
            S = Q + K.T @ R @ K + F.T @ (S + t * S @ G @ np.linalg.solve(M, G.T @ S)) @ F
        return -np.linalg.slogdet(np.eye(G.shape[1]) - t * G.T @ S @ G)[1] / t

    for name, t in dict(averse=theta, seeking=-theta).items():
        best = optimize.minimize(cost, L.ravel(), args=(t,), method="BFGS", options=dict(gtol=1e-9, eps=1e-7))
        best = optimize.minimize(cost, best.x, args=(t,), method="Nelder-Mead",
                                 options=dict(xatol=1e-9, fatol=1e-15, maxiter=4000))
        answers[f"risk.{name}.theta"], answers[f"risk.{name}.gain"], answers[f"risk.{name}.cost"] = t, best.x, best.fun


risk_sensitive()


def quadrotor_in_wind():
    """The second half of the notebook of the same name."""
    builder = DiagramBuilder()
    plant = builder.AddSystem(Quadrotor2D())
    builder.ExportInput(plant.GetInputPort("u"), "u")
    gain = builder.AddSystem(Gain(2, 2))
    gusts = builder.AddSystem(FirstOrderLowPassFilter(time_constant=2, size=2))
    builder.Connect(gain.get_output_port(0), gusts.get_input_port(0))
    builder.Connect(gusts.get_output_port(0), plant.GetInputPort("w"))
    builder.ExportInput(gain.get_input_port(0), "w")
    mux = builder.AddSystem(Multiplexer([6, 2]))
    builder.Connect(plant.get_output_port(), mux.get_input_port(0))
    builder.Connect(gusts.get_output_port(0), mux.get_input_port(1))
    builder.ExportOutput(mux.get_output_port(), "x")
    system = builder.Build()
    context = system.CreateDefaultContext()
    context.SetContinuousState(np.zeros(8))
    system.GetInputPort("u").FixValue(context, plant.mass * plant.gravity / 2 * np.ones(2))
    system.GetInputPort("w").FixValue(context, [0, 0])
    R = np.array([[0.1, 0.05], [0.05, 0.1]])
    # The wind costs nothing here. In the notebook it does, which changes no gain.
    Q = np.diag([10, 10, 10, 1, 1, plant.length / 2 / np.pi, 0, 0])
    control = LinearQuadraticRegulator(system, context, Q, R)
    answers["wind.gain"] = -control.D()
    line = Linearize(system, context, system.GetInputPort("u").get_index(), system.GetOutputPort("x").get_index())
    calm, _ = LinearQuadraticRegulator(line.A()[:6, :6], line.B()[:6], Q[:6, :6], R)
    G = np.zeros((8, 2))
    G[6:] = np.eye(2)  # gain / time constant
    for name, K in dict(calm=np.hstack([calm, np.zeros((2, 2))]), aware=-control.D()).items():
        X = linalg.solve_continuous_lyapunov(line.A() - line.B() @ K, -G @ G.T)
        answers[f"wind.{name}"] = np.trace((Q + K.T @ R @ K) @ X)


quadrotor_in_wind()


# ---------------------------------------------------------------- tube
def tube():
    """The example of Mayne, Seron and Raković (2005)."""
    A, B = np.array([[1.0, 1], [0, 1]]), np.array([[0.5], [1]])
    Q, R, N, excess, half = np.eye(2), np.array([[0.01]]), 9, 0.01, 0.1
    S = linalg.solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
    F = A - B @ K
    powers = [np.eye(2)]
    # For a box, how far it reaches along d is half · |d|₁.
    while (share := np.abs(np.linalg.matrix_power(F, len(powers))).sum(axis=1).max()) > excess / (1 + excess):
        powers.append(F @ powers[-1])
    scale = 1 / (1 - share)
    reach = lambda d: scale * sum(half * np.abs(p.T @ d).sum() for p in powers)
    smallest = lambda d: sum(half * np.abs(np.linalg.matrix_power(F, i).T @ d).sum() for i in range(200))
    angles = np.linspace(0, np.pi, 12, endpoint=False)
    around = np.array([np.cos(angles), np.sin(angles)]).T
    answers["tube.terms"] = len(powers)
    answers["tube.directions"] = around
    answers["tube.reach"] = [reach(d) for d in around]
    answers["tube.smallest"] = [smallest(d) for d in around]
    limits = [(np.array(n, float), o) for n, o in [((1, 0), 10), ((0, 1), 2), ((-1, 0), 10), ((0, -1), 10)]]
    push = 1 - reach(K[0])

    def plan(x):
        prog = MathematicalProgram()
        z, v = prog.NewContinuousVariables(2, N + 1), prog.NewContinuousVariables(1, N)
        w = prog.NewContinuousVariables(2, len(powers))
        prog.AddBoundingBoxConstraint(-half, half, w)
        prog.AddLinearEqualityConstraint(z[:, 0] + scale * sum(p @ w[:, i] for i, p in enumerate(powers)), x)
        for k in range(N):
            prog.AddLinearEqualityConstraint(A @ z[:, k] + B @ v[:, k] - z[:, k + 1], np.zeros(2))
            prog.AddQuadraticCost(z[:, k] @ Q @ z[:, k] + v[:, k] @ R @ v[:, k])
            prog.AddBoundingBoxConstraint(-push, push, v[:, k])
            for n, o in limits:
                prog.AddLinearConstraint(n @ z[:, k] <= o - reach(n))
        prog.AddQuadraticCost(z[:, N] @ S @ z[:, N])
        # Instead of a set to end in: all limits for 40 more steps with v = −K z.
        after = np.eye(2)
        for _ in range(40):
            for n, o in limits:
                prog.AddLinearConstraint(n @ after @ z[:, N] <= o - reach(n))
            prog.AddLinearConstraint((K @ after).reshape(1, 2), [-push], [push], z[:, N])
            after = F @ after
        result = ClarabelSolver().Solve(prog)
        if not result.is_success():
            return None
        z, v = result.GetSolution(z), result.GetSolution(v)
        return np.concatenate([[result.get_optimal_cost()], v[:, 0] - K @ (x - z[:, 0]), z[:, 0], v.ravel()])

    starts = np.array([[-5, -2], [-9.9, -0.2], [3, 1.9], [0.05, -0.05], [-3, 1.5], [4, -2], [-8, 1.98], [-9.95, 0.3]])
    starts = np.array([x for x in starts if plan(x) is not None])
    assert len(starts) >= 6, starts
    answers["tube.starts"] = starts
    answers["tube.plans"] = [plan(x) for x in starts]
    grid = np.array([(a, b) for a in np.linspace(-10, 10, 9) for b in np.linspace(-4, 2.2, 7)])
    answers["tube.grid"], answers["tube.possible"] = grid, [plan(x) is not None for x in grid]


tube()


# ---------------------------------------------------------------- stochastic
def gauss(low, high, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return low + (high - low) * (x + 1) / 2, w * (high - low) / 2


def kernel(f, s, low, high, n):
    """The master equation on Gauss-Legendre points, which converges faster than any power of n (Nyström)."""
    x, w = gauss(low, high, n)
    return x, w, np.exp(-0.5 * ((x[:, None] - f(x)[None]) / s)**2) / (s * np.sqrt(2 * np.pi))


def noisy_cubics():
    h = 0.1
    # The bistable system with σ = 1, as in the notes.
    x, w, k = kernel(lambda x: x + h * (x - x**3), h * 1.0, -2.2, 2.2, 400)
    values, vectors = np.linalg.eig(k * w)
    order = np.argsort(-values.real)
    p = vectors[:, order[0]].real
    p /= p @ w
    at = np.linspace(-1.6, 1.6, 9)
    answers["bistable.at"] = at
    f = x + h * (x - x**3)
    answers["bistable.density"] = [np.exp(-0.5 * ((a - f) / h)**2) @ (p * w) / (h * np.sqrt(2 * np.pi)) for a in at]
    answers["bistable.second"] = 1 - values[order[1]].real
    # Steps from −1 until it is past 0.
    x, w, k = kernel(lambda x: x + h * (x - x**3), h * 1.0, -2.2, 0.0, 400)
    m = np.linalg.solve(np.eye(400) - (k * w[:, None]).T, np.ones(400))
    start = -1.0
    f = start + h * (start - start**3)
    answers["bistable.passage"] = 1 + (np.exp(-0.5 * ((x - f) / h)**2) / (h * np.sqrt(2 * np.pi)) * w) @ m
    # The other way around: a valley between two edges, and lost past ±1.5.
    rates = []
    for sigma in (1.5, 1.0, 0.75):
        x, w, k = kernel(lambda x: x + h * (x**3 - x), h * sigma, -1.5, 1.5, 400)
        rates.append(1 - np.linalg.eigvals(k * w).real.max())
    answers["valley.sigma"], answers["valley.rates"] = (1.5, 1.0, 0.75), rates


def rare_failures(sigma=0.3, n=170, h=0.1):
    """The rate for so little noise that doubles cannot tell it from 0, with 50 digits. By symmetry, half of the valley is enough."""
    getcontext().prec = 50
    D = Decimal
    points = []
    for guess in np.polynomial.legendre.leggauss(n)[0]:
        x = D(guess)
        for _ in range(3):
            a, b = D(1), x
            for k in range(2, n + 1):
                a, b = b, ((2 * k - 1) * x * b - (k - 1) * a) / k
            slope = n * (x * b - a) / (x * x - 1)
            x -= b / slope
        points.append((D("0.75") * (x + 1), D("1.5") / ((1 - x * x) * slope**2)))
    h = D(str(h))
    s = h * D(str(sigma))
    scale = 1 / (s * (2 * D("3.14159265358979323846264338327950288419716939937510582")).sqrt())
    f = [x + h * (x**3 - x) for x, _ in points]
    normal = lambda d: scale * (-(d / s)**2 / 2).exp()
    M = np.array([[D(i == j) - w * (normal(y - f[i]) + normal(y + f[i])) for j, (y, w) in enumerate(points)] for i in range(n)])
    # Gauss, for a right-hand side of ones. The mean time from the middle is 1 / rate, up to a share that is as small as the rate.
    m = np.array([D(1)] * n)
    for k in range(n):
        for i in range(k + 1, n):
            factor = M[i, k] / M[k, k]
            M[i, k:] -= factor * M[k, k:]
            m[i] -= factor * m[k]
    for k in reversed(range(n)):
        m[k] = (m[k] - M[k, k + 1:] @ m[k + 1:]) / M[k, k]
    return float(1 / max(m))


noisy_cubics()
answers["valley.rare"] = rare_failures()


# ---------------------------------------------------------------- output_feedback
def encoders():
    """The notebook acrobot_w_encoders, with small steps."""
    builder = DiagramBuilder()
    plant = builder.AddSystem(AcrobotWEncoder(True))
    model = AcrobotWEncoder()
    context = model.CreateDefaultContext()
    context.SetContinuousState([np.pi, 0, 0, 0])
    model.GetInputPort("elbow_torque").FixValue(context, 0.0)
    observer = builder.AddSystem(SteadyStateKalmanFilter(model, context, np.eye(4), 0.1 * np.eye(2)))
    acrobot = plant.acrobot_plant()
    at = acrobot.CreateDefaultContext()
    acrobot.GetInputPort("elbow_torque").FixValue(at, 0.0)
    at.SetContinuousState([np.pi, 0, 0, 0])
    control = builder.AddSystem(LinearQuadraticRegulator(acrobot, at, np.diag([10.0, 10, 1, 1]), [1]))
    builder.Connect(plant.get_output_port(0), observer.get_input_port(0))
    builder.Connect(observer.get_output_port(0), control.get_input_port())
    builder.Connect(control.get_output_port(), plant.get_input_port(0))
    builder.Connect(control.get_output_port(), observer.get_input_port(1))
    diagram = builder.Build()
    simulator = Simulator(diagram)
    context = simulator.get_mutable_context()
    plant.GetMyMutableContextFromRoot(context).SetContinuousState([np.pi + 0.1, -0.1, 0, 0])
    observer.GetMyMutableContextFromRoot(context).SetContinuousState([np.pi, 0, 0, 0])
    simulator.get_mutable_integrator().set_maximum_step_size(1e-3)
    simulator.get_mutable_integrator().set_fixed_step_mode(True)
    states = []
    for t in (0.2, 0.5, 1.0, 2.0, 5.0):
        simulator.AdvanceTo(t)
        states.append(np.concatenate([plant.GetMyContextFromRoot(context).get_continuous_state_vector().CopyToVector(),
                                      observer.GetMyContextFromRoot(context).get_continuous_state_vector().CopyToVector()]))
    answers["encoders.gain"], answers["encoders.observer"] = -control.D(), observer.L()
    answers["encoders.states"] = states


encoders()


def static_feedback():
    """The example of the notes: x' = A x + B u, y = C x, u = −k y."""
    A, B = np.array([[0.0, 0, 2], [1, 0, 0], [0, 1, 0]]), np.array([[1.0], [0], [0]])
    C = np.array([[1.0, 1, 3]])
    # s³ + k s² + k s + 3k − 2 is stable if 3k > 2 and k² > 3k − 2: k in (2/3, 1) or k > 2.
    answers["static.edges"] = [2 / 3, 1, 2]

    def cost(k):
        F = A - B @ C * k
        return np.trace(linalg.solve_continuous_lyapunov(F.T, -(np.eye(3) + k * k * C.T @ C)))
    best = [optimize.minimize_scalar(cost, bounds=b, method="bounded", options=dict(xatol=1e-12)) for b in [(0.67, 0.999), (2.001, 20)]]
    answers["static.gains"], answers["static.costs"] = [b.x for b in best], [b.fun for b in best]


static_feedback()


def trembling():
    """A cart whose motor trembles in proportion to its force: the exact expected cost of any gains, minimized by descent."""
    dt, H, share = 0.25, 8, 1.5
    A, B = np.array([[1, dt], [0, 1]]), np.array([[dt * dt / 2], [dt]])
    Q, R, end = np.eye(2) * dt, 0.1 * dt, 10 * np.eye(2)
    e = np.array([[0.0], [1.0]])

    def cost(p):
        u, K = p[:H], p[H:].reshape(H, 1, 2)
        x, X, J = np.array([1.0, 0.0]), np.diag([0.01, 0.04]), 0.0
        for k in range(H):
            square = u[k]**2 + (K[k] @ X @ K[k].T)[0, 0]
            J += x @ Q @ x + np.trace(Q @ X) + R * square
            F = A - B @ K[k]
            x, X = A @ x + B[:, 0] * u[k], F @ X @ F.T + share**2 * dt * square * e @ e.T
        return J + x @ end @ x + np.trace(end @ X)

    p = np.zeros(3 * H)
    for _ in range(4):
        p = optimize.minimize(cost, p, method="BFGS", jac="3-point", options=dict(gtol=1e-10, maxiter=2000)).x
    answers["tremble.cost"], answers["tremble.inputs"], answers["tremble.gains"] = cost(p), p[:H], p[H:]
    answers["tremble.calm"] = cost(np.zeros(3 * H))


trembling()


# ---------------------------------------------------------------- identify
def recording(plant, port, n, start, u, dt):
    """Drake's motion under a force that is constant between samples."""
    builder = DiagramBuilder()
    builder.AddSystem(plant)
    times = dt * np.arange(len(u) + 1)
    source = builder.AddSystem(TrajectorySource(PiecewisePolynomial.ZeroOrderHold(times, np.append(u, u[-1])[None])))
    builder.Connect(source.get_output_port(), port)
    diagram = builder.Build()
    simulator = Simulator(diagram)
    simulator.get_mutable_integrator().set_target_accuracy(1e-11)
    simulator.get_mutable_integrator().set_maximum_step_size(dt / 4)
    context = simulator.get_mutable_context()
    context.SetContinuousState(start)
    states = [start]
    for t in times[1:-1]:
        simulator.AdvanceTo(t)
        states.append(context.get_continuous_state_vector().CopyToVector())
    return np.round(np.array(states), 10)


def recordings():
    dt, count = 0.02, 150
    t = dt * np.arange(count)
    for i in range(3):
        u = np.round(40 * np.sin((2 * i + 3) * t) + 25 * np.sin(7.3 * t + i), 3)
        cart = MultibodyPlant(0.0)
        parser = Parser(cart)
        ConfigureParser(parser)
        parser.AddModelsFromUrl("package://underactuated/models/cartpole.urdf")
        cart.Finalize()
        answers[f"cart{i}.u"] = u
        answers[f"cart{i}.x"] = recording(cart, cart.get_actuation_input_port(), 4, np.array([0, 0.5 + i, 0, 0.0]), u, dt)
        u = np.round(3 * np.sin((2 * i + 3) * t) + 2 * np.sin(7.3 * t + i), 3)
        pendulum = PendulumPlant()
        answers[f"pendulum{i}.u"] = u
        answers[f"pendulum{i}.x"] = recording(pendulum, pendulum.get_input_port(), 2, np.array([0.5 + i, 0.0]), u, dt)
    arm = AcrobotPlant()
    answers["arm.u"] = u
    answers["arm.x"] = recording(arm, arm.get_input_port(0), 4, np.array([1.5, 0.5, 0, 0.0]), u, dt)


recordings()


def adaptive():
    """Slotine and Li's controller on an arm with two motors, from their equations with M, C and g, in continuous time."""
    m1, m2, l1, c1, c2, i1, i2, b, g = 1, 1, 1, 0.5, 1, 0.083, 0.33, 0.1, 9.81
    truth = np.array([i1 + m1 * c1**2 + m2 * l1**2, i2 + m2 * c2**2, m2 * l1 * c2, g * (m1 * c1 + m2 * l1), g * m2 * c2, b, b])

    def parts(q, v, p):
        c, s = np.cos(q[1]), np.sin(q[1])
        M = np.array([[p[0] + p[1] + 2 * p[2] * c, p[1] + p[2] * c], [p[1] + p[2] * c, p[1]]])
        C = -p[2] * s * np.array([[v[1], v[0] + v[1]], [-v[0], 0]])
        return M, C, np.array([p[3] * np.sin(q[0]) + p[4] * np.sin(q.sum()), p[4] * np.sin(q.sum())])

    def rates(t, x):
        q, v, p = x[:2], x[2:4], x[4:]
        w = np.array([np.sin(1.3 * t), 0.7 * np.sin(2.1 * t)])
        wv = np.array([1.3 * np.cos(1.3 * t), 0.7 * 2.1 * np.cos(2.1 * t)])
        wa = np.array([-1.69 * np.sin(1.3 * t), -0.7 * 2.1**2 * np.sin(2.1 * t)])
        r, ra = wv + 4 * (w - q), wa + 4 * (wv - v)
        s = v - r

        def force(p):
            M, C, gravity = parts(q, v, p)
            return M @ ra + C @ r + gravity + p[5:] * r
        u = force(p) - 5 * s
        M, C, gravity = parts(q, v, truth)
        a = np.linalg.solve(M, u - C @ v - gravity - truth[5:] * v)
        # The columns of Y, one parameter at a time.
        Y = np.array([force(e) for e in np.eye(7)]).T
        return np.concatenate([v, a, -3 * Y.T @ s])

    start = np.concatenate([[0.3, -0.2, 0, 0], 0.3 * truth])
    times = [0.5, 1, 2, 5]
    run = solve_ivp(rates, (0, 5), start, t_eval=times, rtol=1e-11, atol=1e-12, method="DOP853")
    answers["adaptive.times"], answers["adaptive.states"] = times, run.y.T


adaptive()


def rehearsal():
    """One lesson, from the least-squares problem over the whole motion at once."""
    H, dt = 12, 0.1
    f = lambda x, u: np.array([x[1], (u - 0.1 * x[1] - 4.905 * np.sin(x[0])) / 0.25])

    def step(x, u):
        k1 = f(x, u)
        k2 = f(x + dt / 2 * k1, u)
        k3 = f(x + dt / 2 * k2, u)
        return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + f(x + dt * k3, u))
    x = rng.normal(size=(H + 1, 2)).round(3)
    wanted = rng.normal(size=(H + 1, 2)).round(3)
    wanted[0] = x[0]
    u = rng.normal(size=H).round(3)
    # Slopes with imaginary steps, which are exact.
    A = [np.array([step(x[k] + 1e-30j * e, u[k]).imag / 1e-30 for e in np.eye(2)]).T for k in range(H)]
    B = [step(x[k] + 0j, u[k] + 1e-30j).imag / 1e-30 for k in range(H)]
    lifted = np.zeros((2 * H, H))
    for j in range(H):
        column = B[j]
        for k in range(j, H):
            lifted[2 * k:2 * k + 2, j] = column
            if k + 1 < H:
                column = A[k + 1] @ column
    q, r = np.diag([3.0, 0.5]), 0.2
    root = np.kron(np.eye(H), np.sqrt(q))
    left = np.vstack([root @ lifted, np.sqrt(r) * np.eye(H)])
    right = np.concatenate([root @ (wanted - x)[1:].ravel(), np.zeros(H)])
    answers["rehearsal.states"], answers["rehearsal.wanted"], answers["rehearsal.inputs"] = x, wanted, u
    answers["rehearsal.next"] = u + np.linalg.lstsq(left, right, rcond=None)[0]


rehearsal()
answers.save()
