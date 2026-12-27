"""Policy search: exact gradients of the LQR cost, optimal gains, gradients through a simulated pendulum,
the best plans that SamplingMpc should come close to, and the gain that Tuner should find.

Writes three files: policy_search.txt for skeg-lab-optimal, and sampling.txt and tune.txt for skeg.
"""
import numpy as np
import scipy.linalg as sl
import scipy.optimize as so
from common import Answers
from pydrake.all import (
    AutoDiffXd,
    ClarabelSolver,
    DiscreteTimeLinearQuadraticRegulator,
    InitializeAutoDiff,
    IpoptSolver,
    LinearQuadraticRegulator,
    MathematicalProgram,
    RealContinuousLyapunovEquation,
    RealDiscreteLyapunovEquation,
    SolverOptions,
)
from pydrake.examples import PendulumPlant
from pydrake.math import cos, sin

STEP = 1e-30


def complex_step(f, k):
    """The gradient of a real function, exact to the last digits. No formula for the gradient goes in."""
    gradient = np.zeros(k.shape)
    for i in np.ndindex(k.shape):
        moved = k.astype(complex)
        moved[i] += 1j * STEP
        gradient[i] = f(moved).imag / STEP
    return gradient


# ---------------------------------------------------------------------- LQR as a function of the gain


def energy(kind, closed, omega):
    """X of the closed loop from a linear system of equations, which also works for complex numbers."""
    n = len(closed)
    eye = np.eye(n)
    if kind == "continuous":
        matrix = np.kron(closed, eye) + np.kron(eye, closed)
        return np.linalg.solve(matrix, -omega.reshape(-1)).reshape(n, n)
    matrix = np.eye(n * n) - np.kron(closed, closed)
    return np.linalg.solve(matrix, omega.reshape(-1)).reshape(n, n)


def lqr_cost(kind, a, b, q, r, omega, k):
    # `.T` does not conjugate, as the complex step needs.
    return np.trace((q + k.T @ r @ k) @ energy(kind, a - b @ k, omega))


def is_stable(kind, a):
    poles = np.linalg.eigvals(a)
    return np.all(poles.real < 0) if kind == "continuous" else np.all(abs(poles) < 1)


def lqr(answers):
    rng = np.random.default_rng(3)
    for kind in ["continuous", "discrete"]:
        for case, (n, m) in enumerate([(2, 1), (3, 2), (4, 2)]):
            name = f"{kind}{case}"
            a = rng.normal(size=(n, n))
            if kind == "discrete":
                a *= 1.2 / max(abs(np.linalg.eigvals(a)))
            b = rng.normal(size=(n, m))
            root = rng.normal(size=(n, n))
            q = root @ root.T / n + 0.1 * np.eye(n)
            r = np.diag(rng.uniform(0.5, 2, m))
            root = rng.normal(size=(n, n))
            omega = root @ root.T / n + 0.1 * np.eye(n)
            if kind == "continuous":
                best, s = LinearQuadraticRegulator(a, b, q, r)
            else:
                best, s = DiscreteTimeLinearQuadraticRegulator(a, b, q, r)
            # A gain that works, but far from as well as the best one.
            while True:
                k = best + rng.normal(size=(m, n)) * 0.5
                if is_stable(kind, a - b @ k) and lqr_cost(kind, a, b, q, r, omega, k) > 1.2 * np.trace(s @ omega):
                    break
            closed = a - b @ k
            right = q + k.T @ r @ k
            if kind == "continuous":
                p, p2 = sl.solve_continuous_lyapunov(closed.T, -right), RealContinuousLyapunovEquation(closed, right)
                x = sl.solve_continuous_lyapunov(closed, -omega)
            else:
                p, p2 = sl.solve_discrete_lyapunov(closed.T, right), RealDiscreteLyapunovEquation(closed, right)
                x = sl.solve_discrete_lyapunov(closed, omega)
            cost = lqr_cost(kind, a, b, q, r, omega, k)
            assert np.allclose(p, p2, rtol=1e-8) and np.isclose(np.trace(p @ omega), cost, rtol=1e-9)
            gradient = complex_step(lambda k: lqr_cost(kind, a, b, q, r, omega, k), k)
            for what, value in dict(a=a, b=b, q=q, r=r, omega=omega, k=k, p=p, x=x, cost=cost,
                                    gradient=gradient, best=best, best_cost=np.trace(s @ omega)).items():
                answers[f"{name}.{what}"] = value
            # Policy iteration with SciPy: Kleinman (1968) and Hewer (1971).
            for i in range(1, 7):
                closed, right = a - b @ k, q + k.T @ r @ k
                if kind == "continuous":
                    p = sl.solve_continuous_lyapunov(closed.T, -right)
                    k = np.linalg.solve(r, b.T @ p)
                else:
                    p = sl.solve_discrete_lyapunov(closed.T, right)
                    k = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
                answers[f"{name}.iterate{i}"] = k


def stabilizing_set(answers):
    """The example of the notes: two gains that work, and their average that does not."""
    k1 = np.array([[1, 0, -10], [-1, 1, 0], [0, 0, 1.0]])
    k2 = np.array([[1, -10, 0], [0, 1, 0], [-1, 0, 1.0]])
    answers["nonconvex.radii"] = [max(abs(np.linalg.eigvals(np.eye(3) - k))) for k in [k1, k2, (k1 + k2) / 2]]


# ---------------------------------------------------------------------- Gradients through a simulation

DT = 0.05
WEIGHTS = np.array([0.71027108, 2.61142863, 0.6379523, -0.23501137, 0.64446781, -1.45158088,
                    0.37477416, 1.05945338, -0.04337835])  # of the notebook policy_search.ipynb


def features(x):
    s, c, w = np.sin(x[0]), np.cos(x[0]), x[1]
    return np.array([1, s, c, w, s**2, s * c, w * s, w * c, w**2])


def pendulum_rollout(weights, start, steps):
    """Drake's pendulum with Drake's automatic derivatives. RK4 with a command that is held for each step."""
    plant = PendulumPlant().ToAutoDiffXd()
    context = plant.CreateDefaultContext()

    def rates(x, u):
        plant.get_input_port(0).FixValue(context, u)
        context.SetContinuousState(x)
        return plant.EvalTimeDerivatives(context).CopyToVector()

    alpha = InitializeAutoDiff(weights).reshape(-1)
    x = np.array([AutoDiffXd(v) for v in start])
    cost = AutoDiffXd(0.0)
    for _ in range(steps):
        u = features(x) @ alpha
        cost += DT * (20 * (1 + np.cos(x[0])) + x[1] ** 2 + u**2)
        k1 = rates(x, [u])
        k2 = rates(x + DT / 2 * k1, [u])
        k3 = rates(x + DT / 2 * k2, [u])
        k4 = rates(x + DT * k3, [u])
        x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    cost += 50 * (1 + np.cos(x[0])) + 3 * x[1] ** 2
    return cost.value(), cost.derivatives()


def trajectories(answers):
    answers["pendulum.weights"] = WEIGHTS
    starts = np.random.default_rng(123).standard_normal((2, 4)).T
    for i, start in enumerate(starts):
        cost, gradient = pendulum_rollout(WEIGHTS, start, 50)
        answers[f"pendulum{i}.start"] = start
        answers[f"pendulum{i}.cost"] = cost
        answers[f"pendulum{i}.gradient"] = gradient


def noisy_actions(answers):
    """The expected cost of a double integrator with u = -K x + noise, from its covariance."""
    dt, steps, sigma = 0.2, 10, 0.5
    a, b = np.array([[1, dt], [0, 1]]), np.array([[dt * dt / 2], [dt]])
    q, r, end = np.diag([1, 0.1]), np.array([[0.1]]), np.diag([2.0, 1.0])
    k, start = np.array([[0.6, 0.9]]), np.array([1.0, -0.5])

    def cost(k):
        moment = np.outer(start, start).astype(k.dtype)
        total = 0
        for _ in range(steps):
            total = total + dt * (np.trace((q + k.T @ r @ k) @ moment) + sigma**2 * r[0, 0])
            closed = a - b @ k
            moment = closed @ moment @ closed.T + sigma**2 * b @ b.T
        return total + np.trace(end @ moment)

    answers["actions.gain"] = k
    answers["actions.start"] = start
    answers["actions.cost"] = cost(k)
    answers["actions.gradient"] = complex_step(cost, k)


# ---------------------------------------------------------------------- Plans for SamplingMpc


def linear_plan(answers):
    """A cart on a rail: the best 15 inputs within limits, and one exact step of the weighted average."""
    dt, steps, limit = 0.1, 15, 1.5
    a, b = np.array([[1, dt], [0, 1]]), np.array([dt * dt / 2, dt])
    q, r, end = np.diag([1, 0.1]), 0.05, np.diag([10.0, 10.0])
    start = np.array([1.0, 0.5])
    # x[k] = free[k] + push[k] @ u
    free, push = [start], [np.zeros((2, steps))]
    for k in range(steps):
        free.append(a @ free[-1])
        push.append(a @ push[-1])
        push[-1][:, k] += b
    weights = [q] * steps + [end]
    hessian = 2 * (sum(p.T @ w @ p for p, w in zip(push, weights)) + r * np.eye(steps))
    slope = 2 * sum(p.T @ w @ f for p, w, f in zip(push, weights, free))
    rest = sum(f @ w @ f for f, w in zip(free, weights))
    program = MathematicalProgram()
    u = program.NewContinuousVariables(steps)
    program.AddQuadraticCost(hessian, slope, u, is_convex=True)
    program.AddBoundingBoxConstraint(-limit, limit, u)
    options = SolverOptions()
    for tolerance in ["tol_gap_abs", "tol_gap_rel", "tol_feas"]:
        options.SetOption(ClarabelSolver.id(), tolerance, 1e-12)
    result = ClarabelSolver().Solve(program, None, options)
    assert result.is_success()
    best = result.GetSolution(u)
    assert np.sum(abs(best) > limit - 1e-6) >= 2, "the limits should matter"
    answers["linear.start"] = start
    answers["linear.best"] = best
    answers["linear.best_cost"] = 0.5 * best @ hessian @ best + slope @ best + rest
    answers["linear.zeros_cost"] = rest

    # Without limits. For a quadratic cost J, normal noise with the covariance C and infinitely many samples,
    # the average with the weights exp(-J / T) is the point with the lowest J(u) + T/2 u' C^-1 u: multiply
    # the two exponentials and complete the square.
    temperature, spread, keep = 20.0, 0.4, np.exp(-1 / 3)
    covariance = spread**2 * keep ** abs(np.subtract.outer(np.arange(steps), np.arange(steps)))
    answers["linear.average"] = np.linalg.solve(hessian + temperature * np.linalg.inv(covariance), -slope)


def swing_up(answers):
    """The best plan for a pendulum with a weak motor, with the same RK4 steps as in the Rust test. IPOPT from
    many random starts, because there are several good ways up."""
    dt, steps, limit = 0.1, 25, 3.0
    plant = PendulumPlant()
    p = plant.CreateDefaultContext().get_numeric_parameter(0)
    inertia = p.mass() * p.length() ** 2
    weight = p.mass() * p.gravity() * p.length()

    def rates(x, u):
        return np.array([x[1], (u - p.damping() * x[1] - weight * sin(x[0])) / inertia])

    def following(x, u):
        k1 = rates(x, u)
        k2 = rates(x + dt / 2 * k1, u)
        k3 = rates(x + dt / 2 * k2, u)
        k4 = rates(x + dt * k3, u)
        return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    program = MathematicalProgram()
    x = program.NewContinuousVariables(2, steps + 1)
    u = program.NewContinuousVariables(steps)
    program.AddBoundingBoxConstraint(-limit, limit, u)
    program.AddBoundingBoxConstraint(np.zeros(2), np.zeros(2), x[:, 0])

    def defect(v):
        return v[3:5] - following(v[0:2], v[2])

    for k in range(steps):
        program.AddConstraint(defect, np.zeros(2), np.zeros(2),
                              np.concatenate([x[:, k], [u[k]], x[:, k + 1]]))
        program.AddCost(dt * (2 * (1 + cos(x[0, k])) + 0.05 * x[1, k] ** 2 + 0.05 * u[k] ** 2))
    program.AddCost(20 * (1 + cos(x[0, steps])) + x[1, steps] ** 2)
    options = SolverOptions()
    options.SetOption(IpoptSolver.id(), "tol", 1e-10)
    options.SetOption(IpoptSolver.id(), "max_iter", 500)
    rng = np.random.default_rng(0)
    found = []
    for _ in range(30):
        guess = limit * np.repeat(rng.uniform(-1, 1, 5), 5)
        states = [np.zeros(2)]
        for k in range(steps):
            states.append(following(states[-1], guess[k]))
        program.SetInitialGuess(u, guess)
        program.SetInitialGuess(x, np.array(states).T)
        result = IpoptSolver().Solve(program, program.initial_guess(), options)
        if result.is_success():
            plan = result.GetSolution(u)
            # Its mirror image is just as good.
            found.append((result.get_optimal_cost(), tuple(plan * np.sign(plan[0]))))
    found.sort()
    costs = np.array([cost for cost, _ in found])
    print("swing-up: costs that IPOPT found:", np.unique(np.round(costs, 3)))
    assert np.sum(costs < costs[0] + 1e-6) >= 2, "the best one should not be luck"
    answers["swing_up.best"] = found[0][1]
    answers["swing_up.best_cost"] = found[0][0]
    # The same cost from a simulation.
    state, cost = np.zeros(2), 0
    for v in found[0][1]:
        cost += dt * (2 * (1 + np.cos(state[0])) + 0.05 * state[1] ** 2 + 0.05 * v**2)
        state = following(state, v)
    assert np.isclose(cost + 20 * (1 + np.cos(state[0])) + state[1] ** 2, found[0][0], atol=1e-6)


# ---------------------------------------------------------------------- A gain for Tuner


def gain(answers):
    """A cart that somebody pushes at random. What a trial costs on average, and the constant gain for which
    that is the least."""
    dt, steps, push = 0.1, 60, 0.3
    a, b = np.array([[1, dt], [0, 1]]), np.array([[dt * dt / 2], [dt]])
    q, r = np.diag([1, 0.1]), np.array([[0.2]])
    start = np.array([1.0, 0.0])

    def cost(k):
        k = np.reshape(k, (1, 2))
        closed = a - b @ k
        moment = np.outer(start, start).astype(k.dtype)
        total = 0
        for _ in range(steps):
            total = total + dt * np.trace((q + k.T @ r @ k) @ moment)
            moment = closed @ moment @ closed.T + push**2 * b @ b.T
        return total

    limit, _ = DiscreteTimeLinearQuadraticRegulator(a, b, q, r)
    first = np.array([0.5, 0.6])
    result = so.minimize(cost, limit.reshape(-1), jac=lambda k: complex_step(cost, k), method="BFGS",
                         options=dict(gtol=1e-11))
    assert np.max(abs(complex_step(cost, result.x))) < 1e-9
    answers["first"] = first
    answers["first_cost"] = cost(first)
    answers["best"] = result.x
    answers["best_cost"] = cost(result.x)
    answers["riccati"] = limit


answers = Answers("policy_search", __file__)
lqr(answers)
stabilizing_set(answers)
trajectories(answers)
noisy_actions(answers)
answers.save()
answers = Answers("sampling", __file__, crate="skeg")
linear_plan(answers)
swing_up(answers)
answers.save()
answers = Answers("tune", __file__, crate="skeg")
gain(answers)
answers.save()
