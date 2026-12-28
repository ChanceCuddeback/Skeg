"""Whole plans for linear systems with cones, found by Clarabel and SCS through Drake.

A rocket that lands: its engine tilts only so far, and it has to stay above a cone around the landing pad. And a body
on two feet that must not slip. Then the rocket again with drag, which is no longer linear, by IPOPT and SNOPT.
"""
import numpy as np
from common import Answers
from pydrake.all import (
    ClarabelSolver, IpoptSolver, MathematicalProgram, ScsSolver, SnoptSolver, SolutionResult, SolverOptions,
)
from scipy.linalg import expm, solve_discrete_are

answers = Answers("cone", __file__, crate="skeg")
CLARABEL, SCS = SolverOptions(), SolverOptions()
for name in ("tol_gap_abs", "tol_gap_rel", "tol_feas"):
    CLARABEL.SetOption(ClarabelSolver.id(), name, 1e-12)
for name, value in (("eps_abs", 1e-9), ("eps_rel", 1e-9), ("max_iters", 1000000)):
    SCS.SetOption(ScsSolver.id(), name, value)


def cone(prog, matrix, offset, variables):
    """The rows are the side numbers, and then the axis: ‖side‖ ≤ axis."""
    order = np.r_[len(offset) - 1, : len(offset) - 1]
    prog.AddLorentzConeConstraint(matrix[order], offset[order], variables)


def solve(t):
    n, m = t["b"].shape
    h = t["targets"].shape[1]
    prog = MathematicalProgram()
    x, u = prog.NewContinuousVariables(n, h + 1), prog.NewContinuousVariables(m, h)
    prog.AddBoundingBoxConstraint(t["start"], t["start"], x[:, 0])
    for k in range(h):
        prog.AddLinearEqualityConstraint(
            np.hstack([t["a"], t["b"], -np.eye(n)]), -t["drift"], np.r_[x[:, k], u[:, k], x[:, k + 1]]
        )
        prog.AddQuadraticErrorCost(t["effort"], t["usual"][:, k], u[:, k])
        prog.AddQuadraticErrorCost(t["last"] if k + 1 == h else t["error"], t["targets"][:, k], x[:, k + 1])
        if "radius" in t:
            cone(prog, np.diag([1, 1, t["tilt"]]), np.zeros(3), u[:, k])
            # And the thrust is limited.
            cone(prog, np.vstack([np.eye(3), np.zeros(3)]), np.array([0, 0, 0, t["radius"]]), u[:, k])
        else:
            for foot in range(m // 2):
                side, up = u[2 * foot : 2 * foot + 2, k]
                prog.AddLinearConstraint(up <= t["height"])
                prog.AddLinearConstraint(side <= t["tilt"] * up)
                prog.AddLinearConstraint(side >= -t["tilt"] * up)
        if "glide" in t:
            shape = np.diag([1, 1, t["glide"]])
            if "price" in t:
                # The way back into the cone, whose length has a price.
                back, length = prog.NewContinuousVariables(3), prog.NewContinuousVariables(1)
                cone(prog, np.eye(4), np.zeros(4), np.r_[back, length])
                prog.AddLinearCost(t["price"] * length[0])
                cone(prog, np.hstack([shape, shape]), np.zeros(3), np.r_[x[:3, k + 1], back])
            else:
                cone(prog, shape, np.zeros(3), x[:3, k + 1])
    result = ClarabelSolver().Solve(prog, None, CLARABEL)
    if result.get_solution_result() == SolutionResult.kInfeasibleConstraints:
        return None
    assert result.is_success(), result.get_solution_result()
    second = ScsSolver().Solve(prog, None, SCS)
    assert second.is_success(), second.get_solution_result()
    inputs = result.GetSolution(u)
    return inputs, result.GetSolution(x)[:, 1:], result.get_optimal_cost(), np.abs(inputs - second.GetSolution(u)).max()


def write(name, **t):
    inputs, states, cost, gap = solve(t)
    size, side = np.linalg.norm(inputs[:3], axis=0), np.linalg.norm(inputs[:2], axis=0)
    counts = []
    if "radius" in t:
        counts += [np.sum(side > t["tilt"] * inputs[2] - 1e-6), np.sum(size > t["radius"] - 1e-6)]
    else:
        counts += [np.sum(np.abs(inputs[::2]) > t["tilt"] * inputs[1::2] - 1e-6), np.sum(inputs[1::2] > t["height"] - 1e-6)]
    if "glide" in t:
        counts += [np.sum(np.linalg.norm(states[:2], axis=0) > t["glide"] * states[2] - 1e-6)]
    print(f"{name:10} at the edges: {counts}; SCS is off by {gap:.0e}")
    assert all(counts) and gap < 1e-4
    answers.update({f"{name}.{key}": value for key, value in t.items()})
    answers.update({f"{name}.inputs": inputs, f"{name}.states": states, f"{name}.cost": cost})


def sampled(a, b, push, dt):
    n, m = b.shape
    whole = np.zeros((n + m + 1, n + m + 1))
    whole[:n] = np.hstack([a, b, push[:, None]])
    whole = expm(whole * dt)
    return whole[:n, :n], whole[:n, n : n + m], whole[:n, -1]


def rocket(start, tilt, radius, glide, h=20, dt=0.25):
    """Position and velocity, moved by an acceleration in three directions. Gravity pulls."""
    a, b = np.zeros((6, 6)), np.zeros((6, 3))
    a[:3, 3:], b[3:] = np.eye(3), np.eye(3)
    a, b, drift = sampled(a, b, np.array([0, 0, 0, 0, 0, -9.81]), dt)
    error, effort = np.diag([1.0, 1, 1, 0.3, 0.3, 0.3]), np.eye(3) * 0.1
    usual = np.zeros((3, h))
    usual[2] = 9.81
    return dict(
        a=a, b=b, drift=drift, error=error, effort=effort, last=solve_discrete_are(a, b, error, effort),
        start=np.array(start, float), targets=np.zeros((6, h)), usual=usual, tilt=tilt, radius=radius, glide=glide,
    )


write("rocket0", **rocket((8, 3, 12, -2, 1, -6), 0.3, 14.0, 0.8))
write("rocket1", **rocket((-6, 6, 10, 3, 0, -5), 0.35, 13.0, 1.0))
# Outside of the cone at the start, and there is no way back in one step. With a price, it does its best.
outside = rocket((9, 0, 8, 1, 0, -3), 0.3, 14.0, 0.7)
assert solve(outside) is None, "it should be impossible"
write("outside", **outside, price=300.0)
# A gust has pushed it almost out of the cone, and the engine is already at both of its limits. The best plan leaves the
# cone by millimeters and pays the full price for it.
gust = rocket((3.87432432, -1.51751828, 6.43849659, -1.10967171, 0.14618185, -5.99506473), 0.3, 14.0, 0.8)
assert solve(gust) is None, "it should be impossible"
write("gust", **gust, price=1000.0)


def body(start, friction, height, h=15, dt=0.05):
    """A box on two feet, seen from the side: x, z, angle, and how fast these change. In units of its weight."""
    a, b = np.zeros((6, 6)), np.zeros((6, 4))
    a[:3, 3:] = np.eye(3)
    for foot, x in enumerate((-0.2, 0.2)):
        b[3:5, 2 * foot : 2 * foot + 2] = np.eye(2) * 9.81
        # Force times lever. The feet are 0.3 m below the center. The turning inertia is 0.03 m² per mass.
        b[5, 2 * foot : 2 * foot + 2] = np.array([0.3, x]) * 9.81 / 0.03
    a, b, drift = sampled(a, b, np.array([0, 0, 0, 0, -9.81, 0]), dt)
    error, effort = np.diag([50.0, 50, 20, 1, 1, 0.2]), np.eye(4) * 0.2
    usual = np.tile(np.array([0, 0.5, 0, 0.5])[:, None], h)
    return dict(
        a=a, b=b, drift=drift, error=error, effort=effort, last=solve_discrete_are(a, b, error, effort),
        start=np.array(start, float), targets=np.zeros((6, h)), usual=usual, tilt=friction, height=height,
    )


write("body0", **body((-0.2, -0.08, 0.05, 0.9, -0.8, 0.5), 0.5, 0.9))
write("body1", **body((0.15, -0.1, -0.1, 1.2, -0.6, -1), 0.4, 0.8))


def drag(x, u):
    """One step of the rocket with drag, by the classic Runge-Kutta method."""
    def rates(x):
        speed = np.sqrt(x[3:] @ x[3:] + 1e-4)
        return np.r_[x[3:], u - np.array([0, 0, 9.81]) - 0.05 * speed * x[3:]]

    dt = 0.25
    k1 = rates(x)
    k2 = rates(x + dt / 2 * k1)
    k3 = rates(x + dt / 2 * k2)
    k4 = rates(x + dt * k3)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def write_drag(name, t):
    h = t["targets"].shape[1]
    plans = []
    for solver, options in ((IpoptSolver(), {"tol": 1e-9, "max_iter": 300}),
                            (SnoptSolver(), {"Major optimality tolerance": 1e-9, "Major feasibility tolerance": 1e-10})):
        prog = MathematicalProgram()
        x, u = prog.NewContinuousVariables(6, h + 1), prog.NewContinuousVariables(3, h)
        prog.AddBoundingBoxConstraint(t["start"], t["start"], x[:, 0])
        for k in range(h):
            prog.AddConstraint(
                lambda z: z[9:] - drag(z[:6], z[6:9]), np.zeros(6), np.zeros(6), np.r_[x[:, k], u[:, k], x[:, k + 1]]
            )
            prog.AddQuadraticErrorCost(t["effort"], t["usual"][:, k], u[:, k])
            prog.AddQuadraticErrorCost(t["last"] if k + 1 == h else t["error"], np.zeros(6), x[:, k + 1])
            cone(prog, np.diag([1, 1, t["tilt"]]), np.zeros(3), u[:, k])
            cone(prog, np.vstack([np.eye(3), np.zeros(3)]), np.array([0, 0, 0, t["radius"]]), u[:, k])
            cone(prog, np.diag([1, 1, t["glide"]]), np.zeros(3), x[:3, k + 1])
        guess = SolverOptions()
        for key, value in options.items():
            guess.SetOption(solver.id(), key, value)
        # A straight way down.
        way = np.outer(t["start"], np.linspace(1, 0.02, h + 1))
        prog.SetInitialGuess(x, way)
        prog.SetInitialGuess(u, t["usual"])
        result = solver.Solve(prog, None, guess)
        assert result.is_success(), result.get_solution_result()
        plans.append((result.GetSolution(u), result.GetSolution(x)[:, 1:], result.get_optimal_cost()))
    (inputs, states, cost), other = plans
    gap = np.abs(inputs - other[0]).max()
    edges = np.sum(np.linalg.norm(states[:2], axis=0) > t["glide"] * states[2] - 1e-5)
    tilted = np.sum(np.linalg.norm(inputs[:2], axis=0) > t["tilt"] * inputs[2] - 1e-5)
    print(f"{name:10} at the edges: {[int(tilted), int(edges)]}; SNOPT is off by {gap:.0e}")
    assert edges and tilted and gap < 1e-4
    keys = ("error", "effort", "last", "start", "usual", "tilt", "radius", "glide")
    answers.update({f"{name}.{key}": t[key] for key in keys})
    answers.update({f"{name}.inputs": inputs, f"{name}.states": states, f"{name}.cost": cost})


write_drag("drag0", rocket((8, 3, 12, -2, 1, -6), 0.3, 14.0, 0.8))
write_drag("drag1", rocket((-6, 6, 10, 3, 0, -5), 0.35, 13.0, 1.0))
answers.save(tolerance=1e-4)
