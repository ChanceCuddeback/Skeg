"""Whole runs of tube MPC in gusts, for `skeg::optimize::tube`.

The size of the tube comes from the series itself, with far more terms than necessary, and the room at a cone from
trying many directions around it. Clarabel solves each step. The gusts are part of the answers, so the Rust test has to
get the same run from the first step to the last one.
"""
import numpy as np
from common import Answers
from pydrake.all import ClarabelSolver, MathematicalProgram, SolverOptions
from scipy.linalg import solve_discrete_are

rng = np.random.default_rng(3)
answers = Answers("tube", __file__, crate="skeg")
CLARABEL = SolverOptions()
for name in ("tol_gap_abs", "tol_gap_rel", "tol_feas"):
    CLARABEL.SetOption(ClarabelSolver.id(), name, 1e-11)


def tube(a, b, q, r, gusts, terms=3000):
    """The gain, and how far errors reach along some directions (the columns)."""
    s = solve_discrete_are(a, b, q, r)
    k = np.linalg.solve(r + b.T @ s @ b, b.T @ s @ a)
    powers = [gusts]
    for _ in range(terms):
        powers.append((a - b @ k) @ powers[-1])
    powers = np.array(powers)

    def reach(directions):
        return np.abs(np.einsum("nd,tnw->tdw", directions, powers)).sum(axis=(0, 2))

    return s, k, reach


# The example of Mayne, Seron and Raković (2005): the smallest set that errors never leave.
A, B = np.array([[1.0, 1], [0, 1]]), np.array([[0.5], [1]])
_, K, reach = tube(A, B, np.eye(2), np.array([[0.01]]), 0.1 * np.eye(2))
angles = np.linspace(0, np.pi, 12, endpoint=False)
around = np.array([np.cos(angles), np.sin(angles)])
answers.update({"mayne.gain": K, "mayne.directions": around, "mayne.reach": reach(around)})


def cone(prog, matrix, offset, variables):
    order = np.r_[len(offset) - 1, : len(offset) - 1]
    prog.AddLorentzConeConstraint(matrix[order], offset[order], variables)


def run(name, a, b, q, r, gusts, start, target, steps, h, drift, usual, limit, room, tight):
    """`limit` adds the limits for one step to a program. Gusts are often as strong as they can be."""
    s, k, _ = tube(a, b, q, r, gusts)
    n, m = b.shape
    real, planned = np.array(start, float), np.array(start, float)
    pushes = np.clip(rng.normal(size=(gusts.shape[1], steps)) * 1.5, -1, 1)
    commands, states, closest, edges = [], [], [], 0
    for t in range(steps):
        prog = MathematicalProgram()
        x, u = prog.NewContinuousVariables(n, h + 1), prog.NewContinuousVariables(m, h)
        prog.AddBoundingBoxConstraint(planned, planned, x[:, 0])
        for i in range(h):
            row = np.r_[x[:, i], u[:, i], x[:, i + 1]]
            prog.AddLinearEqualityConstraint(np.hstack([a, b, -np.eye(n)]), -drift, row)
            prog.AddQuadraticErrorCost(r, usual, u[:, i])
            prog.AddQuadraticErrorCost(s if i + 1 == h else q, np.array(target, float), x[:, i + 1])
            limit(prog, x[:, i + 1], u[:, i])
        result = ClarabelSolver().Solve(prog, None, CLARABEL)
        assert result.is_success(), (name, t, result.get_solution_result())
        v = result.GetSolution(u)[:, 0]
        edges += tight(result.GetSolution(x)[:, 1], v)
        command = v - k @ (real - planned)
        real = a @ real + b @ command + drift + gusts @ pushes[:, t]
        planned = a @ planned + b @ v + drift
        commands.append(command)
        states.append(real)
        closest.append(room(real, command))
    closest = np.min(closest, axis=0)
    print(f"{name}: at least {closest} were left to the limits, and {edges} times a plan touched a tighter one")
    assert np.all(closest > -1e-8) and np.all(edges)
    answers.update({
        f"{name}.a": a, f"{name}.b": b, f"{name}.error": q, f"{name}.effort": r, f"{name}.gusts": gusts,
        f"{name}.start": np.array(start, float), f"{name}.target": np.array(target, float), f"{name}.drift": drift, f"{name}.usual": usual,
        f"{name}.pushes": pushes, f"{name}.commands": np.array(commands).T, f"{name}.states": np.array(states).T,
    })


# A cart that has to go to a wall and wait there. Its speed has a limit as well.
dt = 0.1
a, b = np.array([[1, dt], [0, 1]]), np.array([[dt**2 / 2], [dt]])
q, r, gusts = np.diag([1.0, 0.1]), np.array([[0.1]]), 0.3 * b
_, k, reach = tube(a, b, q, r, gusts)
wall, speed, push = 1.0 - reach(np.eye(2)[:, :1]), 0.6 - reach(np.eye(2)[:, 1:]), 1.5 - reach(k.T)
answers["cart.limits"] = np.r_[wall, speed, push]


def cart_limits(prog, x, u):
    prog.AddBoundingBoxConstraint([-wall[0], -speed[0]], [wall[0], speed[0]], x)
    prog.AddBoundingBoxConstraint(-push, push, u)


run("cart", a, b, q, r, gusts, (-0.85, -0.2), (2, 0), 50, 20, np.zeros(2), np.zeros(1), cart_limits,
    lambda x, u: np.r_[1.0 - abs(x[0]), 0.6 - abs(x[1]), 1.5 - abs(u[0])],
    lambda x, u: np.abs(np.r_[x, u]) > answers["cart.limits"] - 1e-6)



def grow():
    """The same cart, with a tube that grows along the plan. Each plan starts from the real state."""
    start, target, h, steps = np.array([-0.85, -0.2]), np.array([2.0, 0]), 20, 50
    s = solve_discrete_are(a, b, q, r)
    closed = a - b @ k
    pushes = np.clip(rng.normal(size=(1, steps)) * 1.5, -1, 1)
    # How far off the state and the input can be before step i: the size of a sum of gusts.
    ahead = [np.zeros((2, 1))]
    for i in range(h):
        ahead.append(np.hstack([np.linalg.matrix_power(closed, i) @ gusts, ahead[-1]]) if i else gusts)
    off_state = [np.abs(e).sum(axis=1) for e in ahead]
    off_input = [np.abs(k @ e).sum(axis=1) for e in ahead]
    commands, states, x0, edges = [], [], start, 0
    for t in range(steps):
        prog = MathematicalProgram()
        x, u = prog.NewContinuousVariables(2, h + 1), prog.NewContinuousVariables(1, h)
        prog.AddBoundingBoxConstraint(x0, x0, x[:, 0])
        for i in range(h):
            row = np.r_[x[:, i], u[:, i], x[:, i + 1]]
            prog.AddLinearEqualityConstraint(np.hstack([a, b, -np.eye(2)]), np.zeros(2), row)
            prog.AddQuadraticErrorCost(r, np.zeros(1), u[:, i])
            prog.AddQuadraticErrorCost(s if i + 1 == h else q, target, x[:, i + 1])
            most = np.array([1, 0.6]) - off_state[i + 1]
            prog.AddBoundingBoxConstraint(-most, most, x[:, i + 1])
            prog.AddBoundingBoxConstraint(-1.5 + off_input[i], 1.5 - off_input[i], u[:, i])
        result = ClarabelSolver().Solve(prog, None, CLARABEL)
        assert result.is_success(), t
        command = result.GetSolution(u)[:, 0]
        edges += np.abs(result.GetSolution(x)[:, 1]) > np.array([1, 0.6]) - off_state[1] - 1e-6
        x0 = a @ x0 + b @ command + gusts @ pushes[:, t]
        commands.append(command)
        states.append(x0)
    states = np.array(states).T
    print(f"grow: up to {np.abs(states).max(axis=1)}, and {edges} times a plan touched a limit at once")
    assert np.all(np.abs(states).max(axis=1) <= [1, 0.6]) and np.any(edges)
    answers.update({
        "grow.a": a, "grow.b": b, "grow.error": q, "grow.effort": r, "grow.gusts": gusts, "grow.start": start,
        "grow.target": target, "grow.drift": np.zeros(2), "grow.pushes": pushes,
        "grow.commands": np.array(commands).T, "grow.states": states,
    })


grow()

# The rocket of `cone_reference.py` in wind.
dt, slope, radius, glide = 0.25, 0.4, 16.0, 0.8
a, b = np.eye(6), np.vstack([np.eye(3) * dt**2 / 2, np.eye(3) * dt])
a[:3, 3:] = np.eye(3) * dt
q, r, gusts = np.diag([1.0, 1, 1, 0.3, 0.3, 0.3]), np.eye(3) * 0.1, b * 0.4
_, k, reach = tube(a, b, q, r, gusts)


def shrunk(matrix, opening):
    """How much higher the tip of the cone has to be, and the longest push."""
    turn = np.linspace(0, 2 * np.pi, 721)
    sides = np.array([np.cos(turn), np.sin(turn), np.full_like(turn, -opening)])
    ball = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]).T / np.sqrt(3)
    return reach(matrix @ sides).max() / opening, reach(matrix @ ball).max()


tip, _ = shrunk(np.eye(6)[:, :3], glide)
engine, longest = shrunk(k.T, slope)
answers["rocket.limits"] = [tip, engine, radius - longest - engine]


def rocket_limits(prog, x, u):
    cone(prog, np.diag([1, 1, glide]), np.array([0, 0, -glide * tip]), x[:3])
    cone(prog, np.diag([1, 1, slope]), np.array([0, 0, -slope * engine]), u)
    size = radius - longest - engine
    cone(prog, np.vstack([np.eye(3), np.zeros(3)]), np.array([0, 0, -engine, size]), u)


# It lands on a pad that is a bit above the tip of the cone, where there is room for the gusts.
drift = b @ np.array([0, 0, -9.81])
run("rocket", a, b, q, r, gusts, (6, 3, 13, 1, 1, -6), np.zeros(6), 40, 20, drift, np.array([0, 0, 9.81]), rocket_limits,
    lambda x, u: np.r_[glide * x[2] - np.hypot(*x[:2]), slope * u[2] - np.hypot(*u[:2]), radius - np.linalg.norm(u)],
    lambda x, u: np.r_[np.hypot(*x[:2]) > glide * (x[2] - tip) - 1e-5, np.hypot(*u[:2]) > slope * (u[2] - engine) - 1e-5,
                       np.linalg.norm(u - [0, 0, engine]) > radius - longest - engine - 1e-5])
answers.save()
