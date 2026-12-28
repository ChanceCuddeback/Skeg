"""Whole plans for linear systems with limits, found by Clarabel and OSQP through Drake.

This is "LQR with input and state constraints" of the notes, transcribed directly: states and inputs are
unknowns, and the model is a constraint.
"""
import numpy as np
from common import Answers
from pydrake.all import ClarabelSolver, MathematicalProgram, OsqpSolver, SolutionResult, SolverOptions
from scipy.linalg import solve_discrete_are

rng = np.random.default_rng(7)
answers = Answers("linear", __file__, crate="skeg")
CLARABEL = SolverOptions()
for name in ("tol_gap_abs", "tol_gap_rel", "tol_feas"):
    CLARABEL.SetOption(ClarabelSolver.id(), name, 1e-12)
OSQP = SolverOptions()
for name, value in (("eps_abs", 1e-9), ("eps_rel", 1e-9), ("max_iter", 400000), ("polishing", 1)):
    OSQP.SetOption(OsqpSolver.id(), name, value)


def solve(t):
    """The best plan. With a price, limits of the outputs may be broken."""
    n, m, c, h = *t["b"].shape, len(t["outputs"]), t["usual"].shape[1]
    prog = MathematicalProgram()
    x = prog.NewContinuousVariables(n, h + 1)
    u = prog.NewContinuousVariables(m, h)
    prog.AddBoundingBoxConstraint(t["start"], t["start"], x[:, 0])
    for k in range(h):
        prog.AddLinearEqualityConstraint(
            np.hstack([t["a"], t["b"], -np.eye(n)]), -t["drift"], np.r_[x[:, k], u[:, k], x[:, k + 1]]
        )
        prog.AddBoundingBoxConstraint(t["low"], t["high"], u[:, k])
        prog.AddQuadraticErrorCost(t["effort"], t["usual"][:, k], u[:, k])
        weight = t["last"] if k + 1 == h else t["error"]
        prog.AddQuadraticErrorCost(weight, t["targets"][:, k], x[:, k + 1])
        if c and np.isinf(t["price"]):
            prog.AddLinearConstraint(t["outputs"], t["least"], t["most"], x[:, k + 1])
        elif c:
            over = prog.NewContinuousVariables(c)
            prog.AddLinearCost(t["price"] * np.ones(c), over)
            prog.AddBoundingBoxConstraint(0, np.inf, over)
            both = np.r_[x[:, k + 1], over]
            nothing = np.full(c, np.inf)
            prog.AddLinearConstraint(np.hstack([t["outputs"], -np.eye(c)]), -nothing, t["most"], both)
            prog.AddLinearConstraint(np.hstack([t["outputs"], np.eye(c)]), t["least"], nothing, both)
    result = ClarabelSolver().Solve(prog, None, CLARABEL)
    if result.get_solution_result() == SolutionResult.kInfeasibleConstraints:
        return None
    assert result.is_success(), result.get_solution_result()
    second = OsqpSolver().Solve(prog, None, OSQP)
    assert second.is_success()
    inputs = result.GetSolution(u)
    gap = np.abs(inputs - second.GetSolution(u)).max()
    return inputs, result.GetSolution(x)[:, 1:], result.get_optimal_cost(), gap


def at_limits(t, inputs, states):
    def count(values, low, high):
        return np.sum((values < low[:, None] + 1e-6) | (values > high[:, None] - 1e-6))

    return count(inputs, t["low"], t["high"]), count(t["outputs"] @ states, t["least"], t["most"])


def write(name, **t):
    inputs, states, cost, gap = solve(t)
    at_limit, outputs = at_limits(t, inputs, states)
    print(f"{name:12} {at_limit:3} inputs and {outputs:3} outputs at a limit; OSQP is off by {gap:.0e}")
    assert at_limit + outputs > 0 and gap < 1e-4
    for key, value in t.items():
        if np.size(value) and np.all(np.isfinite(value)):
            answers[f"{name}.{key}"] = value
    # The current state costs something as well, but nothing can be done about that.
    answers.update({f"{name}.inputs": inputs, f"{name}.states": states, f"{name}.cost": cost})


def task(a, b, error, effort, start, h, limit, c=0, reach=np.inf, last=None):
    n, m = b.shape
    return dict(
        a=a, b=b, error=error, effort=effort,
        last=solve_discrete_are(a, b, error, effort) if last is None else last,
        low=np.full(m, -limit), high=np.full(m, limit),
        outputs=np.eye(n)[n - c:], least=np.full(c, -reach), most=np.full(c, reach),
        start=np.array(start, dtype=float), drift=np.zeros(n),
        targets=np.zeros((n, h)), usual=np.zeros((m, h)), price=np.inf,
    )


# The double integrator with |u| ≤ 1, held for steps of 0.1 s.
dt = 0.1
a, b = np.array([[1, dt], [0, 1]]), np.array([[dt**2 / 2], [dt]])
for i, (start, effort) in enumerate([((-2, 0), 1.0), ((3, 1), 0.1), ((0.5, -2), 10.0)]):
    write(f"cart{i}", **task(a, b, np.diag([1, 0.1]), np.eye(1) * effort, start, 20, 1.0))
# Also with a speed limit.
for i, (start, reach) in enumerate([((-2, 0), 0.5), ((3, -0.4), 0.6)]):
    write(f"rail{i}", **task(a, b, np.diag([1, 0.1]), np.eye(1) * 0.1, start, 20, 1.0, 1, reach))
# Too fast at the start. The limit cannot be kept, but it has a price.
broken = task(a, b, np.diag([1, 0.1]), np.eye(1) * 0.1, (-1, 1.2), 20, 1.0, 1, 0.5)
assert solve(broken) is None, "it should be impossible"
write("broken", **(broken | dict(price=100.0)))
# So cheap that it breaks the limit where it could keep it.
cheap = task(a, b, np.diag([1, 0.1]), np.eye(1) * 0.1, (-2, 0), 20, 1.0, 1, 0.5) | dict(price=0.5)
assert np.abs(solve(cheap)[0] - solve(cheap | dict(price=1.0))[0]).max() > 0.01, "the price should matter"
write("cheap", **cheap)


def random(radius, c):
    """A random system whose fastest part grows by `radius` in each step, with everything at once."""
    while True:
        a, b = rng.normal(size=(4, 4)), rng.normal(size=(4, 2))
        a *= radius / np.abs(np.linalg.eigvals(a)).max()
        q, r, p = rng.normal(size=(4, 4)), rng.normal(size=(2, 2)), rng.normal(size=(4, 4))
        t = task(a, b, q @ q.T, r @ r.T + 0.3 * np.eye(2), rng.normal(size=4) * 0.5, 15, 0.5, c, 0.4, p @ p.T)
        t["high"] = np.array([0.5, 0.3])
        t["drift"] = rng.normal(size=4) * 0.05
        t["targets"] = rng.normal(size=(4, 15)) * 0.2
        t["usual"] = rng.normal(size=(2, 15)) * 0.1
        answer = solve(t)
        if answer is not None and at_limits(t, *answer[:2])[0] > 4 and at_limits(t, *answer[:2])[1] >= c:
            return t


for i, radius in enumerate([0.7, 0.95, 1.1, 1.25]):
    write(f"random{i}", **random(radius, 0))
    write(f"walls{i}", **random(radius, 2))
answers.save()
