"""Safe commands for `skeg::safety`.

Clarabel solves random problems with limits and wishes. If the limits contradict each other, the answer is the best compromise: the
least sum of squares of how much further the input would have to go for each. IPOPT flies a drone between posts, with the exact
nonlinear step as its constraint.
"""
import numpy as np
from common import Answers
from pydrake.all import ClarabelSolver, IpoptSolver, MathematicalProgram, SolverOptions, sqrt

rng = np.random.default_rng(11)
answers = Answers("safety", __file__, crate="skeg")
CLARABEL, IPOPT = SolverOptions(), SolverOptions()
for name in ("tol_gap_abs", "tol_gap_rel", "tol_feas"):
    CLARABEL.SetOption(ClarabelSolver.id(), name, 1e-11)
for name in ("tol", "constr_viol_tol", "compl_inf_tol", "dual_inf_tol"):
    IPOPT.SetOption(IpoptSolver.id(), name, 1e-10)

# The input moves the rooms by `slopes u`, and they need `lack` more. The last two limits are wishes in every other case.
M, C, CASES = 3, 4, 200
kept = {name: [] for name in ("slopes", "lack", "low", "high", "weights", "wanted", "prices", "inputs", "impossible")}
while len(kept["inputs"]) < CASES:
    is_wish = len(kept["inputs"]) % 2 == 1
    slopes = rng.normal(size=(C, M)) * 10.0 ** rng.uniform(-3, 1, size=(C, 1))
    size = np.linalg.norm(slopes, axis=1)
    lack = rng.normal(size=C) * size * 1.2
    middle, half = rng.normal(size=M) * 0.3, rng.uniform(0.5, 2, size=M)
    low, high = middle - half, middle + half
    weights, wanted = rng.uniform(0.3, 3, size=M), rng.normal(size=M) * 1.5
    prices = np.array([np.inf, np.inf, *(rng.uniform(0.3, 5, size=2) if is_wish else [np.inf] * 2)])

    # How much has to be missing at least, compared to how much the input can do about it.
    far = np.linalg.norm(slopes / weights, axis=1)
    prog = MathematicalProgram()
    u, most = prog.NewContinuousVariables(M), prog.NewContinuousVariables(1)
    prog.AddBoundingBoxConstraint(low, high, u)
    prog.AddBoundingBoxConstraint(0, np.inf, most)
    must = np.isinf(prices)
    rows = np.hstack([slopes / far[:, None], np.ones((C, 1))])
    prog.AddLinearConstraint(rows[must], (lack / far)[must], np.full(must.sum(), np.inf), np.r_[u, most])
    prog.AddLinearCost([1.0], 0, most)
    result = ClarabelSolver().Solve(prog, None, CLARABEL)
    missing = max(result.GetSolution(most)[0], 0)
    if 1e-9 < missing < 1e-2:
        continue  # too close to call
    is_possible = missing < 1e-2
    # A must is 100 times as important as the wanted command if it cannot be kept.
    most, price = np.where(must & is_possible, 0, np.inf), np.where(must, 0 if is_possible else 100, prices)
    prog = MathematicalProgram()
    u, less = prog.NewContinuousVariables(M), prog.NewContinuousVariables(C)
    prog.AddBoundingBoxConstraint(low, high, u)
    prog.AddBoundingBoxConstraint(np.zeros(C), most, less)
    prog.AddLinearConstraint(np.hstack([slopes / far[:, None], np.eye(C)]), lack / far, np.full(C, np.inf), np.r_[u, less])
    prog.AddQuadraticErrorCost(np.diag(weights**2), wanted, u)
    prog.AddQuadraticErrorCost(np.diag(price**2.0), np.zeros(C), less)
    result = ClarabelSolver().Solve(prog, None, CLARABEL)
    assert result.is_success()
    found = result.GetSolution(u)
    for name, value in dict(slopes=slopes, lack=lack, low=low, high=high, weights=weights, wanted=wanted,
                            prices=prices, inputs=found, impossible=not is_possible).items():
        kept[name].append(np.ravel(value))
print(f"{CASES} problems, {np.sum(kept['impossible'])} of them impossible")
answers.update({f"random.{name}": np.nan_to_num(np.array(value, dtype=float), posinf=1e30) for name, value in kept.items()})

# A drone from above: place and speed, driven by its acceleration of at most 4 m/s² along each axis, with drag. There are three posts.
POSTS = np.array([[2.0, 0.3, 0.5], [4.0, -0.8, 0.6], [4.2, 1.2, 0.4]])  # place and radius
DT, DRAG, BRAKE, SHARE, STEPS = 0.05, 0.1, 3.0, 0.2, 160


def rates(x, u):
    speed = sqrt(x[2] ** 2 + x[3] ** 2 + 1e-6)
    return np.array([x[2], x[3], u[0] - DRAG * speed * x[2], u[1] - DRAG * speed * x[3]])


def step(x, u):
    k1 = rates(x, u)
    k2 = rates(x + DT / 2 * k1, u)
    k3 = rates(x + DT / 2 * k2, u)
    k4 = rates(x + DT * k3, u)
    return x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def room(x, post):
    away = x[:2] - post[:2]
    distance = sqrt(away @ away)
    rate = away @ x[2:4] / distance
    value = rate.value() if hasattr(rate, "value") else rate
    return distance - post[2] - (rate**2 / (2 * BRAKE) if value < 0 else 0)


x = np.array([0.0, 0.0, 0.0, 0.0])
inputs, states, changed = [], [], 0
for t in range(STEPS):
    goal = np.array([6.0, 0.5]) if t < 90 else np.array([0.0, 0.3])
    wanted = 3 * (goal - x[:2]) - 1.5 * x[2:]
    prog = MathematicalProgram()
    u = prog.NewContinuousVariables(2)
    prog.AddBoundingBoxConstraint(-4, 4, u)
    prog.AddQuadraticErrorCost(np.eye(2), wanted, u)
    needed = np.array([(1 - SHARE) * room(x, post) for post in POSTS])
    prog.AddConstraint(lambda u, x=x: np.array([room(step(x, u), post) for post in POSTS]), needed, np.full(3, np.inf), u)
    start = np.clip(wanted, -4, 4)
    result = IpoptSolver().Solve(prog, start, IPOPT)
    assert result.is_success(), t
    command = result.GetSolution(u)
    changed += np.abs(command - start).max() > 1e-6
    x = step(x, command)
    inputs.append(command)
    states.append(x)
least = min(np.linalg.norm(np.array(states)[:, :2] - post[:2], axis=1).min() - post[2] for post in POSTS)
print(f"the drone gets as close as {least:.3f} m to a post, {changed} of {STEPS} commands were changed, and it ends at {x}")
assert least > 0 and changed > 20
answers.update({"drone.posts": POSTS, "drone.inputs": np.array(inputs).T, "drone.states": np.array(states).T})
answers.save()
