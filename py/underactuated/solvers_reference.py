"""Answers for `tests/solvers.rs`: the same problems, solved by the solvers that Drake uses.

A chain of masses with springs has to come to rest. Its future branches: after each step, one of two pushes comes, and
the plan has an answer for both.
"""

import numpy as np
import scipy.sparse as sp
from common import Answers
from pydrake.solvers import ClarabelSolver, MathematicalProgram, SolverOptions

MASSES, MOTORS, DT = 4, 2, 0.1


def branching(nodes):
    """Rows and limits, as `tests/solvers.rs` writes them."""
    n, step = 2 * MASSES, 2 * MASSES + MOTORS
    a = np.eye(n)
    b = np.zeros((n, MOTORS))
    for i in range(MASSES):
        a[i, MASSES + i] = DT
        a[MASSES + i, i] = -2 * DT
        for j in (i - 1, i + 1):
            if 0 <= j < MASSES:
                a[MASSES + i, j] = DT
    for j in range(MOTORS):
        b[MASSES + 2 * j, j] = DT
        b[MASSES + 2 * j + 1, j] = -DT
    rows = sp.lil_matrix((n * nodes, step * nodes))
    right = np.zeros(n * nodes)
    for k in range(nodes):
        push = np.sin(np.arange(n) + 3.0 * k)
        rows[k * n : (k + 1) * n, k * step : k * step + n] = np.eye(n)
        if k == 0:
            right[:n] = push
        else:
            parent = (k - 1) // 2
            rows[k * n : (k + 1) * n, parent * step : (parent + 1) * step] = -np.hstack((a, b))
            right[k * n : (k + 1) * n] = 0.05 * push
    weight = np.tile(np.r_[np.ones(n), 0.1 * np.ones(MOTORS)], nodes)
    limit = np.tile(np.r_[4 * np.ones(n), 0.5 * np.ones(MOTORS)], nodes)
    return rows.tocsc(), right, weight, limit


answers = Answers("solvers", __file__)
options = SolverOptions()
for name in ("tol_gap_abs", "tol_gap_rel", "tol_feas"):
    options.SetOption(ClarabelSolver.id(), name, 1e-11)
for nodes in (15, 255):
    rows, right, weight, limit = branching(nodes)
    prog = MathematicalProgram()
    x = prog.NewContinuousVariables(len(weight))
    prog.AddQuadraticCost(np.diag(weight), np.zeros(len(weight)), x, is_convex=True)
    prog.AddLinearEqualityConstraint(rows, right, x)
    prog.AddBoundingBoxConstraint(-limit, limit, x)
    result = ClarabelSolver().Solve(prog, None, options)
    assert result.is_success()
    answers[f"branching.{nodes}.cost"] = result.get_optimal_cost()
    answers[f"branching.{nodes}.first"] = result.GetSolution(x)[2 * MASSES : 2 * MASSES + MOTORS]


def powers(variables, degree):
    """All monomials of one degree, with high powers of the first variables first, as `sos::monomials` sorts them."""
    if variables == 1:
        return [(degree,)]
    return [(p, *rest) for p in range(degree, -1, -1) for rest in powers(variables - 1, degree - p)]


# The largest number that is below a polynomial of degree 4, as a sum of squares can show.
VARIABLES = 6
basis = [m for degree in range(3) for m in powers(VARIABLES, degree)]
rows = {}
for i, a in enumerate(basis):
    for j in range(i + 1):
        rows.setdefault(tuple(p + q for p, q in zip(a, basis[j])), []).append((i, j))
prog = MathematicalProgram()
gram = prog.NewSymmetricContinuousVariables(len(basis))
prog.AddPositiveSemidefiniteConstraint(gram)
low = prog.NewContinuousVariables(1)
prog.AddLinearCost([-1.0], 0, low)
wanted = [m for degree in range(1, 5) for m in powers(VARIABLES, degree)]
value = {m: 0.3 * np.sin(i) + (2.0 if 4 in m else 0.0) for i, m in enumerate(wanted)}
for monomial, places in rows.items():
    unknowns = [gram[i, j] for i, j in places]
    factors = [1.0 if i == j else 2.0 for i, j in places]
    if sum(monomial) == 0:
        unknowns.append(low[0])
        factors.append(1.0)
    prog.AddLinearEqualityConstraint(np.array([factors]), np.array([value.get(monomial, 0.0)]), np.array(unknowns))
result = ClarabelSolver().Solve(prog, None, options)
answers["quartic.lowest"] = result.GetSolution(low)
print(result.get_solution_result(), answers["quartic.lowest"])
answers.save()
