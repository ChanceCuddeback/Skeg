"""Semidefinite programs, sums of squares and regions of attraction according to Drake (Clarabel and CSDP),
and to SciPy where the exact answer is a small search in the plane.
"""
import numpy as np
from common import Answers
from pydrake.all import (
    ClarabelSolver,
    CsdpSolver,
    Expression,
    LinearQuadraticRegulator,
    MathematicalProgram,
    Polynomial,
    RealContinuousLyapunovEquation,
    RegionOfAttraction,
    RegionOfAttractionOptions,
    SolverOptions,
    SymbolicVectorSystem,
    TaylorExpand,
    Variables,
    cos,
    sin,
)
from pydrake.examples import PendulumParams, VanDerPolOscillator
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize, minimize_scalar

rng = np.random.default_rng(4)
answers = Answers("lyapunov", __file__)

csdp = SolverOptions()
for name in ["axtol", "atytol", "objtol"]:
    csdp.SetOption(CsdpSolver.id(), name, 1e-9)


def solve(prog, both=1e-5, tolerance=1e-10):
    """Clarabel's answer. CSDP must agree on the cost to this precision, or it is not a reference."""
    clarabel = SolverOptions()
    for name in ["tol_gap_abs", "tol_gap_rel", "tol_feas"]:
        clarabel.SetOption(ClarabelSolver.id(), name, tolerance)
    result = ClarabelSolver().Solve(prog, None, clarabel)
    assert result.is_success(), result.get_solution_result()
    if both:
        other = CsdpSolver().Solve(prog, None, csdp)
        gap = abs(other.get_optimal_cost() - result.get_optimal_cost())
        assert other.is_success() and gap < both * (1 + abs(result.get_optimal_cost())), gap
    return result


def upper(m):
    return m[np.triu_indices(len(m))]


def random_sdps():
    """Two blocks and free numbers, with a strict interior on both sides."""
    for k, (sizes, free, rows) in enumerate([((4, 3), 2, 8), ((6, 2), 0, 12), ((5, 5), 4, 20)]):
        symmetric = lambda n: (lambda r: (r + r.T) / 2)(rng.uniform(-1, 1, (n, n)))
        positive = lambda n: (lambda r: r @ r.T + 0.1 * np.eye(n))(rng.uniform(-1, 1, (n, n)))
        a = [[symmetric(n) for n in sizes] for _ in range(rows)]
        b_free = rng.uniform(-1, 1, (rows, free))
        inside, f0, y0 = [positive(n) for n in sizes], rng.uniform(-1, 1, free), rng.uniform(-1, 1, rows)
        right = [sum(np.sum(m * x) for m, x in zip(row, inside)) + b @ f0 for row, b in zip(a, b_free)]
        cost = [positive(n) + sum(y * row[j] for y, row in zip(y0, a)) for j, n in enumerate(sizes)]
        prog = MathematicalProgram()
        x = [prog.NewSymmetricContinuousVariables(n) for n in sizes]
        f = prog.NewContinuousVariables(free) if free else np.zeros(0)
        for m in x:
            prog.AddPositiveSemidefiniteConstraint(m)
        for row, b, r in zip(a, b_free, right):
            prog.AddLinearConstraint(sum(np.sum(m * v) for m, v in zip(row, x)) + b @ f == r)
        prog.AddLinearCost(sum(np.sum(m * v) for m, v in zip(cost, x)) + (b_free.T @ y0) @ f)
        result = solve(prog)
        answers[f"sdp{k}.sizes"] = [*sizes, free, rows]
        answers[f"sdp{k}.a"] = np.concatenate([np.concatenate([upper(m) for m in row]) for row in a])
        if free:
            answers[f"sdp{k}.free"] = b_free
            answers[f"sdp{k}.free_cost"] = b_free.T @ y0
        answers[f"sdp{k}.right"] = right
        answers[f"sdp{k}.c"] = np.concatenate([upper(m) for m in cost])
        answers[f"sdp{k}.cost"] = result.get_optimal_cost()
        answers[f"sdp{k}.x"] = upper(result.GetSolution(x[0]).astype(float))


def lowest_values():
    """The largest c for which p − c is a sum of squares."""
    for k, (n, degree) in enumerate([(2, 4), (3, 4), (2, 6)]):
        prog = MathematicalProgram()
        x = prog.NewIndeterminates(n)
        c = prog.NewContinuousVariables(1)[0]
        basis = [m.ToExpression() for m in Polynomial(np.sum(x + 1) ** degree).monomial_to_coefficient_map()]
        coefficients = rng.uniform(-1, 1, len(basis))
        p = sum(a * m for a, m in zip(coefficients, basis)) + 3 * np.sum(x ** (degree // 2)) ** 2 + 3 * np.sum(x**degree)
        prog.AddSosConstraint(Polynomial(p - c, x))
        prog.AddLinearCost(-c)
        c_best = -solve(prog).get_optimal_cost()
        terms = Polynomial(p, x).monomial_to_coefficient_map()
        answers[f"lowest{k}.powers"] = [m.degree(v) for m in terms for v in x]
        answers[f"lowest{k}.coefficients"] = [a.Evaluate() for a in terms.values()]
        answers[f"lowest{k}.value"] = c_best


def level(v_matrix, f):
    """The exact largest ρ in the plane: the lowest V = xᵀ P x where V̇ gets to 0, from a fine sweep over angles."""
    back = np.linalg.inv(np.linalg.cholesky(v_matrix)).T

    def edge(angle):
        d = back @ [np.cos(angle), np.sin(angle)]
        change = lambda r: d @ v_matrix @ f(r * d) / r
        radii = np.geomspace(1e-3, 100, 1000)
        values = np.array([change(r) for r in radii])
        over = np.nonzero(values >= 0)[0]
        return brentq(change, radii[over[0] - 1], radii[over[0]], xtol=1e-14) if len(over) else 100.0

    # V is even, so half a turn is enough.
    angles = np.linspace(0, np.pi, 361)
    best = angles[np.argmin([edge(a) for a in angles])]
    fine = minimize_scalar(edge, bounds=(best - 0.01, best + 0.01), method="bounded", options={"xatol": 1e-10})
    return fine.fun**2


def largest_ellipse(f):
    """The largest area of an ellipse xᵀ P x ≤ 1 in which V̇ < 0, over all P. Sampled, so right to about 1e-4."""
    angles, radii = np.linspace(0, np.pi, 721), np.linspace(0.02, 20, 1000)
    d = np.stack([np.cos(angles), np.sin(angles)])

    def area(shape):
        p = np.array([[np.exp(shape[0]), shape[1]], [shape[1], np.exp(-shape[0])]])
        if np.linalg.det(p) <= 0:
            return 0.0
        scaled = d / np.sqrt(np.einsum("ik,ij,jk->k", d, p, d))
        x = scaled[:, :, None] * radii
        change = np.einsum("ikr,ij,jkr->kr", x, p, f(x)) / radii**2
        k = np.argmax(change >= 0, axis=1)
        rows = np.arange(len(angles))
        after, before = change[rows, k], change[rows, k - 1]
        edge = np.where(k > 0, radii[k] - after / (after - before) * (radii[1] - radii[0]), 20.0)
        return -np.pi * np.min(edge) ** 2 / np.sqrt(np.linalg.det(p))

    starts = [(0.2, -0.4), (0.0, -0.3), (0.5, -0.6)]
    return -min(minimize(area, s, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-7)).fun for s in starts)


def drake_region(x, f, p=None):
    """`P` with xᵀ P x ≤ 1 from RegionOfAttraction."""
    system = SymbolicVectorSystem(state=x, dynamics=f)
    options = RegionOfAttractionOptions()
    options.state_variables = x
    if p is not None:
        options.lyapunov_candidate = x @ p @ x
    options.solver_id = ClarabelSolver.id()
    v = RegionOfAttraction(system, system.CreateDefaultContext(), options)
    zero = dict.fromkeys(x, 0.0)
    return np.array([[e.Differentiate(b).Evaluate(zero) / 2 for b in x] for e in [v.Differentiate(a) for a in x]])


def indeterminates(n):
    return MathematicalProgram().NewIndeterminates(n)


def regions():
    x = indeterminates(1)
    answers["cubic.p"] = drake_region(x, [-x[0] + x[0] ** 3])

    # The oscillator in reversed time, as (q, q̇) of the usual one.
    x = indeterminates(2)
    f = lambda x: np.array([-x[1], x[0] + (x[0] ** 2 - 1) * x[1]])
    a = np.array([[0, -1], [1, -1]])
    for k, q in enumerate([np.eye(2), np.diag([1.0, 3.0]), np.array([[2.0, 0.5], [0.5, 1.0]])]):
        p = RealContinuousLyapunovEquation(a, q)
        exact = level(p, f)
        by_drake = p[0, 0] / drake_region(x, f(x), p)[0, 0]
        assert abs(by_drake - exact) < 1e-4 * exact, (by_drake, exact)
        answers[f"vdp{k}.p"] = p
        answers[f"vdp{k}.exact"] = exact
        answers[f"vdp{k}.drake"] = by_drake
    answers["vdp.largest_ellipse"] = largest_ellipse(f)
    reached = solve_ivp(lambda t, x: -f(x), [0, 60], [2, 0], method="DOP853", rtol=1e-12, atol=1e-13)
    top = lambda t, x: x[1]
    top.direction = -1
    lap = solve_ivp(lambda t, x: -f(x), [0, 14], reached.y[:, -1], method="DOP853", rtol=1e-12, atol=1e-13, events=top, dense_output=True)
    start, end = lap.t_events[0][:2]
    cycle = lap.sol(np.linspace(start, end, 201)[:-1]).T
    drake = VanDerPolOscillator.CalcLimitCycle()
    assert abs(np.max(drake[0]) - np.max(cycle[:, 0])) < 1e-3
    answers["vdp.period"] = end - start
    answers["vdp.cycle"] = cycle
    answers["vdp.largest"] = np.max(np.abs(lap.sol(np.linspace(start, end, 20001))), axis=1)


def pendulum():
    """Upright, held by LQR, with sin θ expanded to degree 3 and 5."""
    m, l, b, g = (getattr(PendulumParams(), name)() for name in ["mass", "length", "damping", "gravity"])
    inertia, weight = m * l**2, m * g * l
    a, b_matrix = np.array([[0, 1], [weight / inertia, -b / inertia]]), np.array([[0], [1 / inertia]])
    k, s = LinearQuadraticRegulator(a, b_matrix, np.diag([10.0, 1.0]), np.eye(1))
    answers["pendulum.k"], answers["pendulum.s"] = k, s
    x = indeterminates(2)
    for degree in [3, 5]:
        sine = TaylorExpand(sin(x[0]), {x[0]: 0.0}, degree)
        f = np.array([x[1], (weight * sine - b * x[1] - (k @ x)[0]) / inertia])
        number = lambda v: np.array([(e + Expression(0.0)).Evaluate(dict(zip(x, v))) for e in f])
        exact = level(s, number)
        by_drake = s[0, 0] / drake_region(x, f, s)[0, 0]
        assert abs(by_drake - exact) < 1e-4 * exact, (by_drake, exact)
        answers[f"pendulum.expanded{degree}"] = exact
        answers[f"pendulum.expanded{degree}_drake"] = by_drake
    limit = 0.4 * weight
    answers["pendulum.limit"] = limit
    clip = lambda u: np.clip(u, -limit, limit)
    answers["pendulum.linear_clipped"] = level(
        s, lambda x: np.array([x[1], (weight * (x[0] - x[0] ** 3 / 6) - b * x[1] + clip(-(k @ x)[0])) / inertia])
    )


def cart_pole():
    """Balanced by LQR, with the rates expanded to degree 3."""
    mc, mp, l, g = 10.0, 1.0, 0.5, 9.81
    x = indeterminates(4)
    s, c = -sin(x[1]), -cos(x[1])
    u = indeterminates(1)[0]
    full = [
        x[2],
        x[3],
        (u + mp * s * (l * x[3] ** 2 + g * c)) / (mc + mp * s**2),
        (-u * c - mp * l * x[3] ** 2 * c * s - (mc + mp) * g * s) / (l * (mc + mp * s**2)),
    ]
    zero = {**dict.fromkeys(x, 0.0), u: 0.0}
    a = np.array([[(e + Expression(0.0)).Differentiate(v).Evaluate(zero) for v in x] for e in full])
    b = np.array([[(e + Expression(0.0)).Differentiate(u).Evaluate(zero)] for e in full])
    k, s_matrix = LinearQuadraticRegulator(a, b, np.diag([10.0, 10.0, 1.0, 1.0]), np.eye(1))
    closed = [(e + Expression(0.0)).Substitute({u: -(k @ x)[0]}) for e in full]
    f = [TaylorExpand(e, dict.fromkeys(x, 0.0), 3) for e in closed]
    f = [Polynomial(e, x).RemoveTermsWithSmallCoefficients(1e-9).ToExpression() for e in f]
    answers["cart_pole.k"], answers["cart_pole.s"] = k, s_matrix
    # RegionOfAttraction takes many minutes with four states. The same condition with a multiplier of degree 2, in
    # variables z with V = scale · |z|².
    prog = MathematicalProgram()
    z = prog.NewIndeterminates(4)
    scale = 0.35
    t = np.linalg.inv(np.linalg.cholesky(s_matrix / scale)).T
    back = np.linalg.inv(t)
    f = [Polynomial(e.Substitute(dict(zip(x, t @ z))), z) for e in f]
    change = 0
    for i in range(4):
        for j in range(4):
            change += Polynomial(2 * z[i] * back[i, j], z) * f[j]
    change = change.RemoveTermsWithSmallCoefficients(1e-10)
    rho = prog.NewContinuousVariables(1)[0]
    multiplier = prog.NewFreePolynomial(Variables(z), 2)
    length = z @ z
    prog.AddSosConstraint(Polynomial(length**2 * (length - rho), z) - multiplier * change)
    prog.AddLinearCost(-rho)
    answers["cart_pole.level"] = -scale * solve(prog, both=0).get_optimal_cost()


def common():
    family = [np.array([[-1, 0.5], [-3, -1]]), np.array([[-1, 0.1], [-10, -1]])]
    for i in range(2):
        v = rng.normal(size=(2, 2))
        if i == 0:
            family.append(-np.eye(2) + 0.2 * v)
    prog = MathematicalProgram()
    p = prog.NewSymmetricContinuousVariables(2)
    prog.AddPositiveSemidefiniteConstraint(p - np.eye(2))
    for a in family:
        prog.AddPositiveSemidefiniteConstraint(-a.T @ p - p @ a - np.eye(2))
    prog.AddLinearCost(np.trace(p))
    answers["common.a"] = np.array(family)
    answers["common.p"] = solve(prog).GetSolution(p).astype(float)

    # One gain for two motors, with Q = P⁻¹ and Y = K Q.
    a = np.array([[0, 1], [9.81, 0]])
    prog = MathematicalProgram()
    q, y, w = prog.NewSymmetricContinuousVariables(2), prog.NewContinuousVariables(1, 2), prog.NewContinuousVariables(1, 1)
    prog.AddPositiveSemidefiniteConstraint(q - np.eye(2))
    prog.AddPositiveSemidefiniteConstraint(np.block([[w, y], [y.T, q]]))
    for strength in [1.0, 0.5]:
        b = np.array([[0], [strength]])
        prog.AddPositiveSemidefiniteConstraint(-(a @ q + q @ a.T - b @ y - y.T @ b.T) - np.eye(2))
    prog.AddLinearCost(np.trace(q) + w[0, 0])
    result = solve(prog)
    q, y = result.GetSolution(q).astype(float), result.GetSolution(y).astype(float)
    answers["feedback.k"] = y @ np.linalg.inv(q)
    answers["feedback.cost"] = result.get_optimal_cost()


def global_pendulum():
    """The largest ε in the notes' conditions for the damped pendulum. A larger one is a faster proof."""
    parameters = PendulumParams()
    m, l, b, g = (getattr(parameters, name)() for name in ["mass", "length", "damping", "gravity"])
    prog = MathematicalProgram()
    s, c, w = x = prog.NewIndeterminates(3)
    f = [c * w, -s * w, (-b * w - m * g * l * s) / (m * l**2)]
    away = (x - [0, 1, 0]) @ (x - [0, 1, 0])
    v = prog.NewFreePolynomial(Variables(x), 2).ToExpression()
    multiplier = prog.NewFreePolynomial(Variables(x), 2).ToExpression()
    epsilon = prog.NewContinuousVariables(1)[0]
    prog.AddSosConstraint(v - 1e-4 * away)
    prog.AddSosConstraint(-v.Jacobian(x) @ f - multiplier * (s**2 + c**2 - 1) - epsilon * away * s**2)
    prog.AddLinearConstraint(v.Substitute({s: 0, c: 1, w: 0}) == 0)
    prog.AddLinearConstraint(v.Substitute({s: 1, c: 0, w: 0}) == m * g * l)
    prog.AddLinearCost(-epsilon)
    # No strict interior: V̇ = 0 also at the top.
    answers["global_pendulum.epsilon"] = -solve(prog, both=1e-3, tolerance=1e-7).get_optimal_cost()


def outer():
    """The notes' set around the region of attraction of the cubic system, as they have it, with Ḃ ≤ 0.1 x², and with Ḃ ≤ 0.

    The notes say that they ask for a strictly negative Ḃ, but their sign allows a positive one. A strict one is not possible,
    because Ḃ = 0 at the equilibria ±1.
    """
    for name, slack in [("notes", 0.1), ("exact", 0.0)]:
        prog = MathematicalProgram()
        x = prog.NewIndeterminates(1)[0]
        b = prog.NewEvenDegreeFreePolynomial(Variables([x]), 4)
        change = b.Differentiate(x) * Polynomial(-x + x**3)
        prog.AddSosConstraint(Polynomial(slack * x**2, [x]) - change)
        prog.AddLinearConstraint(b.EvaluatePartial({x: 0}).ToExpression() == 0.1)
        w = prog.NewEvenDegreeSosPolynomial(Variables([x]), 4)[0]
        prog.AddSosConstraint(w - b - Polynomial(1.0))
        prog.AddLinearCost(w.Integrate(x, -2, 2).ToExpression())
        result = solve(prog, both=1e-3, tolerance=1e-9)
        answers[f"outer.{name}"] = result.get_optimal_cost()
        if slack == 0.0:
            continue
        found = result.GetSolution(b).ToExpression()
        answers[f"outer.{name}_edge"] = brentq(lambda t: found.Evaluate({x: t}), 0.5, 2)


for part in [random_sdps, lowest_values, regions, pendulum, cart_pole, common, global_pendulum, outer]:
    part()
answers.save(tolerance=1e-5)
