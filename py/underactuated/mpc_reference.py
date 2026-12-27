"""Plans, policies, sets and minimum times for linear systems with limits, by Drake and SciPy.

Drake solves each problem in its direct transcription (states and inputs are unknowns) with Clarabel.
"""
import numpy as np
from common import Answers
from pydrake.all import ClarabelSolver, HPolyhedron, MathematicalProgram, SolutionResult, SolverOptions
from scipy.linalg import solve_discrete_are
from scipy.spatial import HalfspaceIntersection

rng = np.random.default_rng(3)
answers = Answers("mpc", __file__)


def options(tolerance):
    result = SolverOptions()
    for name in ("tol_gap_abs", "tol_gap_rel", "tol_feas"):
        result.SetOption(ClarabelSolver.id(), name, tolerance)
    return result


def best(prog):
    """The solution, or None if there is none. Anything in between is an error, not an answer."""
    # The tightest one that Clarabel can do. If a set is thin, the last digits are out of reach.
    for tolerance in (1e-12, 1e-10, 1e-9):
        result = ClarabelSolver().Solve(prog, None, options(tolerance))
        if result.get_solution_result() != SolutionResult.kSolverSpecificError:
            break
    if result.get_solution_result() == SolutionResult.kInfeasibleConstraints:
        return None
    assert result.is_success(), result.get_solution_result()
    return result


def box(limits):
    limits = np.atleast_1d(np.asarray(limits, dtype=float))
    n = len(limits)
    return np.vstack([np.eye(n), -np.eye(n)]), np.r_[limits, limits]


def program(a, b, states, inputs, steps, end=None, start=None):
    """The model and the limits. A set is a pair (G, h)."""
    prog = MathematicalProgram()
    n, m = b.shape
    x, u = prog.NewContinuousVariables(n, steps + 1), prog.NewContinuousVariables(m, steps)
    if start is not None:
        prog.AddBoundingBoxConstraint(start, start, x[:, 0])
    sets = [(states, x[:, k]) for k in range(steps)] + [(inputs, u[:, k]) for k in range(steps)]
    for allowed, variables in sets + [(end, x[:, steps])]:
        if allowed is not None:
            g, h = allowed
            prog.AddLinearConstraint(g, np.full(len(h), -np.inf), h, variables)
    for k in range(steps):
        prog.AddLinearEqualityConstraint(
            np.hstack([a, b, -np.eye(n)]), np.zeros(n), np.r_[x[:, k], u[:, k], x[:, k + 1]]
        )
    return prog, x, u


def plan(t, start):
    prog, x, u = program(t["a"], t["b"], t["states"], t["inputs"], t["steps"], t["end"], start)
    for k in range(t["steps"]):
        prog.AddQuadraticErrorCost(t["error"], np.zeros(len(start)), x[:, k])
        prog.AddQuadraticErrorCost(t["effort"], np.zeros(len(u)), u[:, k])
    prog.AddQuadraticErrorCost(t["last"], np.zeros(len(start)), x[:, -1])
    result = best(prog)
    if result is None:
        return None
    return result.GetSolution(u), result.GetSolution(x), result.get_optimal_cost()


def write(name, t):
    for key, value in t.items():
        if isinstance(value, tuple):
            answers[f"{name}.{key}.g"], answers[f"{name}.{key}.h"] = value
        else:
            answers[f"{name}.{key}"] = value


def integrator(dt, exact=True):
    return np.array([[1, dt], [0, 1.0]]), np.array([[dt**2 / 2 if exact else 0], [dt]])


def policies():
    """The first input for random states. These also judge the explicit policy."""
    a, b = integrator(1.0)
    cart = dict(a=a, b=b, error=np.eye(2), effort=np.eye(1), last=2 * np.eye(2),
                states=box([5, 2]), inputs=box(1), end=box([2, 1]), steps=4)
    a = np.array([[1.2, 0.5], [-0.3, 0.9]])
    b = np.array([[1.0, 0.2], [0.1, 0.7]])
    pair = dict(a=a, b=b, error=np.diag([1, 2.0]), effort=np.diag([0.5, 1.0]), last=np.eye(2),
                states=box([4, 4]), inputs=box([1, 0.5]), end=box([3, 3]), steps=2)
    for name, t in (("cart", cart), ("pair", pair)):
        write(name, t)
        starts, firsts, costs, impossible = [], [], [], []
        while len(starts) < 80 or len(impossible) < 20:
            start = rng.uniform(-t["states"][1][:2], t["states"][1][:2])
            answer = plan(t, start)
            if answer is not None and len(starts) < 80:
                starts.append(start)
                firsts.append(answer[0][:, 0])
                costs.append(answer[2])
            elif answer is None and len(impossible) < 20:
                impossible.append(start)
        answers.update({f"{name}.starts": starts, f"{name}.firsts": firsts,
                        f"{name}.costs": costs, f"{name}.impossible": impossible})


def invariant(a, b, error, effort, states, inputs):
    """The invariant set of the LQR, from its limits after 0 to 400 steps, all at once."""
    last = solve_discrete_are(a, b, error, effort)
    gain = np.linalg.solve(effort + b.T @ last @ b, b.T @ last @ a)
    g = np.vstack([states[0], -inputs[0] @ gain])
    h = np.r_[states[1], inputs[1]]
    rows, power = [], np.eye(len(a))
    for _ in range(401):
        rows.append(g @ power)
        power = (a - b @ gain) @ power
    everything = np.vstack(rows)
    keep = np.linalg.norm(everything, axis=1) > 1e-9
    halfspaces = np.hstack([everything, -np.tile(h, 401)[:, None]])[keep]
    corners = HalfspaceIntersection(halfspaces, np.zeros(len(a))).intersections
    corners = corners[np.all(np.isfinite(corners), axis=1)]
    small = HPolyhedron(everything[keep], np.tile(h, 401)[keep]).ReduceInequalities()
    return last, gain, (small.A(), small.b()), corners


def around(corners):
    """Without those that are there twice, counterclockwise."""
    unique = []
    for corner in corners:
        if all(np.abs(corner - other).max() > 1e-6 for other in unique):
            unique.append(corner)
    return np.array(sorted(unique, key=lambda c: np.arctan2(c[1], c[0])))


def sets():
    for name, (a, b), reach, push, effort in (
        ("slow", integrator(0.1), [5, 1], 1, 0.5),
        ("jump", integrator(1.0), [5, 2], 0.5, 1.0),
        ("spiral", (np.array([[1.1, 0.4], [-0.4, 1.0]]), np.array([[0.1], [1.0]])), [3, 3], 1, 1.0),
    ):
        t = dict(a=a, b=b, error=np.eye(2), effort=np.eye(1) * effort, states=box(reach), inputs=box(push))
        if name == "spiral":
            t["inputs"][1][1] = 0.6  # Less in the other direction.
        write(name, t)
        last, gain, _, corners = invariant(a, b, *list(t.values())[2:])
        answers.update({f"{name}.last": last, f"{name}.gain": gain, f"{name}.corners": around(corners)})
        # The states from which 60 steps are possible, seen from 16 directions. More steps change nothing.
        far = {}
        for steps in (60, 90):
            prog, x, _ = program(a, b, t["states"], t["inputs"], steps, t["states"])
            far[steps] = []
            for angle in np.arange(16) * np.pi / 8:
                side = np.array([np.cos(angle), np.sin(angle)])
                cost = prog.AddLinearCost(-side, x[:, 0])
                far[steps].append(-best(prog).get_optimal_cost())
                prog.RemoveCost(cost)
        assert np.abs(np.subtract(far[60], far[90])).max() < 1e-7
        answers[f"{name}.controllable"] = far[90]

    # Drake's polytopes: what is left of a random one after taking away a box, and its largest ball.
    g = rng.normal(size=(9, 3))
    big = HPolyhedron(np.vstack([g, box([3, 3, 3])[0]]), np.r_[np.full(9, 2.0), np.full(6, 3.0)])
    small = HPolyhedron(*box([0.3, 0.1, 0.2]))
    rest = big.PontryaginDifference(small)
    center = rest.ChebyshevCenter()
    radius = np.min((rest.b() - rest.A() @ center) / np.linalg.norm(rest.A(), axis=1))
    directions = rng.normal(size=(10, 3))
    reach = []
    for side in directions:
        prog = MathematicalProgram()
        x = prog.NewContinuousVariables(3)
        rest.AddPointInSetConstraints(prog, x)
        prog.AddLinearCost(-side, x)
        reach.append(-best(prog).get_optimal_cost())
    answers.update({"rest.g": big.A(), "rest.h": big.b(), "rest.radius": radius,
                    "rest.directions": directions, "rest.reach": reach,
                    "rest.sides": len(rest.ReduceInequalities(tol=1e-9).b())})


def fewest(a, b, push, start, guess):
    """The smallest number of steps to 0, by trying one after the other."""
    def possible(steps):
        prog, x, _ = program(a, b, None, box(push), steps, None, start)
        prog.AddBoundingBoxConstraint(0, 0, x[:, -1])
        return best(prog) is not None

    steps = guess
    while possible(steps):
        steps -= 1
    while not possible(steps):
        steps += 1
    return steps


def minimum_times():
    # The example of the notes: 0.01 s with Euler's method, from (-2, 0).
    answers["brick.steps"] = fewest(*integrator(0.01, exact=False), [1], [-2, 0], 283)
    starts = [(-2, 0), (1, 1), (0.3, -1.5), (-1, 2), (4, -0.5)]
    answers["cart_times.starts"] = starts
    answers["cart_times.steps"] = [fewest(*integrator(0.05), [1], start, 40) for start in starts]
    a = np.array([[0.95, 0.2, 0], [-0.2, 0.95, 0.1], [0, 0, 1.02]])
    b = np.array([[0, 0.05], [0.1, 0], [0.02, 0.1]])
    starts = [(1, 0, 0), (-1, 0.5, 0.4), (0.5, 2, -0.8)]
    answers.update({"three.a": a, "three.b": b, "three.starts": starts,
                    "three.steps": [fewest(a, b, [1, 0.5], start, 10) for start in starts]})


def closed_loop():
    """A cart that rolls towards a wall, with and without a demand on the end of each plan."""
    a, b = integrator(1.0)
    # The wall is at 0.2, just behind the target.
    states, inputs = (box([10, 3])[0], np.array([0.2, 3, 10, 3])), box(0.5)
    error, effort = np.diag([1, 0.1]), np.eye(1) * 0.1
    last, _, terminal, _ = invariant(a, b, error, effort, states, inputs)
    common = dict(a=a, b=b, error=error, effort=effort, last=last, states=states, inputs=inputs, steps=3)
    write("wall", common)
    start = np.array([-5.0, 1.0])
    answers["wall.start"] = start
    for name, end in (("careless", states), ("careful", terminal)):
        x, path = start, []
        for _ in range(12):
            answer = plan(common | dict(end=end), x)
            if answer is None:
                break
            x = a @ x + b @ answer[0][:, 0]
            path.append(x)
        print(name, "gets through", len(path), "of 12 steps")
        assert (len(path) == 12) == (name == "careful")
        answers[f"wall.{name}"] = path


policies()
sets()
minimum_times()
closed_loop()
print({k: v for k, v in answers.items() if k.endswith("steps") or k == "rest.sides"})
answers.save()
