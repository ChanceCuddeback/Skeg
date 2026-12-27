"""Trajectory optimization according to Drake: collocation, transcription, minimum snap, and flat quadrotors.

    python trajopt_reference.py            writes tests/reference/trajopt.txt
    python trajopt_reference.py --check    compares it with fresh answers

The problems are those of the notebooks trajopt/{dircol,double_integrator,perching} and acrobot/flatness of
the notes, with tighter tolerances. Two things differ from the notebook on the perching glider:

* Its plant writes the answer into a view of its own state (`sdot = GliderState(s[:])`), so the pitch has already
  become the pitch rate when the forces are resolved. Here it is a copy, which gives the equations in the text.
* With those equations, the glider cannot reach the perch within the given limits of the elevator: neither SNOPT nor
  IPOPT finds a feasible point. The limits seem to be meant for the other sign of the pitch. Here they are mirrored.
"""

import math

import numpy as np
from common import Answers
from pydrake.all import (
    ClarabelSolver,
    DirectCollocation,
    DirectCollocationConstraint,
    DirectTranscription,
    IpoptSolver,
    LinearSystem,
    MathematicalProgram,
    MultibodyPlant,
    Parser,
    PiecewisePolynomial,
    RollPitchYaw,
    RotationMatrix,
    SnoptSolver,
    SolverOptions,
    LeafSystem_,
    TemplateSystem,
    namedview,
)
from pydrake.polynomial import Polynomial
from pydrake.examples import AcrobotPlant, PendulumPlant, QuadrotorPlant
from underactuated import ConfigureParser
from underactuated.quadrotor2d import Quadrotor2D

rng = np.random.default_rng(1)
answers = Answers("trajopt", __file__)


def cart_pole():
    plant = MultibodyPlant(0.0)
    parser = Parser(plant)
    ConfigureParser(parser)
    parser.AddModelsFromUrl("package://underactuated/models/cartpole.urdf")
    plant.Finalize()
    return plant


CART_POLE = cart_pole()
CART_PORT = CART_POLE.get_actuation_input_port().get_index()


# --- The glider, copied from trajopt/perching.ipynb of the notes (Russ Tedrake, BSD license) ---

GliderState = namedview(
    "GliderState", ["x", "z", "pitch", "elevator", "xdot", "zdot", "pitchdot"]
)

@TemplateSystem.define("GliderPlant_")
def GliderPlant_(T):
    class Impl(LeafSystem_[T]):
        def _construct(self, converter=None):
            LeafSystem_[T].__init__(self, converter)
            # one inputs (elevator_velocity)
            self.DeclareVectorInputPort("elevatordot", 1)
            state_index = self.DeclareContinuousState(7)
            # seven outputs (full state)
            self.DeclareStateOutputPort("state", state_index)
            self.DeclareVectorOutputPort("forces", 2, self.OutputForces)

            # parameters based on Rick Cory's "R1 = no dihedral" model.
            self.Sw = 0.0885  # surface area of wing + fuselage + tail.
            self.Se = 0.0147  # surface area of elevator.
            self.lw = 0  # horizontal offset of wing center.
            self.le = 0.022  # elevator aerodynamic center from hinge.
            # self.lh = 0.317  # elevator hinge.
            self.lh = 0.27  # elevator hinge.
            self.inertia = 0.0015  # body inertia.
            self.m = 0.08  # body mass.
            self.rho = 1.204  # air density (kg/m^3).
            self.gravity = 9.81  # gravity

            # TODO(russt): Declare elevator constraints:
            self.elevator_lower_limit = -0.9473
            self.elevator_upper_limit = 0.4463

        def _construct_copy(self, other, converter=None):
            Impl._construct(self, converter=converter)

        def ComputeForces(self, context):
            s = GliderState(
                context.get_mutable_continuous_state_vector().CopyToVector()
            )
            elevatordot = self.EvalVectorInput(context, 0)[0]

            eps = 1e-10
            xwdot = s.xdot + self.lw * s.pitchdot * np.sin(s.pitch)
            zwdot = s.zdot + self.lw * s.pitchdot * np.cos(s.pitch)
            vw = np.sqrt(zwdot**2 + xwdot**2 + eps)
            fw = (
                -self.rho
                * self.Sw
                * (np.sin(s.pitch) * xwdot + np.cos(s.pitch) * zwdot)
                * vw
            )

            e = s.pitch + s.elevator
            edot = s.pitchdot + elevatordot
            xedot = (
                s.xdot
                + self.lh * s.pitchdot * np.sin(s.pitch)
                + self.le * edot * np.sin(e)
            )
            zedot = (
                s.zdot
                + self.lh * s.pitchdot * np.cos(s.pitch)
                + self.le * edot * np.cos(e)
            )
            ve = np.sqrt(zedot**2 + xedot**2 + eps)
            fe = -self.rho * self.Se * (np.sin(e) * xedot + np.cos(e) * zedot) * ve

            return fw, fe

        def DoCalcTimeDerivatives(self, context, derivatives):
            s = GliderState(
                context.get_mutable_continuous_state_vector().CopyToVector()
            )
            elevatordot = self.EvalVectorInput(context, 0)[0]
            e = s.pitch + s.elevator
            fw, fe = self.ComputeForces(context)

            sdot = GliderState(s[:].copy())
            sdot[0:3] = s[4:7]
            sdot.elevator = elevatordot
            sdot.xdot = (fw * np.sin(s.pitch) + fe * np.sin(e)) / self.m
            sdot.zdot = (fw * np.cos(s.pitch) + fe * np.cos(e)) / self.m - self.gravity
            sdot.pitchdot = (
                fw * self.lw + fe * (self.lh * np.cos(s.elevator) + self.le)
            ) / self.inertia
            derivatives.get_mutable_vector().SetFromVector(sdot[:])

        def OutputForces(self, context, output):
            fw, fe = self.ComputeForces(context)
            output.SetFromVector([fw, fe])

    return Impl


GliderPlant = GliderPlant_[None]  # Default instantiation

# --- Until here ---


def snopt():
    options = SolverOptions()
    for name, value in [
        ("Major optimality tolerance", 1e-9),
        ("Major feasibility tolerance", 1e-10),
        ("Minor feasibility tolerance", 1e-10),
        ("Major iterations limit", 3000),
        ("Iterations limit", 200000),
    ]:
        options.SetOption(SnoptSolver.id(), name, value)
    return SnoptSolver(), options


def ipopt():
    options = SolverOptions()
    for name, value in [
        ("tol", 1e-10),
        ("constr_viol_tol", 1e-10),
        ("acceptable_tol", 1e-10),
        ("bound_relax_factor", 0.0),
        ("max_iter", 3000),
    ]:
        options.SetOption(IpoptSolver.id(), name, value)
    return IpoptSolver(), options


# --- Collocation ------------------------------------------------------------------------------------------------


def swing_up(plant, port, knots, steps, start, goal, limit, time_cost, guess):
    context = plant.CreateDefaultContext()
    options = {} if port is None else {"input_port_index": port}
    dircol = DirectCollocation(plant, context, knots, *steps, **options)
    prog = dircol.prog()
    dircol.AddEqualTimeIntervalsConstraints()
    u = dircol.input()
    if limit:
        dircol.AddConstraintToAllKnotPoints(u[0] <= limit)
        dircol.AddConstraintToAllKnotPoints(u[0] >= -limit)
    prog.AddBoundingBoxConstraint(start, start, dircol.initial_state())
    prog.AddBoundingBoxConstraint(goal, goal, dircol.final_state())
    dircol.AddRunningCost(10 * u[0] ** 2)
    if time_cost:
        dircol.AddFinalCost(dircol.time())
    dircol.SetInitialTrajectory(PiecewisePolynomial(), PiecewisePolynomial.FirstOrderHold(*guess))
    return dircol


def pendulum():
    a, b = np.zeros(2), np.array([np.pi, 0])
    return swing_up(PendulumPlant(), None, 21, (0.05, 0.5), a, b, 3.0, False, ([0, 4], np.column_stack((a, b))))


def acrobot():
    a, b = np.zeros(4), np.array([np.pi, 0, 0, 0])
    way = np.column_stack((a, [0.35, -0.71, 2.63, -5.34], [-1.19, 0.77, -6.87, 15.17], [1.12, 2.48, 5.99, -3.22], b))
    return swing_up(AcrobotPlant(), None, 21, (0.05, 0.2), a, b, 8.0, True, ([0, 0.2, 1.4, 2, 4], way))


def cart_pole_swing():
    a, b = np.zeros(4), np.array([0, np.pi, 0, 0])
    return swing_up(CART_POLE, CART_PORT, 21, (0.1, 0.4), a, b, None, True, ([0, 4], np.column_stack((a, b))))


def perching(knots, guess):
    glider = GliderPlant()
    dircol = DirectCollocation(glider, glider.CreateDefaultContext(), knots, 0.5 / knots, 2.0 / knots)
    prog = dircol.prog()
    dircol.AddEqualTimeIntervalsConstraints()
    u, s, end = dircol.input(), dircol.state(), dircol.final_state()
    start = np.array([-3.5, 0.1, 0, 0, 7.0, 0, 0])
    prog.AddBoundingBoxConstraint(start, start, dircol.initial_state())
    low = np.array([0, 0, -1.0, -np.inf, -2, -2, -np.inf])
    high = np.array([0, 0, -np.pi / 6, np.inf, 2, 2, np.inf])
    prog.AddBoundingBoxConstraint(low, high, end)
    for variable, lower, upper in [
        (u[0], -13, 13),
        (s[0], -3.5, 1),
        (s[1], -1, 1),
        (s[2], -np.pi / 2, np.pi / 2),
        (s[3], -0.4463, 0.9473),
    ]:
        dircol.AddConstraintToAllKnotPoints(variable >= lower)
        dircol.AddConstraintToAllKnotPoints(variable <= upper)
    dircol.AddRunningCost(100 * u[0] ** 2)
    goal = np.array([0, 0, -np.pi / 4, 0, 0, 0, 0])
    prog.AddQuadraticErrorCost(np.diag([10.0, 10, 1, 10, 1, 1, 1]), goal, end)
    if guess is None:
        dircol.SetInitialTrajectory(
            PiecewisePolynomial(), PiecewisePolynomial.FirstOrderHold([0, 0.8], np.column_stack((start, goal)))
        )
    else:
        dircol.SetInitialTrajectory(*guess)
    return dircol


def solve(name, dircol, start=None):
    """SNOPT finds an optimum, and IPOPT has to agree that it is one."""
    prog = dircol.prog()
    solver, options = snopt()
    first = solver.Solve(prog, start, options)
    x = first.GetSolution(prog.decision_variables())
    solver, options = ipopt()
    options.SetOption(IpoptSolver.id(), "mu_init", 1e-7)
    options.SetOption(IpoptSolver.id(), "bound_push", 1e-9)
    options.SetOption(IpoptSolver.id(), "bound_frac", 1e-9)
    options.SetOption(IpoptSolver.id(), "warm_start_init_point", "yes")
    result = solver.Solve(prog, x, options)
    a, b = first.get_optimal_cost(), result.get_optimal_cost()
    print(f"{name}: SNOPT {first.get_solver_details().info} {a:.12g}, IPOPT {result.get_solver_details().status} {b:.12g}")
    assert result.is_success() and abs(a - b) < 1e-6 * abs(b), name
    return result


def save(name, dircol, result):
    answers[f"{name}.cost"] = result.get_optimal_cost()
    answers[f"{name}.times"] = dircol.GetSampleTimes(result)
    answers[f"{name}.states"] = dircol.GetStateSamples(result).T
    answers[f"{name}.inputs"] = dircol.GetInputSamples(result).T


for name, dircol in [("pendulum", pendulum()), ("cart_pole", cart_pole_swing()), ("acrobot", acrobot())]:
    save(name, dircol, solve(name, dircol))
coarse = perching(25, None)
result = solve("glider25", coarse)
save("glider25", coarse, result)
fine = perching(41, (coarse.ReconstructInputTrajectory(result), coarse.ReconstructStateTrajectory(result)))
save("glider", fine, solve("glider", fine))


def defects(name, plant, port, n, scale):
    """What Drake's collocation constraint says about random segments."""
    options = {} if port is None else {"input_port_index": port}
    constraint = DirectCollocationConstraint(plant, plant.CreateDefaultContext(), **options)
    for i in range(4):
        h = rng.uniform(0.05, 0.3)
        x, u = rng.uniform(-1, 1, (2, n)) * scale, rng.uniform(-3, 3, 2)
        answers[f"defect.{name}{i}.z"] = np.concatenate((x[0], u[:1], x[1], u[1:], [h]))
        answers[f"defect.{name}{i}"] = constraint.Eval(np.concatenate(([h], x[0], x[1], u)))


defects("pendulum", PendulumPlant(), None, 2, [3, 5])
defects("cart_pole", CART_POLE, CART_PORT, 4, [1, 3, 3, 6])
defects("acrobot", AcrobotPlant(), None, 4, [3, 3, 5, 5])
glider = GliderPlant()
defects("glider", glider, None, 7, [1, 1, 1, 0.5, 7, 3, 4])
context = glider.CreateDefaultContext()
for i in range(8):
    x, u = rng.uniform(-1, 1, 7) * [3, 1, 1.5, 0.9, 7, 7, 5], rng.uniform(-13, 13, 1)
    glider.get_input_port(0).FixValue(context, u)
    context.SetContinuousState(x)
    answers[f"rates{i}.x"], answers[f"rates{i}.u"] = x, u
    answers[f"rates{i}"] = glider.EvalTimeDerivatives(context).CopyToVector()


# --- The double integrator ---------------------------------------------------------------------------------------


def clarabel(prog):
    options = SolverOptions()
    for name in ["tol_gap_abs", "tol_gap_rel", "tol_feas"]:
        options.SetOption(ClarabelSolver.id(), name, 1e-11)
    result = ClarabelSolver().Solve(prog, None, options)
    assert result.is_success()
    return result


# The least effort in 283 steps of 0.01 s, as in the notebook.
dt = 0.01
a = np.array([[1, dt], [0, 1]])
brick = LinearSystem(a, np.array([[0], [dt]]), np.eye(2), np.zeros((2, 1)), dt)
dirtran = DirectTranscription(brick, brick.CreateDefaultContext(), 284)
dirtran.prog().AddBoundingBoxConstraint([-2, 0], [-2, 0], dirtran.initial_state())
dirtran.prog().AddBoundingBoxConstraint([0, 0], [0, 0], dirtran.final_state())
dirtran.AddConstraintToAllKnotPoints(dirtran.input()[0] <= 1)
dirtran.AddConstraintToAllKnotPoints(dirtran.input()[0] >= -1)
dirtran.AddRunningCost(dirtran.input()[0] ** 2)
result = clarabel(dirtran.prog())
answers["effort.cost"] = result.get_optimal_cost()
answers["effort.inputs"] = dirtran.GetInputSamples(result)[0, :-1]

# The sums of 1-norms and of infinity-norms: 40 steps of 0.1 s with a zero-order hold.
dt, steps = 0.1, 40
a, b = np.array([[1, dt], [0, 1]]), np.array([dt * dt / 2, dt])
for name in ["one", "infinity", "two"]:
    prog = MathematicalProgram()
    x = prog.NewContinuousVariables(steps + 1, 2)
    u = prog.NewContinuousVariables(steps)
    prog.AddBoundingBoxConstraint([-2, 0], [-2, 0], x[0])
    for k in range(steps):
        prog.AddLinearEqualityConstraint(x[k + 1] - a @ x[k] - b * u[k], [0, 0])
        prog.AddBoundingBoxConstraint(-1, 1, u[k])
        prog.AddBoundingBoxConstraint(-0.9, 0.9, x[k + 1, 1])
    # Weights 1 and 0.5 on the state, 0.3 on the input, and 5 times those of the state at the end.
    for k in range(steps + 1):
        w = np.array([1, 0.5]) * (5 if k == steps else 1)
        sizes = [w[0] * x[k, 0], w[1] * x[k, 1]]
        if name == "two":
            prog.AddQuadraticCost(w[0] * x[k, 0] ** 2 + w[1] * x[k, 1] ** 2)
            if k < steps:
                prog.AddQuadraticCost(0.3 * u[k] ** 2)
            continue
        slack = prog.NewContinuousVariables(2 if name == "one" else 1)
        prog.AddLinearCost(sum(slack))
        for i, size in enumerate(sizes):
            prog.AddLinearConstraint(slack[i % len(slack)] >= size)
            prog.AddLinearConstraint(slack[i % len(slack)] >= -size)
        if k < steps:
            slack = prog.NewContinuousVariables(1)
            prog.AddLinearCost(slack[0])
            prog.AddLinearConstraint(slack[0] >= 0.3 * u[k])
            prog.AddLinearConstraint(slack[0] >= -0.3 * u[k])
    result = clarabel(prog)
    answers[f"norm.{name}.cost"] = result.get_optimal_cost()
    answers[f"norm.{name}.states"] = result.GetSolution(x)

# The shortest time by collocation: 2 sqrt(2) s if there were a knot at the switch.
system = LinearSystem(np.array([[0.0, 1], [0, 0]]), np.array([[0.0], [1]]), np.eye(2), np.zeros((2, 1)))
for knots in [40, 41]:
    dircol = DirectCollocation(system, system.CreateDefaultContext(), knots, 0.001, 10 / knots)
    prog = dircol.prog()
    prog.AddBoundingBoxConstraint([-2, 0], [-2, 0], dircol.initial_state())
    prog.AddBoundingBoxConstraint([0, 0], [0, 0], dircol.final_state())
    dircol.AddConstraintToAllKnotPoints(dircol.input()[0] <= 1)
    dircol.AddConstraintToAllKnotPoints(dircol.input()[0] >= -1)
    dircol.AddEqualTimeIntervalsConstraints()
    dircol.AddFinalCost(dircol.time())
    result = solve(f"fastest{knots}", dircol)
    answers[f"fastest{knots}"] = result.get_optimal_cost()


# --- Smooth paths ------------------------------------------------------------------------------------------------


def smooth(breaks, pins, dims, degree, continuity, order):
    """Least integral of the squared derivative of this order, with Drake's polynomials for the pins."""
    prog = MathematicalProgram()
    pieces = [prog.NewContinuousVariables(dims, degree + 1) for _ in breaks[1:]]

    def row(t, derivative):
        return np.array(
            [math.perm(n, derivative) * t ** (n - derivative) if n >= derivative else 0 for n in range(degree + 1)]
        )

    for left, right, h in zip(pieces, pieces[1:], np.diff(breaks)):
        for d in range(continuity + 1):
            prog.AddLinearEqualityConstraint(left @ row(h, d) - right @ row(0, d), np.zeros(dims))
    for t, d, value in pins:
        k = min(np.searchsorted(breaks, t, side="right") - 1, len(pieces) - 1)
        prog.AddLinearEqualityConstraint(pieces[k] @ row(t - breaks[k], d), np.asarray(value, dtype=float))
    # Gauss's rule is exact for these polynomials.
    nodes, weights = np.polynomial.legendre.leggauss(degree + 1)
    for piece, h in zip(pieces, np.diff(breaks)):
        rows = [row((1 + s) * h / 2, order) for s in nodes]
        q = 2 * sum(w * h / 2 * np.outer(r, r) for r, w in zip(rows, weights))
        q = (q + q.T) / 2
        for i in range(dims):
            prog.AddQuadraticCost(q, np.zeros(degree + 1), piece[i], is_convex=True)
    result = clarabel(prog)
    matrices = [
        np.array([[Polynomial(row)] for row in result.GetSolution(piece)]) for piece in pieces
    ]
    return PiecewisePolynomial(matrices, list(breaks))


still = np.zeros(2)
notes = [(0, 0, still), (0, 1, still), (0, 2, still), (1, 0, [2, 1.5]), (2, 0, [4, 1])]
notes += [(3, 0, [6, 0]), (3, 1, still), (3, 2, still)]
path = smooth(np.linspace(0, 3, 6), notes, 2, 5, 4, 5)
samples = np.linspace(0, 3, 13)
for d in range(5):
    answers[f"notes.path{d}"] = path.derivative(d).vector_values(samples).T

breaks = np.array([0, 0.8, 1.5, 2.6, 4.0])
way = np.array([[0, 0, 1, 0], [1, 0.5, 1.5, 0.4], [1.5, 2, 1, 1.2], [0, 2.5, 2, 0.8], [-1, 1, 1, 0]])
pins = [(t, 0, p) for t, p in zip(breaks, way)]
pins += [(t, d, np.zeros(4)) for t in [0, 4] for d in [1, 2, 3]]
snap = smooth(breaks, pins, 4, 7, 4, 4)
answers["snap.breaks"], answers["snap.points"] = breaks, way
samples = np.linspace(0, 4, 17)
for d in range(5):
    answers[f"snap.path{d}"] = snap.derivative(d).vector_values(samples).T

# The spline with the least acceleration is the usual cubic one.
cubic = PiecewisePolynomial.CubicWithContinuousSecondDerivatives(breaks, way.T, np.zeros((4, 1)), np.zeros((4, 1)))
answers["cubic.path0"] = cubic.vector_values(samples).T
answers["cubic.path2"] = cubic.derivative(2).vector_values(samples).T


# --- Flat quadrotors ---------------------------------------------------------------------------------------------


def difference(f, t, h=2e-3):
    """First and second derivative from seven points, to about nine digits."""
    v = [f(t + k * h) for k in range(-3, 4)]
    first = (v[6] - v[0] - 9 * (v[5] - v[1]) + 45 * (v[4] - v[2])) / (60 * h)
    second = (2 * (v[6] + v[0]) - 27 * (v[5] + v[1]) + 270 * (v[4] + v[2]) - 490 * v[3]) / (180 * h * h)
    return first, second


def flat(plant, attitude, positions, times, name):
    """States by differentiating the attitude numerically, inputs by asking the plant what they would have to be."""
    context = plant.CreateDefaultContext()
    port = plant.get_input_port(0)
    n = positions(times[0], 0).size + attitude(times[0]).size

    def acceleration(x, u):
        port.FixValue(context, u)
        context.SetContinuousState(x)
        return plant.EvalTimeDerivatives(context).CopyToVector()[n:]

    for i, t in enumerate(times):
        turn, spin = difference(attitude, t)
        x = np.concatenate((positions(t, 0), attitude(t), positions(t, 1), turn))
        wanted = np.concatenate((positions(t, 2), spin))
        m = port.size()
        rest = acceleration(x, np.zeros(m))
        gains = np.column_stack([acceleration(x, e) - rest for e in np.eye(m)])
        u, *_ = np.linalg.lstsq(gains, wanted - rest, rcond=None)
        assert np.max(np.abs(acceleration(x, u) - wanted)) < 1e-6 * (1 + np.max(np.abs(wanted)))
        answers[f"{name}{i}.x"], answers[f"{name}{i}.u"] = x, u


derivative = [path.derivative(d) for d in range(3)]
g = 9.81


def tilt(t):
    ax, az = derivative[2].value(t)[:, 0]
    return np.array([np.arctan2(-ax, az + g)])


planar_times = [0.3, 0.9, 1.5, 2.1, 2.7]
flat(Quadrotor2D(), tilt, lambda t, d: derivative[d].value(t)[:, 0], planar_times, "planar")

space = [snap.derivative(d) for d in range(3)]


def attitude(t):
    """Roll, pitch and yaw of the frame whose z axis is along the thrust and whose x axis is above the yaw."""
    z = space[2].value(t)[:3, 0] + [0, 0, g]
    z /= np.linalg.norm(z)
    yaw = space[0].value(t)[3, 0]
    side = np.cross([0, 0, 1], [np.cos(yaw), np.sin(yaw), 0])
    x = np.cross(side, z)
    x /= np.linalg.norm(x)
    rotation = RotationMatrix(np.column_stack((x, np.cross(z, x), z)))
    return RollPitchYaw(rotation).vector()


space_times = [0.4, 1.1, 2.0, 2.9, 3.6]
flat(QuadrotorPlant(), attitude, lambda t, d: space[d].value(t)[:3, 0], space_times, "space")

answers.save()
