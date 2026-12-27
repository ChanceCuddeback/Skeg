"""Walking, running, limit cycles and the zero-moment point according to Drake and SciPy.

Drake's plants give the rates and the simulations with impacts. What Drake has no function for (cycles in transverse
coordinates, the runner's map, the preview gains) is computed here with SciPy, on purpose in another way than in Rust.
"""
import numpy as np
from common import Answers
from pydrake.all import PiecewisePolynomial, ResetIntegratorFromFlags, Simulator, ZmpPlanner
from pydrake.examples import CompassGait, RimlessWheel, VanDerPolOscillator
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

rng = np.random.default_rng(4)
answers = Answers("legs", __file__)


# --- Drake's walkers ------------------------------------------------------------------------------------------------


class Walker:
    """A Drake plant with impacts, simulated as precisely as doubles allow."""

    def __init__(self, plant, **parameters):
        self.plant = plant
        self.simulator = Simulator(plant)
        self.context = self.simulator.get_mutable_context()
        # The accuracy of the context only says how well the times of impacts are found. The integrator has its own, and
        # with its default the walks below are off by 1e-8 to 1e-7.
        ResetIntegratorFromFlags(self.simulator, "runge_kutta5", 0.01)
        self.context.SetAccuracy(1e-13)
        self.simulator.get_mutable_integrator().set_target_accuracy(1e-13)
        for name, value in parameters.items():
            getattr(self.context.get_mutable_numeric_parameter(0), f"set_{name}")(value)
        if plant.num_input_ports():
            plant.get_input_port(0).FixValue(self.context, [0.0])

    def rates(self, x, u=0.0):
        if self.plant.num_input_ports():
            self.plant.get_input_port(0).FixValue(self.context, [u])
        self.context.SetContinuousState(x)
        return self.plant.EvalTimeDerivatives(self.context).CopyToVector()

    def run(self, x, times, u=0.0):
        """States and positions of the standing foot along the slope."""
        self.context.SetTime(0.0)
        self.context.SetContinuousState(x)
        self.context.SetDiscreteState(0, [0.0])
        self.context.SetAbstractState(0, self.plant.CreateDefaultContext().get_abstract_state(0).get_value())
        if self.plant.num_input_ports():
            self.plant.get_input_port(0).FixValue(self.context, [u])
        self.simulator.Initialize()
        states, feet = [], []
        for t in times:
            self.simulator.AdvanceTo(t)
            states.append(self.context.get_continuous_state_vector().CopyToVector())
            feet.append(self.context.get_discrete_state_vector().CopyToVector()[0])
        return np.array(states), np.array(feet)


OTHER = dict(mass_hip=8.0, mass_leg=3.0, length_leg=0.9, center_of_mass_leg=0.35, gravity=9.0, slope=0.07)
walkers = {"compass": Walker(CompassGait()), "other": Walker(CompassGait(), **OTHER)}
for name, walker in walkers.items():
    for i in range(3):
        x, u = rng.uniform(-1, 1, 4) * [0.6, 0.6, 3, 3], rng.uniform(-5, 5)
        answers[f"{name}{i}.x"], answers[f"{name}{i}.u"] = x, u
        answers[f"{name}{i}.rates"] = walker.rates(x, u)
        # An impact less than 1 ms away.
        slope = walker.context.get_numeric_parameter(0).slope()
        half = rng.uniform(0.15, 0.4)
        x = np.array([slope + half - 1e-4, slope - half - 1e-4, rng.uniform(1, 2), rng.uniform(-0.5, 2)])
        states, feet = walker.run(x, [2e-3], u)
        assert feet[0] > 0
        answers[f"{name}{i}.before"], answers[f"{name}{i}.after"] = x, states[0]

# The simulation of the notes: 8 s from their initial state, 10 or 11 steps.
times = np.arange(1, 17) * 0.5
states, feet = walkers["compass"].run([0, 0, 0.4, -2], times)
answers["walk.states"], answers["walk.feet"] = states, feet
torque = 0.4
states, feet = walkers["compass"].run([0, 0, 0.4, -2], times[:6], torque)
answers["pushed_walk.states"], answers["pushed_walk.feet"] = states, feet


def compass_cycle(walker):
    """The state in the middle of a step that Drake brings back after one period, the period, and all derivatives."""
    go = lambda x, t: walker.run(x, [t])[0][0]
    x, period = np.array([0.0, 0.0, 0.5, -1.9]), 0.734
    x = walker.run([0, 0, 0.4, -2], [30.0])[0][0]
    # Wait until the standing leg is upright.
    ts = np.linspace(0, 0.8, 81)
    stand = walker.run(x, ts[1:])[0][:, 0]
    k = next(i for i in range(len(stand) - 1) if stand[i] < 0 <= stand[i + 1])
    t = brentq(lambda t: go(x, t)[0], ts[k + 1], ts[k + 2], xtol=1e-13)
    x = go(x, t)

    def slopes(x, period, d=3e-5):
        columns = [(go(x + e, period) - go(x - e, period)) / (2 * d) for e in d * np.eye(4)]
        return np.array(columns).T

    for _ in range(8):
        gap = go(x, period) - x
        if np.abs(gap).max() < 1e-12:
            break
        matrix = np.zeros((5, 5))
        matrix[:4, :4] = slopes(x, period) - np.eye(4)
        matrix[:4, 4] = walker.rates(x)
        matrix[4, 0] = 1
        step = np.linalg.solve(matrix, -np.append(gap, x[0]))
        x, period = x + step[:4], period + step[4]
    assert np.abs(go(x, period) - x).max() < 1e-11
    values = np.linalg.eigvals(slopes(x, period))
    # One is 1: the direction along the cycle.
    values = sorted(values, key=lambda v: abs(v - 1))
    assert abs(values[0] - 1) < 1e-6, values
    return x, period, sorted(values[1:], key=lambda v: (-abs(v), v.imag))


x, period, values = compass_cycle(walkers["compass"])
answers["compass_cycle.middle"], answers["compass_cycle.period"] = x, period
answers["compass_cycle.multipliers"] = [[v.real, v.imag] for v in values]
print("compass gait: period", period, "multipliers", values)

# The rimless wheel. 1.1 rad/s and 5 rad/s roll on for ever, -4.8 first rolls uphill.
ALPHA = np.pi / 8
for i, (slope, angle, speed) in enumerate(
    [(0.08, 0.08 - ALPHA, 1.1), (0.08, 0.0, 5.0), (0.08, 0.0, -4.8), (0.3, 0.3 - ALPHA, 0.5)]
):
    wheel = Walker(RimlessWheel(), slope=slope)
    states, feet = wheel.run([angle, speed], np.arange(1, 9) * 0.5)
    answers[f"wheel{i}.slope"], answers[f"wheel{i}.start"] = slope, [angle, speed]
    answers[f"wheel{i}.states"], answers[f"wheel{i}.feet"] = states, feet
speed = np.sqrt(4 * 9.81 * np.sin(ALPHA) * np.sin(0.08)) / np.tan(2 * ALPHA)
rate = lambda a: np.sqrt(speed**2 + 2 * 9.81 * (np.cos(0.08 - ALPHA) - np.cos(a)))
answers["wheel_cycle.speed"] = speed
answers["wheel_cycle.period"] = quad(lambda a: 1 / rate(a), 0.08 - ALPHA, 0.08 + ALPHA, epsabs=1e-13)[0]


# --- The runner, in Cartesian coordinates all the time --------------------------------------------------------------

GRAVITY, STIFF = 9.81, 10.7 * 9.81  # per kg, with a leg of 1 m
TIGHT = dict(method="DOP853", rtol=1e-13, atol=1e-14)


def hop(height, angle, energy=1.61):
    speed = np.sqrt(2 * GRAVITY * (energy - height))
    fall = np.sqrt(2 * (height - np.cos(angle)) / GRAVITY)
    foot = speed * fall + np.sin(angle)

    def stance(t, s):
        leg = s[:2] - [foot, 0]
        length = np.hypot(*leg)
        push = STIFF * (1 - length) * leg / length
        return [s[2], s[3], push[0], push[1] - GRAVITY]

    full = lambda t, s: np.hypot(s[0] - foot, s[1]) - 1 + (t < 1e-3) * -1.0
    full.terminal, full.direction = True, 1
    down = [speed * fall, np.cos(angle), speed, -GRAVITY * fall]
    run = solve_ivp(stance, [0, 5], down, events=full, **TIGHT)
    s, t = run.y_events[0][0], run.t_events[0][0]
    rise = s[3] / GRAVITY
    assert rise > 0
    return np.array([s[1] + 0.5 * GRAVITY * rise**2, s[2], s[0] + s[2] * rise, fall + t + rise])


degrees = [(0.88, 30), (0.9, 28), (0.95, 25), (0.95, 34), (1.0, 30), (1.1, 20), (1.1, 31), (1.2, 16)]
grid = [(z, np.radians(a)) for z, a in degrees]
answers["hop.starts"] = grid
answers["hop.ends"] = [hop(*g) for g in grid]
D = 1e-4
smooth = lambda f, x: (8 * (f(x + D) - f(x - D)) - (f(x + 2 * D) - f(x - 2 * D))) / (12 * D)
answers["hop.slopes"] = [
    [smooth(lambda z: hop(z, a)[0], z), smooth(lambda a: hop(z, a)[0], a)] for z, a in grid
]
THIRTY = np.radians(30)
fixed = [brentq(lambda z: hop(z, THIRTY)[0] - z, *ends, xtol=1e-14) for ends in ((0.868, 0.89), (0.9, 0.95))]
answers["hop.fixed"] = fixed
print("runner: heights that repeat at 30 deg", fixed)


# --- Cycles in transverse coordinates -------------------------------------------------------------------------------


def orbit_lqr(f, a, b, start, period, q, r, phases, jump=None, transverse=True):
    """Costs and gains of periodic LQR in the coordinates of the state.

    There are no transverse coordinates here: the cost of an offset along the cycle is set to 0, which leaves a Riccati
    equation in N x N numbers whose solution stays 0 in that direction.
    """
    n = len(start)
    path = solve_ivp(lambda t, x: f(x), [0, period], start, dense_output=True, **TIGHT).sol
    across = lambda x: np.eye(n) - np.outer(f(x), f(x)) / f(x).dot(f(x)) if transverse else np.eye(n)

    def riccati(t, flat):
        s, x = flat.reshape(n, n), path(t)
        gain = b.T @ s / r
        return -(s @ a(x) + a(x).T @ s + across(x) @ q @ across(x) - s @ b @ gain).reshape(-1)

    jump = np.eye(n) if jump is None else jump(path(period))
    s = across(start) @ across(start)
    for _ in range(200):
        end = jump.T @ s @ jump
        run = solve_ivp(riccati, [period, 0], end.reshape(-1), dense_output=True, method="DOP853", rtol=1e-11, atol=1e-13)
        new = run.y[:, -1].reshape(n, n)
        # What rounding adds along the cycle would stay for ever.
        new = across(start) @ (new + new.T) @ across(start) / 2
        change = np.abs(new - s).max()
        s = new
        if change < 1e-10 * np.abs(s).max():
            break
    else:
        raise RuntimeError("no periodic solution")
    costs = [run.sol(p * period).reshape(n, n) for p in phases]
    return costs, [b.T @ c / r for c in costs], [path(p * period) for p in phases]


PHASES = np.array([0.05, 0.3, 0.5, 0.77, 0.95])
PUSH = np.array([[0.0], [1.0]])


def save_lqr(name, *arguments, **options):
    costs, gains, states = orbit_lqr(*arguments, PHASES, **options)
    answers[f"{name}.costs"], answers[f"{name}.gains"], answers[f"{name}.states"] = costs, gains, states


answers["phases"] = PHASES
drake = VanDerPolOscillator()
context = drake.CreateDefaultContext()
for mu in (1.0, 0.2, 3.0):
    context.get_mutable_numeric_parameter(0).SetFromVector([mu])
    context.SetContinuousState([0.5, 0.7])
    assert np.allclose(drake.EvalTimeDerivatives(context).CopyToVector(), [0.7, -mu * (0.25 - 1) * 0.7 - 0.5])
    f = lambda x, mu=mu: np.array([x[1], -mu * (x[0] ** 2 - 1) * x[1] - x[0]])
    # The section of the notes: through q = 0 upward.
    cross = lambda t, x: x[0] if t > 1e-3 else 1.0
    cross.terminal, cross.direction = True, 1

    def around(speed, divergence=False):
        def rates(t, x):
            return [*f(x[:2]), -mu * (x[0] ** 2 - 1)]

        run = solve_ivp(rates, [0, 50], [0, speed, 0], events=cross, **TIGHT)
        return run.y_events[0][0], run.t_events[0][0]

    speed = brentq(lambda v: around(v)[0][1] - v, 1.0, 9.0, xtol=1e-14, rtol=1e-14)
    end, period = around(speed)
    if mu == 1.0:
        assert abs(period - 6.66328685932313) < 1e-11, period  # known to many digits
    answers[f"oscillator{mu:g}.speed"], answers[f"oscillator{mu:g}.period"] = speed, period
    answers[f"oscillator{mu:g}.multiplier"] = np.exp(end[2])
    print("van der Pol", mu, period, np.exp(end[2]))
    if mu == 1.0:
        a = lambda x: np.array([[0, 1], [-2 * x[0] * x[1] - 1, 1 - x[0] ** 2]])
        problem = (f, a, PUSH, np.array([0, speed]), period, np.diag([1.0, 2.0]), 0.5)
        save_lqr("oscillator_across", *problem)
        save_lqr("oscillator_timed", *problem, transverse=False)

# Drake's pendulum (0.5 m, 1 kg) without friction, swinging through the bottom at 6 rad/s.
f = lambda x: np.array([x[1], -2 * GRAVITY * np.sin(x[0])])
a = lambda x: np.array([[0, 1], [-2 * GRAVITY * np.cos(x[0]), 0]])
cross = lambda t, x: x[0] if t > 1e-3 else -1.0
cross.terminal, cross.direction = True, -1
back = solve_ivp(lambda t, x: f(x), [0, 9], [0, -6.0], events=cross, **TIGHT)
answers["pendulum.period"] = back.t_events[0][0]
save_lqr("pendulum", f, a, PUSH / 0.25, np.array([0, -6.0]), back.t_events[0][0], np.diag([10.0, 1.0]), 1.0)


# The compass gait with a motor at the hip. The impact follows from the notes: a floating base and an impulse.
def impact(x):
    m, mh, l, b = 5.0, 10.0, 1.0, 0.5
    st, sw = x[:2]
    down = lambda angle: np.array([[-np.cos(angle)], [np.sin(angle)]])  # d(-l (sin, cos)) / d angle, for l = 1
    up = -down(st)
    # Velocities of the masses for (x, z, st, sw), with (x, z) the standing foot.
    zero, one = np.zeros((2, 1)), np.eye(2)
    legs = np.hstack([one, (l - b) * up, zero])
    hip = np.hstack([one, l * up, zero])
    swing = np.hstack([one, l * up, b * down(sw)])
    foot = np.hstack([zero, zero, l * up, l * down(sw)])[:, 0:4] + np.hstack([one, zero, zero])
    mass = m * legs.T @ legs + mh * hip.T @ hip + m * swing.T @ swing
    inverse = np.linalg.inv(mass)
    push = inverse @ foot.T @ np.linalg.inv(foot @ inverse @ foot.T) @ foot
    after = (np.eye(4) - push) @ np.array([0, 0, x[2], x[3]])
    return np.array([sw, st, after[3], after[2]])


walker = walkers["compass"]
slope = 0.0525
# Check it against Drake, with an impact right now.
before = np.array([slope + 0.3, slope - 0.3 - 1e-12, 1.4, 1.7])
assert np.allclose(walker.run(before, [1e-11])[0][0], impact(before), atol=1e-8)
differ = lambda g, x, d=1e-5: np.array([(g(x + e) - g(x - e)) / (2 * d) for e in d * np.eye(len(x))]).T


def saltation(x):
    guard = np.array([-1.0, -1, 0, 0])
    into, out, reset = walker.rates(x), walker.rates(impact(x)), differ(impact, x)
    return reset + np.outer(out - reset @ into, guard) / guard.dot(into)


middle, period = answers["compass_cycle.middle"], answers["compass_cycle.period"]
land = lambda t, x: 2 * slope - x[0] - x[1] if x[0] > x[1] else 1.0
land.terminal = True
half = solve_ivp(lambda t, x: walker.rates(x), [0, 2], middle, events=land, **TIGHT)
start = impact(half.y_events[0][0])
answers["compass_cycle.start"] = start
torques = (walker.rates(start, 1.0) - walker.rates(start)).reshape(4, 1)


def hip(x):
    return (walker.rates(x, 1.0) - walker.rates(x)).reshape(4, 1)


def compass_lqr():
    """As `orbit_lqr`, with a `B` that changes along the cycle."""
    n, q, r = 4, np.diag([10.0, 10, 1, 1]), 1.0
    path = solve_ivp(lambda t, x: walker.rates(x), [0, period], start, dense_output=True, **TIGHT).sol
    across = lambda x: np.eye(n) - np.outer(walker.rates(x), walker.rates(x)) / walker.rates(x).dot(walker.rates(x))
    # Drake is slow to call, so everything is computed once for each of many even times: Runge-Kutta of order 4.
    steps = 2000
    h = period / steps
    xs = [path(t) for t in np.linspace(0, period, 2 * steps + 1)]
    table = [(differ(walker.rates, x), hip(x), across(x) @ q @ across(x)) for x in xs]
    jump = saltation(xs[-1])

    def slope_of(s, at):
        a, b, weight = at
        return s @ a + a.T @ s + weight - s @ b @ b.T @ s / r

    s = across(start)
    for _ in range(100):
        old, s = s, jump.T @ s @ jump
        costs = {steps: s}
        for k in range(steps, 0, -1):
            early, mid, late = table[2 * k - 2], table[2 * k - 1], table[2 * k]
            k1 = slope_of(s, late)
            k2 = slope_of(s + h / 2 * k1, mid)
            k3 = slope_of(s + h / 2 * k2, mid)
            k4 = slope_of(s + h * k3, early)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            costs[k - 1] = s
        s = across(start) @ (s + s.T) @ across(start) / 2
        if np.abs(s - old).max() < 1e-10 * np.abs(s).max():
            break
    else:
        raise RuntimeError("no periodic solution")
    at = [round(p * steps) for p in PHASES]
    answers["compass_across.costs"] = [costs[k] for k in at]
    answers["compass_across.gains"] = [table[2 * k][1].T @ costs[k] / r for k in at]
    answers["compass_across.states"] = [xs[2 * k] for k in at]


compass_lqr()


# --- The zero-moment point ------------------------------------------------------------------------------------------

feet = np.array([[0, -0.05], [0.5, 0.05], [1, -0.05], [1.5, 0.05], [2, -0.05], [2.5, 0.05]])
breaks = [0.0]
points = [feet[0]]
for i, foot in enumerate(feet):
    if i:
        breaks.append(breaks[-1] + 0.5)
        points.append(foot)
    breaks.append(breaks[-1] + 1.0)
    points.append(foot)
breaks, points = np.array(breaks), np.array(points).T
references = {
    "lines": (PiecewisePolynomial.FirstOrderHold(breaks, points), 1.0, 1.0, 0.1),
    "steps": (PiecewisePolynomial.ZeroOrderHold(breaks, points), 0.8, 2.0, 0.01),
    "cubics": (PiecewisePolynomial.CubicShapePreserving(breaks, points), 1.2, 1.0, 0.5),
}
WHEN = np.array([0.0, 0.7, 1.0, 1.3, 2.9, 4.4, 6.05, 8.0, 8.5])
answers["zmp.times"] = WHEN
for name, (reference, height, tracking, effort) in references.items():
    x0 = np.array([0.02, -0.03, 0.1, 0.05])
    planner = ZmpPlanner()
    planner.Plan(reference, x0, height, GRAVITY, tracking * np.eye(2), effort * np.eye(2))
    answers[f"zmp_{name}.settings"] = [height, tracking, effort]
    answers[f"zmp_{name}.start"] = x0
    answers[f"zmp_{name}.breaks"] = breaks
    degree = max(reference.getSegmentPolynomialDegree(i) for i in range(reference.get_number_of_segments()))
    coefficients = np.zeros((reference.get_number_of_segments(), degree + 1, 2))
    for i in range(len(coefficients)):
        for axis in range(2):
            c = reference.getPolynomial(i, axis, 0).GetCoefficients()
            coefficients[i, : len(c), axis] = c
    answers[f"zmp_{name}.coefficients"] = coefficients
    answers[f"zmp_{name}.positions"] = [planner.get_nominal_com(t) for t in WHEN]
    answers[f"zmp_{name}.velocities"] = [planner.get_nominal_comd(t) for t in WHEN]
    answers[f"zmp_{name}.accelerations"] = [planner.get_nominal_comdd(t) for t in WHEN]
    other = np.array([0.7, 0.1, -0.3, 0.4])
    answers[f"zmp_{name}.commands"] = [planner.ComputeOptimalCoMdd(t, other) for t in WHEN]
    # Drake keeps no constant part, so its cost is only good for differences.
    end = np.append(planner.get_final_desired_zmp(), [0, 0])
    value = lambda t, x: (x - end) @ planner.get_Vxx() @ (x - end) + (x - end) @ planner.get_Vx(t)
    nominal = lambda t: np.append(planner.get_nominal_com(t), planner.get_nominal_comd(t))
    answers[f"zmp_{name}.cost_differences"] = [value(t, other) - value(t, end) for t in WHEN]

    def rate(t):
        u = planner.get_nominal_comdd(t)
        miss = planner.comdd_to_cop(nominal(t), u) - planner.get_desired_zmp(t)
        return tracking * miss @ miss + effort * u @ u

    total = sum(quad(rate, *ends, epsabs=1e-12, epsrel=1e-12)[0] for ends in zip(breaks[:-1], breaks[1:] - 1e-12))
    answers[f"zmp_{name}.cost"] = total + value(breaks[-1], nominal(breaks[-1]))

# The preview gains, without a Riccati equation: the best 1000 accelerations of 20 ms each, by least squares.
WINDOW, STEPS, SECONDS = 60, 1000, 0.02
lever = 1 / GRAVITY
start = np.array([[1, k * SECONDS] for k in range(STEPS)])
moved = np.zeros((STEPS, STEPS))
for k in range(STEPS):
    moved[k, :k] = SECONDS**2 * (k - np.arange(k) - 0.5)
look = moved - lever * np.eye(STEPS)
wanted = np.zeros((STEPS, WINDOW))
wanted[np.arange(STEPS), np.minimum(np.arange(STEPS), WINDOW - 1)] = 1
hessian = look.T @ look + 0.1 * np.eye(STEPS)
best = np.linalg.solve(hessian, look.T @ np.hstack([-start, wanted]))
answers["preview.feedback"] = -best[0, :2]
# In Rust the last gain is not used, since everything counts from the last reference.
answers["preview.ahead"] = best[0, 2:-1]
answers["preview.last"] = best[0, -1]
answers.save()
