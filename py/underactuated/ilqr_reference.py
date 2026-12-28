"""Optimal plans and feedback gains for `skeg::optimize::ilqr`, from solvers that work in other ways.

* Plans: IPOPT through Drake, on the same discrete problem. It gets the states as variables too (multiple
  shooting), with the same RK4 or Euler step as in the Rust test. A Newton method on the inputs alone then
  adds the last digits, and has to agree with IPOPT before anything is written. Its slopes come from complex
  steps, which are exact to rounding, so nothing here shares a derivative with skeg.
* Gains "lqr": the time-varying LQR of the problem that is linearized around the best plan. That is what iLQR
  has to end with.
* Gains "exact": how the best plan changes with the state in which the rest of it begins, from the optimality
  conditions (implicit function theorem). That is what DDP has to end with.
* A linear system: Drake's discrete-time Riccati solver.

The models, costs and numbers have to match crates/skeg/tests/ilqr.rs.

    /home/claude/drake/bin/python py/underactuated/ilqr_reference.py [--check]
"""
import numpy as np
from common import Answers
from pydrake.all import (
    DiscreteTimeLinearQuadraticRegulator,
    IpoptSolver,
    MathematicalProgram,
    SolverOptions,
)

answers = Answers("ilqr", __file__, crate="skeg")
TINY = 1e-30  # A complex step has no difference in it, so it can be as small as this.


def rk4(rates, dt):
    def after(x, u):
        k1 = rates(x, u)
        k2 = rates(x + dt / 2 * k1, u)
        k3 = rates(x + dt / 2 * k2, u)
        k4 = rates(x + dt * k3, u)
        return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return after


# Everything below takes states and inputs with the numbers in the first axis, and any number of columns.
class Pendulum:
    """Drake's PendulumPlant. It hangs at 0, and should stand at pi."""

    N, M, H, DT = 2, 1, 50, 0.05

    @staticmethod
    def rates(x, u):
        mass, length, damping, gravity = 1.0, 0.5, 0.1, 9.81
        turning = u[0] - damping * x[1] - mass * gravity * length * np.sin(x[0])
        return np.array([x[1], turning / (mass * length**2)])

    @staticmethod
    def cost(x, u):
        return 0.05 * (10 * (x[0] - np.pi) ** 2 + x[1] ** 2 + u[0] ** 2)

    @staticmethod
    def final(x):
        return 100 * (x[0] - np.pi) ** 2 + 10 * x[1] ** 2


class CartPole:
    """The one in crates/skeg/examples/cart_pole/model.rs, with its cost."""

    N, M, H, DT = 4, 1, 40, 0.05

    @staticmethod
    def rates(x, u):
        cart, pendulum, length, friction, gravity = 0.5, 0.1, 0.3, 0.1, 9.81
        sin, cos = np.sin(x[2]), np.cos(x[2])
        # From the two equations of motion, solved with the inverse of the mass matrix:
        #   (M + m) p'' + m l cos a'' = F - d p' + m l sin a'^2
        #   m l cos p'' + m l^2 a'' = m g l sin
        a, b, c = cart + pendulum, pendulum * length * cos, pendulum * length**2
        f = u[0] - friction * x[1] + pendulum * length * sin * x[3] ** 2
        g = pendulum * gravity * length * sin
        det = a * c - b * b
        return np.array([x[1], (c * f - b * g) / det, x[3], (a * g - b * f) / det])

    @staticmethod
    def cost(x, u):
        return (
            2 * (1 - np.cos(x[2]))
            + x[0] ** 2
            + 0.02 * x[1] ** 2
            + 0.005 * x[3] ** 2
            + 0.01 * u[0] ** 2
        )

    @staticmethod
    def final(x):
        return 40 * (1 - np.cos(x[2])) + 10 * x[0] ** 2 + 2 * x[1] ** 2 + 0.5 * x[3] ** 2


class Car:
    """The car that should drive in a circle, from the exercise on iLQR in the notes. An Euler step."""

    N, M, H, DT = 5, 2, 30, 0.1

    @staticmethod
    def rates(x, u):
        return np.array(
            [x[3] * np.cos(x[2]), x[3] * np.sin(x[2]), x[3] * np.tan(x[4]), u[0], u[1]]
        )

    @staticmethod
    def final(x):
        return (np.sqrt(x[0] ** 2 + x[1] ** 2 + 1e-6) - 2) ** 2 + (x[3] - 2) ** 2

    @staticmethod
    def cost(x, u):
        return Car.final(x) + 0.1 * (u[0] ** 2 + u[1] ** 2)


def step_of(model):
    if model is Car:
        return lambda x, u: x + model.DT * model.rates(x, u)
    return rk4(model.rates, model.DT)


def total(model, x, inputs):
    """The cost of the inputs, of shape (H, M, columns), from the states x, of shape (N, columns)."""
    after, cost = step_of(model), 0
    for u in inputs:
        cost = cost + model.cost(x, u)
        x = after(x, u)
    return cost + model.final(x)


def slope(model, x, inputs):
    """The slope of the cost with each input. `x` is (N, B) and `inputs` (H, M, B). Returns (H M, B)."""
    h, m, batch = inputs.shape
    size = h * m
    many = np.repeat(inputs.astype(complex)[..., None], size, axis=3)
    many.reshape(size, batch, size)[np.arange(size), :, np.arange(size)] += 1j * TINY
    state = np.repeat(x.astype(complex)[..., None], size, axis=2)
    cost = total(model, state.reshape(len(x), -1), many.reshape(h, m, -1))
    return cost.imag.reshape(batch, size).T / TINY


def bends(model, x, inputs):
    """The second derivatives with all inputs."""
    size, h = inputs.size, 1e-5
    each = np.concatenate([np.eye(size), -np.eye(size)], axis=1) * h
    many = inputs[..., None] + each.reshape(*inputs.shape, -1)
    slopes = slope(model, np.repeat(x[:, None], 2 * size, axis=1), many)
    uu = (slopes[:, :size] - slopes[:, size:]) / (2 * h)
    return (uu + uu.T) / 2


def ipopt(model, start, guess, box, ball):
    """IPOPT with the states and the inputs as variables."""
    after = step_of(model)
    prog = MathematicalProgram()
    x = prog.NewContinuousVariables(model.N, model.H + 1)
    u = prog.NewContinuousVariables(model.M, model.H)
    prog.AddBoundingBoxConstraint(start, start, x[:, 0])
    state, zero = np.array(start, dtype=float), np.zeros(model.N)
    prog.SetInitialGuess(x[:, 0], state)
    for k in range(model.H):
        prog.AddConstraint(
            lambda z: z[-model.N :] - after(z[: model.N], z[model.N : -model.N]),
            zero,
            zero,
            np.concatenate([x[:, k], u[:, k], x[:, k + 1]]),
        )
        prog.AddCost(
            lambda z: model.cost(z[: model.N], z[model.N :]), np.concatenate([x[:, k], u[:, k]])
        )
        if ball:
            prog.AddConstraint(lambda z: [z.dot(z)], [-np.inf], [ball**2], u[:, k])
        state = after(state, guess[k])
        prog.SetInitialGuess(u[:, k], guess[k])
        prog.SetInitialGuess(x[:, k + 1], state)
    if box:
        prog.AddBoundingBoxConstraint(-box, box, u)
    prog.AddCost(model.final, x[:, model.H])
    # Drake gives IPOPT no second derivatives, so it has to learn them from many steps. It may run into the
    # limit all the same. That is fine, because `plan` checks how far it was from the end.
    options = SolverOptions()
    for name, value in {"tol": 1e-7, "max_iter": 600, "acceptable_iter": 0, "limited_memory_max_history": 60}.items():
        options.SetOption(IpoptSolver.id(), name, value)
    result = IpoptSolver().Solve(prog, None, options)
    return result.GetSolution(u).T.reshape(model.H, model.M), result.get_optimal_cost()


def active(inputs, box, ball, near):
    """The limits that count: which inputs they hold, their slopes, and how they bend."""
    rows, off, bend = [], [], []
    for index in np.ndindex(inputs.shape):
        if box and abs(inputs[index]) > box - near:
            row = np.zeros(inputs.shape)
            row[index] = np.sign(inputs[index])
            rows.append(row.ravel())
            off.append(abs(inputs[index]) - box)
            bend.append(np.zeros((inputs.size, inputs.size)))
    for k, u in enumerate(inputs if ball else []):
        if u.dot(u) > (ball - near) ** 2:
            row, diagonal = np.zeros(inputs.shape), np.zeros(inputs.shape)
            row[k], diagonal[k] = u, 1
            rows.append(row.ravel())
            off.append((u.dot(u) - ball**2) / 2)
            bend.append(np.diag(diagonal.ravel()))
    return np.array(rows).reshape(-1, inputs.size), np.array(off), bend


def conditions(uu, rows):
    count = len(rows)
    return np.block([[uu, rows.T], [rows, np.zeros((count, count))]])


def polish(model, start, inputs, box, ball):
    """Newton's method on the optimality conditions, with the limits that IPOPT has found."""
    held = active(inputs, box, ball, 1e-4)[0] != 0
    prices = np.zeros(len(held))
    for i in range(12):
        rows, off, bend = active(inputs, box, ball, 1e-3)
        assert len(rows) == len(held), "another limit counts all of a sudden"
        gradient = slope(model, start[:, None], inputs[..., None])[:, 0]
        if i == 0 and len(rows):
            prices = -np.linalg.lstsq(rows.T, gradient, rcond=None)[0]
        uu = bends(model, start, inputs)
        uu = uu + sum(p * b for p, b in zip(prices, bend))
        left = np.concatenate([gradient + rows.T @ prices, off])
        change = np.linalg.solve(conditions(uu, rows), -left)
        inputs = inputs + change[: inputs.size].reshape(inputs.shape)
        prices = prices + change[inputs.size :]
        if np.abs(change[: inputs.size]).max() < 1e-8:
            break
    else:
        raise AssertionError(f"Newton's method does not settle: {np.abs(change).max()}")
    # A limit that counts must push in the right direction. Then this is a minimum, and not a saddle.
    assert np.all(prices > 1e-7), prices.min()
    free = np.linalg.svd(rows)[2][len(rows) :] if len(rows) else np.eye(inputs.size)
    assert np.linalg.eigvalsh(free @ uu @ free.T).min() > 0
    return inputs, prices


def jacobians(after, x, u):
    x = x[:, None] + np.concatenate([1j * TINY * np.eye(len(x)), np.zeros((len(x), len(u)))], axis=1)
    u = u[:, None] + np.concatenate(
        [np.zeros((len(u), len(x))), 1j * TINY * np.eye(len(u))], axis=1
    )
    slopes = after(x, u).imag / TINY
    return slopes[:, : len(x)], slopes[:, len(x) :]


def hessian(f, z):
    """Second derivatives from differences of complex steps."""
    size, h = len(z), 1e-5
    columns = []
    for i in range(size):
        ahead, behind = (
            f(z[:, None] + s * h * np.eye(size)[:, [i]] + 1j * TINY * np.eye(size)).imag / TINY
            for s in (1, -1)
        )
        columns.append((ahead - behind) / (2 * h))
    return (np.array(columns) + np.array(columns).T) / 2


def lqr_gains(model, start, inputs, box, ball):
    """Of the linear model and the quadratic cost around a plan. Inputs at their limit do not react.

    `None` if these have no best plan. Then only the bends of the model make the plan the best one, and iLQR,
    which does not know them, cannot end there.
    """
    after, n = step_of(model), model.N
    states = [start]
    for u in inputs:
        states.append(after(states[-1], u))
    later, gains, least = hessian(model.final, states[-1]), [], np.inf
    for x, u in reversed(list(zip(states, inputs))):
        a, b = jacobians(after, x, u)
        cost = hessian(lambda z: model.cost(z[:n], z[n:]), np.concatenate([x, u]))
        q, cross, r = cost[:n, :n], cost[n:, :n], cost[n:, n:]
        free = np.ones(model.M, dtype=bool) if not box else np.abs(u) < box - 1e-9
        gain = np.zeros((model.M, n))
        if free.any():
            total_r = (r + b.T @ later @ b)[np.ix_(free, free)]
            least = min(least, np.linalg.eigvalsh(total_r)[0])
            gain[free] = np.linalg.solve(total_r, (cross + b.T @ later @ a)[free])
        closed = a - b @ gain
        later = q - gain.T @ cross - cross.T @ gain + gain.T @ r @ gain + closed.T @ later @ closed
        gains.append(gain)
    return np.array(states), np.array(gains[::-1]) if least > 0 else None


def exact_gains(model, states, inputs, box, ball, prices):
    """From step k on, the rest of the plan is the best one from its state. See how it changes with that.

    These are the optimality conditions with all states as unknowns. With the inputs alone, as in `polish`,
    the early states of a pendulum make the numbers of a long plan useless for this: the slopes lose about
    a digit for every 0.1 s.
    """
    after, n, m, h = step_of(model), model.N, model.M, model.H
    price = {}
    limits = active(inputs, box, ball, 1e-3)[0]
    for row, value in zip(limits, prices):
        steps = np.nonzero(np.abs(row.reshape(h, m)).sum(axis=1))[0]
        assert len(steps) == 1
        price.setdefault(steps[0], []).append((row.reshape(h, m)[steps[0]], value))
    later = np.array(
        [model.final(states[-1] + 1j * TINY * e).imag / TINY for e in np.eye(n)]
    )  # What the state after a step is worth.
    size, gains = n + m, [None] * h
    big = np.zeros((h * size, h * size))  # Unknowns: input 0, state 1, input 1, state 2, ...
    big[-n:, -n:] = hessian(model.final, states[-1])
    equations, count = np.zeros((h * n, h * size)), 0
    held = np.zeros((len(prices), h * size))
    for k in reversed(range(h)):
        z = np.concatenate([states[k], inputs[k]])
        bend = hessian(lambda z: model.cost(z[:n], z[n:]) + later @ after(z[:n], z[n:]), z)
        for row, value in price.get(k, []):
            if ball:
                bend[n:, n:] += value * np.eye(m)
            held[count, k * size : k * size + m] = row
            count += 1
        a, b = jacobians(after, states[k], inputs[k])
        at = k * size
        big[at : at + m, at : at + m] = bend[n:, n:]
        equations[k * n : (k + 1) * n, at : at + m] = b
        equations[k * n : (k + 1) * n, at + m : at + size] = -np.eye(n)
        rows = np.concatenate([equations[k * n :], held[:count]])[:, at:]
        right = np.zeros(((h - k) * size + len(rows), n))
        right[:m] = -bend[n:, :n]
        right[(h - k) * size : (h - k) * size + n] = -a
        gains[k] = -np.linalg.solve(conditions(big[at:, at:], rows), right)[:m]
        # From now on, the state before this step is an unknown, too.
        if k > 0:
            big[at - n : at, at - n : at] = bend[:n, :n]
            big[at - n : at, at : at + m] = bend[:n, n:]
            big[at : at + m, at - n : at] = bend[n:, :n]
            equations[k * n : (k + 1) * n, at - n : at] = a
        x = states[k][:, None] + 1j * TINY * np.eye(n)
        u = np.repeat(inputs[k][:, None], n, axis=1)
        later = (model.cost(x, u) + later @ after(x, u)).imag / TINY
    return np.array(gains)


def plan(name, model, start, guess, box=None, ball=None):
    start = np.array(start, dtype=float)
    guess = np.broadcast_to(np.array(guess, dtype=float), (model.H, model.M)).copy()
    rough, rough_cost = ipopt(model, start, guess, box, ball)
    inputs, prices = polish(model, start, rough, box, ball)
    cost = float(total(model, start, inputs))
    print(
        f"{name}: cost {cost:.9f}, {len(prices)} limits, IPOPT is off by {rough_cost - cost:.1e} in the cost "
        f"and {np.abs(rough - inputs).max():.1e} in the inputs"
    )
    assert abs(rough_cost - cost) < 1e-6 * cost and np.abs(rough - inputs).max() < 1e-4
    states, gains = lqr_gains(model, start, inputs, box, ball)
    answers[f"{name}.start"] = start
    answers[f"{name}.guess"] = guess[0]
    answers[f"{name}.limit"] = box or ball or 0.0
    answers[f"{name}.cost"] = cost
    answers[f"{name}.inputs"] = inputs
    answers[f"{name}.end"] = states[-1]
    if gains is None:
        print("  Without the bends of the model, this is not the best plan.")
    elif not ball:
        answers[f"{name}.lqr"] = gains
    answers[f"{name}.exact"] = exact_gains(model, states, inputs, box, ball, prices)


plan("pendulum.free", Pendulum, [0.0, 0.0], 1.0)
plan("pendulum.box", Pendulum, [0.0, 0.0], 1.0, box=3.0)
plan("cart_pole.free", CartPole, [0.0, 0.0, 3.0, 0.0], 0.3)
plan("cart_pole.box", CartPole, [0.0, 0.0, 3.0, 0.0], 0.3, box=4.0)
plan("car.free", Car, [-3.0, 1.0, -0.2, 0.0, 0.0], 0.0)
plan("car.box", Car, [-3.0, 1.0, -0.2, 0.0, 0.0], 0.0, box=1.2)
plan("car.ball", Car, [-3.0, 1.0, -0.2, 0.0, 0.0], 0.0, ball=1.2)

# With the cost-to-go of endless steps at the end, the best plan has the gain of the endless problem.
random = np.random.default_rng(3)
a = np.eye(3) + 0.3 * random.normal(size=(3, 3))
b = random.normal(size=(3, 2))
root = random.normal(size=(3, 3))
q, r = root @ root.T + 0.1 * np.eye(3), np.array([[0.5, 0.1], [0.1, 0.3]])
gain, later = DiscreteTimeLinearQuadraticRegulator(a, b, q, r)
assert np.abs(np.linalg.eigvals(a)).max() > 1, "it should not be stable by itself"
answers["linear.a"], answers["linear.b"] = a, b
answers["linear.q"], answers["linear.r"] = q, r
answers["linear.later"], answers["linear.gain"] = later, gain
answers["linear.start"] = [1.0, -2.0, 0.5]
answers.save()
