//! Control from measurements instead of the whole state.
//!
//! - [`Balance`]: keep a nonlinear system at a fixed point from what its sensors say. An observer estimates the
//!   state, and an LQR acts on the estimate (LQG). [`Balance::on_chip`] turns the design into a
//!   [`skeg::feedback::Lqg`] that runs without a heap.
//! - [`Static`]: no memory at all, only `u = −K y`. The best `K` by gradient descent, and why that can go wrong.
//! - [`NoisyTask`]: plan a trajectory and its feedback for a system whose noise depends on what it
//!   does (iterative LQG, Todorov and Li, 2005).
//!
//! ```
//! use skeg::nalgebra::{Matrix1, Matrix1x2, Matrix2, Vector1, Vector2};
//! use skeg_lab_optimal::{output_feedback::Balance, robust::Cost, systems::Pendulum};
//! use std::f64::consts::PI;
//!
//! // A pendulum upright, of which only the angle is measured.
//! let balance = Balance::new(
//!     &Pendulum::default(),
//!     Matrix1x2::new(1.0, 0.0),
//!     (Vector2::new(PI, 0.0), Vector1::zeros()),
//!     &Cost::new(Matrix2::identity(), Matrix1::new(1.0)),
//!     (Matrix2::identity() * 0.01, Matrix1::new(1e-4)),
//! )?;
//! assert!(balance.poles().iter().all(|p| p.re < 0.0));
//! # Ok::<(), skeg_lab_optimal::robust::NoController>(())
//! ```
//!
//! # What it cannot do
//!
//! - **An LQG has no guaranteed margins.** Try each design with a wrong mass and a delay.
//! - [`NoisyTask`] takes the state as measured. Its noise is in the actuators and the motion, not in the sensors.
//! - Policy gradients for controllers with a memory are not here: for a linear system, [`Balance`] is the answer.

use nalgebra::{Complex, DMatrix, SMatrix, SVector};
use skeg::{
    feedback::{Lqg, StateFeedback},
    kalman::{Actuated, Estimate, Kalman, LinearMotion, LinearSensor},
    optimize::{Number, Slope},
    real::Real,
    sim::rk4,
};
use skeg_lab_control::lyap;

use crate::{
    System,
    robust::{Cost, Disturbed, NoController, faer, fixed},
    systems::{jacobian, varying},
};

/// An observer and a state feedback that hold a system at a fixed point.
///
/// ```text
/// x̂' = f(x̂, u) + L (y − C x̂)        u = u* − K (x̂ − x*)
/// ```
///
/// `y = C x` is what the `P` sensors say. (The observer is Luenberger's, with the gain of a steady Kalman filter.)
///
/// `f` is a model of the system. The best choice is the system itself. The chip version uses straight lines instead, which are
/// [`linear`](Self::linear), and recovers from smaller deviations only: for the acrobot of the notes, from less than half as much.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Balance<const N: usize, const M: usize, const P: usize> {
    /// `x*`.
    pub state: SVector<f64, N>,
    /// `u*`, which keeps the system there.
    pub input: SVector<f64, M>,
    /// `A`: how the rates change with the state.
    pub a: SMatrix<f64, N, N>,
    /// `B`: how the rates change with the input.
    pub b: SMatrix<f64, N, M>,
    /// `C`: what the sensors see of the state.
    pub c: SMatrix<f64, P, N>,
    /// `K`.
    pub gain: SMatrix<f64, M, N>,
    /// `L`.
    pub observer: SMatrix<f64, N, P>,
    motion_noise: SMatrix<f64, N, N>,
    sensor_noise: SMatrix<f64, P, P>,
}

impl<const N: usize, const M: usize, const P: usize> Balance<N, M, P> {
    /// Designs both gains for `system` close to a fixed point `(x*, u*)`.
    ///
    /// `noise` is what the state picks up per second and what the sensors add: two densities, the
    /// second of which is the variance of one reading times the time between two of them.
    ///
    /// # Errors
    ///
    /// If the inputs cannot reach something unstable, the sensors cannot see it, or a cost or noise is not valid.
    pub fn new(
        system: &impl System<N, M>,
        sensors: SMatrix<f64, P, N>,
        (state, input): (SVector<f64, N>, SVector<f64, M>),
        cost: &Cost<N, M>,
        (motion_noise, sensor_noise): (SMatrix<f64, N, N>, SMatrix<f64, P, P>),
    ) -> Result<Self, NoController> {
        let (a, b) = system.jacobians(&state, &input);
        let still = SMatrix::<f64, N, 1>::zeros();
        let gain = Disturbed::continuous(a, b, still).lqr(cost)?.gain;
        // The same problem with everything transposed.
        let mirror = Disturbed::continuous(a.transpose(), sensors.transpose(), still);
        let observer = mirror
            .lqr(&Cost::new(motion_noise, sensor_noise))?
            .gain
            .transpose();
        Ok(Self {
            state,
            input,
            a,
            b,
            c: sensors,
            gain,
            observer,
            motion_noise,
            sensor_noise,
        })
    }

    /// The command for an estimated state.
    pub fn command(&self, estimate: &SVector<f64, N>) -> SVector<f64, M> {
        self.input - self.gain * (estimate - self.state)
    }

    /// The system as straight lines through the fixed point.
    pub const fn linear(&self) -> Linear<N, M> {
        Linear {
            state: self.state,
            input: self.input,
            a: self.a,
            b: self.b,
        }
    }

    /// How fast the estimate changes, for a reading `y` and a command.
    pub fn observe(
        &self,
        model: &impl System<N, M>,
        estimate: &SVector<f64, N>,
        command: &SVector<f64, M>,
        reading: &SVector<f64, P>,
    ) -> SVector<f64, N> {
        model.f(estimate, command) + self.observer * (reading - self.c * estimate)
    }

    /// Runs the real system and an observer with a model of it together, both in continuous time. It starts from a state and a guess
    /// of it. Gives the states and the estimates after `0, 1, …, steps` steps of `dt` seconds.
    pub fn simulate(
        &self,
        system: &impl System<N, M>,
        model: &impl System<N, M>,
        (start, guess): (SVector<f64, N>, SVector<f64, N>),
        dt: f64,
        steps: usize,
    ) -> (Vec<SVector<f64, N>>, Vec<SVector<f64, N>>) {
        let (mut x, mut e) = (vec![start], vec![guess]);
        for k in 0..steps {
            let both = SMatrix::<f64, N, 2>::from_columns(&[x[k], e[k]]);
            // One step of fourth-order Runge–Kutta for both.
            let rates = |both: &SMatrix<f64, N, 2>| {
                let (x, e) = (both.column(0).into_owned(), both.column(1).into_owned());
                let u = self.command(&e);
                SMatrix::<f64, N, 2>::from_columns(&[
                    system.f(&x, &u),
                    self.observe(model, &e, &u, &(self.c * x)),
                ])
            };
            let k1 = rates(&both);
            let k2 = rates(&(both + k1 * (0.5 * dt)));
            let k3 = rates(&(both + k2 * (0.5 * dt)));
            let k4 = rates(&(both + k3 * dt));
            let next = both + (k1 + (k2 + k3) * 2.0 + k4) * (dt / 6.0);
            x.push(next.column(0).into_owned());
            e.push(next.column(1).into_owned());
        }
        (x, e)
    }

    /// The eigenvalues of the system and the observer together, close to the fixed point.
    ///
    /// They are those of `A − B K` and those of `A − L C`: the two designs do not disturb each other (the
    /// separation principle). That holds only if the model is right.
    pub fn poles(&self) -> Vec<Complex<f64>> {
        self.poles_with(&self.a, &self.b)
    }

    /// Like [`poles`](Self::poles), but for a real system with another `A` and `B` than the design. Use it to see how
    /// large an error of the model may be.
    pub fn poles_with(&self, a: &SMatrix<f64, N, N>, b: &SMatrix<f64, N, M>) -> Vec<Complex<f64>> {
        let feedback = -b * self.gain;
        let correction = self.observer * self.c;
        let own = self.a - self.b * self.gain - correction;
        let both = DMatrix::from_fn(2 * N, 2 * N, |i, j| match (i < N, j < N) {
            (true, true) => a[(i, j)],
            (true, false) => feedback[(i, j - N)],
            (false, true) => correction[(i - N, j)],
            (false, false) => own[(i - N, j - N)],
        });
        both.complex_eigenvalues().iter().copied().collect()
    }

    /// The same controller for a chip that gets a reading every `dt` seconds.
    ///
    /// Both gains are designed again for that rate: the LQR with [`skeg::design::lqr`], while the filter finds its own from the
    /// noise. **It works with differences to the fixed point.** Give it `y − C x*`, and add `u*` to its command.
    ///
    /// `start` is the covariance of the first estimate, which is `x*`.
    ///
    /// # Errors
    ///
    /// If the system cannot be stabilized at that rate.
    pub fn on_chip<T: Real>(
        &self,
        cost: &Cost<N, M>,
        start: &SMatrix<f64, N, N>,
        dt: f64,
    ) -> Result<Lqg<T, N, M, LinearSensor<T, N, P>>, NoController> {
        let model = skeg::design::sample(&self.a, &self.b, dt);
        let gain = skeg::design::lqr(&model, &(cost.state * dt), &(cost.input * dt))
            .map_err(|_| NoController)?;
        let motion = LinearMotion::new(convert(&self.a), convert(&self.motion_noise));
        // A density, spread over the readings.
        let sensor = LinearSensor::new(convert(&self.c), convert(&(self.sensor_noise / dt)));
        let filter = Kalman::new(
            Actuated::new(motion, convert(&self.b)),
            sensor,
            Estimate::new(SVector::zeros(), convert(start)),
        );
        Ok(Lqg::new(filter, StateFeedback::new(convert(&gain))))
    }
}

/// A system close to a fixed point: `ẋ = A (x − x*) + B (u − u*)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Linear<const N: usize, const M: usize> {
    /// `x*`.
    pub state: SVector<f64, N>,
    /// `u*`.
    pub input: SVector<f64, M>,
    /// `A`.
    pub a: SMatrix<f64, N, N>,
    /// `B`.
    pub b: SMatrix<f64, N, M>,
}

impl<const N: usize, const M: usize> System<N, M> for Linear<N, M> {
    fn rates<S: Real, T: Number<S>>(&self, x: &SVector<T, N>, u: &SVector<T, M>) -> SVector<T, N> {
        SVector::from_fn(|i, _| {
            let states = (0..N).fold(T::zero(), |sum, j| {
                sum + (x[j] - T::constant(self.state[j])) * T::constant(self.a[(i, j)])
            });
            (0..M).fold(states, |sum, j| {
                sum + (u[j] - T::constant(self.input[j])) * T::constant(self.b[(i, j)])
            })
        })
    }
}

fn convert<T: Real, const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> SMatrix<T, R, C> {
    m.map(skeg::real::real)
}

/// The problem to find the best `u = −K y` for `ẋ = A x + B u` and `y = C x`, without any memory.
///
/// The cost is `∫ xᵀ Q x + uᵀ R u dt`, on average over starting states with the covariance `start`.
///
/// # What can go wrong
///
/// With the whole state measured, every way down leads to the LQR. Without, there may be no `K` that stabilizes the
/// system, or several separate regions of them with a wall of infinite cost between them, each with its own lowest
/// point. [`descend`](Self::descend) never leaves the region that it starts in. Even to decide whether there is any
/// such `K` is hard in general (Blondel and Tsitsiklis, 1997).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Static<const N: usize, const M: usize, const P: usize> {
    /// `A`.
    pub a: SMatrix<f64, N, N>,
    /// `B`.
    pub b: SMatrix<f64, N, M>,
    /// `C`.
    pub c: SMatrix<f64, P, N>,
    /// `Q` and `R`.
    pub cost: Cost<N, M>,
    /// The covariance of the state at the start.
    pub start: SMatrix<f64, N, N>,
}

impl<const N: usize, const M: usize, const P: usize> Static<N, M, P> {
    /// The cost of a gain. Infinite if it does not stabilize the system.
    pub fn cost(&self, gain: &SMatrix<f64, M, P>) -> f64 {
        self.evaluate(gain).map_or(f64::INFINITY, |(cost, _)| cost)
    }

    /// The cost and its exact gradient, `2 (R K C − Bᵀ S) X Cᵀ`, or `None` if the gain does not stabilize the system.
    ///
    /// `S` says what each state costs from now on, and `X` how much time is spent in each. Both solve a Lyapunov equation.
    pub fn evaluate(&self, gain: &SMatrix<f64, M, P>) -> Option<(f64, SMatrix<f64, M, P>)> {
        let whole = gain * self.c;
        let closed = self.a - self.b * whole;
        if gain.iter().any(|k| !k.is_finite()) {
            return None;
        }
        let paid = self.cost.with_gain(&whole);
        let value = lyap(faer(&closed.transpose()).as_ref(), faer(&paid).as_ref()).ok()?;
        let value: SMatrix<f64, N, N> = fixed(&value);
        let time = lyap(faer(&closed).as_ref(), faer(&self.start).as_ref()).ok()?;
        let time: SMatrix<f64, N, N> = fixed(&time);
        let slope = (self.cost.input * whole - self.b.transpose() * value)
            * time
            * self.c.transpose()
            * 2.0;
        Some(((value * self.start).trace(), slope))
    }

    /// Follows the gradient down from a gain that stabilizes the system, until it is shorter than
    /// `tolerance` or `limit` steps are over. `None` if the start does not stabilize it.
    pub fn descend(
        &self,
        start: &SMatrix<f64, M, P>,
        tolerance: f64,
        limit: usize,
    ) -> Option<SMatrix<f64, M, P>> {
        let mut gain = *start;
        let (mut cost, mut slope) = self.evaluate(&gain)?;
        let mut step = 1.0 / (1.0 + slope.norm());
        for _ in 0..limit {
            let square = slope.norm_squared();
            if square.sqrt() < tolerance {
                break;
            }
            // Halve the step until it pays off. A step across the wall costs too much or infinitely much.
            let (next, better) = loop {
                let next = gain - slope * step;
                match self.evaluate(&next) {
                    Some(better) if better.0 <= cost - 0.3 * step * square => {
                        break (next, better);
                    }
                    _ if step < 1e-300 => return Some(gain),
                    _ => step *= 0.5,
                }
            };
            // The next step from how much the slope changed along this one (Barzilai and Borwein).
            let (moved, turned) = (next - gain, better.1 - slope);
            let bend = moved.dot(&turned);
            step = if bend > 0.0 {
                moved.norm_squared() / bend
            } else {
                2.0 * step
            };
            if better.0 >= cost {
                // Rounding is all that is left.
                return Some(next);
            }
            (gain, cost, slope) = (next, better.0, better.1);
        }
        Some(gain)
    }
}

/// How noise enters a system with `N` states and `M` inputs, through `W` channels.
pub trait Noise<const N: usize, const M: usize, const W: usize> {
    /// One column for each independent channel of white noise: what it adds to the rates of the state. It may
    /// depend on the state and the input, such as a motor that trembles more the harder it works.
    fn channels<S: Real, T: Number<S>>(
        &self,
        x: &SVector<T, N>,
        u: &SVector<T, M>,
    ) -> SMatrix<T, N, W>;
}

/// A trajectory to plan for a system with noise that depends on the state and the input (iterative LQG).
///
/// With noise that is always the same, the best plan would be the one without noise. If more force
/// means more noise, it is worth it to be gentle, and also to correct less. This method finds that out: it looks for
/// inputs and feedback gains with the lowest *expected* cost,
/// `E [Σ ((x − goal)ᵀ Q (x − goal) + uᵀ R u) dt + (x − goal)ᵀ Q_end (x − goal)]`.
///
/// It treats the system as linear for deviations that the noise causes, so the noise should be small enough for that. For a
/// linear system, the answer is exact.
#[derive(Clone, Debug)]
pub struct NoisyTask<Y, V, const N: usize, const M: usize> {
    /// The system.
    pub system: Y,
    /// Its noise. A density per second, so its variance grows with `dt`.
    pub noise: V,
    /// What states and inputs cost per second.
    pub cost: Cost<N, M>,
    /// What being off at the end costs.
    pub end: SMatrix<f64, N, N>,
    /// Where to go.
    pub goal: SVector<f64, N>,
    /// Length of a step in seconds. The input is constant in each one, and the noise comes at its end.
    pub dt: f64,
}

/// A plan with its feedback, `u = inputs[k] − gains[k] (x − states[k])`. From [`NoisyTask::plan`].
#[derive(Clone, Debug, PartialEq)]
pub struct NoisyPlan<const N: usize, const M: usize> {
    /// Where it goes without noise.
    pub states: Vec<SVector<f64, N>>,
    /// The inputs without noise.
    pub inputs: Vec<SVector<f64, M>>,
    /// How to answer to deviations.
    pub gains: Vec<SMatrix<f64, M, N>>,
    /// The covariance of the state at each time.
    pub spread: Vec<SMatrix<f64, N, N>>,
    /// The expected cost.
    pub cost: f64,
    /// Rounds that it took.
    pub iterations: usize,
}

struct Model<const N: usize, const M: usize> {
    a: SMatrix<f64, N, N>,
    b: SMatrix<f64, N, M>,
    /// For each channel: its column, and how that changes with the state and the input.
    channels: Vec<(SVector<f64, N>, SMatrix<f64, N, N>, SMatrix<f64, N, M>)>,
}

impl<Y, V, const N: usize, const M: usize> NoisyTask<Y, V, N, M> {
    /// Improves the plan that holds each of `inputs` for one step, starting from `start` with that covariance.
    ///
    /// It stops when a round lowers the cost by less than a share of `1e-10`, or after 200 rounds. Like every method that
    /// follows a slope, it finds a plan that is better than all close to it, and that depends on the first guess.
    ///
    /// # Panics
    ///
    /// If there are no inputs, or the first plan has no finite cost.
    pub fn plan<const W: usize>(
        &self,
        start: &SVector<f64, N>,
        spread: &SMatrix<f64, N, N>,
        inputs: &[SVector<f64, M>],
    ) -> NoisyPlan<N, M>
    where
        Y: System<N, M>,
        V: Noise<N, M, W>,
    {
        assert!(!inputs.is_empty(), "needs at least one step");
        let none = vec![SMatrix::zeros(); inputs.len()];
        let mut plan = self.follow(start, spread, inputs, None, &none);
        assert!(plan.cost.is_finite(), "the first plan must have a cost");
        // More of it means smaller, safer steps (Levenberg and Marquardt).
        let mut caution = 0.0;
        for iterations in 1..=200 {
            plan.iterations = iterations;
            let models = self.models(&plan);
            let Some((pushes, gains)) = self.backward(&plan, &models, caution) else {
                caution = f64::max(10.0 * caution, 1e-6);
                continue;
            };
            let mut share = 1.0;
            let found = loop {
                let wanted: Vec<_> = plan
                    .inputs
                    .iter()
                    .zip(&pushes)
                    .map(|(u, push)| u + push * share)
                    .collect();
                let next = self.follow(start, spread, &wanted, Some(&plan.states), &gains);
                if next.cost < plan.cost {
                    break Some(next);
                }
                share *= 0.5;
                if share < 1e-4 {
                    break None;
                }
            };
            let Some(mut next) = found else {
                // Nothing left to change, or no way down.
                let most = |v: &[SVector<f64, M>]| v.iter().map(SVector::amax).fold(0.0, f64::max);
                if most(&pushes) < 1e-7 * (1.0 + most(&plan.inputs)) || caution > 1.0 {
                    break;
                }
                caution = f64::max(10.0 * caution, 1e-6);
                continue;
            };
            next.iterations = iterations;
            let gained = plan.cost - next.cost;
            plan = next;
            caution = if caution > 1e-6 { caution * 0.1 } else { 0.0 };
            if gained < 1e-10 * plan.cost && caution == 0.0 {
                break;
            }
        }
        plan
    }

    /// One step without noise.
    fn step<S: Real, T: Number<S>>(
        &self,
        x: &SVector<T, N>,
        u: &SVector<T, M>,
        dt: S,
    ) -> SVector<T, N>
    where
        Y: System<N, M>,
    {
        rk4(|x| self.system.rates::<S, T>(x, u), x, dt)
    }

    /// Runs the plan without noise, and the covariance along with it.
    fn follow<const W: usize>(
        &self,
        start: &SVector<f64, N>,
        spread: &SMatrix<f64, N, N>,
        wanted: &[SVector<f64, M>],
        around: Option<&[SVector<f64, N>]>,
        gains: &[SMatrix<f64, M, N>],
    ) -> NoisyPlan<N, M>
    where
        Y: System<N, M>,
        V: Noise<N, M, W>,
    {
        let mut plan = NoisyPlan {
            states: vec![*start],
            inputs: Vec::with_capacity(wanted.len()),
            gains: gains.to_vec(),
            spread: vec![*spread],
            cost: 0.0,
            iterations: 0,
        };
        let (q, r) = (self.cost.state * self.dt, self.cost.input * self.dt);
        for (k, (u, gain)) in wanted.iter().zip(gains).enumerate() {
            let (x, spread) = (plan.states[k], plan.spread[k]);
            let u = around.map_or(*u, |old| u - gain * (x - old[k]));
            let model = self.model(&x, &u);
            let off = x - self.goal;
            let paid = q + gain.transpose() * r * gain;
            plan.cost += off.dot(&(q * off)) + u.dot(&(r * u)) + (paid * spread).trace();
            let closed = model.a - model.b * gain;
            let mut after = closed * spread * closed.transpose();
            for (c, cx, cu) in &model.channels {
                // What the channel adds changes with the deviation as well.
                let change = cx - cu * gain;
                after += c * c.transpose() + change * spread * change.transpose();
            }
            plan.inputs.push(u);
            plan.states.push(self.step(&x, &u, self.dt));
            plan.spread.push(after);
        }
        let last = wanted.len();
        let off = plan.states[last] - self.goal;
        plan.cost += off.dot(&(self.end * off)) + (self.end * plan.spread[last]).trace();
        plan
    }

    fn models<const W: usize>(&self, plan: &NoisyPlan<N, M>) -> Vec<Model<N, M>>
    where
        Y: System<N, M>,
        V: Noise<N, M, W>,
    {
        plan.states
            .iter()
            .zip(&plan.inputs)
            .map(|(x, u)| self.model(x, u))
            .collect()
    }

    fn model<const W: usize>(&self, x: &SVector<f64, N>, u: &SVector<f64, M>) -> Model<N, M>
    where
        Y: System<N, M>,
        V: Noise<N, M, W>,
    {
        let (fixed_x, fixed_u) = (x.map(Slope::from), u.map(Slope::from));
        let a = jacobian(&self.step::<f64, Slope<f64, N>>(&varying(x), &fixed_u, self.dt));
        let b = jacobian(&self.step::<f64, Slope<f64, M>>(&fixed_x, &varying(u), self.dt));
        let root = self.dt.sqrt();
        let (fixed_x, fixed_u) = (x.map(Slope::from), u.map(Slope::from));
        let cx = self
            .noise
            .channels::<f64, Slope<f64, N>>(&varying(x), &fixed_u);
        let cu = self
            .noise
            .channels::<f64, Slope<f64, M>>(&fixed_x, &varying(u));
        let channels = (0..W)
            .map(|i| {
                let (cx, cu) = (cx.column(i).into_owned(), cu.column(i).into_owned());
                (
                    cx.map(|c| c.value) * root,
                    jacobian(&cx) * root,
                    jacobian(&cu) * root,
                )
            })
            .collect();
        Model { a, b, channels }
    }

    /// The best changes of the inputs and the best gains, from the end to the start. `None` if there is no lowest cost.
    #[expect(clippy::type_complexity, reason = "used once")]
    fn backward(
        &self,
        plan: &NoisyPlan<N, M>,
        models: &[Model<N, M>],
        caution: f64,
    ) -> Option<(Vec<SVector<f64, M>>, Vec<SMatrix<f64, M, N>>)> {
        let (q, r) = (self.cost.state * self.dt, self.cost.input * self.dt);
        let last = models.len();
        // What a deviation costs from here on: xᵀ S x + 2 sᵀ x.
        let mut value = self.end;
        let mut slope = self.end * (plan.states[last] - self.goal);
        let (mut pushes, mut gains) = (Vec::with_capacity(last), Vec::with_capacity(last));
        for (k, model) in models.iter().enumerate().rev() {
            let (a, b) = (&model.a, &model.b);
            let mut along = r * plan.inputs[k] + b.transpose() * slope;
            let mut state = q * (plan.states[k] - self.goal) + a.transpose() * slope;
            let mut uu = r + b.transpose() * value * b;
            let mut ux = b.transpose() * value * a;
            let mut xx = q + a.transpose() * value * a;
            for (c, cx, cu) in &model.channels {
                along += cu.transpose() * value * c;
                state += cx.transpose() * value * c;
                uu += cu.transpose() * value * cu;
                ux += cu.transpose() * value * cx;
                xx += cx.transpose() * value * cx;
            }
            uu += SMatrix::identity() * caution;
            let root = ((uu + uu.transpose()) * 0.5).cholesky()?;
            let (push, gain) = (-root.solve(&along), root.solve(&ux));
            value = xx - ux.transpose() * gain;
            value = (value + value.transpose()) * 0.5;
            slope = state + ux.transpose() * push;
            pushes.push(push);
            gains.push(gain);
        }
        pushes.reverse();
        gains.reverse();
        Some((pushes, gains))
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix1x3, Matrix2, Matrix3, Vector1, Vector2, Vector3};

    use super::*;
    use crate::systems::DoubleIntegrator;

    /// The example of the notes in which the good gains form two separate intervals.
    fn split() -> Static<3, 1, 1> {
        Static {
            a: Matrix3::new(0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            b: Vector3::new(1.0, 0.0, 0.0),
            c: Matrix1x3::new(1.0, 1.0, 3.0),
            cost: Cost::new(Matrix3::identity(), Matrix1::new(1.0)),
            start: Matrix3::identity(),
        }
    }

    #[test]
    fn the_slope_is_exact() {
        let problem = split();
        for k in [0.85, 2.5] {
            let (_, slope) = problem.evaluate(&Matrix1::new(k)).unwrap();
            let h = 1e-6;
            let cost = |k| problem.cost(&Matrix1::new(k));
            let small = (cost(k + h) - cost(k - h)) / (2.0 * h);
            assert!(
                (slope[0] / small - 1.0).abs() < 1e-6,
                "{k}: {slope} {small}"
            );
        }
    }

    #[test]
    fn with_the_whole_state_descent_finds_the_lqr() {
        let problem = Static {
            c: Matrix3::identity(),
            a: split().a,
            b: split().b,
            cost: split().cost,
            start: Matrix3::identity(),
        };
        let none = SMatrix::<f64, 3, 1>::zeros();
        let lqr = Disturbed::continuous(problem.a, problem.b, none).lqr(&problem.cost);
        let start = Matrix1x3::new(3.0, 5.0, 5.0);
        let found = problem.descend(&start, 1e-9, 5000).unwrap();
        assert!((found - lqr.unwrap().gain).amax() < 1e-7, "{found}");
    }

    struct Tremble;
    impl Noise<2, 1, 1> for Tremble {
        fn channels<S: Real, T: Number<S>>(
            &self,
            _: &SVector<T, 2>,
            u: &SVector<T, 1>,
        ) -> SMatrix<T, 2, 1> {
            Vector2::new(T::zero(), u[0] * T::constant(0.5))
        }
    }

    #[test]
    fn a_linear_task_takes_one_round() {
        let task = NoisyTask {
            system: DoubleIntegrator,
            noise: Tremble,
            cost: Cost::new(SMatrix::identity(), Matrix1::new(0.1)),
            end: SMatrix::identity() * 10.0,
            goal: Vector2::zeros(),
            dt: 0.1,
        };
        let start = Vector2::new(1.0, 0.0);
        let plan = task.plan(&start, &SMatrix::zeros(), &[Vector1::zeros(); 30]);
        // One round that finds it, and one that finds out that it was enough.
        assert!(plan.iterations <= 2, "{}", plan.iterations);
        assert!(plan.spread[30][(0, 0)] > 0.0);
    }

    /// Gusts that grow with the speed.
    struct Gusts;
    impl Noise<2, 1, 1> for Gusts {
        fn channels<S: Real, T: Number<S>>(
            &self,
            x: &SVector<T, 2>,
            _: &SVector<T, 1>,
        ) -> SMatrix<T, 2, 1> {
            Vector2::new(T::zero(), x[1] * T::constant(1.5))
        }
    }

    #[test]
    fn no_gain_is_better_if_noise_grows_with_the_state() {
        let (dt, count) = (0.1, 10);
        let task = NoisyTask {
            system: DoubleIntegrator,
            noise: Gusts,
            cost: Cost::new(SMatrix::identity(), Matrix1::new(0.1)),
            end: SMatrix::identity() * 10.0,
            goal: Vector2::zeros(),
            dt,
        };
        let start = Vector2::new(1.0, 0.0);
        let plan = task.plan(&start, &SMatrix::zeros(), &vec![Vector1::zeros(); count]);

        // The average cost of `u = −K x`, from the exact average of x xᵀ.
        let a = Matrix2::new(1.0, dt, 0.0, 1.0);
        let b = Vector2::new(0.5 * dt * dt, dt);
        let cost = |gains: &[SMatrix<f64, 1, 2>]| {
            let mut square = start * start.transpose();
            let mut sum = 0.0;
            for gain in gains {
                sum += dt * (square + gain.transpose() * gain * square * 0.1).trace();
                let gust = 1.5 * 1.5 * dt * square[(1, 1)];
                let closed = a - b * gain;
                square = closed * square * closed.transpose();
                square[(1, 1)] += gust;
            }
            sum + 10.0 * square.trace()
        };
        let best = cost(&plan.gains);
        assert!(
            (plan.cost / best - 1.0).abs() < 1e-9,
            "{} {best}",
            plan.cost
        );
        for k in 0..count {
            for i in 0..2 {
                for change in [-0.02, 0.02] {
                    let mut gains = plan.gains.clone();
                    gains[k][i] += change;
                    // From rest at the start, the gain of the speed does nothing.
                    assert!(cost(&gains) > best || (k, i) == (0, 1), "{k} {i} {change}");
                }
            }
        }
    }
}
