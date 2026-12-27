//! Policy search with and without a model: picks a form for the controller, and goes downhill in its numbers.
//!
//! A controller such as `u = −K x` or `u = αᵀ φ(x)` has a few parameters, and each choice of them has a cost. Three
//! ways to improve them, from the most knowledge to the least:
//!
//! 1. **The whole model, and it is linear.** [`LqrSearch`] knows the exact cost of a gain and its exact
//!    gradient. This is for understanding. To design an LQR, solve a Riccati equation
//!    ([`skeg::design::lqr`], or `lqr` in `skeg-lab-control`), which is faster and never gets stuck.
//! 2. **A model that can be simulated.** [`ClosedLoop`] simulates a [`System`] with its controller, and works
//!    out how the cost of the whole path changes with each parameter.
//! 3. **Only trials.** [`WeightPerturbation`] changes all parameters at random and correlates that with the
//!    cost. [`ClosedLoop::likelihood_ratio`] does it with the inputs (REINFORCE). Both have the right direction on
//!    average, and [`Perturbation::signal_to_noise`] says how much of an update is that direction.
//!
//! What runs on the robot is [`skeg::tune::Tuner`], a form of 3.
//!
//! # The landscape of LQR
//!
//! The gains that stabilize a system can form a set with dents, so the cost is not convex. Still, every point
//! without a slope is the best gain (Fazel et al., 2018), so all ways downhill end there. That does not hold
//! for much else: with fewer measurements than states, or with a nonlinear system, there are local minima.
//!
//! ```
//! use skeg_lab_optimal::nalgebra::{Matrix1, Matrix2, RowVector2, Vector2};
//! use skeg_lab_optimal::policy_search::{Direction, LqrSearch, Time};
//!
//! // A brick on ice with the cost ∫ |x|² + u² dt. The best gain is (1, √3).
//! let search = LqrSearch {
//!     time: Time::Continuous,
//!     a: Matrix2::new(0.0, 1.0, 0.0, 0.0),
//!     b: Vector2::new(0.0, 1.0),
//!     q: Matrix2::identity(),
//!     r: Matrix1::identity(),
//!     starts: Matrix2::identity(),
//! };
//! let path = search.descend(RowVector2::new(3.0, 1.0), Direction::Gradient, 1.0, 200).unwrap();
//! let gain = path.gains.last().unwrap();
//! assert!((gain - RowVector2::new(1.0, 3f64.sqrt())).norm() < 1e-6);
//! ```

use nalgebra::{DVector, SMatrix, SVector};
use rand::Rng;
use rand_distr::{Distribution, StandardNormal, StandardUniform};
use skeg::{
    optimize::{Number, Slope},
    real::Real,
};
use skeg_lab_control::{dlyap, lyap};
use skeg_lab_core::{Mat, linalg::eigenvalues};

use crate::{
    System,
    systems::{jacobian, varying},
};

/// Whether a linear system moves all the time or in steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Time {
    /// `ẋ = A x + B u`, and the cost is an integral.
    Continuous,
    /// `x[k+1] = A x[k] + B u[k]`, and the cost is a sum.
    Discrete,
}

/// What `u = −K x` costs from now to forever, `xᵀ Q x + uᵀ R u`, as a function of the gain `K`.
///
/// The cost depends on where it starts, so this is the average over random starts around 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LqrSearch<const N: usize, const M: usize> {
    /// Which kind of system `A` and `B` describe.
    pub time: Time,
    /// `A`.
    pub a: SMatrix<f64, N, N>,
    /// `B`.
    pub b: SMatrix<f64, N, M>,
    /// `Q`, symmetric and without negative eigenvalues.
    pub q: SMatrix<f64, N, N>,
    /// `R`, symmetric with positive eigenvalues.
    pub r: SMatrix<f64, M, M>,
    /// `Ω`, the covariance of the starts. It must reach all states. The best gain does not depend on it, but the
    /// way there does.
    pub starts: SMatrix<f64, N, N>,
}

/// All about one gain. See [`LqrSearch::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evaluation<const N: usize, const M: usize> {
    /// The average cost, `tr(P Ω)`.
    pub cost: f64,
    /// `P`: from the state `x`, it costs `xᵀ P x`.
    pub cost_to_go: SMatrix<f64, N, N>,
    /// `X`: the integral or sum of `x xᵀ` over time, averaged over the starts.
    pub energy: SMatrix<f64, N, N>,
    /// `∂cost/∂K`, exact.
    pub gradient: SMatrix<f64, M, N>,
    /// `gradient · X⁻¹`. (The natural gradient.)
    pub natural: SMatrix<f64, M, N>,
    /// `(R + Bᵀ P B)⁻¹ · natural`, or `R⁻¹ · natural` in continuous time. (The Gauss–Newton direction.) Half of
    /// it leads to the best gain for `P`, which is a step of policy iteration.
    pub gauss_newton: SMatrix<f64, M, N>,
}

/// Which way to go in [`LqrSearch::descend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Straight downhill. Slow if the cost is a narrow valley.
    Gradient,
    /// Downhill if distances count by how much they change the inputs along the path. It depends much less on
    /// the units of the states.
    Natural,
    /// As if `P` stayed the same. With a step of 0.5, it is [policy iteration](LqrSearch::policy_iteration).
    GaussNewton,
}

/// A path downhill. See [`LqrSearch::descend`].
#[derive(Clone, Debug, PartialEq)]
pub struct Descent<const N: usize, const M: usize> {
    /// The gain at the start and after each step.
    pub gains: Vec<SMatrix<f64, M, N>>,
    /// What each of them costs.
    pub costs: Vec<f64>,
}

impl<const N: usize, const M: usize> LqrSearch<N, M> {
    /// Whether everything goes to 0 with this gain.
    pub fn is_stabilizing(&self, gain: &SMatrix<f64, M, N>) -> bool {
        // Without a verdict on the poles, better say no.
        eigenvalues(to_faer(&(self.a - self.b * gain)).as_ref()).is_ok_and(|poles| {
            poles.iter().all(|pole| match self.time {
                Time::Continuous => pole.re < 0.0,
                Time::Discrete => pole.norm() < 1.0,
            })
        })
    }

    /// What a gain costs, and which way is down. `None` if it does not stabilize the system, because then it
    /// costs infinitely much, or if it is too close to that.
    ///
    /// `P` and `X` each solve a Lyapunov equation. With them, the gradient is `2 E X`, where
    /// `E = (R + Bᵀ P B) K − Bᵀ P A` for steps and `E = R K − Bᵀ P` for continuous time.
    pub fn evaluate(&self, gain: &SMatrix<f64, M, N>) -> Option<Evaluation<N, M>> {
        let closed = self.a - self.b * gain;
        let running = self.q + gain.transpose() * self.r * gain;
        let cost_to_go = self.lyapunov(&closed.transpose(), &running)?;
        let energy = self.lyapunov(&closed, &self.starts)?;
        let push = self.b.transpose() * cost_to_go;
        let (curvature, wanted) = match self.time {
            Time::Continuous => (self.r, push),
            Time::Discrete => (self.r + push * self.b, push * self.a),
        };
        let natural = (curvature * gain - wanted) * 2.0;
        Some(Evaluation {
            cost: (cost_to_go * self.starts).trace(),
            cost_to_go,
            energy,
            gradient: natural * energy,
            natural,
            gauss_newton: curvature.cholesky()?.solve(&natural),
        })
    }

    /// Goes downhill from a gain that stabilizes the system, for `steps` steps or until the cost stops
    /// falling. `None` if the first gain does not.
    ///
    /// Each step is `longest` times the direction, or half of that, or a quarter, until the cost falls by
    /// a fair part of what the slope promises. So it never leaves the stabilizing gains. (Armijo's rule.)
    ///
    /// # Panics
    ///
    /// If `longest` is not above 0.
    pub fn descend(
        &self,
        start: SMatrix<f64, M, N>,
        direction: Direction,
        longest: f64,
        steps: usize,
    ) -> Option<Descent<N, M>> {
        assert!(longest > 0.0, "a step must lead somewhere");
        let mut here = self.evaluate(&start)?;
        let mut path = Descent {
            gains: vec![start],
            costs: vec![here.cost],
        };
        let (mut gain, mut size) = (start, longest);
        for _ in 0..steps {
            let way = match direction {
                Direction::Gradient => here.gradient,
                Direction::Natural => here.natural,
                Direction::GaussNewton => here.gauss_newton,
            };
            let slope = way.dot(&here.gradient);
            // 60 halves make a step too small to change anything.
            let next = (0..60).find_map(|_| {
                let next = gain - way * size;
                let found = self
                    .evaluate(&next)
                    .filter(|found| found.cost < here.cost - 1e-4 * size * slope);
                if found.is_none() {
                    size *= 0.5;
                }
                found.map(|found| (next, found))
            });
            let Some((next, found)) = next else { break };
            (gain, here) = (next, found);
            size = longest.min(size * 2.0);
            path.gains.push(gain);
            path.costs.push(here.cost);
        }
        Some(path)
    }

    /// The gain after each of `steps` rounds: find out what the present one costs from every state, and then
    /// take what is best if the cost afterward is that. `None` if the first gain does not stabilize the system.
    ///
    /// Each round about doubles the number of right digits. (Kleinman's method in continuous time, and
    /// Hewer's in steps. It is Newton's method on the Riccati equation.)
    pub fn policy_iteration(
        &self,
        start: SMatrix<f64, M, N>,
        steps: usize,
    ) -> Option<Vec<SMatrix<f64, M, N>>> {
        let mut gain = start;
        (0..steps)
            .map(|_| {
                gain -= self.evaluate(&gain)?.gauss_newton * 0.5;
                Some(gain)
            })
            .collect()
    }

    /// Solves `F X + X Fᵀ + Q = 0` or `F X Fᵀ − X + Q = 0`. `None` unless `F` is stable.
    fn lyapunov(
        &self,
        f: &SMatrix<f64, N, N>,
        q: &SMatrix<f64, N, N>,
    ) -> Option<SMatrix<f64, N, N>> {
        let (f, q) = (to_faer(f), to_faer(q));
        let x = match self.time {
            Time::Continuous => lyap(f.as_ref(), q.as_ref()),
            Time::Discrete => dlyap(f.as_ref(), q.as_ref()),
        }
        .ok()?;
        let x: SMatrix<f64, N, N> = SMatrix::from_fn(|i, j| x[(i, j)]);
        x.iter().all(|x| x.is_finite()).then_some(x)
    }
}

fn to_faer<const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> Mat {
    Mat::from_fn(R, C, |i, j| m[(i, j)])
}

/// A controller with `P` parameters: `u = π(parameters, x)`.
pub trait ParametricPolicy<const N: usize, const M: usize, const P: usize> {
    /// The input. Smooth in the parameters and in the state, and generic, so that derivatives are exact.
    fn input<S: Real, T: Number<S>>(
        &self,
        parameters: &SVector<T, P>,
        x: &SVector<T, N>,
    ) -> SVector<T, M>;
}

/// What a path costs.
pub trait PathCost<const N: usize, const M: usize> {
    /// The cost per second.
    fn rate<S: Real, T: Number<S>>(&self, x: &SVector<T, N>, u: &SVector<T, M>) -> T;

    /// The cost of where it ends. It stands for everything after that.
    fn end<S: Real, T: Number<S>>(&self, x: &SVector<T, N>) -> T;
}

/// A [`System`] that is steered by a [`ParametricPolicy`] for a while.
///
/// The controller looks at the state at the start of each step, and holds its input until the next. The state moves by
/// [`System::step`], and the cost counts the start of each step for all of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosedLoop<Y, F, L> {
    /// What moves.
    pub system: Y,
    /// What steers it.
    pub policy: F,
    /// What it costs.
    pub cost: L,
    /// The length of a step in seconds.
    pub dt: f64,
    /// The number of steps.
    pub steps: usize,
}

impl<Y, F, L> ClosedLoop<Y, F, L> {
    /// The states from `start` on, one more than there are steps, and the inputs.
    pub fn simulate<const N: usize, const M: usize, const P: usize>(
        &self,
        parameters: &SVector<f64, P>,
        start: &SVector<f64, N>,
    ) -> (Vec<SVector<f64, N>>, Vec<SVector<f64, M>>)
    where
        Y: System<N, M>,
        F: ParametricPolicy<N, M, P>,
    {
        let mut inputs = Vec::with_capacity(self.steps);
        let states = self.system.simulate(start, self.dt, self.steps, |_, x| {
            let u = self.policy.input::<f64, f64>(parameters, x);
            inputs.push(u);
            u
        });
        (states, inputs)
    }

    /// The cost from one start.
    pub fn cost<const N: usize, const M: usize, const P: usize>(
        &self,
        parameters: &SVector<f64, P>,
        start: &SVector<f64, N>,
    ) -> f64
    where
        Y: System<N, M>,
        F: ParametricPolicy<N, M, P>,
        L: PathCost<N, M>,
    {
        let (states, inputs) = self.simulate(parameters, start);
        self.path_cost(&states, &inputs)
    }

    fn path_cost<const N: usize, const M: usize>(
        &self,
        states: &[SVector<f64, N>],
        inputs: &[SVector<f64, M>],
    ) -> f64
    where
        L: PathCost<N, M>,
    {
        let running: f64 = states
            .iter()
            .zip(inputs)
            .map(|(x, u)| self.cost.rate::<f64, f64>(x, u))
            .sum();
        running * self.dt + self.cost.end::<f64, f64>(&states[self.steps])
    }

    /// The cost from one start, and how it changes with each parameter.
    ///
    /// It simulates once, and then goes back along the path and collects what each step does to the
    /// rest of the cost, in the time of a few simulations, however many parameters there are. (The adjoint
    /// method, or backpropagation through time.) The derivatives are exact up to rounding.
    pub fn gradient<const N: usize, const M: usize, const P: usize>(
        &self,
        parameters: &SVector<f64, P>,
        start: &SVector<f64, N>,
    ) -> (f64, SVector<f64, P>)
    where
        Y: System<N, M>,
        F: ParametricPolicy<N, M, P>,
        L: PathCost<N, M>,
    {
        let (states, inputs) = self.simulate(parameters, start);
        // How the rest of the cost changes with the state.
        let mut later: SVector<f64, N> = self
            .cost
            .end::<f64, Slope<f64, N>>(&varying(&states[self.steps]))
            .slopes
            .into();
        let mut gradient = SVector::<f64, P>::zeros();
        for (x, u) in states.iter().zip(&inputs).rev() {
            let (next_x, next_u) = self.step_jacobians(x, u);
            let rate_x: SVector<f64, N> = self
                .cost
                .rate::<f64, Slope<f64, N>>(&varying(x), &u.map(Into::into))
                .slopes
                .into();
            let rate_u: SVector<f64, M> = self
                .cost
                .rate::<f64, Slope<f64, M>>(&x.map(Into::into), &varying(u))
                .slopes
                .into();
            // What the input does, now and later. The controller passes that on to its parameters, and to the
            // state that it looked at.
            let input = rate_u * self.dt + next_u.tr_mul(&later);
            let by_parameters = self.input_jacobian(parameters, x);
            let by_state = jacobian(
                &self
                    .policy
                    .input::<f64, Slope<f64, N>>(&parameters.map(Into::into), &varying(x)),
            );
            gradient += by_parameters.tr_mul(&input);
            later = rate_x * self.dt + next_x.tr_mul(&later) + by_state.tr_mul(&input);
        }
        (self.path_cost(&states, &inputs), gradient)
    }

    /// The mean of [`gradient`](Self::gradient) over several starts: how well a controller does in
    /// general, and not from one state.
    ///
    /// # Panics
    ///
    /// If there are no starts.
    pub fn mean_gradient<const N: usize, const M: usize, const P: usize>(
        &self,
        parameters: &SVector<f64, P>,
        starts: &[SVector<f64, N>],
    ) -> (f64, SVector<f64, P>)
    where
        Y: System<N, M>,
        F: ParametricPolicy<N, M, P>,
        L: PathCost<N, M>,
    {
        assert!(!starts.is_empty(), "it must start somewhere");
        let (cost, gradient) = starts
            .iter()
            .map(|start| self.gradient(parameters, start))
            .fold((0.0, SVector::zeros()), |sum, one| {
                (sum.0 + one.0, sum.1 + one.1)
            });
        let part = 1.0 / starts.len() as f64;
        (cost * part, gradient * part)
    }

    /// Tries normal noise with the standard deviation `sigma` on all inputs once, and guesses from the
    /// cost alone how it changes with the parameters. Returns the cost and the guess.
    ///
    /// It never asks the system or the cost for a derivative, only the controller. A single guess is mostly
    /// noise, but the mean of many is the gradient of the mean cost with that noise. An input only gets
    /// credit for what comes after it. (The likelihood ratio method, or REINFORCE.) A `baseline` that is close to the
    /// usual cost makes the guesses better, and never wrong.
    pub fn likelihood_ratio<const N: usize, const M: usize, const P: usize>(
        &self,
        parameters: &SVector<f64, P>,
        start: &SVector<f64, N>,
        sigma: f64,
        baseline: f64,
        rng: &mut (impl Rng + ?Sized),
    ) -> (f64, SVector<f64, P>)
    where
        Y: System<N, M>,
        F: ParametricPolicy<N, M, P>,
        L: PathCost<N, M>,
    {
        // The sum so far of ∇ log p(u | x) = (∂π/∂α)ᵀ (u − π) / σ².
        let mut score = SVector::<f64, P>::zeros();
        let (mut cost, mut guess) = (0.0, SVector::zeros());
        let mut x = *start;
        for _ in 0..self.steps {
            let noise: SVector<f64, M> =
                SVector::from_fn(|_, _| Perturbation::Gaussian.sample(sigma, rng));
            let u = self.policy.input::<f64, f64>(parameters, &x) + noise;
            score += self.input_jacobian(parameters, &x).tr_mul(&noise) / (sigma * sigma);
            let now = self.cost.rate::<f64, f64>(&x, &u) * self.dt;
            cost += now;
            guess += score * now;
            x = self.system.step(&x, &u, self.dt);
        }
        let end = self.cost.end::<f64, f64>(&x);
        (cost + end, guess + score * (end - baseline))
    }

    /// `∂π/∂α`.
    fn input_jacobian<const N: usize, const M: usize, const P: usize>(
        &self,
        parameters: &SVector<f64, P>,
        x: &SVector<f64, N>,
    ) -> SMatrix<f64, M, P>
    where
        F: ParametricPolicy<N, M, P>,
    {
        jacobian(
            &self
                .policy
                .input::<f64, Slope<f64, P>>(&varying(parameters), &x.map(Into::into)),
        )
    }

    /// How the state after a step changes with the one before and with the input.
    fn step_jacobians<const N: usize, const M: usize>(
        &self,
        x: &SVector<f64, N>,
        u: &SVector<f64, M>,
    ) -> (SMatrix<f64, N, N>, SMatrix<f64, N, M>)
    where
        Y: System<N, M>,
    {
        let by_state = skeg::sim::rk4(
            |x| {
                self.system
                    .rates::<f64, Slope<f64, N>>(x, &u.map(Into::into))
            },
            &varying(x),
            self.dt,
        );
        let u = varying(u);
        let by_input = skeg::sim::rk4(
            |x| self.system.rates::<f64, Slope<f64, M>>(x, &u),
            &x.map(Into::into),
            self.dt,
        );
        (jacobian(&by_state), jacobian(&by_input))
    }
}

/// Random changes with a mean of 0, the same for each parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Perturbation {
    /// Normally distributed.
    Gaussian,
    /// Evenly distributed from `−√3 σ` to `√3 σ`.
    Uniform,
    /// `σ` or `−σ`, equally often. This has the least noise of all, and is what
    /// [`Tuner`](skeg::tune::Tuner) does.
    Signs,
}

impl Perturbation {
    /// A random change with the standard deviation `sigma`.
    pub fn sample(self, sigma: f64, rng: &mut (impl Rng + ?Sized)) -> f64 {
        let unit = match self {
            Self::Gaussian => StandardNormal.sample(rng),
            Self::Uniform => {
                let part: f64 = StandardUniform.sample(rng);
                (2.0 * part - 1.0) * 3f64.sqrt()
            }
            Self::Signs => {
                let is_up: bool = StandardUniform.sample(rng);
                if is_up { 1.0 } else { -1.0 }
            }
        };
        sigma * unit
    }

    /// The mean of the fourth power, divided by `σ⁴`: 3, 9/5 or 1.
    pub const fn kurtosis(self) -> f64 {
        match self {
            Self::Gaussian => 3.0,
            Self::Uniform => 1.8,
            Self::Signs => 1.0,
        }
    }

    /// How much of an update of [`WeightPerturbation`] is signal: the squared length of the mean update, divided by the
    /// mean squared distance to it. For a cost that is a straight line over the size of a change, and
    /// without other noise.
    ///
    /// It is `1 / (P − 2 + kurtosis)` for `P` parameters, so `1 / (P + 1)` for Gaussian changes and
    /// `1 / (P − 1/5)` for uniform ones. More parameters make it worse, and nothing else counts, not
    /// even `σ`. It is infinite for signs with one parameter, because then each update is just right.
    pub const fn signal_to_noise(self, parameters: usize) -> f64 {
        self.signal_to_noise_with_error(parameters, 0.0)
    }

    /// The same if the cost itself is noisy, or the baseline is off.
    ///
    /// `error` is the root mean square of `cost − baseline` that has nothing to do with the change, divided by `σ`
    /// times the length of the gradient. Each parameter then adds `error²` to the noise. This is where `σ`
    /// matters: larger changes make the same error smaller. Without a baseline (plain REINFORCE), the error is the
    /// whole cost.
    pub const fn signal_to_noise_with_error(self, parameters: usize, error: f64) -> f64 {
        let count = parameters as f64;
        1.0 / (count - 2.0 + self.kurtosis() + count * error * error)
    }
}

/// What a trial is compared with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Baseline {
    /// Nothing. (This is REINFORCE for a policy that draws its parameters at random.)
    Zero,
    /// A second trial without a change, before each one with a change.
    Evaluated,
    /// A running average of the trials so far. The newest one counts `weight`, from 0 to 1.
    Estimated {
        /// How much the newest trial counts.
        weight: f64,
    },
}

/// Improves parameters from the cost of trials alone.
///
/// ```text
/// α ← α − rate / σ² · (g(α + β) − baseline) · β,    β random with the standard deviation σ
/// ```
///
/// If the cost `g` is about straight over the size of `β`, the mean of the update is `−rate · ∂g/∂α`, whatever the
/// baseline is. But a bad baseline makes it much noisier.
///
/// Keep `rate · |∂g/∂α|` below `σ`, so that an update is not larger than a change. Otherwise, an estimated baseline
/// is about parameters that are long gone, and the search can leave the region where the controller works. From
/// there, no slope leads back. [`Tuner`](skeg::tune::Tuner) enforces that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightPerturbation {
    /// How the random changes are distributed.
    pub perturbation: Perturbation,
    /// The standard deviation of the changes.
    pub sigma: f64,
    /// The step size.
    pub rate: f64,
    /// What a trial is compared with.
    pub baseline: Baseline,
}

/// What [`WeightPerturbation::run`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct Trials {
    /// The parameters at the start and after each trial, without the random change.
    pub parameters: Vec<DVector<f64>>,
    /// What each trial cost.
    pub costs: Vec<f64>,
}

impl WeightPerturbation {
    /// One update for a known baseline: what to add to `parameters`. Also returns the cost of the trial.
    pub fn update(
        &self,
        parameters: &DVector<f64>,
        baseline: f64,
        cost: &mut impl FnMut(&DVector<f64>) -> f64,
        rng: &mut (impl Rng + ?Sized),
    ) -> (DVector<f64>, f64) {
        let change = DVector::from_fn(parameters.len(), |_, _| {
            self.perturbation.sample(self.sigma, rng)
        });
        let tried = cost(&(parameters + &change));
        let factor = -self.rate / (self.sigma * self.sigma) * (tried - baseline);
        (change * factor, tried)
    }

    /// Improves parameters with that many trials. `cost` may be different each time.
    ///
    /// An [evaluated](Baseline::Evaluated) baseline takes every other trial. An
    /// [estimated](Baseline::Estimated) one takes the first one, to know where it is.
    pub fn run(
        &self,
        start: DVector<f64>,
        trials: usize,
        mut cost: impl FnMut(&DVector<f64>) -> f64,
        rng: &mut (impl Rng + ?Sized),
    ) -> Trials {
        let mut done = Trials {
            parameters: vec![start.clone()],
            costs: Vec::with_capacity(trials),
        };
        let mut here = start;
        let mut baseline = None;
        while done.costs.len() < trials {
            let known = match self.baseline {
                Baseline::Zero => Some(0.0),
                Baseline::Evaluated | Baseline::Estimated { .. } => baseline,
            };
            if let Some(known) = known {
                let (update, tried) = self.update(&here, known, &mut cost, rng);
                here += update;
                done.costs.push(tried);
                baseline = match self.baseline {
                    Baseline::Estimated { weight } => Some(known + weight * (tried - known)),
                    Baseline::Zero | Baseline::Evaluated => None,
                };
            } else {
                let plain = cost(&here);
                done.costs.push(plain);
                baseline = Some(plain);
            }
            done.parameters.push(here.clone());
        }
        done
    }
}
