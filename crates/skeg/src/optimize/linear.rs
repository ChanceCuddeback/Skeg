//! Model predictive control for linear models, solved with next to no computing.
//!
//! [`LinearMpc`] is for a system that moves in straight lines, `next = A x + B u + drift`, with a cost of
//! squares and a lowest and a highest value for each input and for some of the states. That is less than an
//! [`Mpc`](super::Mpc) can do, but it finds the best plan of all. For a small problem both take about as long;
//! with more states and limits in the way, this one is much faster.
//!
//! For a short plan, an [`ExactMpc`](super::exact::ExactMpc) is many times faster still. This one needs less memory if the
//! plan is long: it grows with its length, and not with the square of that.
//!
//! # How it works
//!
//! Without limits, the best input is a gain times the state (an LQR), and all gains can be computed once
//! in advance. Only the limits are hard. So it keeps two copies of the plan. One moves as the model does,
//! the other one keeps the limits. In each round,
//!
//! 1. the first copy becomes the best plan for the cost and for being close to the second. That is an LQR
//!    problem again, always with the same gains, so it takes one pass backward and one forward, without
//!    solving any equations.
//! 2. the second copy becomes the first one, with everything beyond a limit cut off.
//! 3. whatever they still disagree about adds up in a price, which pulls them together in the next round.
//!
//! (This is known as ADMM, the alternating direction method of multipliers. The gains that never change
//! are the idea of `TinyMPC`: Nguyen, Schoedel, Alavilli, Plancher and Manchester, 2024. That one keeps a single
//! gain for all steps, which changes the cost of the end a bit. This one keeps a gain for each step, so that the
//! plan is the best one for just the cost that you give, for a few more numbers in memory.)
//!
//! The next problem is almost the same as the last one, so it starts from the last plan and its prices, and
//! often needs only a few rounds.
//!
//! ```
//! use skeg::{Controller, Elapsed, design::{DesignError, sample}};
//! use skeg::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2};
//! use skeg::optimize::{linear::{LinearMpc, LinearTask}, sets::Range};
//!
//! // A cart on a rail, driven by its acceleration.
//! let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1);
//! let error = Matrix2::from_diagonal(&Vector2::new(1.0, 0.1));
//!
//! // Design in `f64`. At most 1 m/s², and at most 0.5 m/s.
//! let task = LinearTask::new(model, error, Matrix1::new(0.1), Range::within(1.0))?
//!     .with_outputs(RowVector2::new(0.0, 1.0), Range::within(0.5));
//!
//! // Run in `f32`: plan 20 steps of 0.1 s.
//! let mut control = LinearMpc::<f64, 2, 1, 20, 1>::new(task, 0.1)?.cast::<f32>();
//! control.set_target(Vector2::new(2.0, 0.0), Vector1::zeros());
//!
//! let (a, b) = (model.transition.cast::<f32>(), model.input.cast::<f32>());
//! let mut state = Vector2::zeros();
//! let mut time = Elapsed::START;
//! for _ in 0..80 {
//!     let decision = control.step(&state, time).expect("a valid state");
//!     assert!(decision.input[0].abs() <= 1.0 && state[1] < 0.51);
//!     state = a * state + b * decision.input;
//!     time = Elapsed::seconds(0.1);
//! }
//! assert!((state[0] - 2.0).abs() < 0.01);
//! # Ok::<(), DesignError>(())
//! ```

use core::{array, task::Poll};

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    Decision, Status,
    sets::{Cast, Range, Set},
    tube::Planner,
};
use crate::{
    Anytime, Controller, Elapsed,
    design::{DesignError, Sampled, lqr},
    real::{Real, all_finite, real, symmetric},
};

/// How a linear system moves, and what is good and bad.
///
/// `N` is the size of the state, `M` the number of inputs, and `C` the number of outputs with limits.
///
/// A plan costs `(x - target)' error (x - target) + (u - usual)' effort (u - usual)` in each step, and the
/// state at its end costs the same with `last` instead of `error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearTask<
    T,
    const N: usize,
    const M: usize,
    const C: usize = 0,
    U = Range<T, M>,
    Y = Range<T, C>,
> {
    /// How the state moves in one step.
    pub model: Sampled<T, N, M>,
    /// How bad it is to be off, after each step but the last one. Symmetric, without negative eigenvalues.
    pub error: SMatrix<T, N, N>,
    /// How expensive inputs are. Symmetric, and all eigenvalues above 0.
    pub effort: SMatrix<T, M, M>,
    /// How bad it is to be off at the end of the plan. It stands for everything after that. Like `error`.
    pub last: SMatrix<T, N, N>,
    /// Which inputs are allowed.
    pub inputs: U,
    /// Which numbers have limits: `outputs * state`. One row for each.
    pub outputs: SMatrix<T, C, N>,
    /// What they are allowed to be after each step.
    pub limits: Y,
}

impl<T: Real, const N: usize, const M: usize, U> LinearTask<T, N, M, 0, U> {
    /// Only the inputs have limits. The end of the plan costs what an [LQR](lqr) would pay from there on
    /// if there were no limits. So a plan is as good as one that goes on forever, provided that the limits no
    /// longer matter at its end.
    ///
    /// # Errors
    ///
    /// As for [`lqr`]. If you know the last cost, fill in the fields yourself. Then there need not be an LQR.
    pub fn new(
        model: Sampled<T, N, M>,
        error: SMatrix<T, N, N>,
        effort: SMatrix<T, M, M>,
        inputs: U,
    ) -> Result<Self, DesignError> {
        let gain = lqr(&model, &error, &effort)?;
        // What that costs forever: each round adds up twice as many steps as the one before.
        let mut last = symmetric(error + gain.transpose() * effort * gain);
        let mut ahead = model.transition - model.input * gain;
        for _ in 0..60 {
            last += symmetric(ahead.transpose() * last * ahead);
            ahead *= ahead;
        }
        if !all_finite(&last) {
            return Err(DesignError::NoSolution);
        }
        Ok(Self {
            model,
            error,
            effort,
            last,
            inputs,
            outputs: SMatrix::zeros(),
            limits: Range::within(T::zero()),
        })
    }

    /// Also keeps `outputs * state` within limits. For a speed, that is a row with a single 1.
    ///
    /// It keeps them after each step, and not in between, nor in the state that it starts from, since
    /// nothing can be done about that. They hold as far as the plan is [solved](Status::Solved).
    #[must_use]
    pub fn with_outputs<const C: usize, Y>(
        self,
        outputs: SMatrix<T, C, N>,
        limits: Y,
    ) -> LinearTask<T, N, M, C, U, Y> {
        LinearTask {
            model: self.model,
            error: self.error,
            effort: self.effort,
            last: self.last,
            inputs: self.inputs,
            outputs,
            limits,
        }
    }
}

/// What a [`LinearMpc`] remembers: its last plan, and what the limits cost it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct LinearMpcState<S, const M: usize, const H: usize, const C: usize = 0> {
    /// The copy of the inputs that keeps the limits, and how much the other copy pushed against them.
    inputs: SMatrix<S, M, H>,
    input_prices: SMatrix<S, M, H>,
    /// The same for the outputs.
    outputs: SMatrix<S, C, H>,
    output_prices: SMatrix<S, C, H>,
    /// How much of a step has passed since the plan last moved on.
    passed: S,
}

impl<S: Real, const M: usize, const H: usize, const C: usize> LinearMpcState<S, M, H, C> {
    fn blank() -> Self {
        Self {
            inputs: SMatrix::zeros(),
            input_prices: SMatrix::zeros(),
            outputs: SMatrix::zeros(),
            output_prices: SMatrix::zeros(),
            passed: S::zero(),
        }
    }

    /// What is left of it after so many steps (to the nearest one). The last column stays for new steps.
    fn after(&self, steps: S) -> Self {
        let Some((gone, passed)) = whole_steps(self.passed + steps, H) else {
            return Self::blank();
        };
        Self {
            inputs: moved_on(&self.inputs, gone),
            input_prices: moved_on(&self.input_prices, gone),
            outputs: moved_on(&self.outputs, gone),
            output_prices: moved_on(&self.output_prices, gone),
            passed,
        }
    }
}

/// How many whole steps have passed, to the nearest one, and what is left. `None` if that is `most` or more.
pub(super) fn whole_steps<S: Real>(mut passed: S, most: usize) -> Option<(usize, S)> {
    if passed >= real::<S>(most as f64) {
        return None;
    }
    let mut gone = 0;
    while passed >= real::<S>(0.5) {
        passed -= S::one();
        gone += 1;
    }
    Some((gone, passed))
}

fn moved_on<S: Real, const R: usize, const H: usize>(
    m: &SMatrix<S, R, H>,
    steps: usize,
) -> SMatrix<S, R, H> {
    SMatrix::from_fn(|i, k| m[(i, (k + steps).min(H - 1))])
}

/// Plans `H` steps ahead for a linear system with limits, does the first one, and plans again. (Linear
/// model predictive control.) See the [module docs](self) for an example and for how it works.
///
/// `N` is the size of the state, `M` the number of inputs, and `C` the number of outputs with limits.
///
/// If no limit is in the way, it does the same as an [LQR](crate::feedback::StateFeedback). If only the first
/// input is ever at its limit, that is still nearly as good, and much simpler. It is worth it if something
/// has to brake in time, or if several inputs have to make up for one that is at its limit.
///
/// # Time and memory
///
/// Each round takes about `4 H (N² + 2 N M + M² / 2 + N C)` multiplications and additions, whatever the
/// numbers are. So measure one on your chip, and set [`with_rounds`](Self::with_rounds). It is also
/// [`Anytime`], one round at a time.
///
/// It keeps `H` gains of `M` by `N` and as many matrices of `M` by `M`, and about 10 numbers for each input
/// and state of each step.
///
/// # Precision
///
/// All of it is safe in `f32`. [`new`](Self::new) adds up squares from the end of the plan to its start, and
/// that loses few digits, also with short steps. But work out the [last cost](LinearTask::new) in `f64`,
/// because that is an [LQR](lqr) design, and [`cast`](Self::cast) the result.
///
/// If the system is unstable, a small change at first makes a large one at the end. If it grows by a
/// factor of 30 within the plan, about 3 digits of the inputs are left in `f32`. So plan about as long as the system
/// takes to react, and not much longer.
///
/// # What it cannot do
///
/// - **It cannot keep a limit that nobody can keep.** The inputs always keep theirs. But if a gust pushes
///   the state where no input helps in time, no plan keeps the limits of the outputs. Then it does not
///   settle, and its prices grow from step to step, which takes long to undo. **[Set a price](Self::with_price)
///   if that can happen.** On real hardware it can. Look at [`Decision::excess`], and do not rely on this for
///   safety.
/// - **A plan that keeps the limits now may lead where that is impossible.** It only sees `H` steps ahead.
///   Plan at least as long as it takes to stop.
/// - **It does not know how wrong the model is.** A constant push leads to a constant error. If you can
///   estimate the push, say so with [`set_drift`](Self::set_drift).
/// - **It takes many rounds if the numbers are very unequal,** such as inputs that cost next to nothing. If
///   it is often [out of time](Status::OutOfTime), make `effort` larger.
#[derive(Clone, Copy, Debug)]
pub struct LinearMpc<
    S,
    const N: usize,
    const M: usize,
    const H: usize,
    const C: usize = 0,
    U = Range<S, M>,
    Y = Range<S, C>,
> {
    task: LinearTask<S, N, M, C, U, Y>,
    /// How long a step is, in seconds.
    step: S,
    /// What to add to each input for each unit of the state before the step, and the inverse of how
    /// steeply the cost grows with the input.
    gains: [SMatrix<S, M, N>; H],
    inverses: [SMatrix<S, M, M>; H],
    /// How much a disagreement between the two copies counts.
    weights: (SVector<S, M>, SVector<S, C>),
    /// Where to go after each step, and the inputs that this usually takes.
    targets: SMatrix<S, N, H>,
    usual: SMatrix<S, M, H>,
    drift: SVector<S, N>,
    /// How much the drift of each step changes the slope of all later costs.
    pushes: SMatrix<S, N, H>,
    rounds: u32,
    tolerance: S,
    price: S,
    memory: LinearMpcState<S, M, H, C>,
    run: Option<Run<S, N, M, H, C>>,
}

/// A plan in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, const N: usize, const M: usize, const H: usize, const C: usize> {
    from: SVector<S, N>,
    /// The slopes of the cost if all states and inputs were 0. No round changes them.
    slopes: (SMatrix<S, N, H>, SMatrix<S, M, H>),
    plan: LinearMpcState<S, M, H, C>,
    /// The time since the plan that it remembers, in seconds.
    waited: S,
    rounds: u32,
    settled: bool,
    is_late: bool,
}

/// The gain of each step, and the inverse of how steeply the cost grows with its input.
type Gains<S, const N: usize, const M: usize, const H: usize> =
    ([SMatrix<S, M, N>; H], [SMatrix<S, M, M>; H]);

impl<S, U, Y, const N: usize, const M: usize, const H: usize, const C: usize>
    LinearMpc<S, N, M, H, C, U, Y>
where
    S: Real,
    U: Set<S, M> + Copy,
    Y: Set<S, C> + Copy,
{
    /// Computes all gains. `seconds` is the time that one step of the model takes.
    ///
    /// It takes about as long as 100 rounds, once.
    ///
    /// # Errors
    ///
    /// [`DesignError::NoSolution`] if a cost is not valid, or if the numbers get out of hand.
    ///
    /// # Panics
    ///
    /// If `seconds` is not above 0, or if there are no steps.
    pub fn new(task: LinearTask<S, N, M, C, U, Y>, seconds: S) -> Result<Self, DesignError> {
        assert!(H > 0, "a plan needs steps");
        assert!(
            seconds > S::zero() && FloatCore::is_finite(seconds),
            "a step must take some time"
        );
        let mut new = Self {
            task,
            step: seconds,
            gains: [SMatrix::zeros(); H],
            inverses: [SMatrix::zeros(); H],
            weights: (SVector::zeros(), SVector::zeros()),
            targets: SMatrix::zeros(),
            usual: SMatrix::zeros(),
            drift: SVector::zeros(),
            pushes: SMatrix::zeros(),
            rounds: 100,
            tolerance: real(1e-3),
            price: <S as FloatCore>::infinity(),
            memory: LinearMpcState::blank(),
            run: None,
        };
        // Without weights at first, to see how strongly everything reacts.
        (new.gains, new.inverses) = new.find_gains()?;
        new.weights = new.even(new.good_weights());
        (new.gains, new.inverses) = new.find_gains()?;
        Ok(new)
    }

    /// The same in another precision, such as `f32` after a design in `f64`. It forgets its plan.
    ///
    /// The limits are rounded to the nearest number, too.
    pub fn cast<T: Real>(&self) -> LinearMpc<T, N, M, H, C, U::Output, Y::Output>
    where
        U: Cast<T>,
        Y: Cast<T>,
    {
        LinearMpc {
            task: LinearTask {
                model: Sampled {
                    transition: cast(&self.task.model.transition),
                    input: cast(&self.task.model.input),
                },
                error: cast(&self.task.error),
                effort: cast(&self.task.effort),
                last: cast(&self.task.last),
                inputs: self.task.inputs.cast(),
                outputs: cast(&self.task.outputs),
                limits: self.task.limits.cast(),
            },
            step: number(self.step),
            gains: self.gains.map(|gain| cast(&gain)),
            inverses: self.inverses.map(|inverse| cast(&inverse)),
            weights: (cast(&self.weights.0), cast(&self.weights.1)),
            targets: cast(&self.targets),
            usual: cast(&self.usual),
            drift: cast(&self.drift),
            pushes: cast(&self.pushes),
            rounds: self.rounds,
            tolerance: number(self.tolerance),
            price: number(self.price),
            memory: LinearMpcState::blank(),
            run: None,
        }
    }

    /// How many rounds it may take for one plan. It is 100 unless you change it.
    ///
    /// It always takes one more pass at the end, to see where the plan leads.
    #[must_use]
    pub const fn with_rounds(mut self, most: u32) -> Self {
        self.rounds = most;
        self
    }

    /// When a plan is good enough: if the two copies of each input and output differ by at most this, and no longer
    /// change by more in a round. It is 0.001 unless you change it.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// What it may cost at most to keep the limits of the outputs: so much for each unit beyond a limit,
    /// after each step. Without this, they count more than anything else.
    ///
    /// As long as keeping a limit is worth less, the plan is the same as without a price. If it is
    /// impossible, there still is a best plan, which breaks the limits as little as makes sense, and its
    /// status is [`Stuck`](Status::Stuck). (This is known as an exact penalty, or soft constraints.)
    ///
    /// Take 10 to 100 times what a bad plan costs, for each unit.
    #[must_use]
    pub const fn with_price(mut self, price: S) -> Self {
        self.price = price;
        self
    }

    /// How much a disagreement between the two copies of each input and of each output counts (`ρ` in
    /// textbooks). It has no influence on the best plan, only on how fast it is found.
    ///
    /// [`new`](Self::new) chooses them so that it works well for most tasks. If yours takes long, try 3 times
    /// more and less. It computes all gains again.
    ///
    /// Numbers that depend on each other, such as those of a [cone](super::sets::Cone), have to count the same. It
    /// takes the geometric mean of the least and the largest weight for them.
    ///
    /// # Errors
    ///
    /// [`DesignError::NoSolution`] if a weight is not above 0, or if the numbers get out of hand.
    pub fn with_weights(
        mut self,
        inputs: SVector<S, M>,
        outputs: SVector<S, C>,
    ) -> Result<Self, DesignError> {
        if !inputs.iter().chain(outputs.iter()).all(|w| *w > S::zero()) {
            return Err(DesignError::NoSolution);
        }
        self.weights = self.even((inputs, outputs));
        (self.gains, self.inverses) = self.find_gains()?;
        self.set_drift(self.drift);
        // The prices are in units of the weights.
        self.memory = LinearMpcState::blank();
        self.run = None;
        Ok(self)
    }

    /// See [`with_weights`](Self::with_weights).
    pub const fn weights(&self) -> (&SVector<S, M>, &SVector<S, C>) {
        (&self.weights.0, &self.weights.1)
    }

    /// The task.
    pub const fn task(&self) -> &LinearTask<S, N, M, C, U, Y> {
        &self.task
    }

    /// Where to go from now on, and the input that it takes to stay there. It costs next to nothing, so do
    /// it before every step if the target moves.
    ///
    /// The plan does not know yet where the target will be later. If you do, use
    /// [`set_path`](Self::set_path).
    pub fn set_target(&mut self, state: SVector<S, N>, input: SVector<S, M>) {
        self.targets = SMatrix::from_fn(|i, _| state[i]);
        self.usual = SMatrix::from_fn(|i, _| input[i]);
    }

    /// Where to be after each step of the plan, and the input that each step takes, one column for each.
    /// The first column is about the end of the step that begins now.
    ///
    /// It does not move on by itself. Set it again before each step.
    pub const fn set_path(&mut self, states: SMatrix<S, N, H>, inputs: SMatrix<S, M, H>) {
        self.targets = states;
        self.usual = inputs;
    }

    /// What is added to the state in each step, whatever the input is: `next = A x + B u + drift`. 0 at
    /// first.
    ///
    /// Use it for a constant push that you know or estimate, or for a model that is a straight line through
    /// a point other than 0. It takes about as long as a few rounds, because it follows the cost through the
    /// plan again.
    pub fn set_drift(&mut self, drift: SVector<S, N>) {
        self.drift = drift;

        let effort = self.input_cost();
        let mut later = self.state_cost(H - 1);
        let mut pushes = SMatrix::<S, N, H>::zeros();
        for k in (0..H).rev() {
            pushes.set_column(k, &(later * drift));
            if k > 0 {
                later = self.state_cost(k - 1) + self.cost_before(k, &effort, &later);
            }
        }
        self.pushes = pushes;
    }

    /// The planned inputs, one column for each step. All of them are allowed.
    pub const fn inputs(&self) -> &SMatrix<S, M, H> {
        &self.memory.inputs
    }

    /// Where the plan leads from a state: the state after each step.
    pub fn states(&self, from: &SVector<S, N>) -> [SVector<S, N>; H] {
        let mut state = *from;
        array::from_fn(|k| {
            state = self.next(&state, &self.memory.inputs.column(k).into_owned());
            state
        })
    }

    fn next(&self, state: &SVector<S, N>, input: &SVector<S, M>) -> SVector<S, N> {
        self.task.model.transition * state + self.task.model.input * input + self.drift
    }

    /// How much the state after step `k` counts, with the weights.
    fn state_cost(&self, k: usize) -> SMatrix<S, N, N> {
        let LinearTask { outputs, .. } = &self.task;
        self.state_error(k)
            + outputs.transpose() * SMatrix::from_diagonal(&self.weights.1) * outputs
    }

    const fn state_error(&self, k: usize) -> &SMatrix<S, N, N> {
        if k + 1 == H {
            &self.task.last
        } else {
            &self.task.error
        }
    }

    /// How much an input counts, with the weights.
    fn input_cost(&self) -> SMatrix<S, M, M> {
        self.task.effort + SMatrix::from_diagonal(&self.weights.0)
    }

    /// What step `k` with its gain and everything `later` cost, as a function of the state before it.
    fn cost_before(
        &self,
        k: usize,
        effort: &SMatrix<S, M, M>,
        later: &SMatrix<S, N, N>,
    ) -> SMatrix<S, N, N> {
        // A sum of squares, so rounding cannot make it negative. (This is known as the Joseph form.)
        let gain = &self.gains[k];
        let closed = self.task.model.transition + self.task.model.input * gain;
        symmetric(gain.transpose() * effort * gain + closed.transpose() * later * closed)
    }

    /// The best gain for each step, from the last one to the first. (Riccati recursion.)
    fn find_gains(&self) -> Result<Gains<S, N, M, H>, DesignError> {
        let Sampled { transition, input } = &self.task.model;
        let effort = self.input_cost();
        let mut found = *self;
        let mut later = self.state_cost(H - 1);
        for k in (0..H).rev() {
            let push = input.transpose() * later;
            let inverse = symmetric(effort + push * input)
                .cholesky()
                .ok_or(DesignError::NoSolution)?
                .inverse();
            found.inverses[k] = inverse;
            found.gains[k] = -inverse * push * transition;
            if !(all_finite(&inverse) && all_finite(&found.gains[k])) {
                return Err(DesignError::NoSolution);
            }
            if k > 0 {
                later = self.state_cost(k - 1) + found.cost_before(k, &effort, &later);
            }
        }
        Ok((found.gains, found.inverses))
    }

    /// Weights that take few rounds. The gains must be those without any.
    ///
    /// For limits on the inputs alone, the best choice is known: the geometric mean of the least and the
    /// most curved direction of the cost (Ghadimi, Teixeira, Shames and Johansson, 2015). The least one is
    /// about the effort itself. For an output, it takes the curvature that is left if all inputs do their best to
    /// move it.
    fn good_weights(&self) -> (SVector<S, M>, SVector<S, C>) {
        let Sampled { transition, input } = &self.task.model;
        let effort = self.task.effort.diagonal();

        // The largest curvature, relative to the effort. (Power iteration.)
        let mut inputs =
            SMatrix::<S, M, H>::from_fn(|i, k| real(1.0 + 0.3 * ((i + 2 * k) % 5) as f64));
        let mut most = S::one();
        for _ in 0..30 {
            let size = inputs.norm();
            inputs.unscale_mut(size);
            let mut states = SMatrix::<S, N, H>::zeros();
            let mut state = SVector::<S, N>::zeros();
            for k in 0..H {
                state = transition * state + input * inputs.column(k);
                states.set_column(k, &state);
            }
            let mut slope = SVector::<S, N>::zeros();
            for k in (0..H).rev() {
                slope += self.state_error(k) * states.column(k);
                let column = self.task.effort * inputs.column(k) + input.transpose() * slope;
                inputs.set_column(k, &column.component_div(&effort));
                slope = transition.transpose() * slope;
            }
            most = inputs.norm();
        }
        let ratio = ComplexField::sqrt(FloatCore::max(most, S::one()));

        // How far the outputs move for each unit of slope.
        let mut reach = SMatrix::<S, N, N>::zeros();
        let mut furthest = SVector::<S, C>::zeros();
        for (gain, inverse) in self.gains.iter().zip(&self.inverses) {
            let closed = transition + input * gain;
            reach = symmetric(
                closed * reach * closed.transpose() + input * inverse * input.transpose(),
            );
            let moves = (self.task.outputs * reach * self.task.outputs.transpose()).diagonal();
            furthest = furthest.zip_map(&moves, FloatCore::max);
        }
        let output = furthest.map(|far| {
            if far > <S as FloatCore>::min_positive_value() {
                S::one() / far
            } else {
                // No input moves it, so it makes no difference.
                S::one()
            }
        });
        (effort * ratio, output)
    }

    /// The same weight for all numbers that depend on each other. Otherwise the nearest point in a set would not be
    /// the best one.
    fn even(&self, weights: (SVector<S, M>, SVector<S, C>)) -> (SVector<S, M>, SVector<S, C>) {
        (
            even(&weights.0, &self.task.inputs.groups()),
            even(&weights.1, &self.task.limits.groups()),
        )
    }

    /// One round. Returns whether both copies agree, or `None` if the numbers got out of hand.
    fn round(
        &self,
        from: &SVector<S, N>,
        slopes: &(SMatrix<S, N, H>, SMatrix<S, M, H>),
        plan: &mut LinearMpcState<S, M, H, C>,
    ) -> Option<bool> {
        let task = &self.task;
        let Sampled { transition, input } = &task.model;
        let (input_weights, output_weights) = &self.weights;

        // Backward: the slope of the cost, as if each step used only its gain.
        let mut extra = SMatrix::<S, M, H>::zeros();
        let mut later = SVector::<S, N>::zeros();
        for k in (0..H).rev() {
            let wanted = plan.outputs.column(k) - plan.output_prices.column(k);
            later += slopes.0.column(k)
                - task.outputs.transpose() * output_weights.component_mul(&wanted);
            let wanted = plan.inputs.column(k) - plan.input_prices.column(k);
            let slope = input.transpose() * later + slopes.1.column(k)
                - input_weights.component_mul(&wanted);
            extra.set_column(k, &-(self.inverses[k] * slope));
            later = transition.transpose() * later + self.gains[k].transpose() * slope;
        }

        // Forward: where that leads. Cut off what is beyond the limits, and remember it.
        let mut state = *from;
        let mut worst = S::zero();
        for (k, gain) in self.gains.iter().enumerate() {
            let wanted = gain * state + extra.column(k);
            state = self.next(&state, &wanted);
            if !(all_finite(&wanted) && all_finite(&state)) {
                return None;
            }
            let (best, price) = split(
                &wanted,
                &plan.inputs.column(k).into_owned(),
                &plan.input_prices.column(k).into_owned(),
                &task.inputs,
                None,
                &mut worst,
            );
            plan.inputs.set_column(k, &best);
            plan.input_prices.set_column(k, &price);
            if C > 0 {
                let half = self.price * real(0.5);
                let (best, price) = split(
                    &(task.outputs * state),
                    &plan.outputs.column(k).into_owned(),
                    &plan.output_prices.column(k).into_owned(),
                    &task.limits,
                    Some(output_weights.map(|weight| half / weight)),
                    &mut worst,
                );
                plan.outputs.set_column(k, &best);
                plan.output_prices.set_column(k, &price);
            }
        }
        Some(worst <= self.tolerance)
    }

    /// Follows the finished plan, and says how good it is.
    fn conclude(&mut self, run: &Run<S, N, M, H, C>) -> Option<Decision<S, M>> {
        let mut plan = run.plan;
        // What is left of an old plan may never have met the limits.
        for k in 0..H {
            let mut input = plan.inputs.column(k).into_owned();
            self.task.inputs.project(&mut input);
            plan.inputs.set_column(k, &input);
        }
        let mut state = run.from;
        let (mut excess, mut given_up) = (S::zero(), S::zero());
        for k in 0..H {
            state = self.next(&state, &plan.inputs.column(k).into_owned());
            if !all_finite(&state) {
                return None;
            }
            let beyond = |output: SVector<S, C>| {
                let mut allowed = output;
                self.task.limits.project(&mut allowed);
                largest(&(output - allowed))
            };
            excess = FloatCore::max(excess, beyond(self.task.outputs * state));
            given_up = FloatCore::max(given_up, beyond(plan.outputs.column(k).into_owned()));
        }
        self.memory = plan;
        let status = if !run.settled {
            Status::OutOfTime
        } else if given_up > self.tolerance {
            Status::Stuck
        } else {
            Status::Solved
        };
        Some(Decision {
            input: plan.inputs.column(0).into_owned(),
            status,
            excess,
            passes: 2 * run.rounds + 1,
        })
    }
}

impl<S, U, Y, const N: usize, const M: usize, const H: usize, const C: usize> Planner<S, N, M>
    for LinearMpc<S, N, M, H, C, U, Y>
where
    S: Real,
    U: Set<S, M> + Copy,
    Y: Set<S, C> + Copy,
{
    fn steps_in(&self, seconds: S) -> Option<usize> {
        let waited = self.run.map_or_else(S::zero, |run| run.waited) + seconds;
        whole_steps(self.memory.passed + waited / self.step, H).map(|(gone, _)| gone)
    }

    fn after(&self, state: &SVector<S, N>, input: &SVector<S, M>) -> SVector<S, N> {
        self.next(state, input)
    }
}

/// The new copy that keeps the limits, and the new price. `most` is how high a price may get.
///
/// `worst` keeps the largest disagreement and the largest change.
fn split<S: Real, const D: usize>(
    wanted: &SVector<S, D>,
    old: &SVector<S, D>,
    price: &SVector<S, D>,
    allowed: &impl Set<S, D>,
    most: Option<SVector<S, D>>,
    worst: &mut S,
) -> (SVector<S, D>, SVector<S, D>) {
    // Going a bit too far saves rounds. (This is known as over-relaxation.)
    let ahead = real::<S>(1.6);
    let point = wanted * ahead + old * (S::one() - ahead) + price;
    let mut best = point;
    allowed.project(&mut best);
    let mut price = point - best;
    if let Some(most) = most {
        price = cut(&price, &most, &allowed.groups());
        // Beyond that price, the limit gives way.
        best = point - price;
    }
    let off = FloatCore::max(largest(&(wanted - best)), largest(&(best - old)));
    *worst = FloatCore::max(*worst, off);
    (best, price)
}

/// Makes the numbers of each group smaller until they are together no longer than its `most`.
fn cut<S: Real, const D: usize>(
    price: &SVector<S, D>,
    most: &SVector<S, D>,
    groups: &[usize; D],
) -> SVector<S, D> {
    SVector::from_fn(|i, _| {
        let square = (0..D)
            .filter(|j| groups[*j] == groups[i])
            .fold(S::zero(), |sum, j| sum + price[j] * price[j]);
        if square > most[i] * most[i] {
            price[i] * (most[i] / ComplexField::sqrt(square))
        } else {
            price[i]
        }
    })
}

/// The geometric mean of the least and the largest number of each group.
fn even<S: Real, const D: usize>(weights: &SVector<S, D>, groups: &[usize; D]) -> SVector<S, D> {
    SVector::from_fn(|i, _| {
        let (mut least, mut most) = (weights[i], weights[i]);
        for (weight, group) in weights.iter().zip(groups) {
            if *group == groups[i] {
                least = FloatCore::min(least, *weight);
                most = FloatCore::max(most, *weight);
            }
        }
        if least < most {
            ComplexField::sqrt(least) * ComplexField::sqrt(most)
        } else {
            weights[i]
        }
    })
}

/// The largest absolute value, or 0 if there is none.
fn largest<S: Real, const D: usize>(v: &SVector<S, D>) -> S {
    v.iter().fold(S::zero(), |most, x| {
        FloatCore::max(most, FloatCore::abs(*x))
    })
}

pub(super) fn number<S: Real, T: Real>(x: S) -> T {
    real(x.to_f64().expect("a float fits into f64"))
}

pub(super) fn cast<S: Real, T: Real, const R: usize, const C: usize>(
    m: &SMatrix<S, R, C>,
) -> SMatrix<T, R, C> {
    m.map(number)
}

impl<S, U, Y, const N: usize, const M: usize, const H: usize, const C: usize> Controller
    for LinearMpc<S, N, M, H, C, U, Y>
where
    S: Real,
    U: Set<S, M> + Copy,
    Y: Set<S, C> + Copy,
{
    type Scalar = S;
    type Input = SVector<S, N>;
    type Output = Decision<S, M>;
    type State = LinearMpcState<S, M, H, C>;

    /// `None` also if the state is so large that the plan is not finite.
    fn step(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> Option<Decision<S, M>> {
        if !self.begin(state, time) {
            return None;
        }
        self.finish()
    }

    fn state(&self) -> Self::State {
        self.memory
    }

    fn restore(&mut self, state: Self::State) {
        self.run = None;
        self.memory = state;
    }
}

/// Each portion is one round, or less.
impl<S, U, Y, const N: usize, const M: usize, const H: usize, const C: usize> Anytime
    for LinearMpc<S, N, M, H, C, U, Y>
where
    S: Real,
    U: Set<S, M> + Copy,
    Y: Set<S, C> + Copy,
{
    fn begin(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> bool {
        if !(all_finite(state) && time.is_valid()) {
            self.run = None;
            return false;
        }
        // The time of a plan that was not finished counts as well.
        let waited = self.run.map_or_else(S::zero, |run| run.waited) + time.since_last;
        let mut slopes = (self.pushes, -self.task.effort * self.usual);
        for (k, mut slope) in slopes.0.column_iter_mut().enumerate() {
            slope -= self.state_error(k) * self.targets.column(k);
        }
        self.run = Some(Run {
            from: *state,
            slopes,
            plan: self.memory.after(waited / self.step),
            waited,
            rounds: 0,
            settled: false,
            is_late: false,
        });
        true
    }

    fn advance(&mut self) -> Poll<Option<Decision<S, M>>> {
        let Some(mut run) = self.run.take() else {
            return Poll::Ready(None);
        };
        if run.settled || run.is_late || run.rounds >= self.rounds {
            return Poll::Ready(self.conclude(&run));
        }
        let Some(settled) = self.round(&run.from, &run.slopes, &mut run.plan) else {
            return Poll::Ready(None);
        };
        run.settled = settled;
        run.rounds += 1;
        self.run = Some(run);
        Poll::Pending
    }

    fn wrap_up(&mut self) {
        if let Some(run) = &mut self.run {
            run.is_late = true;
        }
    }
}
