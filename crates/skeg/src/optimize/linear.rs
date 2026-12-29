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
//! Sometimes a limit is expensive to keep, or there is no way to keep it. Its price then has far to go, and gets there in
//! tiny steps. If that is why a plan takes long, the weight of just that limit grows. This needs new gains, which take
//! about as long as 5 rounds.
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
    sets::{Cast, Range, Set, Shrink},
    tube::{Planner, is_near},
};
use crate::{
    Anytime, Controller, Elapsed,
    design::{DesignError, Sampled, lqr},
    format::Format,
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
    format: Format<1>,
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
            format: Format,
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
            format: Format,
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
/// It keeps `2 H` gains of `M` by `N` and as many matrices of `M` by `M`, and about 10 numbers for each input
/// and state of each step. For 12 states, 4 inputs and 20 steps, that is 19 kB in `f32`.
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
///   the state where no input helps in time, the plan breaks the limits of the outputs as little as is worth its
///   [price](Self::with_price), and its status is [`Stuck`](Status::Stuck), or [`OutOfTime`](Status::OutOfTime) if it needs more
///   rounds to see that. Look at [`Decision::excess`], and do not rely on this for safety.
/// - **One reading that is far off costs a step or two,** such as from a sensor with a glitch. A cart
///   that has to stay within 1 m got one reading of 1000 m. It was back to its usual plan after 2 steps. But the
///   command for the wrong reading goes to the motor. With an infinite price, its plans were not solved for 5 s, and it
///   went to 4 m.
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
    /// How much a disagreement between the two copies counts at first.
    weights: (SVector<S, M>, SVector<S, C>),
    /// What follows from that.
    usual_gear: Gear<S, N, M, H, C>,
    /// The same with larger weights where a plan needs them.
    strict_gear: Gear<S, N, M, H, C>,
    /// Where to go after each step, and the inputs that this usually takes.
    targets: SMatrix<S, N, H>,
    usual: SMatrix<S, M, H>,
    drift: SVector<S, N>,
    rounds: u32,
    tolerance: S,
    /// `None` for the usual one.
    price: Option<S>,
    /// What the usual price is for each unit that the state is away from the target.
    usual_price: S,
    memory: LinearMpcState<S, M, H, C>,
    run: Option<Run<S, N, M, H, C>>,
}

/// Everything that depends on the weights.
#[derive(Clone, Copy, Debug)]
struct Gear<S, const N: usize, const M: usize, const H: usize, const C: usize> {
    /// How much a disagreement between the two copies counts in each step.
    inputs: SMatrix<S, M, H>,
    outputs: SMatrix<S, C, H>,
    /// What to add to each input for each unit of the state before the step, and the inverse of how
    /// steeply the cost grows with the input.
    gains: [SMatrix<S, M, N>; H],
    inverses: [SMatrix<S, M, M>; H],
    /// How much the drift of each step changes the slope of all later costs.
    pushes: SMatrix<S, N, H>,
}

impl<S: Real, const N: usize, const M: usize, const H: usize, const C: usize> Gear<S, N, M, H, C> {
    fn new(inputs: SMatrix<S, M, H>, outputs: SMatrix<S, C, H>) -> Self {
        Self {
            inputs,
            outputs,
            gains: [SMatrix::zeros(); H],
            inverses: [SMatrix::zeros(); H],
            pushes: SMatrix::zeros(),
        }
    }

    fn cast<T: Real>(&self) -> Gear<T, N, M, H, C> {
        Gear {
            inputs: cast(&self.inputs),
            outputs: cast(&self.outputs),
            gains: self.gains.map(|gain| cast(&gain)),
            inverses: self.inverses.map(|inverse| cast(&inverse)),
            pushes: cast(&self.pushes),
        }
    }
}

/// How far it got with new gains.
#[derive(Clone, Copy, Debug)]
struct Shift<S, const N: usize> {
    /// The steps before this one are still to come.
    before: usize,
    /// How much the state after the step before counts, with everything later.
    later: SMatrix<S, N, N>,
}

/// A plan in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, const N: usize, const M: usize, const H: usize, const C: usize> {
    from: SVector<S, N>,
    /// The slopes of the cost if all states and inputs were 0. No round changes them.
    slopes: (SMatrix<S, N, H>, SMatrix<S, M, H>),
    plan: LinearMpcState<S, M, H, C>,
    /// What it may cost at most to keep a limit of an output.
    price: S,
    /// The time since the plan that it remembers, in seconds.
    waited: S,
    rounds: u32,
    /// After so many rounds, it looks whether a limit needs a larger weight.
    look_at: u32,
    /// Whether it uses the strict gear.
    is_strict: bool,
    /// How often it has gone back from there to the usual one.
    returns: u32,
    /// New gains in the making.
    shift: Option<Shift<S, N>>,
    settled: bool,
    is_late: bool,
}

/// The usual price in terms of what it takes to keep an output from going as far as the state is away from the target. If several
/// limits are in the way, it can be some 100 times more. (Of 9733 random plans that could keep their limits, 13 broke one with 100, and
/// 1 with 300 or 1000. With more, it takes longer to see that a limit cannot be kept.)
const USUAL_PRICE: f64 = 300.0;

/// It looks for the first time after so many rounds whether a limit needs a larger weight.
const LOOK: u32 = 15;

/// And if none did, again after so many more.
const LOOK_AGAIN: u32 = 5;

/// New gains take so many portions.
const SHIFT: u32 = 5;

/// By how much a weight grows at once.
const RAISE: f64 = 10.0;

/// How much larger a weight can get at most.
const MOST: f64 = 1e4;

/// So often, a plan that settles with large weights has to do so with the usual ones as well.
const RETURNS: u32 = 2;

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
            weights: (SVector::zeros(), SVector::zeros()),
            usual_gear: Gear::new(SMatrix::zeros(), SMatrix::zeros()),
            strict_gear: Gear::new(SMatrix::zeros(), SMatrix::zeros()),
            targets: SMatrix::zeros(),
            usual: SMatrix::zeros(),
            drift: SVector::zeros(),
            rounds: 100,
            tolerance: real(1e-3),
            price: None,
            usual_price: S::zero(),
            memory: LinearMpcState::blank(),
            run: None,
        };
        // Without weights at first, to see how strongly everything reacts.
        new.find_gains()?;
        let gear = &new.usual_gear;
        new.usual_price = usual_push(&new.task, &gear.gains, &gear.inverses) * real(USUAL_PRICE);
        new.weights = new.even(new.good_weights());
        new.find_gains()?;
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
            weights: (cast(&self.weights.0), cast(&self.weights.1)),
            usual_gear: self.usual_gear.cast(),
            strict_gear: self.strict_gear.cast(),
            targets: cast(&self.targets),
            usual: cast(&self.usual),
            drift: cast(&self.drift),
            rounds: self.rounds,
            tolerance: number(self.tolerance),
            price: self.price.map(number),
            usual_price: number(self.usual_price),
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
    /// after each step. Unless you change it, it is so high that a limit which can be kept nearly always is: in all but 1 of 9733
    /// random plans. It follows from how hard it is for the inputs to move the outputs, and grows with the distance to the target. So a
    /// target far away is no reason to break a limit.
    ///
    /// As long as keeping a limit is worth less, the plan is the same as if it had to be kept. If that is
    /// impossible, there still is a best plan, which breaks the limits as little as makes sense, and its
    /// status is [`Stuck`](Status::Stuck). (This is known as an exact penalty, or soft constraints.)
    ///
    /// Set your own if a limit is only a wish: what it is worth to you, for each unit. With `∞`, limits count more than anything
    /// else. Then a plan that cannot keep them never settles, and that takes long to undo.
    #[must_use]
    pub const fn with_price(mut self, price: S) -> Self {
        self.price = Some(price);
        self
    }

    /// How much a disagreement between the two copies of each input and of each output counts (`ρ` in
    /// textbooks). It has no influence on the best plan, only on how fast it is found.
    ///
    /// [`new`](Self::new) chooses them so that it works well for most tasks. If yours takes long, try 3 times
    /// more and less. It computes all gains again. These are the weights that each plan starts with. If a limit needs a larger
    /// one, it finds that out by itself.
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
        self.find_gains()?;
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
        let gear = &self.usual_gear;
        let mut later = self.state_cost(H - 1, gear);
        let mut pushes = SMatrix::<S, N, H>::zeros();
        for k in (0..H).rev() {
            pushes.set_column(k, &(later * drift));
            if k > 0 {
                later = self.state_cost(k - 1, gear) + self.cost_before(k, gear, &later);
            }
        }
        self.usual_gear.pushes = pushes;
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
    fn state_cost(&self, k: usize, gear: &Gear<S, N, M, H, C>) -> SMatrix<S, N, N> {
        let LinearTask { outputs, .. } = &self.task;
        let weights = SMatrix::from_diagonal(&gear.outputs.column(k));
        self.state_error(k) + outputs.transpose() * weights * outputs
    }

    const fn state_error(&self, k: usize) -> &SMatrix<S, N, N> {
        if k + 1 == H {
            &self.task.last
        } else {
            &self.task.error
        }
    }

    /// How much the input of step `k` counts, with the weights.
    fn input_cost(&self, k: usize, gear: &Gear<S, N, M, H, C>) -> SMatrix<S, M, M> {
        self.task.effort + SMatrix::from_diagonal(&gear.inputs.column(k))
    }

    /// What step `k` with its gain and everything `later` cost, as a function of the state before it.
    fn cost_before(
        &self,
        k: usize,
        gear: &Gear<S, N, M, H, C>,
        later: &SMatrix<S, N, N>,
    ) -> SMatrix<S, N, N> {
        // A sum of squares, so rounding cannot make it negative. (This is known as the Joseph form.)
        let gain = &gear.gains[k];
        let closed = self.task.model.transition + self.task.model.input * gain;
        symmetric(
            gain.transpose() * self.input_cost(k, gear) * gain
                + closed.transpose() * later * closed,
        )
    }

    /// The best gain for each step with the usual weights.
    fn find_gains(&mut self) -> Result<(), DesignError> {
        let (inputs, outputs) = self.weights;
        let mut gear = Gear::new(
            SMatrix::from_fn(|i, _| inputs[i]),
            SMatrix::from_fn(|i, _| outputs[i]),
        );
        let mut shift = self.start_shift(&gear);
        while shift.before > 0 {
            self.shift(&mut gear, &mut shift)
                .ok_or(DesignError::NoSolution)?;
        }
        self.usual_gear = gear;
        Ok(())
    }

    fn start_shift(&self, gear: &Gear<S, N, M, H, C>) -> Shift<S, N> {
        Shift {
            before: H,
            later: self.state_cost(H - 1, gear),
        }
    }

    /// Finds the best gains for the weights of a gear, from the last step to the first. (Riccati recursion.) Each time, it does
    /// a part of them. `None` if the numbers get out of hand.
    fn shift(&self, gear: &mut Gear<S, N, M, H, C>, shift: &mut Shift<S, N>) -> Option<()> {
        let Sampled { transition, input } = &self.task.model;
        let first = shift.before.saturating_sub(H.div_ceil(SHIFT as usize));
        for k in (first..shift.before).rev() {
            let later = &shift.later;
            gear.pushes.set_column(k, &(later * self.drift));
            let push = input.transpose() * later;
            let inverse = symmetric(self.input_cost(k, gear) + push * input)
                .cholesky()?
                .inverse();
            gear.inverses[k] = inverse;
            gear.gains[k] = -inverse * push * transition;
            if !(all_finite(&inverse) && all_finite(&gear.gains[k])) {
                return None;
            }
            if k > 0 {
                shift.later = self.state_cost(k - 1, gear) + self.cost_before(k, gear, later);
            }
        }
        shift.before = first;
        Some(())
    }

    /// Weights that take few rounds. The gains must be those without any.
    ///
    /// For limits on the inputs alone, the best choice is known: the geometric mean of the least and the
    /// most curved direction of the cost (Ghadimi, Teixeira, Shames and Johansson, 2015). The least one is
    /// about the effort itself. That is for the worst case, though. Most limits are not in the way, and then
    /// a fifth of it takes fewer rounds. For an output, it takes the curvature that is left if all inputs do their best to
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

        let gear = &self.usual_gear;
        let output = output_weights(&self.task, &gear.gains, &gear.inverses);
        (effort * (ratio * real(0.2)), output)
    }

    /// The same weight for all numbers that depend on each other. Otherwise the nearest point in a set would not be
    /// the best one.
    fn even(&self, weights: (SVector<S, M>, SVector<S, C>)) -> (SVector<S, M>, SVector<S, C>) {
        (
            even(&weights.0, &self.task.inputs.groups()),
            even(&weights.1, &self.task.limits.groups()),
        )
    }

    /// What keeping a limit may cost in a plan from here.
    fn price_from(&self, state: &SVector<S, N>) -> S {
        self.price.unwrap_or_else(|| {
            let targets = self.targets.column_iter();
            let far = targets.fold(S::one(), |far, target| {
                FloatCore::max(far, largest(&(state - target)))
            });
            self.usual_price * far
        })
    }

    /// One round. Returns whether both copies agree, or `None` if the numbers got out of hand.
    ///
    /// `raises` is where to write by how much each weight has to grow, if it should look for that.
    fn round(
        &self,
        run: &mut Run<S, N, M, H, C>,
        mut raises: Option<&mut (SMatrix<S, M, H>, SMatrix<S, C, H>)>,
    ) -> Option<bool> {
        let task = &self.task;
        let Sampled { transition, input } = &task.model;
        let gear = self.gear(run);
        let (plan, slopes) = (&mut run.plan, &run.slopes);

        // Backward: the slope of the cost, as if each step used only its gain.
        let mut extra = SMatrix::<S, M, H>::zeros();
        let mut later = SVector::<S, N>::zeros();
        for k in (0..H).rev() {
            let wanted = plan.outputs.column(k) - plan.output_prices.column(k);
            later += slopes.0.column(k)
                - task.outputs.transpose() * gear.outputs.column(k).component_mul(&wanted);
            let wanted = plan.inputs.column(k) - plan.input_prices.column(k);
            let slope = input.transpose() * later + slopes.1.column(k)
                - gear.inputs.column(k).component_mul(&wanted);
            extra.set_column(k, &-(gear.inverses[k] * slope));
            later = transition.transpose() * later + gear.gains[k].transpose() * slope;
        }

        // Going a bit too far saves rounds, and the more the longer it takes. (This is known as over-relaxation.)
        let ahead = real::<S>(if run.rounds < 5 { 1.3 } else { 1.6 });
        // Forward: where that leads. Cut off what is beyond the limits, and remember it.
        let mut state = run.from;
        let mut worst = S::zero();
        for (k, gain) in gear.gains.iter().enumerate() {
            let wanted = gain * state + extra.column(k);
            state = self.next(&state, &wanted);
            if !(all_finite(&wanted) && all_finite(&state)) {
                return None;
            }
            let old = plan.inputs.column(k).into_owned();
            let (best, price) = split(
                &wanted,
                &old,
                &plan.input_prices.column(k).into_owned(),
                &task.inputs,
                None,
                ahead,
            );
            worst = FloatCore::max(worst, gap(&wanted, &old, &best));
            if let Some(raises) = &mut raises {
                let raise = self.raise(&wanted, &old, &best, &task.inputs.groups());
                raises.0.set_column(k, &raise);
            }
            plan.inputs.set_column(k, &best);
            plan.input_prices.set_column(k, &price);
            if C > 0 {
                let half = run.price * real(0.5);
                let wanted = task.outputs * state;
                let old = plan.outputs.column(k).into_owned();
                let (best, price) = split(
                    &wanted,
                    &old,
                    &plan.output_prices.column(k).into_owned(),
                    &task.limits,
                    Some(gear.outputs.column(k).map(|weight| half / weight)),
                    ahead,
                );
                worst = FloatCore::max(worst, gap(&wanted, &old, &best));
                if let Some(raises) = &mut raises {
                    let raise = self.raise(&wanted, &old, &best, &task.limits.groups());
                    raises.1.set_column(k, &raise);
                }
                plan.outputs.set_column(k, &best);
                plan.output_prices.set_column(k, &price);
            }
        }
        Some(worst <= self.tolerance)
    }

    const fn gear(&self, run: &Run<S, N, M, H, C>) -> &Gear<S, N, M, H, C> {
        if run.is_strict {
            &self.strict_gear
        } else {
            &self.usual_gear
        }
    }

    /// By how much the weight of each number has to grow: only if the two copies still disagree although the one that
    /// keeps the limits hardly moves any more. Then a price is on its way to where it has to be, and that is far.
    fn raise<const D: usize>(
        &self,
        wanted: &SVector<S, D>,
        old: &SVector<S, D>,
        best: &SVector<S, D>,
        groups: &[usize; D],
    ) -> SVector<S, D> {
        let largest = |i: usize, values: SVector<S, D>| {
            let group = values.iter().zip(groups).filter(|(_, g)| **g == groups[i]);
            group.fold(S::zero(), |most, (x, _)| {
                FloatCore::max(most, FloatCore::abs(*x))
            })
        };
        SVector::from_fn(|i, _| {
            let (off, moved) = (largest(i, wanted - best), largest(i, best - old));
            if off > self.tolerance && off > moved * real(5.0) {
                real(RAISE)
            } else {
                S::one()
            }
        })
    }

    /// Makes the weights larger, and starts to work out the gains for that. Does nothing if no weight has to grow, or if
    /// they are as large as they may get.
    fn grow(
        &mut self,
        run: &mut Run<S, N, M, H, C>,
        raises: &(SMatrix<S, M, H>, SMatrix<S, C, H>),
    ) {
        let mut gear = *self.gear(run);
        let most = real::<S>(MOST / RAISE * 1.001);
        let mut has_changed = false;
        let mut raise = |weight: &mut S, price: &mut S, raise: S, usual: S| {
            if raise > S::one() && *weight <= usual * most {
                *weight *= raise;
                // It is in units of the weight.
                *price /= raise;
                has_changed = true;
            }
        };
        for k in 0..H {
            for i in 0..M {
                raise(
                    &mut gear.inputs[(i, k)],
                    &mut run.plan.input_prices[(i, k)],
                    raises.0[(i, k)],
                    self.weights.0[i],
                );
            }
            for i in 0..C {
                raise(
                    &mut gear.outputs[(i, k)],
                    &mut run.plan.output_prices[(i, k)],
                    raises.1[(i, k)],
                    self.weights.1[i],
                );
            }
        }
        if has_changed {
            run.slopes.0 -= gear.pushes;
            run.shift = Some(self.start_shift(&gear));
            run.is_strict = true;
            self.strict_gear = gear;
        }
    }

    /// The same prices in units of the usual weights.
    fn relaxed(&self, plan: &LinearMpcState<S, M, H, C>) -> LinearMpcState<S, M, H, C> {
        let mut plan = *plan;
        let (usual, strict) = (&self.usual_gear, &self.strict_gear);
        plan.input_prices
            .component_mul_assign(&strict.inputs.component_div(&usual.inputs));
        plan.output_prices
            .component_mul_assign(&strict.outputs.component_div(&usual.outputs));
        plan
    }

    /// Whether the prices are small enough to see whether a plan settles. A round adds what the two copies disagree about to
    /// them, and has to notice much less than the tolerance.
    fn has_digits(&self, plan: &LinearMpcState<S, M, H, C>) -> bool {
        let highest = FloatCore::max(plan.input_prices.amax(), plan.output_prices.amax());
        highest * <S as FloatCore>::epsilon() * real(10.0) < self.tolerance
    }

    /// Goes on with new gains, or does a round.
    fn go_on(&mut self, run: &mut Run<S, N, M, H, C>) -> Option<()> {
        if let Some(mut shift) = run.shift.take() {
            let mut gear = self.strict_gear;
            let is_fine = self.shift(&mut gear, &mut shift).is_some();
            self.strict_gear = gear;
            if !is_fine {
                // Not enough digits for weights this large. Then it has to do with the usual ones.
                run.plan = self.relaxed(&run.plan);
                run.slopes.0 += self.usual_gear.pushes;
                run.is_strict = false;
                run.look_at = u32::MAX;
                return Some(());
            }
            if shift.before > 0 {
                run.shift = Some(shift);
            } else {
                run.slopes.0 += self.strict_gear.pushes;
                run.look_at = run.rounds + LOOK;
            }
            return Some(());
        }
        // Not if there is no time left to use new gains.
        if run.rounds >= run.look_at && run.rounds + 2 * SHIFT < self.rounds {
            let mut raises = (SMatrix::zeros(), SMatrix::zeros());
            run.settled = self.round(run, Some(&mut raises))?;
            run.look_at = run.rounds + LOOK_AGAIN;
            if !run.settled {
                self.grow(run, &raises);
            }
        } else {
            run.settled = self.round(run, None)?;
        }
        // Large weights hold a plan where it is, even if it is not the best one. So it has to settle with the usual ones as
        // well. The prices are about right by now, so that takes few rounds.
        if run.settled && run.is_strict && run.returns < RETURNS {
            let plan = self.relaxed(&run.plan);
            if self.has_digits(&plan) {
                run.plan = plan;
                run.slopes.0 += self.usual_gear.pushes - self.strict_gear.pushes;
                (run.settled, run.is_strict) = (false, false);
                run.look_at = run.rounds + LOOK;
                run.returns += 1;
            }
        }
        Some(())
    }

    /// Follows the finished plan, and says how good it is.
    fn conclude(&mut self, run: &Run<S, N, M, H, C>) -> Option<Decision<S, M>> {
        let mut plan = run.plan;
        // The next plan starts with the usual weights.
        if run.is_strict {
            plan = self.relaxed(&plan);
        }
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
    U: Shrink<S, M, Output: Set<S, M>> + Copy,
    Y: Shrink<S, C, Output: Set<S, C>> + Copy,
{
    type Plan = SMatrix<S, M, H>;
    const STEPS: usize = H;

    fn steps_in(&self, seconds: S) -> Option<usize> {
        let waited = self.run.map_or_else(S::zero, |run| run.waited) + seconds;
        whole_steps(self.memory.passed + waited / self.step, H).map(|(gone, _)| gone)
    }

    fn after(&self, state: &SVector<S, N>, input: &SVector<S, M>) -> SVector<S, N> {
        self.next(state, input)
    }

    fn plan(&self) -> Self::Plan {
        self.memory.inputs
    }

    fn plan_of(mut input: impl FnMut(usize) -> SVector<S, M>) -> Self::Plan {
        let mut plan = SMatrix::<S, M, H>::zeros();
        for k in 0..H {
            plan.set_column(k, &input(k));
        }
        plan
    }

    fn input_of(plan: &Self::Plan, step: usize) -> Option<SVector<S, M>> {
        (step < H).then(|| plan.column(step).into_owned())
    }

    fn follow(
        &self,
        from: &SVector<S, N>,
        plan: &Self::Plan,
        steps: usize,
        slack: S,
    ) -> Option<SVector<S, N>> {
        let mut state = *from;
        for input in plan.column_iter().take(steps) {
            let input = input.into_owned();
            state = self.next(&state, &input);
            let is_fine = is_near(&self.task.inputs, &input, slack)
                && is_near(&self.task.limits, &(self.task.outputs * state), slack);
            if !is_fine {
                return None;
            }
        }
        all_finite(&state).then_some(state)
    }

    fn brake(&self, mut input: SVector<S, M>, _: usize) -> SVector<S, M> {
        self.task.inputs.project(&mut input);
        input
    }

    fn is_kept(&self, state: &SVector<S, N>, _: usize, slack: S) -> bool {
        is_near(&self.task.limits, &(self.task.outputs * state), slack)
    }

    fn allows(
        &self,
        (state, input): (&SVector<S, N>, &SVector<S, M>),
        pushes: (&impl Fn(&SVector<S, N>) -> S, &impl Fn(&SVector<S, M>) -> S),
        slack: S,
    ) -> bool {
        let LinearTask {
            inputs,
            outputs,
            limits,
            ..
        } = &self.task;
        let back = outputs.transpose();
        let (inputs, limits) = (
            inputs.shrink(pushes.1),
            limits.shrink(&|along| pushes.0(&(back * along))),
        );
        inputs.is_some_and(|set| is_near(&set, input, slack))
            && limits.is_some_and(|set| is_near(&set, &(outputs * state), slack))
    }

    fn leaves_room(&self) -> bool {
        false
    }
}

/// For each output, the curvature of the cost that is left if all inputs do their best to move it, where that is easiest. The gains
/// must be those without any weights.
fn output_weights<S: Real, const N: usize, const M: usize, const H: usize, const C: usize, U, Y>(
    task: &LinearTask<S, N, M, C, U, Y>,
    gains: &[SMatrix<S, M, N>; H],
    inverses: &[SMatrix<S, M, M>; H],
) -> SVector<S, C> {
    let Sampled { transition, input } = &task.model;
    // How far the outputs move for each unit of slope.
    let mut reach = SMatrix::<S, N, N>::zeros();
    let mut furthest = SVector::<S, C>::zeros();
    for (gain, inverse) in gains.iter().zip(inverses) {
        let closed = transition + input * gain;
        reach =
            symmetric(closed * reach * closed.transpose() + input * inverse * input.transpose());
        let moves = (task.outputs * reach * task.outputs.transpose()).diagonal();
        furthest = furthest.zip_map(&moves, FloatCore::max);
    }
    furthest.map(|far| {
        if far > <S as FloatCore>::min_positive_value() {
            S::one() / far
        } else {
            // No input moves it, so it makes no difference.
            S::one()
        }
    })
}

/// What it takes to keep an output from going one unit of the state too far: about its weight times how far it would go. The
/// largest one of all outputs. The usual prices are so many times that.
pub(super) fn usual_push<
    S: Real,
    const N: usize,
    const M: usize,
    const H: usize,
    const C: usize,
    U,
    Y,
>(
    task: &LinearTask<S, N, M, C, U, Y>,
    gains: &[SMatrix<S, M, N>; H],
    inverses: &[SMatrix<S, M, M>; H],
) -> S {
    let weights = output_weights(task, gains, inverses);
    let rows = task.outputs.row_iter().zip(weights.iter());
    rows.fold(S::zero(), |most, (row, weight)| {
        FloatCore::max(most, row.abs().sum() * *weight)
    })
}

/// The new copy that keeps the limits, and the new price. `most` is how high a price may get, and `ahead` how much of the way to
/// what is `wanted` it goes.
fn split<S: Real, const D: usize>(
    wanted: &SVector<S, D>,
    old: &SVector<S, D>,
    price: &SVector<S, D>,
    allowed: &impl Set<S, D>,
    most: Option<SVector<S, D>>,
    ahead: S,
) -> (SVector<S, D>, SVector<S, D>) {
    let point = wanted * ahead + old * (S::one() - ahead) + price;
    let mut best = point;
    allowed.project(&mut best);
    let mut price = point - best;
    if let Some(most) = most {
        price = cut(&price, &most, &allowed.groups());
        // Beyond that price, the limit gives way.
        best = point - price;
    }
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

/// How much the two copies disagree, or how much the one that keeps the limits has moved, whichever is more.
fn gap<S: Real, const D: usize>(
    wanted: &SVector<S, D>,
    old: &SVector<S, D>,
    best: &SVector<S, D>,
) -> S {
    FloatCore::max(largest(&(wanted - best)), largest(&(best - old)))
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

/// Each portion is one round, or a part of the way to new gains that takes about as long.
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
        let mut slopes = (self.usual_gear.pushes, -self.task.effort * self.usual);
        for (k, mut slope) in slopes.0.column_iter_mut().enumerate() {
            slope -= self.state_error(k) * self.targets.column(k);
        }
        self.run = Some(Run {
            from: *state,
            slopes,
            plan: self.memory.after(waited / self.step),
            price: self.price_from(state),
            waited,
            rounds: 0,
            look_at: LOOK,
            is_strict: false,
            returns: 0,
            shift: None,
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
        if self.go_on(&mut run).is_none() {
            return Poll::Ready(None);
        }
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

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix2, RowVector2, Vector2};

    use super::*;

    type Control = LinearMpc<f32, 2, 1, 20, 1>;

    fn cart() -> Control {
        let model = Sampled {
            transition: Matrix2::new(1.0, 0.1, 0.0, 1.0),
            input: Vector2::new(0.005, 0.1),
        };
        let error = Matrix2::<f64>::identity();
        let task = LinearTask::new(model, error, Matrix1::new(0.1), Range::within(1.0))
            .unwrap()
            .with_outputs(RowVector2::new(0.0, 1.0), Range::within(0.5));
        LinearMpc::new(task, 0.1).unwrap().cast()
    }

    /// Begins with a plan, and lets all weights grow after some rounds.
    fn growing(state: Vector2<f32>) -> (Control, Run<f32, 2, 1, 20, 1>) {
        let mut control = cart();
        assert!(control.begin(&state, Elapsed::START));
        let mut run = control.run.take().unwrap();
        for _ in 0..3 {
            control.go_on(&mut run).unwrap();
        }
        control.grow(&mut run, &(SMatrix::repeat(10.0), SMatrix::repeat(10.0)));
        assert!(run.is_strict && run.shift.is_some());
        (control, run)
    }

    /// Whatever happens on the way, the plan is the same.
    #[test]
    fn larger_weights_do_not_change_the_plan() {
        let state = Vector2::new(-2.0, 0.3);
        let usual = cart().step(&state, Elapsed::START).unwrap();
        assert_eq!(usual.status, Status::Solved);
        let (mut control, run) = growing(state);
        control.run = Some(run);
        let decision = control.finish().unwrap();
        assert_eq!(decision.status, Status::Solved);
        assert!((decision.input - usual.input).amax() < 5e-3);

        // Without digits for new gains, it goes on with the old ones.
        let (mut control, mut run) = growing(state);
        control.strict_gear.inputs[7] = -1e9;
        while run.shift.is_some() {
            control.go_on(&mut run).unwrap();
        }
        assert!(!run.is_strict);
        control.run = Some(run);
        let decision = control.finish().unwrap();
        assert_eq!(decision.status, Status::Solved);
        assert!((decision.input - usual.input).amax() < 5e-3);
    }

    #[test]
    fn high_prices_leave_no_digits() {
        let control = cart();
        let mut plan = LinearMpcState::blank();
        plan.input_prices[3] = 500.0;
        assert!(control.has_digits(&plan));
        plan.output_prices[5] = -5000.0;
        assert!(!control.has_digits(&plan));
        assert!(control.with_tolerance(0.1).has_digits(&plan));
    }
}
