//! Model predictive control for linear models, exactly, in a few small steps.
//!
//! [`ExactMpc`] has the same [task](LinearTask) as a [`LinearMpc`](super::linear::LinearMpc). For a plan with up to
//! about 100 inputs and limited outputs in total, it is many times faster, and it has no weights to tune. It
//! needs more memory, which grows with the square of that number.
//!
//! # How it works
//!
//! Without limits, the best plan is a matrix times the state, computed in advance. Most of the time it keeps all limits,
//! and then that is all. If not, something has to push against a limit. How much each push at one limit moves
//! everything else is in a second matrix, also computed in advance. So it
//!
//! 1. pushes back what is furthest beyond its limit, exactly up to it,
//! 2. lets go of a limit if it would have to pull there instead of push,
//!
//! until nothing is beyond a limit. That is the best plan of all. (Textbooks call this a dual active-set
//! method. DAQP does this too: Arnström, Bemporad and Axehill, 2022.)
//!
//! The next problem is almost the same as the last one, so it starts with the same limits, moved on by a step. Often
//! nothing changes, and it takes a single turn.
//!
//! ```
//! use skeg::{Controller, Elapsed, design::{DesignError, sample}};
//! use skeg::nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2};
//! use skeg::optimize::{exact::ExactMpc, linear::LinearTask, sets::Range};
//!
//! // A cart on a rail, driven by its acceleration.
//! let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1);
//! let error = Matrix2::from_diagonal(&Vector2::new(1.0, 0.1));
//!
//! // Design in `f64`. At most 1 m/s², and at most 0.5 m/s.
//! let task = LinearTask::new(model, error, Matrix1::new(0.1), Range::within(1.0))?
//!     .with_outputs(RowVector2::new(0.0, 1.0), Range::within(0.5));
//!
//! // Run in `f32`: plan 20 steps of 0.1 s. Each has 1 input and 1 output with limits, which makes 40.
//! let mut control = ExactMpc::<f64, 2, 1, 20, 40, 1>::new(task, 0.1)?.cast::<f32>();
//! control.set_target(Vector2::new(2.0, 0.0), Vector1::zeros());
//!
//! let (a, b) = (model.transition.cast::<f32>(), model.input.cast::<f32>());
//! let mut state = Vector2::zeros();
//! let mut time = Elapsed::START;
//! for _ in 0..80 {
//!     let decision = control.step(&state, time).expect("a valid state");
//!     assert!(decision.input[0].abs() <= 1.0 && state[1] < 0.501);
//!     state = a * state + b * decision.input;
//!     time = Elapsed::seconds(0.1);
//! }
//! assert!((state[0] - 2.0).abs() < 0.01);
//! # Ok::<(), DesignError>(())
//! ```

use core::{array, task::Poll};

use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    Decision, Status,
    linear::{LinearTask, cast, number, usual_push, whole_steps},
    sets::{Cast, Set},
    tube::{Planner, Tube},
};
use crate::{
    Anytime, Controller, Elapsed,
    design::DesignError,
    format::Format,
    real::{Real, all_finite, real, symmetric},
};

/// So many turns, it changes all limits that look wrong at once. Then it goes on one after the other.
const BOLD: u32 = 10;

/// The usual price in terms of what it takes to keep an output from going one unit of the state too far. (Of 2348 random plans that
/// could keep their limits, 78 broke one with 10, 40 with 20 and 24 with 40. With 100, `f32` loses digits while a limit cannot be kept.)
const USUAL_PRICE: f64 = 40.0;

/// The usual price is for a target up to this far away, in units of the state. Beyond that, it grows.
const NEAR: f64 = 4.0;

/// What an [`ExactMpc`] remembers: how hard its last plan pushed against each limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct ExactMpcState<S, const V: usize> {
    format: Format<1>,
    /// Above 0 at an upper limit, below 0 at a lower one, and 0 where there is room.
    pushes: SVector<S, V>,
    /// How much of a step has passed since the plan last moved on.
    passed: S,
}

impl<S: Real, const V: usize> ExactMpcState<S, V> {
    fn blank() -> Self {
        Self {
            format: Format,
            pushes: SVector::zeros(),
            passed: S::zero(),
        }
    }
}

/// Plans `H` steps ahead for a linear system with limits, does the first one, and plans again. (Linear
/// model predictive control.) See the [module docs](self) for an example and for how it works.
///
/// `N` is the size of the state, `M` the number of inputs, and `C` the number of outputs with limits. `V` has to
/// be `(M + C) * H`. It is there because Rust cannot work that out yet.
///
/// # Time and memory
///
/// A step without limits in the way takes about `V N` multiplications and additions. For each limit that comes or goes,
/// it takes about `V A + A²` more if `A` limits are active. After a strong gust, that can be many. So
/// measure on your chip what one turn takes, and set [`with_rounds`](Self::with_rounds). It is also [`Anytime`], one
/// turn at a time.
///
/// It keeps about `2 V² + 2 V N` numbers, and some more. For 12 states, 4 inputs and 20 steps, that is 69 kB in
/// `f32`. If that is too much, take a [`LinearMpc`](super::linear::LinearMpc), which needs 19 kB for that.
///
/// # What it cannot do
///
/// - **It cannot keep a limit that nobody can keep.** The inputs always keep theirs. But if a gust pushes the state
///   where no input helps in time, the plan breaks the limits of the outputs as little as is worth its
///   [price](Self::with_price), and its status is [`Stuck`](Status::Stuck). Look at [`Decision::excess`], and do not
///   rely on this for safety.
/// - **A plan that keeps the limits now may lead where that is impossible.** It only sees `H` steps ahead.
///   Plan at least as long as it takes to stop.
/// - **It does not know how wrong the model is.** A constant push leads to a constant error. If you can
///   estimate the push, say so with [`set_drift`](Self::set_drift).
/// - **It loses digits if the system is very unstable.** If it grows by a factor of 30 within the plan, about 3 digits
///   of the inputs are left in `f32`.
#[derive(Clone, Copy, Debug)]
pub struct ExactMpc<
    S,
    const N: usize,
    const M: usize,
    const H: usize,
    const V: usize,
    const C: usize = 0,
> {
    task: LinearTask<S, N, M, C>,
    /// How long a step is, in seconds.
    step: S,
    gains: [SMatrix<S, M, N>; H],
    inverses: [SMatrix<S, M, M>; H],
    /// Everything with a limit, the inputs and then the outputs of the first step, those of the second and so on, as it
    /// is without limits: `reach' * state + drifting' * drift + offset`. Both have a column for each, so that it is in one piece.
    reach: SMatrix<S, N, V>,
    drifting: SMatrix<S, N, V>,
    offset: SVector<S, V>,
    /// `drifting' * drift + offset`.
    rest: SVector<S, V>,
    /// How far each of them moves back for each unit of push against each. Symmetric.
    give: SMatrix<S, V, V>,
    drift: SVector<S, N>,
    rounds: u32,
    tolerance: S,
    /// `None` for the usual one.
    price: Option<S>,
    /// What the usual price is close to the target.
    usual_price: S,
    /// The least and the largest value of each number of the state in the targets.
    goals: [SVector<S, N>; 2],
    /// How hard a limit of an output may push in the present plan.
    hardest: S,
    /// How much room to leave at both ends of each range.
    room: SVector<S, V>,
    /// The same after the end of the plan, for each input and each output.
    last_room: (SVector<S, M>, SVector<S, C>),
    has_tube: bool,
    memory: ExactMpcState<S, V>,
    work: Work<S, V>,
    run: Option<Run<S, N>>,
}

/// A plan in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, const N: usize> {
    from: SVector<S, N>,
    /// The time since the plan that it remembers, in seconds.
    waited: S,
    passed: S,
    turns: u32,
    /// Whether all active limits are met exactly.
    is_balanced: bool,
    /// Whether it changes one limit after the other from now on.
    is_careful: bool,

    end: Option<Status>,
}

/// What is known about a limit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    /// There is room.
    Free,
    /// The number has to be exactly at its upper or lower limit.
    High,
    Low,
    /// It pushes as hard as it may, and still is beyond the limit.
    OverHigh,
    OverLow,
}

impl Side {
    const fn is_over(self) -> bool {
        matches!(self, Self::OverHigh | Self::OverLow)
    }
}

/// What it needs only while it computes.
#[derive(Clone, Copy, Debug)]
struct Work<S, const V: usize> {
    /// Everything with a limit, without any push, and as it is now.
    loose: SVector<S, V>,
    now: SVector<S, V>,
    pushes: SVector<S, V>,
    sides: [Side; V],
    /// The active limits, in the order of the factors.
    active: [usize; V],
    count: usize,
    /// `L D Lᵀ` of the part of `give` between active limits. Row `i` of `L` is in column `i`, so that it is in one piece.
    rows: SMatrix<S, V, V>,
    pivots: SVector<S, V>,
}

impl<S: Real, const V: usize> Work<S, V> {
    fn blank() -> Self {
        Self {
            loose: SVector::zeros(),
            now: SVector::zeros(),
            pushes: SVector::zeros(),
            sides: [Side::Free; V],
            active: [0; V],
            count: 0,
            rows: SMatrix::zeros(),
            pivots: SVector::zeros(),
        }
    }

    fn active(&self) -> &[usize] {
        &self.active[..self.count]
    }

    /// Solves for the pushes of the active limits, in place.
    fn solve(&self, x: &mut SVector<S, V>) {
        self.forward(x);
        for (x, pivot) in x.iter_mut().zip(self.pivots.iter()).take(self.count) {
            *x /= *pivot;
        }
        self.backward(x);
    }

    /// Solves `L x = b` in place.
    fn forward(&self, x: &mut SVector<S, V>) {
        for i in 0..self.count {
            let (done, rest) = x.as_mut_slice().split_at_mut(i);
            rest[0] -= dot(&self.rows.as_slice()[i * V..i * V + i], done);
        }
    }

    /// Solves `Lᵀ x = b` in place.
    fn backward(&self, x: &mut SVector<S, V>) {
        for i in (0..self.count).rev() {
            let (rest, own) = x.as_mut_slice().split_at_mut(i);
            subtract(rest, &self.rows.as_slice()[i * V..i * V + i], own[0]);
        }
    }

    /// Adds a limit to the active ones. `Err` with what the others would have to do for it if it depends on them.
    fn add(&mut self, give: &SMatrix<S, V, V>, new: usize) -> Result<(), SVector<S, V>> {
        let count = self.count;
        let column = give.column(new);
        let mut row = SVector::<S, V>::zeros();
        for (x, &i) in row.iter_mut().zip(&self.active[..count]) {
            *x = column[i];
        }
        self.forward(&mut row);
        let mut pivot = column[new];
        let mut scaled = row;
        for i in 0..count {
            scaled[i] = row[i] / self.pivots[i];
            pivot -= row[i] * scaled[i];
        }
        if pivot <= column[new] * <S as FloatCore>::epsilon() * real(100.0) {
            self.backward(&mut scaled);
            return Err(scaled);
        }
        self.rows.set_column(count, &scaled);
        self.pivots[count] = pivot;
        self.active[count] = new;
        self.count += 1;
        Ok(())
    }

    /// Takes a limit out of the active ones.
    fn remove(&mut self, place: usize) {
        let count = self.count;
        // What the row of the limit that goes had explained goes back to the later ones.
        let mut left = SVector::<S, V>::zeros();
        for i in place + 1..count {
            left[i - 1] = self.rows[(place, i)];
            for j in 0..i {
                let from = if j < place { j } else { j + 1 };
                self.rows[(j, i - 1)] = if from < i {
                    self.rows[(from, i)]
                } else {
                    S::zero()
                };
            }
        }
        let mut weight = self.pivots[place];
        for j in place..count - 1 {
            let old = self.pivots[j + 1];
            let own = left[j];
            let new = old + weight * own * own;
            let share = weight * own / new;
            weight = weight * old / new;
            self.pivots[j] = new;
            for i in j + 1..count - 1 {
                left[i] -= own * self.rows[(j, i)];
                self.rows[(j, i)] += share * left[i];
            }
        }
        self.active.copy_within(place + 1..count, place);
        self.count -= 1;
    }
}

/// `to += matrix' * x`. Each result is one sum, so that nothing but the sum has to be written.
fn add_products<S: Real, const N: usize, const V: usize>(
    to: &mut SVector<S, V>,
    matrix: &SMatrix<S, N, V>,
    x: &SVector<S, N>,
) {
    for (to, column) in to.iter_mut().zip(matrix.column_iter()) {
        *to += column.dot(x);
    }
}

fn dot<S: Real>(a: &[S], b: &[S]) -> S {
    a.iter().zip(b).fold(S::zero(), |sum, (a, b)| sum + *a * *b)
}

/// `to -= from * by`.
fn subtract<S: Real>(to: &mut [S], from: &[S], by: S) {
    for (to, from) in to.iter_mut().zip(from) {
        *to -= *from * by;
    }
}

impl<S: Real, const N: usize, const M: usize, const H: usize, const V: usize, const C: usize>
    ExactMpc<S, N, M, H, V, C>
{
    /// Computes both matrices. `seconds` is the time that one step of the model takes.
    ///
    /// It simulates the plan `2 V` times, once. If you have a computer, do it there in `f64`, or at the start of your program.
    ///
    /// # Errors
    ///
    /// [`DesignError::NoSolution`] if a cost is not valid, or if the numbers get out of hand.
    ///
    /// # Panics
    ///
    /// If `seconds` is not above 0. It does not compile if `V` is not `(M + C) * H`, or if there are no steps.
    pub fn new(task: LinearTask<S, N, M, C>, seconds: S) -> Result<Self, DesignError> {
        const {
            assert!(V == (M + C) * H, "V must be (M + C) * H");
            assert!(H > 0, "a plan needs steps");
        }
        assert!(
            seconds > S::zero() && FloatCore::is_finite(seconds),
            "a step must take some time"
        );
        let mut new = Self {
            task,
            step: seconds,
            gains: [SMatrix::zeros(); H],
            inverses: [SMatrix::zeros(); H],
            reach: SMatrix::zeros(),
            drifting: SMatrix::zeros(),
            offset: SVector::zeros(),
            rest: SVector::zeros(),
            give: SMatrix::zeros(),
            drift: SVector::zeros(),
            rounds: 100,
            tolerance: real(1e-3),
            price: None,
            usual_price: S::zero(),
            goals: [SVector::zeros(); 2],
            hardest: S::zero(),
            room: SVector::zeros(),
            last_room: (SVector::zeros(), SVector::zeros()),
            has_tube: false,
            memory: ExactMpcState::blank(),
            work: Work::blank(),
            run: None,
        };
        new.find_gains()?;
        new.usual_price = usual_push(&new.task, &new.gains, &new.inverses) * real(USUAL_PRICE);
        let nothing = (SMatrix::zeros(), SMatrix::zeros());
        for i in 0..N {
            let unit = SVector::from_fn(|j, _| if i == j { S::one() } else { S::zero() });
            let moved = new.pass(&unit, &nothing, None);
            new.reach.set_row(i, &moved.transpose());
        }
        for at in 0..V {
            let (k, i) = (at / (M + C), at % (M + C));
            let mut slopes = nothing;
            if i < M {
                slopes.1[(i, k)] = S::one();
            } else {
                let row = task.outputs.row(i - M).transpose();
                slopes.0.set_column(k, &row);
            }
            let moved = new.pass(&SVector::zeros(), &slopes, None);
            new.give.set_column(at, &-moved);
        }
        new.give = symmetric(new.give);
        if all_finite(&new.give) && all_finite(&new.reach) && all_finite(&new.drifting) {
            Ok(new)
        } else {
            Err(DesignError::NoSolution)
        }
    }

    /// The gain of each step, from the last one to the first (Riccati recursion), and what a drift does.
    fn find_gains(&mut self) -> Result<(), DesignError> {
        let LinearTask {
            model,
            error,
            effort,
            last,
            ..
        } = &self.task;
        let (a, b) = (&model.transition, &model.input);
        let mut later = *last;
        let mut bends = [SMatrix::<S, N, N>::zeros(); H];
        for k in (0..H).rev() {
            bends[k] = later;
            let push = b.transpose() * later;
            let inverse = symmetric(effort + push * b)
                .cholesky()
                .ok_or(DesignError::NoSolution)?
                .inverse();
            let gain = -inverse * push * a;
            if !(all_finite(&inverse) && all_finite(&gain)) {
                return Err(DesignError::NoSolution);
            }
            // A sum of squares, so rounding cannot make it negative. (This is known as the Joseph form.)
            let closed = a + b * gain;
            later = error
                + symmetric(gain.transpose() * effort * gain + closed.transpose() * later * closed);
            (self.gains[k], self.inverses[k]) = (gain, inverse);
        }
        let nothing = (SMatrix::zeros(), SMatrix::zeros());
        for i in 0..N {
            let unit = SVector::from_fn(|j, _| if i == j { S::one() } else { S::zero() });
            let moved = self.pass(&SVector::zeros(), &nothing, Some((&unit, &bends)));
            self.drifting.set_row(i, &moved.transpose());
        }
        Ok(())
    }

    /// Everything with a limit in the best plan without limits, if the cost also has these slopes along the state after
    /// each step and along each input.
    fn pass(
        &self,
        from: &SVector<S, N>,
        slopes: &(SMatrix<S, N, H>, SMatrix<S, M, H>),
        drift: Option<(&SVector<S, N>, &[SMatrix<S, N, N>; H])>,
    ) -> SVector<S, V> {
        let (a, b) = (&self.task.model.transition, &self.task.model.input);
        let mut extra = SMatrix::<S, M, H>::zeros();
        let mut later = SVector::<S, N>::zeros();
        for k in (0..H).rev() {
            later += slopes.0.column(k);
            if let Some((drift, bends)) = drift {
                later += bends[k] * drift;
            }
            let slope = b.transpose() * later + slopes.1.column(k);
            extra.set_column(k, &-(self.inverses[k] * slope));
            later = a.transpose() * later + self.gains[k].transpose() * slope;
        }
        let mut all = SVector::<S, V>::zeros();
        let mut state = *from;
        for (k, gain) in self.gains.iter().enumerate() {
            let input = gain * state + extra.column(k);
            state = a * state + b * input;
            if let Some((drift, _)) = drift {
                state += drift;
            }
            let at = k * (M + C);
            all.fixed_rows_mut::<M>(at).copy_from(&input);
            all.fixed_rows_mut::<C>(at + M)
                .copy_from(&(self.task.outputs * state));
        }
        all
    }

    /// The same in another precision, such as `f32` after a design in `f64`. It forgets its plan.
    ///
    /// The limits are rounded to the nearest number, too.
    pub fn cast<T: Real>(&self) -> ExactMpc<T, N, M, H, V, C> {
        ExactMpc {
            task: LinearTask {
                model: crate::design::Sampled {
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
            reach: cast(&self.reach),
            drifting: cast(&self.drifting),
            offset: cast(&self.offset),
            rest: cast(&self.rest),
            give: cast(&self.give),
            drift: cast(&self.drift),
            rounds: self.rounds,
            tolerance: number(self.tolerance),
            price: self.price.map(number),
            usual_price: number(self.usual_price),
            goals: self.goals.map(|goal| cast(&goal)),
            hardest: number(self.hardest),
            room: cast(&self.room),
            last_room: (cast(&self.last_room.0), cast(&self.last_room.1)),
            has_tube: self.has_tube,
            memory: ExactMpcState::blank(),
            work: Work::blank(),
            run: None,
        }
    }

    /// How many turns it may take for one plan. It is 100 unless you change it. In a turn, one limit comes or goes.
    ///
    /// If it runs out of them, the inputs still keep their limits, and the next step goes on from there.
    #[must_use]
    pub const fn with_rounds(mut self, most: u32) -> Self {
        self.rounds = most;
        self
    }

    /// By how much something may be beyond its limit before it does something about it. It is 0.001 unless you change it.
    /// The inputs keep theirs anyway.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// What it may cost at most to keep the limits of the outputs: so much for each unit beyond a limit,
    /// after each step. Unless you change it, it is so high that a limit which can be kept nearly always is: in 99 % of the
    /// random plans that we tried. It follows from how hard it is for the inputs to move the outputs, and doubles whenever the target is twice as
    /// far away, from 4 units on. So a target far away is no reason to break a limit.
    ///
    /// As long as keeping a limit is worth less, the plan is the same as if it had to be kept. If that is
    /// impossible, there still is a best plan, which breaks the limits as little as makes sense, and its
    /// status is [`Stuck`](Status::Stuck). (This is known as an exact penalty, or soft constraints.)
    ///
    /// If a limit breaks although it need not, raise it. But a very high one takes more turns, and in `f32`, it costs digits while a
    /// limit cannot be kept.
    #[must_use]
    pub const fn with_price(mut self, price: S) -> Self {
        self.price = Some(price);
        self
    }

    /// Leaves room for gusts: at each step of the plan, as much as they can do until then. (Tube MPC with a tube that
    /// grows, after Chisci, Rossiter and Zappa, 2001.)
    ///
    /// Each plan starts from the real state. So there is no room to leave now, little at the next step, and all of
    /// that of a [`TubeMpc`](super::tube::TubeMpc) only at the end. The system gets much closer to its limits that way.
    ///
    /// If the gusts are not stronger than the tube says, the real system keeps the limits after each step, as long as
    /// the plans are [solved](Status::Solved), up to the [tolerance](Self::with_tolerance). If one plan is, the next one can
    /// follow it with the gain of the tube, except for its last step. So plan long enough that no limit is
    /// in the way at the end.
    ///
    /// # Errors
    ///
    /// [`DesignError::NoSolution`] if there is no room left.
    pub fn with_tube<const W: usize>(
        mut self,
        tube: &Tube<S, N, M, W>,
    ) -> Result<Self, DesignError> {
        for i in 0..M + C {
            let along = if i < M {
                tube.gain().row(i).transpose()
            } else {
                self.task.outputs.row(i - M).transpose()
            };
            // An input is chosen before the gust of its step, and an output comes after it.
            for (k, reach) in tube
                .growth(&along)
                .skip(usize::from(i >= M))
                .take(H)
                .enumerate()
            {
                self.room[k * (M + C) + i] = reach;
            }
            let reach = tube.reach(&along);
            if i < M {
                self.last_room.0[i] = reach;
            } else {
                self.last_room.1[i - M] = reach;
            }
        }
        self.has_tube = true;
        let has_room = (0..V).all(|at| {
            let (low, high, _) = self.limits(at);
            low <= high
        });
        has_room.then_some(self).ok_or(DesignError::NoSolution)
    }

    /// The task.
    pub const fn task(&self) -> &LinearTask<S, N, M, C> {
        &self.task
    }

    /// Where to go from now on, and the input that it takes to stay there. It takes as long as two simulations of the
    /// plan.
    ///
    /// The plan does not know yet where the target will be later. If you do, use
    /// [`set_path`](Self::set_path).
    pub fn set_target(&mut self, state: SVector<S, N>, input: SVector<S, M>) {
        let states = SMatrix::from_fn(|i, _| state[i]);
        self.set_path(states, SMatrix::from_fn(|i, _| input[i]));
    }

    /// Where to be after each step of the plan, and the input that each step takes, one column for each.
    /// The first column is about the end of the step that begins now.
    ///
    /// It does not move on by itself. Set it again before each step.
    pub fn set_path(&mut self, states: SMatrix<S, N, H>, inputs: SMatrix<S, M, H>) {
        self.goals = [
            SVector::from_fn(|i, _| states.row(i).min()),
            SVector::from_fn(|i, _| states.row(i).max()),
        ];
        let mut slopes = (-(self.task.error * states), -(self.task.effort * inputs));
        let last = -(self.task.last * states.column(H - 1));
        slopes.0.set_column(H - 1, &last);
        self.offset = self.pass(&SVector::zeros(), &slopes, None);
        self.set_drift(self.drift);
    }

    /// What is added to the state in each step, whatever the input is: `next = A x + B u + drift`. 0 at
    /// first. It costs next to nothing.
    ///
    /// Use it for a constant push that you know or estimate, or for a model that is a straight line through
    /// a point other than 0.
    pub fn set_drift(&mut self, drift: SVector<S, N>) {
        self.drift = drift;
        self.rest = self.offset;
        add_products(&mut self.rest, &self.drifting, &drift);
    }

    /// The planned inputs, one column for each step. All of them are allowed.
    pub fn inputs(&self) -> SMatrix<S, M, H> {
        let mut inputs = SMatrix::<S, M, H>::zeros();
        for k in 0..H {
            inputs.set_column(k, &self.input(k));
        }
        inputs
    }

    fn input(&self, k: usize) -> SVector<S, M> {
        let mut input = self.work.now.fixed_rows::<M>(k * (M + C)).into_owned();
        self.task.inputs.project(&mut input);
        input
    }

    /// Where the plan leads from a state: the state after each step.
    pub fn states(&self, from: &SVector<S, N>) -> [SVector<S, N>; H] {
        let mut state = *from;
        array::from_fn(|k| {
            let model = &self.task.model;
            state = model.transition * state + model.input * self.input(k) + self.drift;
            state
        })
    }

    /// What keeping a limit may cost in a plan from here.
    fn price_from(&self, state: &SVector<S, N>) -> S {
        self.price.unwrap_or_else(|| {
            let far = self.goals.iter().fold(S::zero(), |far, goal| {
                FloatCore::max(far, (state - goal).amax())
            });
            // In steps, because limits that already push as hard as they may would all have to change with it.
            let two: S = real(2.0);
            let (mut price, mut enough) = (self.usual_price, real::<S>(NEAR));
            while enough < far && FloatCore::is_finite(price) {
                price *= two;
                enough *= two;
            }
            price
        })
    }

    /// The limits of a number, and how hard anything may push there.
    fn limits(&self, at: usize) -> (S, S, S) {
        let (i, room) = (at % (M + C), self.room[at]);
        if i < M {
            let (low, high) = self.task.inputs.ends(i);
            (low + room, high - room, <S as FloatCore>::infinity())
        } else {
            let (low, high) = self.task.limits.ends(i - M);
            (low + room, high - room, self.hardest)
        }
    }

    /// The limits of a number in a step, first all inputs and then all outputs. After the end of the plan, gusts can do all that
    /// they ever can.
    fn ends(&self, step: usize, i: usize) -> (S, S) {
        if step < H {
            let (low, high, _) = self.limits(step * (M + C) + i);
            return (low, high);
        }
        let ((low, high), room) = if i < M {
            (self.task.inputs.ends(i), self.last_room.0[i])
        } else {
            (self.task.limits.ends(i - M), self.last_room.1[i - M])
        };
        (low + room, high - room)
    }

    /// Starts from the limits that the last plan met.
    fn prepare(&mut self, from: &SVector<S, N>, gone: Option<usize>) {
        let work = &mut self.work;
        work.loose = self.rest;
        add_products(&mut work.loose, &self.reach, from);
        work.pushes = SVector::zeros();
        work.sides = [Side::Free; V];
        work.count = 0;
        work.now = work.loose;
        let Some(gone) = gone else {
            return;
        };
        for at in 0..V.saturating_sub(gone * (M + C)) {
            let push = self.memory.pushes[at + gone * (M + C)];
            if push == S::zero() {
                continue;
            }
            let hardest = self.limits(at).2;
            let is_high = push > S::zero();
            let work = &mut self.work;
            // The price may have been higher for the last plan.
            work.pushes[at] = FloatCore::max(FloatCore::min(push, hardest), -hardest);
            work.sides[at] = match (FloatCore::abs(push) >= hardest, is_high) {
                (true, true) => Side::OverHigh,
                (true, false) => Side::OverLow,
                (false, _) if work.add(&self.give, at).is_err() => {
                    work.pushes[at] = S::zero();
                    Side::Free
                }
                (false, true) => Side::High,
                (false, false) => Side::Low,
            };
        }
        self.look();
    }

    /// How hard the active limits have to push so that all of them are met exactly.
    fn needed(&self) -> SVector<S, V> {
        let work = &self.work;
        let mut pushes = SVector::<S, V>::zeros();
        for (push, &at) in pushes.iter_mut().zip(work.active()) {
            let (low, high, _) = self.limits(at);
            let limit = if work.sides[at] == Side::High {
                high
            } else {
                low
            };
            *push = work.loose[at] - limit;
        }
        for (over, side) in work.sides.iter().enumerate() {
            if side.is_over() {
                let column = self.give.column(over);
                for (push, &at) in pushes.iter_mut().zip(work.active()) {
                    *push -= column[at] * work.pushes[over];
                }
            }
        }
        work.solve(&mut pushes);
        pushes
    }

    /// Sees where everything is with the present pushes.
    fn look(&mut self) {
        let work = &mut self.work;
        work.now = work.loose;
        let mut pushing = (0..V).filter(|&at| work.sides[at] != Side::Free);
        // Four at a time, so that each number is read and written less often.
        while let Some(first) = pushing.next() {
            // If there are fewer, 0 times any column.
            let part = |at: Option<usize>| {
                let (at, push) = at.map_or_else(|| (first, S::zero()), |at| (at, work.pushes[at]));
                (push, &self.give.as_slice()[at * V..(at + 1) * V])
            };
            let (p, a) = part(Some(first));
            let (q, b) = part(pushing.next());
            let (r, c) = part(pushing.next());
            let (s, d) = part(pushing.next());
            for ((((now, a), b), c), d) in work.now.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                *now -= *a * p + *b * q + *c * r + *d * s;
            }
        }
    }

    /// Lets the active limits push so that all of them are met exactly. If some would have to pull, or to push too hard, it
    /// lets go of all of them at once. Returns whether there were none.
    ///
    /// The pushes minimize a parabola (the dual problem), and each turn gets lower on it, so it cannot go around in
    /// circles. (Projected Newton method: Bertsekas, 1982.)
    fn balance_boldly(&mut self) -> bool {
        let count = self.work.count;
        let mut change = self.needed();
        let mut cut = change;
        let mut is_cut = false;
        for place in 0..count {
            let at = self.work.active[place];
            let hardest = self.limits(at).2;
            let needed = change[place];
            let possible = if self.work.sides[at] == Side::High {
                FloatCore::min(FloatCore::max(needed, S::zero()), hardest)
            } else {
                FloatCore::max(FloatCore::min(needed, S::zero()), -hardest)
            };
            is_cut |= possible != needed;
            change[place] = needed - self.work.pushes[at];
            cut[place] = possible - self.work.pushes[at];
        }
        if !is_cut {
            self.move_by(&change, S::one());
            self.look();
            return true;
        }
        let (fall, bend) = self.parabola(&cut);
        if fall > bend * real(0.6) {
            // All the way is much lower than here.
            self.move_by(&cut, S::one());
        } else {
            // To the first limit that would have to pull, or to the lowest point, if that comes before. What would have to
            // pull right away stays as it is.
            for place in 0..count {
                if self.work.pushes[self.work.active[place]] == S::zero() && cut[place] == S::zero()
                {
                    change[place] = S::zero();
                }
            }
            let (fall, bend) = self.parabola(&change);
            let most = if bend > S::zero() {
                FloatCore::min(fall / bend, S::one())
            } else {
                S::zero()
            };
            let (part, blocked) = self.room(&change, most);
            self.move_by(&change, part);
            if let Some((place, is_over)) = blocked {
                // Exactly, without what rounding left.
                let at = self.work.active[place];
                let hardest = self.limits(at).2;
                self.work.pushes[at] = match (is_over, self.work.sides[at]) {
                    (false, _) => S::zero(),
                    (true, Side::High) => hardest,
                    (true, _) => -hardest,
                };
            }
        }
        for place in (0..count).rev() {
            let at = self.work.active[place];
            let push = FloatCore::abs(self.work.pushes[at]);
            let is_over = push >= self.limits(at).2;
            if is_over || push == S::zero() {
                self.let_go(place, is_over);
            }
        }
        self.look();
        false
    }

    /// Lets the active limits push so that all of them are met exactly. If one would have to pull, or to push too hard, it
    /// only goes that far, and lets go of that one. Returns whether it met all of them.
    fn balance(&mut self) -> bool {
        let mut change = self.needed();
        for (change, &at) in change.iter_mut().zip(self.work.active()) {
            *change -= self.work.pushes[at];
        }
        let (part, blocked) = self.room(&change, S::one());
        self.move_by(&change, part);
        if let Some((place, is_over)) = blocked {
            self.let_go(place, is_over);
            return false;
        }
        self.look();
        true
    }

    /// If the pushes change like this: how fast the dual cost falls at first, and how it bends. The lowest point is where
    /// they are equal.
    fn parabola(&self, change: &SVector<S, V>) -> (S, S) {
        let (mut fall, mut bend) = (S::zero(), S::zero());
        for (&at, &by) in self.work.active().iter().zip(change.iter()) {
            let (low, high, _) = self.limits(at);
            let limit = if self.work.sides[at] == Side::High {
                high
            } else {
                low
            };
            fall += (self.work.now[at] - limit) * by;
            let column = self.give.column(at);
            let moved = self.work.active().iter().zip(change.iter());
            bend += by * moved.fold(S::zero(), |sum, (&i, by)| sum + column[i] * *by);
        }
        (fall, bend)
    }

    fn move_by(&mut self, change: &SVector<S, V>, part: S) {
        for place in 0..self.work.count {
            let at = self.work.active[place];
            self.work.pushes[at] += change[place] * part;
        }
    }

    /// How much of a change of the pushes is possible, up to `most`, and which limit is in the way: whether it pushes too
    /// hard, or not at all any more.
    fn room(&self, change: &SVector<S, V>, most: S) -> (S, Option<(usize, bool)>) {
        let work = &self.work;
        let mut part = most;
        let mut blocked = None;
        for place in 0..work.count {
            let at = work.active[place];
            let is_high = work.sides[at] == Side::High;
            // As if all limits were upper ones.
            let sign = if is_high { S::one() } else { -S::one() };
            let (push, change) = (work.pushes[at] * sign, change[place] * sign);
            let hardest = self.limits(at).2;
            if push + change * part < S::zero() {
                part = FloatCore::max(-push / change, S::zero());
                blocked = Some((place, false));
            } else if push + change * part > hardest {
                part = FloatCore::max((hardest - push) / change, S::zero());
                blocked = Some((place, true));
            }
        }
        (part, blocked)
    }

    fn let_go(&mut self, place: usize, is_over: bool) {
        let at = self.work.active[place];
        let is_high = self.work.sides[at] == Side::High;
        let hardest = self.limits(at).2;
        let work = &mut self.work;
        // Exactly, without what rounding left.
        let (side, push) = match (is_over, is_high) {
            (false, _) => (Side::Free, S::zero()),
            (true, true) => (Side::OverHigh, hardest),
            (true, false) => (Side::OverLow, -hardest),
        };
        work.sides[at] = side;
        work.pushes[at] = push;
        work.remove(place);
    }

    /// How far a number is beyond its limit, or how much room there is although it is pushed, and the side on which it
    /// should be active then. `None` if it is active already, or if nothing helps.
    fn beyond(&self, at: usize) -> Option<(S, Side)> {
        let (low, high, hardest) = self.limits(at);
        let now = self.work.now[at];
        let beyond = match self.work.sides[at] {
            Side::High | Side::Low => return None,
            Side::Free if now > high => (now - high, Side::High),
            Side::Free => (low - now, Side::Low),
            Side::OverHigh => (high - now, Side::High),
            Side::OverLow => (now - low, Side::Low),
        };
        // Nothing helps if no input moves it, or if no push is allowed.
        let is_possible = hardest > S::zero() && self.give[(at, at)] > S::zero();
        (beyond.0 > self.tolerance && is_possible).then_some(beyond)
    }

    /// The limit that has to change most.
    fn worst(&self) -> Option<(usize, Side)> {
        let mut most = S::zero();
        let mut worst = None;
        for at in 0..V {
            if let Some((off, side)) = self.beyond(at)
                && off > most
            {
                (most, worst) = (off, Some((at, side)));
            }
        }
        worst
    }

    /// One turn. Returns how it ended, if it did.
    fn turn(&mut self, run: &mut Run<S, N>) -> Option<Status> {
        if run.turns < BOLD && !run.is_careful {
            for at in 0..V {
                if let Some((_, side)) = self.beyond(at) {
                    if self.work.add(&self.give, at).is_ok() {
                        self.work.sides[at] = side;
                    } else {
                        // One of the others has to make room for it, which takes care.
                        run.is_careful = true;
                    }
                }
            }
            run.is_balanced = self.balance_boldly();
            let is_done = run.is_balanced && self.worst().is_none();
            return is_done.then(|| self.verdict());
        }
        if !run.is_balanced {
            run.is_balanced = self.balance();
            if !run.is_balanced {
                return None;
            }
        }
        let Some((new, side)) = self.worst() else {
            return Some(self.verdict());
        };
        run.is_balanced = false;
        // If it depends on the active limits, one of them has to make room first.
        while let Err(others) = self.work.add(&self.give, new) {
            let is_over = self.work.sides[new].is_over();
            let hardest = self.limits(new).2;
            let push = FloatCore::abs(self.work.pushes[new]);
            // It has to push harder, or less if it already pushes as hard as it may.
            let room = if is_over { push } else { hardest - push };
            let is_up = (side == Side::High) != is_over;
            let towards = if is_up { S::one() } else { -S::one() };
            let change = others * -towards;
            let (part, blocked) = self.room(&change, room);
            if !FloatCore::is_finite(part) {
                // Nobody can keep all of these.
                self.look();
                return Some(Status::Stuck);
            }
            self.move_by(&change, part);
            self.work.pushes[new] += towards * part;
            let Some((place, is_too_hard)) = blocked else {
                // It came to its own end first.
                self.work.sides[new] = match (is_over, side) {
                    (true, _) => Side::Free,
                    (false, Side::High) => Side::OverHigh,
                    (false, _) => Side::OverLow,
                };
                if is_over {
                    self.work.pushes[new] = S::zero();
                }
                self.look();
                return None;
            };
            self.let_go(place, is_too_hard);
        }
        self.work.sides[new] = side;
        self.look();
        None
    }

    fn verdict(&self) -> Status {
        if self.excess() > self.tolerance {
            Status::Stuck
        } else {
            Status::Solved
        }
    }

    /// How far the outputs of the plan are beyond their limits.
    fn excess(&self) -> S {
        let mut most = S::zero();
        for k in 0..H {
            let outputs = self.work.now.fixed_rows::<C>(k * (M + C) + M);
            most = FloatCore::max(most, self.beyond_limits(k, &outputs.into_owned()));
        }
        most
    }

    /// The same for a plan that is not finished. Its inputs had to be cut off, so the outputs are not where it thinks.
    fn excess_from(&self, state: &SVector<S, N>) -> S {
        let outputs = |state| self.task.outputs * state;
        let states = self.states(state).into_iter().enumerate();
        states.fold(S::zero(), |most, (k, state)| {
            FloatCore::max(most, self.beyond_limits(k, &outputs(state)))
        })
    }

    /// How far the outputs after step `k` are beyond their limits, or beyond the room that it leaves there.
    fn beyond_limits(&self, k: usize, outputs: &SVector<S, C>) -> S {
        let mut most = S::zero();
        for (i, output) in outputs.iter().enumerate() {
            let (low, high, _) = self.limits(k * (M + C) + M + i);
            most = FloatCore::max(most, FloatCore::max(*output - high, low - *output));
        }
        most
    }

    fn conclude(&mut self, run: &Run<S, N>) -> Option<Decision<S, M>> {
        if !all_finite(&self.work.now) {
            return None;
        }
        self.memory = ExactMpcState {
            format: Format,
            pushes: self.work.pushes,
            passed: run.passed,
        };
        let status = run.end.unwrap_or(Status::OutOfTime);
        Some(Decision {
            input: self.input(0),
            status,
            excess: if status == Status::OutOfTime && C > 0 {
                self.excess_from(&run.from)
            } else {
                self.excess()
            },
            passes: run.turns + 1,
        })
    }
}

impl<S: Real, const N: usize, const M: usize, const H: usize, const V: usize, const C: usize>
    Controller for ExactMpc<S, N, M, H, V, C>
{
    type Scalar = S;
    type Input = SVector<S, N>;
    type Output = Decision<S, M>;
    type State = ExactMpcState<S, V>;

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

/// Each portion is one turn. [`begin`](Anytime::begin) takes about as long as a few of them.
impl<S: Real, const N: usize, const M: usize, const H: usize, const V: usize, const C: usize>
    Anytime for ExactMpc<S, N, M, H, V, C>
{
    fn begin(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> bool {
        if !(all_finite(state) && time.is_valid()) {
            self.run = None;
            return false;
        }
        // The slope of a square is twice the number, and everything here leaves out that 2.
        self.hardest = self.price_from(state) * real(0.5);
        // The time of a plan that was not finished counts as well.
        let waited = self.run.map_or_else(S::zero, |run| run.waited) + time.since_last;
        let left = whole_steps(self.memory.passed + waited / self.step, H);
        self.prepare(state, left.map(|(gone, _)| gone));
        self.run = Some(Run {
            from: *state,
            waited,
            passed: left.map_or_else(S::zero, |(_, passed)| passed),
            turns: 0,
            is_balanced: false,
            is_careful: false,

            end: None,
        });
        true
    }

    fn advance(&mut self) -> Poll<Option<Decision<S, M>>> {
        let Some(mut run) = self.run.take() else {
            return Poll::Ready(None);
        };
        if run.end.is_some() || run.turns >= self.rounds {
            return Poll::Ready(self.conclude(&run));
        }
        run.end = self.turn(&mut run);
        run.turns += 1;
        self.run = Some(run);
        Poll::Pending
    }

    fn wrap_up(&mut self) {
        if let Some(run) = &mut self.run {
            run.end = run.end.or(Some(Status::OutOfTime));
        }
    }
}

impl<S, const N: usize, const M: usize, const H: usize, const V: usize, const C: usize>
    Planner<S, N, M> for ExactMpc<S, N, M, H, V, C>
where
    S: Real,
{
    type Plan = SMatrix<S, M, H>;
    const STEPS: usize = H;

    fn steps_in(&self, seconds: S) -> Option<usize> {
        let waited = self.run.map_or_else(S::zero, |run| run.waited) + seconds;
        whole_steps(self.memory.passed + waited / self.step, H).map(|(gone, _)| gone)
    }

    fn after(&self, state: &SVector<S, N>, input: &SVector<S, M>) -> SVector<S, N> {
        self.task.model.transition * state + self.task.model.input * input + self.drift
    }

    fn plan(&self) -> Self::Plan {
        self.inputs()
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
        let is_kept = |at: usize, value: S| {
            let (low, high, _) = self.limits(at);
            low - slack <= value && value <= high + slack
        };
        let mut state = *from;
        for (k, input) in plan.column_iter().enumerate().take(steps) {
            let input = input.into_owned();
            state = self.after(&state, &input);
            let output = self.task.outputs * state;
            let first = k * (M + C);
            let is_fine = (0..M).all(|i| is_kept(first + i, input[i]))
                && (0..C).all(|i| is_kept(first + M + i, output[i]));
            if !is_fine {
                return None;
            }
        }
        Some(state)
    }

    fn brake(&self, input: SVector<S, M>, step: usize) -> SVector<S, M> {
        SVector::from_fn(|i, _| {
            let (low, high) = self.ends(step, i);
            FloatCore::max(FloatCore::min(input[i], high), low)
        })
    }

    fn is_kept(&self, state: &SVector<S, N>, step: usize, slack: S) -> bool {
        let output = self.task.outputs * state;
        (0..C).all(|i| {
            let (low, high) = self.ends(step, M + i);
            low - slack <= output[i] && output[i] <= high + slack
        })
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
        // After the end of the plan, gusts can do all that they ever can.
        let axis = |i: usize| SVector::<S, M>::from_fn(|j, _| one_if(i == j));
        let is_kept = |(low, high): (S, S), room: S, value: S| {
            low + room - slack <= value && value <= high - room + slack
        };
        let output = outputs * state;
        (0..M).all(|i| {
            let room = self.last_room.0[i] + pushes.1(&axis(i));
            is_kept(inputs.ends(i), room, input[i])
        }) && (0..C).all(|i| {
            let room = self.last_room.1[i] + pushes.0(&outputs.row(i).transpose());
            is_kept(limits.ends(i), room, output[i])
        })
    }

    fn leaves_room(&self) -> bool {
        self.has_tube
    }
}

fn one_if<S: Real>(condition: bool) -> S {
    if condition { S::one() } else { S::zero() }
}
