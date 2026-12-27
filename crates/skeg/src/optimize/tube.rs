//! Linear MPC that keeps its limits whatever the gusts do, as long as they are not larger than promised. (Tube MPC.)
//!
//! A plan that uses a limit fully breaks it with the next gust. A [`TubeMpc`] plans for a system without gusts, and a
//! gain keeps the real one close to the plan (Mayne, Seron and Raković, 2005):
//!
//! ```text
//! real system    x[n+1] = A x[n] + B u[n] + G d[n],   each number of d from -1 to 1
//! plan           z[n+1] = A z[n] + B v[n]
//! command        u = v - K (x - z)
//! error          e = x - z,   e[n+1] = (A - B K) e[n] + G d[n]
//! ```
//!
//! The error does not depend on the plan, and it never leaves a certain set, the tube. How far that reaches in any
//! direction is a sum that a [`Tube`] works out. So the planner gets the same [task](LinearTask) with limits that
//! are tighter by just that.
//!
//! For a short plan with ranges, an `ExactMpc` [with a tube](super::exact::ExactMpc::with_tube) gets closer to its limits.
//! For a system that is not linear, there is [`Careful`].
//!
//! ```
//! use skeg::{Controller, Elapsed, design::{DesignError, lqr, sample}};
//! use skeg::nalgebra::{Matrix1, Matrix2, RowVector2, Vector2};
//! use skeg::optimize::{exact::ExactMpc, linear::LinearTask, sets::Range, tube::{Tube, TubeMpc}};
//!
//! // A cart, driven by its acceleration. There is a wall at 1 m, and gusts push with up to 0.2 m/s².
//! let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1);
//! let (error, effort) = (Matrix2::identity(), Matrix1::new(0.1));
//! let task = LinearTask::new(model, error, effort, Range::within(2.0))?
//!     .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
//!
//! let tube = Tube::new(model, lqr(&model, &error, &effort)?, model.input * 0.2)?;
//! let careful = tube.tighten(&task).expect("weaker gusts than that");
//! let mut planner = ExactMpc::<f64, 2, 1, 20, 40, 1>::new(careful, 0.1)?.cast::<f32>();
//! // It should wait right at the wall.
//! planner.set_target(Vector2::new(1.0, 0.0), Matrix1::zeros());
//! let mut control = TubeMpc::new(planner, tube.cast(), Range::within(2.0));
//!
//! let (a, b) = (model.transition.cast::<f32>(), model.input.cast::<f32>());
//! let mut state = Vector2::zeros();
//! let mut time = Elapsed::START;
//! for n in 0..200 {
//!     let decision = control.step(&state, time).expect("a valid state");
//!     let gust = if n % 40 < 20 { 0.2 } else { -0.2 };
//!     state = a * state + b * (decision.input.add_scalar(gust));
//!     assert!(state[0] <= 1.0);
//!     time = Elapsed::seconds(0.1);
//! }
//! assert!(state[0] > 0.8);
//! # Ok::<(), DesignError>(())
//! ```

use core::task::Poll;

use nalgebra::{RowSVector, SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    Decision, Limit, Number, Task,
    limits::length,
    linear::{LinearTask, cast, number},
    sets::{Set, Shrink},
};
use crate::{
    Anytime, Controller, Elapsed,
    design::{DesignError, Sampled},
    real::{Real, all_finite, real},
};

/// After so many steps, what is left of a gust has to be next to nothing.
const STEPS: usize = 20_000;

/// How far gusts can push a system away from its plan while a gain pulls it back.
///
/// `N` is the size of the state, `M` the number of inputs, and `W` how many independent gusts there are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tube<S, const N: usize, const M: usize, const W: usize> {
    gain: SMatrix<S, M, N>,
    /// How an error moves in one step.
    closed: SMatrix<S, N, N>,
    gusts: SMatrix<S, N, W>,
    /// After so many steps, a gust hardly counts. No number of the state can be off by more than `rest` before that.
    steps: usize,
    rest: S,
    /// How far each number of the state can be off.
    bounds: SVector<S, N>,
}

impl<S: Real, const N: usize, const M: usize, const W: usize> Tube<S, N, M, W> {
    /// `gain` is that of a [state feedback](crate::feedback::StateFeedback), such as an [`lqr`](crate::design::lqr).
    /// `gusts` says what the strongest gust of each kind adds to the state in one step, one column for each. They can come all
    /// at once, in both directions, and in any order.
    ///
    /// For a force with a limit, that is `model.input` times the strongest force. Errors of the model and of the
    /// measured state are gusts as well.
    ///
    /// Work it out in `f64`, and [`cast`](Self::cast) it.
    ///
    /// # Errors
    ///
    /// - [`DesignError::NotStable`] if errors do not vanish with this gain, or take more than 20 000 steps for it.
    /// - [`DesignError::NoSolution`] if a number is not finite.
    pub fn new(
        model: Sampled<S, N, M>,
        gain: SMatrix<S, M, N>,
        gusts: SMatrix<S, N, W>,
    ) -> Result<Self, DesignError> {
        let closed = model.transition - model.input * gain;
        if !(all_finite(&closed) && all_finite(&gain) && all_finite(&gusts)) {
            return Err(DesignError::NoSolution);
        }
        // What is left of a gust: no number is larger than `share` times the largest one before.
        let mut left = SMatrix::<S, N, N>::identity();
        let mut share = S::one();
        let mut steps = 0;
        while share > real(1e-6) {
            if steps == STEPS || !all_finite(&left) {
                return Err(DesignError::NotStable);
            }
            left *= closed;
            steps += 1;
            share = left
                .row_iter()
                .fold(S::zero(), |most, row| FloatCore::max(most, row.lp_norm(1)));
        }
        let mut tube = Self {
            gain,
            closed,
            gusts,
            steps,
            rest: S::zero(),
            bounds: SVector::zeros(),
        };
        // The largest error is at most what the last steps can do, plus `share` times the largest error before.
        tube.rest = tube.reaches().max() / (S::one() - share);
        tube.bounds = tube.reaches();
        Ok(tube)
    }

    /// How far it reaches along each axis.
    fn reaches(&self) -> SVector<S, N> {
        SVector::from_fn(|i, _| {
            let axis = SVector::from_fn(|j, _| if i == j { S::one() } else { S::zero() });
            self.reach(&axis)
        })
    }

    /// The most that `direction · error` can ever be. (The support function of the smallest set that errors never leave.)
    ///
    /// It is never less than that, and off by at most about a millionth.
    pub fn reach(&self, direction: &SVector<S, N>) -> S {
        let mut along = direction.transpose();
        let mut sum = S::zero();
        for _ in 0..self.steps {
            sum += self.push(&mut along);
        }
        sum + along.lp_norm(1) * self.rest
    }

    /// The most that `direction · error` can be after 0, 1, 2 and more steps, if there was no error at first. It gets
    /// closer and closer to [`reach`](Self::reach).
    pub fn growth<'a>(
        &'a self,
        direction: &SVector<S, N>,
    ) -> impl Iterator<Item = S> + use<'a, S, N, M, W> {
        let mut along = direction.transpose();
        let mut sum = S::zero();
        core::iter::repeat_with(move || {
            let now = sum;
            sum += self.push(&mut along);
            now
        })
    }

    /// What gusts can do along a direction, which then becomes the one for gusts that came a step earlier.
    ///
    /// A gust is worst if it pushes in the direction in which it still counts later.
    fn push(&self, along: &mut RowSVector<S, N>) -> S {
        let push = (*along * self.gusts).lp_norm(1);
        *along *= self.closed;
        push
    }

    /// The most that each number of the state can ever be off.
    pub const fn bounds(&self) -> &SVector<S, N> {
        &self.bounds
    }

    /// The gain that keeps the system in the tube.
    pub const fn gain(&self) -> &SMatrix<S, M, N> {
        &self.gain
    }

    /// The same task with limits that are tighter by as much as gusts can do. If a plan keeps these, the real system
    /// keeps the original ones.
    ///
    /// `None` if nothing is left of the limits. Then the gusts are too strong, or the gain is not good for them. A
    /// gain that reacts less needs less of the inputs, and one that reacts more keeps the outputs closer.
    pub fn tighten<U, Y, const C: usize>(
        &self,
        task: &LinearTask<S, N, M, C, U, Y>,
    ) -> Option<LinearTask<S, N, M, C, U::Output, Y::Output>>
    where
        U: Shrink<S, M>,
        Y: Shrink<S, C>,
    {
        let gain = self.gain.transpose();
        let outputs = task.outputs.transpose();
        Some(LinearTask {
            model: task.model,
            error: task.error,
            effort: task.effort,
            last: task.last,
            inputs: task.inputs.shrink(&|along| self.reach(&(gain * along)))?,
            outputs: task.outputs,
            limits: task
                .limits
                .shrink(&|along| self.reach(&(outputs * along)))?,
        })
    }

    /// The same in another precision.
    pub fn cast<T: Real>(&self) -> Tube<T, N, M, W> {
        Tube {
            gain: cast(&self.gain),
            closed: cast(&self.closed),
            gusts: cast(&self.gusts),
            steps: self.steps,
            rest: number(self.rest),
            bounds: cast(&self.bounds),
        }
    }
}

/// What can plan for a [`TubeMpc`]: an [`ExactMpc`](super::exact::ExactMpc) or a [`LinearMpc`](super::linear::LinearMpc).
pub trait Planner<S, const N: usize, const M: usize>:
    Anytime<Scalar = S, Input = SVector<S, N>, Output = Decision<S, M>>
{
    /// How many whole steps after the last plan it is in so many `seconds`, to the nearest one. `None` if that plan is
    /// over by then.
    fn steps_in(&self, seconds: S) -> Option<usize>;

    /// Where the model goes from a state in one step.
    fn after(&self, state: &SVector<S, N>, input: &SVector<S, M>) -> SVector<S, N>;
}

/// What a [`TubeMpc`] remembers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize, P: serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>, P: serde::Deserialize<'de>"
    ))
)]
pub struct TubeMpcState<S, P, const N: usize> {
    planner: P,
    /// Where the system without gusts was at the last step, and where it is at the next one. `None` before the first
    /// one.
    planned: Option<[SVector<S, N>; 2]>,
    surprises: u32,
}

/// Plans for a system without gusts, and keeps the real one close to that. See the [module docs](self) for an example
/// and for how it works.
///
/// `P` is the planner and `U` the set of allowed inputs.
///
/// Step it at the rate of the planner. The time beyond that of the planner is one product of a small matrix.
///
/// # What it promises
///
/// If
///
/// - the first plan is [solved](super::Status::Solved), and so are all others,
/// - and no gust is stronger than the [`Tube`] says,
///
/// then the real system keeps all limits of the original task after each step, up to the tolerance of the planner. The
/// input always keeps its own.
///
/// # What it cannot do
///
/// - **A gust that is stronger than promised breaks the promise.** If the system leaves the tube, it notices, plans
///   from the real state again, and counts that in [`surprises`](Self::surprises). Give the planner a price for its limits
///   if that can happen.
/// - **It does not see to it that there always is a next plan.** As for any planner here, a plan that keeps the limits now may
///   lead where that is impossible. Plan at least as long as it takes to stop. `skeg-lab-optimal` has one with a set to
///   end in, which proves that, but it does not run on a chip.
/// - **It is careful all the time,** also while there are no gusts. The plan does not know where the real system is,
///   so good luck does not make it better. An `ExactMpc` [with a tube](super::exact::ExactMpc::with_tube) does know, and
///   gets much closer to its limits. Take that one if all limits are ranges and the plan is short enough for it.
#[derive(Clone, Copy, Debug)]
pub struct TubeMpc<P, U, S, const N: usize, const M: usize, const W: usize> {
    planner: P,
    tube: Tube<S, N, M, W>,
    allowed: U,
    planned: Option<[SVector<S, N>; 2]>,
    surprises: u32,
    run: Option<Run<S, N>>,
}

/// A plan in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, const N: usize> {
    /// Where the system without gusts is.
    from: SVector<S, N>,
    /// How far the real one is from there.
    off: SVector<S, N>,
    is_surprised: bool,
}

impl<P, U, S, const N: usize, const M: usize, const W: usize> TubeMpc<P, U, S, N, M, W>
where
    S: Real,
    P: Planner<S, N, M>,
    U: Set<S, M>,
{
    /// The planner has to be made for a task that this tube has [tightened](Tube::tighten). `allowed` are the inputs of
    /// the original task.
    pub const fn new(planner: P, tube: Tube<S, N, M, W>, allowed: U) -> Self {
        Self {
            planner,
            tube,
            allowed,
            planned: None,
            surprises: 0,
            run: None,
        }
    }

    /// The planner, to look at its plan.
    pub const fn planner(&self) -> &P {
        &self.planner
    }

    /// The planner, to change its target from the next step on.
    pub const fn planner_mut(&mut self) -> &mut P {
        &mut self.planner
    }

    /// The tube.
    pub const fn tube(&self) -> &Tube<S, N, M, W> {
        &self.tube
    }

    /// Where the system without gusts was at the last step. `None` before the first one.
    pub const fn planned(&self) -> Option<&SVector<S, N>> {
        match &self.planned {
            Some([planned, _]) => Some(planned),
            None => None,
        }
    }

    /// How often the system was further off than the gusts can explain, or a step was missed. If that is not 0, the gusts are
    /// stronger than you said, or the model is worse.
    pub const fn surprises(&self) -> u32 {
        self.surprises
    }

    /// Whether an error can come from the gusts, with some room for rounding.
    fn is_inside(&self, off: &SVector<S, N>, state: &SVector<S, N>) -> bool {
        let noise = state.amax() * <S as FloatCore>::epsilon() * real(100.0);
        off.iter()
            .zip(self.tube.bounds.iter())
            .all(|(off, most)| FloatCore::abs(*off) <= *most * real(1.001) + noise)
    }
}

impl<P, U, S, const N: usize, const M: usize, const W: usize> Controller
    for TubeMpc<P, U, S, N, M, W>
where
    S: Real,
    P: Planner<S, N, M>,
    U: Set<S, M>,
{
    type Scalar = S;
    type Input = SVector<S, N>;
    /// The status and the excess are those of the plan without gusts, with the tighter limits.
    type Output = Decision<S, M>;
    type State = TubeMpcState<S, P::State, N>;

    fn step(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> Option<Decision<S, M>> {
        if !self.begin(state, time) {
            return None;
        }
        self.finish()
    }

    fn state(&self) -> Self::State {
        TubeMpcState {
            planner: self.planner.state(),
            planned: self.planned,
            surprises: self.surprises,
        }
    }

    fn restore(&mut self, state: Self::State) {
        self.run = None;
        self.planner.restore(state.planner);
        self.planned = state.planned;
        self.surprises = state.surprises;
    }
}

/// Each portion is one of the planner.
impl<P, U, S, const N: usize, const M: usize, const W: usize> Anytime for TubeMpc<P, U, S, N, M, W>
where
    S: Real,
    P: Planner<S, N, M>,
    U: Set<S, M>,
{
    fn begin(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> bool {
        self.run = None;
        if !all_finite(state) || !time.is_valid() {
            return false;
        }
        // If a step was missed, the last input took longer than planned, and nobody knows what that did.
        let steps = self.planner.steps_in(time.since_last);
        let inside = self
            .planned
            .and_then(|planned| planned.get(steps?).copied())
            .filter(|planned| self.is_inside(&(state - planned), state));
        let from = inside.unwrap_or(*state);
        if !self.planner.begin(&from, time) {
            return false;
        }
        self.run = Some(Run {
            from,
            off: state - from,
            is_surprised: self.planned.is_some() && inside.is_none(),
        });
        true
    }

    fn advance(&mut self) -> Poll<Option<Decision<S, M>>> {
        let Some(run) = self.run else {
            return Poll::Ready(None);
        };
        let Poll::Ready(decision) = self.planner.advance() else {
            return Poll::Pending;
        };
        self.run = None;
        let Some(mut decision) = decision else {
            return Poll::Ready(None);
        };
        let next = self.planner.after(&run.from, &decision.input);
        self.planned = Some([run.from, next]);
        self.surprises = self.surprises.saturating_add(u32::from(run.is_surprised));
        decision.input -= self.tube.gain * run.off;
        // Within the tube, this changes at most the last digit.
        self.allowed.project(&mut decision.input);
        Poll::Ready(Some(decision))
    }

    fn wrap_up(&mut self) {
        self.planner.wrap_up();
    }
}

/// How far gusts can push things along a plan. See [`Plan::reach`](super::Plan::reach).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reach<S, const M: usize, const H: usize, const C: usize> {
    /// How much each input may have to change in each step to stay on the plan.
    pub inputs: SMatrix<S, M, H>,
    /// How much each number with a [limit](Task::excess) can change after each step.
    pub excess: SMatrix<S, C, H>,
}

impl<S: Real, const M: usize, const H: usize, const C: usize> Reach<S, M, H, C> {
    /// Without any gusts.
    pub fn none() -> Self {
        Self {
            inputs: SMatrix::zeros(),
            excess: SMatrix::zeros(),
        }
    }
}

/// Another task that leaves room for gusts at its [limits](Task::excess). (Tube MPC for nonlinear systems.)
///
/// Give it to an [`Ilqr`](super::ilqr::Ilqr) or an [`Mpc`](super::Mpc). After each step, work out how far gusts
/// can [reach](super::Plan::reach) along the new plan, and [`leave_room`](Self::leave_room) for that in the next one. (That
/// is the idea of zero-order robust optimization, or zoRO, by Zanelli, Frey, Messerer and Diehl, 2021.)
///
/// ```
/// use skeg::{Controller, Elapsed, nalgebra::{Vector1, Vector2}, real::Real};
/// use skeg::optimize::{Number, Task, ilqr::Ilqr, sets::{Range, Set}, tube::Careful};
///
/// /// A cart with drag that waits at a wall at 1 m.
/// #[derive(Clone, Copy)]
/// struct Cart;
///
/// impl<S: Real> Task<S, 2, 1, 1> for Cart {
///     fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
///         let c = T::constant;
///         let speed = x[1] + (u[0] - x[1] * x[1].squared()) * c(0.1);
///         Vector2::new(x[0] + speed * c(0.1), speed)
///     }
///     fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
///         (x[0] - T::one()).squared() + (x[1].squared() + u[0].squared()) * T::constant(0.1)
///     }
///     fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
///         ((x[0] - T::one()).squared() + x[1].squared()) * T::constant(10.0)
///     }
///     fn allowed(&self) -> impl Set<S, 1> {
///         Range::within(skeg::real::real(2.0))
///     }
///     fn excess<T: Number<S>>(&self, _: usize, x: &Vector2<T>, _: &Vector1<T>) -> Vector1<T> {
///         Vector1::new(x[0] - T::one())
///     }
/// }
///
/// // Gusts push with up to 0.2 m/s², and it reacts to them about as strongly as the cost says.
/// let gusts = Vector2::new(0.002, 0.02);
/// let weights = (Vector2::new(1.0, 0.1), Vector1::new(0.1));
/// let mut control = Ilqr::<f32, _, 2, 1, 20, 1>::new(Careful::new(Cart), 0.1).in_real_time();
/// let mut state = Vector2::zeros();
/// for _ in 0..100 {
///     let input = control.step(&state, Elapsed::seconds(0.1)).expect("a valid state").input;
///     let plan = control.plan().with_feedback(weights.0, weights.1);
///     control.task_mut().leave_room(&plan.reach(&gusts));
///     state = Cart.next(&state, &input) + gusts;
///     // The solver may break a limit a bit by itself.
///     assert!(state[0] < 1.001);
/// }
/// assert!(state[0] > 0.98);
/// ```
///
/// # What it cannot do
///
/// - **It does not promise anything.** It takes the system to be linear close to the plan, and the room is that for the
///   plan before. And a plan that is not finished may break a limit by itself. In a test with 24 swing-ups in gusts on short
///   rails, and one round for each plan, a pendulum on a cart went 9 mm too far on average, and 31 mm without this. For
///   linear systems, a [`TubeMpc`] does promise something.
/// - **It does not leave room for the inputs.** [`Reach::inputs`] says how much they may have to change. If that matters,
///   [allow](Task::allowed) less.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Careful<P, S, const H: usize, const C: usize> {
    task: P,
    room: SMatrix<S, C, H>,
}

impl<P, S: Real, const H: usize, const C: usize> Careful<P, S, H, C> {
    /// The same task. It leaves no room yet.
    pub fn new(task: P) -> Self {
        Self {
            task,
            room: SMatrix::zeros(),
        }
    }

    /// The task itself.
    pub const fn task(&self) -> &P {
        &self.task
    }

    /// The task itself, to change a target or a parameter.
    pub const fn task_mut(&mut self) -> &mut P {
        &mut self.task
    }

    /// From now on, leaves as much room at each limit as it takes for this. It changes nothing if there is NaN or infinity in
    /// it.
    ///
    /// For a [cone](Limit::Axis), its tip moves up far enough for all sides together. For something that has to be
    /// [0](Limit::Zero), there is no room.
    pub fn leave_room<const N: usize, const M: usize>(&mut self, reach: &Reach<S, M, H, C>)
    where
        P: Task<S, N, M, C>,
    {
        if !all_finite(&reach.excess) {
            return;
        }
        for k in 0..H {
            let reach = reach.excess.column(k).into_owned();
            let mut first = 0;
            for row in 0..C {
                let (room, end) = match self.task.limit(row) {
                    Limit::NotAbove => (reach[row], row + 1),
                    Limit::Axis => (-reach[row] - length(&reach, first, row), row + 1),
                    Limit::Zero => (S::zero(), row + 1),
                    Limit::Side => (S::zero(), first),
                };
                self.room[(row, k)] = room;
                first = end;
            }
        }
    }
}

impl<P, S, const N: usize, const M: usize, const H: usize, const C: usize> Task<S, N, M, C>
    for Careful<P, S, H, C>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    fn next<T: Number<S>>(&self, state: &SVector<T, N>, input: &SVector<T, M>) -> SVector<T, N> {
        self.task.next(state, input)
    }

    fn cost<T: Number<S>>(&self, step: usize, state: &SVector<T, N>, input: &SVector<T, M>) -> T {
        self.task.cost(step, state, input)
    }

    fn final_cost<T: Number<S>>(&self, state: &SVector<T, N>) -> T {
        self.task.final_cost(state)
    }

    fn allowed(&self) -> impl Set<S, M> {
        self.task.allowed()
    }

    fn excess<T: Number<S>>(
        &self,
        step: usize,
        state: &SVector<T, N>,
        input: &SVector<T, M>,
    ) -> SVector<T, C> {
        let mut excess = self.task.excess(step, state, input);
        for (excess, room) in excess.iter_mut().zip(self.room.column(step).iter()) {
            *excess = *excess + *room;
        }
        excess
    }

    fn limit(&self, row: usize) -> Limit {
        self.task.limit(row)
    }
}
