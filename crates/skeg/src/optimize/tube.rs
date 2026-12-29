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
//! All of this needs a new plan in each step. If the chip can run out of time, or if there may be no plan at all, use a
//! [backup](TubeMpc::with_backup): then there is always a next step that keeps all limits.
//!
//! ```
//! use skeg::{Controller, Elapsed, design::{DesignError, lqr, sample}};
//! use skeg::nalgebra::{Matrix1, Matrix2, RowVector2, Vector2};
//! use skeg::optimize::{exact::ExactMpc, linear::LinearTask, sets::Range, tube::{Rest, Tube, TubeMpc}};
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
//! // From the first plan on, there is always a next one. It can get 1 mm too far for that.
//! let rest = Rest::new(&task, *tube.gain())?;
//! let mut control = TubeMpc::new(planner, tube.cast(), Range::within(2.0)).with_backup(rest.cast(), 1e-3);
//!
//! let (a, b) = (model.transition.cast::<f32>(), model.input.cast::<f32>());
//! let mut state = Vector2::zeros();
//! let mut time = Elapsed::START;
//! for n in 0..200 {
//!     let decision = control.step(&state, time).expect("a valid state");
//!     let gust = if n % 40 < 20 { 0.2 } else { -0.2 };
//!     state = a * state + b * (decision.input.add_scalar(gust));
//!     assert!(state[0] <= 1.001 && control.has_backup());
//!     time = Elapsed::seconds(0.1);
//! }
//! assert!(state[0] > 0.8);
//! # Ok::<(), DesignError>(())
//! ```

use core::{fmt::Debug, task::Poll};

use nalgebra::{RowSVector, SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    Decision, Limit, Number, Status, Task,
    limits::length,
    linear::{LinearTask, cast, number},
    sets::{Set, Shrink},
};
use crate::{
    Anytime, Controller, Elapsed,
    design::{DesignError, Sampled},
    format::Format,
    real::{Real, all_finite, real, symmetric},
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
    /// The inputs of a whole plan.
    type Plan: Copy + Debug + PartialEq;

    /// How many steps a plan has.
    const STEPS: usize;

    /// How many whole steps after the last plan it is in so many `seconds`, to the nearest one. `None` if that plan is
    /// over by then.
    fn steps_in(&self, seconds: S) -> Option<usize>;

    /// Where the model goes from a state in one step.
    fn after(&self, state: &SVector<S, N>, input: &SVector<S, M>) -> SVector<S, N>;

    /// The last plan.
    fn plan(&self) -> Self::Plan;

    /// A plan that does this in each step, one after the other.
    fn plan_of(input: impl FnMut(usize) -> SVector<S, M>) -> Self::Plan;

    /// What a plan does in a step. `None` after its end.
    fn input_of(plan: &Self::Plan, step: usize) -> Option<SVector<S, M>>;

    /// Where so many steps of a plan lead from a state. `None` if they break a limit by more than `slack` on the way.
    fn follow(
        &self,
        from: &SVector<S, N>,
        plan: &Self::Plan,
        steps: usize,
        slack: S,
    ) -> Option<SVector<S, N>>;

    /// The closest input that is allowed in a step, also after the end of a plan.
    fn brake(&self, input: SVector<S, M>, step: usize) -> SVector<S, M>;

    /// Whether a state is allowed right after a step, also after the end of a plan. It may break a limit by `slack`.
    fn is_kept(&self, state: &SVector<S, N>, step: usize, slack: S) -> bool;

    /// Whether everything is allowed after the end of a plan that is close to a state and an input. `pushes` say how far the state
    /// and the input can be from there in a direction. A limit may be broken by `slack`.
    fn allows(
        &self,
        around: (&SVector<S, N>, &SVector<S, M>),
        pushes: (&impl Fn(&SVector<S, N>) -> S, &impl Fn(&SVector<S, M>) -> S),
        slack: S,
    ) -> bool;

    /// Whether its plans leave more and more room for gusts, and so have to start from the real state.
    fn leaves_room(&self) -> bool;
}

/// A plan has to be close to a place where the system can stay within so many steps after its end.
const BRAKING: usize = 60;

/// It looks every so many steps whether it is.
const LOOK: usize = 4;

/// Whether a set has this point, or one that is at most `slack` away in each number.
pub(super) fn is_near<S: Real, const D: usize>(
    set: &impl Set<S, D>,
    point: &SVector<S, D>,
    slack: S,
) -> bool {
    let mut nearest = *point;
    set.project(&mut nearest);
    (0..D).all(|i| FloatCore::abs(point[i] - nearest[i]) <= slack)
}

/// Where a linear system can stay, and what a gain does close to that. A [`TubeMpc`] needs this to be sure that there always is a
/// [next step](TubeMpc::with_backup).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rest<S, const N: usize, const M: usize> {
    gain: SMatrix<S, M, N>,
    /// If the state changes by this much in a step without input, how far the closest place to stay is, and the input
    /// that it takes there.
    away: SMatrix<S, N, N>,
    hold: SMatrix<S, M, N>,
    /// `root * error` never gets longer with the gain. (It is the root of a Lyapunov function.)
    root: SMatrix<S, N, N>,
    /// The transposed inverse.
    back: SMatrix<S, N, N>,
}

impl<S: Real, const N: usize, const M: usize> Rest<S, N, M> {
    /// `gain` is that of the [`Tube`]. From the task, only the model and the costs count. Work it out in `f64`, and
    /// [`cast`](Self::cast) it.
    ///
    /// # Errors
    ///
    /// - [`DesignError::NotStable`] if the system does not come to rest with this gain.
    /// - [`DesignError::NoSolution`] if there is something that no input can hold, or if a cost is not valid.
    pub fn new<U, Y, const C: usize>(
        task: &LinearTask<S, N, M, C, U, Y>,
        gain: SMatrix<S, M, N>,
    ) -> Result<Self, DesignError> {
        let Sampled { transition, input } = &task.model;
        // What an error costs until it is gone. That falls in each step. (This solves the Lyapunov equation.)
        let mut ahead = transition - input * gain;
        let mut cost = symmetric(task.error + gain.transpose() * task.effort * gain);
        for _ in 0..60 {
            cost += symmetric(ahead.transpose() * cost * ahead);
            ahead *= ahead;
        }
        if !all_finite(&cost) || ahead.amax() > real(1e-3) {
            return Err(DesignError::NotStable);
        }
        // Also for errors that cost nothing.
        let least = cost.diagonal().max() * real(1e-9);
        cost += SMatrix::from_diagonal_element(least);
        let lower = cost.cholesky().ok_or(DesignError::NoSolution)?;
        let root = lower.l().transpose();

        // The closest place to stay is that with the least `(x - z)' error (x - z) + u' effort u` for which
        // `(A - 1) x + B u + drift = 0`. The input hardly counts, because it follows from the place. With `cost` instead of
        // `error`, it would be where the gain takes the system with the least effort. For a fast cart, that is far ahead, and so
        // it would brake late.
        let least = task.error.diagonal().max() * real(1e-3);
        let inverse = (task.error + SMatrix::from_diagonal_element(least))
            .cholesky()
            .ok_or(DesignError::NoSolution)?
            .inverse();
        let moves = transition - SMatrix::identity();
        let cheap = (task.effort * real::<S>(1e-4))
            .cholesky()
            .ok_or(DesignError::NoSolution)?
            .inverse();
        let price =
            symmetric(moves * inverse * moves.transpose() + input * cheap * input.transpose())
                .cholesky()
                .ok_or(DesignError::NoSolution)?
                .inverse();
        let rest = Self {
            gain,
            away: inverse * moves.transpose() * price,
            hold: cheap * input.transpose() * price,
            root,
            back: root
                .transpose()
                .try_inverse()
                .ok_or(DesignError::NoSolution)?,
        };
        let is_fine = all_finite(&rest.away) && all_finite(&rest.hold) && all_finite(&rest.back);
        is_fine.then_some(rest).ok_or(DesignError::NoSolution)
    }

    /// The closest place to a state where the system can stay, and the input that it takes there. `after` is where the state
    /// goes without any input.
    pub fn closest(
        &self,
        state: &SVector<S, N>,
        after: &SVector<S, N>,
    ) -> (SVector<S, N>, SVector<S, M>) {
        let moves = after - state;
        (state - self.away * moves, -(self.hold * moves))
    }

    /// The same in another precision.
    pub fn cast<T: Real>(&self) -> Rest<T, N, M> {
        Rest {
            gain: cast(&self.gain),
            away: cast(&self.away),
            hold: cast(&self.hold),
            root: cast(&self.root),
            back: cast(&self.back),
        }
    }
}

/// A plan that has been checked, and where it ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize, I: serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>, I: serde::Deserialize<'de>"
    ))
)]
struct Backup<S, I, const N: usize, const M: usize> {
    plan: I,
    /// It follows only so many steps of it, and then brakes.
    steps: usize,
    /// Which step of it comes next.
    step: usize,
    /// Where to stay after that, and with which input.
    place: SVector<S, N>,
    hold: SVector<S, M>,
}

/// What a [`TubeMpc`] remembers: `P` is what its planner does, and `I` a plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize, P: serde::Serialize, I: serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>, P: serde::Deserialize<'de>, I: serde::Deserialize<'de>"
    ))
)]
pub struct TubeMpcState<S, P, I, const N: usize, const M: usize> {
    format: Format<1>,
    planner: P,
    /// Where the system without gusts was at the last step, and where it is at the next one. `None` before the first
    /// one.
    planned: Option<[SVector<S, N>; 2]>,
    backup: Option<Backup<S, I, N, M>>,
    surprises: u32,
    rescues: u32,
}

/// Plans for a system without gusts, and keeps the real one close to that. See the [module docs](self) for an example
/// and for how it works.
///
/// `P` is the planner and `U` the set of allowed inputs.
///
/// Step it at the rate of the planner. The time beyond that of the planner is one product of a small matrix. A
/// [backup](Self::with_backup) needs about as much as half a round of a `LinearMpc`: 0.13 ms on a Cortex-M4F at 168 MHz for a
/// rocket with 6 states, 3 inputs and 20 steps. That is in the last portion of a step. If the plan is bad, it takes longer: the
/// longest last portion there took 0.63 ms instead of 0.37 ms.
///
/// # What it promises
///
/// If no gust is stronger than the [`Tube`] says, then the real system keeps all limits of the original task after each step, as
/// long as the plans are [solved](Status::Solved), up to the tolerance of the planner. The input always keeps its own.
///
/// **[With a backup](Self::with_backup), one good plan is enough.** From then on, there is a next step that keeps all limits,
/// whatever the planner does.
///
/// # What it cannot do
///
/// - **A gust that is stronger than promised breaks the promise.** If the system leaves the tube, it notices, plans
///   from the real state again, and counts that in [`surprises`](Self::surprises). Give the planner a price for its limits
///   if that can happen.
/// - **It is careful all the time,** also while there are no gusts, if its limits are [tighter](Tube::tighten). The plan does
///   not know where the real system is, so good luck does not make it better. With an `ExactMpc` that has a
///   [tube](super::exact::ExactMpc::with_tube), each plan starts from the real state and gets much closer to the limits. Take
///   that one if all limits are ranges and the plan is short enough for it.
#[derive(Clone, Copy, Debug)]
pub struct TubeMpc<P, U, S, const N: usize, const M: usize, const W: usize>
where
    P: Planner<S, N, M>,
{
    planner: P,
    tube: Tube<S, N, M, W>,
    allowed: U,
    /// What it takes to check a plan, and by how much a limit may be broken.
    check: Option<(Rest<S, N, M>, S)>,
    planned: Option<[SVector<S, N>; 2]>,
    backup: Option<Backup<S, P::Plan, N, M>>,
    surprises: u32,
    rescues: u32,
    run: Option<Run<S, P::Plan, N, M>>,
}

/// A plan in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, I, const N: usize, const M: usize> {
    /// Where the system is.
    real: SVector<S, N>,
    /// Where the new plan starts.
    from: SVector<S, N>,
    /// Where the system without gusts is according to the last plan, and what that does next. `None` if nobody knows.
    planned: Option<SVector<S, N>>,
    backup: Option<Backup<S, I, N, M>>,
    is_surprised: bool,
}

impl<P, U, S, const N: usize, const M: usize, const W: usize> TubeMpc<P, U, S, N, M, W>
where
    S: Real,
    P: Planner<S, N, M>,
    U: Set<S, M>,
{
    /// The planner has to be made for a task that this tube has [tightened](Tube::tighten), or be an `ExactMpc`
    /// [with this tube](super::exact::ExactMpc::with_tube). `allowed` are the inputs of the original task.
    pub const fn new(planner: P, tube: Tube<S, N, M, W>, allowed: U) -> Self {
        Self {
            planner,
            tube,
            allowed,
            check: None,
            planned: None,
            backup: None,
            surprises: 0,
            rescues: 0,
            run: None,
        }
    }

    /// Always has a plan that it can follow, whatever the planner does.
    ///
    /// It checks each new plan: whether it keeps all limits, with at most `slack` beyond them, and whether the system can brake
    /// after its end until it can stay somewhere forever. If not, half of the plan has to do, or a quarter, and so on: the next
    /// step is the same. If not even that step is fine, for instance because the planner ran out of time, it goes on with
    /// the last plan that was, and brakes when that is over. So once [a plan was fine](Self::has_backup), all limits are kept from
    /// then on, up to `slack`. (That is the idea of a predictive safety filter, by Wabersich and Zeilinger, 2018.)
    ///
    /// If the planner has enough time, this changes nothing but the time that a step takes.
    ///
    /// There has to be some room around the place where it goes. A rocket that lands at the very tip of its
    /// [cone](super::sets::Cone) has none, so let it aim a bit higher.
    ///
    /// [`rescues`](Self::rescues) counts how often it had to follow an old plan. If that happens although the planner has
    /// enough time, allow more slack: about as much as the planner has tolerance, or some times more for a `LinearMpc`.
    #[must_use]
    pub const fn with_backup(mut self, rest: Rest<S, N, M>, slack: S) -> Self {
        self.check = Some((rest, slack));
        self
    }

    /// Whether there is a plan that keeps all limits from now on.
    pub const fn has_backup(&self) -> bool {
        self.backup.is_some()
    }

    /// How often it followed an older plan because the new one was not good enough.
    pub const fn rescues(&self) -> u32 {
        self.rescues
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

    /// A plan that keeps all limits forever if it follows so many steps of it and then brakes. If it can still get to `old`, a place
    /// that was fine before, it goes there, and otherwise to the closest one.
    fn checked(
        &self,
        from: &SVector<S, N>,
        plan: P::Plan,
        steps: usize,
        old: Option<(SVector<S, N>, SVector<S, M>)>,
    ) -> Option<Backup<S, P::Plan, N, M>> {
        let (rest, slack) = self.check.as_ref()?;
        let end = self.planner.follow(from, &plan, steps, *slack)?;
        let closest = rest.closest(&end, &self.planner.after(&end, &SVector::zeros()));
        old.into_iter()
            .chain([closest])
            .map(|(place, hold)| Backup {
                plan,
                steps,
                step: 0,
                place,
                hold,
            })
            .find(|backup| self.comes_to_rest(rest, backup, end, *slack))
    }

    /// The new plan, if its first step is fine. Nothing holds a plan back at its end, so it often gets to a limit too fast there.
    /// Then only its first half counts, or a quarter, and so on.
    fn accepted(&self, run: &Run<S, P::Plan, N, M>) -> Option<Backup<S, P::Plan, N, M>> {
        let plan = self.planner.plan();
        let old = run.backup.map(|backup| (backup.place, backup.hold));
        let mut steps = P::STEPS;
        while steps > 0 {
            let checked = self.checked(&run.from, plan, steps, old);
            if checked.is_some() {
                return checked;
            }
            steps /= 2;
        }
        None
    }

    /// Whether it keeps all limits forever if it brakes from a state on.
    fn comes_to_rest(
        &self,
        rest: &Rest<S, N, M>,
        backup: &Backup<S, P::Plan, N, M>,
        mut state: SVector<S, N>,
        slack: S,
    ) -> bool {
        for k in 0..=BRAKING {
            // With the gain, `root * (state - place)` never gets longer than it is now.
            let length = (rest.root * (state - backup.place)).norm();
            if !FloatCore::is_finite(length) {
                return false;
            }
            let state_push = |along: &SVector<S, N>| (rest.back * along).norm() * length;
            let gain = rest.gain.transpose();
            let input_push = |along: &SVector<S, M>| state_push(&(gain * along));
            let (around, pushes) = ((&backup.place, &backup.hold), (&state_push, &input_push));
            if k.is_multiple_of(LOOK) && self.planner.allows(around, pushes, slack) {
                return true;
            }
            // Not yet. So it brakes as hard as it may.
            let step = backup.steps + k;
            let input = self.braking(backup, &state, step);
            state = self.planner.after(&state, &input);
            if !self.planner.is_kept(&state, step, slack) {
                return false;
            }
        }
        false
    }

    /// What a checked plan does next in a state without gusts.
    fn next_input(
        &self,
        backup: &Backup<S, P::Plan, N, M>,
        planned: &SVector<S, N>,
    ) -> SVector<S, M> {
        P::input_of(&backup.plan, backup.step)
            .filter(|_| backup.step < backup.steps)
            .unwrap_or_else(|| self.braking(backup, planned, backup.step))
    }

    /// The same after its end.
    fn braking(
        &self,
        backup: &Backup<S, P::Plan, N, M>,
        planned: &SVector<S, N>,
        step: usize,
    ) -> SVector<S, M> {
        let input = backup.hold - self.tube.gain * (planned - backup.place);
        self.planner.brake(input, step)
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
    /// The status is that of the new plan without gusts, with the tighter limits. The excess is that of the plan that it follows.
    type Output = Decision<S, M>;
    type State = TubeMpcState<S, P::State, P::Plan, N, M>;

    fn step(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> Option<Decision<S, M>> {
        if !self.begin(state, time) {
            return None;
        }
        self.finish()
    }

    fn state(&self) -> Self::State {
        TubeMpcState {
            format: Format,
            planner: self.planner.state(),
            planned: self.planned,
            backup: self.backup,
            surprises: self.surprises,
            rescues: self.rescues,
        }
    }

    fn restore(&mut self, state: Self::State) {
        self.run = None;
        self.planner.restore(state.planner);
        self.planned = state.planned;
        self.backup = state.backup;
        self.surprises = state.surprises;
        self.rescues = state.rescues;
    }
}

/// Each portion is one of the planner. The last one also checks the plan if there is a [backup](TubeMpc::with_backup).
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
        let planned = self
            .planned
            .and_then(|planned| planned.get(steps?).copied())
            .filter(|planned| self.is_inside(&(state - planned), state));
        let from = if self.planner.leaves_room() {
            *state
        } else {
            planned.unwrap_or(*state)
        };
        if !self.planner.begin(&from, time) {
            return false;
        }
        self.run = Some(Run {
            real: *state,
            from,
            planned,
            backup: self.backup.zip(steps).map(|(backup, gone)| Backup {
                step: backup.step.saturating_add(gone),
                ..backup
            }),
            is_surprised: self.planned.is_some() && planned.is_none(),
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

        let checked = decision.and(self.check).and_then(|_| self.accepted(&run));
        let old = run.planned.zip(run.backup).filter(|_| checked.is_none());
        let (planned, mut decision) = if let Some((planned, backup)) = old {
            self.rescues = self.rescues.saturating_add(1);
            let followed = Decision {
                input: self.next_input(&backup, &planned),
                status: decision.map_or(Status::Stuck, |decision| decision.status),
                excess: S::zero(),
                passes: decision.map_or(0, |decision| decision.passes),
            };
            self.backup = Some(backup);
            (planned, followed)
        } else {
            let Some(mut decision) = decision else {
                self.backup = None;
                return Poll::Ready(None);
            };
            if let Some(backup) = &checked {
                decision.input = self.next_input(backup, &run.from);
            }
            self.backup = checked;
            (run.from, decision)
        };
        let next = self.planner.after(&planned, &decision.input);
        self.planned = Some([planned, next]);
        self.surprises = self.surprises.saturating_add(u32::from(run.is_surprised));
        decision.input -= self.tube.gain * (run.real - planned);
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

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix2, RowSVector, RowVector2, SMatrix, SVector, Vector2};

    use super::{Planner, Rest, Tube, TubeMpc};
    use crate::{
        design::{lqr, sample},
        optimize::{
            exact::ExactMpc,
            linear::{LinearMpc, LinearTask},
            sets::{Everything, Range},
        },
    };

    /// Whether a cart with a wall at 1 m may follow a plan from rest at a place, and stop after it: with a `LinearMpc`, with an
    /// `ExactMpc`, and with one that has a tube.
    fn verdicts(place: f64, plan: RowSVector<f64, 10>) -> [bool; 3] {
        let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
        let model = sample(&rates, &Vector2::new(0.0, 1.0), 0.1);
        let (error, effort) = (Matrix2::identity(), Matrix1::new(0.1));
        let push = Range::within(2.0);
        let gain = lqr(&model, &error, &effort).unwrap();
        let task = LinearTask::new(model, error, effort, push)
            .unwrap()
            .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
        let tube = Tube::new(model, gain, model.input * 0.2).unwrap();
        let rest = Rest::new(&task, gain).unwrap();
        let exact = ExactMpc::<f64, 2, 1, 10, 20, 1>::new(task, 0.1).unwrap();
        let spread = LinearMpc::<f64, 2, 1, 10, 1>::new(task, 0.1).unwrap();
        let from = Vector2::new(place, 0.0);
        [
            is_fine(spread, tube, push, rest, &from, plan),
            is_fine(exact, tube, push, rest, &from, plan),
            is_fine(
                exact.with_tube(&tube).unwrap(),
                tube,
                push,
                rest,
                &from,
                plan,
            ),
        ]
    }

    fn is_fine<P: Planner<f64, 2, 1>>(
        planner: P,
        tube: Tube<f64, 2, 1, 1>,
        allowed: Range<f64, 1>,
        rest: Rest<f64, 2, 1>,
        from: &Vector2<f64>,
        plan: RowSVector<f64, 10>,
    ) -> bool {
        let control = TubeMpc::new(planner, tube, allowed).with_backup(rest, 1e-9);
        control
            .checked(from, P::plan_of(|k| Matrix1::new(plan[k])), 10, None)
            .is_some()
    }

    /// An `ExactMpc` with a tube leaves as much room as the gusts can need by then, and in the end all of it.
    #[test]
    fn there_is_room_for_gusts_after_the_end_of_a_plan() {
        let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
        let model = sample(&rates, &Vector2::new(0.0, 1.0), 0.1);
        let (error, effort) = (Matrix2::identity(), Matrix1::new(0.1));
        let gain = lqr(&model, &error, &effort).unwrap();
        let along = Vector2::new(1.0, 0.0);
        let task = LinearTask::new(model, error, effort, Range::within(2.0))
            .unwrap()
            .with_outputs(along.transpose(), Range::within(1.0));
        let tube = Tube::new(model, gain, model.input * 0.2).unwrap();
        let planner = ExactMpc::<f64, 2, 1, 10, 20, 1>::new(task, 0.1).unwrap();
        let planner = planner.with_tube(&tube).unwrap();
        let at = |place: f64| Vector2::new(place, 0.0);
        let (push, wall) = (
            2.0 - tube.reach(&gain.transpose()),
            1.0 - tube.reach(&along),
        );
        for step in [0, 3, 9, 10, 50] {
            let (push, wall) = if step < 10 {
                let room = |along| tube.growth(&along).nth(step).unwrap();
                let next = tube.growth(&along).nth(step + 1).unwrap();
                (2.0 - room(gain.transpose()), 1.0 - next)
            } else {
                (push, wall)
            };
            let strongest = planner.brake(Matrix1::new(9.0), step)[0];
            assert!(
                (strongest - push).abs() < 1e-12,
                "{step}: {strongest} {push}"
            );
            assert!(planner.is_kept(&at(wall - 1e-9), step, 0.0), "{step}");
            assert!(!planner.is_kept(&at(wall + 1e-9), step, 0.0), "{step}");
            assert!(planner.is_kept(&at(wall + 0.009), step, 0.01), "{step}");
            assert!(!planner.is_kept(&at(-wall - 0.011), step, 0.01), "{step}");
        }
        // Around a place to stay, there has to be room for how far it still is from there as well.
        let allows = |place: f64, hold: f64, far: f64| {
            let around = (&at(place), &Matrix1::new(hold));
            let pushes = (&|_: &Vector2<f64>| far, &|_: &Matrix1<f64>| far * 2.0);
            planner.allows(around, pushes, 0.0)
        };
        for far in [0.0, 0.1] {
            let (place, hold) = (wall - far, push - 2.0 * far);
            assert!(allows(place - 1e-9, 0.0, far) && !allows(place + 1e-9, 0.0, far));
            assert!(allows(0.0, hold - 1e-9, far) && !allows(0.0, hold + 1e-9, far));
        }
    }

    #[test]
    fn a_plan_that_breaks_a_limit_is_refused() {
        // Forward and back again. With all it has, the cart gets about 0.5 m far in a second.
        let there =
            |push: f64| RowSVector::<f64, 10>::from_fn(|_, k| if k < 5 { push } else { -push });
        assert_eq!(verdicts(0.0, there(0.0)), [true; 3]);
        assert_eq!(verdicts(0.0, there(1.0)), [true; 3]);
        // This is the strongest push, and leaves nothing to answer gusts with.
        assert_eq!(verdicts(0.0, there(2.0)), [true, true, false]);
        // Too strong for a single step in the middle.
        let mut strong = there(1.0);
        strong[3] = 2.01;
        assert_eq!(verdicts(0.0, strong), [false; 3]);
        // This gets 0.09 m closer to the wall, and is on its way back at the end.
        let nod = RowSVector::from_fn(|_, k| if k < 3 { 1.0 } else { -1.0 });
        assert_eq!(verdicts(0.8, nod), [true; 3]);
        assert_eq!(verdicts(0.9, nod), [true, true, false]);
        assert_eq!(verdicts(0.95, nod), [false; 3]);
    }

    /// `root * error` gets shorter in each step, and says how far a state can be off in any direction.
    #[test]
    fn a_rest_knows_how_errors_shrink() {
        let rates = Matrix2::new(0.0, 1.0, -3.0, 0.2);
        let model = sample(&rates, &Vector2::new(0.0, 1.0), 0.1);
        // The place costs nothing, so the root needs some help.
        let error = Matrix2::from_diagonal(&Vector2::new(0.0, 1.0));
        let effort = Matrix1::new(0.1);
        let gain = lqr(&model, &Matrix2::identity(), &effort).unwrap();
        let task = LinearTask::new(model, error, effort, Everything).unwrap();
        let rest = Rest::new(&task, gain).unwrap();
        for k in 0..64 {
            let (sin, cos) = (f64::from(k) * 0.1).sin_cos();
            let off = Vector2::new(cos, sin) * 3.0;
            let length = (rest.root * off).norm();
            let next = (model.transition - model.input * gain) * off;
            assert!((rest.root * next).norm() <= length * (1.0 + 1e-9), "{off}");
            // The bound for a direction is one, and there is a state that reaches it.
            let along = Vector2::new(sin, cos);
            let bound = (rest.back * along).norm() * length;
            assert!(along.dot(&off) <= bound * (1.0 + 1e-12));
            let worst = rest.back.transpose() * (rest.back * along).normalize() * length;
            assert!(((rest.root * worst).norm() / length - 1.0).abs() < 1e-9);
            assert!((along.dot(&worst) / bound - 1.0).abs() < 1e-9);
        }
    }

    /// With a constant push as well, such as that of gravity.
    #[test]
    fn a_place_to_rest_is_one() {
        let rates = SMatrix::<f64, 4, 4>::from_fn(|i, j| if j == i + 2 { 1.0 } else { 0.0 });
        let forces = SMatrix::<f64, 4, 2>::from_fn(|i, j| if i == j + 2 { 1.0 } else { 0.0 });
        let model = sample(&rates, &forces, 0.1);
        let (error, effort) = (SMatrix::identity(), SMatrix::identity() * 0.1);
        let gain = lqr(&model, &error, &effort).unwrap();
        let task = LinearTask::new(model, error, effort, Everything).unwrap();
        let rest = Rest::new(&task, gain).unwrap();
        let drift = SVector::from([0.0, -0.05, 0.0, -1.0]);
        let state = SVector::from([3.0, -2.0, 0.5, 0.0]);
        let (place, hold) = rest.closest(&state, &(model.transition * state + drift));
        let next = model.transition * place + model.input * hold + drift;
        assert!((next - place).amax() < 1e-9, "{place} {next}");
        assert!((hold - SVector::from([0.0, 10.0])).amax() < 1e-9, "{hold}");
        // The closest one is where it is, but at rest.
        assert!((place - state).amax() < 0.51, "{place}");
        assert!(
            place[2].abs() < 1e-9 && (place[1] + 2.0).abs() < 1e-3,
            "{place}"
        );
        // If it already rests there, it stays.
        let (same, _) = rest.closest(&place, &(model.transition * place + drift));
        assert!((same - place).amax() < 1e-6, "{same}");
    }
}
