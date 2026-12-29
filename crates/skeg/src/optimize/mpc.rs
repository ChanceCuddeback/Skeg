use core::{ops::ControlFlow, task::Poll};

use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    Limit, Number, Objective, Plan, Slope, Status,
    curved::{Curved, Sloped, weighted},
    limits::{Limited, Limits, Outcome, Search},
    number::varying,
    plan::{Track, inputs_of},
    sets::Set,
};
use crate::{
    Anytime, Controller, Elapsed, Invalid, Policy,
    format::Format,
    manifold::Space,
    real::{Real, all_finite, real},
};

/// What an [`Mpc`] should do: how the system moves, and what is good and bad.
///
/// `N` is the size of the state, `M` the number of inputs, and `C` that of the limits besides those of
/// the inputs. The functions take any [`Number`], so write them once and use them in a simulation as
/// well.
///
/// They should be smooth: no `if`, no jumps and no corners.
pub trait Task<S: Real, const N: usize, const M: usize, const C: usize = 0> {
    /// The state after one step, during which the input stays the same.
    /// [`rk4`](crate::sim::rk4) turns a differential equation into this.
    fn next<T: Number<S>>(&self, state: &SVector<T, N>, input: &SVector<T, M>) -> SVector<T, N>;

    /// How bad it is to be in a state and give an input. `step` counts from 0, which is now.
    ///
    /// Give each input some cost, even if it is tiny. Otherwise, many plans are equally good, and the
    /// solver takes long to choose one.
    fn cost<T: Number<S>>(&self, step: usize, state: &SVector<T, N>, input: &SVector<T, M>) -> T;

    /// How bad it is to end up in a state. It stands for everything after the plan, so make it larger
    /// than the cost of a step.
    fn final_cost<T: Number<S>>(&self, state: &SVector<T, N>) -> T;

    /// Which inputs are allowed. A plan never leaves this set, not even an unfinished one.
    fn allowed(&self) -> impl Set<S, M>;

    /// Other limits, such as the end of a rail. Each number must not be above 0, unless
    /// [`limit`](Self::limit) says something else.
    ///
    /// `state` is the one after the step with this `input`. `step` counts from 0, as for the cost, so the
    /// end of the plan is after the last one. The solver may break these a bit, and says so in
    /// [`Decision::excess`]. So leave some room. All numbers should be of a similar size.
    fn excess<T: Number<S>>(
        &self,
        _step: usize,
        _state: &SVector<T, N>,
        _input: &SVector<T, M>,
    ) -> SVector<T, C> {
        SVector::from_element(T::zero())
    }

    /// What number `row` of [`excess`](Self::excess) has to do.
    ///
    /// For something that only has to be 0 at the end of the plan, such as a speed, multiply it by 0 in all
    /// other steps.
    fn limit(&self, _row: usize) -> Limit {
        Limit::NotAbove
    }
}

/// A [`Task`] whose state can be any [`Space`], such as an orientation, or a robot that is free to turn. Its model may also
/// change from step to step, as for a robot whose feet leave the ground.
///
/// Every [`Task`] is one, so write a `Task` if your state is a vector and always moves in the same way. If you cannot, implement this
/// one instead, and not both. The solvers take either.
///
/// Implement it for `f64` or for `f32`, or once for each. Rust does not allow one for all [`Real`] numbers at once, because somebody else could still
/// make the same type a `Task`.
///
/// `N` is the size of a step between two states. Everything else is as for a [`Task`].
pub trait AnyTask<S: Real, const N: usize, const M: usize, const C: usize = 0> {
    /// The state, made of plain numbers.
    type State: Space<S, N, With<S> = Self::State>;

    /// The state after a step. `step` counts from 0, which is now.
    fn next<T: Number<S>>(
        &self,
        step: usize,
        state: &<Self::State as Space<S, N>>::With<T>,
        input: &SVector<T, M>,
    ) -> <Self::State as Space<S, N>>::With<T>;

    /// See [`Task::cost`].
    ///
    /// For an orientation, take something smooth that is 0 at the goal, such as how far a few points on the body are from where they should be.
    fn cost<T: Number<S>>(
        &self,
        step: usize,
        state: &<Self::State as Space<S, N>>::With<T>,
        input: &SVector<T, M>,
    ) -> T;

    /// See [`Task::final_cost`].
    fn final_cost<T: Number<S>>(&self, state: &<Self::State as Space<S, N>>::With<T>) -> T;

    /// See [`Task::allowed`].
    fn allowed(&self) -> impl Set<S, M>;

    /// See [`Task::excess`]. `state` comes straight from [`next`](Self::next), so it still has the
    /// [notes](Space::COMPLETE) about that step.
    fn excess<T: Number<S>>(
        &self,
        _step: usize,
        _state: &<Self::State as Space<S, N>>::With<T>,
        _input: &SVector<T, M>,
    ) -> SVector<T, C> {
        SVector::from_element(T::zero())
    }

    /// See [`Task::limit`].
    fn limit(&self, _row: usize) -> Limit {
        Limit::NotAbove
    }
}

impl<S: Real, P: Task<S, N, M, C>, const N: usize, const M: usize, const C: usize>
    AnyTask<S, N, M, C> for P
{
    type State = SVector<S, N>;

    fn next<T: Number<S>>(
        &self,
        _: usize,
        state: &SVector<T, N>,
        input: &SVector<T, M>,
    ) -> SVector<T, N> {
        Task::next(self, state, input)
    }

    fn cost<T: Number<S>>(&self, step: usize, state: &SVector<T, N>, input: &SVector<T, M>) -> T {
        Task::cost(self, step, state, input)
    }

    fn final_cost<T: Number<S>>(&self, state: &SVector<T, N>) -> T {
        Task::final_cost(self, state)
    }

    fn allowed(&self) -> impl Set<S, M> {
        Task::allowed(self)
    }

    fn excess<T: Number<S>>(
        &self,
        step: usize,
        state: &SVector<T, N>,
        input: &SVector<T, M>,
    ) -> SVector<T, C> {
        Task::excess(self, step, state, input)
    }

    fn limit(&self, row: usize) -> Limit {
        Task::limit(self, row)
    }
}

/// What an [`Mpc`] says after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Decision<S, const M: usize> {
    /// What to do now. It is always [allowed](Task::allowed).
    pub input: SVector<S, M>,
    /// How good the plan behind it is.
    pub status: Status,
    /// The most that the plan breaks one of the [other limits](Task::excess). 0 if it keeps them all.
    pub excess: S,
    /// How much it computed, in passes through the plan. See [`Mpc::with_passes`].
    pub passes: u32,
}

/// What an [`Mpc`] remembers: its last plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct MpcState<S, const N: usize, const M: usize, const H: usize, const C: usize> {
    format: Format<1>,
    track: Track<S, N, M, H>,
    /// How much the other limits count.
    limits: Limits<S, C, H>,
    /// How much of a step has passed since the plan last moved on.
    passed: S,
}

/// Plans `H` steps ahead, does the first one, and plans again. (Model predictive control.)
///
/// It knows the limits in advance, so it brakes in time instead of running into them, and it finds
/// moves that no gain could, such as swinging something back first to get it up. For that, it needs a
/// model and much more computing time than an [LQR](crate::feedback::StateFeedback).
///
/// `N` is the size of the state, `M` the number of inputs, `C` that of [other limits](Task::excess),
/// and `K` how many steps the [solver](super::Panoc) learns from.
///
/// ```
/// use skeg::{Controller, Elapsed, nalgebra::{Vector1, Vector2}, real::Real};
/// use skeg::optimize::{Mpc, Number, Status, Task, sets::{Range, Set}};
///
/// /// A cart on a rail, driven by its acceleration. It should go to 0 and stop there.
/// struct Cart;
///
/// impl<S: Real> Task<S, 2, 1> for Cart {
///     fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
///         let dt = T::constant(0.1);
///         Vector2::new(x[0] + x[1] * dt + u[0] * dt * dt * T::constant(0.5), x[1] + u[0] * dt)
///     }
///     fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
///         x[0].squared() + x[1].squared() * T::constant(0.1) + u[0].squared() * T::constant(0.01)
///     }
///     fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
///         (x[0].squared() + x[1].squared()) * T::constant(10.0)
///     }
///     fn allowed(&self) -> impl Set<S, 1> {
///         Range::within(S::one()) // 1 m/s²
///     }
/// }
///
/// // Plan 20 steps of 0.1 s.
/// let mut control = Mpc::<f32, Cart, 2, 1, 20>::new(Cart, 0.1);
/// let mut state = Vector2::new(1.0, 0.0);
/// let mut time = Elapsed::START;
/// for _ in 0..60 {
///     let decision = control.step(&state, time).expect("a valid state");
///     assert!(decision.input[0].abs() <= 1.0);
///     state = Cart.next(&state, &decision.input);
///     time = Elapsed::seconds(0.1);
/// }
/// assert!(state.norm() < 0.01);
/// ```
///
/// # Time
///
/// **Solving takes a while.** [`with_passes`](Self::with_passes) sets how much it may compute. Measure on
/// your chip how long one pass takes.
///
/// [`step`](Controller::step) computes in one go, and nothing else runs meanwhile on the same
/// executor. It is also [`Anytime`], so that others can have a turn in between.
///
/// If something must never be late, let a fast loop follow the [`plan`](Self::plan), and this one make the
/// next plan in the background. Turn on the [feedback](Self::with_feedback) then.
///
/// # What it cannot do
///
/// - **It finds the best plan close to the last one,** not the best of all. A pendulum could be swung up
///   to either side, and it sticks to the one that it started with. If something moved the system far
///   away from the plan, suggest a new one, such as zeros or what a [policy](Self::suggest_from) would do.
/// - **It does not start where all is balanced.** For a pendulum that hangs straight down, left and right
///   are equally good, so no small change helps, and it may stay there for long. [`suggest`](Self::suggest) a push.
/// - **A plan that ran out of time may break the [other limits](Task::excess).** It only keeps those of
///   the inputs for sure. Look at [`Decision::excess`], and do not rely on this for safety.
/// - **It does not know how wrong the model is.** Leave some room at all limits, and use short steps, because
///   it only notices an error at the next one. More computing does not help against that. Try it in a
///   simulation whose parameters are 10 % off.
/// - **Long plans of unstable systems** are hard on the numbers, because a small change at first makes a
///   large one at the end. Plan about as long as the system takes to react, and not much longer. The pendulum in the
///   example of [`Ilqr`](super::ilqr::Ilqr) falls e times as far in 0.3 s. With a bit of noise and the feedback, it stood in 40 of 40 runs
///   with plans of up to 1.5 s, but not in 10 of 40 with plans of 2.5 s.
/// - **One wrong reading can spoil a good plan,** because the next plan starts from the one for the wrong state. The same
///   pendulum stood upright, and one reading said 5 rad/s. With plans of up to 0.75 s, that did little. With plans of 1.5 s, it
///   fell and went around once, even with the feedback. So refuse such a reading, with a filter that has a
///   [gate](crate::kalman::Kalman::with_gate), or like this: compare each state with [where](Task::next) the last one and its input should have led.
///   If it is much further off than noise and pushes explain, do not plan with it. Give the [command](crate::Policy::command) of the
///   last [`plan`](Self::plan) for the expected state, and count the time of both steps next time. Then nothing happened in 40 of 40 runs.
///   Refuse only one in a row, because what the next reading says as well is real.
#[derive(Clone, Copy, Debug)]
pub struct Mpc<
    S,
    P,
    const N: usize,
    const M: usize,
    const H: usize,
    const C: usize = 0,
    const K: usize = 8,
> {
    task: P,
    /// How long a step is, in seconds.
    step: S,
    /// How much errors of the state and of the input count, for the gains.
    weights: Option<(SVector<S, N>, SVector<S, M>)>,
    search: Search<S, M, H, K>,
    memory: MpcState<S, N, M, H, C>,
    run: Option<Run<S, N, H, C>>,
}

/// A plan in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, const N: usize, const H: usize, const C: usize> {
    from: SVector<S, N>,
    phase: Phase<S>,
    /// How much of it is left of the last plan.
    shift: Shift<S>,
    /// The time since the plan that it remembers, in seconds.
    waited: S,
    limits: Limits<S, C, H>,
    is_late: bool,
    passes: u32,
}

/// What it does next.
#[derive(Clone, Copy, Debug)]
enum Phase<S> {
    /// Sees where the last plan leads from here, with its gains.
    Repair,
    /// Looks for a better one.
    Search,
    /// Sees where that leads.
    Trace(Outcome<S>),
    /// Works out how to stay on it.
    Stabilize(Outcome<S>),
}

/// How far the time has moved on in the last plan.
#[derive(Clone, Copy, Debug)]
struct Shift<S> {
    /// Whole steps, to the nearest one. `None` if the plan is over.
    steps: Option<usize>,
    /// What is left of a step, from -0.5 to 0.5.
    rest: S,
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize, const K: usize>
    Mpc<S, P, N, M, H, C, K>
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    /// `seconds` is the time that one step of the task takes. Give it states at about that rate.
    ///
    /// # Panics
    ///
    /// If `seconds` is not above 0.
    pub fn new(task: P, seconds: S) -> Self {
        Self::check(seconds).unwrap_or_else(|error| panic!("{error}"));
        Self::build(task, seconds)
    }

    /// The same as [`new`](Self::new), for a time that arrives while the program runs.
    ///
    /// # Errors
    ///
    /// [`Invalid::Time`] if `seconds` is not finite and above 0.
    pub fn try_new(task: P, seconds: S) -> Result<Self, Invalid> {
        Self::check(seconds)?;
        Ok(Self::build(task, seconds))
    }

    fn check(seconds: S) -> Result<(), Invalid> {
        let is_fine = seconds > S::zero() && FloatCore::is_finite(seconds);
        is_fine.then_some(()).ok_or(Invalid::Time)
    }

    fn build(task: P, seconds: S) -> Self {
        let search = Search::new();
        Self {
            task,
            step: seconds,
            weights: None,
            memory: MpcState {
                format: Format,
                track: Track::blank(),
                limits: Limits::new(search.weight),
                passed: S::zero(),
            },
            search,
            run: None,
        }
    }

    /// How much it may compute for one plan, in passes: simulations of the model from the start of the plan to
    /// its end. A gradient counts as three. It is 500 unless you change it.
    ///
    /// It needs up to 8 more to begin and to finish.
    #[must_use]
    pub const fn with_passes(mut self, most: u32) -> Self {
        self.search.passes = most;
        self
    }

    /// Works out how to stay on the plan if something pushes the system away from it.
    ///
    /// The weights say how bad it is to be off by 1, for each number of the state and of the input. As for
    /// an [LQR](crate::design::lqr), only their ratios count, and those of the input must be above 0. The
    /// weights of your cost are a good start.
    ///
    /// **Use this for anything that falls over by itself.** It makes two things better. A [`Plan`] can
    /// hold its course until the next one is ready. And the next one starts from the corrected plan.
    /// Without that, a small error at the start makes the old plan useless at its end, and then the solver
    /// can jump to a very different one.
    #[must_use]
    pub const fn with_feedback(mut self, state: SVector<S, N>, input: SVector<S, M>) -> Self {
        self.weights = Some((state, input));
        self
    }

    /// When a plan is good enough: if no input could lower the cost by more than about `tolerance` for
    /// each unit that it changes. It is 0.01 unless you change it.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.search.set_tolerance(tolerance);
        self
    }

    /// About the [other limits](Task::excess): by how much they may be broken, and how strict it is about
    /// them at first. It gets stricter by itself if that does not do.
    ///
    /// They are 0.01 and 1000 unless you change them. That is good if the cost of a plan is about 10 to
    /// 100. Change `weight` along with the cost. If it is too small, a plan that ran
    /// [out of time](Status::OutOfTime) breaks the limits. If it is far too large, the solver gets slow,
    /// and `f32` is not precise enough.
    #[must_use]
    pub fn with_limits(mut self, excess: S, weight: S) -> Self {
        self.search.excess = excess;
        self.search.weight = weight;
        self.memory.limits = Limits::new(weight);
        self
    }

    /// The task.
    pub const fn task(&self) -> &P {
        &self.task
    }

    /// The task, to change a target or a parameter from the next step on.
    pub const fn task_mut(&mut self) -> &mut P {
        &mut self.task
    }

    /// The planned inputs, one column for each step.
    pub const fn inputs(&self) -> &SMatrix<S, M, H> {
        &self.memory.track.inputs
    }

    /// Where the plan leads from a state: the state after each step.
    pub fn states(&self, from: &P::State) -> [P::State; H] {
        let mut state = *from;
        core::array::from_fn(|k| {
            state = self
                .task
                .next(k, &state, &self.memory.track.inputs.column(k).into_owned());
            state
        })
    }

    /// Starts to plan with these inputs instead of zeros. If there are several good ways to do
    /// something, this decides which one it finds.
    ///
    /// The first input is for the state that comes next. Give that one a time of 0. Otherwise the plan is moved on by
    /// its time first, and for something that falls over, inputs without their first one are of no use.
    pub fn suggest(&mut self, inputs: SMatrix<S, M, H>) {
        self.memory.track = Track {
            inputs,
            ..Track::blank()
        };
    }

    /// Starts to plan with what a [`Policy`] would do from a state, such as an [LQR](crate::design::lqr) that holds the target, or the
    /// last [`Plan`] of another solver. The policy may ask for more than is allowed. Then the plan does what comes closest.
    ///
    /// A first plan of zeros can lead far away for something that falls over, and the solver then looks for the best way from
    /// there. A pendulum that a motor could have pushed straight back from 0.3 rad fell and came up on the other side, with plans of
    /// 1.5 s. With an LQR as the start, it came straight back.
    ///
    /// Do this before the first step, or after something threw the system off. Then give the same state to the next step, with a time of 0, as for
    /// [`suggest`](Self::suggest).
    ///
    /// `false` if the policy has no answer on the way, such as a plan that is too short. Then nothing changes.
    #[must_use = "it tells whether the policy had an answer"]
    pub fn suggest_from<L>(&mut self, state: &P::State, policy: &L) -> bool
    where
        L: Policy<Scalar = S, State = P::State, Command = SVector<S, M>>,
    {
        let next = |k: usize, x: &P::State, u: &SVector<S, M>| self.task.next(k, x, u);
        let inputs = inputs_of(policy, state, self.step, &self.task.allowed(), next);
        let Some(inputs) = inputs else {
            return false;
        };
        self.suggest(inputs);
        true
    }

    /// The last plan, for a loop that is faster than this. See [`Plan`].
    ///
    /// It starts when the state was measured that it is made for, and not when it is ready.
    pub fn plan(&self) -> Plan<S, P, N, M, H, C>
    where
        P: Clone,
    {
        Plan {
            task: self.task.clone(),
            step: self.step,
            track: self.memory.track,
        }
    }

    fn shift(&self, seconds: S) -> Shift<S> {
        let half = real::<S>(0.5);
        let mut rest = self.memory.passed + seconds / self.step;
        if rest >= real::<S>(H as f64) {
            return Shift {
                steps: None,
                rest: S::zero(),
            };
        }
        let mut steps = 0;
        while rest >= half {
            rest -= S::one();
            steps += 1;
        }
        Shift {
            steps: Some(steps),
            rest,
        }
    }

    /// The rest of the last plan, corrected for where it really is. The last input stays for new steps.
    fn repaired(&self, from: &SVector<S, N>, shift: Shift<S>) -> SMatrix<S, M, H> {
        let mut inputs = SMatrix::zeros();
        let Some(steps) = shift.steps else {
            return inputs;
        };
        let (track, allowed) = (&self.memory.track, self.task.allowed());
        let mut state = P::State::at(from);
        for k in 0..H {
            let mut input = track
                .command(&state, k + steps, shift.rest)
                .unwrap_or_else(|| track.inputs.column(H - 1).into_owned());
            allowed.project(&mut input);
            inputs.set_column(k, &input);
            state = self.task.next(k, &state, &input);
        }
        inputs
    }

    fn search(&mut self, run: &mut Run<S, N, H, C>, inputs: SMatrix<S, M, H>) {
        let problem = Shooting::new(&self.task, &run.from);
        self.search.begin(&problem, &mut run.limits, inputs);
        if run.is_late {
            self.search.wrap_up();
        }
        run.phase = Phase::Search;
    }

    /// Does what comes next. `Break` if that was the last thing.
    fn go_on(&mut self, run: &mut Run<S, N, H, C>) -> ControlFlow<Option<Decision<S, M>>> {
        match run.phase {
            Phase::Repair => {
                run.passes += 1;
                let inputs = self.repaired(&run.from, run.shift);
                self.search(run, inputs);
            }
            Phase::Search => {
                let problem = Shooting::new(&self.task, &run.from);
                match self.search.advance(&problem, &mut run.limits) {
                    Poll::Pending => {}
                    Poll::Ready(Ok(outcome)) => run.phase = Phase::Trace(outcome),
                    // The old plan leads nowhere from here. Try without one.
                    Poll::Ready(Err(start)) if run.shift.steps.is_some() => {
                        run.passes += start.passes;
                        run.shift.steps = None;
                        run.limits = Limits::new(self.search.weight);
                        self.search(run, SMatrix::zeros());
                    }
                    Poll::Ready(Err(_)) => return ControlFlow::Break(None),
                }
            }
            Phase::Trace(outcome) => {
                run.passes += 1;
                let track = Track::new(&self.task, &run.from, *self.search.best());
                // If time ran out before the first cost, nobody has checked it yet.
                if !(all_finite(&track.states) && all_finite(&track.end)) {
                    return ControlFlow::Break(None);
                }
                self.memory = MpcState {
                    format: Format,
                    track,
                    limits: run.limits,
                    passed: run.shift.rest,
                };
                run.waited = S::zero();
                if self.weights.is_none() {
                    return ControlFlow::Break(Some(self.decision(run, outcome)));
                }
                run.phase = Phase::Stabilize(outcome);
            }
            Phase::Stabilize(outcome) => {
                run.passes += 2;
                if let Some(weights) = &self.weights {
                    self.memory.track.stabilize(&self.task, weights);
                }
                return ControlFlow::Break(Some(self.decision(run, outcome)));
            }
        }
        ControlFlow::Continue(())
    }

    fn decision(&self, run: &Run<S, N, H, C>, outcome: Outcome<S>) -> Decision<S, M> {
        Decision {
            input: self.memory.track.inputs.column(0).into_owned(),
            status: outcome.status,
            excess: outcome.excess,
            passes: run.passes + outcome.passes,
        }
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize, const K: usize>
    Controller for Mpc<S, P, N, M, H, C, K>
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    type Scalar = S;
    type Input = P::State;
    type Output = Decision<S, M>;
    type State = MpcState<S, N, M, H, C>;

    /// `None` also if the model gives NaN or infinity for the state.
    fn step(&mut self, state: &P::State, time: Elapsed<S>) -> Option<Decision<S, M>> {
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

/// Each portion is at most one gradient, or the gains of the plan, which take about as long.
impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize, const K: usize> Anytime
    for Mpc<S, P, N, M, H, C, K>
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    fn begin(&mut self, state: &P::State, time: Elapsed<S>) -> bool {
        let from = state.coordinates();
        if !(all_finite(&from) && time.is_valid()) {
            self.run = None;
            return false;
        }
        // The time of a plan that was not finished counts as well.
        let waited = self.run.map_or_else(S::zero, |run| run.waited) + time.since_last;
        let shift = self.shift(waited);
        let mut limits = self.memory.limits;
        match shift.steps {
            Some(steps) => (0..steps).for_each(|_| limits.move_on()),
            None => limits = Limits::new(self.search.weight),
        }
        self.run = Some(Run {
            from,
            phase: Phase::Repair,
            shift,
            waited,
            limits,
            is_late: false,
            passes: 0,
        });
        true
    }

    fn advance(&mut self) -> Poll<Option<Decision<S, M>>> {
        let Some(mut run) = self.run.take() else {
            return Poll::Ready(None);
        };
        match self.go_on(&mut run) {
            ControlFlow::Break(decision) => Poll::Ready(decision),
            ControlFlow::Continue(()) => {
                self.run = Some(run);
                Poll::Pending
            }
        }
    }

    fn wrap_up(&mut self) {
        if let Some(run) = &mut self.run {
            run.is_late = true;
            self.search.wrap_up();
        }
    }
}

/// The cost of a plan as a function of its inputs only: it simulates where they lead. (This is known
/// as single shooting.)
///
/// An [`Mpc`] does all this by itself. Use it to solve a [`Task`] with a [`Panoc`](super::Panoc) of your own, or to
/// compare with another solver. It does not count the [other limits](Task::excess) then.
#[derive(Clone, Copy, Debug)]
pub struct Shooting<'a, S, P, const N: usize, const H: usize, const C: usize = 0> {
    task: &'a P,
    from: &'a SVector<S, N>,
}

impl<'a, S: Real, P, const N: usize, const H: usize, const C: usize> Shooting<'a, S, P, N, H, C> {
    /// Plans that start in the state `from`. If that is not a vector, give its [coordinates](Space::coordinates).
    pub const fn new(task: &'a P, from: &'a SVector<S, N>) -> Self {
        Self { task, from }
    }

    /// Goes through the plan. Calls `f` with each step, the state before it, and its input. Returns the
    /// cost and the last state.
    fn simulate<const M: usize>(
        &self,
        inputs: &SMatrix<S, M, H>,
        limits: Option<&Limits<S, C, H>>,
        mut f: impl FnMut(usize, &P::State),
    ) -> (S, P::State)
    where
        P: AnyTask<S, N, M, C>,
    {
        let mut state = P::State::at(self.from);
        let mut cost = S::zero();
        for k in 0..H {
            f(k, &state);
            let input = inputs.column(k).into_owned();
            cost += self.task.cost(k, &state, &input);
            state = self.task.next(k, &state, &input);
            if let Some(limits) = limits.filter(|_| C > 0) {
                let excess = self.task.excess(k, &state, &input);
                cost += limits.cost(k, &excess, |row| self.task.limit(row));
            }
        }
        (cost, state)
    }

    /// How the cost from step `k` on changes with the state before it, and with its input. `later` says how it
    /// changes with the state `after` the step.
    fn slopes<const M: usize>(
        &self,
        k: usize,
        [state, after]: [&P::State; 2],
        input: &SVector<S, M>,
        later: &SVector<S, N>,
        limits: Option<&Limits<S, C, H>>,
    ) -> (SVector<S, N>, SVector<S, M>)
    where
        P: AnyTask<S, N, M, C>,
    {
        let state = state.moved(&Curved::states(&SVector::zeros()));
        let input = Curved::inputs(input);
        let cost: Sloped<S, N, M> = self.task.cost(k, &state, &input);
        let next = self.task.next(k, &state, &input);
        let after = weighted(&after.step_to(&next), later);
        let (mut x, mut u) = (cost.x + after.0, cost.u + after.1);
        if let Some(limits) = limits.filter(|_| C > 0) {
            let excess = self.task.excess(k, &next, &input);
            let values = excess.map(|over| over.value);
            let pushes = limits.pushes(k, &values, |row| self.task.limit(row));
            let more = weighted(&excess, &pushes);
            x += more.0;
            u += more.1;
        }
        (x, u)
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Limited<S, M, H, C>
    for Shooting<'_, S, P, N, H, C>
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    fn cost(&self, inputs: &SMatrix<S, M, H>, limits: Option<&Limits<S, C, H>>) -> S {
        let (cost, state) = self.simulate(inputs, limits, |_, _| {});
        cost + self.task.final_cost(&state)
    }

    fn gradient(
        &self,
        inputs: &SMatrix<S, M, H>,
        limits: Option<&Limits<S, C, H>>,
    ) -> (S, SMatrix<S, M, H>) {
        // Forward, to know all states.
        let mut before = [P::State::origin(); H];
        let (cost, state) = self.simulate(inputs, limits, |k, state| before[k] = *state);
        let end = self
            .task
            .final_cost::<Slope<S, N>>(&state.moved(&varying(&SVector::zeros())));

        // Backward, to know what each state does to the rest of the cost. (This is known as the adjoint
        // method.)
        let mut later = SVector::from(end.slopes);
        let mut gradient = SMatrix::<S, M, H>::zeros();
        let mut after = state;
        for (k, before) in before.iter().enumerate().rev() {
            let input = inputs.column(k).into_owned();
            let slopes = self.slopes(k, [before, &after], &input, &later, limits);
            (later, after) = (slopes.0, *before);
            gradient.set_column(k, &slopes.1);
        }
        (cost + end.value, gradient)
    }

    fn project(&self, inputs: &mut SMatrix<S, M, H>) {
        let allowed = self.task.allowed();
        for mut column in inputs.column_iter_mut() {
            let mut input = column.clone_owned();
            allowed.project(&mut input);
            column.copy_from(&input);
        }
    }

    fn each_excess(&self, inputs: &SMatrix<S, M, H>, mut f: impl FnMut(usize, &SVector<S, C>)) {
        if C == 0 {
            return;
        }
        let mut state = P::State::at(self.from);
        for k in 0..H {
            let input = inputs.column(k).into_owned();
            state = self.task.next(k, &state, &input);
            f(k, &self.task.excess(k, &state, &input));
        }
    }

    fn limit(&self, row: usize) -> Limit {
        self.task.limit(row)
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Objective<S, M, H>
    for Shooting<'_, S, P, N, H, C>
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    fn cost(&self, inputs: &SMatrix<S, M, H>) -> S {
        Limited::cost(self, inputs, None)
    }

    fn gradient(&self, inputs: &SMatrix<S, M, H>) -> (S, SMatrix<S, M, H>) {
        Limited::gradient(self, inputs, None)
    }

    fn project(&self, inputs: &mut SMatrix<S, M, H>) {
        Limited::project(self, inputs);
    }
}
