//! Plans ahead with a model by solving an LQR around the last plan, again and again. (Iterative LQR, or
//! iLQR, and differential dynamic programming, or DDP.)
//!
//! [`Ilqr`] does the same job as [`Mpc`](super::Mpc), for the same [`Task`](super::Task). It needs fewer rounds because
//! it knows how the cost bends, and not only how it slopes. And the feedback that keeps the system on the
//! plan comes for free.
//!
//! # Which one to take
//!
//! - Take an [`Ilqr`] if the plan has many steps and there are few inputs, if the system falls over by
//!   itself, or if there is only time for one round in each step.
//! - Take an [`Mpc`](super::Mpc) if there are many inputs, since its work grows more slowly with their number
//!   and with that of the states. Its memory does as well.

use core::{ops::ControlFlow, task::Poll};

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    AnyTask, Decision, Limit, Plan, Status,
    curved::{Bends, Curved, Order, Sloped, slopes},
    limits::{length, push_back, raise},
    plan::{Track, inputs_of},
    sets::Set,
};
use crate::{
    Anytime, Controller, Elapsed, Policy,
    format::Format,
    manifold::{Manifold, Space},
    real::{Real, all_finite, real, symmetric},
};

/// How long it takes to go back through the plan, in passes: about as long as 3 simulations of it. (Measured
/// with a pendulum on a cart.) It does that in so many portions.
const SWEEP: u32 = 3;

/// The same, if the bends of the model count as well.
const SWEEP_WITH_BENDS: u32 = 12;

/// How often it makes the change smaller before it gives up on a direction.
const TRIALS: u32 = 8;

/// The same, if there is only time for one round.
const FEW_TRIALS: u32 = 3;

/// After so many times of making the limits stricter, there is probably no way to keep them.
const ROUNDS: u32 = 15;

/// What an [`Ilqr`] remembers: its last plan, and how careful it has to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct IlqrState<S, const N: usize, const M: usize, const H: usize, const C: usize> {
    format: Format<1>,
    track: Track<S, N, M, H>,
    prices: Prices<S, C, H>,
    /// How much of a step has passed since the plan last moved on.
    passed: S,
    caution: Caution<S>,
}

/// Plans `H` steps ahead, does the first one, and plans again. It improves the plan with an LQR.
/// (Iterative LQR.)
///
/// Each round has two halves. The first goes back through the plan, from its end to now. At each step, it
/// works out which change of the input would be best, and how the input should react if the state is not
/// the planned one. The second half goes forward with the model, does both, and keeps the new plan if its
/// cost is really lower. If not, it tries a smaller change.
///
/// `N` is the size of the state, `M` the number of inputs, and `C` that of [other limits](super::Task::excess).
///
/// ```
/// use skeg::{Controller, Elapsed, Policy, nalgebra::{Vector1, Vector2}, real::Real};
/// use skeg::optimize::{Number, Task, ilqr::Ilqr, sets::{Range, Set}};
///
/// /// A pendulum with a weak motor. It should stand on its head, which is at 0 rad.
/// #[derive(Clone, Copy)]
/// struct Pendulum;
///
/// impl<S: Real> Task<S, 2, 1> for Pendulum {
///     fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
///         let c = T::constant;
///         let speed = x[1] + (x[0].sin() * c(9.81) + u[0]) * c(0.05);
///         Vector2::new(x[0] + speed * c(0.05), speed)
///     }
///     fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
///         T::one() - x[0].cos() + (x[1].squared() + u[0].squared()) * T::constant(0.01)
///     }
///     fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
///         (T::one() - x[0].cos()) * T::constant(50.0) + x[1].squared() * T::constant(5.0)
///     }
///     fn allowed(&self) -> impl Set<S, 1> {
///         Range::within(skeg::real::real(5.0)) // About half of what could hold it at 90°.
///     }
/// }
///
/// // Plan 50 steps of 0.05 s, and compute only a little in each.
/// let mut control = Ilqr::<f32, _, 2, 1, 50>::new(Pendulum, 0.05).in_real_time();
/// // It hangs down, and somebody touched it.
/// let mut state = Vector2::new(3.0, 0.0);
/// for _ in 0..200 {
///     let decision = control.step(&state, Elapsed::seconds(0.05)).expect("a valid state");
///     assert!(decision.input[0].abs() <= 5.0);
///     state = Pendulum.next(&state, &decision.input);
/// }
/// assert!(state[0].cos() > 0.999 && state[1].abs() < 0.01);
///
/// // The plan knows what to do if the pendulum is not quite where it should be.
/// let command = control.plan().command(&(state + Vector2::new(0.01, 0.0)), 0.0);
/// assert!(command.expect("a valid state")[0] < 0.0);
/// ```
///
/// # In real time
///
/// Turn on [`in_real_time`](Self::in_real_time) if a new state comes faster than a plan can be finished.
/// Then each step does a single round. That is enough in most cases, because the problem hardly changes
/// from one step to the next: while the system moves on, the solver catches up. (This is known as the
/// real-time iteration scheme.)
///
/// The answer to a new state need not wait for that round. The last [plan](Self::plan) answers at once with
/// its [feedback](crate::Policy::command). So send that to the motor first, and do the round afterwards, to
/// prepare for the next state.
///
/// It is [`Anytime`]. A portion is either one simulation of the plan, or a third of the way back, which takes
/// about as long. Measure both on your chip.
///
/// # What it computes
///
/// - **How the model bends does not count,** unless you turn on [`with_bends`](Self::with_bends). The cost
///   always counts with its exact second derivatives. Each round is much cheaper that way, and it takes
///   only a few more of them.
/// - **Limits of the inputs** count while it goes back. An input that is at its limit does not take part in
///   the feedback, and the other inputs know that. (For a [`Range`](super::sets::Range), this is
///   box-constrained DDP.) All that it needs to know about a set is the nearest point in it, so
///   it can do the same with any other set that has no holes. For one with holes, such as
///   [`Choice`](super::sets::Choice), the feedback is 0, and it can get stuck early.
/// - **[Other limits](super::Task::excess)** get a price, which rises from round to round until they are kept.
///   (This is known as an augmented Lagrangian.)
/// - **Where the cost bends the wrong way,** so that the LQR has no answer, it adds just enough cost for
///   changes of the input. It also does that after a round without success. (This is known as
///   regularization.)
///
/// # What it cannot do
///
/// - **It finds the best plan close to the last one,** not the best of all, and it does not start where
///   all is balanced. See [`Mpc`](super::Mpc#what-it-cannot-do) for what that means. If something moved
///   the system far away from the plan, suggest a new one, such as what a [policy](Self::suggest_from) would do.
/// - **One wrong reading can spoil a good plan,** if the system falls over by itself and the plan is long. See there as well, also for how to
///   refuse it.
/// - **A plan that ran out of time may break the [other limits](super::Task::excess).** With a single round per
///   step, this is common at first. Look at [`Decision::excess`], and do not rely on this for safety.
/// - **A plan at a limit has no feedback there.** While an input is at its limit, its gain is 0, even if
///   the state is off to the side on which less input would do.
/// - **The feedback belongs to the last round.** It was worked out for the plan before its last change.
///   Once nothing changes any more, that is the same.
/// - **It needs a cost for each input.** Without one, the LQR divides by almost 0.
#[doc(alias = "ddp")]
#[doc(alias = "slq")]
#[derive(Clone, Copy, Debug)]
pub struct Ilqr<S, P, const N: usize, const M: usize, const H: usize, const C: usize = 0> {
    task: P,
    /// How long a step is, in seconds.
    step: S,
    settings: Settings<S>,
    memory: IlqrState<S, N, M, H, C>,
    work: Work<S, N, M, H, C>,
    run: Option<Run<S, N>>,
}

#[derive(Clone, Copy, Debug)]
struct Settings<S> {
    /// The most rounds for each plan.
    iterations: u32,
    /// How often a round may try with a smaller change.
    trials: u32,
    tolerance: S,
    /// By how much a limit may be broken.
    excess: S,
    /// How strict it is about limits at first.
    weight: S,
    /// Whether the second derivatives of the model count.
    has_bends: bool,
}

/// Inputs, and where they lead.
#[derive(Clone, Copy, Debug)]
struct Path<S, const N: usize, const M: usize, const H: usize> {
    inputs: SMatrix<S, M, H>,
    /// The state before each step, and the one after the last, as [coordinates](Space::coordinates).
    states: SMatrix<S, N, H>,
    end: SVector<S, N>,
}

impl<S: Real, const N: usize, const M: usize, const H: usize> Path<S, N, M, H> {
    /// The state after step `k`, as coordinates.
    fn after(&self, k: usize) -> SVector<S, N> {
        if k + 1 < H {
            self.states.column(k + 1).into_owned()
        } else {
            self.end
        }
    }
}

/// What it needs only while it computes.
#[derive(Clone, Copy, Debug)]
struct Work<S, const N: usize, const M: usize, const H: usize, const C: usize> {
    /// The best plan so far.
    path: Path<S, N, M, H>,
    /// The feedback for it.
    gains: SVector<SMatrix<S, M, N>, H>,
    /// Another plan that may be better.
    trial: Path<S, N, M, H>,
    /// How to get to a better plan: how much to change each input, and the feedback for that.
    changes: SMatrix<S, M, H>,
    next_gains: SVector<SMatrix<S, M, N>, H>,
    prices: Prices<S, C, H>,
}

/// A plan in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, const N: usize> {
    from: SVector<S, N>,
    phase: Phase<S, N>,
    /// Whole steps since the last plan, to the nearest one. `None` if that plan is over.
    steps: Option<usize>,
    /// What is left of a step, from -0.5 to 0.5.
    rest: S,
    /// The time since the plan that it remembers, in seconds.
    waited: S,
    caution: Caution<S>,
    /// The cost of the best plan so far, with the prices of the limits.
    cost: S,
    iterations: u32,
    passes: u32,
    /// How often it got stricter about the limits.
    rounds: u32,
    /// The most that a limit was broken before it last got stricter.
    worst: S,
    /// Whether the last round found a better plan, or saw that there is none.
    is_useful: bool,
    is_late: bool,
}

/// What it does next.
#[derive(Clone, Copy, Debug)]
enum Phase<S, const N: usize> {
    /// Sees where the last plan leads from here, with its gains.
    Repair,
    /// Goes back through the plan, to see what would be better.
    Sweep(Sweep<S, N>),
    /// Goes forward, to see whether it really is.
    Try {
        /// How much of the change it does, from 0 to 1.
        part: S,
        /// How fast the cost falls at first, if it does more and more of it. Below 0.
        slope: S,
        trials: u32,
    },
    /// Looks at the limits, and ends.
    Settle(End),
}

/// Why there are no more rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    /// Nothing gets better any more.
    Done,
    /// Nothing gets better, although it should.
    Stuck,
    OutOfTime,
}

/// How far it got on the way back.
#[derive(Clone, Copy, Debug)]
struct Sweep<S, const N: usize> {
    /// The steps before this one are still to come.
    before: usize,
    later: Later<S, N>,
    /// How fast the cost falls at first if it does the changes so far. Not above 0.
    slope: S,
    /// By how much the cost could still fall for each unit that an input changes.
    remaining: S,
}

/// How the cost of everything after a step changes with the state after it.
#[derive(Clone, Copy, Debug)]
struct Later<S, const N: usize> {
    slope: SVector<S, N>,
    bend: SMatrix<S, N, N>,
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Ilqr<S, P, N, M, H, C>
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
        assert!(
            seconds > S::zero() && FloatCore::is_finite(seconds),
            "a step must take some time"
        );
        let settings = Settings {
            iterations: 50,
            trials: TRIALS,
            tolerance: real(1e-2),
            excess: real(1e-2),
            weight: real(1e3),
            has_bends: false,
        };
        let path = Path {
            inputs: SMatrix::zeros(),
            states: SMatrix::zeros(),
            end: SVector::zeros(),
        };
        let gains = SVector::repeat(SMatrix::zeros());
        let prices = Prices::new(settings.weight);
        Self {
            task,
            step: seconds,
            settings,
            memory: IlqrState {
                format: Format,
                track: Track::blank(),
                prices,
                passed: S::zero(),
                caution: Caution::new(),
            },
            work: Work {
                path,
                gains,
                trial: path,
                changes: SMatrix::zeros(),
                next_gains: gains,
                prices,
            },
            run: None,
        }
    }

    /// Does one round for each state, with at most three tries. (Real-time iteration.)
    ///
    /// The time that it takes is then limited and nearly always the same: 7 [passes](Decision::passes) at
    /// most, and usually 5. The plan gets better from step to step instead.
    #[must_use]
    pub const fn in_real_time(mut self) -> Self {
        self.settings.iterations = 1;
        self.settings.trials = FEW_TRIALS;
        self
    }

    /// The most rounds for each plan. It is 50 unless you change it. It stops earlier if the plan is good.
    ///
    /// A round takes 4 [passes](Decision::passes), and one more for each time that it has to try with a
    /// smaller change, which are 7 at most. A pass is about as long as one simulation of the plan. With 0
    /// rounds, it only follows the last plan.
    #[must_use]
    pub const fn with_iterations(mut self, most: u32) -> Self {
        self.settings.iterations = most;
        self
    }

    /// The same, for a planner that works already. Some moments need more thought than others.
    pub const fn set_iterations(&mut self, most: u32) {
        self.settings.iterations = most;
    }

    /// Also uses how the model bends: its second derivatives. (That makes it DDP instead of iLQR.)
    ///
    /// The feedback is then exactly how the best input changes with the state, and it needs fewer rounds to
    /// get from a good plan to the best one. The bends count as much as whatever comes later costs, so they
    /// matter if even the best plan costs a lot. There are plans that are only the best because of them.
    /// Without this, the solver then goes on for hundreds of rounds and never settles.
    ///
    /// But going back through the plan takes about four times as long, and far from the best plan this does
    /// not help. So it is rarely worth it on a chip.
    #[must_use]
    pub const fn with_bends(mut self) -> Self {
        self.settings.has_bends = true;
        self
    }

    /// When a plan is good enough: if no input could lower the cost by more than about `tolerance` for
    /// each unit that it changes. It is 0.01 unless you change it.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.settings.tolerance = tolerance;
        self
    }

    /// About the [other limits](super::Task::excess): by how much they may be broken, and how strict it is about
    /// them at first. It gets stricter by itself if that does not do.
    ///
    /// They are 0.01 and 1000 unless you change them. That is good if the cost of a plan is about 10 to
    /// 100. Change `weight` along with the cost. [In real time](Self::in_real_time), three times as much is
    /// often better, because the plan moves on before the solver has learned how hard to push back.
    #[must_use]
    pub fn with_limits(mut self, excess: S, weight: S) -> Self {
        self.settings.excess = excess;
        self.settings.weight = weight;
        self.memory.prices = Prices::new(weight);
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
        self.memory.caution = Caution::new();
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

    /// The last plan with its feedback, for a loop that is faster than this. See [`Plan`].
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

    /// The rest of the last plan, corrected for where it really is. The last input stays for new steps.
    fn repair(&mut self, run: &mut Run<S, N>) {
        let track = &self.memory.track;
        let from = run.steps;
        for k in 0..H {
            self.work.gains[k] = match from {
                Some(steps) => track.gains[(k + steps).min(H - 1)],
                None => SMatrix::zeros(),
            };
        }
        run.cost = roll(
            &self.task,
            &self.work.prices,
            &run.from,
            &mut self.work.path,
            |k, state| {
                from.map_or_else(SVector::zeros, |steps| {
                    track
                        .command(state, k + steps, run.rest)
                        .unwrap_or_else(|| track.inputs.column(H - 1).into_owned())
                })
            },
        );
    }

    /// Starts to go back through the plan, or ends if there is no time for that.
    fn next_round(&self, run: &mut Run<S, N>) {
        run.phase = if run.is_late || run.iterations >= self.settings.iterations {
            Phase::Settle(End::OutOfTime)
        } else {
            run.iterations += 1;
            let end = self.task.final_cost::<Curved<S, N, 0, Bends<S, N, 0>>>(
                &P::State::at(&self.work.path.end).moved(&Curved::states(&SVector::zeros())),
            );
            Phase::Sweep(Sweep {
                before: H,
                later: Later {
                    slope: end.x,
                    bend: end.bends.xx(),
                },
                slope: S::zero(),
                remaining: S::zero(),
            })
        };
    }

    /// Goes back by some steps.
    fn sweep(&mut self, sweep: &mut Sweep<S, N>, caution: S) {
        let portions = if self.settings.has_bends {
            SWEEP_WITH_BENDS
        } else {
            SWEEP
        };
        let first = sweep.before.saturating_sub(H.div_ceil(portions as usize));
        let allowed = self.task.allowed();
        for k in (first..sweep.before).rev() {
            let around = self.around(k, &sweep.later);
            let input = self.work.path.inputs.column(k).into_owned();
            let best = around.best(&allowed, &input, caution);
            sweep.later = around.with(&best);
            sweep.slope += around.u.dot(&best.change);
            sweep.remaining = FloatCore::max(sweep.remaining, best.remaining);
            // `max` ignores NaN.
            if !(all_finite(&best.change) && all_finite(&best.gain)) {
                sweep.remaining = <S as FloatCore>::infinity();
            }
            self.work.changes.set_column(k, &best.change);
            self.work.next_gains[k] = best.gain;
        }
        sweep.before = first;
    }

    /// How the cost from step `k` on changes with the state before it and with its input.
    fn around(&self, k: usize, later: &Later<S, N>) -> Around<S, N, M> {
        let path = &self.work.path;
        let state = P::State::at(&path.states.column(k).into_owned());
        let after = P::State::at(&path.after(k));
        let input = path.inputs.column(k).into_owned();
        let origin = SVector::zeros();
        let (curved_x, curved_u) = (
            state.moved(&Curved::states(&origin)),
            Curved::inputs(&input),
        );
        let cost: Curved<S, N, M, Bends<S, N, M>> = self.task.cost(k, &curved_x, &curved_u);
        let uu = cost.bends.uu();
        let mut around = Around {
            x: cost.x,
            u: cost.u,
            xx: cost.bends.xx(),
            ux: *cost.bends.ux(),
            uu,
            size: size(&uu),
        };

        let (a, b): (SMatrix<S, N, N>, SMatrix<S, N, M>);
        if self.settings.has_bends {
            let next = self.task.next(k, &curved_x, &curved_u);
            let step: SVector<Curved<S, N, M, Bends<S, N, M>>, N> = after.step_to(&next);
            a = SMatrix::from_fn(|i, j| step[i].x[j]);
            b = SMatrix::from_fn(|i, j| step[i].u[j]);
            for (step, slope) in step.iter().zip(later.slope.iter()) {
                around.add_bends(&step.bends, *slope);
            }
            if C > 0 {
                let excess: SVector<Curved<S, N, M, Bends<S, N, M>>, C> =
                    self.task.excess(k, &next, &curved_u);
                let pushes = self.push(k, &excess, &mut around);
                for (excess, push) in excess.iter().zip(pushes.iter()) {
                    around.add_bends(&excess.bends, *push);
                }
            }
        } else {
            let input = Curved::inputs(&input);
            let next = self
                .task
                .next(k, &state.moved(&Curved::states(&origin)), &input);
            (_, a, b) = slopes(&after.step_to(&next));
            if C > 0 {
                let excess: SVector<Sloped<S, N, M>, C> = self.task.excess(k, &next, &input);
                self.push(k, &excess, &mut around);
            }
        }
        let (a_t, b_t) = (a.transpose(), b.transpose());
        around.x += a_t * later.slope;
        around.u += b_t * later.slope;
        around.xx += a_t * later.bend * a;
        let push = b_t * later.bend;
        around.ux += push * a;
        around.uu += push * b;
        around.size += size(&(b_t.abs() * later.bend.abs() * b.abs()));
        around.uu = symmetric(around.uu);
        around
    }

    /// Adds what the limits after step `k` cost, but not how they bend themselves. Returns how hard each limit pushes back.
    fn push<B: Order<S, N, M>>(
        &self,
        k: usize,
        excess: &SVector<Curved<S, N, M, B>, C>,
        around: &mut Around<S, N, M>,
    ) -> SVector<S, C> {
        let prices = &self.work.prices;
        let limit = |row| self.task.limit(row);
        let wish = excess.map(|excess| excess.value) * prices.weight + prices.prices.column(k);
        let pushes = push_back(&wish, limit);
        for (excess, push) in excess.iter().zip(pushes.iter()) {
            around.x += excess.x * *push;
            around.u += excess.u * *push;
        }
        // How the push changes: `share` times the change along these slopes.
        let mut add = |x: &SVector<S, N>, u: &SVector<S, M>, share: S| {
            let (strong_x, strong_u) = (x * (prices.weight * share), u * (prices.weight * share));
            around.xx += strong_x * x.transpose();
            around.ux += strong_u * x.transpose();
            let uu = strong_u * u.transpose();
            around.uu += uu;
            around.size += size(&uu);
        };
        let mut first = 0;
        for row in 0..C {
            match limit(row) {
                Limit::NotAbove if pushes[row] <= S::zero() => {}
                Limit::NotAbove | Limit::Zero => add(&excess[row].x, &excess[row].u, S::one()),
                Limit::Side => continue,
                Limit::Axis => {
                    let (side, up) = (length(&wish, first, row), wish[row]);
                    if side <= -up {
                        // Below the tip, each number counts for itself.
                        for excess in &excess.as_slice()[first..=row] {
                            add(&excess.x, &excess.u, S::one());
                        }
                    } else if side > up {
                        // Straight out of the cone, half of the change counts, and around it the more, the
                        // further out.
                        let half = real::<S>(0.5);
                        let around = half * (S::one() - up / side);
                        let mut out = (SVector::zeros(), SVector::zeros());
                        for i in first..row {
                            out.0 += excess[i].x * (wish[i] / side);
                            out.1 += excess[i].u * (wish[i] / side);
                            add(&excess[i].x, &excess[i].u, around);
                        }
                        add(&out.0, &out.1, -around);
                        add(&(out.0 - excess[row].x), &(out.1 - excess[row].u), half);
                    }
                }
            }
            first = row + 1;
        }
        pushes
    }

    /// Looks at what came out on the way back.
    fn end_sweep(&mut self, run: &mut Run<S, N>, sweep: &Sweep<S, N>) -> ControlFlow<()> {
        if !(FloatCore::is_finite(sweep.remaining) && FloatCore::is_finite(sweep.slope)) {
            if run.iterations > 1 {
                run.phase = Phase::Settle(End::Stuck);
                return ControlFlow::Continue(());
            }
            return self.start_over(run);
        }
        self.work.gains = self.work.next_gains;
        run.phase = if sweep.remaining <= self.settings.tolerance {
            run.is_useful = true;
            Phase::Settle(End::Done)
        } else {
            Phase::Try {
                part: S::one(),
                slope: sweep.slope,
                trials: 0,
            }
        };
        ControlFlow::Continue(())
    }

    /// Forgets the last plan, which leads nowhere from here. `Break` if it has done that already.
    fn start_over(&mut self, run: &mut Run<S, N>) -> ControlFlow<()> {
        if run.steps.is_none() {
            return ControlFlow::Break(());
        }
        run.steps = None;
        run.iterations = 0;
        run.caution = Caution::new();
        run.phase = Phase::Repair;
        self.work.prices = Prices::new(self.settings.weight);
        ControlFlow::Continue(())
    }

    /// Simulates the change. Keeps it if the cost gets lower.
    fn attempt(&mut self, run: &mut Run<S, N>, part: S, slope: S, trials: u32) {
        run.passes += 1;
        let Work {
            path,
            gains,
            trial,
            changes,
            prices,
            ..
        } = &mut self.work;
        let cost = roll(&self.task, prices, &run.from, trial, |k, state| {
            path.inputs.column(k)
                + changes.column(k) * part
                + gains[k] * state.minus(&P::State::at(&path.states.column(k).into_owned()))
        });
        // If the rest is lost in the rounding of the cost, the slopes still know the way. So it goes there
        // once, unless that is clearly worse, and there is nothing more to find.
        let noise = FloatCore::abs(run.cost) * <S as FloatCore>::epsilon() * real(4.0);
        if -slope <= noise {
            if cost <= run.cost + noise {
                core::mem::swap(path, trial);
                run.cost = cost;
            }
            run.is_useful = true;
            run.phase = Phase::Settle(End::Done);
            return;
        }
        // A small part of what the slope promises is enough. NaN is never enough.
        if cost <= run.cost + slope * part * real(1e-4) {
            core::mem::swap(path, trial);
            run.cost = cost;
            run.is_useful = true;
            if trials == 0 {
                run.caution.less();
            } else if trials > 2 {
                run.caution.more();
            }
            self.next_round(run);
        } else if trials + 1 < self.settings.trials && !run.is_late {
            run.phase = Phase::Try {
                part: part * real(0.5),
                slope,
                trials: trials + 1,
            };
        } else {
            run.is_useful = false;
            if run.caution.more() {
                self.next_round(run);
            } else {
                run.phase = Phase::Settle(End::Stuck);
            }
        }
    }

    /// Sees whether the limits are kept, and raises their prices if not. `Break` with the result if that is
    /// all.
    fn settle(&mut self, run: &mut Run<S, N>, end: End) -> ControlFlow<(Status, S)> {
        let mut status = match end {
            End::Done => Status::Solved,
            End::Stuck => Status::Stuck,
            End::OutOfTime => Status::OutOfTime,
        };
        if C == 0 {
            return ControlFlow::Break((status, S::zero()));
        }
        let path = &self.work.path;
        let mut raised = self.work.prices;
        let (mut worst, mut most) = (S::zero(), S::zero());
        for k in 0..H {
            let input = path.inputs.column(k).into_owned();
            let excess = self.task.excess(k, &self.after(k), &input);
            let mut column = raised.prices.column(k).into_owned();
            let (off, broken) = raise(&mut column, &excess, raised.weight, |row| {
                self.task.limit(row)
            });
            raised.prices.set_column(k, &column);
            worst = FloatCore::max(worst, off);
            most = FloatCore::max(most, broken);
        }
        if !all_finite(&raised.prices) {
            self.work.prices = Prices::new(self.settings.weight);
            return ControlFlow::Break((Status::Stuck, most));
        }
        // The prices say how good it would be to break a limit. A plan that nobody has looked at yet says
        // nothing about that. One that is not the best yet does, if only roughly.
        if run.is_useful {
            self.work.prices.prices = raised.prices;
        }
        if worst > self.settings.excess && end != End::OutOfTime {
            run.rounds += 1;
            if run.rounds >= ROUNDS {
                // It would get stricter with every plan until the numbers overflow.
                self.work.prices = Prices::new(self.settings.weight);
                return ControlFlow::Break((Status::Stuck, most));
            }
            if worst > run.worst * real(0.25) {
                self.work.prices.weight *= real(5.0);
            }
            run.worst = worst;
            run.cost = self.reckon();
            run.caution = Caution::new();
            self.next_round(run);
            if !matches!(run.phase, Phase::Settle(_)) {
                return ControlFlow::Continue(());
            }
            status = Status::OutOfTime;
        }
        ControlFlow::Break((status, most))
    }

    /// The state after step `k` of the best plan so far, with all that its limits have to know.
    fn after(&self, k: usize) -> P::State {
        let path = &self.work.path;
        if P::State::COMPLETE {
            return P::State::at(&path.after(k));
        }
        let state = P::State::at(&path.states.column(k).into_owned());
        self.task
            .next(k, &state, &path.inputs.column(k).into_owned())
    }

    /// The cost of the best plan so far, at new prices.
    fn reckon(&self) -> S {
        let path = &self.work.path;
        let mut cost = self.task.final_cost(&P::State::at(&path.end));
        for k in 0..H {
            let input = path.inputs.column(k).into_owned();
            let state = P::State::at(&path.states.column(k).into_owned());
            cost += self.task.cost(k, &state, &input);
            if C > 0 {
                cost += self.work.prices.cost(&self.task, k, &self.after(k), &input);
            }
        }
        cost
    }

    /// Does what comes next. `Break` if that was the last thing.
    fn go_on(&mut self, run: &mut Run<S, N>) -> ControlFlow<Option<Decision<S, M>>> {
        match run.phase {
            Phase::Repair => {
                run.passes += 1;
                self.repair(run);
                if FloatCore::is_finite(run.cost) {
                    self.next_round(run);
                } else if self.start_over(run).is_break() {
                    return ControlFlow::Break(None);
                }
            }
            Phase::Sweep(mut sweep) => {
                if run.is_late {
                    run.phase = Phase::Settle(End::OutOfTime);
                    return ControlFlow::Continue(());
                }
                run.passes += 1;
                self.sweep(&mut sweep, run.caution.size);
                if sweep.before > 0 {
                    run.phase = Phase::Sweep(sweep);
                } else if self.end_sweep(run, &sweep).is_break() {
                    return ControlFlow::Break(None);
                }
            }
            Phase::Try {
                part,
                slope,
                trials,
            } => self.attempt(run, part, slope, trials),
            Phase::Settle(end) => {
                if let ControlFlow::Break((status, excess)) = self.settle(run, end) {
                    return ControlFlow::Break(Some(self.remember(run, status, excess)));
                }
            }
        }
        ControlFlow::Continue(())
    }

    fn remember(&mut self, run: &Run<S, N>, status: Status, excess: S) -> Decision<S, M> {
        let Path {
            inputs,
            states,
            end,
        } = self.work.path;
        self.memory = IlqrState {
            format: Format,
            track: Track {
                inputs,
                states,
                end,
                gains: self.work.gains,
            },
            prices: self.work.prices,
            passed: run.rest,
            caution: run.caution,
        };
        Decision {
            input: inputs.column(0).into_owned(),
            status,
            excess,
            passes: run.passes,
        }
    }
}

/// Simulates a plan whose inputs depend on where it is. Returns the cost, with that of the limits.
fn roll<S, P, const N: usize, const M: usize, const H: usize, const C: usize>(
    task: &P,
    prices: &Prices<S, C, H>,
    from: &SVector<S, N>,
    path: &mut Path<S, N, M, H>,
    choose: impl Fn(usize, &P::State) -> SVector<S, M>,
) -> S
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    let allowed = task.allowed();
    let mut state = P::State::at(from);
    let mut cost = S::zero();
    // A set would turn NaN into some number.
    let mut is_fine = true;
    for k in 0..H {
        let mut input = choose(k, &state);
        is_fine &= all_finite(&input);
        allowed.project(&mut input);
        path.states.set_column(k, &state.coordinates());
        path.inputs.set_column(k, &input);
        cost += task.cost(k, &state, &input);
        state = task.next(k, &state, &input);
        cost += prices.cost(task, k, &state, &input);
    }
    path.end = state.coordinates();
    if is_fine && all_finite(&path.end) {
        cost + task.final_cost(&state)
    } else {
        <S as FloatCore>::nan()
    }
}

/// How much a matrix can stretch something at most, or a bit more. (The largest sum of a row.)
fn size<S: Real, const M: usize>(matrix: &SMatrix<S, M, M>) -> S {
    matrix.row_iter().fold(S::zero(), |most, row| {
        let sum = row
            .iter()
            .fold(S::zero(), |sum, x| sum + FloatCore::abs(*x));
        // NaN has to stay.
        if sum <= most { most } else { sum }
    })
}

/// How much changes of the inputs cost on top, as a share of how much they matter anyway. It grows when a
/// round fails, and shrinks when it works.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Caution<S> {
    size: S,
    /// By how much it changed last. It gets faster if it has to go on in the same direction.
    pace: S,
}

impl<S: Real> Caution<S> {
    fn new() -> Self {
        Self {
            size: S::zero(),
            pace: S::one(),
        }
    }

    /// `false` if it cannot get any more cautious.
    fn more(&mut self) -> bool {
        self.pace = FloatCore::max(self.pace, S::one()) * real(2.0);
        self.size = FloatCore::max(self.size * self.pace, real(0.05));
        let is_useful = self.size < real(1e4);
        self.size = FloatCore::min(self.size, real(1e4));
        is_useful
    }

    fn less(&mut self) {
        self.pace = FloatCore::min(self.pace, S::one()) * real(0.5);
        self.size *= self.pace;
        if self.size < real(1e-3) {
            self.size = S::zero();
        }
    }
}

/// What the limits of a plan cost: a price for each, and a weight for how much they are broken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
struct Prices<S, const C: usize, const H: usize> {
    /// What it would be worth to move each limit a bit.
    prices: SMatrix<S, C, H>,
    weight: S,
}

impl<S: Real, const C: usize, const H: usize> Prices<S, C, H> {
    fn new(weight: S) -> Self {
        Self {
            prices: SMatrix::zeros(),
            weight,
        }
    }

    /// Drops the prices of the steps that are over.
    fn move_on(&mut self, steps: usize) {
        let old = self.prices;
        self.prices = SMatrix::from_fn(|row, k| {
            if k + steps < H {
                old[(row, k + steps)]
            } else {
                S::zero()
            }
        });
    }

    /// How hard the limits after step `k` push back. 0 if they are far away.
    fn pushes(
        &self,
        k: usize,
        excess: &SVector<S, C>,
        limit: impl Fn(usize) -> Limit,
    ) -> SVector<S, C> {
        push_back(&(excess * self.weight + self.prices.column(k)), limit)
    }

    /// What the limits after step `k` cost.
    fn cost<P, const N: usize, const M: usize>(
        &self,
        task: &P,
        k: usize,
        after: &P::State,
        input: &SVector<S, M>,
    ) -> S
    where
        P: AnyTask<S, N, M, C>,
    {
        if C == 0 {
            return S::zero();
        }
        let excess = task.excess(k, after, input);
        let pushes = self.pushes(k, &excess, |row| task.limit(row));
        pushes.norm_squared() * real(0.5) / self.weight
    }
}

/// How the cost from one step on changes with the state before it and with its input: slopes and bends.
/// (Known as the Q-function.)
#[derive(Clone, Copy, Debug)]
struct Around<S, const N: usize, const M: usize> {
    x: SVector<S, N>,
    u: SVector<S, M>,
    xx: SMatrix<S, N, N>,
    ux: SMatrix<S, M, N>,
    uu: SMatrix<S, M, M>,
    /// `uu` cannot stretch anything by more than this, even if parts of it cancel out.
    size: S,
}

/// What is best in one step.
#[derive(Clone, Copy, Debug)]
struct Best<S, const N: usize, const M: usize> {
    change: SVector<S, M>,
    /// How much to add to the input for each unit that the state is off.
    gain: SMatrix<S, M, N>,
    /// How the cost bends with the state because the edge of the allowed set is round, and the input follows
    /// it. 0 for a range.
    detour: SMatrix<S, N, N>,
    /// By how much the cost falls for each unit that the input changes, as far as that is allowed.
    remaining: S,
}

impl<S: Real, const N: usize, const M: usize> Around<S, N, M> {
    /// Adds some bends that count this much.
    fn add_bends(&mut self, bends: &Bends<S, N, M>, share: S) {
        let uu = bends.uu();
        self.xx += bends.xx() * share;
        self.ux += bends.ux() * share;
        self.uu += uu * share;
        self.size += size(&uu) * FloatCore::abs(share);
    }

    /// The best change of an input, and how it depends on the state.
    fn best(&self, allowed: &impl Set<S, M>, input: &SVector<S, M>, caution: S) -> Best<S, N, M> {
        let with = |share: S| {
            let more = SMatrix::<S, M, M>::from_diagonal_element(self.size * share);
            self.uu + more
        };
        let mut bend = with(caution);
        // Twice the size always does, whatever the bends are, unless the input does nothing at all.
        let root = bend.cholesky().or_else(|| {
            bend = with(real(2.0));
            bend.cholesky()
        });
        let Some(root) = root else {
            return Best {
                change: SVector::zeros(),
                gain: SMatrix::zeros(),
                detour: SMatrix::zeros(),
                // NaN also ends up here.
                remaining: if self.size == S::zero() {
                    S::zero()
                } else {
                    <S as FloatCore>::infinity()
                },
            };
        };

        let whole = SMatrix::<S, M, M>::identity();
        let pace = S::one() / size(&bend);
        let project = |mut point: SVector<S, M>| {
            allowed.project(&mut point);
            point
        };
        let slope_at = |point: &SVector<S, M>| self.u + bend * (point - input);
        let cost_at = |point: &SVector<S, M>| {
            let change = point - input;
            (self.u + bend * change * real::<S>(0.5)).dot(&change)
        };
        let remaining = (input - project(input - self.u * pace)).amax() / pace;

        // Start with the best of all inputs. If it is allowed, that was it.
        let mut point = project(input - root.solve(&self.u));
        let mut wish = point - slope_at(&point) * pace;
        for _ in 0..4 + 2 * M {
            // A step downhill always helps, and finds out which limits count.
            let near = project(wish);
            let reach = FloatCore::max(near.amax(), wish.amax());
            let moved = (near - point).amax();
            if moved <= reach * <S as FloatCore>::epsilon() * real(16.0) {
                break;
            }
            // Within these, the rest can be done at once. (This is a projected Newton step.)
            let slopes = slopes_of(allowed, &wish);
            let system = whole - slopes + slopes * bend * pace;
            let far = solve(system, slopes * slope_at(&near) * pace)
                .map(|step| project(near - step))
                .filter(|far| cost_at(far) < cost_at(&near));
            point = far.unwrap_or(near);
            wish = point - slope_at(&point) * pace;
        }

        let slopes = slopes_of(allowed, &wish);
        let (gain, detour) = if slopes == whole {
            (-root.solve(&self.ux), SMatrix::zeros())
        } else {
            let system = whole - slopes + slopes * bend * pace;
            let gain = solve(system, slopes * self.ux * -pace).unwrap_or_else(SMatrix::zeros);
            (gain, -(gain.transpose() * (bend * gain + self.ux)))
        };
        Best {
            change: point - input,
            gain,
            detour,
            remaining,
        }
    }

    /// How the cost depends on the state if the input does that.
    fn with(&self, best: &Best<S, N, M>) -> Later<S, N> {
        let Best {
            change,
            gain,
            detour,
            ..
        } = best;
        let gain_t = gain.transpose();
        let mixed = gain_t * self.ux;
        Later {
            slope: self.x + gain_t * (self.uu * change + self.u) + self.ux.transpose() * change,
            bend: symmetric(self.xx + gain_t * self.uu * gain + mixed + mixed.transpose() + detour),
        }
    }
}

/// Solves `matrix * x = right`. `None` if there is no single answer.
///
/// (This is Gaussian elimination, which always takes the largest number of a column first.) The matrix need
/// not be symmetric, and `nalgebra` can only do that for sizes that are known here.
fn solve<S: Real, const M: usize, const N: usize>(
    mut matrix: SMatrix<S, M, M>,
    mut right: SMatrix<S, M, N>,
) -> Option<SMatrix<S, M, N>> {
    for i in 0..M {
        let mut largest = i;
        for row in i + 1..M {
            if FloatCore::abs(matrix[(row, i)]) > FloatCore::abs(matrix[(largest, i)]) {
                largest = row;
            }
        }
        matrix.swap_rows(i, largest);
        right.swap_rows(i, largest);
        let scale = S::one() / matrix[(i, i)];
        for row in 0..M {
            if row != i {
                let factor = matrix[(row, i)] * scale;
                for column in i..M {
                    let above = matrix[(i, column)];
                    matrix[(row, column)] -= above * factor;
                }
                for column in 0..N {
                    let above = right[(i, column)];
                    right[(row, column)] -= above * factor;
                }
            }
        }
        // Every other row is done with this one, so it can be scaled now.
        for column in i..M {
            matrix[(i, column)] *= scale;
        }
        for column in 0..N {
            right[(i, column)] *= scale;
        }
    }
    all_finite(&right).then_some(right)
}

/// How the nearest allowed point moves if a point moves. For a range, 1 for each number between its
/// limits, and 0 for the others.
fn slopes_of<S: Real, const M: usize>(
    allowed: &impl Set<S, M>,
    point: &SVector<S, M>,
) -> SMatrix<S, M, M> {
    let tiny = ComplexField::sqrt(<S as FloatCore>::epsilon());
    let reach = if point.amax() > S::zero() {
        point.amax() * tiny
    } else {
        tiny
    };
    let mut slopes = SMatrix::<S, M, M>::zeros();
    for i in 0..M {
        let (mut less, mut more) = (*point, *point);
        less[i] -= reach;
        more[i] += reach;
        let width = more[i] - less[i];
        allowed.project(&mut less);
        allowed.project(&mut more);
        slopes.set_column(i, &((more - less) / width));
    }
    slopes
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Controller
    for Ilqr<S, P, N, M, H, C>
where
    S: Real,
    P: AnyTask<S, N, M, C>,
{
    type Scalar = S;
    type Input = P::State;
    type Output = Decision<S, M>;
    type State = IlqrState<S, N, M, H, C>;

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

/// Each portion is at most one simulation of the plan, or the part of the way back that takes about as long.
impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize> Anytime
    for Ilqr<S, P, N, M, H, C>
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
        let passed = self.memory.passed + waited / self.step;
        let is_over = passed >= real::<S>(H as f64);
        let steps = if is_over {
            None
        } else {
            (passed + real(0.5)).to_usize()
        };
        self.work.prices = self.memory.prices;
        match steps {
            Some(steps) => self.work.prices.move_on(steps),
            None => self.work.prices = Prices::new(self.settings.weight),
        }
        // It was stricter than usual if the last problem was difficult. Try with less.
        let relaxed = self.work.prices.weight * real(0.2);
        self.work.prices.weight = FloatCore::max(relaxed, self.settings.weight);
        self.run = Some(Run {
            from,
            phase: Phase::Repair,
            steps,
            rest: steps.map_or_else(S::zero, |steps| passed - real(steps as f64)),
            waited,
            caution: self.memory.caution,
            cost: S::zero(),
            iterations: 0,
            passes: 0,
            rounds: 0,
            worst: <S as FloatCore>::infinity(),
            is_useful: false,
            is_late: false,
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
        }
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Vector1, Vector2};

    use super::{super::Task, *};
    use crate::optimize::Number;

    #[test]
    fn a_system_is_solved_in_any_order() {
        // The first number is 0, so the rows have to change places.
        let matrix = nalgebra::Matrix3::new(0.0, 2.0, 1.0, 1.0, -1.0, 0.0, 3.0, 0.0, 4.0);
        let answer = nalgebra::Matrix3x2::new(1.0, -2.0, 0.5, 3.0, -1.0, 4.0);
        let found = solve(matrix, matrix * answer).unwrap();
        assert!((found - answer).amax() < 1e-14);
        assert!(solve(matrix * 0.0, answer).is_none());
    }

    /// `min (x - 2)² + (y - 1)² + xy` for `x` and `y` from 0 to 1 has its best point at `(1, 0.5)`.
    #[test]
    fn the_best_input_knows_which_limits_count() {
        use crate::optimize::sets::Range;
        let around = Around {
            x: Vector1::zeros(),
            u: Vector2::new(-4.0, -2.0),
            xx: SMatrix::<f64, 1, 1>::zeros(),
            ux: Vector2::new(5.0, 3.0),
            uu: nalgebra::Matrix2::new(2.0, 1.0, 1.0, 2.0),
            size: 3.0,
        };
        let allowed = Range::new(Vector2::zeros(), Vector2::repeat(1.0));
        let best = around.best(&allowed, &Vector2::zeros(), 0.0);
        assert!((best.change - Vector2::new(1.0, 0.5)).amax() < 1e-12);
        // The one at its limit does not react, and the other does as if it were alone.
        assert!((best.gain - Vector2::new(0.0, -1.5)).amax() < 1e-9);
        assert!(best.detour.amax() < 1e-9);
        // A step of a third of the slope would already be too far for the first one.
        assert!((best.remaining - 3.0).abs() < 1e-12);
    }

    /// Two cones and a plane, which depend on everything in straight lines.
    #[derive(Clone, Copy)]
    struct Cones;

    impl<S: Real> Task<S, 3, 2, 6> for Cones {
        fn next<T: Number<S>>(&self, x: &SVector<T, 3>, _: &Vector2<T>) -> SVector<T, 3> {
            *x
        }
        fn cost<T: Number<S>>(&self, _: usize, _: &SVector<T, 3>, u: &Vector2<T>) -> T {
            u[0].squared() + u[1].squared()
        }
        fn final_cost<T: Number<S>>(&self, x: &SVector<T, 3>) -> T {
            x[0].squared()
        }
        fn allowed(&self) -> impl Set<S, 2> {
            crate::optimize::sets::Everything
        }
        fn excess<T: Number<S>>(
            &self,
            _: usize,
            x: &SVector<T, 3>,
            u: &Vector2<T>,
        ) -> SVector<T, 6> {
            let factor = |i: usize| T::constant((i as f64 * 2.3 + 0.4).sin());
            SVector::from_fn(|row, _| {
                x.iter()
                    .chain(u.iter())
                    .enumerate()
                    .fold(T::zero(), |sum, (i, x)| sum + *x * factor(5 * row + i))
            })
        }
        fn limit(&self, row: usize) -> Limit {
            [
                Limit::NotAbove,
                Limit::Side,
                Limit::Axis,
                Limit::Side,
                Limit::Side,
                Limit::Axis,
            ][row]
        }
    }

    /// Inside, below the tip and beside a cone, the bends are how the slopes change.
    #[test]
    fn cones_bend_the_cost_in_the_right_way() {
        let mut control = Ilqr::<f64, _, 3, 2, 1, 6>::new(Cones, 0.1).with_limits(0.01, 7.0);
        control.work.prices = control.memory.prices;
        let slopes = |z: &SVector<f64, 5>| {
            let (x, u) = (
                z.fixed_rows::<3>(0).into_owned(),
                z.fixed_rows::<2>(3).into_owned(),
            );
            let mut around = Around {
                x: SVector::zeros(),
                u: SVector::zeros(),
                xx: SMatrix::zeros(),
                ux: SMatrix::zeros(),
                uu: SMatrix::zeros(),
                size: 0.0,
            };
            let excess: SVector<Sloped<f64, 3, 2>, 6> =
                Task::excess(&Cones, 0, &Curved::states(&x), &Curved::inputs(&u));
            control.push(0, &excess, &mut around);
            let mut slope = SVector::<f64, 5>::zeros();
            slope.fixed_rows_mut::<3>(0).copy_from(&around.x);
            slope.fixed_rows_mut::<2>(3).copy_from(&around.u);
            let mut bend = SMatrix::<f64, 5, 5>::zeros();
            bend.fixed_view_mut::<3, 3>(0, 0).copy_from(&around.xx);
            bend.fixed_view_mut::<2, 3>(3, 0).copy_from(&around.ux);
            bend.fixed_view_mut::<3, 2>(0, 3)
                .copy_from(&around.ux.transpose());
            bend.fixed_view_mut::<2, 2>(3, 3).copy_from(&around.uu);
            (slope, bend)
        };
        // In how many points each cone was inside, below its tip, and in between.
        let mut seen = [[0; 3]; 2];
        for i in 0..200 {
            let z = SVector::<f64, 5>::from_fn(|j, _| {
                (f64::from(i) * 1.9 + (j * j) as f64).sin() * 2.0
            });
            let bend = slopes(&z).1;
            let excess = Task::<f64, 3, 2, 6>::excess(
                &Cones,
                0,
                &z.fixed_rows::<3>(0).into_owned(),
                &z.fixed_rows::<2>(3).into_owned(),
            );
            for (cone, (first, row)) in [(1, 2), (3, 5)].into_iter().enumerate() {
                let (side, up) = (length(&excess, first, row), excess[row]);
                seen[cone][usize::from(side > up) + usize::from(side > up && side > -up)] += 1;
            }
            for j in 0..5 {
                let mut step = SVector::<f64, 5>::zeros();
                step[j] = 1e-7;
                let change = (slopes(&(z + step)).0 - slopes(&(z - step)).0) / 2e-7;
                assert!((change - bend.column(j)).amax() < 1e-5, "{i} {j}: {excess}");
            }
        }
        assert!(seen.iter().flatten().all(|times| *times > 10), "{seen:?}");
    }
}
