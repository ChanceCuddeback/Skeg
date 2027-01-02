//! Plans ahead by trying many variations of the last plan. (Sampling-based model predictive control.)
//!
//! [`SamplingMpc`] does the same job as an [`Mpc`](super::Mpc), with the same [`Task`]. But it never asks
//! how the cost changes with an input. It adds noise to the inputs, simulates where that leads, and moves
//! to what worked. (This is also known as zero-order optimization.)
//!
//! Compared to an [`Mpc`](super::Mpc),
//!
//! - the model and the cost may have corners and jumps: contact, dry friction, a cost for each step in
//!   which something is wrong. Where a slope is 0 or misleading, trying still works.
//! - it can leave a plan for a very different one, if the noise reaches that far.
//! - its plans are rougher, and it needs many more simulations for a plan that is as good. If everything
//!   is smooth and the right plan is close, take the [`Mpc`](super::Mpc).
//!
//! Both together do more than each alone: this one finds the way, and an [`Mpc`](super::Mpc) that it is
//! [suggested](super::Mpc::suggest) to makes it exact. For a pendulum that a weak motor has to swing up,
//! a sampled plan costs 5 to 40 % more than the best one, and 1 % after that.
//!
//! [`Combine`] says how it learns from what it tried, and [`Noise`] is where the variations come from.

use core::task::Poll;

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::{NumCast, float::FloatCore};

use super::{
    Plan, Task,
    limits::broken,
    plan::{Track, inputs_of},
    sets::Set,
};
use crate::{
    Anytime, Controller, Elapsed, Policy,
    format::Format,
    real::{Real, all_finite, real},
};

/// Numbers that look random, but are the same every time. (The generator is `xoshiro128++`.)
///
/// It only computes with whole numbers of 32 bits, so a chip gets the same ones as a computer. It is for
/// trying things, and not for secrets.
///
/// ```
/// use skeg::optimize::sampling::Noise;
///
/// let (mut a, mut b) = (Noise::new(1), Noise::new(1));
/// assert_eq!(a.normal::<f32>(), b.normal::<f32>());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Noise {
    words: [u32; 4],
}

impl Noise {
    /// Another seed gives other numbers.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        // Mixes the seed well (`splitmix32`), because the generator starts badly from almost only zeros.
        let mut counter = seed;
        Self {
            words: core::array::from_fn(|_| {
                counter = counter.wrapping_add(0x9e37_79b9);
                let mut word = counter;
                word = (word ^ (word >> 16)).wrapping_mul(0x21f0_aaad);
                word = (word ^ (word >> 15)).wrapping_mul(0x735a_2d97);
                word ^ (word >> 15)
            }),
        }
    }

    /// 32 random bits.
    pub fn bits(&mut self) -> u32 {
        if self.words == [0; 4] {
            // It would never get away from there. Only something that was saved can be so.
            *self = Self::new(0);
        }
        let words = &mut self.words;
        let sum = words[0].wrapping_add(words[3]);
        let bits = sum.rotate_left(7).wrapping_add(words[0]);
        let shifted = words[1] << 9;
        words[2] ^= words[0];
        words[3] ^= words[1];
        words[1] ^= words[2];
        words[0] ^= words[3];
        words[2] ^= shifted;
        words[3] = words[3].rotate_left(11);
        bits
    }

    /// 1 or -1, equally often.
    pub fn sign<S: Real>(&mut self) -> S {
        if self.bits() >> 31 == 0 {
            S::one()
        } else {
            -S::one()
        }
    }

    /// A number around 0 with a standard deviation of 1, almost normally distributed.
    ///
    /// It is the sum of twelve even ones, which takes no logarithm. It never goes beyond 6. The fourth
    /// moment is 2.9 instead of 3.
    pub fn normal<S: Real>(&mut self) -> S {
        let mut sum = 0_i32;
        for _ in 0..6 {
            let bits = self.bits();
            sum += (bits & 0xffff).cast_signed() + (bits >> 16).cast_signed();
        }
        // Each is a whole number from 0 to 65535. Their standard deviation is 65536 / √12.
        let centered: S = NumCast::from(sum - 6 * 65535).unwrap_or_else(S::zero);
        centered * real(1.0 / 65536.0)
    }
}

/// How to make one plan out of many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum Combine<S> {
    /// The average of all, in which a plan counts less the more it costs: `exp(-cost / temperature)`.
    /// (This is known as MPPI, model predictive path integral control.)
    ///
    /// If the noise is small, one round is a step downhill, as if the solver knew the slopes. A plan that costs
    /// one `temperature` more counts 2.7 times less. If it is too low, only a few plans count and the
    /// result is rough. If it is too high, bad plans count as well and it learns slowly. Look at
    /// [`Choice::counted`]: a tenth of all samples is a good value.
    Weighted {
        /// In the unit of the cost.
        temperature: S,
    },
    /// The average of the best `E`, the elites. The next round looks where those differ, and
    /// no longer where they agree. (This is known as the cross-entropy method.)
    ///
    /// It needs no temperature, so it does not mind if the cost changes a lot. Give it 3 rounds or
    /// more, and about ten times as many samples as elites. The elites agree after some rounds, and then
    /// more of them change nothing. If that is too early, take more elites.
    Elites,
    /// Just the best one. (This is known as predictive sampling.)
    ///
    /// The simplest one, and hard to beat with 10 to 50 samples. With more samples, the others make
    /// better use of them.
    Best,
}

/// What a [`SamplingMpc`] says after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Choice<S, const M: usize> {
    /// What to do now. It is always [allowed](Task::allowed).
    pub input: SVector<S, M>,
    /// What the plan behind it costs, with what [broken limits](SamplingMpc::with_limits) add.
    pub cost: S,
    /// What the last plan would have cost from here. Never less than `cost`.
    pub before: S,
    /// The most that the plan breaks one of the [other limits](Task::excess). 0 if it keeps them all.
    pub excess: S,
    /// How many plans had a say in the last average. (This is known as the effective sample size.) With
    /// [`Combine::Weighted`], a value close to 1 means that the temperature is too low or the noise too large.
    pub counted: S,
    /// How many plans it simulated.
    pub rollouts: u32,
}

/// What a [`SamplingMpc`] remembers: its last plan, and where its noise is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct SamplingState<S, const N: usize, const M: usize, const H: usize> {
    format: Format<1>,
    /// The state that the plan starts from.
    from: SVector<S, N>,
    inputs: SMatrix<S, M, H>,
    /// How much of a step has passed since the plan last moved on.
    passed: S,
    noise: Noise,
}

/// Plans `H` steps ahead by trying, does the first one, and plans again. See the [module docs](self).
///
/// `N` is the size of the state, `M` the number of inputs, `C` that of [other limits](Task::excess),
/// and `E` how many [elites](Combine::Elites) there are.
///
/// ```
/// use skeg::{Controller, Elapsed, nalgebra::{Vector1, Vector2}, real::Real};
/// use skeg::optimize::{Number, Task, sets::{Range, Set}};
/// use skeg::optimize::sampling::{Combine, SamplingMpc};
///
/// /// A box that slides when it is pushed hard enough. It should go to 0.
/// struct Slide;
///
/// impl<S: Real> Task<S, 2, 1> for Slide {
///     fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
///         let dt = T::constant(0.1);
///         // Friction takes up to 0.2 m/s in a step, and stops it. That has a corner.
///         let pushed = x[1] + u[0] * dt;
///         let grip = T::constant(0.02);
///         let speed = if pushed.value() > grip.value() {
///             pushed - grip
///         } else if pushed.value() < -grip.value() {
///             pushed + grip
///         } else {
///             T::zero()
///         };
///         Vector2::new(x[0] + speed * dt, speed)
///     }
///     fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
///         x[0].squared() + u[0].squared() * T::constant(0.01)
///     }
///     fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
///         (x[0].squared() + x[1].squared()) * T::constant(10.0)
///     }
///     fn allowed(&self) -> impl Set<S, 1> {
///         Range::within(S::one()) // 1 m/s²
///     }
/// }
///
/// // Plan 20 steps of 0.1 s, with noise of 0.5 m/s² that lasts for about 3 steps.
/// let combine = Combine::Weighted { temperature: 0.1 };
/// let mut control = SamplingMpc::<f32, Slide, 2, 1, 20>::new(Slide, 0.1, combine)
///     .with_noise(Vector1::new(0.5), 3.0)
///     .with_samples(64, 1);
/// let mut state = Vector2::new(1.0, 0.0);
/// let mut time = Elapsed::START;
/// for _ in 0..60 {
///     let choice = control.step(&state, time).expect("a valid state");
///     assert!(choice.input[0].abs() <= 1.0);
///     state = Slide.next(&state, &choice.input);
///     time = Elapsed::seconds(0.1);
/// }
/// assert!(state[0].abs() < 0.05, "{state}");
/// ```
///
/// # How it works
///
/// 1. It moves the last plan on by the time that has passed, and simulates it from the new state.
/// 2. It simulates [`samples`](Self::with_samples) variations of it, and [combines](Combine) them.
/// 3. It simulates the result as well. The best plan that it has seen becomes the new one. So by its own
///    model, a plan is never worse than the last one.
///
/// Steps 2 and 3 are a round, and there can be several.
///
/// # Time
///
/// Each call of [`advance`](Anytime::advance) simulates one plan at most: `H` steps of the model. All
/// of them take about the same time, so measure one on your chip. A decision takes
/// `rounds * (samples + 1) + 1` of them, or one more if the last plan leads nowhere. With [`Combine::Elites`],
/// there are also `E` short ones in each round, which only make noise.
///
/// It holds seven plans and a few numbers, and not each sample. It remembers from which seed the good
/// ones came, and makes them again.
///
/// # What it cannot do
///
/// - **It is not exact.** How far it is off shrinks with the square root of the number of samples. For
///   a [`Weighted`](Combine::Weighted) average, there is also a part that only shrinks from round to
///   round, since the noise only reaches so far.
/// - **Many inputs need many samples.** All steps count, so 3 inputs for 50 steps are 150 numbers. Noise that
///   lasts for several steps helps, because there are fewer different ones.
/// - **A plan that breaks the [other limits](Task::excess) is only expensive.** Look at
///   [`Choice::excess`], and do not rely on this for safety.
/// - **It does not know how wrong the model is.** As with an [`Mpc`](super::Mpc), leave some room.
/// - **It is bad at balancing.** Noise makes something unstable fall over within the plan, so hardly any sample
///   shows what a good one is like. It can swing a pole up, but at the top the pole wobbles. Hand over to a
///   [state feedback](crate::feedback::StateFeedback) there, or build one into [`Task::next`], so that the plan
///   only says how to deviate from it.
/// - **Its [`plan`](Self::plan) has no feedback** either, so do not follow it for long.
#[derive(Clone, Copy, Debug)]
pub struct SamplingMpc<
    S,
    P,
    const N: usize,
    const M: usize,
    const H: usize,
    const C: usize = 0,
    const E: usize = 8,
> {
    task: P,
    /// How long a step is, in seconds.
    step: S,
    combine: Combine<S>,
    /// The standard deviation of the noise.
    spread: SVector<S, M>,
    /// How much of the noise is left after a step.
    keep: S,
    samples: u32,
    rounds: u32,
    /// What it costs to break one of the other limits by 1.
    weight: S,
    memory: SamplingState<S, N, M, H>,
    run: Option<Run<S, N, M, H, E>>,
}

/// What a plan leads to.
#[derive(Clone, Copy, Debug)]
struct Rollout<S> {
    /// Infinite if something in it makes no sense.
    cost: S,
    excess: S,
}

/// A variation that can be made again.
#[derive(Clone, Copy, Debug)]
struct Sample<S> {
    rollout: Rollout<S>,
    /// The noise from right before it was made.
    seed: Noise,
}

/// A decision in the making.
#[derive(Clone, Copy, Debug)]
struct Run<S, const N: usize, const M: usize, const H: usize, const E: usize> {
    from: SVector<S, N>,
    noise: Noise,
    phase: Phase,
    /// Whether it still starts from the last plan, and not from zeros.
    has_plan: bool,
    passed: S,
    /// The time since the plan that it remembers, in seconds.
    waited: S,
    is_late: bool,
    rollouts: u32,
    rounds_left: u32,
    /// The best plan so far. The variations are around this one.
    center: SMatrix<S, M, H>,
    found: Rollout<S>,
    before: S,
    spread: SMatrix<S, M, H>,
    /// The best variations of this round, from the best on. Only one, unless it needs the elites.
    best: [Option<Sample<S>>; E],
    /// Sums over the variations, as differences to the center.
    sum: SMatrix<S, M, H>,
    squares: SMatrix<S, M, H>,
    weights: S,
    /// The sum of the squared weights.
    weights2: S,
    /// The lowest cost, which has the weight 1.
    lowest: S,
    counted: S,
}

/// What it does next.
#[derive(Clone, Copy, Debug)]
enum Phase {
    /// Sees where the last plan leads from here.
    Start,
    /// Tries so many variations more.
    Try(u32),
    /// Makes this elite again.
    Gather(usize),
    /// Sees where the average leads.
    Check,
    Done,
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize, const E: usize>
    SamplingMpc<S, P, N, M, H, C, E>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    /// `seconds` is the time that one step of the task takes. Give it states at about that rate.
    ///
    /// The noise has a standard deviation of 1 for each input, and does not last. It tries 50 variations
    /// in one round. Change that with the methods below.
    ///
    /// # Panics
    ///
    /// If `seconds` or the temperature is not above 0. If there are no steps or no elites.
    pub fn new(task: P, seconds: S, combine: Combine<S>) -> Self {
        assert!(
            seconds > S::zero() && FloatCore::is_finite(seconds),
            "a step must take some time"
        );
        if let Combine::Weighted { temperature } = combine {
            assert!(
                temperature > S::zero() && FloatCore::is_finite(temperature),
                "the temperature must be above 0"
            );
        }
        assert!(H > 0 && E > 0, "it needs a step and an elite");
        Self {
            task,
            step: seconds,
            combine,
            spread: SVector::repeat(S::one()),
            keep: S::zero(),
            samples: 50,
            rounds: 1,
            weight: real(1000.0),
            memory: SamplingState {
                format: Format,
                from: SVector::zeros(),
                inputs: SMatrix::zeros(),
                passed: S::zero(),
                noise: Noise::new(0),
            },
            run: None,
        }
    }

    /// How large the noise is for each input, as a standard deviation, and for about how many steps
    /// it lasts.
    ///
    /// Start with a quarter of what the input can do. Noise that changes in each step mostly
    /// cancels out, and shakes the machine. Noise that lasts goes further with fewer samples. (It is
    /// first-order: after `steps` steps, 37 % are left.) 0 `steps` means that it does not last.
    ///
    /// # Panics
    ///
    /// If one of them is negative or not finite.
    #[must_use]
    pub fn with_noise(mut self, spread: SVector<S, M>, steps: S) -> Self {
        assert!(
            all_finite(&spread) && spread.iter().all(|size| *size >= S::zero()),
            "the noise must be finite and not negative"
        );
        assert!(
            steps >= S::zero() && FloatCore::is_finite(steps),
            "the noise must last for a finite time"
        );
        self.spread = spread;
        self.keep = if steps > S::zero() {
            ComplexField::exp(-S::one() / steps)
        } else {
            S::zero()
        };
        self
    }

    /// How many variations it tries in each round, and how many rounds there are. Each round starts from the
    /// result of the last one.
    ///
    /// Without any, it goes on with the last plan.
    #[must_use]
    pub const fn with_samples(mut self, samples: u32, rounds: u32) -> Self {
        self.samples = samples;
        self.rounds = rounds;
        self
    }

    /// Other noise. Use it to find out how much depends on luck.
    #[must_use]
    pub fn with_seed(mut self, seed: u32) -> Self {
        self.memory.noise = Noise::new(seed);
        self
    }

    /// What it costs to break one of the [other limits](Task::excess) by 1, in each step. It is 1000 unless
    /// you change it.
    ///
    /// If it is high enough, the best plan keeps the limits exactly. (This is known as an exact
    /// penalty. It has a corner at the limit, which does no harm here.)
    #[must_use]
    pub const fn with_limits(mut self, weight: S) -> Self {
        self.weight = weight;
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
        &self.memory.inputs
    }

    /// Starts to plan with these inputs instead of zeros.
    ///
    /// The first input is for the state that comes next. Give that one a time of 0. Otherwise the plan is moved on by
    /// its time first, and for something that falls over, inputs without their first one are of no use.
    pub fn suggest(&mut self, inputs: SMatrix<S, M, H>) {
        self.memory.inputs = inputs;
        self.memory.passed = S::zero();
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
    pub fn suggest_from<L>(&mut self, state: &SVector<S, N>, policy: &L) -> bool
    where
        L: Policy<Scalar = S, State = SVector<S, N>, Command = SVector<S, M>>,
    {
        let next = |_: usize, x: &SVector<S, N>, u: &SVector<S, M>| self.task.next(x, u);
        let inputs = inputs_of(policy, state, self.step, &self.task.allowed(), next);
        let Some(inputs) = inputs else {
            return false;
        };
        self.suggest(inputs);
        true
    }

    /// The last plan, for a loop that is faster than this. See [`Plan`].
    ///
    /// It starts when the state was measured that it is made for, and not when it is ready. It has no
    /// feedback: its commands do not depend on the state. This simulates the plan once.
    pub fn plan(&self) -> Plan<S, P, N, M, H, C>
    where
        P: Clone,
    {
        Plan {
            task: self.task.clone(),
            step: self.step,
            track: Track::new(&self.task, &self.memory.from, self.memory.inputs),
        }
    }

    /// The rest of the last plan after so many seconds, and what is left of a step. The last input stays
    /// for new steps. `None` if the plan is over.
    fn shifted(&self, seconds: S) -> Option<(SMatrix<S, M, H>, S)> {
        let mut rest = self.memory.passed + seconds / self.step;
        if rest >= real::<S>(H as f64) {
            return None;
        }
        let mut steps = 0;
        while rest >= real(0.5) {
            rest -= S::one();
            steps += 1;
        }
        let old = &self.memory.inputs;
        let inputs = SMatrix::from_fn(|row, k| old[(row, (k + steps).min(H - 1))]);
        all_finite(&inputs).then_some((inputs, rest))
    }

    fn project(&self, inputs: &mut SMatrix<S, M, H>) {
        let allowed = self.task.allowed();
        for mut column in inputs.column_iter_mut() {
            let mut input = column.clone_owned();
            allowed.project(&mut input);
            column.copy_from(&input);
        }
    }

    /// Simulates a plan. This is the only thing here that takes long.
    fn simulate(&self, from: &SVector<S, N>, inputs: &SMatrix<S, M, H>) -> Rollout<S> {
        let (mut state, mut cost, mut worst) = (*from, S::zero(), S::zero());
        for k in 0..H {
            let input = inputs.column(k).into_owned();
            cost += self.task.cost(k, &state, &input);
            state = self.task.next(&state, &input);
            if C == 0 {
                continue;
            }
            let excess: SVector<S, C> = self.task.excess(k, &state, &input);
            for &over in &broken(&excess, |row| self.task.limit(row)) {
                cost += self.weight * over;
                worst = FloatCore::max(worst, over);
            }
        }
        cost += self.task.final_cost(&state);
        if !(FloatCore::is_finite(cost) && all_finite(&state)) {
            cost = <S as FloatCore>::infinity();
        }
        Rollout {
            cost,
            excess: worst,
        }
    }

    /// The variation that comes from this noise. It is allowed.
    fn vary(&self, run: &Run<S, N, M, H, E>, noise: &mut Noise) -> SMatrix<S, M, H> {
        // So that the noise is equally large in all steps.
        let fresh = ComplexField::sqrt(S::one() - self.keep * self.keep);
        let mut inputs = run.center;
        let mut lasting = SVector::<S, M>::zeros();
        for k in 0..H {
            for row in 0..M {
                let new = noise.normal::<S>();
                lasting[row] = if k == 0 {
                    new
                } else {
                    lasting[row] * self.keep + new * fresh
                };
                inputs[(row, k)] += lasting[row] * run.spread[(row, k)];
            }
        }
        self.project(&mut inputs);
        inputs
    }

    /// Simulates one variation, and learns from it.
    fn attempt(&self, run: &mut Run<S, N, M, H, E>) {
        let seed = run.noise;
        let mut noise = seed;
        let inputs = self.vary(run, &mut noise);
        run.noise = noise;
        let rollout = self.simulate(&run.from, &inputs);
        run.rollouts += 1;
        if !FloatCore::is_finite(rollout.cost) {
            return;
        }

        let places = match self.combine {
            Combine::Elites => E,
            Combine::Weighted { .. } | Combine::Best => 1,
        };
        let mut sample = Some(Sample { rollout, seed });
        for place in &mut run.best[..places] {
            let is_better = match (&sample, &*place) {
                (Some(new), Some(old)) => new.rollout.cost < old.rollout.cost,
                (new, _) => new.is_some(),
            };
            if is_better {
                core::mem::swap(place, &mut sample);
            }
        }

        if let Combine::Weighted { temperature } = self.combine {
            if run.weights == S::zero() {
                run.lowest = rollout.cost;
            } else if rollout.cost < run.lowest {
                // All others get worse in comparison. That way, no weight is above 1, however large the
                // cost is.
                let scale = ComplexField::exp((rollout.cost - run.lowest) / temperature);
                run.sum *= scale;
                run.weights *= scale;
                run.weights2 *= scale * scale;
                run.lowest = rollout.cost;
            }
            let weight = ComplexField::exp((run.lowest - rollout.cost) / temperature);
            run.sum += (inputs - run.center) * weight;
            run.weights += weight;
            run.weights2 += weight * weight;
        }
    }

    /// The best variation, if it is better than the center.
    fn take_best(&self, run: &mut Run<S, N, M, H, E>) {
        let Some(best) = run.best[0] else { return };
        if best.rollout.cost < run.found.cost {
            let mut seed = best.seed;
            run.center = self.vary(run, &mut seed);
            run.found = best.rollout;
        }
    }

    /// Makes one of the elites again.
    fn gather(&self, run: &mut Run<S, N, M, H, E>, index: usize) {
        if let Some(sample) = run.best[index] {
            let mut seed = sample.seed;
            let away = self.vary(run, &mut seed) - run.center;
            run.sum += away;
            run.squares += away.component_mul(&away);
            run.weights += S::one();
            run.weights2 += S::one();
        }
    }

    /// Simulates the average, and keeps the best of all.
    fn check(&self, run: &mut Run<S, N, M, H, E>) {
        let away = run.sum / run.weights;
        let mut inputs = run.center + away;
        // It is allowed already, but for the last digit.
        self.project(&mut inputs);
        let rollout = self.simulate(&run.from, &inputs);
        run.rollouts += 1;
        run.counted = run.weights * run.weights / run.weights2;

        let best = run.best[0].map_or(run.found.cost, |best| best.rollout.cost);
        let is_best = rollout.cost < run.found.cost && rollout.cost <= best;
        if is_best {
            run.center = inputs;
            run.found = rollout;
        } else {
            self.take_best(run);
        }
        if matches!(self.combine, Combine::Elites) {
            let mean_square = run.squares / run.weights;
            run.spread = mean_square.zip_map(&away, |square, away| {
                // Rounding can make it a bit less than 0.
                ComplexField::sqrt(FloatCore::max(square - away * away, S::zero()))
            });
        }
    }

    /// What comes after so many rounds.
    fn next_round(&self, run: &mut Run<S, N, M, H, E>) -> Phase {
        if run.is_late || run.rounds_left == 0 || self.samples == 0 {
            return Phase::Done;
        }
        run.rounds_left -= 1;
        run.best = [None; E];
        run.sum = SMatrix::zeros();
        run.squares = SMatrix::zeros();
        run.weights = S::zero();
        run.weights2 = S::zero();
        Phase::Try(self.samples)
    }

    /// What comes when all variations of a round are done, or time is up.
    fn after_trying(&self, run: &mut Run<S, N, M, H, E>) -> Phase {
        match self.combine {
            Combine::Weighted { .. } if run.weights > S::zero() => Phase::Check,
            Combine::Elites if run.best[0].is_some() && !run.is_late => Phase::Gather(0),
            _ => {
                run.counted = S::one();
                self.take_best(run);
                self.next_round(run)
            }
        }
    }

    /// Does what comes next. At most one simulation.
    fn go_on(&self, run: &mut Run<S, N, M, H, E>) {
        run.phase = match run.phase {
            Phase::Start => {
                run.found = self.simulate(&run.from, &run.center);
                run.rollouts += 1;
                run.before = run.found.cost;
                if FloatCore::is_finite(run.found.cost) || !run.has_plan {
                    self.next_round(run)
                } else {
                    // The old plan leads nowhere from here. Try without one.
                    run.has_plan = false;
                    run.center = SMatrix::zeros();
                    self.project(&mut run.center);
                    Phase::Start
                }
            }
            Phase::Try(_) | Phase::Gather(_) if run.is_late => self.after_trying(run),
            Phase::Try(left) => {
                self.attempt(run);
                if left > 1 {
                    Phase::Try(left - 1)
                } else {
                    self.after_trying(run)
                }
            }
            Phase::Gather(index) => {
                self.gather(run, index);
                if index + 1 < E {
                    Phase::Gather(index + 1)
                } else {
                    Phase::Check
                }
            }
            Phase::Check => {
                self.check(run);
                self.next_round(run)
            }
            Phase::Done => Phase::Done,
        }
    }
}

impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize, const E: usize>
    Controller for SamplingMpc<S, P, N, M, H, C, E>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    type Scalar = S;
    type Input = SVector<S, N>;
    type Output = Choice<S, M>;
    type State = SamplingState<S, N, M, H>;

    /// `None` also if all plans lead to NaN or infinity.
    fn step(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> Option<Choice<S, M>> {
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

/// Each portion is at most one simulation of a plan, with the noise for it. After
/// [`wrap_up`](Anytime::wrap_up), three more are enough.
impl<S, P, const N: usize, const M: usize, const H: usize, const C: usize, const E: usize> Anytime
    for SamplingMpc<S, P, N, M, H, C, E>
where
    S: Real,
    P: Task<S, N, M, C>,
{
    fn begin(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> bool {
        if !(all_finite(state) && time.is_valid()) {
            self.run = None;
            return false;
        }
        // The time of a plan that was not finished counts as well.
        let waited = self.run.map_or_else(S::zero, |run| run.waited) + time.since_last;
        let shifted = self.shifted(waited);
        let (mut center, passed) = shifted.unwrap_or_else(|| (SMatrix::zeros(), S::zero()));
        self.project(&mut center);
        self.run = Some(Run {
            from: *state,
            noise: self.memory.noise,
            phase: Phase::Start,
            has_plan: shifted.is_some(),
            passed,
            waited,
            is_late: false,
            rollouts: 0,
            rounds_left: self.rounds,
            center,
            found: Rollout {
                cost: <S as FloatCore>::infinity(),
                excess: S::zero(),
            },
            before: S::zero(),
            spread: SMatrix::from_fn(|row, _| self.spread[row]),
            best: [None; E],
            sum: SMatrix::zeros(),
            squares: SMatrix::zeros(),
            weights: S::zero(),
            weights2: S::zero(),
            lowest: S::zero(),
            counted: S::one(),
        });
        true
    }

    fn advance(&mut self) -> Poll<Option<Choice<S, M>>> {
        let Some(mut run) = self.run.take() else {
            return Poll::Ready(None);
        };
        self.go_on(&mut run);
        if !matches!(run.phase, Phase::Done) {
            self.run = Some(run);
            return Poll::Pending;
        }
        if !FloatCore::is_finite(run.found.cost) {
            return Poll::Ready(None);
        }
        self.memory = SamplingState {
            format: Format,
            from: run.from,
            inputs: run.center,
            passed: run.passed,
            noise: run.noise,
        };
        Poll::Ready(Some(Choice {
            input: run.center.column(0).into_owned(),
            cost: run.found.cost,
            before: run.before,
            excess: run.found.excess,
            counted: run.counted,
            rollouts: run.rollouts,
        }))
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

    use super::*;
    use crate::optimize::{Number, sets::Everything};

    const STEPS: usize = 15;

    /// A cart on a rail, driven by its acceleration.
    struct Cart;

    impl Task<f64, 2, 1> for Cart {
        fn next<T: Number<f64>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
            Vector2::new(x[0] + x[1] * 0.1 + u[0] * 0.005, x[1] + u[0] * 0.1)
        }
        fn cost<T: Number<f64>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
            x[0].squared() + x[1].squared() * 0.1 + u[0].squared() * 0.05
        }
        fn final_cost<T: Number<f64>>(&self, x: &Vector2<T>) -> T {
            (x[0].squared() + x[1].squared()) * 10.0
        }
        fn allowed(&self) -> impl Set<f64, 1> {
            Everything
        }
    }

    /// The next round spreads as much as the elites of this one do around their own average.
    #[test]
    fn elites_narrow_the_search_to_their_own_spread() {
        const ELITES: usize = 6;
        let mut control =
            SamplingMpc::<f64, _, 2, 1, STEPS, 0, ELITES>::new(Cart, 0.1, Combine::Elites)
                .with_noise(Vector1::new(0.4), 3.0)
                .with_samples(40, 1);
        // Far from the goal, so that all elites push the same way and their average is not 0.
        assert!(control.begin(&Vector2::new(5.0, 0.0), Elapsed::seconds(0.0)));
        let mut run = control.run.take().unwrap();
        while !matches!(run.phase, Phase::Check) {
            control.go_on(&mut run);
        }
        let elites = run.best.map(|sample| {
            let mut seed = sample.unwrap().seed;
            control.vary(&run, &mut seed)
        });
        control.go_on(&mut run);
        for k in 0..STEPS {
            let of_step = elites.map(|inputs| inputs[(0, k)]);
            let mean = of_step.iter().sum::<f64>() / ELITES as f64;
            let square = of_step.iter().map(|u| (u - mean).powi(2)).sum::<f64>() / ELITES as f64;
            assert!((run.spread[(0, k)] - square.sqrt()).abs() < 1e-12, "{k}");
        }
    }

    /// For a quadratic cost and normal noise, theory says where the average of infinitely many
    /// samples is: see `py/underactuated/policy_search_reference.py`. That also checks how long the noise
    /// lasts, because it is part of the formula. This looks at the average itself, since a decision can
    /// prefer a single sample that is even better.
    #[test]
    fn the_weighted_average_is_that_of_the_formula() {
        let line = include_str!("../../tests/reference/sampling.txt")
            .lines()
            .find_map(|line| line.strip_prefix("linear.average = "))
            .unwrap();
        let mut numbers = line.split(' ').map(|number| number.parse::<f64>().unwrap());
        let expected = SMatrix::<f64, 1, STEPS>::from_fn(|_, _| numbers.next().unwrap());
        let error = |samples| {
            let mut squares = 0.0;
            for seed in 0..8 {
                let combine = Combine::Weighted { temperature: 20.0 };
                let mut control = SamplingMpc::<f64, _, 2, 1, STEPS>::new(Cart, 0.1, combine)
                    .with_noise(Vector1::new(0.4), 3.0)
                    .with_samples(samples, 1)
                    .with_seed(seed);
                assert!(control.begin(&Vector2::new(1.0, 0.5), Elapsed::seconds(0.0)));
                let average = loop {
                    assert!(control.advance().is_pending());
                    let run = control.run.as_ref().unwrap();
                    if matches!(run.phase, Phase::Check) {
                        break run.sum / run.weights;
                    }
                };
                squares += (average - expected).norm_squared();
            }
            (squares / 8.0).sqrt() / expected.norm()
        };
        let errors = [1000, 4000, 16_000].map(error);
        // The error of an average halves with four times as many samples, but for luck.
        assert!(errors[1] < errors[0] * 0.7, "{errors:?}");
        assert!(errors[2] < errors[1] * 0.7, "{errors:?}");
        assert!(errors[2] < 0.05, "{errors:?}");
    }

    /// The numbers of the authors' own C code for this state. (The tests of the `rand` crate have the
    /// same ones.)
    #[test]
    fn the_generator_is_xoshiro128_plus_plus() {
        let mut noise = Noise {
            words: [1, 2, 3, 4],
        };
        for expected in [
            641,
            1_573_767,
            3_222_811_527,
            3_517_856_514,
            836_907_274,
            4_247_214_768,
            3_867_114_732,
            1_355_841_295,
            495_546_011,
            621_204_420,
        ] {
            assert_eq!(noise.bits(), expected);
        }
        let mut stuck = Noise { words: [0; 4] };
        assert_ne!((stuck.bits(), stuck.bits()), (0, 0));
    }
}
