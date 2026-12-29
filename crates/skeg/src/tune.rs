//! Improves the numbers of a controller while it runs, by trying small changes. (Policy search.)
//!
//! A [`Tuner`] needs no model. It changes all numbers a little at once, waits for you to say how well
//! that went, and moves toward the change if it went better than usual, or away from it if it went worse.
//! (This is known as weight perturbation with an estimated baseline, and is a close relative of SPSA and
//! REINFORCE.) On average, it goes downhill.
//!
//! ```
//! use skeg::{nalgebra::Vector2, tune::Tuner};
//!
//! // How well two gains work. On a real machine, this is an experiment, and nobody knows the formula.
//! let experiment = |gains: &Vector2<f32>| {
//!     let off = gains - Vector2::new(3.0, 0.5);
//!     1.0 + off[0] * off[0] + 20.0 * off[1] * off[1]
//! };
//!
//! // It starts at 1 and 1, and tries steps of 0.1 and 0.02. All costs here differ by about 0.5.
//! let mut tuner = Tuner::new(Vector2::new(1.0, 1.0), Vector2::new(0.1, 0.02), 1.0)
//!     .within(Vector2::new(0.0, 0.0), Vector2::new(10.0, 2.0));
//! for _ in 0..500 {
//!     let cost = experiment(&tuner.trial());
//!     tuner.learn(cost).expect("a valid cost");
//! }
//! assert!((tuner.best() - Vector2::new(3.0, 0.5)).norm() < 0.2);
//! ```
//!
//! # Safety
//!
//! **It tries things, on your machine.** It does not know what is dangerous, and only finds out what is bad
//! after it has happened.
//!
//! - **Everything within the [limits](Tuner::within) will be tried sooner or later.** So check
//!   that *all* numbers in there are safe, in all combinations, and not just the first ones. For
//!   gains, that means stable with some room. If the safe ones do not form a box, use a smaller box.
//! - Keep whatever protects the machine outside of it, such as limits of the actuator and an emergency stop.
//!   It must work with any numbers from here.
//! - End a trial early if it goes wrong, and give it a high cost. One such trial moves each number by its
//!   `size` at most.
//! - Start from numbers that work. It improves a controller, and does not find one.
//!
//! # A good trial
//!
//! - **The cost says all that you care about.** It will find gains that are great for the cost and terrible
//!   for the gearbox, unless you count how much the actuator does.
//! - **All trials are alike.** The same length, and the same task, such as a step of the target. Let the
//!   machine settle in between. What differs by chance is noise, and only makes it slower.
//! - **The numbers are few, and of a similar effect.** With `P` numbers, it needs about `P` times as many
//!   trials as somebody who can see the slope, because it cannot tell which of the changes helped. If
//!   gains can differ by a factor of 10, tune their logarithms.
//!
//! # How to choose `size` and `rate`
//!
//! 1. A `size` is the smallest change of that number that you would notice in the cost of a few
//!    trials. If it is too small, noise is all it sees, and the numbers wander about. If it is too large, it
//!    cannot settle, because what it tries is itself bad.
//! 2. Run about ten trials with a `rate` of 0. That changes nothing for good.
//! 3. Set `rate` to 0.1 divided by how much their costs scatter. Then a usual trial moves each number by a
//!    tenth of its `size`. If the cost keeps falling, try more. If it gets worse, take less.
//!
//! # What it cannot do
//!
//! - **It finds the next valley,** which may not be the deepest one.
//! - **It never stops.** Near the best numbers, it still moves by what the noise tells it. Less `rate`
//!   means less of that. When it is good enough, take [`best`](Tuner::best) and stop.
//! - **It cannot tell its own changes from others.** If the machine warms up, the average follows
//!   after some trials, see [`Tuner::with_memory`]. A cost that jumps a lot for another reason misleads it for as long.

use nalgebra::SVector;
use num_traits::float::FloatCore;

use crate::{
    Controller, Elapsed,
    format::Format,
    optimize::sampling::Noise,
    real::{Real, all_finite, real},
};

/// What a [`Tuner`] remembers. Save it to go on after a restart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct TunerState<S, const P: usize> {
    format: Format<1>,
    best: SVector<S, P>,
    /// What the present trial changes, in sizes: 1 or -1 for each number, or 0 in the first one.
    change: SVector<S, P>,
    /// The usual cost. `None` before the first one.
    usual: Option<S>,
    noise: Noise,
    trials: u32,
}

/// Improves `P` numbers from what each trial costs. See the [module docs](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuner<S, const P: usize> {
    size: SVector<S, P>,
    rate: S,
    memory: S,
    low: SVector<S, P>,
    high: SVector<S, P>,
    state: TunerState<S, P>,
}

impl<S: Real, const P: usize> Tuner<S, P> {
    /// Starts with numbers that work.
    ///
    /// Each trial changes every number by its `size`, up or down. After a trial that costs 1 more than
    /// usual, each of them moves by `rate` times its `size` the other way, but never by more than its
    /// `size`. The module docs say [how to choose them](self#how-to-choose-size-and-rate).
    ///
    /// # Panics
    ///
    /// If a number is not finite, a `size` is not above 0, or the `rate` is negative.
    pub fn new(start: SVector<S, P>, size: SVector<S, P>, rate: S) -> Self {
        assert!(all_finite(&start), "it must start somewhere");
        assert!(
            all_finite(&size) && size.iter().all(|size| *size > S::zero()),
            "it learns nothing without a change"
        );
        assert!(
            rate >= S::zero() && FloatCore::is_finite(rate),
            "the rate must be finite and not negative"
        );
        Self {
            size,
            rate,
            memory: real(10.0),
            low: SVector::repeat(-<S as FloatCore>::infinity()),
            high: SVector::repeat(<S as FloatCore>::infinity()),
            state: TunerState {
                format: Format,
                best: start,
                change: SVector::zeros(),
                usual: None,
                noise: Noise::new(0),
                trials: 0,
            },
        }
    }

    /// No trial will ever leave these limits. **Use this on every real machine.**
    ///
    /// [`best`](Self::best) stays one `size` away from them, so that there is room to try. If it started
    /// closer or outside, it is moved.
    ///
    /// # Panics
    ///
    /// If a limit is NaN, or if there is no room for a `size` on both sides.
    #[must_use]
    pub fn within(mut self, low: SVector<S, P>, high: SVector<S, P>) -> Self {
        let two = real::<S>(2.0);
        assert!(
            (0..P).all(|i| high[i] - low[i] >= self.size[i] * two),
            "there must be room for a change to both sides"
        );
        self.low = low;
        self.high = high;
        self.state.best = self.limited(self.state.best);
        self
    }

    /// Over about how many trials it averages, to know what a trial usually costs. (This is
    /// known as the baseline.) It is 10 unless you change it.
    ///
    /// Fewer follow a change of the machine faster, and more are less disturbed by noise.
    ///
    /// # Panics
    ///
    /// If it is below 1 or not finite.
    #[must_use]
    pub fn with_memory(mut self, trials: S) -> Self {
        assert!(
            trials >= S::one() && FloatCore::is_finite(trials),
            "it must remember at least one trial"
        );
        self.memory = trials;
        self
    }

    /// Other random changes.
    #[must_use]
    pub fn with_seed(mut self, seed: u32) -> Self {
        self.state.noise = Noise::new(seed);
        self
    }

    /// The numbers to use in the present trial. They stay the same until it [learns](Self::learn) how
    /// that went.
    ///
    /// The first trial uses the numbers that it starts with, to see what is usual.
    pub fn trial(&self) -> SVector<S, P> {
        let numbers = self.state.best + self.state.change.component_mul(&self.size);
        // They are within the limits already, but for the last digit.
        numbers.zip_zip_map(&self.low, &self.high, |x, low, high| {
            FloatCore::max(FloatCore::min(x, high), low)
        })
    }

    /// What the present trial cost, less is better. Returns the numbers for the next trial.
    ///
    /// `None` if the cost is NaN or infinite, or too large to compute with. Then it has learned nothing, and the trial is the same as
    /// before. If the trial went wrong, give a cost that is as high as that of a very bad one.
    pub fn learn(&mut self, cost: S) -> Option<SVector<S, P>> {
        if !FloatCore::is_finite(cost) {
            return None;
        }
        let TunerState {
            best,
            change,
            usual,
            noise,
            trials,
            ..
        } = &mut self.state;
        let before = usual.unwrap_or(cost);
        let mut surprise = cost - before;
        if !FloatCore::is_finite(surprise) {
            return None;
        }
        // One trial that went wrong must not count more than one that was just bad, neither now nor in the
        // average.
        if FloatCore::abs(surprise * self.rate) > S::one() {
            surprise = FloatCore::signum(surprise) / self.rate;
        }
        let moved = *best - change.component_mul(&self.size) * (surprise * self.rate);
        *usual = Some(before + surprise / self.memory);
        *change = SVector::from_fn(|_, _| noise.sign());
        *trials = trials.saturating_add(1);
        self.state.best = self.limited(moved);
        Some(self.trial())
    }

    /// The best numbers so far, without a change. They are a guess: it has only tried others close by.
    pub const fn best(&self) -> SVector<S, P> {
        self.state.best
    }

    /// What a trial has cost lately, on average. `None` before the first one.
    ///
    /// It is a bit more than what [`best`](Self::best) costs, because every trial changes something.
    pub const fn usual_cost(&self) -> Option<S> {
        self.state.usual
    }

    /// How many trials it has learned from.
    pub const fn trials(&self) -> u32 {
        self.state.trials
    }

    /// So that there is room for a change to both sides.
    fn limited(&self, numbers: SVector<S, P>) -> SVector<S, P> {
        SVector::from_fn(|i, _| {
            let (low, high) = (self.low[i] + self.size[i], self.high[i] - self.size[i]);
            FloatCore::max(FloatCore::min(numbers[i], high), low)
        })
    }
}

/// So that it can run like everything else: each step ends one trial and begins the next.
///
/// The time does not matter, as long as it makes sense.
impl<S: Real, const P: usize> Controller for Tuner<S, P> {
    type Scalar = S;
    /// What the last trial cost.
    type Input = S;
    /// The numbers for the next trial.
    type Output = SVector<S, P>;
    type State = TunerState<S, P>;

    fn step(&mut self, cost: &S, time: Elapsed<S>) -> Option<SVector<S, P>> {
        if !time.is_valid() {
            return None;
        }
        self.learn(*cost)
    }

    fn state(&self) -> TunerState<S, P> {
        self.state
    }

    /// Goes on from there. The limits still count, also if they are narrower now. A state with NaN in it
    /// is refused, and it stays as it was.
    fn restore(&mut self, state: TunerState<S, P>) {
        let is_known = |change: &S| {
            let size = FloatCore::abs(*change);
            size == S::one() || size == S::zero()
        };
        let makes_sense = all_finite(&state.best)
            && state.change.iter().all(is_known)
            && state.usual.is_none_or(FloatCore::is_finite);
        if makes_sense {
            self.state = state;
            self.state.best = self.limited(state.best);
        }
    }
}
