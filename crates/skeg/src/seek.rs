//! Finds the best setting without a model, by trying.
//!
//! An [`ExtremumSeeker`] wiggles its output a little and watches what that does to a score, such as the
//! power of a solar panel. If the score rises and falls with the wiggle, more is better. If it does the
//! opposite, less is better. (This is known as extremum-seeking control.)
//!
//! ```
//! use skeg::{Controller, Elapsed, seek::{ExtremumSeeker, Wiggle}};
//!
//! // The best voltage is 5, but nobody told the controller.
//! let power = |voltage: f32| 25.0 - (voltage - 5.0) * (voltage - 5.0);
//!
//! let wiggle = Wiggle { amplitude: 0.2, hertz: 10.0 };
//! let mut seeker = ExtremumSeeker::new(wiggle, 5.0, 0.0, 10.0).starting_at(1.0);
//! let mut voltage = 1.0;
//! for _ in 0..5000 {
//!     voltage = seeker.step(&power(voltage), Elapsed::seconds(0.001)).expect("a valid score");
//! }
//! assert!((seeker.best() - 5.0).abs() < 0.1);
//! ```
//!
//! # What it needs
//!
//! - **Three speeds that are far apart.** The system must settle much faster than the wiggle, and the
//!   wiggle must be much faster than the search. Otherwise, it can go the wrong way.
//! - **One hill.** It climbs to the nearest top, which may not be the highest.
//! - At least 10 steps for each wiggle.

use nalgebra::ComplexField;
use num_traits::float::FloatCore;

use crate::{
    Controller, Elapsed, Invalid,
    format::Format,
    real::{Real, real},
};

/// How to try things out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct Wiggle<T> {
    /// How far to each side, in the unit of the output. Large enough to be seen above the noise.
    pub amplitude: T,
    /// How often per second.
    pub hertz: T,
}

/// What an [`ExtremumSeeker`] remembers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SeekerState<T> {
    format: Format<1>,
    best: T,
    /// Where the wiggle is, in rad from 0 to 2π.
    phase: T,
    /// The average score. `None` before the first one.
    average: Option<T>,
}

/// Climbs to the output with the highest score. See the [module docs](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct ExtremumSeeker<T> {
    wiggle: Wiggle<T>,
    gain: T,
    low: T,
    high: T,
    state: SeekerState<T>,
}

impl<T: Real> ExtremumSeeker<T> {
    /// Looks for the best output between `low` and `high`. It starts in the middle.
    ///
    /// `gain` is how fast it moves. If the score is a parabola with the curvature `c`, the distance to
    /// the top shrinks at the rate `gain * amplitude * c / 2` per second. That should be at most a
    /// tenth of `hertz`. A negative gain looks for the lowest score.
    ///
    /// # Panics
    ///
    /// If the amplitude or the frequency is not finite and above 0, if the gain is not finite, or if `low` is not below `high`.
    pub fn new(wiggle: Wiggle<T>, gain: T, low: T, high: T) -> Self {
        Self::try_new(wiggle, gain, low, high).unwrap_or_else(|error| panic!("{error}"))
    }

    /// The same as [`new`](Self::new), for numbers that arrive while the program runs.
    ///
    /// # Errors
    ///
    /// [`Invalid::Wiggle`] if the amplitude or the frequency is not finite and above 0, [`Invalid::Gain`] if the gain is not finite, and
    /// [`Invalid::Range`] if `low` is not below `high`.
    pub fn try_new(wiggle: Wiggle<T>, gain: T, low: T, high: T) -> Result<Self, Invalid> {
        let is_size = |x: T| FloatCore::is_finite(x) && x > T::zero();
        if !(is_size(wiggle.amplitude) && is_size(wiggle.hertz)) {
            return Err(Invalid::Wiggle);
        }
        if !FloatCore::is_finite(gain) {
            return Err(Invalid::Gain);
        }
        // NaN is not below anything.
        let is_ordered = low < high;
        if !is_ordered {
            return Err(Invalid::Range);
        }
        Ok(Self {
            wiggle,
            gain,
            low,
            high,
            state: SeekerState {
                format: Format,
                best: (low + high) * real::<T>(0.5),
                phase: T::zero(),
                average: None,
            },
        })
    }

    /// Starts somewhere else. Values outside of the limits are moved to the nearest one.
    #[must_use]
    pub fn starting_at(mut self, output: T) -> Self {
        self.state.best = self.limit(output);
        self
    }

    /// The best output so far, without the wiggle.
    pub const fn best(&self) -> T {
        self.state.best
    }

    fn limit(&self, output: T) -> T {
        FloatCore::max(FloatCore::min(output, self.high), self.low)
    }
}

impl<T: Real> Controller for ExtremumSeeker<T> {
    type Scalar = T;
    /// The score of the last output.
    type Input = T;
    /// The next one to try. The wiggle is on top of the limits, so it can exceed them by the amplitude.
    type Output = T;
    type State = SeekerState<T>;

    fn step(&mut self, score: &T, time: Elapsed<T>) -> Option<T> {
        if !(FloatCore::is_finite(*score) && time.is_valid()) {
            return None;
        }
        let dt = time.since_last;
        let turn = T::two_pi();
        let speed = turn * self.wiggle.hertz;
        let SeekerState {
            best,
            phase,
            average,
            ..
        } = self.state;

        // What the last output did, compared to the average. That follows five times slower than the
        // wiggle, so that it does not take the wiggle for a change.
        let part = speed * dt * real(0.2);
        let last = average.unwrap_or(*score);
        let average = last + (*score - last) * (part / (T::one() + part));
        let effect = (*score - average) * ComplexField::sin(phase);
        let best = self.limit(best + self.gain * effect * dt);

        let phase = (phase + speed * dt) % turn;
        let output = best + self.wiggle.amplitude * ComplexField::sin(phase);
        if !FloatCore::is_finite(output) {
            return None;
        }
        self.state = SeekerState {
            format: Format,
            best,
            phase,
            average: Some(average),
        };
        Some(output)
    }

    fn state(&self) -> SeekerState<T> {
        self.state
    }

    fn restore(&mut self, state: SeekerState<T>) {
        self.state = state;
    }
}
