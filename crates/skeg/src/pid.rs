//! The classic: proportional, integral and derivative control.
//!
//! ```
//! use skeg::{Controller, Elapsed};
//! use skeg::pid::{Gains, Pid, Tracking};
//!
//! // A heater with 0 to 100 % power.
//! let gains = Gains { proportional: 8.0_f32, integral: 0.5, derivative: 0.0 };
//! let mut heater = Pid::new(gains, 0.0, 100.0);
//!
//! let reading = Tracking { target: 60.0, measured: 57.5 };
//! assert_eq!(heater.step(&reading, Elapsed::START), Some(20.0));
//! // Still too cold a second later, so it adds 0.5 % for each degree.
//! assert_eq!(heater.step(&reading, Elapsed::seconds(1.0)), Some(21.25));
//! ```
//!
//! # What it takes care of
//!
//! - **Limits.** While the output is at its limit, the integral stops growing in that direction.
//!   Otherwise it would build up while a motor already does all it can, and the motor would then
//!   overshoot for just as long. (This is known as anti-windup.) It also never grows beyond what the
//!   output can be, so that the other parts cannot hide how much it has built up.
//! - **Jumps of the target.** The derivative looks at the measurement only, so a new target does not
//!   kick the actuator.
//! - **New gains while it runs.** The output does not jump because of the integral, see
//!   [`Pid::set_gains`].
//! - **Uneven sampling.** It uses the real time between readings.
//! - **Readings that make no sense.** They give no output, and do no harm later.

use num_traits::float::FloatCore;

use crate::{Controller, Elapsed};

/// How strongly a [`Pid`] reacts. `U` is the unit of the output, and `E` that of the measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "postcard-schema", derive(postcard_schema::Schema))]
pub struct Gains<T> {
    /// To the present error, in U/E. Negative if a higher output lowers the measurement, as with a
    /// fan. All three need the same sign then.
    pub proportional: T,
    /// To the error so far, in U/E per second. It removes what is left of the error.
    pub integral: T,
    /// To the speed of the measurement, in U/E times seconds. It slows down before the target, and
    /// makes noise worse. See [`Pid::with_smoothing`].
    pub derivative: T,
}

/// Where something should be, and where it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "postcard-schema", derive(postcard_schema::Schema))]
pub struct Tracking<T> {
    /// Where it should be.
    pub target: T,
    /// Where it is.
    pub measured: T,
}

/// What a [`Pid`] remembers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PidState<T> {
    /// The integral's part of the output.
    integral: T,
    /// The derivative's part of the output.
    derivative: T,
    /// The last measurement.
    last: Option<T>,
}

/// A PID controller. See the [module docs](self).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct Pid<T> {
    gains: Gains<T>,
    low: T,
    high: T,
    smoothing: T,
    state: PidState<T>,
}

impl<T: FloatCore> Pid<T> {
    /// A controller whose output stays between `low` and `high`. Give it what the actuator can really
    /// do.
    ///
    /// # Panics
    ///
    /// If a gain is not finite, or if `low` is not below `high`.
    pub fn new(gains: Gains<T>, low: T, high: T) -> Self {
        assert!(low < high, "the lower limit must be below the upper one");
        let mut pid = Self {
            gains,
            low,
            high,
            smoothing: T::zero(),
            state: PidState {
                integral: T::zero(),
                derivative: T::zero(),
                last: None,
            },
        };
        pid.set_gains(gains);
        pid
    }

    /// Smooths the derivative over about this many seconds.
    ///
    /// The difference between two readings is mostly noise if they are close together. Take a tenth of
    /// the time in which the system reacts. 0 means no smoothing.
    ///
    /// # Panics
    ///
    /// If it is negative or not finite.
    #[must_use]
    pub fn with_smoothing(mut self, seconds: T) -> Self {
        assert!(
            seconds.is_finite() && seconds >= T::zero(),
            "a time must be finite and not negative"
        );
        self.smoothing = seconds;
        self
    }

    /// Changes the gains while it runs.
    ///
    /// What the integral has built up so far stays as it is, so a new integral gain causes no jump.
    ///
    /// # Panics
    ///
    /// If a gain is not finite.
    pub fn set_gains(&mut self, gains: Gains<T>) {
        let Gains {
            proportional,
            integral,
            derivative,
        } = gains;
        assert!(
            [proportional, integral, derivative]
                .iter()
                .all(|gain| gain.is_finite()),
            "gains must be finite"
        );
        self.gains = gains;
    }

    /// The present gains.
    pub const fn gains(&self) -> &Gains<T> {
        &self.gains
    }

    /// Forgets everything, as after switching it on.
    pub fn reset(&mut self) {
        self.state = PidState {
            integral: T::zero(),
            derivative: T::zero(),
            last: None,
        };
    }
}

impl<T: FloatCore> Controller for Pid<T> {
    type Scalar = T;
    type Input = Tracking<T>;
    type Output = T;
    type State = PidState<T>;

    fn step(&mut self, input: &Tracking<T>, time: Elapsed<T>) -> Option<T> {
        let Tracking { target, measured } = *input;
        if !(target.is_finite() && measured.is_finite() && time.is_valid()) {
            return None;
        }
        let dt = time.since_last;
        let error = target - measured;

        let mut derivative = self.state.derivative;
        if let Some(last) = self.state.last
            && dt > T::zero()
        {
            // An implicit step, which is stable however long `dt` is.
            let change = self.gains.derivative * (last - measured);
            derivative = (derivative * self.smoothing + change) / (self.smoothing + dt);
        }

        let growth = self.gains.integral * error * dt;
        let others = self.gains.proportional * error + derivative;
        let wanted = others + self.state.integral + growth;
        // It may always shrink, but it must not push further into a limit.
        let stuck =
            (wanted > self.high && growth > T::zero()) || (wanted < self.low && growth < T::zero());
        // Nor may it grow beyond what the output can be, or another part could hide how much has built up. It is not
        // pulled back if it is out there already, which would be a jump.
        let last = self.state.integral;
        let integral = if stuck {
            last
        } else if growth > T::zero() {
            (last + growth).min(self.high.max(last))
        } else {
            (last + growth).max(self.low.min(last))
        };
        let output = (others + integral).max(self.low).min(self.high);
        if !(output.is_finite() && integral.is_finite() && derivative.is_finite()) {
            return None;
        }
        self.state = PidState {
            integral,
            derivative,
            last: Some(measured),
        };
        Some(output)
    }

    fn state(&self) -> PidState<T> {
        self.state
    }

    fn restore(&mut self, state: PidState<T>) {
        self.state = state;
    }
}
