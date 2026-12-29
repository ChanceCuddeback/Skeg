/// Why something cannot be built or changed like this.
///
/// Most constructors panic if a number makes no sense, because it is usually a constant, and then that is a mistake in the
/// program. For a number that arrives while it runs, such as a gain over a cable, take the variant that begins with `try_`. It
/// returns this instead, and changes nothing.
///
/// ```
/// use skeg::{Invalid, pid::{Gains, Pid}};
///
/// let gains = Gains { proportional: 2.0, integral: 0.5, derivative: 0.0 };
/// let mut heater = Pid::new(gains, 0.0, 100.0);
///
/// // Somebody sent this.
/// let new = Gains { proportional: f32::NAN, ..gains };
/// assert_eq!(heater.try_set_gains(new), Err(Invalid::Gain));
/// // It goes on as before.
/// assert_eq!(heater.gains(), &gains);
/// ```
#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[non_exhaustive]
pub enum Invalid {
    /// A gain is NaN or infinite.
    #[error("gains must be finite")]
    Gain,
    /// A lower limit is not below the upper one, or one of them is NaN.
    #[error("the lower limit must be below the upper one")]
    Range,
    /// A limit is not above 0, or NaN.
    #[error("a limit must be above 0")]
    Limit,
    /// A time is NaN, infinite, or too short.
    #[error("a time must be finite and not negative, and a step must take some time")]
    Time,
    /// The cutoff of a filter does not fit its rate.
    #[error("the cutoff must be between 0 and half of the rate")]
    Cutoff,
    /// There is nothing to try things out with.
    #[error("a wiggle must have a finite size and frequency above 0")]
    Wiggle,
    /// There are too few readings to judge.
    #[error("a window needs at least two readings")]
    Window,
}
