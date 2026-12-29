//! Digital filters for readings that come at a fixed rate.
//!
//! ```
//! use skeg::filter::{Band, butterworth};
//!
//! // Keeps what is slower than 20 Hz, for readings at 1 kHz.
//! let mut smooth = butterworth::<f32, 2>(Band::Low, 20.0, 1000.0);
//! # let mut last = None;
//! for _ in 0..200 {
//!     last = smooth.step(3.0);
//! }
//! assert!(last.is_some_and(|value| (value - 3.0).abs() < 1e-3));
//! ```
//!
//! **Every filter delays.** A low-pass delays slow signals by about `0.2 * order / cutoff` seconds, and
//! in a control loop, delay makes things swing. If you have a model of the motion, a
//! [Kalman filter](crate::kalman) smooths without that.
//!
//! **Only for a fixed rate.** If readings can be missing, use something that knows the time.

use nalgebra::ComplexField;
use num_traits::float::FloatCore;

use crate::{
    Invalid,
    real::{Real, real},
};

/// What a filter lets through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum Band {
    /// What is slower than the cutoff.
    Low,
    /// What is faster than the cutoff.
    High,
}

/// A small filter with a memory of two numbers. Larger ones are made of several, see [`Cascade`].
///
/// It computes `y = b0 x + b1 x₁ + b2 x₂ - a1 y₁ - a2 y₂`, where the index says how many readings ago.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct Biquad<T> {
    /// `b0`, `b1` and `b2`.
    pub forward: [T; 3],
    /// `a1` and `a2`. `a0` is 1.
    pub back: [T; 2],
}

impl<T: Real> Biquad<T> {
    /// What it multiplies a constant with in the end.
    pub fn gain_at_rest(&self) -> T {
        let [b0, b1, b2] = self.forward;
        let [a1, a2] = self.back;
        (b0 + b1 + b2) / (T::one() + a1 + a2)
    }
}

/// `S` small filters in a row, which make one of order `2 * S`.
///
/// One large filter would do the same on paper, but with `f32`, rounding can make it unstable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct Cascade<T, const S: usize> {
    sections: [Biquad<T>; S],
    /// What each section still has to add to its next two outputs.
    memory: [[T; 2]; S],
}

impl<T: Real, const S: usize> Cascade<T, S> {
    /// From sections that you computed yourself, for instance with `SciPy`. It starts with zeros.
    pub fn new(sections: [Biquad<T>; S]) -> Self {
        Self {
            sections,
            memory: [[T::zero(); 2]; S],
        }
    }

    /// The sections.
    pub const fn sections(&self) -> &[Biquad<T>; S] {
        &self.sections
    }

    /// Takes the next reading and gives the filtered one.
    ///
    /// `None` if the reading is NaN or infinite. It is left out then, because the filter would never get
    /// rid of it.
    pub fn step(&mut self, reading: T) -> Option<T> {
        if !FloatCore::is_finite(reading) {
            return None;
        }
        let mut value = reading;
        for (Biquad { forward, back }, memory) in self.sections.iter().zip(&mut self.memory) {
            let output = forward[0] * value + memory[0];
            memory[0] = forward[1] * value - back[0] * output + memory[1];
            memory[1] = forward[2] * value - back[1] * output;
            value = output;
        }
        Some(value)
    }

    /// Goes to where it would be if `reading` had come forever.
    ///
    /// Do this with the first reading. Otherwise, a low-pass climbs up from 0 at first, and a high-pass
    /// starts with a jump.
    pub fn settle(&mut self, reading: T) {
        let mut value = reading;
        for (section, memory) in self.sections.iter().zip(&mut self.memory) {
            let output = section.gain_at_rest() * value;
            memory[1] = section.forward[2] * value - section.back[1] * output;
            memory[0] = section.forward[1] * value - section.back[0] * output + memory[1];
            value = output;
        }
    }
}

/// A Butterworth filter of order `2 * S`: as flat as possible in what it lets through.
///
/// At `cutoff`, 71 % of the amplitude are left. Beyond that, a higher order drops faster and delays
/// more. Both frequencies are in Hz.
///
/// With `f32`, keep `cutoff` above a thousandth of `rate`. Below that, the numbers are too close to 1.
///
/// # Panics
///
/// If `cutoff` is not between 0 and half of `rate`, or if `rate` is not finite.
#[must_use]
pub fn butterworth<T: Real, const S: usize>(band: Band, cutoff: T, rate: T) -> Cascade<T, S> {
    try_butterworth(band, cutoff, rate).unwrap_or_else(|error| panic!("{error}"))
}

/// The same as [`butterworth`], for frequencies that arrive while the program runs.
///
/// # Errors
///
/// [`Invalid::Cutoff`] if `cutoff` is not between 0 and half of `rate`, or if `rate` is not finite.
pub fn try_butterworth<T: Real, const S: usize>(
    band: Band,
    cutoff: T,
    rate: T,
) -> Result<Cascade<T, S>, Invalid> {
    let (one, two) = (T::one(), real::<T>(2.0));
    if !(cutoff > T::zero() && cutoff < rate / two && FloatCore::is_finite(rate)) {
        return Err(Invalid::Cutoff);
    }
    let warped = ComplexField::tan(T::pi() * cutoff / rate);
    let square = warped * warped;
    let order = real::<T>(2.0 * S as f64);
    let sections = core::array::from_fn(|k| {
        // Where the poles are on their circle.
        let angle = T::pi() * real::<T>((2 * k + 1) as f64) / (order * two);
        let damping = two * ComplexField::sin(angle) * warped;
        let scale = one / (one + damping + square);
        let forward = match band {
            Band::Low => [square * scale, two * square * scale, square * scale],
            Band::High => [scale, -two * scale, scale],
        };
        Biquad {
            forward,
            back: [
                two * (square - one) * scale,
                (one - damping + square) * scale,
            ],
        }
    });
    Ok(Cascade::new(sections))
}
