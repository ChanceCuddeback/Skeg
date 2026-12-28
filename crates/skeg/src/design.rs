//! Finds the numbers for a controller and a filter: sampling, LQR and the steady Kalman gain.
//!
//! **Use `f64` here**, also if the result runs in `f32`. With `f32`, some gains come out many times too
//! large. Do it on a computer and copy the numbers, or once when the chip starts.
//!
//! **Design for the rate at which it runs.** A computer acts at intervals, and a gain that was
//! computed for a controller without a pause can make the system unstable. So [`sample`] the model
//! first.
//!
//! ```
//! use skeg::design::{self, DesignError};
//! use skeg::nalgebra::{Matrix1, Matrix2, Vector2};
//!
//! // A pendulum that stands on its head: angle and turning rate, driven by a motor.
//! let rates = Matrix2::new(0.0, 1.0, 9.81, 0.0);
//! let motor = Vector2::new(0.0, 1.0);
//! let dt = 0.01;
//! let model = design::sample(&rates, &motor, dt);
//!
//! // How much an error costs, and how much a command, for each second.
//! let error = Matrix2::from_diagonal(&Vector2::new(10.0, 1.0));
//! let effort = Matrix1::new(0.1);
//! let gain = design::lqr(&model, &(error * dt), &(effort * dt))?;
//!
//! assert!(!design::is_stable(&model.transition));
//! assert!(design::is_stable(&(model.transition - model.input * gain)));
//! # Ok::<(), DesignError>(())
//! ```

use nalgebra::SMatrix;
use num_traits::float::FloatCore;

use crate::real::{Real, real, symmetric};

/// Why there is no result.
#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[non_exhaustive]
pub enum DesignError {
    /// The numbers grow without end or stop making sense. Usually, something unstable is out of reach
    /// of the commands or invisible to the sensors, or a cost is not a valid one.
    #[error("no solution: something unstable is out of reach, or a cost or noise is not valid")]
    NoSolution,
    /// There is a solution, but the system would not come to rest with it. Usually, something does not
    /// settle by itself and costs nothing, so the controller does not care.
    #[error("the result would not be stable: something that does not settle has no cost or noise")]
    NotStable,
}

/// A system in steps of a fixed time: `next = transition * state + input * command`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampled<T, const N: usize, const M: usize> {
    /// How the state moves by itself in one step. `A` or `F` in textbooks.
    pub transition: SMatrix<T, N, N>,
    /// What a command that lasts for one step adds. `B` or `G` in textbooks.
    pub input: SMatrix<T, N, M>,
}

/// Turns `dx/dt = rates * x + input * command` into steps of `dt` seconds, during which the command
/// stays the same. It is exact, up to rounding.
///
/// If `rates * dt` is so large that the result overflows, that is infinite or NaN.
pub fn sample<T: Real, const N: usize, const M: usize>(
    rates: &SMatrix<T, N, N>,
    input: &SMatrix<T, N, M>,
    dt: T,
) -> Sampled<T, N, M> {
    let half = real::<T>(0.5);
    // Solve a short step with a Taylor series, then double it back up.
    let mut h = dt;
    let mut change = (rates * dt).abs().row_sum().max();
    let mut doublings = 0;
    while change > real(0.125) && doublings < 100 {
        h *= half;
        change *= half;
        doublings += 1;
    }
    let identity = SMatrix::<T, N, N>::identity();
    let (mut transition, mut sum) = (identity, identity * h);
    let (mut f, mut s) = (transition, sum);
    // The remainder after 12 terms is below the precision of `f64`.
    for k in 1..=12 {
        let k = real::<T>(f64::from(k));
        f = rates * f * (h / k);
        s = rates * s * (h / (k + T::one()));
        transition += f;
        sum += s;
    }
    for _ in 0..doublings {
        sum += transition * sum;
        transition *= transition;
    }
    Sampled {
        transition,
        input: sum * input,
    }
}

/// The best gain for [`StateFeedback`](crate::feedback::StateFeedback): an LQR for a sampled system.
///
/// It minimizes the sum of `x' * error * x + u' * effort * u` over all steps. `error` says how bad it
/// is to be off, and `effort` how expensive commands are. Only their ratio matters. To think in costs
/// per second, multiply both with `dt`. For steps that are short compared to how fast the system
/// reacts, that gives nearly the same as an LQR for continuous time.
///
/// # Errors
///
/// - [`DesignError::NoSolution`] if the commands cannot stabilize the system, or if `error` or `effort`
///   is not a valid cost: symmetric, `error` not negative and `effort` positive.
/// - [`DesignError::NotStable`] if something that does not settle has no cost.
#[doc(alias = "dlqr")]
pub fn lqr<T: Real, const N: usize, const M: usize>(
    system: &Sampled<T, N, M>,
    error: &SMatrix<T, N, N>,
    effort: &SMatrix<T, M, M>,
) -> Result<SMatrix<T, M, N>, DesignError> {
    let Sampled { transition, input } = system;
    let cost = riccati(transition, input, error, effort)?;
    let total = symmetric(effort + input.transpose() * cost * input);
    let gain = total
        .cholesky()
        .ok_or(DesignError::NoSolution)?
        .solve(&(input.transpose() * cost * transition));
    if is_stable(&(transition - input * gain)) {
        Ok(gain)
    } else {
        Err(DesignError::NotStable)
    }
}

/// What a [Kalman filter](crate::kalman::Kalman) settles at, if its sensors report at a fixed rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steady<T, const N: usize, const M: usize> {
    /// How much of the difference between a reading and its prediction to add to the state.
    pub gain: SMatrix<T, N, M>,
    /// The uncertainty just before a reading.
    pub before: SMatrix<T, N, N>,
    /// The uncertainty just after a reading.
    pub after: SMatrix<T, N, N>,
}

/// Where the uncertainty of a filter settles, before you build it.
///
/// Use it to find out which sensor is good enough. On a very small chip, you can also use the gain
/// directly instead of a whole filter.
///
/// `sensor` says how the reading follows from the state, `drift` is the covariance of the randomness
/// that enters in one step, and `noise` that of one reading.
///
/// # Errors
///
/// - [`DesignError::NoSolution`] if the sensors cannot see something unstable, or if a covariance is
///   not valid: symmetric, `drift` not negative and `noise` positive.
/// - [`DesignError::NotStable`] if something that does not settle has no randomness.
#[doc(alias = "dlqe")]
pub fn steady_kalman<T: Real, const N: usize, const M: usize>(
    transition: &SMatrix<T, N, N>,
    sensor: &SMatrix<T, M, N>,
    drift: &SMatrix<T, N, N>,
    noise: &SMatrix<T, M, M>,
) -> Result<Steady<T, N, M>, DesignError> {
    // The same equation as for the LQR, with everything transposed.
    let before = riccati(&transition.transpose(), &sensor.transpose(), drift, noise)?;
    let expected = symmetric(noise + sensor * before * sensor.transpose());
    let gain = expected
        .cholesky()
        .ok_or(DesignError::NoSolution)?
        .solve(&(sensor * before))
        .transpose();
    let kept = SMatrix::<T, N, N>::identity() - gain * sensor;
    if !is_stable(&(transition * kept)) {
        return Err(DesignError::NotStable);
    }
    let after = kept * before * kept.transpose() + gain * noise * gain.transpose();
    Ok(Steady {
        gain,
        before,
        after: symmetric(after),
    })
}

/// Whether `next = transition * state` comes to rest from any state.
///
/// A system that keeps swinging forever is not stable, but close to that limit, rounding decides.
#[must_use]
pub fn is_stable<T: Real, const N: usize>(transition: &SMatrix<T, N, N>) -> bool {
    let mut power = *transition;
    // After `k` squarings, this is what happens in `2^k` steps.
    for _ in 0..50 {
        let size = power.norm();
        if size < real(0.5) {
            return true;
        }
        if !FloatCore::is_finite(size) || size > real(1e15) {
            return false;
        }
        power *= power;
    }
    false
}

/// Solves `X = A' X A - A' X B (R + B' X B)⁻¹ B' X A + Q`.
///
/// Each round covers twice as many steps as the one before, so it takes about ten. (This is known as
/// the structure-preserving doubling algorithm.) It needs no matrix larger than the state.
fn riccati<T: Real, const N: usize, const M: usize>(
    a: &SMatrix<T, N, N>,
    b: &SMatrix<T, N, M>,
    q: &SMatrix<T, N, N>,
    r: &SMatrix<T, M, M>,
) -> Result<SMatrix<T, N, N>, DesignError> {
    let identity = SMatrix::<T, N, N>::identity();
    let tolerance = real::<T>(1e3) * <T as FloatCore>::epsilon();
    let inverse = r.cholesky().ok_or(DesignError::NoSolution)?.inverse();
    let mut ahead = *a;
    let mut reach = symmetric(b * inverse * b.transpose());
    let mut cost = symmetric(*q);
    // A cost is symmetric and not negative in any direction. What rounding does is neither.
    let slack = tolerance * q.norm();
    let is_lopsided = (q - q.transpose()).norm() > slack;
    let is_negative = slack > T::zero() && (cost + identity * slack).cholesky().is_none();
    if is_lopsided || is_negative {
        return Err(DesignError::NoSolution);
    }
    // 2^60 steps are longer than anything lasts.
    for _ in 0..60 {
        let Some(w) = (identity + reach * cost).try_inverse() else {
            return Err(DesignError::NoSolution);
        };
        let aw = ahead * w;
        let next = symmetric(cost + ahead.transpose() * cost * w * ahead);
        reach = symmetric(reach + aw * reach * ahead.transpose());
        ahead = aw * ahead;
        let (change, size) = ((next - cost).norm(), next.norm());
        cost = next;
        // Two infinities would pass for a result that no longer changes.
        if !FloatCore::is_finite(size) {
            return Err(DesignError::NoSolution);
        }
        if change <= tolerance * size {
            return Ok(cost);
        }
    }
    Err(DesignError::NoSolution)
}
