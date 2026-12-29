//! Combine noisy sensors into one estimate, with an honest uncertainty.
//!
//! A [`Kalman`] filter is built from parts that you choose: a [`Motion`] model that says how the
//! state evolves, and a [`SensorModel`] per sensor that says what it measures and how noisy it is.
//!
//! ```
//! use skeg::{Controller, Either, Elapsed};
//! use skeg::kalman::{Estimate, Kalman, LinearMotion, ScalarSensor};
//! use skeg::nalgebra::{Matrix2, RowVector2, Vector2};
//!
//! // State: position in m and velocity in m/s. Accelerations are random, with a
//! // density of 0.5 m²/s³.
//! let motion = LinearMotion::constant_velocity(0.5_f32);
//! let sensors = (
//!     ScalarSensor::new(RowVector2::new(1.0, 0.0), 0.2), // position, 0.2 m noise
//!     ScalarSensor::new(RowVector2::new(0.0, 1.0), 0.05), // velocity, 0.05 m/s noise
//! );
//! // Start out ignorant: 0 m and 0 m/s, give or take 10.
//! let start = Estimate::new(Vector2::zeros(), Matrix2::identity() * 100.0);
//! let mut filter = Kalman::new(motion, sensors, start).with_gate(4.0);
//!
//! filter.step(&Either::First(3.0), Elapsed::START);
//! // 20 ms later.
//! let fused = filter.step(&Either::Second(1.0), Elapsed::seconds(0.02)).expect("a valid time");
//! let estimate = fused.estimate;
//! assert!((estimate.mean[0] - 3.02).abs() < 0.01);
//! assert!(estimate.sigma(1) < 0.051);
//! ```
//!
//! The filter has no clock. You say how much time has passed. `surf::control::Timed` does that for
//! you, from the timestamps of its readings.
//!
//! # Commands
//!
//! If you drive a motor, the filter should know about it. Otherwise it takes every push for noise and
//! lags behind. [`Actuated`] is a motion model that takes the present command into account.
//!
//! # Feed it raw readings
//!
//! The filter does not need its sensors to report at the same time. It moves the state to the exact
//! time of each reading. Interpolated or smoothed readings would harm it: they share the same noise,
//! and the filter would count them as fresh evidence each time and become overconfident.
//!
//! # What makes it valid
//!
//! - **Exact time steps.** [`LinearMotion`] solves the differential equation over the
//!   real gap between readings, for the noise as well. Splitting a gap in two changes
//!   nothing, so the result does not depend on sample rates or jitter.
//! - **Physical noise units.** Motion noise is a density, per second. It does not need
//!   retuning when a rate changes.
//! - **It can be checked.** Every output carries its [`Verdict::surprise`]. Averaged
//!   over time this equals the number of measured values if your noise figures are
//!   right. Well above means the filter is overconfident, well below that it is too
//!   cautious. [`Health`](crate::health::Health) does this for you while running.
//!
//! # What it assumes
//!
//! Noise is independent between readings, zero on average and roughly Gaussian. A
//! constant sensor bias is none of these. Add the bias to the state if another sensor
//! can reveal it.
//!
//! # Timing errors
//!
//! If [`Elapsed::give_or_take`] states a timing error, the filter takes it into
//! account. It assumes the worst: that all timestamps of one sensor are off by the same
//! unknown share of the stated error, for good. That is how clock offsets and latencies
//! behave. Such an error does not average out, so the uncertainty stops shrinking at the
//! level that the timing allows. (This is known as a Schmidt-Kalman filter.) It costs
//! extra work only for readings that state an error.
//!
//! # Orientations
//!
//! The state is a vector unless you say something else. An orientation is not one, but it can be a state as
//! well, on its own or together with a vector: implement [`Manifold`] for it. The covariance is then about
//! the [steps](Manifold::minus) that lead from the estimate to the true state. (This is known as an
//! error-state or multiplicative Kalman filter.)
//!
//! Such models are never linear, so write a [`Motion`] and a [`SensorModel`] of your own.

use nalgebra::{RowSVector, SMatrix, SVector};
use num_traits::float::FloatCore;

use crate::{
    Controller, Either, Elapsed, Uncertain,
    format::Format,
    manifold::Manifold,
    real::{Real, real, symmetric},
    root,
};

/// What is known about a state.
///
/// `X` is the type of the state, and `N` how many numbers a [step](Manifold) between two states has. For a
/// vector, that is its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize, X: serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>, X: serde::Deserialize<'de>"
    ))
)]
pub struct Estimate<T, const N: usize, X = SVector<T, N>> {
    /// The most likely state.
    pub mean: X,
    /// How uncertain it is, and how the errors are related. An error is the step from the mean to the true
    /// state.
    pub covariance: SMatrix<T, N, N>,
}

impl<T: Real, const N: usize, X: Manifold<T, N>> Estimate<T, N, X> {
    /// An estimate with a symmetric, positive definite covariance.
    ///
    /// For a starting point, be generous with the uncertainty. Claiming too much
    /// certainty makes the filter ignore good readings, while claiming too little only
    /// costs it a few readings to settle.
    pub const fn new(mean: X, covariance: SMatrix<T, N, N>) -> Self {
        Self { mean, covariance }
    }

    /// The standard deviation of one element, or of one number of the step to the true state.
    ///
    /// # Panics
    ///
    /// If `index` is not below `N`.
    pub fn sigma(&self, index: usize) -> T {
        nalgebra::ComplexField::sqrt(self.covariance[(index, index)])
    }
}

impl<T: Real, const N: usize> Estimate<T, N> {
    /// One element with its uncertainty, ready for a decision.
    ///
    /// # Panics
    ///
    /// If `index` is not below `N`.
    pub fn element(&self, index: usize) -> Uncertain<T> {
        Uncertain {
            value: self.mean[index],
            sigma: self.sigma(index),
        }
    }

    /// A weighted sum of the state with its uncertainty, for instance the difference
    /// between two elements. Accounts for how their errors are related.
    pub fn weighted(&self, weights: &RowSVector<T, N>) -> Uncertain<T> {
        let variance = (weights * self.covariance).dot(weights);
        Uncertain {
            value: weights.dot(&self.mean.transpose()),
            sigma: nalgebra::ComplexField::sqrt(FloatCore::max(variance, T::zero())),
        }
    }
}

/// An [`Estimate`] that also knows the square root of its covariance.
///
/// If one thing is known a thousand times better than another, their variances differ by a million. `f32` cannot hold
/// both in the same matrix for long: rounding errors add up until the filter is wrong and sure of it. The root only
/// differs by a thousand. So a filter that runs for more than a few steps has to keep this and not the `Estimate`.
/// [`Kalman`] does. (This is known as a square-root filter.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize, X: serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>, X: serde::Deserialize<'de>"
    ))
)]
#[doc(alias = "square root")]
pub struct RootEstimate<T, const N: usize, X = SVector<T, N>> {
    estimate: Estimate<T, N, X>,
    /// Lower triangular. `root * root'` is the covariance.
    root: SMatrix<T, N, N>,
}

impl<T: Real, const N: usize, X: Copy> RootEstimate<T, N, X> {
    /// The covariance may be 0 in some directions. That means that these are exactly known.
    pub fn new(estimate: Estimate<T, N, X>) -> Self {
        Self {
            root: root::root(&estimate.covariance),
            estimate,
        }
    }

    pub(crate) fn from_root(mean: X, root: SMatrix<T, N, N>) -> Self {
        Self {
            estimate: Estimate {
                mean,
                covariance: root::square(&root),
            },
            root,
        }
    }

    /// The estimate itself.
    pub const fn estimate(&self) -> &Estimate<T, N, X> {
        &self.estimate
    }

    /// A lower triangular matrix. Times its transpose, it is the covariance.
    pub const fn root(&self) -> &SMatrix<T, N, N> {
        &self.root
    }

    /// What is known after a [`Step`] of the state.
    #[must_use]
    pub fn moved(&self, step: &Step<T, N, X>) -> Self {
        let root = root::sum(
            root::product(&step.transition, &self.root),
            root::root(&step.noise),
        );
        Self::from_root(step.state, root)
    }
}

/// How a state changes over a time step. See [`Motion`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step<T, const N: usize, X = SVector<T, N>> {
    /// The expected new state.
    pub state: X,
    /// How the new state responds to small changes in the old one (the Jacobian).
    ///
    /// If the state is not a vector: a small step `e` from the old state becomes the step `transition * e`
    /// from the new one.
    pub transition: SMatrix<T, N, N>,
    /// Covariance of the randomness that entered during the step. It is about steps from the new state.
    pub noise: SMatrix<T, N, N>,
}

/// How the state evolves.
///
/// Use [`LinearMotion`] or [`Actuated`] if you can. Implement this yourself for nonlinear physics,
/// which makes the filter an extended Kalman filter.
pub trait Motion<T, const N: usize, X = SVector<T, N>> {
    /// Moves `state` forward by `dt` seconds.
    fn step(&self, state: &X, dt: T) -> Step<T, N, X>;
}

/// Motion that follows `dx/dt = rates * x + drive + noise`.
///
/// That covers drifting offsets, constant velocity, springs, and heat or charge
/// leaking away. Steps of any length are solved exactly, up to rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearMotion<T, const N: usize> {
    rates: SMatrix<T, N, N>,
    drive: SVector<T, N>,
    density: SMatrix<T, N, N>,
}

impl<T: Real, const N: usize> LinearMotion<T, N> {
    /// `rates` is per second. `density` is how fast random influences add variance, in
    /// units of the state squared per second. It must be symmetric.
    pub fn new(rates: SMatrix<T, N, N>, density: SMatrix<T, N, N>) -> Self {
        Self {
            rates,
            drive: SVector::zeros(),
            density,
        }
    }

    /// Adds a constant known influence per second, such as gravity.
    #[must_use]
    pub const fn with_drive(mut self, drive: SVector<T, N>) -> Self {
        self.drive = drive;
        self
    }
}

impl<T: Real> LinearMotion<T, 1> {
    /// A quantity that drifts at random, such as a temperature or a sensor bias.
    ///
    /// After `t` seconds without readings its variance has grown by `density * t`.
    pub fn random_walk(density: T) -> Self {
        Self::new(SMatrix::zeros(), SMatrix::from_element(density))
    }
}

impl<T: Real> LinearMotion<T, 2> {
    /// A position and its velocity, disturbed by random acceleration.
    ///
    /// After `t` seconds the velocity's variance has grown by `density * t`. For
    /// accelerations of about `a` that last about `t` seconds, start with `a² * t`.
    pub fn constant_velocity(density: T) -> Self {
        let (zero, one) = (T::zero(), T::one());
        Self::new(
            SMatrix::<T, 2, 2>::new(zero, one, zero, zero),
            SMatrix::<T, 2, 2>::new(zero, zero, zero, density),
        )
    }
}

impl<T: Real, const N: usize> Motion<T, N> for LinearMotion<T, N> {
    fn step(&self, state: &SVector<T, N>, dt: T) -> Step<T, N> {
        // Solve a short step with a Taylor series, then double it back up. For the
        // series to converge fast, the state must barely change in the short step.
        let half = real::<T>(0.5);
        let size = (self.rates * dt).abs();
        let speed = nalgebra::RealField::max(size.row_sum().max(), size.column_sum().max());
        let (mut h, mut change, mut doublings) = (dt, speed, 0);
        while change > real(0.125) && doublings < 100 {
            h *= half;
            change *= half;
            doublings += 1;
        }

        let mut transition = SMatrix::<T, N, N>::identity();
        let mut noise = self.density * h;
        let mut drive = self.drive * h;
        let (mut f, mut q, mut d) = (transition, noise, drive);
        // The remainder after 12 terms is below the precision of `f64`.
        for k in 1..=12 {
            let k = real::<T>(f64::from(k));
            let next = k + T::one();
            f = self.rates * f * (h / k);
            let grown = self.rates * q;
            q = (grown + grown.transpose()) * (h / next);
            d = self.rates * d * (h / next);
            transition += f;
            noise += q;
            drive += d;
            // Simple models are exact after a few terms.
            if f.iter()
                .chain(q.iter())
                .chain(d.iter())
                .all(num_traits::Zero::is_zero)
            {
                break;
            }
        }
        for _ in 0..doublings {
            noise += transition * noise * transition.transpose();
            drive += transition * drive;
            transition *= transition;
        }
        Step {
            state: transition * state + drive,
            transition,
            noise,
        }
    }
}

/// Linear motion that is also driven by `M` commands, such as the force of a motor.
///
/// It follows `dx/dt = rates * x + input * command + drive + noise`. The command is taken to stay the
/// same until you [change](Self::set_command) it, which is what a motor driver does.
///
/// ```
/// use skeg::{Controller, Elapsed};
/// use skeg::kalman::{Actuated, Estimate, Kalman, LinearMotion, ScalarSensor};
/// use skeg::nalgebra::{Matrix2, RowVector2, Vector1, Vector2};
///
/// // A cart of 2 kg: position and velocity. A force changes the velocity.
/// let cart = Actuated::new(LinearMotion::constant_velocity(0.01_f32), Vector2::new(0.0, 0.5));
/// let position = ScalarSensor::new(RowVector2::new(1.0, 0.0), 0.01);
/// let start = Estimate::new(Vector2::zeros(), Matrix2::identity() * 1e-4);
/// let mut filter = Kalman::new(cart, position, start);
/// filter.step(&0.0, Elapsed::START);
///
/// // 4 N from now on. After a second, it moves with 2 m/s.
/// filter.motion_mut().set_command(Vector1::new(4.0));
/// assert!((filter.predict(1.0).mean[1] - 2.0).abs() < 0.01);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Actuated<T, const N: usize, const M: usize> {
    motion: LinearMotion<T, N>,
    input: SMatrix<T, N, M>,
    command: SVector<T, M>,
}

impl<T: Real, const N: usize, const M: usize> Actuated<T, N, M> {
    /// `input` says how fast each command changes each element of the state, per second. It is the
    /// matrix `B` in textbooks. The command is 0 at first.
    pub fn new(motion: LinearMotion<T, N>, input: SMatrix<T, N, M>) -> Self {
        Self {
            motion,
            input,
            command: SVector::zeros(),
        }
    }

    /// What counts from the last reading on. Give it what really reaches the actuator, after any limit.
    pub const fn set_command(&mut self, command: SVector<T, M>) {
        self.command = command;
    }

    /// The present command.
    pub const fn command(&self) -> &SVector<T, M> {
        &self.command
    }
}

impl<T: Real, const N: usize, const M: usize> Motion<T, N> for Actuated<T, N, M> {
    fn step(&self, state: &SVector<T, N>, dt: T) -> Step<T, N> {
        let drive = self.motion.drive + self.input * self.command;
        self.motion.with_drive(drive).step(state, dt)
    }
}

/// How well a reading fitted the prediction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Verdict<T> {
    /// Which sensor it came from, counting from 0 in the order the models are written.
    pub sensor: usize,
    /// Whether the reading was used. If not, the estimate is a pure prediction.
    pub accepted: bool,
    /// The squared distance between reading and prediction, relative to its expected
    /// size (also called NIS). It averages `values` in a filter with correct noise
    /// figures. Infinite for a reading that makes no sense, such as NaN.
    pub surprise: T,
    /// Which way the reading was off, relative to its expected size. Positive means that
    /// it was higher than predicted. In a filter with correct noise figures it averages 0
    /// with a standard deviation of 1. For readings of several numbers it combines them
    /// all, so its sign has no simple meaning.
    pub lean: T,
    /// How many numbers the reading had.
    pub values: usize,
}

/// The filter's output after a reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize, X: serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>, X: serde::Deserialize<'de>"
    ))
)]
pub struct Fused<T, const N: usize, X = SVector<T, N>> {
    /// The state at the time of the reading.
    pub estimate: Estimate<T, N, X>,
    /// How the reading was judged.
    pub verdict: Verdict<T>,
}

/// How the errors of the estimate are tied to errors that a sensor repeats in every
/// reading. This is what stops the filter from averaging them away.
pub trait Shared<T, const N: usize>: Copy + core::fmt::Debug + Default {
    /// Applies a linear change of the state's error.
    fn transform(&mut self, change: &SMatrix<T, N, N>);
}

/// The [`Shared`] error of a single sensor: its timing offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Offset<T, const N: usize>(
    /// Covariance between the state and the offset, as a share of the stated error.
    SVector<T, N>,
);

impl<T: Real, const N: usize> Default for Offset<T, N> {
    fn default() -> Self {
        Self(SVector::zeros())
    }
}

impl<T: Real, const N: usize> Shared<T, N> for Offset<T, N> {
    fn transform(&mut self, change: &SMatrix<T, N, N>) {
        self.0 = change * self.0;
    }
}

impl<T, const N: usize, A: Shared<T, N>, B: Shared<T, N>> Shared<T, N> for (A, B) {
    fn transform(&mut self, change: &SMatrix<T, N, N>) {
        self.0.transform(change);
        self.1.transform(change);
    }
}

/// How the state changes over the largest possible timing error.
#[derive(Clone, Copy, Debug)]
struct Slip<T, const N: usize> {
    /// The expected change.
    shift: SVector<T, N>,
    /// Covariance of the part that cannot be foreseen: from not knowing the state's rate
    /// of change exactly, and from randomness during that time.
    spread: SMatrix<T, N, N>,
}

/// What is expected just before a reading is used. See [`SensorModel`].
#[derive(Clone, Copy, Debug)]
pub struct Prediction<'a, T, const N: usize, X = SVector<T, N>> {
    estimate: &'a Estimate<T, N, X>,
    root: SMatrix<T, N, N>,
    /// `None` if the time is exact.
    slip: Option<Slip<T, N>>,
    gate: Option<T>,
    /// How many elements of the state a reading may change. Those after it keep their value and
    /// their uncertainty, but the filter still knows that their errors affect the others.
    open: usize,
}

/// The result of [`Prediction::correct`], for a [`SensorModel`] to return.
#[derive(Clone, Copy, Debug)]
pub struct Correction<T, const N: usize, X = SVector<T, N>> {
    fused: Fused<T, N, X>,
    root: SMatrix<T, N, N>,
    /// How the correction changed the state's previous error.
    kept: SMatrix<T, N, N>,
}

impl<T, const N: usize, X> Correction<T, N, X> {
    /// The new estimate, and how the reading was judged.
    pub const fn fused(&self) -> &Fused<T, N, X> {
        &self.fused
    }
}

impl<T: Copy, const N: usize, X: Copy> Correction<T, N, X> {
    /// The new estimate with its [root](RootEstimate), for a filter of your own that goes on with it.
    pub const fn known(&self) -> RootEstimate<T, N, X> {
        RootEstimate {
            estimate: self.fused.estimate,
            root: self.root,
        }
    }
}

/// The variance of an unknown share between -1 and 1 of the stated timing error.
fn share<T: Real>() -> T {
    real(1.0 / 3.0)
}

impl<'a, T: Real, const N: usize, X: Manifold<T, N>> Prediction<'a, T, N, X> {
    /// For a reading whose timestamp is exact, and that is never rejected as a glitch.
    ///
    /// For a single correction. If your filter goes on from there, use [`from_root`](Self::from_root), or `f32` may
    /// not be precise enough. [`Kalman`] makes its predictions itself.
    pub fn on_time(estimate: &'a Estimate<T, N, X>) -> Self {
        Self::exact(estimate, root::root(&estimate.covariance))
    }

    /// Like [`on_time`](Self::on_time), for filters of your own that keep the [root](Correction::known).
    pub fn from_root(known: &'a RootEstimate<T, N, X>) -> Self {
        Self::exact(&known.estimate, known.root)
    }

    fn exact(estimate: &'a Estimate<T, N, X>, root: SMatrix<T, N, N>) -> Self {
        Self {
            estimate,
            root,
            slip: None,
            gate: None,
            open: N,
        }
    }

    /// Lets the reading change only the first `open` elements of the state.
    ///
    /// Do not cut an orientation in two. Its three angles belong together.
    #[must_use]
    pub const fn only(mut self, open: usize) -> Self {
        self.open = open;
        self
    }

    /// Rejects readings that are further off than this many sigmas, if there is a limit.
    #[must_use]
    pub const fn with_gate(mut self, sigmas: Option<T>) -> Self {
        self.gate = sigmas;
        self
    }

    /// The expected state. Linearize around this.
    pub const fn state(&self) -> &X {
        &self.estimate.mean
    }

    /// Corrects the prediction with a reading of `M` numbers.
    ///
    /// - `residual`: the reading minus what `state` predicts. Wrap it if it is an angle.
    /// - `jacobian`: how the reading responds to small changes in the state.
    /// - `noise`: the reading's covariance.
    /// - `offset`: passed in from [`SensorModel::update`].
    pub fn correct<const M: usize>(
        self,
        residual: SVector<T, M>,
        jacobian: SMatrix<T, M, N>,
        noise: SMatrix<T, M, M>,
        offset: &mut Offset<T, N>,
    ) -> Correction<T, N, X> {
        let mean = self.estimate.mean;
        let reject = |surprise| Correction {
            fused: Fused {
                estimate: *self.estimate,
                verdict: Verdict {
                    sensor: 0,
                    accepted: false,
                    surprise,
                    lean: T::zero(),
                    values: M,
                },
            },
            root: self.root,
            kept: SMatrix::identity(),
        };

        // The reading is `jacobian * state + push * share + noise`, where the share of the
        // timing error is unknown, never changes and is never estimated.
        let (mut push, mut noise) = (SVector::<T, M>::zeros(), noise);
        let seen = root::product(&jacobian, &self.root);
        let mut shared = root::product(&self.root, &seen.transpose()).transpose();
        let mut expected = seen * seen.transpose();
        if let Some(slip) = &self.slip {
            push = jacobian * slip.shift;
            noise += jacobian * slip.spread * jacobian.transpose();
            shared += push * offset.0.transpose();
            let tied = jacobian * offset.0;
            expected += push * tied.transpose() + (tied + push * share::<T>()) * push.transpose();
        }
        expected += noise;
        // Fails if the noise or the covariance is not a valid one, or contains NaN.
        let Some(expected) = symmetric(expected).cholesky() else {
            return reject(T::infinity());
        };
        // In units where a normal reading has independent errors of size 1.
        let Some(scaled) = expected.l().solve_lower_triangular(&residual) else {
            return reject(T::infinity());
        };
        let surprise = scaled.norm_squared();
        if !FloatCore::is_finite(surprise) {
            return reject(T::infinity());
        }
        let lean = scaled.sum() / nalgebra::ComplexField::sqrt(real::<T>(M as f64));
        if self.gate.is_some_and(|sigmas| surprise > limit(sigmas, M)) {
            let mut rejected = reject(surprise);
            rejected.fused.verdict.lean = lean;
            return rejected;
        }

        let mut gain = expected.solve(&shared).transpose();
        for row in self.open..N {
            gain.row_mut(row).fill(T::zero());
        }
        let back = -gain;
        let mut kept = SMatrix::<T, N, N>::identity();
        root::add(&mut kept, &back, &jacobian);
        // The same as `kept * root`. But that one rounds the same way each time, and in the long run, what was never
        // measured would seem to become known.
        let mut root = self.root;
        root::add(&mut root, &back, &seen);
        let step = gain * residual;
        if !X::FLAT {
            // Errors are steps from the mean, which moves now. So they have to be seen from there.
            mean.carry(&step, &mut gain);
            mean.carry(&step, &mut kept);
            mean.carry(&step, &mut root);
        }
        // The new error is `kept * error - gain * noise - pushed * share`. Each of them gets into the root on its own, and
        // nothing is ever subtracted from a variance. (This is the Joseph form, for roots.) It holds for any gain.
        let noisy = gain * root::root(&noise);
        let pushed = gain * push;
        let tied = kept * offset.0;
        if push != SVector::<T, M>::zeros() {
            // The error has a part that comes with the share, and one that does not.
            let part = root::solve(&self.root, offset.0);
            root -= pushed * part.transpose();
            let alone = FloatCore::max(share::<T>() - part.norm_squared(), T::zero());
            root = root::sum(root, pushed * nalgebra::ComplexField::sqrt(alone));
        }
        let root = root::sum(root, noisy);
        offset.0 = tied - pushed * share::<T>();
        Correction {
            fused: Fused {
                estimate: Estimate {
                    mean: mean.plus(&step),
                    covariance: root::square(&root),
                },
                verdict: Verdict {
                    sensor: 0,
                    accepted: true,
                    surprise,
                    lean,
                    values: M,
                },
            },
            root,
            kept,
        }
    }
}

/// The surprise that is too much for `values` numbers, to judge readings in a filter of your own.
///
/// `values` Gaussian numbers exceed it as rarely as one Gaussian number exceeds `sigmas` on one side
/// (Wilson and Hilferty's approximation, which is within 3 % for `sigmas` up to 3).
pub fn limit<T: Real>(sigmas: T, values: usize) -> T {
    let n = real::<T>(values as f64);
    let spread = real::<T>(2.0 / 9.0) / n;
    let root = T::one() - spread + sigmas * nalgebra::ComplexField::sqrt(spread);
    n * root * root * root
}

/// What a sensor measures, and how well.
///
/// Use [`ScalarSensor`] or [`LinearSensor`] if the reading is a weighted sum of the
/// state. Implement this for anything else, such as a distance or a bearing: work out
/// the residual and the Jacobian, and pass them to [`Prediction::correct`].
///
/// A pair of models handles a pair of sensors, whose readings come as [`Either`]. Nest pairs for more.
pub trait SensorModel<T, const N: usize, X = SVector<T, N>> {
    /// What the sensor reports.
    type Value;

    /// Errors that repeat in every reading. Use [`Offset`].
    type Shared: Shared<T, N>;

    /// How many sensors this describes. Leave it at 1 for your own model.
    const SENSORS: usize = 1;

    /// Corrects the prediction with a reading.
    fn update(
        &self,
        value: &Self::Value,
        prediction: Prediction<'_, T, N, X>,
        shared: &mut Self::Shared,
    ) -> Correction<T, N, X>;
}

/// A sensor that reports one number: a weighted sum of the state, plus noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarSensor<T, const N: usize> {
    weights: RowSVector<T, N>,
    variance: T,
}

impl<T: Real, const N: usize> ScalarSensor<T, N> {
    /// `sigma` is the noise's standard deviation, in the unit of the reading. Measure it
    /// by logging the sensor at rest.
    pub fn new(weights: RowSVector<T, N>, sigma: T) -> Self {
        Self {
            weights,
            variance: sigma * sigma,
        }
    }
}

impl<T: Real, const N: usize> SensorModel<T, N> for ScalarSensor<T, N> {
    type Value = T;
    type Shared = Offset<T, N>;

    fn update(
        &self,
        value: &T,
        prediction: Prediction<'_, T, N>,
        shared: &mut Offset<T, N>,
    ) -> Correction<T, N> {
        let residual = SVector::<T, 1>::new(*value) - self.weights * prediction.state();
        let noise = SMatrix::from_element(self.variance);
        prediction.correct(residual, self.weights, noise, shared)
    }
}

/// A sensor that reports `M` numbers at once, each a weighted sum of the state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearSensor<T, const N: usize, const M: usize> {
    weights: SMatrix<T, M, N>,
    noise: SMatrix<T, M, M>,
}

impl<T: Real, const N: usize, const M: usize> LinearSensor<T, N, M> {
    /// `noise` is the covariance of one reading. It must be symmetric and positive
    /// definite.
    pub const fn new(weights: SMatrix<T, M, N>, noise: SMatrix<T, M, M>) -> Self {
        Self { weights, noise }
    }
}

impl<T: Real, const N: usize, const M: usize> SensorModel<T, N> for LinearSensor<T, N, M> {
    type Value = SVector<T, M>;
    type Shared = Offset<T, N>;

    fn update(
        &self,
        value: &Self::Value,
        prediction: Prediction<'_, T, N>,
        shared: &mut Offset<T, N>,
    ) -> Correction<T, N> {
        let residual = value - self.weights * prediction.state();
        prediction.correct(residual, self.weights, self.noise, shared)
    }
}

impl<T, const N: usize, X, A, B> SensorModel<T, N, X> for (A, B)
where
    A: SensorModel<T, N, X>,
    B: SensorModel<T, N, X>,
{
    type Value = Either<A::Value, B::Value>;
    type Shared = (A::Shared, B::Shared);

    const SENSORS: usize = A::SENSORS + B::SENSORS;

    fn update(
        &self,
        value: &Self::Value,
        prediction: Prediction<'_, T, N, X>,
        shared: &mut Self::Shared,
    ) -> Correction<T, N, X> {
        // Correcting the state with one sensor also changes how its error relates to the
        // offsets of the others.
        match value {
            Either::First(value) => {
                let correction = self.0.update(value, prediction, &mut shared.0);
                shared.1.transform(&correction.kept);
                correction
            }
            Either::Second(value) => {
                let mut correction = self.1.update(value, prediction, &mut shared.1);
                shared.0.transform(&correction.kept);
                correction.fused.verdict.sensor += A::SENSORS;
                correction
            }
        }
    }
}

/// What a [`Kalman`] filter remembers. `S` is what its sensors [share](SensorModel::Shared).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize, \
            S: serde::Serialize, X: serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>, \
            S: serde::Deserialize<'de>, X: serde::Deserialize<'de>"
    ))
)]
pub struct KalmanState<T, const N: usize, S, X = SVector<T, N>> {
    format: Format<1>,
    pub(crate) known: RootEstimate<T, N, X>,
    pub(crate) shared: S,
}

/// A Kalman filter. See the [module docs](self).
///
/// Readings must come in the order in which they were taken.
///
/// `P` is the [`Motion`], `S` the [sensors](SensorModel), and `X` the [state](Manifold), a vector of `N`
/// numbers unless you say something else.
#[derive(Clone, Copy, Debug)]
pub struct Kalman<T, const N: usize, P, S: SensorModel<T, N, X>, X = SVector<T, N>> {
    motion: P,
    sensors: S,
    known: RootEstimate<T, N, X>,
    shared: S::Shared,
    gate: Option<T>,
}

impl<T: Real, const N: usize, P, S: SensorModel<T, N, X>, X> Kalman<T, N, P, S, X> {
    /// The estimate after the last reading.
    pub const fn estimate(&self) -> &Estimate<T, N, X> {
        &self.known.estimate
    }

    /// The motion model.
    pub const fn motion(&self) -> &P {
        &self.motion
    }

    /// The motion model, to change it from the last reading on, for instance with a new
    /// [command](Actuated::set_command).
    pub const fn motion_mut(&mut self) -> &mut P {
        &mut self.motion
    }

    /// What the filter remembers of the errors that its sensors repeat.
    pub const fn shared(&self) -> &S::Shared {
        &self.shared
    }
}

impl<T, const N: usize, P, S, X> Kalman<T, N, P, S, X>
where
    T: Real,
    P: Motion<T, N, X>,
    S: SensorModel<T, N, X>,
    X: Manifold<T, N>,
{
    /// `start` is what you know at the time of the first reading.
    pub fn new(motion: P, sensors: S, start: Estimate<T, N, X>) -> Self {
        Self {
            motion,
            sensors,
            known: RootEstimate::new(start),
            shared: S::Shared::default(),
            gate: None,
        }
    }

    /// Ignores readings that are too far off to be noise, such as glitches.
    ///
    /// `sigmas` sets how far. A good reading is rejected about 1 time in 740 at 3, and 1
    /// in 30 000 at 4.
    ///
    /// A gate cannot tell a bad sensor from a filter that is wrong itself. While readings
    /// are being rejected the uncertainty keeps growing, so the filter does open up again,
    /// but slowly: when it is off by `e`, only once the variance reaches about
    /// `(e / sigmas)²`. If you see a long run of rejections in [`Verdict::accepted`] and
    /// cannot wait, start a new filter. Without motion noise it never opens up.
    #[must_use]
    pub const fn with_gate(mut self, sigmas: T) -> Self {
        self.gate = Some(sigmas);
        self
    }

    /// The estimate `dt` seconds after the last reading, without any new one.
    ///
    /// Use it to look ahead, for instance to make up for an actuator's delay.
    pub fn predict(&self, dt: T) -> Estimate<T, N, X> {
        self.advance(dt).0.estimate
    }

    /// Uses a reading, and says what is known at its time. The time has to be valid.
    pub(crate) fn fuse(&mut self, value: &S::Value, time: Elapsed<T>) -> Fused<T, N, X> {
        let (known, transition) = self.advance(time.since_last);
        let prediction = Prediction {
            estimate: &known.estimate,
            root: known.root,
            slip: self.slip(&known, time.give_or_take),
            gate: self.gate,
            open: N,
        };
        self.shared.transform(&transition);
        let correction = self.sensors.update(value, prediction, &mut self.shared);
        self.known = correction.known();
        correction.fused
    }

    /// The estimate after `dt` seconds, and how its error follows from the present one.
    fn advance(&self, dt: T) -> (RootEstimate<T, N, X>, SMatrix<T, N, N>) {
        if dt == T::zero() {
            return (self.known, SMatrix::identity());
        }
        let step = self.motion.step(&self.known.estimate.mean, dt);
        (self.known.moved(&step), step.transition)
    }

    /// How far the state can move during the largest possible timing error, in seconds.
    fn slip(&self, known: &RootEstimate<T, N, X>, error: T) -> Option<Slip<T, N>> {
        if error == T::zero() {
            return None;
        }
        let mean = &known.estimate.mean;
        let step = self.motion.step(mean, error);
        let shift = step.state.minus(mean);
        // How an error grows. That it is seen from another state is no change.
        let change = (step.transition - mean.transport(&shift)) * known.root;
        let unforeseen = change * change.transpose() * share::<T>();
        Some(Slip {
            shift,
            // Randomness builds up over half the error on average.
            spread: unforeseen + step.noise * real::<T>(0.5),
        })
    }
}

impl<T, const N: usize, P, S, X> Controller for Kalman<T, N, P, S, X>
where
    T: Real,
    P: Motion<T, N, X>,
    S: SensorModel<T, N, X>,
    X: Manifold<T, N>,
{
    const COUNTS_TIMING: bool = true;

    type Scalar = T;
    type Input = S::Value;
    type Output = Fused<T, N, X>;
    type State = KalmanState<T, N, S::Shared, X>;

    /// Uses a reading, and says what is known at its time.
    ///
    /// `None` only if the time makes no sense. A reading that is NaN is not [accepted](Verdict::accepted),
    /// but the estimate moves on.
    fn step(&mut self, value: &S::Value, time: Elapsed<T>) -> Option<Fused<T, N, X>> {
        time.is_valid().then(|| self.fuse(value, time))
    }

    fn state(&self) -> Self::State {
        KalmanState {
            format: Format,
            known: self.known,
            shared: self.shared,
        }
    }

    fn restore(&mut self, state: Self::State) {
        self.known = state.known;
        self.shared = state.shared;
    }
}

/// Describes the types to a viewer. The matrices are written out column by column.
#[cfg(feature = "postcard-schema")]
mod schema {
    use postcard_schema::{
        Schema,
        schema::{DataModelType, NamedType, NamedValue},
    };

    use super::{Estimate, Fused, Verdict};
    use crate::schema::Numbers;

    impl<T: Schema, const N: usize> Schema for Estimate<T, N> {
        const SCHEMA: &'static NamedType = &NamedType {
            name: "Estimate",
            ty: &DataModelType::Struct(&[
                &NamedValue {
                    name: "mean",
                    ty: Numbers::<T, N>::SCHEMA,
                },
                &NamedValue {
                    name: "covariance",
                    ty: &NamedType {
                        name: "Matrix",
                        ty: &DataModelType::Tuple(&[Numbers::<T, N>::SCHEMA; N]),
                    },
                },
            ]),
        };
    }

    impl<T: Schema> Schema for Verdict<T> {
        const SCHEMA: &'static NamedType = &NamedType {
            name: "Verdict",
            ty: &DataModelType::Struct(&[
                &NamedValue {
                    name: "sensor",
                    // `postcard` writes `usize` like this.
                    ty: u64::SCHEMA,
                },
                &NamedValue {
                    name: "accepted",
                    ty: bool::SCHEMA,
                },
                &NamedValue {
                    name: "surprise",
                    ty: T::SCHEMA,
                },
                &NamedValue {
                    name: "lean",
                    ty: T::SCHEMA,
                },
                &NamedValue {
                    name: "values",
                    ty: u64::SCHEMA,
                },
            ]),
        };
    }

    impl<T: Schema, const N: usize> Schema for Fused<T, N> {
        const SCHEMA: &'static NamedType = &NamedType {
            name: "Fused",
            ty: &DataModelType::Struct(&[
                &NamedValue {
                    name: "estimate",
                    ty: Estimate::<T, N>::SCHEMA,
                },
                &NamedValue {
                    name: "verdict",
                    ty: Verdict::<T>::SCHEMA,
                },
            ]),
        };
    }
}
