//! Control with a model: commands from the whole state, measured or estimated.
//!
//! [`StateFeedback`] multiplies the state with a gain. That is all an LQR does while it runs. Get the
//! gain from [`design::lqr`](crate::design::lqr).
//!
//! [`Lqg`] is for when you cannot measure the whole state, which is the usual case. It estimates the
//! state with a [`Kalman`] filter, and tells the filter which command it gave.
//!
//! ```
//! use skeg::{Controller, Elapsed, design, feedback::{Lqg, StateFeedback}};
//! use skeg::kalman::{Actuated, Estimate, Kalman, LinearMotion, ScalarSensor};
//! use skeg::nalgebra::{Matrix1, Matrix2, RowVector2, Vector2};
//!
//! // A cart of 1 kg on a rail. Its state is position and velocity, and the command is a force.
//! let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
//! let input = Vector2::new(0.0, 1.0);
//! let dt = 0.01;
//!
//! // Design in `f64`, on a computer or once at the start.
//! let model = design::sample(&rates, &input, dt);
//! let gain = design::lqr(&model, &(Matrix2::identity() * dt), &(Matrix1::new(0.1) * dt))?;
//!
//! // Run in `f32`.
//! let motion = LinearMotion::new(rates.cast(), Matrix2::new(0.0, 0.0, 0.0, 0.01));
//! let filter = Kalman::new(
//!     Actuated::new(motion, input.cast()),
//!     ScalarSensor::new(RowVector2::new(1.0, 0.0), 0.002), // only the position
//!     Estimate::new(Vector2::zeros(), Matrix2::identity() * 0.01),
//! );
//! let mut control = Lqg::new(filter, StateFeedback::new(gain.cast::<f32>()).with_limit(5.0));
//!
//! // The cart is 10 cm too far, so push it back.
//! let out = control.step(&0.1, Elapsed::START).expect("0.1 is a valid position");
//! assert!(out.command[0] < 0.0);
//! # Ok::<(), design::DesignError>(())
//! ```
//!
//! # Orientations
//!
//! [`StateFeedback::towards`] works for any [`Manifold`], so it can point something at a target. Around that
//! target, [`design::lqr`](crate::design::lqr) works as usual, with small angles as the state.
//!
//! An [`Lqg`] is only for vectors, because its model has to be linear. For an orientation, use a [`Kalman`]
//! filter and a [`StateFeedback`] next to each other, and tell your motion model each command after the
//! limit.

use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use crate::{
    Controller, Elapsed, Invalid, Policy,
    format::Format,
    kalman::{Actuated, Fused, Kalman, KalmanState, SensorModel},
    manifold::Manifold,
    real::{Real, all_finite},
};

/// Commands that are proportional to how far the state is from where it should be:
/// `command = gain * (target - state)`.
///
/// `N` is the size of the state and `M` the number of commands. `X` is the type of the state. It is a
/// vector unless you say something else, such as an orientation. For any other [`Manifold`], the difference
/// is the step from the state to the target, so it takes the short way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateFeedback<T, const N: usize, const M: usize, X = SVector<T, N>> {
    gain: SMatrix<T, M, N>,
    target: X,
    limit: T,
}

impl<T: Real, const N: usize, const M: usize> StateFeedback<T, N, M> {
    /// Steers towards a state of all zeros, without a limit.
    pub fn new(gain: SMatrix<T, M, N>) -> Self {
        Self {
            gain,
            target: SVector::zeros(),
            limit: <T as FloatCore>::max_value(),
        }
    }
}

impl<T: Real, const N: usize, const M: usize, X: Manifold<T, N>> StateFeedback<T, N, M, X> {
    /// Steers towards a state, without a limit. See [`set_target`](Self::set_target).
    ///
    /// The gain multiplies the step from the state to the target.
    pub fn towards(target: X, gain: SMatrix<T, M, N>) -> Self {
        Self {
            gain,
            target,
            limit: <T as FloatCore>::max_value(),
        }
    }

    /// Keeps each command between `-limit` and `limit`.
    ///
    /// # Panics
    ///
    /// If `limit` is not above 0.
    #[must_use]
    pub fn with_limit(self, limit: T) -> Self {
        self.try_with_limit(limit)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// The same as [`with_limit`](Self::with_limit), for a limit that arrives while the program runs.
    ///
    /// # Errors
    ///
    /// [`Invalid::Limit`] if it is not above 0.
    pub fn try_with_limit(mut self, limit: T) -> Result<Self, Invalid> {
        // NaN is not above anything.
        let is_above = limit > T::zero();
        if !is_above {
            return Err(Invalid::Limit);
        }
        self.limit = limit;
        Ok(self)
    }

    /// Where to go from now on.
    ///
    /// It has to be a state in which the system can stay without a command, such as another position at
    /// rest. If holding it takes a force, some error remains.
    pub const fn set_target(&mut self, target: X) {
        self.target = target;
    }

    /// Where it goes at present.
    pub const fn target(&self) -> &X {
        &self.target
    }

    /// The command for a state, or `None` if that is not finite.
    pub fn command(&self, state: &X) -> Option<SVector<T, M>> {
        let wanted = self.gain * self.target.minus(state);
        all_finite(&wanted)
            .then(|| wanted.map(|u| FloatCore::max(FloatCore::min(u, self.limit), -self.limit)))
    }
}

impl<T, const N: usize, const M: usize, X> Controller for StateFeedback<T, N, M, X>
where
    T: Real,
    X: Manifold<T, N>,
{
    type Scalar = T;
    type Input = X;
    type Output = SVector<T, M>;
    type State = ();

    fn step(&mut self, input: &X, _: Elapsed<T>) -> Option<SVector<T, M>> {
        self.command(input)
    }

    fn state(&self) {}

    fn restore(&mut self, (): ()) {}
}

/// It never expires. As a fallback, only use it where the straight lines are good enough, such as close to
/// the target.
impl<T, const N: usize, const M: usize, X> Policy for StateFeedback<T, N, M, X>
where
    T: Real,
    X: Manifold<T, N>,
{
    type Scalar = T;
    type State = X;
    type Command = SVector<T, M>;

    fn command(&self, state: &X, _: T) -> Option<SVector<T, M>> {
        Self::command(self, state)
    }
}

/// What an [`Lqg`] says after a reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Steering<T, const N: usize, const M: usize> {
    /// What the actuator should do now.
    pub command: SVector<T, M>,
    /// What the filter made of the reading.
    pub fused: Fused<T, N>,
}

/// What an [`Lqg`] remembers. `S` is what its sensors [share](SensorModel::Shared).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize, S: serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>, S: serde::Deserialize<'de>"
    ))
)]
pub struct LqgState<T, const N: usize, const M: usize, S> {
    format: Format<1>,
    filter: KalmanState<T, N, S>,
    command: SVector<T, M>,
}

/// State feedback from an estimate: a [`Kalman`] filter and a [`StateFeedback`] that work together.
/// See the [module docs](self).
///
/// Give each command to the actuator as soon as it comes out, because the filter takes it to count from
/// the time of the reading.
///
/// **It has no guaranteed margins.** An LQR alone tolerates large errors of the model, but together with
/// a filter that can be lost. Try it with a wrong mass, more friction and a delay before you trust it.
#[derive(Clone, Copy, Debug)]
pub struct Lqg<T: Real, const N: usize, const M: usize, S: SensorModel<T, N>> {
    filter: Kalman<T, N, Actuated<T, N, M>, S>,
    feedback: StateFeedback<T, N, M>,
}

impl<T: Real, const N: usize, const M: usize, S: SensorModel<T, N>> Lqg<T, N, M, S> {
    /// Both should describe the same system, in the same units.
    pub const fn new(
        filter: Kalman<T, N, Actuated<T, N, M>, S>,
        feedback: StateFeedback<T, N, M>,
    ) -> Self {
        Self { filter, feedback }
    }

    /// The filter.
    pub const fn filter(&self) -> &Kalman<T, N, Actuated<T, N, M>, S> {
        &self.filter
    }

    /// See [`StateFeedback::set_target`].
    pub const fn set_target(&mut self, target: SVector<T, N>) {
        self.feedback.set_target(target);
    }
}

impl<T: Real, const N: usize, const M: usize, S: SensorModel<T, N>> Controller for Lqg<T, N, M, S> {
    type Scalar = T;
    type Input = S::Value;
    type Output = Steering<T, N, M>;
    type State = LqgState<T, N, M, S::Shared>;

    /// A reading that makes no sense is not used, but the estimate moves on, so there is a command.
    fn step(&mut self, input: &S::Value, time: Elapsed<T>) -> Option<Steering<T, N, M>> {
        if !time.is_valid() {
            return None;
        }
        let before = self.state();
        let fused = self.filter.fuse(input, time);
        let Some(command) = self.feedback.command(&fused.estimate.mean) else {
            self.restore(before);
            return None;
        };
        self.filter.motion_mut().set_command(command);
        Some(Steering { command, fused })
    }

    fn state(&self) -> Self::State {
        LqgState {
            format: Format,
            filter: self.filter.state(),
            command: *self.filter.motion().command(),
        }
    }

    fn restore(&mut self, state: Self::State) {
        self.filter.restore(state.filter);
        self.filter.motion_mut().set_command(state.command);
    }
}
