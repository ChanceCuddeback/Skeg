//! Finds the best of many possibilities, again and again, while something is running.
//!
//! - [`Mpc`] plans ahead and steers something along its plan, within limits. (Model predictive control.)
//! - [`exact`], [`linear`], [`ilqr`] and [`sampling`] have other ways to plan ahead. The first two are for linear models.
//! - [`tube`] keeps limits also in gusts.
//! - [`squares`] finds the best numbers for a small least-squares problem with limits, exactly.
//! - [`Optimizer`] finds the best choice for anything else that you can write as a cost with limits.
//! - [`Panoc`] is the solver behind them, for a cost whose slopes you work out yourself.
//! - [`Plan`] is what a fast loop follows while a slow one plans on.
//! - [`Number`] lets you write a model once. The solver works out all slopes by itself.
//! - [`sets`] has shapes for what is allowed.
//!
//! # Orientations
//!
//! The state of a [`Task`] is a vector. If yours has an orientation in it, implement [`AnyTask`] instead, for a state that is
//! a [`Space`](crate::manifold::Space). [`Mpc`] and [`ilqr::Ilqr`] take both, and there is no orientation
//! that they do not like. `tests/space.rs` has a satellite that tumbles, and `skeg-body` has robots that are free to turn.
//!
//! [`Mhe`] and [`sampling`] cannot do that yet. There is a way around it.
//! Choose a fixed orientation, such as the target, and let the state be the
//! [step](crate::manifold::Manifold::minus) from there. Then
//!
//! - the model has to say how the step changes, and not the orientation. For a step `x` and a turning rate
//!   `w` about the axes of the body, `dx/dt` is about `w + cross(x, w) / 2 + cross(x, cross(x, w)) / 12`.
//!   At 90° this is off by 1 % at most, and at 150° by 6 %.
//! - it must stay well within half a turn of the fixed orientation. There, the step jumps to the other
//!   side, and an answer through that point is worth nothing.
//! - the fixed orientation cannot just move along. For a new one, start
//!   a new [`Mhe`] from its [estimate](Mhe::estimate). If the new fixed orientation is that estimate, its state
//!   is 0, and its covariance is `J * covariance * J.transpose()`. `J` says how the orientation responds to
//!   a small change of the old state (the right Jacobian, if steps are about the axes of the body).
//!
//! A pointing task fits that well, and `tests/orientation.rs` has one. Something that tumbles does not.

mod curved;
pub mod exact;
pub mod ilqr;
mod limits;
pub mod linear;
mod mhe;
mod mpc;
mod number;
mod panoc;
mod plan;
mod problem;
pub mod sampling;
pub mod sets;
pub mod squares;
pub mod tube;

pub use limits::{Limit, Status};
pub use mhe::{Belief, Mhe, MheState, Observed, Seen};
pub use mpc::{AnyTask, Decision, Mpc, MpcState, Shooting, Task};
pub use number::{Number, Slope};
pub(crate) use number::{jacobian, varying};
pub use panoc::{Objective, Panoc, Progress};
pub use plan::Plan;
pub use problem::{Answer, Optimizer, OptimizerState, Problem};
