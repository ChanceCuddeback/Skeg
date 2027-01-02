//! MPC playground: watch a controller plan, do the first step, and plan again.
//!
//! * [`sim`]: a brick on ice under an MPC, and another one under an LQR that is cut off at the limit.
//! * [`lesson`]: what to look at, and the settings that show it.
//! * [`app`]: the egui front end.

pub mod app;
pub mod lesson;
pub mod sim;
