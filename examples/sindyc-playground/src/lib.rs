//! `SINDy` playground, with `SINDYc` and `SINDy-PI`: push a ball, watch its equation appear, and let an MPC use it.
//!
//! * [`ball`]: the real ball, which nothing else may look into.
//! * [`learn`]: finds its equation in measurements.
//! * [`control`]: an MPC that knows only that equation.
//! * [`story`]: one run: record, test, control.
//! * [`lesson`]: what to look at, and the settings that show it.
//! * [`app`]: the egui front end.

pub mod app;
pub mod ball;
pub mod control;
pub mod learn;
pub mod lesson;
pub mod story;
