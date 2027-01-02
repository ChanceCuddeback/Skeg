//! Trajectory optimization playground: watch a solver bend a first guess into a motion.
//!
//! * [`plan`]: a pendulum that should swing up, and every round of the solver on the way.
//! * [`play`]: a real pendulum that does what the plan says, with or without feedback.
//! * [`lesson`]: what to look at, and the settings that show it.
//! * [`app`]: the egui front end.

pub mod app;
pub mod lesson;
pub mod plan;
pub mod play;
