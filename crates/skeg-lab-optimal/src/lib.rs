//! Nonlinear optimal control, after Russ Tedrake's lecture notes *Underactuated Robotics:
//! Algorithms for Walking, Running, Swimming, Flying, and Manipulation*
//! (<https://underactuated.mit.edu>).
//!
//! This crate holds what runs on a computer before a robot moves: designs, plans, proofs and
//! simulations. What runs in the loop is in [`skeg`], without a heap and with a limited
//! amount of work per call. Both share one way to write a model, [`System`], so a model
//! that a plan was made with is the one that the controller on the chip uses.
//!
//! | Topic | Here | In the loop, in [`skeg`] |
//! |---|---|---|
//! | Model systems | [`systems`], [`quadrotor`], [`glider`] | [`sim`](skeg::sim) |
//! | Dynamic programming | [`dp`], [`neural`] | [`mesh`](skeg::mesh) |
//! | LQR, also along a trajectory | [`lqr`], [`tracking`] | [`feedback`](skeg::feedback), [`optimize::Plan`](skeg::optimize::Plan) |
//! | Model predictive control | [`explicit_mpc`], [`minimum_time`], [`invariant`] | [`optimize::linear`](skeg::optimize::linear), [`optimize::ilqr`](skeg::optimize::ilqr) |
//! | Swing-up by energy, partial feedback linearization | [`energy`], [`partial_feedback`] | the policies in [`energy`] are for one machine each, so they are not in `skeg` |
//! | Lyapunov analysis, barriers | [`region`], [`sos`] | [`region`](skeg::region), [`safety`](skeg::safety) |
//! | Trajectory optimization | [`transcription`], [`flatness`] | |
//! | Planning with feedback | [`planning`], [`funnel`], [`lqr_trees`] | [`region`](skeg::region) |
//! | Policy search | [`policy_search`] | [`optimize::sampling`](skeg::optimize::sampling), [`tune`](skeg::tune) |
//! | Robust and stochastic control | [`robust`], [`tube`], [`stochastic`] | |
//! | Output feedback | [`output_feedback`] | [`kalman`](skeg::kalman) |
//! | Identification and adaptation | [`identify`] | [`identify::Adaptive`], which needs no heap |
//! | Walking and running | [`walking`], [`hybrid`], [`zmp`] | |
//! | Limit cycles | [`transverse`] | |
//! | Solvers | [`trajectory`], [`qp`], [`nlp`], [`sdp`] | |
//!
//! The results are tested against [Drake](https://drake.mit.edu), the toolbox by the same
//! author. The scripts in `py/underactuated` write Drake's answers into `tests/reference`.

mod dense;
pub mod dp;
pub mod energy;
pub mod explicit_mpc;
pub mod flatness;
pub mod funnel;
pub mod glider;
pub mod hybrid;
pub mod identify;
pub mod invariant;
pub mod lqr;
pub mod lqr_trees;
pub mod minimum_time;
pub mod neural;
pub mod nlp;
pub mod output_feedback;
pub mod partial_feedback;
pub mod planning;
pub mod policy_search;
pub mod qp;
pub mod quadrotor;
pub mod region;
pub mod robust;
pub mod sdp;
pub mod sos;
pub mod stochastic;
pub mod systems;
pub mod tracking;
pub mod trajectory;
pub mod transcription;
pub mod transverse;
pub mod tube;
pub mod walking;
pub mod zmp;

pub use nalgebra;
pub use skeg;
pub use systems::System;
pub use trajectory::Trajectory;
