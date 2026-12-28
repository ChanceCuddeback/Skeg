#![doc = include_str!("../README.md")]
#![no_std]

mod dynamics;
mod floating;
mod follow;
mod link;
mod places;
mod pose;
mod sense;
mod small;
mod tree;
mod walk;
mod whole_body;

pub use dynamics::Response;
pub use floating::{Base, Floating, FloatingResponse, State, Whole, WholeMass};
pub use follow::{Follow, Wanted};
pub use link::{BadTree, Joint, Link};
pub use pose::Pose;
pub use sense::{Felt, Inertial, Moving, Sense, SenseState};
pub use tree::{Joints, Tree};
pub use walk::{Gait, Seen, Stance, Walk, WalkState, Wish};
pub use whole_body::{Aim, Effort, Foot, Step, Weights, WholeBody};
