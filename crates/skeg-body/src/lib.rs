#![doc = include_str!("../README.md")]
#![no_std]

mod dynamics;
mod feel;
mod floating;
mod follow;
mod limbs;
mod link;
mod map;
mod places;
mod plan;
mod pose;
mod sense;
mod small;
mod terrain;
mod touch;
mod tree;
mod walk;
mod whole_body;

pub use dynamics::Response;
pub use feel::{Feel, FeelState, Footing, Guess, Trodden};
pub use floating::{Base, Floating, FloatingResponse, State, Whole, WholeMass};
pub use follow::{Follow, Wanted};
pub use limbs::{Limb, Limbs, Near};
pub use link::{BadTree, Joint, Link};
pub use map::{HeightMap, Look};
pub use pose::Pose;
pub use sense::{Felt, Inertial, Moving, Sense, SenseState, Sight};
pub use terrain::{Spot, Terrain, Unknown};
pub use touch::{Strained, Touch, TouchState, Touched};
pub use tree::{Joints, Tree};
pub use walk::{Gait, Seen, Stance, Walk, WalkState, Wish};
pub use whole_body::{Aim, Bound, Effort, Foot, Step, Weights, WholeBody};
