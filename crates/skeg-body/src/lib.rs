#![doc = include_str!("../README.md")]
#![no_std]

mod dynamics;
mod feel;
mod floating;
mod follow;
pub mod foresight;
mod leap;
mod limbs;
mod link;
mod map;
mod motor;
mod places;
mod pose;
mod posture;
mod reach;
mod rub;
mod sense;
mod small;
pub mod steps;
pub mod stride;
mod terrain;
mod touch;
mod tree;
mod walk;
mod whole_body;

pub use dynamics::Response;
pub use feel::{Feel, FeelState, Footing, Guess, Trodden};
pub use floating::{Base, Floating, FloatingResponse, Held, Hold, State, Whole, WholeMass};
pub use follow::{Follow, Wanted};
pub use leap::Leap;
pub use limbs::{Limb, Limbs, Near};
pub use link::{BadTree, Joint, Link};
pub use map::{HeightMap, Look};
pub use motor::Motor;
pub use pose::Pose;
pub use posture::{Found, Posture};
pub use reach::{Reach, Sought};
pub use rub::Rub;
pub use sense::{Felt, Inertial, Moving, Sense, SenseState, Sight};
pub use terrain::{Brink, Spot, Terrain, Unknown};
pub use touch::{Noise, Strained, Touch, TouchState, Touched};
pub use tree::{Joints, Tree};
pub use walk::{Gait, Load, Seen, Stance, Walk, WalkState, Wish};
pub use whole_body::{Aim, Bound, Effort, Foot, Pull, Step, Weights, WholeBody};
