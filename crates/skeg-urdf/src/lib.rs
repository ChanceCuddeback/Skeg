#![doc = include_str!("../README.md")]

mod error;
mod read;
mod robot;
mod write;

pub use error::BadRobot;
pub use robot::{JointInfo, Part, Robot};
