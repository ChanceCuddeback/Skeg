#![doc = include_str!("../README.md")]
#![no_std]

#[cfg(feature = "nalgebra")]
pub mod allocate;
#[cfg(feature = "nalgebra")]
pub mod design;
mod either;
mod elapsed;
#[cfg(feature = "nalgebra")]
pub mod feedback;
#[cfg(feature = "nalgebra")]
pub mod filter;
mod format;
#[cfg(feature = "nalgebra")]
pub mod health;
mod invalid;
#[cfg(feature = "nalgebra")]
pub mod kalman;
#[cfg(feature = "nalgebra")]
pub mod learn;
#[cfg(feature = "nalgebra")]
pub mod manifold;
#[cfg(feature = "nalgebra")]
pub mod mesh;
#[cfg(feature = "nalgebra")]
pub mod optimize;
pub mod pid;
#[cfg(feature = "nalgebra")]
pub mod polynomial;
#[cfg(feature = "nalgebra")]
pub mod real;
#[cfg(feature = "nalgebra")]
pub mod region;
#[cfg(feature = "nalgebra")]
mod root;
#[cfg(feature = "nalgebra")]
pub mod safety;
#[cfg(all(feature = "nalgebra", feature = "postcard-schema"))]
mod schema;
#[cfg(feature = "nalgebra")]
pub mod seek;
#[cfg(feature = "nalgebra")]
pub mod sim;
#[cfg(feature = "nalgebra")]
pub mod tune;
#[cfg(feature = "nalgebra")]
pub mod ukf;
mod uncertain;

pub use either::Either;
pub use elapsed::{Anytime, Constant, Controller, Elapsed, Policy};
pub use invalid::Invalid;
#[cfg(feature = "nalgebra")]
pub use nalgebra;
pub use uncertain::Uncertain;
