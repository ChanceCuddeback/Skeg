//! Teaches robots with reinforcement learning: thousands of simulated ones try things at the same time, and one network learns from all of them. (Proximal policy optimization, PPO.)
//!
//! | | |
//! |---|---|
//! | [`Worlds`] | many robots, or other things, that all take a step at once |
//! | [`Ppo`] | learns from them |
//! | [`Policy`] | what it learned, in plain Rust: it needs no GPU and no Burn |
//! | [`Push`] | the smallest task: push a mass to the middle. The best answer is known exactly |
//! | [`Walk`] | a robot with legs that should walk as somebody tells it |
//! | [`Ground`] | rough ground for it, from easy to hard |
//! | [`Mujoco`] | moves many robots at once, on a graphics card or on all cores of the CPU |
//!
//! The networks run on [Burn](https://burn.dev). Without a feature, that is the CPU. `--features vulkan` takes any GPU with a recent driver, and `--features cuda` one of NVIDIA, see [`device`].

mod ground;
mod mujoco;
mod nets;
mod policy;
mod ppo;
mod push;
mod scale;
mod sight;
mod walk;
mod worlds;

pub use ground::{Ground, Kind};
pub use mujoco::{Engine, Machine, Moved, Mujoco};
pub use nets::{Nets, device};
pub use policy::{BadPolicy, Policy};
pub use ppo::{Ppo, Report, Settings, advantages};
pub use push::Push;
pub use scale::Scale;
pub use walk::{Told, Walk};
pub use worlds::{Batch, Worlds};
