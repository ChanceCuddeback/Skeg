//! What is special about the arms of Universal Robots, for [`skeg_body`].
//!
//! Everything in `skeg_body` speaks of the full torque of each joint. The arms of Universal Robots do not: they always hold themselves
//! against gravity, and want to hear only what comes on top. [`Ur`] translates.
//!
//! ```
//! use skeg::{Controller, Elapsed, nalgebra::SVector};
//! use skeg_body::{Follow, Joints, Tree, Wanted};
//! use skeg_ur::{Ur, ur5e};
//!
//! let arm = Tree::new(ur5e::links())?.cast::<f32>();
//! let mut control = Follow::new(arm, SVector::repeat(400.0));
//! let robot = Ur::ur5e();
//!
//! // Stay where you are, stretched out.
//! let still = SVector::zeros();
//! let joints = Joints { positions: still, speeds: still };
//! let wanted = Wanted { positions: still, speeds: still, accelerations: still };
//! let torques = control.step(&(joints, wanted), Elapsed::START).ok_or("no answer")?;
//! let command = robot.command(&joints, &torques).ok_or("no answer")?;
//!
//! // The shoulder has to carry 60 N m, but the robot knows that already.
//! assert!((torques[1] + 59.8).abs() < 0.1);
//! assert!(command.direct_torque.amax() < 1e-3);
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```
//!
//! # What it does not do
//!
//! - **It talks to nobody.** It makes the numbers for
//!   [`direct_torque`](https://www.universal-robots.com/manuals/EN/HTML/SW10_15/Content/prod-scriptmanual/all_scripts/direct_torque.htm), a command of
//!   the robot's own language, 500 times per second. How they get there is up to you.
//! - **It makes nothing safe.** With torques, the robot does not back away from what it hits. Its own safety limits stay in force, and
//!   you need somebody at the emergency stop.
//! - **It has never moved a real arm.** Everything here is from the maker's documents and from simulations.
#![no_std]

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{SVector, Scalar, Vector3},
    real::{Real, all_finite, real},
};
use skeg_body::{Joints, Tree};

pub mod ur5e;

/// What to tell a robot of Universal Robots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Command<S> {
    /// For `direct_torque`: what the joints have to do on top of holding the arm, in N m.
    pub direct_torque: SVector<S, 6>,
    /// All that the joints do then, also against gravity and within their limits. Tell it to whatever remembers its commands, such as a
    /// filter or an integrator.
    pub reached: SVector<S, 6>,
}

/// Turns the full torques of the joints into what an arm of Universal Robots expects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ur<S: Scalar> {
    tree: Tree<S, 6>,
    strongest: SVector<S, 6>,
}

impl<S: Real> Ur<S> {
    /// `tree` has to be what the robot itself believes, because that is what it holds: with the load that is set on its screen, and with the
    /// direction in which it is mounted. If the real load is another one, that belongs into the model of your controller, and not here.
    ///
    /// `strongest` is the most that each joint can do, in N m.
    ///
    /// # Panics
    ///
    /// If a limit is negative or not finite.
    #[must_use]
    pub fn new(tree: Tree<S, 6>, strongest: SVector<S, 6>) -> Self {
        assert!(
            all_finite(&strongest) && strongest.iter().all(|most| *most >= S::zero()),
            "limits must be finite and not negative"
        );
        Self { tree, strongest }
    }

    /// A [UR5e](ur5e) that stands on the ground, without a load.
    ///
    /// # Panics
    ///
    /// Never, because its links are fine.
    #[must_use]
    pub fn ur5e() -> Self {
        let tree = Tree::new(ur5e::links()).expect("the links are tested");
        Self::new(tree.cast(), SVector::from(ur5e::TORQUES).map(real))
    }

    /// What to send for these full torques. `None` if a number is not finite.
    ///
    /// The limits are for all that a joint does. So a joint that already carries a lot can do less on top in one direction, and more in the
    /// other.
    #[must_use]
    pub fn command(&self, joints: &Joints<S, 6>, torques: &SVector<S, 6>) -> Option<Command<S>> {
        if !(all_finite(&joints.positions) && all_finite(&joints.speeds) && all_finite(torques)) {
            return None;
        }
        let reached = torques.zip_map(&self.strongest, |torque, most| {
            FloatCore::max(FloatCore::min(torque, most), -most)
        });
        let direct_torque = reached - self.tree.holding::<S>(&joints.positions);
        all_finite(&direct_torque).then_some(Command {
            direct_torque,
            reached,
        })
    }

    /// A place in the axes that the robot itself calls "Base". Compared to those of the links, they are turned by half a turn about z.
    #[must_use]
    pub fn in_base(place: &Vector3<S>) -> Vector3<S> {
        Vector3::new(-place[0], -place[1], place[2])
    }
}
