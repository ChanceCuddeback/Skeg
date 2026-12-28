//! An arm that must not hit the table that it stands on.
//!
//! The scene `ur5e_guarded` in `tools/on-chip` uses this file as well.

use core::f64::consts::FRAC_PI_4;

use skeg::{
    nalgebra::{SVector, Scalar, Vector3},
    optimize::{Number, sets::Range},
    real::{Real, real},
    safety::{Barriers, Checked, SafetyFilter, braking},
};
use skeg_body::{Response, Tree, Wanted};
use skeg_ur::ur5e;

/// Keeps the hand and the elbow above a table, and the joints within their speeds. The state is all positions and then all speeds, and the
/// inputs are the full torques.
#[derive(Clone, Copy, Debug)]
pub struct Table<S: Scalar> {
    arm: Tree<S, 6>,
    /// How the arm answers to torques now.
    response: Response<S, 6>,
    /// How high they have to stay, in m.
    height: f64,
}

/// How long a step is, in s. A UR wants to hear something 500 times per second.
pub const STEP: f64 = 0.002;

/// How fast the arm can slow down its hand and its elbow, in m/s². That is not from a data sheet: `keep_distance` tries it in many states.
const BRAKE: f64 = 5.0;

/// A filter that keeps a UR5e above a table.
#[derive(Clone, Copy, Debug)]
pub struct Guard<S: Real>(SafetyFilter<Table<S>, S, 6, 8>);

impl<S: Real> Guard<S> {
    /// The hand and the elbow have to stay so many m above the ground.
    pub fn new(arm: Tree<S, 6>, height: f64) -> Self {
        let still = SVector::zeros();
        let table = Table {
            arm,
            response: arm.response(&still, &still),
            height,
        };
        let most = SVector::from(ur5e::TORQUES).map(real::<S>);
        let filter = SafetyFilter::new(table, Range::new(-most, most));
        Self(filter.with_weights(weights(&arm)).with_rounds(3))
    }

    /// The same with another number of rounds, to see what they are good for.
    #[must_use]
    pub fn with_rounds(self, rounds: u32) -> Self {
        Self(self.0.with_rounds(rounds))
    }

    /// The closest torques that are safe.
    pub fn check(
        &mut self,
        state: &SVector<S, 12>,
        torques: &SVector<S, 6>,
    ) -> Option<Checked<S, 6, 8>> {
        // All rounds of a step are about the same state, so this is worked out only once.
        let [positions, speeds] = split(state);
        let table = self.0.barriers_mut();
        table.response = table.arm.response(&positions, &speeds);
        self.0.check(state, torques)
    }

    /// Where the arm is after a step with these torques.
    pub fn next(&self, state: &SVector<S, 12>, torques: &SVector<S, 6>) -> SVector<S, 12> {
        let [positions, speeds] = split(state);
        let mut table = *self.0.barriers();
        table.response = table.arm.response(&positions, &speeds);
        table.next(state, torques)
    }

    /// How much room is left: for the hand and the elbow in m, and for the speed of each joint as a share.
    pub fn room(&self, state: &SVector<S, 12>) -> SVector<S, 8> {
        self.0.barriers().room(state)
    }
}

/// How much it matters to change each torque: by how much that speeds up its joint, in the middle of the path.
///
/// Without this, the filter thinks that 1 N m is little everywhere, and spins the light joints of the wrist.
pub fn weights<S: Real>(arm: &Tree<S, 6>) -> SVector<S, 6> {
    let mass = arm.mass::<S>(&path(FRAC_PI_4).positions);
    SVector::from_fn(|i, _| S::one() / mass[(i, i)])
}

/// Back and forth between two poses. On the way, the hand would get 0.1 m below the table.
pub fn path<S: Real>(time: f64) -> Wanted<S, 6> {
    let from = SVector::from([0.0, -1.2, 1.2, -1.6, -1.6, 0.0]);
    let way = SVector::from([1.0, 0.9, -0.2, 0.0, 0.0, 0.0]);
    let (sin, cos) = (2.0 * time).sin_cos();
    Wanted {
        positions: (from + way * ((1.0 - cos) / 2.0)).map(real),
        speeds: (way * sin).map(real),
        accelerations: (way * (2.0 * cos)).map(real),
    }
}

/// Positions and speeds.
pub fn split<T: Scalar>(x: &SVector<T, 12>) -> [SVector<T, 6>; 2] {
    [0, 6].map(|first| x.fixed_rows::<6>(first).into_owned())
}

impl<S: Real> Barriers<S, 12, 6, 8> for Table<S> {
    fn next<T: Number<S>>(&self, x: &SVector<T, 12>, u: &SVector<T, 6>) -> SVector<T, 12> {
        let [_, v] = split(x);
        let change = self.response.accelerations(u);
        let dt = T::constant(STEP);
        SVector::from_fn(|i, _| {
            if i < 6 {
                x[i] + (v[i] + change[i] * dt) * dt
            } else {
                x[i] + change[i - 6] * dt
            }
        })
    }

    fn room<T: Number<S>>(&self, x: &SVector<T, 12>) -> SVector<T, 8> {
        let [q, v] = split(x);
        let c = T::constant;
        // The hand, and the elbow, which is where the forearm begins.
        let [hand, elbow] = [5, 2].map(|link| {
            let (place, speed) = self.arm.moving_point(&q, &v, link, &Vector3::zeros());
            braking(place[2] - c(self.height), speed[2], c(BRAKE))
        });
        SVector::from_fn(|i, _| match i {
            0 => hand,
            1 => elbow,
            _ => T::one() - (v[i - 2] / c(ur5e::SPEED)).squared(),
        })
    }
}
