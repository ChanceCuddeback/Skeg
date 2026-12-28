//! A simple floor of springs, for tests without `MuJoCo`.

use skeg::nalgebra::{SVector, Vector3};
use skeg_body::{Floating, Foot, State, Whole};

/// How long a step of the controller is, in s.
pub const STEP: f64 = 0.002;
const PARTS: u32 = 4;

/// A robot on the floor.
pub struct World<const N: usize, const F: usize> {
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    /// Where each foot came down, if it touches the floor.
    holds: [Option<Vector3<f64>>; F],
    pub state: State<f64, N>,
}

#[allow(dead_code, reason = "not every test needs all of it")]
impl<const N: usize, const F: usize> World<N, F> {
    pub fn new(robot: Floating<f64, N>, feet: [Foot<f64>; F], state: State<f64, N>) -> Self {
        Self {
            robot,
            feet,
            holds: [None; F],
            state,
        }
    }

    /// Where the feet are.
    pub fn places(&self) -> [Vector3<f64>; F] {
        self.feet
            .map(|foot| self.robot.point(&self.state, foot.link, &foot.at))
    }

    /// What the floor does to each foot.
    pub fn pushes(&mut self) -> [Vector3<f64>; F] {
        core::array::from_fn(|f| {
            let foot = &self.feet[f];
            let (place, speed) = self.robot.moving_point(&self.state, foot.link, &foot.at);
            floor(&place, &speed, &mut self.holds[f])
        })
    }

    /// Which feet touch the floor.
    pub fn touching(&mut self) -> [bool; F] {
        self.pushes().map(|push| push.z > 1.0)
    }

    /// One step of the controller. Somebody pushes at the base.
    pub fn step(&mut self, torques: &SVector<f32, N>, push: &Vector3<f64>) {
        for _ in 0..PARTS {
            let mut forces = Whole {
                joints: torques.cast::<f64>(),
                ..Whole::zeros()
            };
            let pushes = self.pushes();
            for (foot, push) in self.feet.iter().zip(&pushes) {
                forces = forces + self.robot.push(&self.state, foot.link, &foot.at, push);
            }
            forces.moving += push;
            self.state = self
                .robot
                .step(&self.state, &forces, STEP / f64::from(PARTS));
        }
    }
}

/// What the floor does to a foot: a spring and a damper up, and friction that holds it where it came down as long as it can. `hold` is where that is.
fn floor(
    place: &Vector3<f64>,
    speed: &Vector3<f64>,
    hold: &mut Option<Vector3<f64>>,
) -> Vector3<f64> {
    if place.z >= 0.0 {
        *hold = None;
        return Vector3::zeros();
    }
    let up = (-place.z * 2e4 - speed.z * 200.0).max(0.0);
    let from = hold.get_or_insert(*place);
    let mut aside = (*from - place) * 2e4 - speed * 200.0;
    aside.z = 0.0;
    let most = 0.6 * up;
    if aside.norm() > most {
        // It slides, and holds from here.
        aside *= most / aside.norm();
        *from = place + (aside + speed * 200.0) / 2e4;
    }
    aside + Vector3::z() * up
}
