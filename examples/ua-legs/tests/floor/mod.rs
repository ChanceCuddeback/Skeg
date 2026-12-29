//! A simple floor of springs, for tests without `MuJoCo`.

use std::collections::HashMap;

use skeg::nalgebra::{SVector, Vector2, Vector3};
use skeg_body::{Floating, Foot, Motor, Spot, State, Terrain, Whole};

/// How long a step of the controller is, in s.
pub const STEP: f64 = 0.002;
const PARTS: u32 = 4;
/// Where a slope begins, in m ahead of where the robot starts.
const EDGE: f64 = 0.4;
/// How large the pieces of snow are that give way together, in m.
const PIECE: f64 = 0.05;
/// What each corner of a humanoid's foot carries if it stands on that foot, in N. A foot of the robot with four legs carries a bit less.
const LOAD: f64 = 80.0;

/// What the robot walks on. No controller gets to know that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    /// How steep it goes up after the first 0.4 m, in degrees. Down if it is below 0.
    pub slope: f64,
    /// Its real friction.
    pub friction: f64,
    /// How deep a foot goes that carries the whole robot, in m. It stays that deep, as in snow or loose sand. 0 if it is firm.
    pub sink: f64,
    /// Stairs instead of a slope, after the first 0.4 m: how much each goes up, and how deep it is, in m. They go down if the first number is below 0, and there are none if it is 0.
    pub stairs: [f64; 2],
}

/// A usual floor.
pub const FIRM: Ground = Ground {
    slope: 0.0,
    friction: 0.6,
    sink: 0.0,
    stairs: [0.0, 0.3],
};

impl Ground {
    /// How high it is there.
    pub fn height(&self, ahead: f64) -> f64 {
        let [rise, deep] = self.stairs;
        let count = ((ahead - EDGE) / deep).floor() + 1.0;
        self.slope.to_radians().tan() * (ahead - EDGE).max(0.0) + rise * count.max(0.0)
    }

    /// Which way it pushes there.
    fn up(&self, ahead: f64) -> Vector3<f64> {
        let slope = if ahead > EDGE { self.slope } else { 0.0 };
        let (sin, cos) = slope.to_radians().sin_cos();
        Vector3::new(-sin, 0.0, cos)
    }
}

/// Somebody who knows the ground exactly, but not that it gives way.
impl Terrain<f32> for Ground {
    fn spot(&self, place: &Vector2<f32>) -> Option<Spot<f32>> {
        let ahead = f64::from(place.x);
        #[expect(clippy::cast_possible_truncation, reason = "f32 is enough")]
        Some(Spot {
            height: self.height(ahead) as f32,
            up: self.up(ahead).cast(),
        })
    }
}

/// A robot on the floor.
pub struct World<const N: usize, const F: usize> {
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    /// Where each foot came down, if it touches the floor.
    holds: [Option<Vector3<f64>>; F],
    ground: Ground,
    /// How deep each piece of the snow is pressed, in m.
    pressed: HashMap<[i64; 2], f64>,
    /// What its motors can do. Without that, they do all that somebody asks for.
    motors: Option<[Motor<f64>; N]>,
    pub state: State<f64, N>,
}

#[allow(dead_code, reason = "not every test needs all of it")]
impl<const N: usize, const F: usize> World<N, F> {
    pub fn new(robot: Floating<f64, N>, feet: [Foot<f64>; F], state: State<f64, N>) -> Self {
        Self::on(FIRM, robot, feet, state)
    }

    /// The same on another ground.
    pub fn on(
        ground: Ground,
        robot: Floating<f64, N>,
        feet: [Foot<f64>; F],
        state: State<f64, N>,
    ) -> Self {
        Self {
            robot,
            feet,
            holds: [None; F],
            ground,
            pressed: HashMap::new(),
            motors: None,
            state,
        }
    }

    /// The same with real motors. No controller gets to know that.
    pub fn with_motors(mut self, motors: [Motor<f64>; N]) -> Self {
        self.motors = Some(motors);
        self
    }

    /// Where its center of mass is.
    pub fn state_center(&self) -> Vector3<f64> {
        self.robot.center_of_mass(&self.state)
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
            let mut pressed = 0.0;
            if self.ground.sink > 0.0 {
                #[expect(clippy::cast_possible_truncation, reason = "it does not go that far")]
                let piece = [place.x, place.y].map(|x| (x / PIECE).floor() as i64);
                let deep = self.ground.height(place.x) - place.z;
                let its = self.pressed.entry(piece).or_insert(0.0);
                // It gives way until it pushes as hard as the spring: the deeper, the harder.
                *its = its.max(deep * SPRING / (SPRING + LOAD / self.ground.sink));
                pressed = *its;
            }
            floor(&self.ground, pressed, &place, &speed, &mut self.holds[f])
        })
    }

    /// Which feet touch the floor.
    pub fn touching(&mut self) -> [bool; F] {
        self.pushes().map(|push| push.norm() > 1.0)
    }

    /// One step of the controller. Somebody pushes at the base.
    pub fn step(&mut self, torques: &SVector<f32, N>, push: &Vector3<f64>) {
        for _ in 0..PARTS {
            let mut joints = torques.cast::<f64>();
            if let Some(motors) = &self.motors {
                let speeds = &self.state.speeds.joints;
                joints = SVector::from_fn(|i, _| motors[i].does(joints[i], speeds[i]));
            }
            let mut forces = Whole {
                joints,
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

const SPRING: f64 = 2e4;
const DAMPER: f64 = 200.0;

/// What the floor does to a foot: a spring and a damper up, and friction that holds it where it came down as long as it can. `hold` is where that is, and `pressed` how deep the snow is there.
fn floor(
    ground: &Ground,
    pressed: f64,
    place: &Vector3<f64>,
    speed: &Vector3<f64>,
    hold: &mut Option<Vector3<f64>>,
) -> Vector3<f64> {
    let [rise, long] = ground.stairs;
    let above = ground.height(place.x) - place.z;
    if rise != 0.0 && above > 0.5 * rise.abs() {
        // It did not come from above, but against the face of a stair. That pushes it back the way that it came. Stairs that go down have their faces behind the foot.
        let into = (place.x - EDGE).rem_euclid(long);
        let away = if rise > 0.0 { -into } else { long - into };
        *hold = None;
        let push = away * SPRING - speed.x * DAMPER;
        return Vector3::x() * if push * away > 0.0 { push } else { 0.0 };
    }
    let up = ground.up(place.x);
    let deep = (ground.height(place.x) - place.z) * up.z - pressed;
    if deep <= 0.0 {
        *hold = None;
        return Vector3::zeros();
    }
    let push = (deep * SPRING - speed.dot(&up) * DAMPER).max(0.0);
    let from = hold.get_or_insert(*place);
    let mut aside = (*from - place) * SPRING - speed * DAMPER;
    aside -= up * aside.dot(&up);
    let most = ground.friction * push;
    if aside.norm() > most {
        // It slides, and holds from here.
        aside *= most / aside.norm();
        *from = place + (aside + speed * DAMPER) / SPRING;
    }
    aside + up * push
}
