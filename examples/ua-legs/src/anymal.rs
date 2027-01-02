//! What an `ANYmal` D feels, a real robot with four legs and 57 kg, for our own estimators. See `docs/real/ANYMAL.md`.
//!
//! The robot comes from the simplified description that its maker, `ANYbotics`, publishes. None of our controllers steers it: `anymal_real` only listens to what somebody recorded. In `skeg-train`, it learns to walk.

use crate::eye::Eye;
use skeg::{
    Controller, Elapsed,
    nalgebra::{SVector, UnitQuaternion, Vector3},
    real::{Real, real},
};
use skeg_body::{
    Felt, Floating, Foot, Inertial, Joints, Motor, Noise, Pose, Sense, State, Strained, Touch,
    Whole,
};
use skeg_urdf::{Part, Robot};

/// Three for each leg: a hip that moves sideways, a hip that swings, and a knee. First left in front, then right in front, left behind and right behind, as in the recordings.
pub const JOINTS: usize = 12;
/// One for each leg.
pub const FEET: usize = 4;
/// Its feet are balls of this size, in m.
pub const RADIUS: f64 = 0.031_455;
/// Friction in each joint, in N m. Nobody measured it. This is from `anybotics_anymal_c` in `MuJoCo` Menagerie, an older robot of the same kind.
pub const STICKY: f64 = 0.1;
/// How many numbers it feels in each step: angles, speeds and torques of the joints, the gyroscope and the accelerometer.
pub const FEELS: usize = 3 * JOINTS + 6;

const LEGS: [&str; FEET] = ["LF", "RF", "LH", "RH"];

fn file() -> Robot {
    // In the file, it has a camera on its back that turns. In the recordings, there is a box with other sensors instead.
    Robot::read(include_str!("anymal_d.urdf"))
        .and_then(|robot| robot.hold("inspection_payload_pan_to_tilt", 0.0))
        .and_then(|robot| robot.hold("inspection_payload_mount_to_pan", 0.0))
        .expect("a file that is tested")
}

fn part(robot: &Robot, name: &str) -> Part {
    robot.part(name).expect("the file has it").clone()
}

/// All of it, as `ANYbotics` describes it, without what it carries.
///
/// Its motors move the joints through springs, and the torques are measured behind them. So they say nothing about the rotors, and those are not here.
///
/// # Panics
///
/// If somebody changed the file to a robot that cannot be.
pub fn robot() -> Floating<f64, JOINTS> {
    file().floating().expect("12 joints")
}

/// What `ANYbotics` calls each joint, in our order.
pub fn names() -> Vec<String> {
    let robot = file();
    robot
        .joints()
        .iter()
        .map(|joint| joint.name.clone())
        .collect()
}

/// Its eyes, all on its trunk: first the lidar on its back (a Velodyne Puck), and then six depth cameras (Intel `RealSense`). Those are in front and at the back, each time one that looks down and one that looks ahead, and one on each side.
///
/// Where they are is from `ANYbotics`, too. The lidar is off by up to 3 cm, and the cameras by more the further away something is.
///
/// # Panics
///
/// As [`robot`].
pub fn eyes() -> Vec<Eye<f64>> {
    let robot = file();
    let eye = |name: &str, noise| {
        let own = part(&robot, name);
        Eye {
            link: None,
            pose: Pose {
                place: own.place,
                turn: UnitQuaternion::from_rotation_matrix(&own.turn),
            },
            noise,
        }
    };
    let cameras = [
        "front_lower",
        "front_upper",
        "rear_lower",
        "rear_upper",
        "left",
        "right",
    ];
    let cameras = cameras.map(|name| eye(&format!("depth_camera_{name}_camera"), [0.002, 0.007]));
    std::iter::once(eye("lidar", [0.03, 0.0]))
        .chain(cameras)
        .collect()
}

/// How far each joint turns, in rad.
///
/// # Panics
///
/// As [`robot`].
pub fn ends() -> [[f64; 2]; JOINTS] {
    let robot = file();
    core::array::from_fn(|i| robot.joints()[i].ends.expect("the file has them"))
}

/// Its motors: 80 N m and 8.5 rad/s, as its maker says.
///
/// In `tests/reference/anymal.txt`, the real one pushes with up to 88 N m for a moment. Nobody says from which speed on they get weaker. Here, it is a third of the fastest one, and that is a guess.
pub fn motors() -> [Motor<f64>; JOINTS] {
    [Motor::new(80.0, 80.0, 8.5 / 3.0, 8.5); JOINTS]
}

/// It stands on level ground, with its knees to the middle, about as in the recordings.
pub fn standing<S: Real>() -> State<S, JOINTS> {
    let bent = [[0.0, 0.5, -1.0], [0.0, -0.5, 1.0]];
    let mut state = State::<S, JOINTS> {
        pose: Pose::origin(),
        positions: SVector::from_fn(|i, _| real(bent[i / 6][i % 3])),
        speeds: Whole::zeros(),
    };
    let foot = feet::<S>()[0];
    state.pose.place.z = -robot().cast::<S>().point(&state, foot.link, &foot.at).z;
    state
}

/// The middles of the balls that are its feet.
pub fn feet<S: Real>() -> [Foot<S>; FEET] {
    let robot = file();
    LEGS.map(|leg| {
        let foot = part(&robot, &format!("{leg}_FOOT"));
        // The ball is a bit further inside and further up than the origin of the foot.
        let side = if leg.starts_with('L') { -1.0 } else { 1.0 };
        let ball = Vector3::new(0.0, side * 0.008_141_153, 0.030_383_197);
        Foot {
            link: foot.link,
            at: (foot.place + foot.turn * ball).map(real),
            friction: real(0.6),
            strongest: real(1000.0),
        }
    })
}

/// Its gyroscope and accelerometer. We expect as much noise as for the [Go2](crate::go2).
pub fn inertial<S: Real>() -> Inertial<S> {
    let own = part(&file(), "imu_link");
    Inertial {
        pose: Pose {
            place: own.place.map(real),
            turn: UnitQuaternion::from_rotation_matrix(&own.turn).cast(),
        },
        turning_noise: real(2e-3),
        acceleration_noise: real(2e-2),
        offset: real(0.02),
        drift: real(1e-4),
    }
}

/// What it thinks after a step.
#[derive(Clone, Copy, Debug)]
pub struct Thought {
    /// Where it is, and how it moves.
    pub state: State<f32, JOINTS>,
    /// How the ground pushes each foot, in the axes of the room, in N.
    pub pushes: [Vector3<f32>; FEET],
    /// Which feet stand.
    pub standing: [bool; FEET],
    /// What the gyroscope says while nothing turns, in its own axes, in rad/s.
    pub offset: Vector3<f32>,
}

/// What somebody can change about a [`Feeler`].
#[derive(Clone, Copy, Debug)]
pub struct Numbers {
    /// Of the feet, in m.
    pub radius: f64,
    /// How fast a standing foot seems to be, in m/s. See [`Sense::new`].
    pub slip: f64,
    /// What the gyroscope may say at most at rest, in rad/s, and how fast that changes, in rad/s per √s. See [`Inertial`].
    pub offset: [f64; 2],
    /// From which push on a foot counts, in N. See [`Touch::new`].
    pub light: f64,
}

impl Default for Numbers {
    /// What we expected before we saw any data: as for the Go2, but `light` is 3.6 times as much, like its weight.
    fn default() -> Self {
        Self {
            radius: RADIUS,
            slip: 0.05,
            offset: [0.02, 1e-4],
            light: 28.0,
        }
    }
}

/// Both estimators of `skeg-body`, one behind the other: [`Touch`] says which feet stand, and [`Sense`] how the robot moves. The same as for the [Go2](crate::go2), with numbers for a robot of
/// 3.6 times its weight.
#[derive(Clone, Debug)]
pub struct Feeler {
    touch: Touch<f32, JOINTS, FEET, 12>,
    sense: Sense<f32, JOINTS, FEET>,
    standing: [bool; FEET],
}

impl Default for Feeler {
    fn default() -> Self {
        Self::new(&Numbers::default())
    }
}

impl Feeler {
    /// With other numbers.
    #[must_use]
    pub fn new(numbers: &Numbers) -> Self {
        let robot = robot().cast();
        let inertial = Inertial {
            offset: real(numbers.offset[0]),
            drift: real(numbers.offset[1]),
            ..inertial()
        };
        let noise = Noise {
            speeds: 0.05,
            torques: 1.0,
        };
        Self {
            touch: Touch::new(robot, feet(), inertial, noise, real(numbers.light), 0.005),
            sense: Sense::new(robot, feet(), inertial, real(numbers.slip))
                .with_round_feet(real(numbers.radius)),
            standing: [false; FEET],
        }
    }

    /// One step with what it feels, in the order of [`FEELS`]. If somebody else knows which feet stand, `told` says so. `None` if a number makes no sense.
    pub fn step(
        &mut self,
        feels: &[f32; FEELS],
        told: Option<[bool; FEET]>,
        time: Elapsed<f32>,
    ) -> Option<Thought> {
        let (positions, rest) = feels.split_at(JOINTS);
        let (speeds, rest) = rest.split_at(JOINTS);
        let (torques, rest) = rest.split_at(JOINTS);
        let mut felt = Felt {
            turning: Vector3::from_column_slice(&rest[..3]),
            acceleration: Vector3::from_column_slice(&rest[3..]),
            joints: Joints {
                positions: SVector::from_column_slice(positions),
                speeds: SVector::from_column_slice(speeds),
            },
            standing: [false; FEET],
        };
        // Nobody tells us what its controller plans, so it expects that everything stays as it is.
        let strained = Strained {
            felt,
            torques: SVector::from_column_slice(torques),
            planned: self.standing,
        };
        let touched = self.touch.step(&strained, time)?;
        self.standing = touched.standing;
        felt.standing = told.unwrap_or(touched.standing);
        let state = self.sense.step(&felt, time)?;
        Some(Thought {
            state,
            pushes: touched.pushes.map(|push| state.pose.turn * push),
            standing: touched.standing,
            offset: self.sense.estimate()?.mean.offset,
        })
    }
}
