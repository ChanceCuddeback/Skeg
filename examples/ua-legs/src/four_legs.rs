//! A made-up robot of 12 kg with four legs, like those that you can buy, and how it stands.

use skeg::{
    manifold::Manifold,
    nalgebra::{Matrix3, Rotation3, SVector, Vector3},
    real::{Real, real},
};
use skeg_body::{Aim, Base, Floating, Foot, Joint, Link, Pose, State, Step, Whole, WholeBody};

/// Three for each leg.
pub const JOINTS: usize = 12;
/// One for each leg.
pub const FEET: usize = 4;
/// Of each part of a leg, in m.
const THIGH: f64 = 0.21;
/// How far the hips swing forwards if it stands, in rad. The knees bend back twice as far.
const BENT: f64 = 0.7;
/// How high the hips are then: twice the cosine of that times the length.
const HEIGHT: f64 = 2.0 * THIGH * 0.764_842_187_284_488_4;
/// The most that each motor can do, in N m.
const STRONGEST: f64 = 24.0;

/// Its controller.
pub type Control<S> = WholeBody<S, JOINTS, FEET, 24, 18, 32>;

/// Each leg has a hip that moves sideways, a hip that swings, and a knee. First the two in front, and first the left ones.
///
/// # Panics
///
/// If somebody changed the numbers to some that no robot has.
pub fn robot() -> Floating<f64, JOINTS> {
    let box_of = |x: f64, y: f64, z: f64| Matrix3::from_diagonal(&Vector3::new(x, y, z));
    let base = Base {
        mass: 6.0,
        center: Vector3::new(0.01, 0.0, 0.0),
        inertia: box_of(0.02, 0.06, 0.07),
    };
    let quarter = core::f64::consts::FRAC_PI_2;
    let links = core::array::from_fn(|i| {
        let (leg, part) = (i / 3, i % 3);
        let front = if leg < 2 { 1.0 } else { -1.0 };
        let left = if leg % 2 == 0 { 1.0 } else { -1.0 };
        // The z axis of the first joint points forwards, and those of the others to the right. All x axes point down along the leg.
        let (place, turn, mass, center) = match part {
            0 => (
                [0.19 * front, 0.05 * left, 0.0],
                [0.0, quarter, 0.0],
                0.6,
                0.01,
            ),
            1 => ([0.0, 0.08 * left, 0.0], [quarter, 0.0, 0.0], 0.8, 0.03),
            _ => ([THIGH, 0.0, 0.0], [0.0; 3], 0.1, 0.1),
        };
        Link {
            parent: (part > 0).then(|| i - 1),
            joint: Joint::Hinge,
            place: Vector3::from(place),
            turn: Rotation3::from_euler_angles(turn[0], turn[1], turn[2]),
            mass,
            center: Vector3::new(center, 0.0, 0.0),
            inertia: box_of(4e-4, 6e-4, 7e-4) * mass,
            rotor: 0.01,
        }
    });
    Floating::new(base, links).expect("numbers that a robot can have")
}

/// The tips of its legs.
pub fn feet<S: Real>(friction: f64) -> [Foot<S>; FEET] {
    core::array::from_fn(|leg| Foot {
        link: Some(3 * leg + 2),
        at: Vector3::new(real(THIGH), S::zero(), S::zero()),
        friction: real(friction),
        strongest: real(120.0),
    })
}

/// It believes that the ground is as slippery as that.
pub fn control<S: Real>(friction: f64) -> Control<S> {
    WholeBody::new(
        robot().cast(),
        feet(friction),
        SVector::repeat(real(STRONGEST)),
    )
}

/// On its feet with bent knees, on the ground at a height of 0.
pub fn standing<S: Real>() -> State<S, JOINTS> {
    State {
        pose: Pose {
            place: Vector3::new(S::zero(), S::zero(), real(HEIGHT)),
            ..Pose::origin()
        },
        positions: SVector::from_fn(|i, _| real([0.0, BENT, -2.0 * BENT][i % 3])),
        speeds: Whole::zeros(),
    }
}

/// Springs and dampers that pull it to a pose and to joint positions, as accelerations. All feet stand.
pub fn aim<S: Real>(state: &State<S, JOINTS>, target: &State<S, JOINTS>) -> Aim<S, JOINTS, FEET> {
    let (spring, damper): (S, S) = (real(100.0), real(20.0));
    let off = target.pose.minus(&state.pose);
    let speeds = &state.speeds;
    Aim {
        accelerations: Whole {
            moving: off.fixed_rows::<3>(0) * spring - speeds.moving * damper,
            turning: off.fixed_rows::<3>(3) * spring - speeds.turning * damper,
            joints: (target.positions - state.positions) * spring - speeds.joints * damper,
        },
        feet: [Step::Stands(Vector3::z()); FEET],
    }
}
