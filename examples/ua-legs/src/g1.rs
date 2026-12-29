//! A humanoid that you can buy: the G1 of Unitree, with 29 joints and 33 kg.
//!
//! Nothing here is about how it keeps its balance. This only says what the robot is, how it stands, and how it should walk, and `skeg-body` does the rest, with the same code as for the robot with
//! [four legs](crate::four_legs).

use skeg::{
    nalgebra::{Matrix3, Quaternion, SVector, UnitQuaternion, Vector2, Vector3},
    real::{Real, real},
};
use skeg_body::{
    Aim, Base, Effort, Feel, Floating, Foot, Gait, Guess, HeightMap, Inertial, Joint, Limb, Limbs,
    Link, Look, Pose, Sense, State, Touch, Walk, Weights, Whole, WholeBody, Wish,
};

pub use crate::g1_links::PARTS;
use crate::{
    eye::{Eye, Map},
    g1_links::{LIMBS, PAIRS, PELVIS, ROTOR},
};

/// 6 for each leg, 3 for the waist and 7 for each arm.
pub const JOINTS: usize = 29;
/// The four corners of each foot. A flat foot is no more than that.
pub const CORNERS: usize = 8;
/// Where the gyroscope and the accelerometer are in its pelvis, in m.
pub const SENSOR: [f64; 3] = [0.04525, 0.0, -0.08339];

/// Its controller.
pub type Control<S> = WholeBody<S, JOINTS, CORNERS, 53, 30, 98>;

/// All of it, as Unitree describes it.
///
/// # Panics
///
/// If somebody changed the numbers to some that no robot has.
pub fn robot() -> Floating<f64, JOINTS> {
    let full =
        |[xx, xy, xz, yy, yz, zz]: [f64; 6]| Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz);
    let (mass, center, inertia) = PELVIS;
    let base = Base {
        mass,
        center: center.into(),
        inertia: full(inertia),
    };
    let links = PARTS.map(|part| {
        let [w, x, y, z] = part.turn;
        Link {
            parent: part.parent,
            joint: Joint::Hinge,
            place: part.place.into(),
            turn: UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)).to_rotation_matrix(),
            mass: part.mass,
            center: part.center.into(),
            inertia: full(part.inertia),
            rotor: ROTOR,
        }
    });
    Floating::new(base, links).expect("numbers that a robot can have")
}

/// The corners of its soles: first the left foot, and first the heel. The soles are 17 cm long and 6 cm wide, and it keeps away from their edges by 5 mm.
pub fn feet<S: Real>(friction: f64) -> [Foot<S>; CORNERS] {
    core::array::from_fn(|i| {
        let (leg, corner) = (i / 4, i % 4);
        let side = if corner % 2 == 0 { 1.0 } else { -1.0 };
        // The axis of the last joint points ahead. So z is ahead, y to the left, and x down.
        let [ahead, left] = if corner < 2 {
            [-0.045, 0.025 * side]
        } else {
            [0.115, 0.025 * side]
        };
        Foot {
            link: Some(6 * leg + 5),
            at: Vector3::new(real(0.035), real(left), real(ahead)),
            friction: real(friction),
            strongest: real(400.0),
        }
    })
}

/// It believes that the ground is as slippery as that.
pub fn control<S: Real>(friction: f64) -> Control<S> {
    WholeBody::new(
        robot().cast(),
        feet(friction),
        SVector::from_fn(|i, _| real(PARTS[i].strongest)),
    )
    .with_ends(
        SVector::from_fn(|i, _| real(PARTS[i].ends[0])),
        SVector::from_fn(|i, _| real(PARTS[i].ends[1])),
    )
    .with_center([true, true, false])
    .with_weights(Weights {
        moving: Vector3::new(real(5.0), real(5.0), real(5.0)),
        turning: real(1.0),
        joints: real(0.05),
        feet: real(10.0),
    })
}

/// How many pairs of limbs may be close to each other at the same time.
pub const NEAR: usize = 16;

/// Its shape, so that it does not hit itself. It keeps 5 mm between its parts.
pub fn limbs<S: Real>() -> Limbs<S, { LIMBS.len() }, { PAIRS.len() }> {
    let shapes = LIMBS.map(|(link, ends, radius)| Limb {
        link,
        ends: ends.map(|end| Vector3::from(end).map(real)),
        radius: real(radius),
    });
    Limbs::new(shapes, PAIRS, real(0.005), real(20.0))
}

/// What its motors have to do, without hitting itself.
pub fn effort<S: Real>(
    control: &Control<S>,
    limbs: &Limbs<S, { LIMBS.len() }, { PAIRS.len() }>,
    state: &State<S, JOINTS>,
    aim: &Aim<S, JOINTS, CORNERS>,
) -> Option<Effort<S, JOINTS, CORNERS>> {
    let bounds = limbs.bounds::<JOINTS, NEAR>(control.robot(), state);
    control.step_within::<NEAR, { 98 + NEAR }>(state, aim, &bounds)
}

/// Upright with bent knees and hanging arms, on the ground at a height of 0.
pub fn standing<S: Real>() -> State<S, JOINTS> {
    let leg = [-0.33, 0.0, 0.0, 0.66, -0.33, 0.0];
    let arm = |side: f64| [0.2, 0.25 * side, 0.0, 1.28, 0.0, 0.0, 0.0];
    let positions = SVector::from_fn(|i, _| {
        real(match i {
            0..12 => leg[i % 6],
            12..15 => 0.0,
            15..22 => arm(1.0)[i - 15],
            _ => arm(-1.0)[i - 22],
        })
    });
    let mut state = State {
        pose: Pose::origin(),
        positions,
        speeds: Whole::zeros(),
    };
    let robot = robot().cast::<S>();
    let foot = feet::<S>(1.0)[0];
    state.pose.place.z = -robot.point(&state, foot.link, &foot.at).z;
    state
}

/// How it knows how it moves.
pub fn sense<S: Real>() -> Sense<S, JOINTS, CORNERS> {
    let inertial = Inertial {
        pose: Pose {
            place: Vector3::from(SENSOR).map(real),
            turn: UnitQuaternion::identity(),
        },
        turning_noise: real(2e-3),
        acceleration_noise: real(2e-2),
        offset: real(0.02),
        drift: real(1e-4),
    };
    Sense::new(robot().cast(), feet(1.0), inertial, real(0.1))
}

/// How it knows which feet stand if they have no switches.
pub fn touch<S: Real>() -> Touch<S, JOINTS, CORNERS, 24> {
    let sensor = Pose {
        place: Vector3::from(SENSOR).map(real),
        turn: UnitQuaternion::identity(),
    };
    Touch::new(robot().cast(), feet(1.0), sensor, real(40.0), real(0.008))
}

/// Its lidar (a Livox MID-360, which hangs upside down in the head) and its depth camera (an Intel `RealSense` D435i, which looks down by 48°).
///
/// The places are from `g1_29dof_rev_1_0.urdf` in `unitree_ros` of Unitree (`mid360_joint` and `d435_joint`, both on the torso). The noise is from what the makers say: 2 cm for the lidar, and for
/// the camera at most 2 % at 2 m, taken as two sigmas. It grows with the square of the distance.
pub fn eyes() -> [Eye<f64>; 2] {
    let turn = |roll, pitch| UnitQuaternion::from_euler_angles(roll, pitch, 0.0);
    // In the file, the axis of the last joint of the waist is y. Here, it is z.
    let torso = turn(core::f64::consts::FRAC_PI_2, 0.0);
    let on_torso = |place: [f64; 3], turn, noise| Eye {
        link: Some(14),
        pose: Pose {
            place: torso * Vector3::from(place),
            turn: torso * turn,
        },
        noise,
    };
    [
        on_torso(
            [0.000_283_5, 0.000_03, 0.428_434],
            turn(core::f64::consts::PI, 0.051_120_693_790_913_91),
            [0.02, 0.0],
        ),
        on_torso(
            [0.057_623_5, 0.017_53, 0.429_87],
            turn(0.0, 0.830_776_723_949_300_9),
            [0.0, 0.005],
        ),
    ]
}

/// What it knows about the ground, at first nothing.
pub fn map() -> Map {
    HeightMap::new(Look {
        cell: 0.04,
        // The soles are 17 cm long and 6 cm wide.
        foot: 0.1,
        rough: 0.02,
        steep: 0.35,
        // `Sense` drifts by up to 7 cm within 18 s and 4 m on level ground, and not while it stands.
        wander: [0.002, 0.02],
        unsure: 0.05,
    })
}

/// How it feels what the ground is like. At first, it believes that it is as slippery as that, and it never believes in more.
pub fn feel<S: Real>(friction: f64) -> Feel<S, JOINTS, CORNERS> {
    let guess = Guess {
        friction: real(friction),
        slip: real(0.1),
        noise: real(3e-3),
        steep: real(0.1),
        bends: real(0.1),
    };
    Feel::new(robot().cast(), feet(1.0), guess)
}

/// How it takes steps.
pub fn walk<S: Real>() -> Walk<S, JOINTS, CORNERS> {
    let gait = Gait {
        groups: [0, 0, 0, 0, 1, 1, 1, 1],
        seconds: real(0.3),
        lift: real(0.06),
        reach: [real(0.35), real(0.2)],
        hurry: real(0.18),
        apart: real(0.16),
        calm: real(0.03),
        stiffness: real(100.0),
    };
    Walk::new(robot().cast(), feet(1.0), gait, &standing())
}

/// Where somebody wants it to go. For 3 s, it may stand. Then it goes ahead, to the left and round a curve, and after 15 s, it may stand again.
pub fn stroll<S: Real>(time: S) -> Wish<S> {
    let c = real::<S>;
    let (ahead, left, turning) = match time {
        t if t < c(3.0) => (0.0, 0.0, 0.0),
        t if t < c(7.0) => (0.4, 0.0, 0.0),
        t if t < c(10.0) => (0.0, 0.15, 0.0),
        t if t < c(15.0) => (0.3, 0.0, 0.4),
        _ => (0.0, 0.0, 0.0),
    };
    Wish {
        moving: Vector2::new(c(ahead), c(left)),
        turning: c(turning),
    }
}
