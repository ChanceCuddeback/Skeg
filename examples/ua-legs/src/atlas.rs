//! The hydraulic Atlas that Boston Dynamics built for the DARPA Robotics Challenge of 2015: 1.9 m, 175 kg, and 29 joints here, because its neck does not move.
//!
//! The numbers are those that MIT published for it. The smaller Atlas that did backflips from 2017 on is another robot, and nobody published anything about it that would be enough for a simulation.
//!
//! What it does with that is the same code as for the [G1](crate::g1): [`humanoid`] and `skeg-body`. It is 5.3 times as heavy and 1.3 times as large, so its steps and jumps take a bit longer, and it needs other numbers for what
//! counts as a foot on the ground.

use skeg::{
    nalgebra::{SVector, UnitQuaternion, Vector2, Vector3},
    real::{Real, real},
};
use skeg_body::{
    Aim, Effort, Feel, Floating, Foot, Gait, Guess, HeightMap, Inertial, Leap, Limb, Limbs, Look,
    Motor, Noise, Pose, Sense, State, Touch, Walk, Weights, Whole, WholeBody,
    stride::{Move, Rhythm, Stride},
};

pub use crate::{
    atlas_links::PARTS,
    humanoid::{CORNERS, Control, JOINTS, Strides, once, outing, strider, stroll},
};
use crate::{
    atlas_links::{FASTEST, LIMBS, PAIRS, PELVIS, REST, ROTOR},
    explore::Limits,
    eye::{Eye, Map},
    humanoid::{self, limb},
};

/// Where its gyroscope and its accelerometer are in its pelvis, in m. The description does not say that, so this is a guess.
pub const SENSOR: [f64; 3] = [-0.09, 0.0, -0.012];

/// Friction in each joint, in N m. The controller does not know about it. The seals of hydraulic motors stick, but nobody published how much, so this is a guess.
pub const STICKY: f64 = 2.0;

/// Its motors. The description only says how strong they are and how fast they can be. Oil flows through a valve, so the faster a piston moves, the less pressure is left. Here, that begins at three quarters of its speed.
pub fn motors() -> [Motor<f64>; JOINTS] {
    core::array::from_fn(|i| {
        let strongest = PARTS[i].strongest;
        Motor::new(strongest, strongest, 0.75 * FASTEST[i], FASTEST[i])
    })
}

/// All of it.
///
/// # Panics
///
/// If somebody changed the numbers to some that no robot has.
pub fn robot() -> Floating<f64, JOINTS> {
    humanoid::robot(PELVIS, &PARTS, &[ROTOR; JOINTS])
}

/// The corners of its soles: first the left foot, and first the heel. The soles are 26 cm long and 13 cm wide, and it keeps away from their edges by 1 cm.
pub fn feet<S: Real>(friction: f64) -> [Foot<S>; CORNERS] {
    core::array::from_fn(|i| {
        let (leg, corner) = (i / 4, i % 4);
        let left = if corner % 2 == 0 { 0.052 } else { -0.052 };
        let ahead = if corner < 2 { -0.0776 } else { 0.1628 };
        Foot {
            link: Some(6 * leg + 5),
            // The axis of the last joint points ahead. So z is ahead, y to the left, and x down.
            at: Vector3::new(real(0.07645), real(left), real(ahead)),
            friction: real(friction),
            strongest: real(2000.0),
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
        moving: Vector3::repeat(real(5.0)),
        turning: real(1.0),
        joints: real(0.05),
        feet: real(10.0),
    })
}

/// All of its parts, a bit larger than they are.
pub fn shape<S: Real>() -> [Limb<S>; LIMBS.len() + REST.len()] {
    core::array::from_fn(|i| {
        limb(match i.checked_sub(LIMBS.len()) {
            None => LIMBS[i],
            Some(i) => REST[i],
        })
    })
}

/// Its shape, so that it does not hit itself. It keeps 5 mm between its parts.
pub fn limbs<S: Real>() -> Limbs<S, { LIMBS.len() }, { PAIRS.len() }> {
    Limbs::new(LIMBS.map(limb), PAIRS, real(0.005), real(20.0))
}

/// How much it counts that it does not turn as a whole while it walks, for each axis of the room.
const CALM: [f64; 3] = [0.7, 0.7, 0.0];

/// What its motors have to do for the usual walk.
pub fn effort_calm(
    control: &Control<f32>,
    limbs: &Limbs<f32, { LIMBS.len() }, { PAIRS.len() }>,
    state: &State<f32, JOINTS>,
    aim: &Aim<f32, JOINTS, CORNERS>,
) -> Option<Effort<f32, JOINTS, CORNERS>> {
    humanoid::effort_calm(control, limbs, state, aim, &CALM)
}

/// Upright with bent knees and hanging arms, on the ground at a height of 0. Its center of mass is above the middle of its soles.
pub fn standing<S: Real>() -> State<S, JOINTS> {
    let leg = [0.0, 0.0, -0.395, 0.8, -0.405, 0.0];
    // The axes of its left arm look the other way.
    let arm = |side: f64| [0.0, -1.3 * side, 1.57, 1.2 * side, 0.0, 0.0, 0.0];
    let positions = SVector::<S, JOINTS>::from_fn(|i, _| {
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

/// Its gyroscope and its accelerometer, as for the G1. The real one has better ones.
pub fn inertial<S: Real>() -> Inertial<S> {
    Inertial {
        pose: Pose {
            place: Vector3::from(SENSOR).map(real),
            turn: UnitQuaternion::identity(),
        },
        turning_noise: real(2e-3),
        acceleration_noise: real(2e-2),
        offset: real(0.02),
        drift: real(1e-4),
    }
}

/// How it knows how it moves.
pub fn sense<S: Real>() -> Sense<S, JOINTS, CORNERS> {
    Sense::new(robot().cast(), feet(1.0), inertial(), real(0.1))
}

/// A foot that carries more than this stands, in N. That has to be clearly less than what a leg of 18 kg pushes while it looks for the ground, or it never notices that it has found it.
const LIGHT: f64 = 90.0;

/// How it knows which feet stand if they have no switches.
pub fn touch<S: Real>() -> Touch<S, JOINTS, CORNERS, 24> {
    let noise = Noise {
        speeds: real(0.05),
        torques: real(5.0),
    };
    Touch::new(
        robot().cast(),
        feet(1.0),
        inertial(),
        noise,
        real(LIGHT),
        real(0.008),
    )
}

/// The head of the real one, a `MultiSense SL`: a lidar that turns on a spindle (a Hokuyo UTM-30LX-EW) and a camera with two lenses 7 cm apart. It looks down by 49°.
///
/// The places are from the description. The makers say that the lidar is off by at most 3 cm, taken as two sigmas. For the camera, that is a guess: 0.3 of a pixel between both pictures with 610 pixels per rad.
pub fn eyes() -> [Eye<f64>; 2] {
    let turn = |pitch| UnitQuaternion::from_euler_angles(0.0, pitch, 0.0);
    // In the description, the axis of the last joint of the back is x. Here, it is z.
    let torso = turn(-core::f64::consts::FRAC_PI_2);
    let looks = turn(LOOKS);
    let in_head = |place: [f64; 3], noise| Eye {
        link: Some(14),
        pose: Pose {
            place: torso * (Vector3::new(0.2546, 0.0, 0.6215) + looks * Vector3::from(place)),
            turn: torso * looks,
        },
        noise,
    };
    [
        in_head([-0.0146, 0.0, 0.103], [0.015, 0.0]),
        in_head([0.0, 0.035, -0.002], [0.0, 0.007]),
    ]
}

/// How far its head looks down, in rad, as in `py/atlas_links.py`.
const LOOKS: f64 = 1.1;

/// What it knows about the ground, at first nothing.
pub fn map() -> Map {
    HeightMap::new(Look {
        cell: 0.04,
        // The soles are 26 cm long and 13 cm wide.
        foot: 0.14,
        // Its eyes are 1.7 m above the ground, so they are not as sure about that as those of the G1.
        rough: 0.03,
        steep: 0.35,
        wander: [0.002, 0.02],
        unsure: 0.05,
    })
}

/// How it feels what the ground is like, as for the G1.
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

/// How it takes steps with the usual walk. Longer legs swing slower.
pub fn walk<S: Real>() -> Walk<S, JOINTS, CORNERS> {
    let gait = Gait {
        groups: [0, 0, 0, 0, 1, 1, 1, 1],
        seconds: real(0.36),
        lift: real(0.08),
        reach: [real(0.45), real(0.27)],
        hurry: real(0.22),
        apart: real(0.2),
        calm: real(0.03),
        stiffness: real(75.0),
    };
    Walk::new(robot().cast(), feet(1.0), gait, &standing())
}

/// The same moves as those of the G1, in the same order: a walk, a jog, and leaps ahead, with a quarter turn, onto a box, back, up, and down from a box.
pub const MOVES: [Move<2>; 8] = [
    Move::Goes(Rhythm {
        seconds: 0.84,
        lands: [0.0, 0.5],
        stays: 0.58,
        lift: 0.08,
    }),
    Move::Goes(Rhythm {
        seconds: 0.7,
        lands: [0.0, 0.5],
        stays: 0.4,
        lift: 0.1,
    }),
    Move::Leaps(Leap {
        over: Vector2::new(0.4, 0.0),
        ..JUMP
    }),
    Move::Leaps(Leap {
        turns: Vector3::new(0.0, 0.0, core::f64::consts::FRAC_PI_2),
        ..JUMP
    }),
    Move::Leaps(Leap {
        flies: 0.44,
        over: Vector2::new(0.5, 0.0),
        low: [0.1, 0.12],
        tucks: 0.1,
        calm: [80.0, 30.0],
        ..JUMP
    }),
    Move::Leaps(Leap {
        over: Vector2::new(-0.3, 0.0),
        ..JUMP
    }),
    Move::Leaps(Leap {
        flies: 0.5,
        settles: 0.8,
        ..JUMP
    }),
    Move::Leaps(Leap {
        flies: 0.44,
        over: Vector2::new(0.5, 0.0),
        low: [0.1, 0.12],
        tucks: 0.1,
        calm: [80.0, 30.0],
        ..JUMP
    }),
];

/// It jumps up on the spot.
const JUMP: Leap = Leap {
    leans: 0.0,
    gathers: 0.47,
    flies: 0.32,
    settles: 0.7,
    over: Vector2::new(0.0, 0.0),
    within: 0.2,
    turns: Vector3::new(0.0, 0.0, 0.0),
    low: [0.1, 0.09],
    tucks: 0.05,
    eases: [0.35, 0.1],
    calm: [80.0, 20.0],
};

/// From where and how high it jumps. For a box of 30 cm, its knees are neither strong nor fast enough.
pub const LIMITS: Limits = Limits {
    there: [0.14, 0.14],
    high: [0.24, 0.33],
};

/// The one that moves it with a look ahead.
pub fn strides(robot: &Floating<f64, JOINTS>, friction: f64) -> Strides {
    let mut strides = Stride::new(
        *robot,
        feet(1.0),
        [0, 0, 0, 0, 1, 1, 1, 1],
        MOVES,
        &standing(),
        0.8,
    );
    strides.planner_mut().ahead_mut().friction = friction;
    strides
}

/// How much the plan for how it turns as a whole counts, for each axis of the room.
const TURNS: [f64; 3] = [0.13, 0.13, 0.0];

/// What its motors have to do to follow that.
pub fn effort_ahead(
    control: &Control<f32>,
    limbs: &Limbs<f32, { LIMBS.len() }, { PAIRS.len() }>,
    state: &State<f32, JOINTS>,
    aim: &Aim<f32, JOINTS, CORNERS>,
    turning: &Vector3<f32>,
    leaps: Option<f64>,
) -> Option<Effort<f32, JOINTS, CORNERS>> {
    let weights = leaps.map_or(TURNS, |calm| [calm; 3]);
    humanoid::effort_ahead(
        control,
        limbs,
        state,
        aim,
        turning,
        &weights,
        leaps.is_some(),
    )
}
