//! A humanoid that you can buy: the G1 of Unitree, with 29 joints and 33 kg.
//!
//! Nothing here is about how it keeps its balance. This only says what the robot is, how it stands, and how it should walk, and `skeg-body` does the rest, with the same code as for the robot with
//! [four legs](crate::four_legs).

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{ComplexField, Matrix3, Quaternion, SVector, UnitQuaternion, Vector2, Vector3},
    real::{Real, real},
};
use skeg_body::{
    Aim, Base, Effort, Feel, Floating, Foot, Found, Gait, Guess, HeightMap, Inertial, Joint, Leap,
    Limb, Limbs, Link, Look, Motor, Noise, Pose, Posture, Pull, Reach, Sense, Sought, State, Touch,
    Walk, Weights, Whole, WholeBody, Wish,
    stride::{Move, Rhythm, Stride, Want},
};

pub use crate::g1_links::{PARTS, Part};
use crate::{
    eye::{Eye, Map},
    g1_links::{LIMBS, PAIRS, PELVIS, REST, ROTOR},
    jump::Jump,
    motors,
};

/// 6 for each leg, 3 for the waist and 7 for each arm.
pub const JOINTS: usize = 29;
/// The four corners of each foot. A flat foot is no more than that.
pub const CORNERS: usize = 8;
/// How fast its hand goes round, in rad/s.
const CIRCLE: f64 = core::f64::consts::TAU / 3.0;
/// How far the middle of a hand is from the last joint of its arm, in m.
const HAND: f64 = 0.03;
/// The motors that it really has. Its controller does not know that they get weaker if they turn fast.
///
/// Which joint has which one is from `UNITREE_G1_29DOF_MIMIC_CFG` in `unitree.py`, next to the file in [`motors`](mod@crate::motors). The ankles and the waist, but for its yaw, have two small ones for each joint.
pub fn motors() -> [Motor<f64>; JOINTS] {
    PARTS.map(|part| {
        let name = part.name;
        let is = |ends: &[&str]| ends.iter().any(|end| name.ends_with(end));
        if is(&["hip roll", "knee"]) {
            motors::n7520_22()
        } else if is(&["hip pitch", "hip yaw", "waist yaw"]) {
            motors::n7520_14()
        } else if is(&["wrist pitch", "wrist yaw"]) {
            motors::w4010()
        } else if is(&["ankle pitch", "ankle roll", "waist roll", "waist pitch"]) {
            motors::n5020().together(2.0)
        } else {
            motors::n5020()
        }
    })
}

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
    robot_of(&PARTS)
}

/// The same with other parts, such as other hands.
///
/// # Panics
///
/// If these are numbers that no robot has.
pub fn robot_of(parts: &[Part; JOINTS]) -> Floating<f64, JOINTS> {
    let full =
        |[xx, xy, xz, yy, yz, zz]: [f64; 6]| Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz);
    let (mass, center, inertia) = PELVIS;
    let base = Base {
        mass,
        center: center.into(),
        inertia: full(inertia),
    };
    let links = parts.map(|part| {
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
    control_of(&robot(), friction)
}

/// The same for a robot with other parts.
pub fn control_of<S: Real>(robot: &Floating<f64, JOINTS>, friction: f64) -> Control<S> {
    WholeBody::new(
        robot.cast(),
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

fn limb<S: Real>((link, ends, radius): (Option<usize>, [[f64; 3]; 2], f64)) -> Limb<S> {
    Limb {
        link,
        ends: ends.map(|end| Vector3::from(end).map(real)),
        radius: real(radius),
    }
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

/// How quickly it stops turning as a whole, in 1/s, and how much that counts, for each axis of the room: roll, pitch and yaw.
///
/// About z, it may turn: its arms and legs swing anyway, and it also walks curves.
const CALMS: f64 = 5.0;
const CALM: [f64; 3] = [10.0, 10.0, 0.0];
/// The same for high steps. In pitch, it counts less there.
///
/// Its legs swing ahead and back, and only its waist and its arms can make up for that. On stairs of 10 cm, that takes more than they have: its waist gets to its end, and its motors to their limits. Then its hips throw its trunk up, and it falls.
const CALM_CLIMB: [f64; 3] = [10.0, 3.0, 0.0];

/// It should not turn about its center of mass, whichever parts of it move. (Regulation of the centroidal angular momentum.)
///
/// [`Walk`] plans its steps as if all of its mass were in one point, which cannot turn. Without this, the controller is free to throw its trunk and its arms around to push its center of mass to where that plan wants it.
pub fn calm<S: Real>(
    robot: &Floating<S, JOINTS>,
    state: &State<S, JOINTS>,
) -> [Option<Pull<S, JOINTS>>; 3] {
    calm_by(robot, state, &CALM)
}

fn calm_by<S: Real>(
    robot: &Floating<S, JOINTS>,
    state: &State<S, JOINTS>,
    weights: &[f64; 3],
) -> [Option<Pull<S, JOINTS>>; 3] {
    let (turns, anyway) = robot.center_turns(state);
    let [_, now] = robot.momentum(state);
    core::array::from_fn(|axis| {
        (weights[axis] > 0.0).then(|| Pull {
            along: turns[axis],
            by: -now[axis] * real::<S>(CALMS) - anyway[axis],
            weight: real::<S>(weights[axis]) / robot.total_mass(),
        })
    })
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

/// The same, and it does not turn as a whole, as [`calm`] says. For walking on ground without high steps.
///
/// Its trunk and its arms are quieter then, and it survives more shoves. For high steps, there is [`effort_climb`].
pub fn effort_calm<S: Real>(
    control: &Control<S>,
    limbs: &Limbs<S, { LIMBS.len() }, { PAIRS.len() }>,
    state: &State<S, JOINTS>,
    aim: &Aim<S, JOINTS, CORNERS>,
) -> Option<Effort<S, JOINTS, CORNERS>> {
    let bounds = limbs.bounds::<JOINTS, NEAR>(control.robot(), state);
    let calm = calm(control.robot(), state);
    control.step_towards::<3, 33, NEAR, { 98 + NEAR }>(state, aim, &calm, &bounds)
}

/// The same for stairs, where somebody chooses its steps. It does not turn to the side, but it may turn a bit ahead and back, as its legs need that there.
///
/// It gets up stairs of 13 cm, and falls on most of them with [`effort`] and on all with [`effort_calm`]. But on the ground, it does not survive more shoves than with [`effort`].
pub fn effort_climb<S: Real>(
    control: &Control<S>,
    limbs: &Limbs<S, { LIMBS.len() }, { PAIRS.len() }>,
    state: &State<S, JOINTS>,
    aim: &Aim<S, JOINTS, CORNERS>,
) -> Option<Effort<S, JOINTS, CORNERS>> {
    let bounds = limbs.bounds::<JOINTS, NEAR>(control.robot(), state);
    let calm = calm_by(control.robot(), state, &CALM_CLIMB);
    control.step_towards::<3, 33, NEAR, { 98 + NEAR }>(state, aim, &calm, &bounds)
}

/// The same, and it also moves as somebody else wants, such as with a hand.
pub fn effort_towards<S: Real>(
    control: &Control<S>,
    limbs: &Limbs<S, { LIMBS.len() }, { PAIRS.len() }>,
    state: &State<S, JOINTS>,
    aim: &Aim<S, JOINTS, CORNERS>,
    pulls: &[Option<Pull<S, JOINTS>>; 6],
) -> Option<Effort<S, JOINTS, CORNERS>> {
    let bounds = limbs.bounds::<JOINTS, NEAR>(control.robot(), state);
    control.step_towards::<6, 36, NEAR, { 98 + NEAR }>(state, aim, pulls, &bounds)
}

/// Its controller if it follows a plan of its whole body. Then its joints matter more, and its center of mass also counts for its height.
pub fn follower<S: Real>(friction: f64) -> Control<S> {
    control(friction)
        .with_center([true; 3])
        .with_weights(Weights {
            moving: Vector3::repeat(real(5.0)),
            turning: real(2.0),
            joints: real(0.3),
            feet: real(10.0),
        })
}

/// Where its right hand should be: from 1 s on, it goes to a circle in front of it, and round that every 3 s. The circle has a radius of 10 cm and stands upright.
pub fn circle<S: Real>(time: S) -> Sought<S> {
    let c = real::<S>;
    let state = standing::<S>();
    let hangs = hand::<S>(1).pose(&robot().cast(), &state).place;
    let around = |time: S| {
        let (sin, cos) = ComplexField::sin_cos((time - c(3.0)) * c(CIRCLE));
        let middle = Vector3::new(c(0.3), c(-0.2), c(0.95));
        middle + Vector3::new(S::zero(), cos, sin) * c(0.1)
    };
    // It gets there with a smooth start and a smooth end.
    let part = FloatCore::max(
        FloatCore::min((time - S::one()) / c(2.0), S::one()),
        S::zero(),
    );
    let share = part * part * (c(3.0) - part * c(2.0));
    let faster = part * (S::one() - part) * c(3.0);
    let (goal, h) = (around(time), c(1e-2));
    let moves = (around(time + h) - around(time - h)) / (h + h);
    Sought {
        pose: Pose {
            place: hangs + (goal - hangs) * share,
            turn: UnitQuaternion::identity(),
        },
        moving: moves * share + (goal - hangs) * faster,
        turning: Vector3::zeros(),
    }
}

/// Upright with bent knees and hanging arms, on the ground at a height of 0.
pub fn standing<S: Real>() -> State<S, JOINTS> {
    let leg = [-0.33, 0.0, 0.0, 0.66, -0.33, 0.0];
    let arm = |side: f64| [0.2, 0.25 * side, 0.0, 1.28, 0.0, 0.0, 0.0];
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

/// Its gyroscope and its accelerometer: cheap ones that expect some shaking.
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
    sense_of(&robot())
}

/// The same for a robot with other parts.
pub fn sense_of<S: Real>(robot: &Floating<f64, JOINTS>) -> Sense<S, JOINTS, CORNERS> {
    Sense::new(robot.cast(), feet(1.0), inertial(), real(0.1))
}

/// How it knows which feet stand if they have no switches.
pub fn touch<S: Real>() -> Touch<S, JOINTS, CORNERS, 24> {
    touch_of(&robot())
}

/// The same for a robot with other parts.
pub fn touch_of<S: Real>(robot: &Floating<f64, JOINTS>) -> Touch<S, JOINTS, CORNERS, 24> {
    let noise = Noise {
        speeds: real(0.05),
        torques: real(1.0),
    };
    Touch::new(
        robot.cast(),
        feet(1.0),
        inertial(),
        noise,
        real(40.0),
        real(0.008),
    )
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
    walk_of(&robot())
}

/// The same for a robot with other parts.
pub fn walk_of<S: Real>(robot: &Floating<f64, JOINTS>) -> Walk<S, JOINTS, CORNERS> {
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
    Walk::new(robot.cast(), feet(1.0), gait, &standing())
}

/// It walks or jogs, and looks 0.8 s ahead. For a computer: it takes 500 KB and some ms for each plan.
pub type Strides = Stride<JOINTS, CORNERS, 2, 10, 16, 17, 20, 8>;

/// Its moves: 0 is a walk, and 1 is a jog, in which both feet are off the ground for a moment after each step. The others happen once: 2 is a jump ahead, 3 one with a quarter turn to the left, 4 one onto a box, if it sees one there, 5 one back, 6 one that is as high as it can, and 7 one down from a box.
pub const MOVES: [Move<2>; 8] = [
    Move::Goes(Rhythm {
        seconds: 0.7,
        lands: [0.0, 0.5],
        stays: 0.58,
        lift: 0.06,
    }),
    Move::Goes(Rhythm {
        seconds: 0.6,
        lands: [0.0, 0.5],
        stays: 0.4,
        lift: 0.08,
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
        flies: 0.4,
        over: Vector2::new(0.42, 0.0),
        low: [0.08, 0.16],
        tucks: 0.35,
        ..JUMP
    }),
    Move::Leaps(Leap {
        over: Vector2::new(-0.3, 0.0),
        ..JUMP
    }),
    Move::Leaps(Leap {
        flies: 0.5,
        settles: 0.7,
        ..JUMP
    }),
    Move::Leaps(Leap {
        flies: 0.36,
        over: Vector2::new(0.42, 0.0),
        low: [0.08, 0.1],
        tucks: 0.1,
        ..JUMP
    }),
];

/// It jumps up on the spot.
const JUMP: Leap = Leap {
    gathers: 0.4,
    flies: 0.32,
    settles: 0.6,
    over: Vector2::new(0.0, 0.0),
    within: 0.15,
    turns: Vector3::new(0.0, 0.0, 0.0),
    low: [0.08, 0.07],
    tucks: 0.05,
    eases: [0.3, 0.1],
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
const TURNS: [f64; 3] = [2.0, 2.0, 0.0];
/// The same for a leap. In the air, nothing can turn it any more.
const LEAPS: [f64; 3] = [20.0, 20.0, 20.0];

/// Its controller if it follows such a plan. Its joints matter more then: in a jog, it would throw its arms around otherwise, and fall because of that.
pub fn strider(control: &Control<f32>) -> Control<f32> {
    control.with_center([true; 3]).with_weights(Weights {
        moving: Vector3::repeat(10.0),
        turning: 3.0,
        joints: 0.3,
        feet: 10.0,
    })
}

/// What its motors have to do for that. The same as [`effort_calm`], but the plan says how it should turn as a whole.
pub fn effort_ahead(
    control: &Control<f32>,
    limbs: &Limbs<f32, { LIMBS.len() }, { PAIRS.len() }>,
    state: &State<f32, JOINTS>,
    aim: &Aim<f32, JOINTS, CORNERS>,
    turning: &Vector3<f32>,
    leaps: bool,
) -> Option<Effort<f32, JOINTS, CORNERS>> {
    let bounds = limbs.bounds::<JOINTS, NEAR>(control.robot(), state);
    let (turns, anyway) = control.robot().center_turns(state);
    let weights = if leaps { LEAPS } else { TURNS };
    let control = &if leaps {
        // Its legs stretch as fast as they have to, whatever they look like while it stands.
        control.with_joints(SVector::from_fn(|i, _| if i < 12 { 1e-3 } else { 0.3 }))
    } else {
        *control
    };
    let pulls = core::array::from_fn::<_, 3, _>(|axis| {
        (weights[axis] > 0.0).then(|| Pull {
            along: turns[axis],
            by: turning[axis] - anyway[axis],
            weight: real::<f32>(weights[axis]) / control.robot().total_mass(),
        })
    });
    control.step_towards::<3, 33, NEAR, { 98 + NEAR }>(state, aim, &pulls, &bounds)
}

/// Where somebody wants it to go if it can also jog: it walks for a while, jogs, and walks again until it stands.
pub fn outing(time: f64) -> Want {
    let (what, ahead) = match time {
        t if t < 2.0 => (0, 0.0),
        t if t < 5.0 => (0, 0.5),
        t if t < 9.0 => (1, 1.0),
        t if t < 11.0 => (0, 0.5),
        _ => (0, 0.0),
    };
    Want {
        what,
        wish: Wish {
            moving: Vector2::new(ahead, 0.0),
            turning: 0.0,
        },
    }
}

/// It does this leap as soon as it can from 1 s on, until it `has` done it, and then stands.
pub fn once(what: usize, time: f64, has: bool) -> Want {
    Want {
        what: if time >= 1.0 && !has { what } else { 0 },
        wish: Wish {
            moving: Vector2::zeros(),
            turning: 0.0,
        },
    }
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

/// How it reaches for something with the middle of its left (0) or its right hand (1). It does not matter much how the hand is turned.
pub fn hand<S: Real>(side: usize) -> Reach<S> {
    Reach {
        link: Some(21 + 7 * side),
        at: Pose {
            place: Vector3::new(real(HAND), S::zero(), S::zero()),
            turn: UnitQuaternion::identity(),
        },
        weights: [real(5.0), S::zero()],
    }
}

/// Where it reaches for something in the example `reach`, in m: up on a shelf, in front of its chest, far to its right, and close to the ground.
pub const PLACES: [[f64; 3]; 4] = [
    [0.3, -0.25, 1.45],
    [0.35, 0.1, 1.0],
    [0.15, -0.6, 0.8],
    [0.35, -0.15, 0.2],
];

/// How it crouches, leans and stretches to put a hand somewhere, with its feet flat where they are, its limbs apart, and without falling over.
///
/// `start` is a posture to look from, such as [`standing`].
pub fn reaching(
    side: usize,
    goal: Vector3<f64>,
    start: &State<f64, JOINTS>,
) -> Option<Found<f64, JOINTS>> {
    let ends = [0, 1].map(|end| SVector::from_fn(|i, _| PARTS[i].ends[end]));
    let posture = Posture::<f64, JOINTS, { JOINTS + 6 }>::new(robot(), standing())
        .with_ends(ends[0], ends[1])
        // Rather bend a bit more everywhere than one joint a lot.
        .with_ease(0.01)
        // It is there after some 30, but takes its time to find the most relaxed way to stand there.
        .with_rounds(400);
    let soles = [5, 11].map(|link| Reach {
        link: Some(link),
        at: feet_middle(link),
        weights: [10.0, 10.0],
    });
    let hand = Reach {
        weights: [3.0, 0.0],
        ..hand(side)
    };
    let goal = Pose {
        place: goal,
        turn: UnitQuaternion::identity(),
    };
    let stands = standing::<f64>();
    let limbs = limbs::<f64>();
    posture.find::<18, { CORNERS + NEAR }, { JOINTS + 6 + CORNERS + NEAR }>(
        start,
        |robot, state| {
            let [left, right] =
                soles.map(|sole| sole.steps(robot, state, &sole.pose(robot, &stands)));
            let rows = [left, right, hand.steps(robot, state, &goal)];
            let corners = feet(1.0).map(|foot| robot.point(&stands, foot.link, &foot.at));
            let edges = robot.balance(state, &corners, 0.02);
            let gaps: [_; NEAR] = limbs.gaps(robot, state);
            (
                core::array::from_fn(|i| rows[i / 6][i % 6]),
                core::array::from_fn(|i| {
                    if i < CORNERS {
                        edges[i]
                    } else {
                        gaps[i - CORNERS]
                    }
                }),
            )
        },
    )
}

/// The middle of a sole, on its link.
fn feet_middle(link: usize) -> Pose<f64> {
    let corners = feet::<f64>(1.0);
    let its = corners.iter().filter(|foot| foot.link == Some(link));
    Pose {
        place: its.fold(Vector3::zeros(), |sum, foot| sum + foot.at) / 4.0,
        turn: UnitQuaternion::identity(),
    }
}

/// A jump over some distance, from standing to standing. It believes that the ground is as slippery as `friction` says.
pub fn jump(ahead: f64, friction: f64) -> Jump<JOINTS, CORNERS, { 3 * CORNERS }> {
    let start = standing::<f64>();
    let mut goal = start;
    goal.pose.place.x += ahead;
    Jump {
        robot: robot(),
        // Together, that is 5 times its weight.
        feet: feet(friction).map(|foot| Foot {
            strongest: 200.0,
            ..foot
        }),
        strongest: SVector::from_fn(|i, _| PARTS[i].strongest),
        motors: None,
        ends: [0, 1].map(|end| SVector::from_fn(|i, _| PARTS[i].ends[end])),
        start,
        goal,
        air: [22, 34],
        flight: 0.24,
    }
}
