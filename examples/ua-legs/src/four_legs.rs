//! A made-up robot of 12 kg with four legs, like those that you can buy, and how it stands.

use skeg::{
    manifold::Manifold,
    nalgebra::{Matrix3, Rotation3, SVector, UnitQuaternion, Vector2, Vector3},
    real::{Real, real},
};
use skeg_body::{
    Aim, Base, Feel, Floating, Foot, Gait, Guess, HeightMap, Inertial, Joint, Limb, Link, Look,
    Motor, Noise, Pose, Sense, State, Step, Touch, Walk, Weights, Whole, WholeBody, Wish,
};

use crate::{
    eye::{Eye, Map},
    jump::Jump,
    motors,
};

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

/// How far each joint of a leg can turn, in rad. A knee cannot become straight.
pub const ENDS: [[f64; 2]; 3] = [[-0.9, 0.9], [-1.0, 2.8], [-2.7, -0.5]];

/// Its controller.
pub type Control<S> = WholeBody<S, JOINTS, FEET, 24, 18, 44>;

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

/// Its parts, a bit larger than they are: a trunk, and a thigh and a shin for each leg.
pub fn shape<S: Real>() -> [Limb<S>; 1 + 2 * FEET] {
    let line = |link, ends: [[f64; 3]; 2], radius| Limb {
        link,
        ends: ends.map(|end| Vector3::from(end).map(real)),
        radius: real(radius),
    };
    core::array::from_fn(|i| match i {
        0 => line(None, [[-0.17, 0.0, 0.0], [0.17, 0.0, 0.0]], 0.08),
        _ => line(
            Some(3 * ((i - 1) / 2) + 1 + (i - 1) % 2),
            [[0.0; 3], [THIGH, 0.0, 0.0]],
            0.02,
        ),
    })
}

/// It believes that the ground is as slippery as that.
pub fn control<S: Real>(friction: f64) -> Control<S> {
    WholeBody::new(
        robot().cast(),
        feet(friction),
        SVector::repeat(real(STRONGEST)),
    )
    .with_ends(
        SVector::from_fn(|i, _| real(ENDS[i % 3][0])),
        SVector::from_fn(|i, _| real(ENDS[i % 3][1])),
    )
    .with_weights(Weights {
        // Rather drift to the side than fall down.
        moving: Vector3::new(S::one(), S::one(), real(3.0)),
        turning: S::one(),
        joints: real(0.01),
        feet: real(10.0),
    })
}

/// The motors that it really has. It is like robots that you can buy, so they are those of a [Go2](crate::go2), but without the second gear at the knees. Its controller does not know that.
pub fn motors() -> [Motor<f64>; JOINTS] {
    [motors::go2(); JOINTS]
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

/// Where the body should be, how it should move there, and how that should change.
#[derive(Clone, Copy, Debug)]
pub struct Wanted<S: Real> {
    /// Where, and how it is turned.
    pub pose: Pose<S>,
    /// How fast, in the axes of the room.
    pub moving: Vector3<S>,
    /// How that changes.
    pub speeding: Vector3<S>,
}

/// Springs and dampers that pull its body to where it should be, and its joints to how it stands. All feet stand.
pub fn aim<S: Real>(state: &State<S, JOINTS>, wanted: &Wanted<S>) -> Aim<S, JOINTS, FEET> {
    let (spring, damper): (S, S) = (real(100.0), real(20.0));
    let off = wanted.pose.minus(&state.pose);
    let speeds = &state.speeds;
    Aim {
        accelerations: Whole {
            moving: off.fixed_rows::<3>(0) * spring
                + (wanted.moving - speeds.moving) * damper
                + wanted.speeding,
            turning: off.fixed_rows::<3>(3) * spring - speeds.turning * damper,
            joints: (standing::<S>().positions - state.positions) * spring - speeds.joints * damper,
        },
        feet: [Step::Stands(Vector3::z()); FEET],
    }
}

/// Somewhere between two times, it goes from 0 to 1 and back to 0. How far it is, how fast that changes, and how that changes.
fn there_and_back<S: Real>(time: S, from: f64, to: f64) -> [S; 3] {
    let length: S = real(to - from);
    let part = (time - real(from)) / length;
    if part <= S::zero() || part >= S::one() {
        return [S::zero(); 3];
    }
    // (64 p³ (1 - p)³): smooth also at both ends.
    let (p, q) = (part, S::one() - part);
    let both = p * q;
    let c = real::<S>;
    [
        c(64.0) * both * both * both,
        c(192.0) * both * both * (q - p) / length,
        c(384.0) * both * (q * q - c(3.0) * both + p * p) / (length * length),
    ]
}

/// What it does in 10.5 s, on a ground at a height of 0 and with round feet of 2 cm:
///
/// 1. it sways to all sides and turns,
/// 2. it moves away from its left front leg, lifts that by 10 cm, and puts it down again,
/// 3. it stands, whatever happens to it.
pub fn story<S: Real>(time: S, state: &State<S, JOINTS>) -> Aim<S, JOINTS, FEET> {
    const FOOT: usize = 0;
    let c = real::<S>;
    let mut wanted = Wanted {
        pose: standing::<S>().pose,
        moving: Vector3::zeros(),
        speeding: Vector3::zeros(),
    };
    let mut turn = Vector3::zeros();
    let mut go = |from: f64, to: f64, way: [f64; 3], turning: [f64; 3]| {
        let [far, speed, change] = there_and_back(time, from, to);
        let way = Vector3::from(way.map(c));
        wanted.pose.place += way * far;
        wanted.moving += way * speed;
        wanted.speeding += way * change;
        turn += Vector3::from(turning.map(c)) * far;
    };
    go(0.2, 1.6, [0.06, 0.0, -0.05], [0.0, 0.2, 0.0]);
    go(1.2, 2.6, [-0.05, 0.05, 0.0], [0.2, 0.0, 0.3]);
    go(2.2, 3.6, [0.0, -0.05, 0.02], [-0.2, 0.0, -0.3]);
    go(3.4, 6.4, [-0.07, -0.05, 0.0], [0.0; 3]);
    wanted.pose.place.z += c(0.02);
    wanted.pose.turn = UnitQuaternion::from_scaled_axis(turn);
    let mut aim = aim(state, &wanted);

    let (up, down) = (4.3, 5.5);
    if time > c(up) && time < c(down) {
        // From where it stood and back, and pressing a bit into the ground at the end, so that it surely touches it.
        let [far, speed, change] = there_and_back(time, up, down);
        let foot = feet::<S>(1.0)[FOOT];
        let robot = robot().cast::<S>();
        let (place, moves) = robot.moving_point(state, foot.link, &foot.at);
        let home = robot.point(&standing(), foot.link, &foot.at)
            + Vector3::new(S::zero(), S::zero(), c(0.018));
        let up = Vector3::new(S::zero(), S::zero(), c(0.1));
        let (spring, damper) = (c(400.0), c(40.0));
        aim.feet[FOOT] = Step::Swings(
            (home + up * far - place) * spring + (up * speed - moves) * damper + up * change,
        );
    }
    aim
}

/// Its gyroscope and its accelerometer: cheap ones that expect some shaking.
pub fn inertial<S: Real>() -> Inertial<S> {
    Inertial {
        pose: Pose {
            place: Vector3::new(real(0.02), S::zero(), real(0.03)),
            turn: UnitQuaternion::identity(),
        },
        turning_noise: real(2e-3),
        acceleration_noise: real(2e-2),
        offset: real(0.02),
        drift: real(1e-4),
    }
}

/// How it knows how it moves: from cheap sensors in the middle of its body, that expect some shaking.
pub fn sense<S: Real>() -> Sense<S, JOINTS, FEET> {
    Sense::new(robot().cast(), feet(1.0), inertial(), real(0.05)).with_round_feet(real(0.02))
}

/// How it knows which feet stand if they have no switches.
pub fn touch<S: Real>() -> Touch<S, JOINTS, FEET, 12> {
    let noise = Noise {
        speeds: real(0.05),
        torques: real(0.3),
    };
    Touch::new(
        robot().cast(),
        feet(1.0),
        inertial(),
        noise,
        real(8.0),
        real(0.005),
    )
}

/// A lidar and a depth camera like those of the [humanoid](crate::g1::eyes), at the front of its trunk. As made up as the robot is.
pub fn eyes() -> [Eye<f64>; 2] {
    let at = |place: [f64; 3], roll, pitch, noise| Eye {
        link: None,
        pose: Pose {
            place: place.into(),
            turn: UnitQuaternion::from_euler_angles(roll, pitch, 0.0),
        },
        noise,
    };
    [
        at([0.25, 0.0, 0.1], core::f64::consts::PI, 0.0, [0.02, 0.0]),
        at([0.23, 0.0, 0.05], 0.0, 0.8, [0.0, 0.005]),
    ]
}

/// What it knows about the ground, at first nothing.
pub fn map() -> Map {
    HeightMap::new(Look {
        cell: 0.04,
        foot: 0.06,
        rough: 0.02,
        steep: 0.5,
        // `Sense` drifts by up to 7 cm within 18 s and 4 m on level ground, and not while it stands.
        wander: [0.002, 0.02],
        unsure: 0.05,
    })
}

/// How it feels what the ground is like. At first, it believes that it is as slippery as that, and it never believes in more.
pub fn feel<S: Real>(friction: f64) -> Feel<S, JOINTS, FEET> {
    let guess = Guess {
        friction: real(friction),
        slip: real(0.1),
        noise: real(3e-3),
        steep: real(0.1),
        bends: real(0.1),
    };
    Feel::new(robot().cast(), feet(1.0), guess).with_round_feet(real(0.02))
}

/// How it takes steps: a trot, with 0.16 s for each step.
///
/// These numbers survived the most shoves. With longer steps, its body hangs so far from its feet that friction cannot hold it, and with shorter or slower ones, it does
/// not get its feet below itself in time.
pub fn walk<S: Real>() -> Walk<S, JOINTS, FEET> {
    let gait = Gait {
        groups: [0, 1, 1, 0],
        seconds: real(0.16),
        hurry: real(0.16),
        lift: real(0.06),
        reach: [real(0.18); 2],
        apart: real(0.06),
        calm: real(0.05),
        stiffness: real(200.0),
    };
    Walk::new(robot().cast(), feet(1.0), gait, &standing())
}

/// Where somebody wants it to go. For 2 s, it may stand. Then it goes ahead, to the left and round a curve, and after 11 s, it may stand again.
pub fn stroll<S: Real>(time: S) -> Wish<S> {
    let c = real::<S>;
    let (ahead, left, turning) = match time {
        t if t < c(3.0) => (0.0, 0.0, 0.0),
        t if t < c(6.0) => (0.5, 0.0, 0.0),
        t if t < c(8.0) => (0.0, 0.3, 0.0),
        t if t < c(11.0) => (0.4, 0.0, 0.8),
        _ => (0.0, 0.0, 0.0),
    };
    Wish {
        moving: Vector2::new(c(ahead), c(left)),
        turning: c(turning),
    }
}

/// A jump over some distance, from standing to standing. It believes that the ground is as slippery as `friction` says.
pub fn jump(ahead: f64, friction: f64) -> Jump<JOINTS, FEET, { 3 * FEET }> {
    let start = standing::<f64>();
    let mut goal = start;
    goal.pose.place.x += ahead;
    Jump {
        robot: robot(),
        feet: feet(friction),
        strongest: SVector::repeat(STRONGEST),
        motors: None,
        ends: [0, 1].map(|end| SVector::from_fn(|i, _| ENDS[i % 3][end])),
        start,
        goal,
        air: [20, 32],
        flight: 0.24,
    }
}
