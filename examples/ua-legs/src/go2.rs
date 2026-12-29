//! A robot with four legs that you can buy: the Go2 of Unitree, with 12 joints and 16 kg.
//!
//! The robot comes from the maker's own file, through [`skeg_urdf`]. This only says how it stands and how it should trot, and `skeg-body` does the rest, with the same code as for the
//! [made-up robot](crate::four_legs) and the [humanoid](crate::g1).

use skeg::{
    nalgebra::{SVector, UnitQuaternion, Vector3},
    real::{Real, real},
};
use skeg_body::{
    Feel, Floating, Foot, Gait, Guess, Inertial, Limb, Motor, Noise, Pose, Sense, State, Touch,
    Walk, Weights, Whole, WholeBody,
};
use skeg_urdf::Robot;

use crate::{eye::Eye, jump::Jump, motors};

/// Three for each leg: a hip that moves sideways, a hip that swings, and a knee. First the two legs in front, and first the left ones.
pub const JOINTS: usize = 12;
/// One for each leg.
pub const FEET: usize = 4;
/// Its feet are balls of this size, in m. (That and the next two are from `unitree_go2/go2.xml` in `MuJoCo` Menagerie, at commit `0b8773ab17a2`.)
pub const RADIUS: f64 = 0.022;
/// What each motor adds to the inertia of its joint, in kg m². The file of the maker does not say it.
const ROTOR: f64 = 0.01;
/// Friction in each joint, in N m. No controller here knows about it.
pub const STICKY: f64 = 0.2;
/// How far the hips swing if it stands, in rad. The knees bend twice as far.
const BENT: f64 = 0.8;

/// Its controller.
pub type Control<S> = WholeBody<S, JOINTS, FEET, 24, 18, 44>;

fn file() -> Robot {
    const TEXT: &str = include_str!("../../../crates/skeg-urdf/tests/robots/go2.urdf");
    Robot::read(TEXT).expect("a file that is tested")
}

/// What a file of a Go2 has to say. The tests see to that.
fn said<T>(what: Option<T>) -> T {
    what.expect("the file says it")
}

/// All of it, as Unitree describes it, with what the motors add.
///
/// # Panics
///
/// If somebody changed the file to a robot that cannot be.
pub fn robot() -> Floating<f64, JOINTS> {
    let robot = file().floating::<JOINTS>().expect("12 joints");
    let links = robot.tree().links().map(|mut link| {
        link.rotor = ROTOR;
        link
    });
    Floating::new(*robot.base(), links).expect("numbers that a robot can have")
}

/// The middles of the balls that are its feet.
pub fn feet<S: Real>(friction: f64) -> [Foot<S>; FEET] {
    let robot = file();
    ["FL_foot", "FR_foot", "RL_foot", "RR_foot"].map(|name| {
        let part = said(robot.part(name));
        Foot {
            link: part.link,
            at: part.place.map(real),
            friction: real(friction),
            strongest: real(200.0),
        }
    })
}

/// How far each joint can turn, in rad.
pub fn ends() -> [[f64; 2]; JOINTS] {
    let robot = file();
    core::array::from_fn(|i| said(robot.joints()[i].ends))
}

/// Its real motors. Its controller does not know that they get weaker if they turn fast.
///
/// Unitree only publishes one kind. The file says that the knees are 1.92 times stronger than the hips, and as much slower, so there has to be a second gear behind the same motor.
pub fn motors() -> [Motor<f64>; JOINTS] {
    let robot = file();
    let strongest = |i: usize| said(robot.joints()[i].strongest);
    core::array::from_fn(|i| motors::go2().geared(strongest(i) / strongest(0)))
}

/// Where its gyroscope and its accelerometer are.
pub fn sensor<S: Real>() -> Pose<S> {
    let robot = file();
    let part = said(robot.part("imu"));
    Pose {
        place: part.place.map(real),
        turn: UnitQuaternion::from_rotation_matrix(&part.turn).cast(),
    }
}

/// It believes that the ground is as slippery as that.
pub fn control<S: Real>(friction: f64) -> Control<S> {
    let (file, ends) = (file(), ends());
    WholeBody::new(
        robot().cast(),
        feet(friction),
        SVector::from_fn(|i, _| real(said(file.joints()[i].strongest))),
    )
    .with_ends(
        SVector::from_fn(|i, _| real(ends[i][0])),
        SVector::from_fn(|i, _| real(ends[i][1])),
    )
    .with_weights(Weights {
        // Rather drift to the side than fall down.
        moving: Vector3::new(S::one(), S::one(), real(3.0)),
        turning: S::one(),
        joints: real(0.01),
        feet: real(10.0),
    })
}

/// On its feet with bent knees. The middles of its feet are at a height of 0.
pub fn standing<S: Real>() -> State<S, JOINTS> {
    let mut state = State::<S, JOINTS> {
        pose: Pose::origin(),
        positions: SVector::from_fn(|i, _| real([0.0, BENT, -2.0 * BENT][i % 3])),
        speeds: Whole::zeros(),
    };
    let foot = feet::<S>(1.0)[0];
    state.pose.place.z = -robot().cast::<S>().point(&state, foot.link, &foot.at).z;
    state
}

/// A jump on the spot, or over some distance, from standing to standing. It is in the air for `flight` s: with 0.24 s, it rises by 7 cm, and with twice that, by four times as much.
///
/// If the plan `knows` the motors, it does not count on more than what they have left at each speed.
pub fn jump(
    ahead: f64,
    flight: f64,
    friction: f64,
    knows: bool,
) -> Jump<JOINTS, FEET, { 3 * FEET }> {
    let start = standing::<f64>();
    let mut goal = start;
    goal.pose.place.x += ahead;
    let (file, ends) = (file(), ends());
    let steps = (flight / crate::jump::STEP).round() as usize;
    Jump {
        robot: robot(),
        feet: feet(friction),
        strongest: SVector::from_fn(|i, _| said(file.joints()[i].strongest)),
        motors: knows.then(motors),
        ends: [0, 1].map(|end| SVector::from_fn(|i, _| ends[i][end])),
        start,
        goal,
        air: [20, 20 + steps],
        flight,
    }
}

/// How it takes steps: a trot, with 0.16 s for each step.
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

/// Its gyroscope and its accelerometer. We do not know how good they are, so it expects cheap ones and some shaking.
pub fn inertial<S: Real>() -> Inertial<S> {
    Inertial {
        pose: sensor(),
        turning_noise: real(2e-3),
        acceleration_noise: real(2e-2),
        offset: real(0.02),
        drift: real(1e-4),
    }
}

/// A lidar where Unitree has one, and a depth camera where they have one for pictures.
///
/// We only simulate one kind of each, see `py/mujoco_sight.py`, so these are not the ones of Unitree. The camera looks down by 46°, because the ground is what counts here.
pub fn eyes() -> [Eye<f64>; 2] {
    let robot = file();
    let at = |name, turn, noise| {
        let part = said(robot.part(name));
        let own = UnitQuaternion::from_rotation_matrix(&part.turn);
        Eye {
            link: part.link,
            pose: Pose {
                place: part.place,
                turn: own * turn,
            },
            noise,
        }
    };
    [
        at("radar", UnitQuaternion::identity(), [0.02, 0.0]),
        at(
            "front_camera",
            UnitQuaternion::from_euler_angles(0.0, 0.8, 0.0),
            [0.0, 0.005],
        ),
    ]
}

/// Its parts, a bit larger than they are, so that it does not take itself for ground: a trunk with the hips, and a thigh and a shin for each leg.
pub fn shape<S: Real>() -> [Limb<S>; 1 + 2 * FEET] {
    let (robot, feet) = (robot(), feet::<f64>(1.0));
    let line = |link, ends: [Vector3<f64>; 2], radius| Limb {
        link,
        ends: ends.map(|end| end.map(real)),
        radius: real(radius),
    };
    core::array::from_fn(|i| {
        if i == 0 {
            let far = Vector3::new(0.25, 0.0, 0.0);
            return line(None, [-far, far], 0.11);
        }
        let (leg, is_shin) = ((i - 1) / 2, (i - 1) % 2 == 1);
        let end = if is_shin {
            feet[leg].at
        } else {
            robot.tree().links()[3 * leg + 2].place
        };
        line(
            Some(3 * leg + 1 + usize::from(is_shin)),
            [Vector3::zeros(), end],
            if is_shin { 0.03 } else { 0.05 },
        )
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
    Feel::new(robot().cast(), feet(1.0), guess).with_round_feet(real(RADIUS))
}

/// How it knows how it moves, from cheap sensors.
pub fn sense<S: Real>() -> Sense<S, JOINTS, FEET> {
    Sense::new(robot().cast(), feet(1.0), inertial(), real(0.05)).with_round_feet(real(RADIUS))
}

/// How it knows which feet stand from its motors alone. A real one also has a sensor in each foot.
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
