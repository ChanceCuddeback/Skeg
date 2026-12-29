//! Robots with legs that somebody has built, from the files that their makers or others published. `drake.rs` compares them with Drake.

use skeg::nalgebra::{SVector, UnitQuaternion, Vector3};
use skeg_body::{Pose, State, Whole};
use skeg_urdf::Robot;

macro_rules! robot {
    ($name:literal) => {
        Robot::read(include_str!(concat!("robots/", $name, ".urdf"))).unwrap()
    };
}

/// Throws the robot into the air while its motors push. Whatever its joints do, it falls like a stone, and it does not turn more or less as a whole.
///
/// The feet are links of the file, and each has to hang on another joint.
fn flies<const N: usize>(robot: &Robot, feet: &[&str], doubtful: usize) {
    let name = robot.name();
    let free = robot.floating::<N>().unwrap();
    assert_eq!(robot.doubtful().len(), doubtful, "{name}");
    assert!(robot.rust_source().is_ok());
    let mut on: Vec<_> = feet
        .iter()
        .map(|foot| robot.part(foot).unwrap().link.unwrap())
        .collect();
    on.dedup();
    assert_eq!(on.len(), feet.len(), "{name}: {on:?}");

    let mut state = State {
        pose: Pose {
            place: Vector3::new(0.0, 0.0, 1.0),
            turn: UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
        },
        positions: SVector::<f64, N>::from_fn(|i, _| 0.3 * (i as f64).sin()),
        speeds: Whole {
            moving: Vector3::new(0.5, -0.2, 2.0),
            turning: Vector3::new(0.3, 0.6, -0.4),
            joints: SVector::zeros(),
        },
    };
    // Enough to move each joint by about 1 rad, no matter how heavy it is.
    let push = Whole {
        joints: SVector::from_fn(|i, _| free.mass(&state).joints[(i, i)] * 20.0 * (i as f64).cos()),
        ..Whole::zeros()
    };
    let (start, before) = (free.center_of_mass(&state), free.momentum(&state));
    let (dt, steps) = (0.000_5, 400);
    for _ in 0..steps {
        state = free.step(&state, &push, dt);
    }
    let t = dt * f64::from(steps);
    assert!(state.speeds.joints.amax() > 1.0, "{name} does not move");
    let speed = before[0] / free.total_mass();
    let right = start + speed * t - Vector3::new(0.0, 0.0, 0.5 * 9.81 * t * t);
    let off = free.center_of_mass(&state) - right;
    assert!(off.iter().all(|x| x.abs() < 1e-6), "{name} is off by {off}");
    let off = free.momentum(&state)[1] - before[1];
    assert!(off.iter().all(|x| x.abs() < 1e-5), "{name} turns by {off}");
}

#[test]
fn robots_with_two_legs_fly_like_a_stone() {
    flies::<16>(&robot!("cassie"), &["leftfoot", "rightfoot"], 0);
    // Its feet have an inertia, but no mass.
    flies::<6>(&robot!("bolt"), &["FL_FOOT", "FR_FOOT"], 2);
    let ankles = ["left_ankle_link", "right_ankle_link"];
    flies::<19>(&robot!("h1"), &ankles, 0);
    let wheels = ["left_wheel_tire", "right_wheel_tire"];
    flies::<6>(&robot!("upkie"), &wheels, 0);
}

#[test]
fn robots_with_four_legs_fly_like_a_stone() {
    flies::<12>(
        &robot!("go2"),
        &["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
        0,
    );
    // Its cameras and its hatch are flatter than anything can be.
    let feet = ["LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT"];
    flies::<12>(&robot!("anymal_c"), &feet, 5);
    let feet = ["FL_FOOT", "FR_FOOT", "HL_FOOT", "HR_FOOT"];
    flies::<12>(&robot!("solo12"), &feet, 0);
}
