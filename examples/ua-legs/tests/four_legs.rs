//! The robot with four legs and its controller.

use skeg::nalgebra::{Quaternion, SVector, UnitQuaternion, Vector3};
use skeg_body::{Pose, State, Whole};
use ua_legs::four_legs::{control, standing, story};

/// Feet can push against each other without moving anything, so only a small weight says how much. Rounding must not decide that.
#[test]
fn pushes_do_not_depend_on_rounding() {
    let (fine, rough) = (control::<f64>(0.5), control::<f32>(0.5));
    let mut worst = 0.0_f64;
    for k in 0..100 {
        let mut state = standing::<f64>();
        // It lags behind its story a bit, and trembles.
        let time = 0.02 * f64::from(k);
        let wave = |i: usize| (f64::from(k) * (1.3 + 0.7 * i as f64)).sin();
        state.pose = state.pose.moved(
            &Vector3::from_fn(|i, _| 0.02 * wave(i)),
            &Vector3::from_fn(|i, _| 0.05 * wave(i + 3)),
            1.0,
        );
        state.speeds.moving = Vector3::from_fn(|i, _| 0.1 * wave(i + 6));
        state
            .speeds
            .joints
            .iter_mut()
            .enumerate()
            .for_each(|(i, speed)| *speed = 0.2 * wave(i + 9));
        let right = fine.step(&state, &story(time, &state)).unwrap();
        let state = state.cast::<f32>();
        let ours = rough.step(&state, &story(time as f32, &state)).unwrap();
        assert!(right.is_best && ours.is_best);
        for (ours, right) in ours.pushes.iter().zip(&right.pushes) {
            worst = worst.max((ours.cast::<f64>() - right).amax());
        }
    }
    println!("pushes in f32 are off by up to {worst:.2} N");
    assert!(worst < 0.1, "{worst}");
}

/// The answers of `py/mujoco_legs.py` by name, with so many numbers in each row.
fn recorded<const N: usize>(name: &str) -> Vec<[f64; N]> {
    let text = include_str!("reference/stand.txt");
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    let numbers: Vec<f64> = line.split(' ').map(|x| x.parse().unwrap()).collect();
    numbers
        .chunks_exact(N)
        .map(|row| row.try_into().unwrap())
        .collect()
}

fn state(x: &[f64; 37]) -> State<f64, 12> {
    let vector = |i: usize| Vector3::new(x[i], x[i + 1], x[i + 2]);
    State {
        pose: Pose {
            place: vector(0),
            turn: UnitQuaternion::new_normalize(Quaternion::new(x[3], x[4], x[5], x[6])),
        },
        positions: SVector::from_column_slice(&x[7..19]),
        speeds: Whole {
            moving: vector(19),
            turning: vector(22),
            joints: SVector::from_column_slice(&x[25..37]),
        },
    }
}

/// `MuJoCo` simulated the robot with this controller, with friction, round feet, and somebody who pushes it.
#[test]
fn it_stands_in_mujoco() {
    let (times, seen) = (
        recorded::<1>("careful.time"),
        recorded::<37>("careful.seen"),
    );
    let torques = recorded::<12>("careful.torques");
    let (wanted, pushes) = (
        recorded::<12>("careful.wanted"),
        recorded::<12>("careful.pushes"),
    );
    let control = control::<f32>(0.3);
    let (mut off, mut surprise) = (0.0_f64, 0.0_f64);
    for (k, [time]) in times.iter().enumerate() {
        // It is still the same controller.
        let state = state(&seen[k]);
        let now = state.cast::<f32>();
        let effort = control.step(&now, &story(*time as f32, &now)).unwrap();
        off = off.max((effort.torques.cast::<f64>() - SVector::from(torques[k])).amax());
        // The ground does what the controller expects.
        let more = SVector::from(pushes[k]) - SVector::from(wanted[k]);
        if k > 0 {
            // (At first, somebody sets it down.)
            surprise = surprise.max(more.amax());
        }
        // The body is upright, and high enough.
        assert!(
            state.pose.turn.angle() < 0.5 && state.pose.place.z > 0.27,
            "{time} s"
        );
    }
    println!(
        "torques are off by up to {off:.1e} N m, and pushes by {surprise:.1} N of {:.0}",
        pushes
            .as_flattened()
            .iter()
            .fold(0.0, |a, b| f64::max(a, *b))
    );
    assert!(off < 0.1, "{off}");
    assert!(surprise < 5.0, "{surprise}");

    // At the end, it stands where it started, and no foot has slid.
    let last = state(seen.last().unwrap());
    assert!(times.last().unwrap()[0] > 10.4);
    let home = standing::<f64>().pose.place + Vector3::new(0.0, 0.0, 0.02);
    assert!((last.pose.place - home).norm() < 0.005 && last.pose.turn.angle() < 0.01);
    let feet = recorded::<12>("careful.feet");
    let far = (SVector::from(*feet.last().unwrap()) - SVector::from(feet[0])).amax();
    assert!(far < 0.01, "{far}");
    // And in between, it did lift a foot.
    assert!(feet.iter().any(|x| x[2] > 0.11));
}
