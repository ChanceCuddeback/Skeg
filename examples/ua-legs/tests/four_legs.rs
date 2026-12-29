//! The robot with four legs and its controller.

use std::{
    fmt::Write as _,
    io::{BufRead as _, BufReader, Write as _},
    process::{Command, Stdio},
};

use skeg::nalgebra::{Quaternion, SVector, UnitQuaternion, Vector3};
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

/// `MuJoCo` simulated the robot with this controller, with friction, round feet, and somebody who pushes it. It only has its own sensors, and none in its feet.
#[test]
fn it_stands_in_mujoco() {
    let (times, poses) = (recorded::<1>("careful.time"), recorded::<7>("careful.pose"));
    let (wanted, pushes) = (
        recorded::<12>("careful.wanted"),
        recorded::<12>("careful.pushes"),
    );
    let turn =
        |x: &[f64; 7]| UnitQuaternion::new_normalize(Quaternion::new(x[3], x[4], x[5], x[6]));
    let mut surprise = 0.0;
    for (k, [time]) in times.iter().enumerate() {
        // The ground does about what the controller expects.
        surprise += (SVector::from(pushes[k]) - SVector::from(wanted[k])).norm_squared();
        // The body is upright, and high enough.
        assert!(
            turn(&poses[k]).angle() < 0.5 && poses[k][2] > 0.27,
            "{time} s"
        );
    }
    let surprise = f64::sqrt(surprise / (12 * times.len()) as f64);

    // At the end, it stands where it started, and no foot has slid far.
    let last = poses.last().unwrap();
    assert!(times.last().unwrap()[0] > 10.4);
    let home = standing::<f64>().pose.place + Vector3::new(0.0, 0.0, 0.02);
    let off = (Vector3::from_column_slice(&last[..3]) - home).norm();
    let feet = recorded::<12>("careful.feet");
    let far = (SVector::from(*feet.last().unwrap()) - SVector::from(feet[0])).amax();
    println!(
        "pushes are off by {surprise:.1} N, its body by {off:.3} m, and its feet by {far:.3} m"
    );
    assert!(surprise < 5.0, "{surprise}");
    assert!(off < 0.03 && turn(last).angle() < 0.03 && far < 0.02);
    // And in between, it did lift a foot.
    assert!(feet.iter().any(|x| x[2] > 0.11));
}

/// It hears the same from its sensors as in `MuJoCo`, and does the same.
#[test]
fn it_is_still_the_same_controller() {
    const HEARD: usize = 1 + 3 * 12 + 4 + 6;
    let mut program = Command::new(env!("CARGO_BIN_EXE_in_mujoco"))
        .args(["stand", "0.3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut asks = program.stdin.take().unwrap();
    let answers = BufReader::new(program.stdout.take().unwrap()).lines();
    // First, it says what it is.
    let mut answers = answers
        .map(Result::unwrap)
        .filter(|line| line.starts_with("do "));
    let mut off = 0.0_f64;
    let (heard, torques) = (
        recorded::<HEARD>("careful.heard"),
        recorded::<12>("careful.torques"),
    );
    for (heard, torques) in heard.iter().zip(&torques) {
        let mut line = String::new();
        for (i, x) in heard.iter().enumerate() {
            // Its feet have no switches.
            let x = if (37..41).contains(&i) { f64::NAN } else { *x };
            write!(line, "{x} ").unwrap();
        }
        writeln!(asks, "{line}").unwrap();
        let answer = answers.next().unwrap();
        for (ours, theirs) in answer.split(' ').skip(1).zip(torques) {
            off = off.max((ours.parse::<f64>().unwrap() - theirs).abs());
        }
    }
    drop(asks);
    assert!(program.wait().unwrap().success());
    println!("torques are off by up to {off:.1e} N m");
    assert!(torques.len() == 500 && off < 0.05, "{off}");
}
