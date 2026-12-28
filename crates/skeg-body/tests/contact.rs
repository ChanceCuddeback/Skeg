//! What happens where a robot touches something, against `MuJoCo`.

mod common;
mod robots;

use common::{Answers, Largest, vector};
use robots::{POINT, each, off};
use skeg::nalgebra::Vector3;
use skeg_body::Whole;

/// How far accelerations are off if forces push at two points, and how far that of the last point.
fn pushed<const N: usize>() -> [f64; 2] {
    let mut worst = [0.0_f64; 2];
    let answers = Answers::read(include_str!("reference/pushed.txt"));
    each::<N>(&answers, |case, mujoco| {
        let (robot, state) = (&case.robot, &case.state);
        let motors = Whole {
            joints: vector(&mujoco("torques")),
            ..Whole::zeros()
        };
        let last = Some(N - 1);
        let on_base = robot.push(state, None, &POINT, &vector(&mujoco("on_base")));
        let on_last = robot.push(state, last, &POINT, &vector(&mujoco("on_last")));
        let ours = robot.accelerations(state, &(motors + on_base + on_last));
        let right = robots::whole::<N>(&mujoco("a"));
        let size = off(&right, &Whole::zeros());
        let speeding = robot.speeding_point(state, &ours, last, &POINT);
        let point: Vector3<f64> = speeding - vector::<3>(&mujoco("speeding"));
        worst[0] = worst[0].max(off(&ours, &right) / size);
        worst[1] = worst[1].max(point.largest() / size);
    });
    worst
}

#[test]
fn pushes_do_the_same_as_in_mujoco() {
    let worst = [pushed::<1>(), pushed::<3>(), pushed::<12>()];
    println!("accelerations of the robot and of a point are off by {worst:?} of the largest");
    assert!(worst.iter().flatten().all(|off| *off < 1e-9), "{worst:?}");
}
