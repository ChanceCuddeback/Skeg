//! What happens where a robot touches something, against `MuJoCo`.

use core::array::from_fn;

mod common;
mod robots;

use common::{Answers, Largest, vector};
use robots::{POINT, each, off};
use skeg::nalgebra::Vector3;
use skeg_body::{Aim, Foot, Step, Weights, Whole, WholeBody};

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

/// How far the accelerations, the cost and the pushes are from the best ones, and how far the laws of motion are off.
fn balanced<const N: usize, const U: usize, const K: usize, const C: usize>() -> [f64; 4] {
    let mut worst = [0.0_f64; 4];
    let answers = Answers::read(include_str!("reference/balance.txt"));
    each::<N>(&answers, |case, right| {
        let row = |name: &str, f: usize| vector::<3>(&right(name)[3 * f..3 * f + 3]);
        let feet: [Foot<f64>; 4] = from_fn(|f| Foot {
            link: usize::try_from(right("link")[f] as i64).ok(),
            at: row("at", f),
            friction: right("friction")[f],
            strongest: right("strongest")[f],
        });
        let motors = vector::<N>(&right("motors"));
        let weights = Weights {
            moving: 1.0,
            turning: 0.5,
            joints: 0.1,
            feet: 5.0,
        };
        let control =
            WholeBody::<f64, N, 4, U, K, C>::new(case.robot, feet, motors).with_weights(weights);
        let mut state = case.state;
        state.speeds = Whole {
            moving: state.speeds.moving * 0.3,
            turning: state.speeds.turning * 0.3,
            joints: state.speeds.joints * 0.3,
        };
        let aim = Aim {
            accelerations: robots::whole(&right("wanted")),
            feet: from_fn(|f| {
                if right("stands")[f] > 0.5 {
                    Step::Stands(row("up", f))
                } else {
                    Step::Swings(row("swings", f))
                }
            }),
        };
        let effort = control.step(&state, &aim).unwrap();
        assert!(effort.is_best);

        // The limits, exactly.
        assert!(
            effort
                .torques
                .iter()
                .zip(&motors)
                .all(|(x, most)| x.abs() <= *most)
        );
        let mut forces = Whole {
            joints: effort.torques,
            ..Whole::zeros()
        };
        for (f, foot) in feet.iter().enumerate() {
            let push = effort.pushes[f];
            forces = forces + case.robot.push(&state, foot.link, &foot.at, &push);
            match aim.feet[f] {
                Step::Stands(up) => {
                    let against = push.dot(&up);
                    let sideways = (push - up * against).norm();
                    assert!(against >= -1e-9 && sideways <= against * foot.friction + 1e-9);
                }
                Step::Swings(_) => assert!(push.largest() <= 0.0),
            }
        }
        // It does what it says.
        let really = case.robot.accelerations(&state, &forces);
        worst[2] = worst[2].max(off(&really, &effort.accelerations));

        // And there is nothing better.
        let best = robots::whole::<N>(&right("a"));
        worst[0] = worst[0].max(off(&effort.accelerations, &best));
        let base = effort.accelerations.moving - aim.accelerations.moving;
        let turning = effort.accelerations.turning - aim.accelerations.turning;
        let joints = effort.accelerations.joints - aim.accelerations.joints;
        let mut cost =
            base.norm_squared() + 0.25 * turning.norm_squared() + 0.01 * joints.norm_squared();
        for (f, foot) in feet.iter().enumerate() {
            let speeding =
                case.robot
                    .speeding_point(&state, &effort.accelerations, foot.link, &foot.at);
            let wanted = match aim.feet[f] {
                Step::Stands(_) => Vector3::zeros(),
                Step::Swings(wanted) => wanted,
            };
            cost += 25.0 * (speeding - wanted).norm_squared();
        }
        let mass = case.robot.mass(&state).base[(0, 0)];
        for (f, push) in effort.pushes.iter().enumerate() {
            cost += (0.05 / mass * push).norm_squared();
            worst[3] = worst[3].max((push - row("pushes", f)).largest());
        }
        let right = right("cost")[0];
        worst[1] = worst[1].max((cost - right).abs() / right);
    });
    worst
}

#[test]
fn no_solver_finds_a_better_way_to_stand() {
    let worst = [balanced::<3, 15, 18, 23>(), balanced::<12, 24, 18, 32>()];
    println!("accelerations, costs, laws of motion and pushes are off by {worst:?}");
    assert!(worst.iter().flatten().all(|off| *off < 1e-3), "{worst:?}");
}
