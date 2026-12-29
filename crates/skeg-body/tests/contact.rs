//! What happens where a robot touches something, against `MuJoCo`.

use core::array::from_fn;

mod common;
mod robots;

use common::{Answers, Largest, vector};
use robots::{POINT, each, off};
use skeg::nalgebra::{Matrix3, Quaternion, SVector, UnitQuaternion, Vector3};
use skeg_body::{
    Aim, Base, Bound, Floating, Foot, Motor, Pose, State, Step, Weights, Whole, WholeBody,
};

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
fn balanced<const N: usize, const U: usize, const K: usize, const C: usize, const D: usize>()
-> [f64; 4] {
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
            moving: Vector3::new(1.0, 0.8, 3.0),
            turning: 0.5,
            joints: 0.1,
            feet: 5.0,
        };
        // It is about the center of mass in every other case.
        let of_center = right("center")[0] > 0.5;
        let control = WholeBody::<f64, N, 4, U, K, C>::new(case.robot, feet, motors)
            .with_weights(weights)
            .with_center([of_center; 3])
            .with_ends(vector(&right("low")), vector(&right("high")));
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
        let bounds: [Bound<f64, N>; 2] = from_fn(|i| Bound {
            along: robots::whole(&right("along")[i * (N + 6)..(i + 1) * (N + 6)]),
            least: right("least")[i],
        });
        let effort = control
            .step_within::<2, D>(&state, &aim, &bounds.map(Some))
            .unwrap();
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
        let mass = case.robot.mass(&state).base[(0, 0)];
        let mut moving = effort.accelerations.moving;
        if of_center {
            // Only gravity and the ground move the center of mass.
            moving =
                effort.pushes.iter().sum::<Vector3<f64>>() / mass + case.robot.tree().gravity();
        }
        let base = moving - aim.accelerations.moving;
        let turning = effort.accelerations.turning - aim.accelerations.turning;
        let joints = effort.accelerations.joints - aim.accelerations.joints;
        let mut cost = base
            .component_mul(&Vector3::new(1.0, 0.8, 3.0))
            .norm_squared()
            + 0.25 * turning.norm_squared()
            + 0.01 * joints.norm_squared();
        for (f, foot) in feet.iter().enumerate() {
            let speeding =
                case.robot
                    .speeding_point(&state, &effort.accelerations, foot.link, &foot.at);
            let wanted = match aim.feet[f] {
                // It brakes.
                Step::Stands(_) => case.robot.moving_point(&state, foot.link, &foot.at).1 * -50.0,
                Step::Swings(wanted) => wanted,
            };
            cost += 25.0 * (speeding - wanted).norm_squared();
        }
        for (f, push) in effort.pushes.iter().enumerate() {
            cost += (3.0 * 0.05 / mass * push).norm_squared();
            worst[3] = worst[3].max((push - row("pushes", f)).largest());
        }
        for i in 0..N {
            // An end of a joint may give way, for a price.
            let brake =
                |end: f64| -100.0 * state.speeds.joints[i] + 2500.0 * (end - state.positions[i]);
            let now = effort.accelerations.joints[i];
            let beyond = (now - brake(right("high")[i])).max(brake(right("low")[i]) - now);
            cost += 2.0 * 25.0 * beyond.max(0.0);
        }
        for Bound { along, least } in &bounds {
            let now = &effort.accelerations;
            let is = along.moving.dot(&now.moving)
                + along.turning.dot(&now.turning)
                + along.joints.dot(&now.joints);
            cost += 2.0 * 25.0 * (least - is).max(0.0);
        }
        let right = right("cost")[0];
        worst[1] = worst[1].max((cost - right).abs() / right);
    });
    worst
}

#[test]
fn no_solver_finds_a_better_way_to_stand() {
    let worst = [
        balanced::<3, 15, 18, 26, 28>(),
        balanced::<12, 24, 18, 44, 46>(),
    ];
    println!("accelerations, costs, laws of motion and pushes are off by {worst:?}");
    // Clarabel stops when the cost is right to 1e-9, and that hardly depends on some of the accelerations.
    for [accelerations, cost, laws, pushes] in worst {
        assert!(accelerations < 5e-3 && cost < 1e-8 && laws < 1e-9 && pushes < 1e-3);
    }
}

/// A block that can only push itself up with one foot below it.
fn block(strongest: f64) -> WholeBody<f64, 0, 1, 3, 9, 5> {
    let base = Base {
        mass: 2.0,
        center: Vector3::zeros(),
        inertia: Matrix3::from_diagonal_element(0.1),
    };
    let foot = Foot {
        link: None,
        at: Vector3::new(0.0, 0.0, -0.1),
        friction: 0.5,
        strongest,
    };
    WholeBody::new(Floating::new(base, []).unwrap(), [foot], SVector::zeros())
}

fn still(foot: Step<f64>) -> (State<f64, 0>, Aim<f64, 0, 1>) {
    let state = State {
        pose: Pose::origin(),
        positions: SVector::zeros(),
        speeds: Whole::zeros(),
    };
    let accelerations = Whole::zeros();
    let feet = [foot];
    (
        state,
        Aim {
            accelerations,
            feet,
        },
    )
}

#[test]
fn a_foot_carries_the_weight_as_far_as_it_can() {
    let (state, aim) = still(Step::Stands(Vector3::z()));
    let effort = block(f64::INFINITY).step(&state, &aim).unwrap();
    assert!(
        (effort.pushes[0] - Vector3::new(0.0, 0.0, 19.62)).largest() < 0.05,
        "{effort:?}"
    );
    // Too weak: it does what it can, and falls.
    let effort = block(10.0).step(&state, &aim).unwrap();
    assert!((effort.pushes[0].z - 10.0).abs() < 1e-9 && effort.is_best);
    assert!((effort.accelerations.moving.z + 4.81).abs() < 1e-9);
    // On a slope, the ground pushes along the slope, too, but not more than friction allows.
    let up = Vector3::new(0.6, 0.0, 0.8);
    let (state, aim) = still(Step::Stands(up));
    let push = block(f64::INFINITY).step(&state, &aim).unwrap().pushes[0];
    let against = push.dot(&up);
    assert!(against > 1.0 && (push - up * against).norm() <= 0.5 * against + 1e-9);
    // In the air, there is nothing to push against.
    let (state, aim) = still(Step::Swings(Vector3::zeros()));
    let effort = block(10.0).step(&state, &aim).unwrap();
    assert!(effort.pushes[0].largest() <= 0.0);
    assert!((effort.accelerations.moving.z + 9.81).abs() < 1e-9);
}

#[test]
fn nonsense_moves_no_motor() {
    let (state, aim) = still(Step::Stands(Vector3::z()));
    let control = block(100.0);
    for nonsense in [f64::NAN, f64::INFINITY] {
        let mut wrong = state;
        wrong.speeds.turning.x = nonsense;
        assert_eq!(control.step(&wrong, &aim), None);
        let mut wrong = state;
        wrong.pose.turn = UnitQuaternion::new_unchecked(Quaternion::new(nonsense, 0.0, 0.0, 0.0));
        assert_eq!(control.step(&wrong, &aim), None);
        let mut wrong = aim;
        wrong.accelerations.moving.x = nonsense;
        assert_eq!(control.step(&state, &wrong), None);
        let mut wrong = aim;
        wrong.feet = [Step::Swings(Vector3::repeat(nonsense))];
        assert_eq!(control.step(&state, &wrong), None);
        let mut wrong = aim;
        wrong.feet = [Step::Stands(Vector3::repeat(nonsense))];
        assert_eq!(control.step(&state, &wrong), None);
    }
}

#[test]
#[should_panic(expected = "above 0")]
fn a_foot_needs_some_strength() {
    let _ = block(0.0);
}

#[test]
#[should_panic(expected = "above 0")]
fn weights_are_above_0() {
    let weights = Weights {
        moving: Vector3::repeat(1.0),
        turning: 1.0,
        joints: 0.0,
        feet: 1.0,
    };
    let _ = block(1.0).with_weights(weights);
}

/// How often a controller asks a motor for more than it has at its speed: one that does not know its motors, and one that does.
fn asked_too_much<const N: usize, const U: usize, const K: usize, const C: usize>() -> [usize; 2] {
    let mut count = [0; 2];
    let answers = Answers::read(include_str!("reference/balance.txt"));
    each::<N>(&answers, |case, right| {
        let strongest = vector::<N>(&right("motors"));
        let feet: [Foot<f64>; 4] = from_fn(|f| Foot {
            link: usize::try_from(right("link")[f] as i64).ok(),
            at: vector::<3>(&right("at")[3 * f..3 * f + 3]),
            friction: right("friction")[f],
            strongest: right("strongest")[f],
        });
        let naive = WholeBody::<f64, N, 4, U, K, C>::new(case.robot, feet, strongest);
        let aim = Aim {
            accelerations: robots::whole(&right("wanted")),
            feet: from_fn(|f| Step::Stands(vector::<3>(&right("up")[3 * f..3 * f + 3]))),
        };
        // Ideal motors are the same as none, to the last bit.
        let ideal = naive.with_motors(from_fn(|i| Motor::ideal(strongest[i])));
        assert_eq!(naive.step(&case.state, &aim), ideal.step(&case.state, &aim));

        // Some joints are slow enough for all of it, some are not, and some are too fast for anything.
        let speeds = &case.state.speeds.joints;
        let motors: [Motor<f64>; N] = from_fn(|i| {
            let fast = speeds[i].abs() * [0.8, 1.5, 4.0][i % 3];
            Motor::new(0.8 * strongest[i], strongest[i], 0.5 * fast, fast)
        });
        for (k, control) in [naive, naive.with_motors(motors)].iter().enumerate() {
            let effort = control.step(&case.state, &aim).unwrap();
            assert!(effort.is_best && effort.torques.iter().all(|x| x.is_finite()));
            count[k] += (0..N)
                .filter(|i| {
                    let asked = effort.torques[*i];
                    (motors[*i].does(asked, speeds[*i]) - asked).abs() > 0.0
                })
                .count();
        }
        // They are never stronger than somebody said.
        let strong = naive.with_motors(from_fn(|i| Motor::ideal(9.0 * strongest[i])));
        assert_eq!(
            naive.step(&case.state, &aim),
            strong.step(&case.state, &aim)
        );
    });
    count
}

#[test]
fn a_controller_that_knows_its_motors_asks_for_nothing_impossible() {
    for [naive, knows] in [
        asked_too_much::<3, 15, 18, 26>(),
        asked_too_much::<12, 24, 18, 44>(),
    ] {
        println!("{naive} times without that, and {knows} times with it");
        assert!(naive > 20 && knows == 0);
    }
}
