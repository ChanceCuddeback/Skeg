//! The Unitree G1, compared to what `MuJoCo` says about the original description. (`py/g1_links.py`)

use skeg::{
    Controller, Elapsed,
    nalgebra::{Quaternion, SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{Aim, Effort, Floating, Link, Pose, Seen, State, Walk, WalkState, Whole, Wish};
use ua_legs::g1::{
    CORNERS, JOINTS, PARTS, control, effort, effort_calm, feet, limbs, robot, standing, walk,
    without_battery,
};

fn numbers(text: &str, name: &str) -> Vec<f64> {
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    line.split(' ').map(|x| x.parse().unwrap()).collect()
}

#[test]
fn it_is_the_robot_that_unitree_describes() {
    // That description has no battery, and the same motor in each joint.
    let robot = without_battery(&PARTS);
    let links = robot.tree().links().map(|link| Link {
        rotor: 0.01,
        ..link
    });
    let robot = Floating::new(*robot.base(), links).unwrap();
    assert!((robot.total_mass() - 33.341_142).abs() < 1e-6);
    let text = include_str!("reference/g1.txt");
    let of = |name: &str, i: usize, size: usize| -> Vec<f64> {
        numbers(text, name)[i * size..(i + 1) * size].to_vec()
    };
    let whole = |x: &[f64]| Whole::<f64, JOINTS> {
        moving: Vector3::from_column_slice(&x[..3]),
        turning: Vector3::from_column_slice(&x[3..6]),
        joints: SVector::from_column_slice(&x[6..]),
    };
    for i in 0..10 {
        let turn = of("turn", i, 4);
        let state = State {
            pose: Pose {
                place: Vector3::from_column_slice(&of("place", i, 3)),
                turn: UnitQuaternion::new_normalize(Quaternion::new(
                    turn[0], turn[1], turn[2], turn[3],
                )),
            },
            positions: SVector::from_column_slice(&of("q", i, JOINTS)),
            speeds: whole(&of("v", i, JOINTS + 6)),
        };
        let forces = robot.forces(&state, &whole(&of("a", i, JOINTS + 6)));
        let expected = whole(&of("forces", i, JOINTS + 6));
        assert!((forces.moving - expected.moving).amax() < 1e-5);
        assert!((forces.turning - expected.turning).amax() < 1e-5);
        assert!((forces.joints - expected.joints).amax() < 1e-5);
        let center = Vector3::from_column_slice(&of("center", i, 3));
        assert!((robot.center_of_mass(&state) - center).amax() < 1e-8);
        // There, a small ball is at each corner.
        for (corner, place) in of("corners", i, 24).chunks_exact(3).enumerate() {
            let at = [
                [0.03, 0.025, -0.05],
                [0.03, -0.025, -0.05],
                [0.03, 0.03, 0.12],
                [0.03, -0.03, 0.12],
            ];
            let foot = feet::<f64>(1.0)[corner];
            let at = Vector3::from(at[corner % 4]);
            let off = robot.point(&state, foot.link, &at) - Vector3::from_column_slice(place);
            assert!(off.amax() < 1e-8, "{off}");
            assert!((foot.at - at).norm() < 0.01);
        }
    }
}

#[test]
fn it_stands_on_all_corners_of_its_feet() {
    let (robot, state) = (robot(), standing::<f64>());
    let places = feet::<f64>(1.0).map(|foot| robot.point(&state, foot.link, &foot.at));
    assert!(places.iter().all(|place| place.z.abs() < 1e-9));
    let center = robot.center_of_mass(&state);
    println!(
        "height {:.3}, center {center}, left foot {} to {}",
        state.pose.place.z, places[1], places[2]
    );
    assert!(center.x > places[0].x + 0.04 && center.x < places[2].x - 0.04);
}

/// `MuJoCo` made it hard: a delay, 2 kg that nobody told it about, plates on the ground, friction in the joints, and four shoves of 150 N. And it only has its own sensors, but none in its feet. (`py/mujoco_legs.py`)
#[test]
fn it_walks_in_mujoco() {
    let text = include_str!("reference/walk.txt");
    let (times, poses) = (numbers(text, "walk.time"), numbers(text, "walk.pose"));
    let (moving, thinks) = (numbers(text, "walk.moving"), numbers(text, "walk.thinks"));
    assert!(*times.last().unwrap() > 17.9);
    let (mut speed, mut count) = (0.0, 0.0);
    for ((pose, moving), thinks) in poses
        .chunks_exact(7)
        .zip(moving.chunks_exact(3))
        .zip(thinks.chunks_exact(10))
    {
        assert!(pose[2] > 0.65 && pose[3].hypot(pose[6]) > 0.98, "{pose:?}");
        let off = Vector3::from_row_slice(moving) - Vector3::from_row_slice(&thinks[7..]);
        speed += off.norm_squared();
        count += 1.0;
    }
    let speed = f64::sqrt(speed / count);
    let last = &poses[poses.len() - 7..];
    println!("its speed is off by {speed:.3} m/s, and it is at {last:?}");
    assert!(speed < 0.06);
    // It got somewhere.
    assert!(last[0] > 1.5 && last[1] > 1.0, "{last:?}");
}

/// How it decides what to do in one state, after some time.
fn decides(
    state: &State<f64, JOINTS>,
    steps: usize,
) -> (Walk<f64, JOINTS, CORNERS>, Aim<f64, JOINTS, CORNERS>) {
    let mut walk = walk::<f64>();
    let seen = Seen {
        state: *state,
        touching: [true; CORNERS],
        wish: Wish {
            moving: Vector2::zeros(),
            turning: 0.0,
        },
    };
    let mut aim = walk.step(&seen, Elapsed::seconds(0.0)).unwrap();
    for _ in 0..steps {
        aim = walk.step(&seen, Elapsed::seconds(0.002)).unwrap();
    }
    (walk, aim)
}

/// If it falls fast, its next step would have to be too long. So it comes earlier, but a foot needs some time.
#[test]
fn it_hurries_if_it_has_to() {
    let usual = walk::<f64>().gait().seconds;
    let mut state = standing::<f64>();
    state.speeds.moving.x = 0.4;
    let (slow, _) = decides(&state, 10);
    state.speeds.moving.x = 1.6;
    let (fast, _) = decides(&state, 10);
    let (slow, fast) = (slow.state(), fast.state());
    println!("{} s, and {} s in a hurry", slow.seconds, fast.seconds);
    assert!(slow.since.is_some() && fast.since.is_some());
    assert!((slow.seconds - usual).abs() < 1e-9);
    assert!(fast.seconds < 0.75 * usual && fast.seconds >= fast.since.unwrap());
}

/// Its toes scrape over the edge of a stair on the way. If the foot is free again, it goes on, and if it stays there, it has landed.
#[test]
fn a_foot_that_scrapes_goes_on() {
    // It moves so fast that it has to step at once.
    let mut state = standing::<f64>();
    state.speeds.moving.x = 0.4;
    // Whether both feet stand at each of these times, as parts of the step, if the one in the air touches something between two others.
    let stands = |from: f64, to: f64, at: [f64; 3]| {
        let (mut walk, mut seen) = (
            walk::<f64>(),
            Seen {
                state,
                touching: [true; CORNERS],
                wish: Wish {
                    moving: Vector2::new(0.3, 0.0),
                    turning: 0.0,
                },
            },
        );
        walk.step(&seen, Elapsed::seconds(0.0)).unwrap();
        let WalkState { landed, .. } = walk.state();
        let mut found = [None; 3];
        while let WalkState {
            since: Some(since),
            seconds,
            landed: now,
            ..
        } = walk.state()
            && since < 0.98 * seconds
        {
            let part = since / seconds;
            for (found, at) in found.iter_mut().zip(at) {
                if found.is_none() && part >= at {
                    *found = Some(now == [true; CORNERS]);
                }
            }
            seen.touching = landed.map(|stands| stands || (from..to).contains(&part));
            walk.step(&seen, Elapsed::seconds(0.002)).unwrap();
        }
        found.map(Option::unwrap)
    };
    assert_eq!(stands(0.0, 0.3, [0.2, 0.6, 0.9]), [false; 3]);
    assert_eq!(stands(0.6, 0.7, [0.5, 0.65, 0.8]), [false, true, false]);
    assert_eq!(stands(0.6, 1.0, [0.5, 0.65, 0.95]), [false, true, true]);
}

/// A leg that reaches far to the side cannot be as high.
#[test]
fn it_goes_down_if_its_legs_are_stretched() {
    let robot = robot();
    let mut state = standing::<f64>();
    let up = |state: &State<f64, JOINTS>| {
        let foot = feet::<f64>(1.0)[0];
        let height = state.pose.place.z - robot.point(state, foot.link, &foot.at).z;
        // Without that, a spring pulls it to the height at which it stands.
        let (_, aim) = decides(state, 0);
        aim.accelerations.moving.z
            - (standing::<f64>().pose.place.z - height) * walk::<f64>().gait().stiffness
    };
    assert!(up(&state).abs() < 1e-6, "{}", up(&state));
    // Both hips roll to the same side.
    state.positions[1] = 0.3;
    state.positions[7] = 0.3;
    assert!(up(&state) < -1.0, "{}", up(&state));
}
/// Its parts have some space if it only stands.
#[test]
fn it_does_not_touch_itself() {
    let near = limbs::<f64>().urgent::<JOINTS, 1>(&robot(), &standing());
    let gap = near[0].unwrap().gap;
    println!("the closest parts are {:.1} mm apart", gap * 1000.0);
    assert!(gap > 0.005);
}

/// If its trunk and its arms turn fast, it slows down as a whole, and nearly as quickly as it should. Without [`effort_calm`], it does not care.
#[test]
fn it_stops_turning_as_a_whole() {
    let (control, limbs) = (control::<f64>(0.6), limbs::<f64>());
    let mut state = standing::<f64>();
    // The trunk bends to the side and ahead, and both arms swing.
    for (joint, speed) in [(13, 1.0), (14, 1.5), (15, 3.0), (22, 3.0)] {
        state.speeds.joints[joint] = speed;
    }
    let mut walk = walk::<f64>();
    let seen = Seen {
        state,
        touching: [true; 8],
        wish: Wish {
            moving: Vector2::zeros(),
            turning: 0.0,
        },
    };
    let aim = walk.step(&seen, Elapsed::seconds(0.002)).unwrap();
    let robot = control.robot();
    let ([_, now], (turns, anyway)) = (robot.momentum(&state), robot.center_turns(&state));
    let changes = |effort: Effort<f64, 29, 8>| {
        let by = effort.accelerations;
        Vector2::from_fn(|axis, _| {
            let row = &turns[axis];
            row.moving.dot(&by.moving) + row.turning.dot(&by.turning) + row.joints.dot(&by.joints)
        }) + anyway.xy()
    };
    let wanted = -now.xy() * 5.0;
    let off = |effort: Option<_>| (changes(effort.unwrap()) - wanted).norm() / wanted.norm();
    let calm = off(effort_calm(&control, &limbs, &state, &aim));
    let usual = off(effort(&control, &limbs, &state, &aim));
    println!("{now}, off by {calm:.2} of what it should do, and without that by {usual:.2}");
    assert!(calm < 0.3 && usual > 2.0 * calm, "{calm} {usual}");
}
