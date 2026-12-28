//! The Unitree G1, compared to what `MuJoCo` says about the original description. (`py/g1_links.py`)

use skeg::nalgebra::{Quaternion, SVector, UnitQuaternion, Vector3};
use skeg_body::{Pose, State, Whole};
use ua_legs::g1::{JOINTS, feet, robot, standing};

fn numbers(text: &str, name: &str) -> Vec<f64> {
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    line.split(' ').map(|x| x.parse().unwrap()).collect()
}

#[test]
fn it_is_the_robot_that_unitree_describes() {
    let robot = robot();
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

/// `MuJoCo` made it hard: a delay, 2 kg that nobody told it about, plates on the ground, friction in the joints, and four shoves of 150 N. And it only has its own sensors. (`py/mujoco_legs.py`)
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
