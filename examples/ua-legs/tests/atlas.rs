//! The hydraulic Atlas, compared to what Drake says about the original description. (`py/atlas_links.py`)

use skeg::nalgebra::{Quaternion, SVector, UnitQuaternion, Vector3};
use skeg_body::{Pose, State, Whole};
use ua_legs::atlas::{JOINTS, feet, limbs, robot, standing};

fn numbers(text: &str, name: &str) -> Vec<f64> {
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    line.split(' ').map(|x| x.parse().unwrap()).collect()
}

#[test]
fn it_is_the_robot_that_mit_describes() {
    let robot = robot();
    assert!((robot.total_mass() - 175.117_964).abs() < 1e-6);
    let text = include_str!("reference/atlas.txt");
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
        println!(
            "{} {}",
            (forces.moving - expected.moving).amax(),
            (forces.joints - expected.joints).amax()
        );
        assert!((forces.moving - expected.moving).amax() < 1e-5);
        assert!((forces.turning - expected.turning).amax() < 1e-5);
        assert!((forces.joints - expected.joints).amax() < 1e-5);
        let center = Vector3::from_column_slice(&of("center", i, 3));
        assert!((robot.center_of_mass(&state) - center).amax() < 1e-8);
        // The real corners of its soles. Ours are 1 cm further inside.
        for (corner, place) in of("corners", i, 24).chunks_exact(3).enumerate() {
            let foot = feet::<f64>(1.0)[corner];
            let ahead = if corner % 4 < 2 { -0.0876 } else { 0.1728 };
            let at = Vector3::new(0.07645, 0.0626 * foot.at.y.signum(), ahead);
            let off = robot.point(&state, foot.link, &at) - Vector3::from_column_slice(place);
            assert!(off.amax() < 1e-8, "{off}");
            assert!((foot.at - at).norm() < 0.02);
        }
    }
}

#[test]
fn it_stands_on_the_middle_of_its_feet_and_its_limbs_are_apart() {
    let (robot, state) = (robot(), standing::<f64>());
    let places = feet::<f64>(1.0).map(|foot| robot.point(&state, foot.link, &foot.at));
    assert!(places.iter().all(|place| place.z.abs() < 1e-9));
    let middle = places.iter().sum::<Vector3<f64>>() / 8.0;
    let center = robot.center_of_mass(&state);
    assert!((center - middle).xy().norm() < 0.01, "{center} {middle}");
    let near = limbs::<f64>().urgent::<JOINTS, 16>(&robot, &state);
    let least = near.iter().flatten().map(|near| near.gap);
    let least = least.fold(f64::INFINITY, f64::min);
    println!("{least}");
    assert!(least > 0.0, "{least}");
}
