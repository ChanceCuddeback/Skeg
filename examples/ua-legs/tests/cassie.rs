//! Cassie, a real robot with two legs, at states that somebody measured while it landed. Drake read its original description and says which forces that takes. (`py/cassie_landings.py --write`)
//!
//! Only the tree of its links: the rods that close a loop in each leg, the leaf springs and the friction are left out, because `skeg-body` has none of them.

use skeg::nalgebra::{Matrix3, Quaternion, Rotation3, SVector, UnitQuaternion, Vector3};
use skeg_body::{Base, Floating, Joint, Link, Pose, State, Whole};

/// How many joints it has: 8 in each leg.
const JOINTS: usize = 16;
/// How many states there are.
const CASES: usize = 10;

fn numbers(name: &str) -> Vec<f64> {
    let line = include_str!("reference/cassie.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    line.split(' ').map(|x| x.parse().unwrap()).collect()
}

/// The numbers xx, xy, xz, yy, yz, zz of an inertia as a matrix.
fn inertia(x: &[f64]) -> Matrix3<f64> {
    Matrix3::new(x[0], x[1], x[2], x[1], x[3], x[4], x[2], x[4], x[5])
}

fn robot() -> Floating<f64, JOINTS> {
    let (links, base) = (numbers("links"), numbers("base"));
    let links = std::array::from_fn(|i| {
        let x = &links[25 * i..25 * (i + 1)];
        Link {
            // The base is -1.
            parent: (0..i).find(|&j| (x[0] - j as f64).abs() < 0.5),
            joint: Joint::Hinge,
            place: Vector3::from_column_slice(&x[2..5]),
            turn: Rotation3::from_matrix_unchecked(Matrix3::from_row_slice(&x[5..14])),
            mass: x[14],
            center: Vector3::from_column_slice(&x[15..18]),
            inertia: inertia(&x[18..24]),
            rotor: x[24],
        }
    });
    let base = Base {
        mass: base[0],
        center: Vector3::from_column_slice(&base[1..4]),
        inertia: inertia(&base[4..10]),
    };
    Floating::new(base, links).unwrap()
}

fn whole(x: &[f64]) -> Whole<f64, JOINTS> {
    Whole {
        moving: Vector3::from_column_slice(&x[..3]),
        turning: Vector3::from_column_slice(&x[3..6]),
        joints: SVector::from_column_slice(&x[6..]),
    }
}

/// The largest difference of any number.
fn off(a: &Whole<f64, JOINTS>, b: &Whole<f64, JOINTS>) -> f64 {
    let moving = (a.moving - b.moving).amax();
    let turning = (a.turning - b.turning).amax();
    moving.max(turning).max((a.joints - b.joints).amax())
}

#[test]
fn drake_finds_the_same_forces_while_the_real_robot_lands() {
    let robot = robot();
    // From the description: 33.0052 kg.
    assert!((robot.total_mass() - 33.0052).abs() < 1e-9);
    let mut fastest = 0.0_f64;
    for i in 0..CASES {
        let of = |name: &str, size: usize| numbers(name)[i * size..(i + 1) * size].to_vec();
        let turn = of("turn", 4);
        let state = State {
            pose: Pose {
                place: Vector3::from_column_slice(&of("place", 3)),
                turn: UnitQuaternion::new_normalize(Quaternion::new(
                    turn[0], turn[1], turn[2], turn[3],
                )),
            },
            positions: SVector::from_column_slice(&of("q", JOINTS)),
            speeds: whole(&of("v", JOINTS + 6)),
        };
        let (accelerations, expected) = (
            whole(&of("a", JOINTS + 6)),
            whole(&of("forces", JOINTS + 6)),
        );
        let forces = robot.forces(&state, &accelerations);
        // Up to 3000 N.
        assert!(off(&forces, &expected) < 1e-8, "{i}: {forces:?}");
        // And back. The toes move 1 kg m² with 0.01, so a few digits are lost.
        let back = robot.accelerations(&state, &expected);
        assert!(off(&back, &accelerations) < 1e-6, "{i}: {back:?}");
        let center = Vector3::from_column_slice(&of("center", 3));
        assert!((robot.center_of_mass(&state) - center).amax() < 1e-10);
        fastest = fastest.max(state.speeds.joints.amax());
    }
    // These states are not easy ones: joints turn fast, as in a real landing.
    assert!(fastest > 5.0, "{fastest}");
}
