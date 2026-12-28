//! The robots with a free base that Drake and `MuJoCo` answered questions about.

use skeg::nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector3};
use skeg_body::{Base, Floating, Pose, State, Whole};

use super::common::{Answers, Largest, link, vector};

pub const CASES: usize = 25;
pub const POINT: Vector3<f64> = Vector3::new(0.1, -0.05, 0.2);

#[allow(dead_code, reason = "not all tests need all of it")]
pub struct Case<const N: usize> {
    pub robot: Floating<f64, N>,
    pub state: State<f64, N>,
    pub accelerations: Whole<f64, N>,
}

/// The base, first how it moves and then how it turns, and then the joints.
pub fn whole<const N: usize>(x: &[f64]) -> Whole<f64, N> {
    Whole {
        moving: vector(&x[0..3]),
        turning: vector(&x[3..6]),
        joints: vector(&x[6..]),
    }
}

/// Calls `check` with each case, and a way to look up what somebody says about it.
pub fn each<const N: usize>(
    answers: &Answers,
    mut check: impl FnMut(&Case<N>, &dyn Fn(&str) -> Vec<f64>),
) {
    let robots = Answers::read(include_str!("../reference/floating.txt"));
    for case in 0..CASES {
        let get = |name: &str| robots.case(&format!("{N}.{name}"), case, CASES).to_vec();
        let (links, x) = (get("links"), get("base"));
        let base = Base {
            mass: x[0],
            center: vector(&x[1..4]),
            inertia: Matrix3::new(x[4], x[5], x[6], x[5], x[7], x[8], x[6], x[8], x[9]),
        };
        let links = core::array::from_fn(|i| link(&links[25 * i..25 * (i + 1)]));
        let gravity = vector::<3>(&get("gravity"));
        let robot = Floating::new(base, links).unwrap().with_gravity(gravity);
        let turn = get("turn");
        let turn = Quaternion::new(turn[0], turn[1], turn[2], turn[3]);
        let state = State {
            pose: Pose {
                place: vector(&get("place")),
                turn: UnitQuaternion::from_quaternion(turn),
            },
            positions: vector(&get("q")),
            speeds: whole(&get("v")),
        };
        let accelerations = whole(&get("a"));
        check(
            &Case {
                robot,
                state,
                accelerations,
            },
            &|name| answers.case(&format!("{N}.{name}"), case, CASES).to_vec(),
        );
    }
}

/// How far two are apart at most.
pub fn off<const N: usize>(a: &Whole<f64, N>, b: &Whole<f64, N>) -> f64 {
    let base = (a.moving - b.moving)
        .largest()
        .max((a.turning - b.turning).largest());
    base.max((a.joints - b.joints).largest())
}
