//! A UR5e against Drake, with the numbers of its maker.

#[path = "../../skeg-body/tests/common/mod.rs"]
mod common;

use common::{Answers, matrix, vector};
use skeg::nalgebra::{Matrix3, SVector, Vector3};
use skeg_body::Tree;
use skeg_ur::ur5e;

const CASES: usize = 100;

fn arm() -> Tree<f64, 6> {
    Tree::new(ur5e::links()).unwrap()
}

/// The arm in some state, some with a load of 5 kg, and some on a ceiling.
struct Case {
    tree: Tree<f64, 6>,
    q: SVector<f64, 6>,
    v: SVector<f64, 6>,
    a: SVector<f64, 6>,
}

fn each(mut check: impl FnMut(&Case, &dyn Fn(&str) -> Vec<f64>)) {
    let answers = Answers::read(include_str!("reference/ur5e.txt"));
    let mut kinds = [0; 2];
    for case in 0..CASES {
        let get = |name: &str| answers.case(&format!("arm.{name}"), case, CASES).to_vec();
        let mut links = ur5e::links();
        if get("loaded")[0] > 0.5 {
            let inertia = Matrix3::from_diagonal(&Vector3::new(0.01, 0.02, 0.015));
            links[5] = links[5].with_load(5.0, &Vector3::new(0.0, 0.02, 0.05), &inertia);
            kinds[0] += 1;
        }
        let mut tree = Tree::new(links).unwrap();
        if get("hanging")[0] > 0.5 {
            tree = tree.with_gravity(Vector3::new(0.0, 0.0, 9.81));
            kinds[1] += 1;
        }
        let (q, v, a) = (vector(&get("q")), vector(&get("v")), vector(&get("a")));
        check(&Case { tree, q, v, a }, &get);
    }
    assert!(kinds[0] == 25 && kinds[1] == 20);
}

#[test]
fn a_ur5e_needs_the_same_torques_as_in_drake() {
    let (mut fine, mut rough) = (0.0_f64, 0.0_f64);
    each(|Case { tree, q, v, a }, drake| {
        let right = vector::<6>(&drake("torques"));
        fine = fine.max((tree.torques(q, v, a) - right).amax());
        let ours = tree
            .cast::<f32>()
            .torques(&q.cast::<f32>(), &v.cast(), &a.cast());
        rough = rough.max((ours.cast::<f64>() - right).amax());
    });
    println!("off by {fine:.1e} N m in f64 and {rough:.1e} N m in f32");
    assert!(fine < 1e-9 && rough < 1e-4, "{fine} {rough}");
}

#[test]
fn an_arm_that_is_stretched_out_is_heavy() {
    let right = SVector::from([0.0, -59.756, -18.439, 0.0, 0.0, 0.0]);
    let ours = arm().holding(&SVector::<f64, 6>::zeros());
    assert!((ours - right).amax() < 1e-3, "{ours}");
}

#[test]
fn a_ur5e_weighs_the_same_as_in_drake() {
    let mut worst = [0.0_f64; 3];
    each(|Case { tree, q, v, a }, drake| {
        let right = matrix::<6, 6>(&drake("mass"));
        worst[0] = worst[0].max((tree.mass(q) - right).amax());
        let torques = vector::<6>(&drake("torques"));
        worst[1] = worst[1].max((tree.accelerations(q, v, &torques) - a).amax());
        let rough = tree
            .cast::<f32>()
            .accelerations(&q.cast::<f32>(), &v.cast(), &torques.cast());
        worst[2] = worst[2].max((rough.cast::<f64>() - a).amax());
    });
    println!("mass, accelerations and those in f32 are off by {worst:?}");
    assert!(
        worst[0] < 1e-9 && worst[1] < 1e-9 && worst[2] < 1e-3,
        "{worst:?}"
    );
}
