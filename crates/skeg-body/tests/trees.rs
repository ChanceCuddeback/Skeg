//! Random trees of hinges and sliders against Drake.

mod common;

use common::{Answers, link, vector};
use skeg::nalgebra::{SVector, Vector3};
use skeg_body::Tree;

/// A tree in some state, and the largest difference to Drake for each question.
struct Case<const N: usize> {
    tree: Tree<f64, N>,
    q: SVector<f64, N>,
    v: SVector<f64, N>,
    a: SVector<f64, N>,
}

const CASES: usize = 25;

/// Calls `check` with each case, and a way to look up what Drake says about it.
fn each<const N: usize>(
    answers: &Answers,
    mut check: impl FnMut(&Case<N>, &dyn Fn(&str) -> Vec<f64>),
) {
    for case in 0..CASES {
        let get = |name: &str| answers.case(&format!("{N}.{name}"), case, CASES).to_vec();
        let links = get("links");
        let links: [_; N] = core::array::from_fn(|i| link(&links[25 * i..25 * (i + 1)]));
        let gravity = Vector3::from_column_slice(&get("gravity"));
        let tree = Tree::new(links).unwrap().with_gravity(gravity);
        let (q, v, a) = (vector(&get("q")), vector(&get("v")), vector(&get("a")));
        check(&Case { tree, q, v, a }, &get);
    }
}

fn answers() -> Answers {
    Answers::read(include_str!("reference/trees.txt"))
}

/// How far the torques are off, compared to the largest one.
fn torques<const N: usize>() -> f64 {
    let mut worst = 0.0_f64;
    each::<N>(&answers(), |case, drake| {
        let right = vector::<N>(&drake("torques"));
        let ours = case.tree.torques(&case.q, &case.v, &case.a);
        worst = worst.max((ours - right).amax() / right.amax());
    });
    worst
}

#[test]
fn random_trees_need_the_same_torques_as_in_drake() {
    let worst = [
        torques::<1>(),
        torques::<2>(),
        torques::<5>(),
        torques::<12>(),
    ];
    println!("off by {worst:.1?} of the largest");
    assert!(worst.iter().all(|off| *off < 1e-9), "{worst:?}");
}

#[test]
fn gravity_is_the_only_thing_that_holding_counts() {
    each::<5>(&answers(), |case, _| {
        let Case { tree, q, v, a } = case;
        let without = tree.with_gravity(Vector3::zeros()).torques(q, v, a);
        let off = without + tree.holding(q) - tree.torques(q, v, a);
        assert!(off.amax() < 1e-12, "{off}");
        let still = tree.torques(q, &SVector::zeros(), &SVector::zeros());
        assert!((still - tree.holding(q)).amax() < 1e-15);
    });
}
