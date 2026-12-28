//! The solvers on large problems, against those that Drake uses.
//! The answers come from `py/underactuated/solvers_reference.py`.

mod common;

use common::Reference;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::nalgebra::DVector;
use skeg_lab_optimal::{
    nlp::{Entry, SparseQp},
    sos::{Affine, Polynomial, Program, monomials},
};

const MASSES: usize = 4;
const MOTORS: usize = 2;

fn answers() -> Reference {
    Reference::new(include_str!("reference/solvers.txt"))
}

/// A chain of masses with springs has to come to rest, and after each step, one of two pushes comes. The plan has an answer
/// for both, so it is a tree.
fn branching(nodes: usize) -> SparseQp {
    const DT: f64 = 0.1;
    let n = 2 * MASSES;
    let step = n + MOTORS;
    let mut a: Vec<Entry> = Vec::new();
    let mut targets = Vec::new();
    for k in 0..nodes {
        for i in 0..n {
            let row = targets.len();
            let push = (i as f64 + 3.0 * k as f64).sin();
            a.push((row, k * step + i, 1.0));
            if k == 0 {
                targets.push((push, push));
                continue;
            }
            targets.push((0.05 * push, 0.05 * push));
            let parent = (k - 1) / 2 * step;
            let mut before = |j: usize, value: f64| a.push((row, parent + j, -value));
            before(i, 1.0);
            if i < MASSES {
                before(MASSES + i, DT);
            } else {
                let i = i - MASSES;
                before(i, -2.0 * DT);
                if i > 0 {
                    before(i - 1, DT);
                }
                if i + 1 < MASSES {
                    before(i + 1, DT);
                }
                before(n + i / 2, [DT, -DT][i % 2]);
            }
        }
    }
    let of_each = |state: f64, input: f64| {
        (0..step * nodes).map(move |i| if i % step < n { state } else { input })
    };
    SparseQp {
        p: of_each(1.0, 0.1)
            .enumerate()
            .map(|(i, w)| (i, i, w))
            .collect(),
        q: DVector::zeros(step * nodes),
        a,
        targets,
        limits: of_each(4.0, 0.5).map(|limit| (-limit, limit)).collect(),
    }
}

#[test]
fn plans_that_branch_agree_with_clarabel() {
    let drake = answers();
    for nodes in [15, 255] {
        let best = branching(nodes).solve().unwrap();
        let cost = drake.value(&format!("branching.{nodes}.cost"));
        println!(
            "{nodes} nodes: {:.1e}, {} steps",
            (best.cost / cost - 1.0).abs(),
            best.iterations
        );
        assert!((best.cost / cost - 1.0).abs() < 1e-8);
        let first = drake.values(&format!("branching.{nodes}.first"));
        for (ours, known) in best.x.iter().skip(2 * MASSES).zip(first) {
            assert!((ours - known).abs() < 1e-6, "{ours} {known}");
        }
    }
}

/// A program with a random answer that is the best one by construction: `q` balances multipliers of the right signs.
/// Many unknowns have neither a limit nor a cost of their own, and all have different units.
fn random(rng: &mut StdRng, is_linear: bool) -> (SparseQp, f64) {
    let n = rng.random_range(20..320_usize);
    let rows = n / 2;
    let units: Vec<f64> = (0..n)
        .map(|_| 10.0_f64.powf(rng.random_range(-1.5..1.5)))
        .collect();
    let mut a: Vec<Entry> = Vec::new();
    for row in 0..rows {
        for j in [2 * row, rng.random_range(0..n), rng.random_range(0..n)] {
            a.push((row, j, rng.random_range(-1.0..1.0) * units[j]));
        }
    }
    let x = DVector::from_fn(n, |j, _| rng.random_range(-1.0..1.0) / units[j]);
    let y = DVector::from_fn(rows, |_, _| rng.random_range(-1.0..1.0));
    let mut right = vec![0.0; rows];
    let mut q = DVector::zeros(n);
    for &(row, j, value) in &a {
        right[row] += value * x[j];
        q[j] -= value * y[row];
    }
    let mut p: Vec<Entry> = Vec::new();
    let mut limits = Vec::new();
    for j in 0..n {
        let kind = rng.random_range(0.0..1.0);
        limits.push(if kind < 0.4 {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else if kind < 0.7 {
            q[j] += rng.random_range(0.0..1.0) * units[j];
            (x[j], f64::INFINITY)
        } else {
            (x[j] - 0.5 / units[j], x[j] + 0.5 / units[j])
        });
        if !is_linear && rng.random_range(0.0..1.0) < 0.3 {
            let weight = rng.random_range(0.0..1.0) * units[j].powi(2);
            p.push((j, j, weight));
            q[j] -= weight * x[j];
        }
    }
    let bend: f64 = p.iter().map(|&(j, _, w)| 0.5 * w * x[j] * x[j]).sum();
    let cost = q.dot(&x) + bend;
    let targets = right.into_iter().map(|b| (b, b)).collect();
    let qp = SparseQp {
        p,
        q,
        a,
        targets,
        limits,
    };
    (qp, cost)
}

#[test]
fn random_problems_reach_the_cost_that_they_were_built_for() {
    let mut rng = StdRng::seed_from_u64(1);
    let (mut failed, mut poor) = (0, 0);
    for round in 0..400 {
        let (qp, cost) = random(&mut rng, round % 2 == 0);
        match qp.solve() {
            Ok(best) if (best.cost - cost).abs() < 1e-6 * (1.0 + cost.abs()) => {}
            Ok(_) => poor += 1,
            Err(_) => failed += 1,
        }
    }
    println!("{failed} failed, {poor} poor of 400");
    // A wrong answer is worse than none. Without a choice of pivots, more than a tenth of them fail.
    assert!(poor == 0 && failed <= 4, "{failed} {poor}");
}

/// The largest number that is below a random polynomial of degree 4 as a sum of squares can show.
#[test]
fn the_lowest_value_of_a_polynomial_agrees_with_clarabel() {
    let variables = 6;
    let mut p = Polynomial::zero(variables);
    for (i, monomial) in monomials(variables, 1..=4).into_iter().enumerate() {
        let is_pure = monomial.powers().contains(&4);
        let value = 0.3 * (i as f64).sin() + if is_pure { 2.0 } else { 0.0 };
        p = p + Polynomial::from_terms(variables, [(monomial, value)]);
    }
    let mut program = Program::new(variables);
    let low = program.number();
    program.maximize(&low);
    program.require_squares(&(Affine::from(p) - &low));
    let best = program.solve().unwrap();
    let known = answers().value("quartic.lowest");
    println!(
        "quartic: {:.1e}, {} steps",
        (best.number(&low) - known).abs(),
        best.solver.iterations
    );
    assert!((best.number(&low) - known).abs() < 1e-7);
}
