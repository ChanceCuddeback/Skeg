//! Least squares with limits. An answer is the best one if and only if it keeps some simple laws, so that is what these tests check.

#![cfg(feature = "nalgebra")]

mod common;

use common::Rng;
use skeg::{
    nalgebra::{Matrix1, Matrix2, RowVector2, SMatrix, SVector, Vector1, Vector2},
    optimize::{Status, squares::Squares},
};

/// How many limits hold the answer, and how far it is from the laws of a best answer: all limits are kept, limits only push and only where the
/// answer touches them, and all pushes and pulls are in balance. (The Karush-Kuhn-Tucker conditions. They are enough because the problem is convex.)
fn check<const M: usize, const K: usize, const C: usize>(
    problem: &Squares<f64, M, K, C>,
    x: &SVector<f64, M>,
    pushes: &SVector<f64, C>,
) -> (usize, f64) {
    let now = problem.limited.tr_mul(x);
    let mut off = 0.0_f64;
    for i in 0..C {
        let beyond = (now[i] - problem.high[i]).max(problem.low[i] - now[i]);
        // One that gave way pushes as hard as it is worth, on the right side.
        let has_given = (pushes[i].abs() - problem.prices[i]).abs() < 1e-9;
        off = off.max(pushes[i].abs() - problem.prices[i]);
        if has_given && beyond > 1e-9 {
            assert_eq!(pushes[i] > 0.0, now[i] > problem.high[i]);
            continue;
        }
        off = off.max(beyond);
        if pushes[i] > 0.0 {
            off = off.max((now[i] - problem.high[i]).abs());
        } else if pushes[i] < 0.0 {
            off = off.max((now[i] - problem.low[i]).abs());
        }
    }
    let left = problem.effect * x - problem.demand;
    let away = (x - problem.preferred).component_mul(&problem.pull.component_mul(&problem.pull));
    let force = problem.effect.transpose() * left + away + problem.limited * pushes;
    assert!(force.iter().all(|x| x.is_finite()));
    (
        pushes.iter().filter(|x| **x != 0.0).count(),
        off.max(force.amax()),
    )
}

/// The largest error in `f64` and in `f32`, and the most limits and rounds.
fn random<const M: usize, const K: usize, const C: usize>(
    seed: u64,
    cases: usize,
) -> (f64, f64, usize, u32) {
    let mut noise = Rng(seed);
    let (mut fine, mut rough, mut most, mut rounds) = (0.0_f64, 0.0_f64, 0, 0);
    for case in 0..cases {
        let mut limited = SMatrix::<f64, M, C>::from_fn(|_, _| noise.normal());
        // Something that keeps all limits, so that there is an answer.
        let inside = SVector::<f64, M>::from_fn(|_, _| noise.normal());
        let mut room = SVector::<f64, C>::from_fn(|_, _| noise.normal().abs() * 0.3);
        match case % 5 {
            // Many limits meet in one point, as at the tip of a cone.
            1 => room.fill(0.0),
            // The same limit twice, and one that depends on two others.
            2 => {
                let (a, b) = (
                    limited.column(0).into_owned(),
                    limited.column(1).into_owned(),
                );
                limited.set_column(2, &a);
                limited.set_column(3, &(a + b));
                (room[2], room[3]) = (room[0], room[0] + room[1]);
            }
            // Some limits are only about the last numbers, and some only about a few in the middle.
            3 => (0..C).for_each(|i| limited.column_mut(i).rows_mut(0, i % M).fill(0.0)),
            4 => (0..C).filter(|i| i % 3 > 0).for_each(|i| {
                let first = M / 2 + i % (M / 2);
                limited.column_mut(i).rows_mut(0, first).fill(0.0);
                limited
                    .column_mut(i)
                    .rows_mut(first + 1, M - first - 1)
                    .fill(0.0);
            }),
            _ => {}
        }
        let middle = limited.tr_mul(&inside);
        let mut problem = Squares {
            effect: SMatrix::<f64, K, M>::from_fn(|_, _| noise.normal()),
            demand: SVector::<f64, K>::from_fn(|_, _| 5.0 * noise.normal()),
            pull: SVector::<f64, M>::repeat(0.05),
            preferred: SVector::<f64, M>::from_fn(|_, _| noise.normal()),
            limited,
            low: middle - room,
            high: middle + room,
            // Every third problem has limits that may give way.
            prices: SVector::from_fn(|i, _| {
                if case % 3 == 0 && i % 2 == 0 {
                    noise.normal().abs() * 3.0
                } else {
                    f64::INFINITY
                }
            }),
        };
        for i in 0..C {
            match (case + i) % 7 {
                0 => problem.low[i] = f64::NEG_INFINITY,
                1 => problem.high[i] = f64::INFINITY,
                _ => {}
            }
        }
        let best = problem.solve().unwrap();
        assert_eq!(best.status, Status::Solved, "case {case}");
        let (count, off) = check(&problem, &best.x, &best.pushes);
        fine = fine.max(off);
        most = most.max(count);
        rounds = rounds.max(best.rounds);

        let small = Squares::<f32, M, K, C> {
            effect: problem.effect.cast(),
            demand: problem.demand.cast(),
            pull: problem.pull.cast(),
            preferred: problem.preferred.cast(),
            limited: problem.limited.cast(),
            low: problem.low.cast(),
            high: problem.high.cast(),
            prices: problem.prices.cast(),
        };
        let small = small.solve().unwrap();
        assert_eq!(small.status, Status::Solved, "case {case} in f32");
        // Some of these are so close to impossible that other numbers do as well. So see whether they keep the limits, and what they cost.
        let x = small.x.cast::<f64>();
        let now = problem.limited.tr_mul(&x);
        let beyond = |now: &SVector<f64, C>, i: usize| {
            (now[i] - problem.high[i]).max(problem.low[i] - now[i])
        };
        for i in (0..C).filter(|i| problem.prices[*i].is_infinite()) {
            let size = problem.limited.column(i).norm() * x.norm();
            rough = rough.max(beyond(&now, i) / size);
        }
        let cost = |x: &SVector<f64, M>| {
            let away = (x - problem.preferred).component_mul(&problem.pull);
            let now = problem.limited.tr_mul(x);
            let given: f64 = (0..C)
                .filter(|i| problem.prices[*i].is_finite())
                .map(|i| 2.0 * problem.prices[i] * beyond(&now, i).max(0.0))
                .sum();
            (problem.effect * x - problem.demand).norm_squared() + away.norm_squared() + given
        };
        rough = rough.max((cost(&x) - cost(&best.x)) / cost(&SVector::zeros()));
    }
    (fine, rough, most, rounds)
}

#[test]
fn random_answers_are_the_best_ones() {
    for (fine, rough, most, rounds) in [
        random::<4, 3, 6>(1, 3000),
        random::<12, 8, 20>(2, 500),
        random::<24, 18, 32>(3, 300),
    ] {
        println!(
            "off by {fine:.1e}, and in f32 by {rough:.1e}, with up to {most} limits in {rounds} rounds"
        );
        assert!(fine < 1e-9);
        assert!(rough < 1e-3);
    }
}

#[test]
fn nobody_can_keep_limits_that_exclude_each_other() {
    let problem = Squares {
        effect: Matrix2::identity(),
        demand: Vector2::new(1.0, 2.0),
        pull: Vector2::repeat(1e-3),
        preferred: Vector2::zeros(),
        limited: Matrix2::new(1.0, 1.0, 1.0, 1.0),
        low: Vector2::new(1.0, f64::NEG_INFINITY),
        high: Vector2::new(f64::INFINITY, 0.0),
        prices: Vector2::repeat(f64::INFINITY),
    };
    assert_eq!(problem.solve().unwrap().status, Status::Stuck);
    // And if the lower end is above the upper one, that is a mistake.
    let (low, high) = (Vector2::repeat(1.0), Vector2::zeros());
    assert_eq!(
        Squares {
            low,
            high,
            ..problem
        }
        .solve(),
        None
    );
}

#[test]
fn numbers_that_make_no_sense_give_none() {
    let problem = Squares {
        effect: RowVector2::new(1.0_f64, 2.0),
        demand: Vector1::new(1.0),
        pull: Vector2::repeat(0.1),
        preferred: Vector2::zeros(),
        limited: Vector2::new(1.0, 0.0),
        low: Vector1::new(-1.0),
        high: Vector1::new(0.1),
        prices: Vector1::repeat(f64::INFINITY),
    };
    assert!(problem.solve().is_some());
    for nonsense in [f64::NAN, f64::INFINITY] {
        let mut wrong = problem;
        wrong.effect[1] = nonsense;
        assert_eq!(wrong.solve(), None);
        let mut wrong = problem;
        wrong.demand[0] = nonsense;
        assert_eq!(wrong.solve(), None);
        let mut wrong = problem;
        wrong.limited[1] = nonsense;
        assert_eq!(wrong.solve(), None);
        let mut wrong = problem;
        wrong.preferred[0] = nonsense;
        assert_eq!(wrong.solve(), None);
    }
    let mut wrong = problem;
    wrong.high[0] = f64::NAN;
    assert_eq!(wrong.solve(), None);
    // Nothing says what the second number should be.
    let free = Squares {
        effect: RowVector2::new(1.0, 0.0),
        pull: Vector2::zeros(),
        ..problem
    };
    assert_eq!(free.solve(), None);
}

/// One limit that may give way against one that must hold, or against what all of it is for.
#[test]
fn a_limit_gives_way_if_it_is_not_worth_it() {
    let must = f64::INFINITY;
    let problem = Squares {
        effect: Matrix1::new(1.0),
        demand: Vector1::new(0.0),
        pull: Vector1::new(1e-3),
        preferred: Vector1::zeros(),
        limited: RowVector2::new(1.0, 1.0),
        low: Vector2::new(1.0, -must),
        high: Vector2::new(must, 0.4),
        prices: Vector2::new(5.0, must),
    };
    // It cannot be above 1 and below 0.4. The first one is worth less.
    let best = problem.solve().unwrap();
    assert_eq!(best.status, Status::Solved);
    assert!((best.x[0] - 0.4).abs() < 1e-9 && (best.pushes[0] + 5.0).abs() < 1e-9);
    // Without the other one, 1 costs 1, and a push of 1 is enough for that.
    let high = Vector2::repeat(must);
    let best = Squares { high, ..problem }.solve().unwrap();
    assert!((best.x[0] - 1.0).abs() < 1e-9 && (best.pushes[0] + 1.0).abs() < 1e-3);
    // And if it is worth only 0.7, it stays at 0.7.
    let prices = Vector2::new(0.7, must);
    let best = Squares {
        high,
        prices,
        ..problem
    }
    .solve()
    .unwrap();
    assert!((best.x[0] - 0.7).abs() < 1e-3, "{best:?}");
    // If it is worth less than nothing, that is a mistake.
    let prices = Vector2::new(-1.0, must);
    assert_eq!(Squares { prices, ..problem }.solve(), None);
}

/// A push says how much it would help if its limit gave way.
#[test]
fn pushes_are_prices() {
    let problem = Squares {
        effect: Matrix1::new(2.0_f64),
        demand: Vector1::new(10.0),
        pull: Vector1::new(1e-6),
        preferred: Vector1::zeros(),
        limited: Matrix1::new(1.0),
        low: Vector1::new(-1.0),
        high: Vector1::new(3.0),
        prices: Vector1::repeat(f64::INFINITY),
    };
    let cost = |x: f64| (2.0 * x - 10.0).powi(2);
    let best = problem.solve().unwrap();
    let small = 1e-4;
    let gain = (cost(3.0) - cost(3.0 + small)) / small;
    assert!((2.0 * best.pushes[0] - gain).abs() < 1e-3);
    // And from the other side.
    let below = Squares {
        demand: Vector1::new(-10.0),
        ..problem
    };
    let best = below.solve().unwrap();
    assert!((best.x[0] + 1.0).abs() < 1e-12 && best.pushes[0] < 0.0);
}
