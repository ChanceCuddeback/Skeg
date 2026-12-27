//! Linear systems with limits, against Drake, `SciPy` and formulas. `py/underactuated/mpc_reference.py` wrote
//! down the answers.
//!
//! `Qp` stops when each of about 50 limits adds less than 1e-9 to the error of the cost, so 1e-7 is left. The cost
//! is flat around the best plan, so the inputs are only as good as the root of that. Hence the constants below.
//! Clarabel is asked for 12 digits.

mod common;

use common::Reference;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::{
    Controller, Elapsed,
    design::{Sampled, sample},
    optimize::{
        Status,
        linear::{LinearMpc, LinearTask},
        sets::Range,
    },
};
use skeg_lab_optimal::{
    explicit_mpc::{Constrained, Explicit, Lookup},
    invariant::{Polytope, Terminal, largest_controllable, largest_invariant},
    minimum_time::MinimumTime,
    nalgebra::{DMatrix, DVector, Matrix1, Matrix2, SMatrix, SVector, Vector2, dvector},
    qp::NoSolution,
};

/// How far the plan of a `Qp` can be off, in its cost and in its inputs.
const COST: f64 = 2e-7;
const INPUT: f64 = 4e-4;

fn drake() -> Reference {
    Reference::new(include_str!("reference/mpc.txt"))
}

/// Row by row, as many as there are.
fn rows<const D: usize>(values: &[f64]) -> Vec<SVector<f64, D>> {
    values.chunks(D).map(SVector::from_column_slice).collect()
}

fn set(drake: &Reference, name: &str) -> Polytope {
    let h = DVector::from_column_slice(drake.values(&format!("{name}.h")));
    let g = drake.values(&format!("{name}.g"));
    let n = g.len() / h.len();
    Polytope::new(DMatrix::from_row_slice(h.len(), n, g), h)
}

fn model<const N: usize, const M: usize>(drake: &Reference, name: &str) -> Sampled<f64, N, M> {
    Sampled {
        transition: drake.matrix(&format!("{name}.a")),
        input: drake.matrix(&format!("{name}.b")),
    }
}

/// A brick on ice with steps of `dt` seconds.
fn brick(dt: f64) -> Sampled<f64, 2, 1> {
    let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
    sample(&rates, &Vector2::new(0.0, 1.0), dt)
}

fn problem<const N: usize, const M: usize>(
    drake: &Reference,
    name: &str,
    end: Polytope,
) -> Constrained<N, M> {
    Constrained {
        model: model(drake, name),
        error: drake.matrix(&format!("{name}.error")),
        effort: drake.matrix(&format!("{name}.effort")),
        last: drake.matrix(&format!("{name}.last")),
        states: set(drake, &format!("{name}.states")),
        inputs: set(drake, &format!("{name}.inputs")),
        end,
        steps: drake.value(&format!("{name}.steps")) as usize,
    }
}

fn check_policy<const M: usize>(name: &str) {
    let drake = drake();
    let problem = problem::<2, M>(&drake, name, set(&drake, &format!("{name}.end")));
    let policy = Explicit::new(&problem);
    let lookup = Lookup::new(&policy);
    println!(
        "{name}: {} regions, {} nodes, at most {} comparisons",
        policy.regions.len(),
        lookup.size(),
        lookup.depth()
    );
    let starts = rows::<2>(drake.values(&format!("{name}.starts")));
    let firsts = rows::<M>(drake.values(&format!("{name}.firsts")));
    let costs = drake.values(&format!("{name}.costs"));
    for ((x, first), cost) in starts.iter().zip(&firsts).zip(costs) {
        let online = problem.plan(x).unwrap();
        assert!((online.cost - cost).abs() < COST * (1.0 + cost), "{x}");
        assert!((online.inputs[0] - first).amax() < INPUT, "{x}");
        // The policy needs no iteration, so it has nearly all digits.
        let offline = policy.command(x).unwrap();
        assert!((offline - first).amax() < 1e-9, "{x} {offline} {first}");
    }
    for x in rows::<2>(drake.values(&format!("{name}.impossible"))) {
        assert_eq!(problem.plan(&x), Err(NoSolution), "{x}");
        assert_eq!(policy.command(&x), None, "{x}");
        assert_eq!(lookup.command(&x), None, "{x}");
    }

    // Many more states: the same as the quadratic program.
    let mut rng = StdRng::seed_from_u64(1);
    let (_, high) = problem.states.bounding_box().unwrap();
    let mut inside = 0;
    for _ in 0..500 {
        let x = Vector2::from_fn(|i, _| high[i] * rng.random_range(-1.0..1.0));
        let offline = policy.command(&x);
        assert_eq!(lookup.command(&x).is_some(), offline.is_some(), "{x}");
        match (problem.plan(&x), offline) {
            (Ok(online), Some(offline)) => {
                let off = (online.inputs[0] - offline).amax();
                assert!(off < INPUT, "{x}: {off}");
                let off = (lookup.command(&x).unwrap() - offline).amax();
                assert!(off < 1e-9, "{x}: {off}");
                let state = dvector![x[0], x[1]];
                let within = |region: &&skeg_lab_optimal::explicit_mpc::Region<2, M>| {
                    region.set.contains(&state, -1e-6)
                };
                // Where limits depend on each other, two regions can overlap, but only with the same input.
                for region in policy.regions.iter().filter(within) {
                    let other = region.gain * x + region.offset;
                    assert!((other - offline).amax() < 1e-9, "{x}");
                }
                inside += 1;
            }
            (Err(NoSolution), None) => {}
            // Only on the very edge may they disagree.
            other => panic!("{x}: {other:?}"),
        }
    }
    assert!(inside > 100, "{inside}");
}

#[test]
fn the_explicit_policy_is_what_drake_does() {
    check_policy::<1>("cart");
    check_policy::<2>("pair");
}

/// No library knows these. The corners of the invariant sets come from the limits after 0 to 400 steps
/// (by qhull), and the reach of the controllable ones from plans of 90 steps (by Clarabel).
#[test]
fn invariant_sets_are_those_of_scipy_and_drake() {
    let drake = drake();
    for name in ["slow", "jump", "spiral"] {
        let model = model::<2, 1>(&drake, name);
        let get = |what: &str| set(&drake, &format!("{name}.{what}"));
        let (states, inputs) = (get("states"), get("inputs"));
        let error = drake.matrix(&format!("{name}.error"));
        let effort = drake.matrix(&format!("{name}.effort"));
        let end = Terminal::new(&model, &error, &effort, &states, &inputs).unwrap();
        assert!((end.gain - drake.matrix(&format!("{name}.gain"))).amax() < 1e-9);
        assert!((end.cost - drake.matrix(&format!("{name}.last"))).amax() < 1e-7);

        let corners = end.set.vertices();
        let expected = rows::<2>(drake.values(&format!("{name}.corners")));
        assert_eq!(corners.len(), expected.len(), "{name}: {corners:?}");
        for corner in &expected {
            let gap = corners.iter().map(|c| (c - corner).amax());
            let gap = gap.fold(f64::INFINITY, f64::min);
            assert!(gap < 1e-6, "{name}: {gap}");
        }

        let all = largest_controllable(&model, &states, &inputs, 1e-7, 200).unwrap();
        assert!(all.contains_set(&end.set, 1e-6));
        let reach = drake.values(&format!("{name}.controllable"));
        for (i, reach) in reach.iter().enumerate() {
            let angle = std::f64::consts::PI / 8.0 * i as f64;
            let ours = all.support(&dvector![angle.cos(), angle.sin()]).unwrap();
            assert!((ours - reach).abs() < 1e-5, "{name} {i}: {ours} {reach}");
        }
    }
}

#[test]
fn polytopes_are_those_of_drake() {
    let drake = drake();
    let big = set(&drake, "rest");
    let small = Polytope::boxed(&dvector![-0.3, -0.1, -0.2], &dvector![0.3, 0.1, 0.2]);
    let rest = big.pontryagin_difference(&small).unwrap();
    let (_, radius) = rest.center().unwrap();
    assert!((radius - drake.value("rest.radius")).abs() < 1e-7);
    assert_eq!(rest.minimal().h().len(), drake.value("rest.sides") as usize);
    let directions = rows::<3>(drake.values("rest.directions"));
    for (side, reach) in directions.iter().zip(drake.values("rest.reach")) {
        let ours = rest.support(&DVector::from_column_slice(side.as_slice()));
        assert!((ours.unwrap() - reach).abs() < 1e-7);
    }
}

/// The fastest time to stop at 0 with a push of at most 1: full power one way, then the other.
fn fastest(x: &Vector2<f64>) -> f64 {
    // By symmetry, only the side from which one has to push back first.
    let side = x[0] + x[1] * x[1].abs() / 2.0;
    let (q, v) = if side >= 0.0 {
        (x[0], x[1])
    } else {
        (-x[0], -x[1])
    };
    v + 2.0 * (v * v / 2.0 + q).max(0.0).sqrt()
}

#[test]
fn minimum_times_are_those_of_drake_and_of_the_formula() {
    let drake = drake();
    let push = Polytope::boxed(&dvector![-1.0], &dvector![1.0]);
    // The example of the notes, with their 284 states.
    let euler = MinimumTime {
        model: Sampled {
            transition: Matrix2::new(1.0, 0.01, 0.0, 1.0),
            input: Vector2::new(0.0, 0.01),
        },
        inputs: push.clone(),
        target: Vector2::zeros(),
    };
    let start = Vector2::new(-2.0, 0.0);
    // Only the two that matter, because these programs are large.
    let steps = drake.value("brick.steps") as usize;
    assert!(euler.closest(&start, steps - 1).unwrap().1 > 1e-5);
    assert!(euler.closest(&start, steps).unwrap().1 < 1e-7);
    assert!((fastest(&start) - 8.0_f64.sqrt()).abs() < 1e-12);

    let starts = rows::<2>(drake.values("cart_times.starts"));
    for (start, steps) in starts.iter().zip(drake.values("cart_times.steps")) {
        let cart = MinimumTime {
            model: brick(0.05),
            inputs: push.clone(),
            target: Vector2::zeros(),
        };
        let plan = cart.solve(start, 500).unwrap();
        assert_eq!(plan.steps(), *steps as usize, "{start}");
        // It cannot beat the formula, and holding each input for a step costs less than two steps.
        let (time, best) = (plan.steps() as f64 * 0.05, fastest(start));
        assert!(time >= best && time < best + 0.1, "{start}: {time} {best}");
        assert!(plan.states[plan.steps()].amax() < 1e-5);
        assert!(plan.inputs.iter().all(|u| u.amax() < 1.0 + 1e-7));
    }

    let three = MinimumTime {
        model: model::<3, 2>(&drake, "three"),
        inputs: Polytope::boxed(&dvector![-1.0, -0.5], &dvector![1.0, 0.5]),
        target: SVector::zeros(),
    };
    let starts = rows::<3>(drake.values("three.starts"));
    for (start, steps) in starts.iter().zip(drake.values("three.steps")) {
        let plan = three.solve(start, 100).unwrap();
        assert_eq!(plan.steps(), *steps as usize, "{start}");
    }
}

/// How far a closed loop gets, and the cost of each plan.
fn repeat(
    problem: &Constrained<2, 1>,
    start: &Vector2<f64>,
    steps: usize,
) -> (Vec<Vector2<f64>>, Vec<f64>) {
    let (mut x, mut path, mut costs) = (*start, Vec::new(), Vec::new());
    for _ in 0..steps {
        let Ok(plan) = problem.plan(&x) else { break };
        x = plan.states[1];
        path.push(x);
        costs.push(plan.cost);
    }
    (path, costs)
}

/// The point of the notes: a plan that keeps all limits can lead where no plan does.
#[test]
fn a_plan_has_to_end_well() {
    let drake = drake();
    let careless = problem::<2, 1>(&drake, "wall", set(&drake, "wall.states"));
    let Constrained {
        model,
        error,
        effort,
        ref states,
        ref inputs,
        steps,
        ..
    } = careless;
    let (states, inputs) = (states.clone(), inputs.clone());
    let careful =
        Constrained::stabilizing(model, error, effort, states.clone(), inputs.clone(), steps)
            .unwrap();
    assert!((careful.last - careless.last).amax() < 1e-7);

    let start = drake.vector("wall.start");
    for (name, problem) in [("careless", &careless), ("careful", &careful)] {
        let expected = rows::<2>(drake.values(&format!("wall.{name}")));
        let (path, _) = repeat(problem, &start, 12);
        assert_eq!(path.len(), expected.len(), "{name}");
        for (x, expected) in path.iter().zip(&expected) {
            assert!((x - expected).amax() < INPUT, "{name}: {x} {expected}");
        }
    }

    // The careless one drives out of the set from which there is a way at all, and only then notices.
    let all = largest_controllable(&model, &states, &inputs, 1e-7, 200).unwrap();
    let (path, _) = repeat(&careless, &start, 12);
    let doomed = path[path.len() - 1];
    assert!(!all.contains(&dvector![doomed[0], doomed[1]], 1e-3));

    // The careful one always finds a next plan, from wherever it found a first one. Each costs less by at
    // least what the step before it cost, so its cost is a Lyapunov function.
    let mut rng = StdRng::seed_from_u64(2);
    let mut runs = 0;
    while runs < 30 {
        let start = Vector2::new(rng.random_range(-10.0..0.2), rng.random_range(-3.0..3.0));
        if careful.plan(&start).is_err() {
            continue;
        }
        runs += 1;
        let (path, costs) = repeat(&careful, &start, 25);
        assert_eq!(path.len(), 25, "{start}");
        let mut before = start;
        for (two, x) in costs.windows(2).zip(&path) {
            let paid = before.dot(&(error * before));
            assert!(two[1] <= two[0] - paid + 1e-6, "{start}");
            before = *x;
        }
        assert!(path[24].amax() < 1e-2, "{start}: {}", path[24]);
    }
}

/// The controller for chips and the quadratic program solve the same problem, unless the end matters.
#[test]
fn the_chip_finds_the_same_plans() {
    let (error, effort) = (Matrix2::new(1.0, 0.0, 0.0, 0.1), Matrix1::new(0.1));
    let task = LinearTask::new(brick(0.1), error, effort, Range::within(1.0)).unwrap();
    let task = task.with_outputs(SMatrix::<f64, 1, 2>::new(0.0, 1.0), Range::within(0.8));
    let mut chip = LinearMpc::<f64, 2, 1, 20, 1>::new(task, 0.1)
        .unwrap()
        .with_tolerance(1e-9)
        .with_rounds(20_000);
    let speed = Polytope::boxed(
        &dvector![f64::NEG_INFINITY, -0.8],
        &dvector![f64::INFINITY, 0.8],
    );
    let problem = Constrained {
        model: brick(0.1),
        error,
        effort,
        last: task.last,
        states: speed.clone(),
        inputs: Polytope::boxed(&dvector![-1.0], &dvector![1.0]),
        end: speed,
        steps: 20,
    };
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..20 {
        let x = Vector2::new(rng.random_range(-4.0..4.0), rng.random_range(-0.8..0.8));
        let decision = chip.step(&x, Elapsed::seconds(0.1)).unwrap();
        assert_eq!(decision.status, Status::Solved);
        let plan = problem.plan(&x).unwrap();
        for (k, input) in plan.inputs.iter().enumerate() {
            let off = (input[0] - chip.inputs()[k]).abs();
            assert!(off < INPUT, "{x} {k}: {off}");
        }
    }
}

#[test]
fn an_invariant_set_does_not_let_go() {
    // Random stable systems in three dimensions: from anywhere inside, always allowed.
    let mut rng = StdRng::seed_from_u64(4);
    let room = Polytope::boxed(&dvector![-1.0, -2.0, -1.0], &dvector![1.0, 1.0, 3.0]);
    for _ in 0..5 {
        let mut a = DMatrix::from_fn(3, 3, |_, _| rng.random_range(-1.0..1.0));
        let size = a
            .complex_eigenvalues()
            .iter()
            .fold(0.0, |m: f64, z| m.max(z.norm()));
        a *= 0.9 / size;
        let set = largest_invariant(&a, &room, 200).unwrap();
        let (mut inside, mut tried) = (0, 0);
        while inside < 100 {
            tried += 1;
            let start = DVector::from_fn(3, |_, _| rng.random_range(-3.0..3.0));
            let (mut x, mut kept) = (start.clone(), true);
            for _ in 0..200 {
                kept &= room.contains(&x, 0.0);
                x = &a * x;
            }
            // The set is just the states that never leave.
            assert_eq!(set.contains(&start, 0.0), kept, "{start}");
            inside += u32::from(kept);
            assert!(tried < 100_000);
        }
    }
}
