//! The exact solver for linear model predictive control against Clarabel, and what a program with hard deadlines relies
//! on.
#![cfg(feature = "nalgebra")]

mod common;
#[path = "common/plans.rs"]
mod plans;

use core::task::Poll;

use common::Rng;

use plans::{Answers, Known};
use skeg::{
    Anytime, Controller, Elapsed,
    design::Sampled,
    nalgebra::{Matrix2, Matrix4, SMatrix, Vector2, Vector4},
    optimize::{
        Status,
        exact::ExactMpc,
        linear::{LinearMpc, LinearTask},
        sets::Range,
    },
    real::Real,
};

/// The first reading, in any precision.
fn start<T: Real>() -> Elapsed<T> {
    Elapsed::seconds(T::zero())
}

fn check<const N: usize, const M: usize, const H: usize, const V: usize, const C: usize>(
    answers: &Answers,
    name: &str,
    status: Status,
) {
    let known = Known::<N, M, H, C>::new(answers, name);
    let mut control = ExactMpc::<f64, N, M, H, V, C>::new(known.task, 0.1).unwrap();
    if let Some(price) = known.price {
        control = control.with_price(price);
    }
    control.set_drift(known.drift);
    control.set_path(known.targets, known.usual);

    let mut exact = control.with_tolerance(1e-10);
    let decision = exact.step(&known.start, start()).unwrap();
    let off = (exact.inputs() - known.inputs).amax();
    println!("{name}: off by {off:.1e} after {} turns", decision.passes);
    assert_eq!(decision.status, status, "{name}: {decision:?}");
    assert!(off < 1e-7, "{name}: {off}");
    let states = SMatrix::from_columns(&exact.states(&known.start));
    assert!((states - known.states).amax() < 1e-7, "{name}");
    assert_eq!(decision.input, exact.inputs().column(0));

    let mut rough = control.cast::<f32>();
    let decision = rough.step(&known.start.cast(), start()).unwrap();
    let off = (rough.inputs().cast::<f64>() - known.inputs).amax();
    println!("    in f32, by {off:.1e} after {} turns", decision.passes);
    assert_eq!(decision.status, status, "{name}: {decision:?}");
    assert!(off < 2e-3, "{name}: {off}");
}

#[test]
fn plans_are_those_of_clarabel() {
    let answers = Answers::linear();
    for name in ["cart0", "cart1", "cart2"] {
        check::<2, 1, 20, 20, 0>(&answers, name, Status::Solved);
    }
    for name in ["rail0", "rail1"] {
        check::<2, 1, 20, 40, 1>(&answers, name, Status::Solved);
    }
    for name in ["broken", "cheap"] {
        check::<2, 1, 20, 40, 1>(&answers, name, Status::Stuck);
    }
    for i in 0..4 {
        check::<4, 2, 15, 30, 0>(&answers, &format!("random{i}"), Status::Solved);
        check::<4, 2, 15, 60, 2>(&answers, &format!("walls{i}"), Status::Solved);
    }
}

/// A random system that grows a bit by itself, with limits on the inputs and on the first two states.
fn shaky(rng: &mut Rng) -> LinearTask<f64, 4, 2, 2> {
    let transition = SMatrix::from_fn(|i, j| if i == j { 1.02 } else { 0.05 * rng.normal() });
    let input = SMatrix::from_fn(|_, _| 0.12 * rng.normal());
    let model = Sampled { transition, input };
    LinearTask::new(
        model,
        Matrix4::identity(),
        Matrix2::identity() * 0.1,
        Range::within(1.0),
    )
    .unwrap()
    .with_outputs(SMatrix::identity(), Range::within(0.4))
}

/// While something runs, each plan starts from the last one. That must not change any answer, only save work.
#[test]
fn a_warm_start_changes_nothing_but_the_work() {
    let mut rng = Rng(3);
    let (mut warm_turns, mut cold_turns, mut limited) = (0, 0, 0);
    for round in 0..30 {
        let task = shaky(&mut rng);
        let design = ExactMpc::<f64, 4, 2, 15, 60, 2>::new(task, 0.1).unwrap();
        let mut warm = design
            .with_tolerance(1e-9)
            .with_price(1e3)
            .with_rounds(1000);
        let blank = warm.state();
        // The other solver goes a very different way, and has to end at the same plan.
        let other = LinearMpc::<f64, 4, 2, 15, 2>::new(task, 0.1).unwrap();
        let other = other
            .with_tolerance(1e-10)
            .with_rounds(200_000)
            .with_price(1e3);
        let mut x = Vector4::zeros();
        for k in 0..40 {
            let mut cold = warm;
            cold.restore(blank);
            let time = Elapsed::seconds(0.1);
            let (a, b) = (warm.step(&x, time).unwrap(), cold.step(&x, time).unwrap());
            assert_ne!(a.status, Status::OutOfTime, "{round} {k}");
            assert_eq!(a.status, b.status, "{round} {k}");
            let gap = (warm.inputs() - cold.inputs()).amax();
            assert!(gap < 1e-6, "{round} {k}: {gap}");
            if k % 10 == 0 {
                let mut other = other;
                let c = other.step(&x, start()).unwrap();
                let gap = (warm.inputs() - other.inputs()).amax();
                assert!(
                    gap < 1e-5 && a.status == c.status,
                    "{round} {k}: {gap} {c:?}"
                );
            }
            warm_turns += a.passes;
            cold_turns += b.passes;
            limited += u32::from(warm.inputs().amax() > 0.999);
            let gust = if k % 10 == 9 { 0.15 } else { 0.005 };
            x = task.model.transition * x + task.model.input * a.input;
            x += Vector4::from_fn(|_, _| gust * rng.normal());
            if x.amax() > 3.0 {
                break; // This one cannot be held.
            }
        }
    }
    println!("{warm_turns} turns, {cold_turns} from nothing, {limited} plans at a limit");
    assert!(limited > 100 && 3 * warm_turns < 2 * cold_turns);
}

/// Two carts, with the speeds first and then the positions. Neither may push harder than 1 or go faster than 0.4.
fn carts() -> LinearTask<f64, 4, 2, 2> {
    let transition = Matrix4::new(
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.1, 0.0, 1.0, 0.0, //
        0.0, 0.1, 0.0, 1.0,
    );
    let mut input = SMatrix::<f64, 4, 2>::identity() * 0.1;
    (input[(2, 0)], input[(3, 1)]) = (0.005, 0.005);
    let model = Sampled { transition, input };
    let (error, effort) = (Matrix4::identity(), Matrix2::identity() * 0.1);
    LinearTask::new(model, error, effort, Range::within(1.0))
        .unwrap()
        .with_outputs(SMatrix::identity(), Range::within(0.4))
}

/// The farther the target, the more it is worth to break a limit. The usual price grows along, so the carts still keep to their
/// speed limit. The same if the end of the plan costs nothing.
#[test]
fn the_usual_price_is_high_enough() {
    let usual = carts();
    let endless = LinearTask {
        last: Matrix4::zeros(),
        ..usual
    };
    for (what, task) in [("usual", usual), ("no last cost", endless)] {
        let design = ExactMpc::<f64, 4, 2, 15, 60, 2>::new(task, 0.1).unwrap();
        for far in [1.0, 30.0, 300.0, 3000.0] {
            let mut control = design.cast::<f32>();
            control.set_target(Vector4::new(0.0, 0.0, far, 0.0), Vector2::zeros());
            let (mut x, mut fastest) = (Vector4::<f64>::zeros(), 0.0_f64);
            for _ in 0..60 {
                let decision = control.step(&x.cast(), Elapsed::seconds(0.1)).unwrap();
                x = task.model.transition * x + task.model.input * decision.input.cast();
                fastest = fastest.max(x[0]);
            }
            // It does go there, but not faster than allowed.
            assert!(fastest > 0.35 && fastest < 0.41, "{what}, {far}: {fastest}");
        }
    }
}

/// The usual price changes with the state, also from one plan to the next. A plan that starts from the last one still ends at the
/// same place as one that starts from nothing, even after a reading that makes no sense.
#[test]
fn a_price_that_changes_does_not_matter_for_the_next_plan() {
    let mut rng = Rng(9);
    let mut stuck = 0;
    for round in 0..20 {
        let task = shaky(&mut rng);
        let design = ExactMpc::<f64, 4, 2, 15, 60, 2>::new(task, 0.1).unwrap();
        let mut warm = design.with_tolerance(1e-9).with_rounds(5000);
        let blank = warm.state();
        let mut x = Vector4::zeros();
        for k in 0..30 {
            let size = [0.3, 3.0, 6.0, 1000.0, 20.0, 0.1][(k + round) % 6];
            let reading = x + Vector4::from_fn(|_, _| size * rng.normal());
            let mut cold = warm;
            cold.restore(blank);
            let time = Elapsed::seconds(0.1);
            let a = warm.step(&reading, time).unwrap();
            let b = cold.step(&reading, time).unwrap();
            assert!(a.status != Status::OutOfTime, "{round} {k}: {a:?}");
            assert_eq!(a.status, b.status, "{round} {k}");
            let gap = (warm.inputs() - cold.inputs()).amax();
            assert!(gap < 1e-5, "{round} {k}: {gap}");
            stuck += u32::from(a.status == Status::Stuck);
            x = Vector4::from_fn(|_, _| 0.1 * rng.normal());
        }
    }
    assert!(stuck > 100, "{stuck}");
}

/// The last plan, moved on by the time that has passed, is nearly the next one.
#[test]
fn a_plan_that_goes_on_takes_few_turns() {
    let task = carts();
    let control = ExactMpc::<f64, 4, 2, 15, 60, 2>::new(task, 0.1).unwrap();
    let turns = |seconds: f64| {
        let (mut control, mut x) = (control, Vector4::new(0.0, 0.0, -1.5, 1.0));
        let mut sum = 0;
        for k in 0..80 {
            let time = Elapsed::seconds(if k == 0 { 0.0 } else { seconds });
            let decision = control.step(&x, time).unwrap();
            assert_ne!(decision.status, Status::OutOfTime);
            // The first one has nothing to start from.
            sum += if k == 0 { 0 } else { decision.passes };
            x = task.model.transition * x + task.model.input * decision.input;
        }
        assert!(x.norm() < 0.05, "{x}");
        sum
    };
    let (moving, still, late) = (turns(0.1), turns(0.0), turns(0.2));
    println!("{moving} turns; {still} if time seems to stand still, {late} if it seems to run");
    assert!(moving < still && moving < late);
}

/// A program can rely on each portion being one turn, and on an allowed input whenever time is up.
#[test]
fn work_is_limited_and_can_be_cut_short() {
    let mut rng = Rng(5);
    let task = shaky(&mut rng);
    let design = ExactMpc::<f64, 4, 2, 15, 60, 2>::new(task, 0.1).unwrap();
    let control = design.cast::<f32>();
    let mut late = 0;
    for most in [0, 1, 2, 7, 30] {
        let mut hasty = control.with_rounds(most);
        for _ in 0..50 {
            // Jumps around, so that no plan ever fits, and mostly to where nobody can keep the limits.
            let state = Vector4::from_fn(|_, _| rng.normal() as f32);
            assert!(hasty.begin(&state, Elapsed::seconds(0.1)));
            let mut portions = 1;
            let decision = loop {
                match hasty.advance() {
                    Poll::Pending => portions += 1,
                    Poll::Ready(decision) => break decision.unwrap(),
                }
            };
            assert!(portions <= most + 1);
            assert_eq!(decision.passes, portions);
            assert!(hasty.inputs().amax() <= 1.0 && decision.excess >= 0.0);
            assert_eq!(decision.input, hasty.inputs().column(0));
            // What it says about the outputs is what its plan does.
            let states = hasty.states(&state);
            let real = states
                .iter()
                .fold(0.0_f32, |most, x| most.max(x[0].abs()).max(x[1].abs()));
            let gap = (real - 0.4).max(0.0) - decision.excess;
            assert!(gap.abs() < 2e-3 * (1.0 + real), "{gap} {decision:?}");
            late += u32::from(decision.status == Status::OutOfTime);
        }
    }
    assert!(late > 100, "{late}");

    let mut cut = control;
    assert!(cut.begin(&Vector4::repeat(0.3), start()));
    cut.wrap_up();
    let Poll::Ready(Some(decision)) = cut.advance() else {
        panic!("it should end at once")
    };
    assert_eq!(decision.status, Status::OutOfTime);
}

#[test]
fn nonsense_is_not_remembered() {
    let task = shaky(&mut Rng(5));
    let design = ExactMpc::<f64, 4, 2, 15, 60, 2>::new(task, 0.1).unwrap();
    let mut control = design.cast::<f32>();
    let dt = Elapsed::seconds(0.1);
    assert!(control.advance() == Poll::Ready(None));
    control.step(&Vector4::repeat(0.3), start()).unwrap();
    let before = control.state();
    for bad in [f32::NAN, f32::INFINITY, f32::MAX] {
        assert_eq!(control.step(&Vector4::repeat(bad), dt), None, "{bad}");
        assert_eq!(control.state(), before);
    }
    for time in [f32::NAN, -1.0] {
        let time = Elapsed::seconds(time);
        assert_eq!(control.step(&Vector4::zeros(), time), None);
        assert_eq!(control.state(), before);
    }
    // And what it remembers is all that counts.
    let mut other = control;
    let next = Vector4::repeat(0.2);
    let first = control.step(&next, dt);
    other.step(&Vector4::repeat(2.0), dt).unwrap();
    other.restore(before);
    assert_eq!(other.step(&next, dt), first);

    // The time of a plan that was never finished counts as well.
    let mut twice = other;
    let mut once = other;
    assert!(twice.begin(&Vector4::repeat(1.0), Elapsed::seconds(0.1)));
    assert!(twice.advance().is_pending());
    assert_eq!(
        twice.step(&next, Elapsed::seconds(0.2)),
        once.step(&next, Elapsed::seconds(0.3))
    );
}

#[test]
fn a_cost_that_is_not_valid_is_an_error() {
    let mut task = shaky(&mut Rng(5));
    task.effort = -Matrix2::identity();
    assert!(ExactMpc::<f64, 4, 2, 15, 60, 2>::new(task, 0.1).is_err());
}

/// If nobody can keep the limits, there still is a best plan without a price of your own, and it says so.
#[test]
fn impossible_limits_are_broken_as_little_as_possible() {
    let task = shaky(&mut Rng(5));
    let control = ExactMpc::<f64, 4, 2, 15, 60, 2>::new(task, 0.1).unwrap();
    let control = control.with_rounds(1000);
    for state in [Vector4::repeat(1.5), Vector4::new(-2.0, 1.0, 0.5, 0.0)] {
        let mut exact = control;
        let decision = exact.step(&state, start()).unwrap();
        assert_eq!(decision.status, Status::Stuck);
        let mut single = control.cast::<f32>();
        let rough = single.step(&state.cast(), start()).unwrap();
        assert_eq!(rough.status, Status::Stuck);
        assert!((rough.input.cast::<f64>() - decision.input).amax() < 1e-2);
        assert!((f64::from(rough.excess) - decision.excess).abs() < 1e-2);
        // Any other plan breaks them more, all in all.
        let sum = |inputs: &SMatrix<f64, 2, 15>| -> f64 {
            let mut x = state;
            let mut sum = 0.0;
            for u in inputs.column_iter() {
                x = task.model.transition * x + task.model.input * u;
                sum += (x[0].abs() - 0.4).max(0.0) + (x[1].abs() - 0.4).max(0.0);
            }
            sum
        };
        let best = sum(&exact.inputs());
        let mut rng = Rng(9);
        for _ in 0..200 {
            let near = SMatrix::from_fn(|_, _| 0.05 * rng.normal()) + exact.inputs();
            assert!(sum(&near.map(|u| u.clamp(-1.0, 1.0))) > best - 1e-3);
        }
    }
}
