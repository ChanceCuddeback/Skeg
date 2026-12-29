//! Linear model predictive control against Clarabel, and what a program with hard deadlines relies on.
#![cfg(feature = "nalgebra")]

mod common;
#[path = "common/plans.rs"]
mod plans;

use core::task::Poll;

use common::Rng;
use plans::{Answers, Known};
use skeg::{
    Anytime, Controller, Elapsed,
    design::{Sampled, lqr, sample},
    nalgebra::{Matrix1, Matrix2, RowVector2, SMatrix, SVector, Vector1, Vector2},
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

/// Everything about one plan: the controller for it, and the answer.
struct Case<const N: usize, const M: usize, const H: usize, const C: usize> {
    control: LinearMpc<f64, N, M, H, C>,
    known: Known<N, M, H, C>,
}

impl<const N: usize, const M: usize, const H: usize, const C: usize> Case<N, M, H, C> {
    fn new(answers: &Answers, name: &str) -> Self {
        let known = Known::new(answers, name);
        let mut control = LinearMpc::new(known.task, 0.1).unwrap();
        if let Some(price) = known.price {
            control = control.with_price(price);
        }
        control.set_drift(known.drift);
        control.set_path(known.targets, known.usual);
        Self { control, known }
    }

    fn check(&self, name: &str, status: Status) {
        let known = &self.known;
        // To the last digits. The method stops when nothing changes by more than the tolerance, and is
        // then off by perhaps 100 times that.
        let mut exact = self.control.with_tolerance(1e-10).with_rounds(100_000);
        let decision = exact.step(&known.start, start()).unwrap();
        let off = (exact.inputs() - known.inputs).amax();
        let states = SMatrix::from_columns(&exact.states(&known.start));
        let off_states = (states - known.states).amax();
        println!(
            "{name}: off by {off:.1e}, {off_states:.1e} after {} passes",
            decision.passes
        );
        assert_eq!(decision.status, status, "{name}");
        assert!(off < 1e-7 && off_states < 1e-7, "{name}");
        assert_eq!(decision.input, exact.inputs().column(0));
        if status == Status::Solved {
            let cost = known.cost(exact.inputs());
            assert!((cost / known.cost - 1.0).abs() < 1e-7, "{name}: {cost}");
            assert!(decision.excess < 1e-8, "{name}: {}", decision.excess);
        }

        // In single precision, about 4 digits are left.
        let rough = self.control.cast::<f32>().with_rounds(5000);
        let mut fine = rough.with_tolerance(1e-5);
        let decision = fine.step(&known.start.cast(), start()).unwrap();
        let off = (fine.inputs().cast::<f64>() - known.inputs).amax();
        println!("    in f32, by {off:.1e} after {} passes", decision.passes);
        assert_eq!(decision.status, status, "{name}: {decision:?}");
        assert!(off < 2e-3, "{name}: {off}");

        // With an ordinary tolerance, the plan is not the best one, but nearly as good.
        let mut usual = rough;
        let decision = usual.step(&known.start.cast(), start()).unwrap();
        assert_eq!(decision.status, status, "{name}: {decision:?}");
        let off = (usual.inputs().cast::<f64>() - known.inputs).amax();
        let more = known.cost(&usual.inputs().cast()) / known.cost - 1.0;
        println!(
            "    as usual, by {off:.1e} after {} passes, costs {more:.1e} more, excess {:.1e}",
            decision.passes, decision.excess
        );
        if status == Status::Solved {
            assert!(
                more.abs() < 0.01 && decision.excess < 0.01,
                "{name}: {more}"
            );
        }
    }
}

#[test]
fn plans_are_those_of_clarabel() {
    let answers = Answers::linear();
    for name in ["cart0", "cart1", "cart2"] {
        Case::<2, 1, 20, 0>::new(&answers, name).check(name, Status::Solved);
    }
    for name in ["rail0", "rail1"] {
        Case::<2, 1, 20, 1>::new(&answers, name).check(name, Status::Solved);
    }
    for name in ["broken", "cheap"] {
        Case::<2, 1, 20, 1>::new(&answers, name).check(name, Status::Stuck);
    }
    for i in 0..4 {
        let name = format!("random{i}");
        Case::<4, 2, 15, 0>::new(&answers, &name).check(&name, Status::Solved);
        let name = format!("walls{i}");
        Case::<4, 2, 15, 2>::new(&answers, &name).check(&name, Status::Solved);
    }
}

/// The cost of the end is the solution of the Riccati equation, which `SciPy` computed.
#[test]
fn the_end_costs_what_an_lqr_would_pay() {
    let answers = Answers::linear();
    for name in ["cart0", "cart1", "cart2"] {
        let task = *Case::<2, 1, 20, 0>::new(&answers, name).control.task();
        let ours = LinearTask::new(task.model, task.error, task.effort, task.inputs).unwrap();
        let off = (ours.last - task.last).amax() / task.last.amax();
        assert!(off < 1e-10, "{name}: {off}");
    }
}

/// A cart on a rail, driven by its acceleration.
fn cart(dt: f64) -> Sampled<f64, 2, 1> {
    sample(
        &Matrix2::new(0.0, 1.0, 0.0, 0.0),
        &Vector2::new(0.0, 1.0),
        dt,
    )
}

const ERROR: Matrix2<f64> = Matrix2::new(1.0, 0.0, 0.0, 0.1);

fn cart_task(limit: f64) -> LinearTask<f64, 2, 1> {
    LinearTask::new(cart(0.1), ERROR, Matrix1::new(0.1), Range::within(limit)).unwrap()
}

#[test]
fn without_a_limit_in_the_way_it_is_an_lqr() {
    fn check<T: Real>(tolerance: f64) {
        let gain = lqr(&cart(0.1), &ERROR, &Matrix1::new(0.1)).unwrap();
        // Any length gives the same, because the end costs what comes after it.
        let small = LinearMpc::<f64, 2, 1, 5>::new(cart_task(1e3), 0.1).unwrap();
        let mut small = small
            .with_rounds(10_000)
            .with_tolerance(tolerance)
            .cast::<T>();
        let x = Vector2::new(0.7, -0.4);
        let decision = small.step(&x.map(skeg::real::real), start()).unwrap();
        assert_eq!(decision.status, Status::Solved);
        let off = decision.input[0].to_f64().unwrap() + (gain * x)[0];
        assert!(off.abs() < 100.0 * tolerance, "{off}");
    }
    check::<f64>(1e-10);
    check::<f32>(1e-5);
}

/// A program can rely on each portion being one round, and on an allowed input whenever time is up.
#[test]
fn work_is_limited_and_can_be_cut_short() {
    let task = cart_task(1.0).with_outputs(RowVector2::new(0.0, 1.0), Range::within(0.5));
    let control = LinearMpc::<f64, 2, 1, 20, 1>::new(task, 0.1)
        .unwrap()
        .cast::<f32>();
    let mut rng = Rng(5);
    for most in [0, 1, 2, 7, 30] {
        let mut hasty = control.with_rounds(most);
        for _ in 0..50 {
            // Jumps around, so that no plan ever fits. Many of these cannot keep the speed limit.
            let state = Vector2::new(rng.normal() * 5.0, rng.normal() * 2.0).cast();
            assert!(hasty.begin(&state, Elapsed::seconds(0.1)));
            let mut portions = 1;
            let decision = loop {
                match hasty.advance() {
                    Poll::Pending => portions += 1,
                    Poll::Ready(decision) => break decision.unwrap(),
                }
            };
            assert!(portions <= most + 1);
            assert_eq!(decision.passes, 2 * (portions - 1) + 1);
            assert!(hasty.inputs().amax() <= 1.0 && decision.excess >= 0.0);
        }
    }
    // More time gives a better plan.
    let state = Vector2::new(-0.6, 0.3);
    let slow = control.with_rounds(5000).with_tolerance(1e-5);
    let best = { slow }.step(&state, start()).unwrap().input[0];
    let off = |portions: u32| {
        let mut cut = slow;
        assert!(cut.begin(&state, start()));
        for _ in 0..portions {
            assert!(cut.advance().is_pending());
        }
        cut.wrap_up();
        let Poll::Ready(Some(decision)) = cut.advance() else {
            panic!("it should end at once")
        };
        assert_eq!(decision.status, Status::OutOfTime);
        assert_eq!(decision.passes, 2 * portions + 1);
        (decision.input[0] - best).abs()
    };
    let offs = [off(0), off(5), off(20)];
    assert!(offs[0] > offs[1] && offs[1] > offs[2], "{offs:?}");
}

#[test]
fn nonsense_is_not_remembered() {
    let mut control = LinearMpc::<f64, 2, 1, 20>::new(cart_task(1.0), 0.1)
        .unwrap()
        .cast::<f32>();
    let dt = Elapsed::seconds(0.1);
    assert!(control.advance() == Poll::Ready(None));
    control.step(&Vector2::new(-2.0, 0.0), start()).unwrap();
    let before = control.state();
    for bad in [f32::NAN, f32::INFINITY, f32::MAX] {
        assert_eq!(control.step(&Vector2::new(0.0, bad), dt), None, "{bad}");
        assert_eq!(control.state(), before);
    }
    for time in [f32::NAN, -1.0] {
        let time = Elapsed::seconds(time);
        assert_eq!(control.step(&Vector2::zeros(), time), None);
        assert_eq!(control.state(), before);
    }
    // And what it remembers is all that counts.
    let mut other = control;
    let next = Vector2::new(-1.9, 0.1);
    let first = control.step(&next, dt);
    other.step(&Vector2::new(5.0, 5.0), dt).unwrap();
    other.restore(before);
    assert_eq!(other.step(&next, dt), first);
}

#[test]
fn a_cost_that_is_not_valid_is_an_error() {
    let task = LinearTask {
        effort: Matrix1::new(-10.0),
        ..cart_task(1.0)
    };
    assert!(LinearMpc::<f64, 2, 1, 5>::new(task, 0.1).is_err());
    let good = LinearMpc::<f64, 2, 1, 5>::new(cart_task(1.0), 0.1).unwrap();
    assert!(
        good.with_weights(Vector1::new(0.0), SVector::zeros())
            .is_err()
    );
    assert!(
        good.with_weights(Vector1::new(3.0), SVector::zeros())
            .is_ok()
    );
}

/// The last plan, moved on by the time that has passed, is nearly the next one.
#[test]
fn a_plan_that_goes_on_takes_few_rounds() {
    let model = cart(0.1);
    let control = LinearMpc::<f64, 2, 1, 20>::new(cart_task(1.0), 0.1).unwrap();
    let passes = |seconds: f64, forget: bool| {
        let (mut control, mut x) = (control, Vector2::new(-2.0, 0.0));
        let blank = control.state();
        let mut time = start();
        let mut sum = 0;
        for _ in 0..30 {
            let decision = control.step(&x, time).unwrap();
            assert_eq!(decision.status, Status::Solved);
            sum += decision.passes;
            x = model.transition * x + model.input * decision.input;
            time = Elapsed::seconds(seconds);
            if forget {
                control.restore(blank);
            }
        }
        assert!(x.norm() < 0.15, "{x}");
        sum
    };
    let (moving, still, cold) = (passes(0.1, false), passes(0.0, false), passes(0.1, true));
    println!("{moving} passes; {still} if time seems to stand still; {cold} from zeros");
    assert!(moving < still && still < cold);

    // A plan that was never finished counts neither, but its time does.
    let mut once = control;
    once.step(&Vector2::new(-2.0, 0.0), start()).unwrap();
    let mut twice = once;
    let x = Vector2::new(-1.9, 0.2);
    assert!(twice.begin(&Vector2::new(9.0, 9.0), Elapsed::seconds(0.2)));
    assert!(twice.advance().is_pending());
    assert_eq!(
        twice.step(&x, Elapsed::seconds(0.2)),
        once.step(&x, Elapsed::seconds(0.4))
    );
}

/// A slope pulls at the cart. If the controller knows how much, no error remains.
#[test]
fn a_known_push_leaves_no_error() {
    let model = cart(0.1);
    let pull = Vector2::new(-0.0015, -0.03);
    let settle = |known: bool| {
        let control = LinearMpc::<f64, 2, 1, 20>::new(cart_task(1.0), 0.1).unwrap();
        let mut control = control.cast::<f32>().with_tolerance(1e-5);
        if known {
            control.set_drift(pull.cast());
            control.set_target(Vector2::new(1.0, 0.0), Vector1::new(0.3));
        } else {
            control.set_target(Vector2::new(1.0, 0.0), Vector1::zeros());
        }
        let mut x = Vector2::zeros();
        for _ in 0..200 {
            let u = control
                .step(&x.cast(), Elapsed::seconds(0.1))
                .unwrap()
                .input;
            x = model.transition * x + model.input * u.cast() + pull;
        }
        (x[0] - 1.0).abs()
    };
    assert!(settle(true) < 1e-4, "{}", settle(true));
    assert!(settle(false) > 0.05, "{}", settle(false));
}

/// A gust makes the cart faster than allowed. That is over as soon as the cart has braked, whether it has a price of its own
/// or the usual one.
#[test]
fn a_gust_that_breaks_a_limit() {
    let model = cart(0.1);
    let task = cart_task(1.0).with_outputs(RowVector2::new(0.0, 1.0), Range::within(0.5));
    let usual = LinearMpc::<f64, 2, 1, 20, 1>::new(task, 0.1).unwrap();
    // How many plans were stuck, how many were not solved, and the last such step.
    let run = |control: LinearMpc<f64, 2, 1, 20, 1>| {
        let mut control = control.cast::<f32>();
        let mut x = Vector2::new(-3.0, 0.0);
        let (mut stuck, mut unsolved, mut last) = (0, 0, 0);
        for k in 0..100 {
            if k == 20 {
                x[1] += 0.8;
            }
            let decision = control.step(&x.cast(), Elapsed::seconds(0.1)).unwrap();
            assert!(decision.input.amax() <= 1.0);
            stuck += u32::from(decision.status == Status::Stuck);
            if decision.status != Status::Solved {
                assert!(decision.excess > 0.0);
                // As hard as it can.
                assert!(decision.input[0] < -0.99, "{decision:?}");
                (unsolved, last) = (unsolved + 1, k);
            }
            x = model.transition * x + model.input * decision.input.cast();
        }
        assert!(x.norm() < 0.01, "{x}");
        (stuck, unsolved, last)
    };
    let (stuck, unsolved, last) = run(usual.with_price(100.0));
    assert!(stuck >= 6 && last < 30, "{stuck} {unsolved} {last}");
    // The usual price is higher, so it can take more rounds than there are to see that a limit cannot be kept.
    let (stuck, unsolved, last) = run(usual);
    assert!(
        stuck > 0 && unsolved < 10 && last < 30,
        "{stuck} {unsolved} {last}"
    );
    let (stuck, ..) = run(usual.with_price(f64::INFINITY));
    assert_eq!(stuck, 0, "it got better. Update the docs");
}

/// The farther the target, the more it is worth to break a limit. The usual price grows along, so the cart still keeps to its
/// speed limit.
#[test]
fn a_target_far_away_is_no_reason_to_speed() {
    let model = cart(0.1);
    let task = cart_task(1.0).with_outputs(RowVector2::new(0.0, 1.0), Range::within(0.5));
    let usual = LinearMpc::<f64, 2, 1, 20, 1>::new(task, 0.1).unwrap();
    let fastest = |mut control: LinearMpc<f32, 2, 1, 20, 1>, far: f32| {
        let (mut x, mut fastest) = (Vector2::<f64>::zeros(), 0.0_f64);
        control.set_target(Vector2::new(far, 0.0), Vector1::zeros());
        for _ in 0..100 {
            let decision = control.step(&x.cast(), Elapsed::seconds(0.1)).unwrap();
            assert!(decision.status != Status::Stuck, "{far}: {decision:?}");
            x = model.transition * x + model.input * decision.input.cast();
            fastest = fastest.max(x[1]);
        }
        fastest
    };
    for far in [3.0, 30.0, 300.0, 3000.0] {
        let speed = fastest(usual.cast(), far);
        assert!(speed < 0.51, "{far}: {speed}");
    }
}

/// If the limits can be kept, the plan with the usual price is the one that keeps them, whatever the units of the outputs are
/// and however little the errors cost.
#[test]
fn the_usual_price_is_high_enough() {
    let mut rng = Rng(3);
    let mut counted = 0;
    for case in 0..600 {
        let model = Sampled {
            transition: Matrix2::new(1.0, 0.1 * rng.normal(), 0.1 * rng.normal(), 1.0),
            input: Matrix2::from_fn(|_, _| 0.1 * rng.normal()),
        };
        let effort = Matrix2::identity() * [0.01, 1.0, 100.0][case % 3];
        let Ok(mut task) = LinearTask::new(model, Matrix2::identity(), effort, Range::within(1.0))
        else {
            continue;
        };
        // The end may cost nothing, and errors next to nothing.
        if case % 2 == 0 {
            (task.last, task.error) = (Matrix2::zeros(), task.error * 1e-5);
        }
        let unit = [1e-3, 1.0, 1e3][case / 6 % 3];
        let along = RowVector2::new(rng.normal(), rng.normal());
        let task = task.with_outputs(along * unit, Range::within(0.3 * unit));
        // It keeps the limit now, but may be far away to its sides.
        let far = 10.0_f64.powf(rng.normal());
        let state = Vector2::new(-along[1], along[0]).normalize() * far;
        let usual = LinearMpc::<f64, 2, 2, 15, 1>::new(task, 0.1).unwrap();
        let tolerance = 1e-7 * unit.min(1.0);
        let usual = usual.with_tolerance(tolerance).with_rounds(20_000);
        let mut strict = usual.with_price(f64::INFINITY);
        let is_possible = strict.step(&state, start()).unwrap().status == Status::Solved;
        let mut free = usual.with_price(0.0);
        free.step(&state, start()).unwrap();
        if !is_possible || (free.inputs() - strict.inputs()).amax() < 1e-3 {
            continue;
        }
        counted += 1;
        let mut usual = usual;
        let decision = usual.step(&state, start()).unwrap();
        let off = (usual.inputs() - strict.inputs()).amax();
        assert!(
            decision.status == Status::Solved && off < 1e-3,
            "{case}: {off} {decision:?}"
        );
    }
    println!("{counted} plans that a limit changes");
    assert!(counted > 100, "{counted}");
}

/// The gains come from sums of squares, so a design in `f32` is as good as one in `f64`, also with short
/// steps and long chains, where other ways to compute them lose all digits.
#[test]
fn gains_survive_single_precision() {
    fn check<const N: usize>(dt: f64) {
        // A chain of integrators.
        let rates = SMatrix::<f64, N, N>::from_fn(|i, j| f64::from(u8::from(j == i + 1)));
        let motor = SVector::<f64, N>::from_fn(|i, _| f64::from(u8::from(i + 1 == N)));
        let (error, effort) = (SMatrix::identity() * dt, Matrix1::new(0.1 * dt));
        let model = sample(&rates, &motor, dt);
        let task = LinearTask::new(model, error, effort, Range::within(1.0)).unwrap();
        let design = LinearMpc::<f64, N, 1, 50>::new(task, dt).unwrap();
        let exact = design.cast::<f32>();
        let rough = LinearMpc::<f32, N, 1, 50>::new(*exact.task(), dt as f32).unwrap();
        // After the same number of rounds, any difference is one of the gains.
        let first = |control: &LinearMpc<f32, N, 1, 50>| {
            let state = SVector::repeat(1e-3);
            let mut control = control.with_rounds(3);
            control.step(&state, start()).unwrap().input[0]
        };
        let off = (first(&rough) / first(&exact) - 1.0).abs();
        println!("{N} integrators at {dt} s: off by {off:.1e}");
        assert!(off < 1e-5, "{N} {dt}: {off}");
    }
    check::<2>(0.1);
    check::<2>(0.001);
    check::<4>(0.1);
    check::<4>(0.001);
}

/// Compares each plan in `f32` with that of the exact solver in `f64`, for random systems in gusts that the exact one steers.
/// Returns how many plans there were, how many of them took long, how many were late, and how far off each input was.
fn compare<const N: usize, const M: usize, const H: usize, const V: usize, const C: usize>(
    seeds: std::ops::Range<u64>,
    range: f64,
    gust: f64,
) -> (u32, u32, u32, Vec<f64>) {
    const PRICE: f64 = 300.0;
    let (mut plans, mut long, mut late, mut offs) = (0, 0, 0, Vec::new());
    for seed in seeds {
        let mut rng = Rng(100 + seed);
        let grow = 1.02 - 0.04 * (seed % 3) as f64;
        let model = Sampled {
            transition: SMatrix::<f64, N, N>::from_fn(|i, j| {
                if i == j {
                    grow
                } else {
                    0.06 / (N as f64).sqrt() * rng.normal()
                }
            }),
            input: SMatrix::<f64, N, M>::from_fn(|_, _| 0.1 * rng.normal()),
        };
        let effort = SMatrix::identity() * [0.1, 1.0, 0.01][seed as usize / 3 % 3];
        let task = LinearTask::new(model, SMatrix::identity(), effort, Range::within(1.0));
        let Ok(task) = task else {
            continue;
        };
        let task = task.with_outputs(SMatrix::<f64, C, N>::identity(), Range::within(range));
        let design = LinearMpc::<f64, N, M, H, C>::new(task, 0.1).unwrap();
        let mut control = design.with_price(PRICE).cast::<f32>().with_rounds(1000);
        let mut exact = ExactMpc::<f64, N, M, H, V, C>::new(task, 0.1)
            .unwrap()
            .with_price(PRICE)
            .with_tolerance(1e-9)
            .with_rounds(5000);
        let mut x = SVector::<f64, N>::zeros();
        for k in 0..150 {
            let decision = control.step(&x.cast(), Elapsed::seconds(0.1)).unwrap();
            let best = exact.step(&x, Elapsed::seconds(0.1)).unwrap();
            assert_ne!(best.status, Status::OutOfTime);
            plans += 1;
            long += u32::from(decision.passes > 60);
            if decision.status == Status::OutOfTime {
                late += 1;
            } else {
                offs.push((decision.input.cast::<f64>() - best.input).amax());
            }
            let size = if k % 25 == 0 { gust } else { 0.003 };
            x = model.transition * x
                + model.input * best.input
                + SVector::from_fn(|_, _| size * rng.normal());
            if x.amax() > 100.0 {
                break;
            }
        }
    }
    (plans, long, late, offs)
}

/// Some limits cannot be kept, and some inputs are too weak. The plans have to be nearly the best ones nevertheless.
#[test]
fn hard_plans_are_nearly_the_best_ones_too() {
    let check = |(plans, long, late, offs): (u32, u32, u32, Vec<f64>)| {
        let worst = offs.iter().fold(0.0_f64, |a, b| a.max(*b));
        let far = offs.iter().filter(|off| **off > 0.05).count();
        println!(
            "{plans} plans, {long} of them long, {late} late, {far} far off, at most by {worst:.1e}"
        );
        assert!(long > 50, "they are too easy");
        assert!(
            late <= plans / 100 && far <= plans as usize / 500,
            "{late} {far}"
        );
    };
    check(compare::<4, 2, 15, 60, 2>(0..12, 0.2, 0.08));
    check(compare::<2, 1, 20, 20, 0>(0..60, 1.0, 0.15));
    check(compare::<2, 1, 20, 40, 1>(0..60, 0.2, 0.15));
    check(compare::<6, 2, 20, 80, 2>(0..9, 0.2, 0.08));
}

/// Systems that grow fast and have a weak input. Some of their limits are hopeless, and the weights for them get so large
/// that `f32` has no digits left for new gains. There has to be a plan nevertheless, with inputs that are allowed.
#[test]
fn hopeless_systems_still_get_a_plan() {
    let mut stuck = 0;
    for seed in 0..60 {
        let mut rng = Rng(500 + seed);
        let model = Sampled {
            transition: Matrix2::new(1.02, 0.05 * rng.normal(), 0.05 * rng.normal(), 1.02),
            input: Vector2::new(0.1 * rng.normal(), 0.1 * rng.normal()),
        };
        let effort = Matrix1::new(0.1);
        let task = LinearTask::new(model, Matrix2::identity(), effort, Range::within(1.0));
        let Ok(task) = task else {
            continue;
        };
        let task = task.with_outputs(RowVector2::new(1.0, 0.0), Range::within(0.2));
        let design = LinearMpc::<f64, 2, 1, 20, 1>::new(task, 0.1).unwrap();
        let mut control = design.with_price(300.0).cast::<f32>().with_rounds(300);
        let mut x = Vector2::zeros();
        for k in 0..40 {
            let decision = control.step(&x, Elapsed::seconds(0.1)).expect("a plan");
            assert!(decision.input[0].abs() <= 1.0);
            stuck += u32::from(decision.status != Status::Solved);
            let size = if k % 10 == 0 { 0.3 } else { 0.01 };
            x = model.transition.cast::<f32>() * x
                + model.input.cast::<f32>() * decision.input
                + Vector2::from_fn(|_, _| (size * rng.normal()) as f32);
        }
    }
    println!("{stuck} plans were stuck or late");
    assert!(stuck > 100, "they are not hopeless enough");
}

/// One reading that is far off, such as from a sensor with a glitch, asks for what no plan can do. With the usual
/// price or one of its own, a controller forgets that at once. Limits that count more than anything else take seconds.
#[test]
fn one_absurd_reading_does_no_lasting_harm() {
    let model = cart(0.1);
    let task = cart_task(2.0).with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
    let control = LinearMpc::<f64, 2, 1, 20, 1>::new(task, 0.1).unwrap();
    // How far the cart gets from the middle, how many plans were not solved, and where it ends.
    let run = |control: LinearMpc<f64, 2, 1, 20, 1>, absurd: Option<f64>| {
        let (mut control, mut x) = (control, Vector2::new(0.7, 0.6));
        let mut input = control.step(&x, start()).unwrap().input;
        let (mut furthest, mut unsolved) = (0.0_f64, 0);
        for n in 0..100 {
            x = model.transition * x + model.input * input;
            furthest = furthest.max(x[0].abs());
            let reading = match absurd {
                Some(far) if n == 0 => Vector2::new(far, 0.0),
                _ => x,
            };
            let decision = control.step(&reading, Elapsed::seconds(0.1)).unwrap();
            unsolved += u32::from(decision.status != Status::Solved);
            input = decision.input;
        }
        (furthest, unsolved, x)
    };
    let (usual, ..) = run(control, None);
    for control in [control, control.with_price(100.0)] {
        for far in [1e3, 1e6] {
            let (furthest, unsolved, end) = run(control, Some(far));
            println!(
                "{far}: {furthest} m instead of {usual} m, {unsolved} plans not solved, ends at {end}"
            );
            // The wall is at 1 m. The command for the absurd reading acts for one step, which costs a few cm.
            assert!(
                furthest < 1.0 && furthest < usual + 0.05,
                "{far}: {furthest}"
            );
            assert!(unsolved <= 3, "{far}: {unsolved}");
            assert!(end.norm() < 0.05, "{far}: {end}");
        }
    }
    let (furthest, unsolved, _) = run(control.with_price(f64::INFINITY), Some(1e3));
    assert!(
        furthest > 2.0 && unsolved > 30,
        "it got better: {furthest} {unsolved}. Update the docs"
    );
}
