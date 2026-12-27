//! Linear model predictive control against Clarabel, and what a program with hard deadlines relies on.
//! `py/underactuated/linear_reference.py` wrote down Clarabel's plans, and checked them with OSQP.
#![cfg(feature = "nalgebra")]

mod common;

use core::task::Poll;
use std::collections::HashMap;

use common::Rng;
use skeg::{
    Anytime, Controller, Elapsed,
    design::{Sampled, lqr, sample},
    nalgebra::{Matrix1, Matrix2, RowVector2, SMatrix, SVector, Vector1, Vector2},
    optimize::{
        Status,
        linear::{LinearMpc, LinearTask},
        sets::Range,
    },
    real::Real,
};

/// The answers from Python by name.
struct Answers(HashMap<&'static str, Vec<f64>>);

impl Answers {
    fn read() -> Self {
        let lines = include_str!("reference/linear.txt").lines();
        let values = lines
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let (name, values) = line.split_once(" = ").unwrap();
                let values = values.split(' ').map(|value| value.parse().unwrap());
                (name, values.collect())
            })
            .collect();
        Self(values)
    }

    /// They are written row by row. What is not there has no numbers, or an infinite one.
    fn get<const R: usize, const C: usize>(&self, case: &str, what: &str) -> SMatrix<f64, R, C> {
        self.0
            .get(format!("{case}.{what}").as_str())
            .map_or_else(SMatrix::zeros, |values| SMatrix::from_row_slice(values))
    }
}

/// The first reading, in any precision.
fn start<T: Real>() -> Elapsed<T> {
    Elapsed::seconds(T::zero())
}

/// Everything about one plan: the controller for it, and the answer.
struct Case<const N: usize, const M: usize, const H: usize, const C: usize> {
    control: LinearMpc<f64, N, M, H, C>,
    start: SVector<f64, N>,
    inputs: SMatrix<f64, M, H>,
    states: SMatrix<f64, N, H>,
    cost: f64,
}

impl<const N: usize, const M: usize, const H: usize, const C: usize> Case<N, M, H, C> {
    fn new(answers: &Answers, name: &str) -> Self {
        let task = LinearTask {
            model: Sampled {
                transition: answers.get(name, "a"),
                input: answers.get(name, "b"),
            },
            error: answers.get(name, "error"),
            effort: answers.get(name, "effort"),
            last: answers.get(name, "last"),
            inputs: Range::new(answers.get(name, "low"), answers.get(name, "high")),
            outputs: answers.get(name, "outputs"),
            limits: Range::new(answers.get(name, "least"), answers.get(name, "most")),
        };
        let mut control = LinearMpc::new(task, 0.1).unwrap();
        if let Some(price) = answers.0.get(format!("{name}.price").as_str()) {
            control = control.with_price(price[0]);
        }
        control.set_drift(answers.get(name, "drift"));
        control.set_path(answers.get(name, "targets"), answers.get(name, "usual"));
        Self {
            control,
            start: answers.get(name, "start"),
            inputs: answers.get(name, "inputs"),
            states: answers.get(name, "states"),
            cost: answers.get::<1, 1>(name, "cost")[0],
        }
    }

    /// What a plan costs, simulated in `f64`.
    fn cost(&self, answers: &Answers, name: &str, inputs: &SMatrix<f64, M, H>) -> f64 {
        let LinearTask {
            model,
            error,
            effort,
            last,
            ..
        } = self.control.task();
        let (targets, usual): (SMatrix<f64, N, H>, SMatrix<f64, M, H>) =
            (answers.get(name, "targets"), answers.get(name, "usual"));
        let (mut x, mut cost) = (self.start, 0.0);
        for k in 0..H {
            x = model.transition * x + model.input * inputs.column(k) + answers.get(name, "drift");
            let (dx, du) = (x - targets.column(k), inputs.column(k) - usual.column(k));
            let weight = if k + 1 == H { last } else { error };
            cost += dx.dot(&(weight * dx)) + du.dot(&(effort * du));
        }
        cost
    }

    fn check(&self, answers: &Answers, name: &str, status: Status) {
        // To the last digits. The method stops when nothing changes by more than the tolerance, and is
        // then off by perhaps 100 times that.
        let mut exact = self.control.with_tolerance(1e-10).with_rounds(100_000);
        let decision = exact.step(&self.start, start()).unwrap();
        let off = (exact.inputs() - self.inputs).amax();
        let states = SMatrix::from_columns(&exact.states(&self.start));
        let off_states = (states - self.states).amax();
        println!(
            "{name}: off by {off:.1e}, {off_states:.1e} after {} passes",
            decision.passes
        );
        assert_eq!(decision.status, status, "{name}");
        assert!(off < 1e-7 && off_states < 1e-7, "{name}");
        assert_eq!(decision.input, exact.inputs().column(0));
        if status == Status::Solved {
            let cost = self.cost(answers, name, exact.inputs());
            assert!((cost / self.cost - 1.0).abs() < 1e-7, "{name}: {cost}");
            assert!(decision.excess < 1e-8, "{name}: {}", decision.excess);
        }

        // In single precision, about 4 digits are left.
        let rough = self.control.cast::<f32>().with_rounds(5000);
        let mut fine = rough.with_tolerance(1e-5);
        let decision = fine.step(&self.start.cast(), start()).unwrap();
        let off = (fine.inputs().cast::<f64>() - self.inputs).amax();
        println!("    in f32, by {off:.1e} after {} passes", decision.passes);
        assert_eq!(decision.status, status, "{name}: {decision:?}");
        assert!(off < 2e-3, "{name}: {off}");

        // With an ordinary tolerance, the plan is not the best one, but nearly as good.
        let mut usual = rough;
        let decision = usual.step(&self.start.cast(), start()).unwrap();
        assert_eq!(decision.status, status, "{name}: {decision:?}");
        let off = (usual.inputs().cast::<f64>() - self.inputs).amax();
        let more = self.cost(answers, name, &usual.inputs().cast()) / self.cost - 1.0;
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
    let answers = Answers::read();
    for name in ["cart0", "cart1", "cart2"] {
        Case::<2, 1, 20, 0>::new(&answers, name).check(&answers, name, Status::Solved);
    }
    for name in ["rail0", "rail1"] {
        Case::<2, 1, 20, 1>::new(&answers, name).check(&answers, name, Status::Solved);
    }
    for name in ["broken", "cheap"] {
        Case::<2, 1, 20, 1>::new(&answers, name).check(&answers, name, Status::Stuck);
    }
    for i in 0..4 {
        let name = format!("random{i}");
        Case::<4, 2, 15, 0>::new(&answers, &name).check(&answers, &name, Status::Solved);
        let name = format!("walls{i}");
        Case::<4, 2, 15, 2>::new(&answers, &name).check(&answers, &name, Status::Solved);
    }
}

/// The cost of the end is the solution of the Riccati equation, which `SciPy` computed.
#[test]
fn the_end_costs_what_an_lqr_would_pay() {
    let answers = Answers::read();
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

/// A gust makes the cart faster than allowed. With a price, that is over as soon as the cart has braked.
/// Without one, the prices have grown meanwhile.
#[test]
fn a_gust_that_breaks_a_limit() {
    let model = cart(0.1);
    let task = cart_task(1.0).with_outputs(RowVector2::new(0.0, 1.0), Range::within(0.5));
    let control = LinearMpc::<f64, 2, 1, 20, 1>::new(task, 0.1).unwrap();
    let mut control = control.with_price(100.0).cast::<f32>();
    let mut x = Vector2::new(-3.0, 0.0);
    let (mut stuck, mut last_stuck) = (0, 0);
    for k in 0..100 {
        if k == 20 {
            x[1] += 0.8;
        }
        let decision = control.step(&x.cast(), Elapsed::seconds(0.1)).unwrap();
        assert!(decision.input.amax() <= 1.0);
        if decision.status == Status::Stuck {
            assert!(decision.excess > 0.0);
            // As hard as it can.
            assert!(decision.input[0] < -0.99, "{decision:?}");
            (stuck, last_stuck) = (stuck + 1, k);
        }
        x = model.transition * x + model.input * decision.input.cast();
    }
    assert!(stuck >= 6 && last_stuck < 30, "{stuck} {last_stuck}");
    assert!(x.norm() < 0.01, "{x}");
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
