//! Compares the iterative LQR with solvers that work in other ways, and checks what a program with hard
//! deadlines relies on.
//!
//! `py/underactuated/ilqr_reference.py` wrote down the answers: plans from IPOPT with the last digits from a
//! Newton method, their feedback from an LQR and from the optimality conditions, and a linear problem from
//! Drake.
#![cfg(feature = "nalgebra")]

#[path = "../examples/cart_pole/model.rs"]
mod cart;
mod common;

use core::{cell::Cell, f64::consts::PI, task::Poll};
use std::collections::HashMap;

use cart::{SwingUp, rates};
use common::Rng;
use skeg::{
    Anytime, Constant, Controller, Elapsed, Policy, design,
    feedback::StateFeedback,
    nalgebra::{
        Matrix1, Matrix2, Matrix3, Matrix3x2, SMatrix, SVector, Vector1, Vector2, Vector3, Vector4,
    },
    optimize::{
        Limit, Mpc, Number, Objective, Plan, Shooting, Status, Task,
        ilqr::Ilqr,
        sampling::{Combine, SamplingMpc},
        sets::{Ball, Choice, Everything, Range, Set},
    },
    real::{Real, real},
    sim::rk4,
};

/// The answers from Python by name.
struct Answers(HashMap<&'static str, Vec<f64>>);

impl Answers {
    fn new(text: &'static str) -> Self {
        let lines = text.lines().filter(|line| !line.starts_with('#'));
        Self(
            lines
                .map(|line| {
                    let (name, values) = line.split_once(" = ").unwrap();
                    let values = values.split(' ').map(|value| value.parse().unwrap());
                    (name, values.collect())
                })
                .collect(),
        )
    }

    fn get(&self, name: &str) -> &[f64] {
        &self.0[name]
    }

    /// Matrices are written row by row.
    fn matrix<const R: usize, const C: usize>(&self, name: &str) -> SMatrix<f64, R, C> {
        SMatrix::from_row_slice(self.get(name))
    }

    fn vector<const N: usize>(&self, name: &str) -> SVector<f64, N> {
        SVector::from_column_slice(self.get(name))
    }
}

fn answers() -> Answers {
    Answers::new(include_str!("reference/ilqr.txt"))
}

/// What limits the inputs of a problem in the file.
#[derive(Clone, Copy)]
enum Allowed {
    All,
    Box(f64),
    Ball(f64),
}

impl<S: Real, const M: usize> Set<S, M> for Allowed {
    fn project(&self, point: &mut SVector<S, M>) {
        match *self {
            Self::All => Everything.project(point),
            Self::Box(limit) => Range::within(real(limit)).project(point),
            Self::Ball(radius) => Ball {
                center: SVector::zeros(),
                radius: real(radius),
            }
            .project(point),
        }
    }
}

/// Drake's pendulum. It hangs at 0 and should stand at π.
#[derive(Clone, Copy)]
struct Pendulum(Allowed);

impl<S: Real> Task<S, 2, 1> for Pendulum {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let c = T::constant;
        let rates = |x: &Vector2<T>| {
            let turning = u[0] - x[1] * c(0.1) - x[0].sin() * c(9.81 * 0.5);
            Vector2::new(x[1], turning * c(4.0))
        };
        rk4(rates, x, real::<S>(0.05))
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        let c = T::constant;
        ((x[0] - c(PI)).squared() * c(10.0) + x[1].squared() + u[0].squared()) * c(0.05)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        let c = T::constant;
        (x[0] - c(PI)).squared() * c(100.0) + x[1].squared() * c(10.0)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        self.0
    }
}

/// The pendulum on a cart from the example, on an endless rail.
#[derive(Clone, Copy)]
struct Endless(Allowed);

const ENDLESS: SwingUp = SwingUp {
    step: 0.05,
    force: 0.0,
    rail: 0.0,
};

impl<S: Real> Task<S, 4, 1> for Endless {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        Task::<S, 4, 1, 2>::next(&ENDLESS, x, u)
    }
    fn cost<T: Number<S>>(&self, k: usize, x: &Vector4<T>, u: &Vector1<T>) -> T {
        Task::<S, 4, 1, 2>::cost(&ENDLESS, k, x, u)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        Task::<S, 4, 1, 2>::final_cost(&ENDLESS, x)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        self.0
    }
}

/// A car that should drive in a circle. From the exercise on iterative LQR in the notes.
#[derive(Clone, Copy)]
struct Car(Allowed);

impl<S: Real> Task<S, 5, 2> for Car {
    fn next<T: Number<S>>(&self, x: &SVector<T, 5>, u: &Vector2<T>) -> SVector<T, 5> {
        let ((sin, cos), (up, along)) = (x[2].sin_cos(), x[4].sin_cos());
        let rates = SVector::from([x[3] * cos, x[3] * sin, x[3] * up / along, u[0], u[1]]);
        x + rates * T::constant(0.1)
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &SVector<T, 5>, u: &Vector2<T>) -> T {
        self.final_cost(x) + (u[0].squared() + u[1].squared()) * T::constant(0.1)
    }
    fn final_cost<T: Number<S>>(&self, x: &SVector<T, 5>) -> T {
        let c = T::constant;
        let away = (x[0].squared() + x[1].squared() + c(1e-6)).sqrt();
        (away - c(2.0)).squared() + (x[3] - c(2.0)).squared()
    }
    fn allowed(&self) -> impl Set<S, 2> {
        self.0
    }
}

/// How far the gains of a plan are from those in the file, as a share of the largest.
fn off<P, const N: usize, const M: usize, const H: usize>(
    plan: &Plan<f64, P, N, M, H>,
    expected: &[f64],
) -> f64
where
    P: Task<f64, N, M>,
{
    let largest = expected.iter().fold(0.0_f64, |most, x| most.max(x.abs()));
    let gains = expected.chunks(N * M).enumerate();
    gains.fold(0.0, |most, (k, expected)| {
        let expected = SMatrix::<f64, M, N>::from_row_slice(expected);
        most.max((plan.gain(k).unwrap() - expected).amax() / largest)
    })
}

/// Solves a problem from the file in every way, and compares the plans and their feedback.
fn compare<P, const N: usize, const M: usize, const H: usize>(name: &str, seconds: f64, task: P)
where
    P: Task<f64, N, M> + Task<f32, N, M> + Copy,
{
    let answers = answers();
    let get = |what: &str| answers.get(&format!("{name}.{what}"));
    let from = SVector::<f64, N>::from_column_slice(get("start"));
    let guess = SVector::<f64, M>::from_column_slice(get("guess"));
    let guess = SMatrix::<f64, M, H>::from_fn(|row, _| guess[row]);
    let inputs = SMatrix::<f64, M, H>::from_column_slice(get("inputs"));
    let best = get("cost")[0];
    let cost =
        |inputs: &SMatrix<f64, M, H>| Shooting::<f64, _, N, H>::new(&task, &from).cost(inputs);
    // The model and the cost are the same.
    assert!((cost(&inputs) / best - 1.0).abs() < 1e-10, "{name}");

    // From far away, there are several good ways, and it depends on the solver which one it finds. This one
    // finds the same as IPOPT, except for the car without limits. The pendulums make a lot of small changes.
    let close = inputs * 0.9999;
    let mut ways = vec![(true, close)];
    // Without limits, the best plan for the pendulum on a cart is only the best because of how the model
    // bends. The LQR has no answer there, so iLQR never settles. DDP does.
    if name != "cart_pole.free" {
        ways.push((false, close));
        if name != "car.free" {
            ways.push((false, guess));
        }
    }
    for &(has_bends, guess) in &ways {
        let mut control = Ilqr::<f64, _, N, M, H>::new(task, seconds)
            .with_iterations(500)
            .with_tolerance(1e-6);
        if has_bends {
            control = control.with_bends();
        }
        control.suggest(guess);
        let decision = control.step(&from, Elapsed::seconds(0.0)).unwrap();
        let gap = (control.inputs() - inputs).amax();
        let which = if has_bends { "exact" } else { "lqr" };
        // For a ball, the file has no LQR, because that would have to know how round the ball is.
        let gains = answers
            .0
            .get(format!("{name}.{which}").as_str())
            .map(|expected| off(&control.plan(), expected));
        println!(
            "{name} {which}: {} passes, cost {:.1e}, inputs {gap:.1e}, gains {:.1e}",
            decision.passes,
            cost(control.inputs()) / best - 1.0,
            gains.unwrap_or(f64::NAN),
        );
        assert_eq!(decision.status, Status::Solved, "{name}");
        // Close to the best plan, the cost is off by the square of the error of the inputs.
        assert!((cost(control.inputs()) / best - 1.0).abs() < 1e-9, "{name}");
        // The slopes are below 1e-6, and the cost bends by about 0.02 at least.
        assert!(gap < 1e-4, "{name}: {gap}");
        assert!(gains.is_none_or(|gains| gains < 1e-4), "{name}: {gains:?}");
    }

    // In single precision, rounding hides changes of the cost below about 1e-6 of it.
    let mut rough = Ilqr::<f32, _, N, M, H>::new(task, seconds as f32)
        .with_iterations(2000)
        .with_tolerance(1e-3);
    let (has_bends, guess) = ways[ways.len() - 1];
    if has_bends {
        rough = rough.with_bends();
    }
    rough.suggest(guess.cast());
    let decision = rough.step(&from.cast(), Elapsed::START).unwrap();
    let share = cost(&rough.inputs().cast()) / best - 1.0;
    println!("{name} f32: {} passes, cost {share:.1e}", decision.passes);
    assert_ne!(decision.status, Status::OutOfTime, "{name}");
    assert!(share.abs() < 1e-3, "{name}: {share}");
}

#[test]
fn plans_and_feedback_for_a_pendulum_are_the_best() {
    compare::<_, 2, 1, 50>("pendulum.free", 0.05, Pendulum(Allowed::All));
    compare::<_, 2, 1, 50>("pendulum.box", 0.05, Pendulum(Allowed::Box(3.0)));
}

#[test]
fn plans_and_feedback_for_a_cart_pole_are_the_best() {
    compare::<_, 4, 1, 40>("cart_pole.free", 0.05, Endless(Allowed::All));
    compare::<_, 4, 1, 40>("cart_pole.box", 0.05, Endless(Allowed::Box(4.0)));
}

#[test]
fn plans_and_feedback_for_a_car_are_the_best() {
    compare::<_, 5, 2, 30>("car.free", 0.1, Car(Allowed::All));
    compare::<_, 5, 2, 30>("car.box", 0.1, Car(Allowed::Box(1.2)));
    compare::<_, 5, 2, 30>("car.ball", 0.1, Car(Allowed::Ball(1.2)));
}

/// A linear system whose cost at the end stands for all steps that come after it.
#[derive(Clone, Copy)]
struct Linear {
    a: Matrix3<f64>,
    b: Matrix3x2<f64>,
    q: Matrix3<f64>,
    r: Matrix2<f64>,
    later: Matrix3<f64>,
}

impl<S: Real> Task<S, 3, 2> for Linear {
    fn next<T: Number<S>>(&self, x: &Vector3<T>, u: &Vector2<T>) -> Vector3<T> {
        self.a.map(T::constant) * x + self.b.map(T::constant) * u
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector3<T>, u: &Vector2<T>) -> T {
        (x.transpose() * self.q.map(T::constant) * x + u.transpose() * self.r.map(T::constant) * u)
            [0]
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector3<T>) -> T {
        (x.transpose() * self.later.map(T::constant) * x)[0]
    }
    fn allowed(&self) -> impl Set<S, 2> {
        Everything
    }
}

/// Then the plan has the gain and the cost of the problem without an end. A single round finds it, because
/// nothing in it is an approximation.
#[test]
fn a_linear_problem_takes_one_round() {
    let answers = answers();
    let task = Linear {
        a: answers.matrix("linear.a"),
        b: answers.matrix("linear.b"),
        q: answers.matrix("linear.q"),
        r: answers.matrix("linear.r"),
        later: answers.matrix("linear.later"),
    };
    let gain: SMatrix<f64, 2, 3> = answers.matrix("linear.gain");
    let from: Vector3<f64> = answers.vector("linear.start");
    let mut control = Ilqr::<f64, _, 3, 2, 12>::new(task, 1.0).with_iterations(1);
    let decision = control.step(&from, Elapsed::seconds(0.0)).unwrap();
    // To see where it is, to go back in three portions, and to try the new plan.
    assert_eq!(decision.passes, 5);

    let mut state = from;
    for k in 0..12 {
        let input = control.inputs().column(k).into_owned();
        assert!((input + gain * state).amax() < 1e-9, "{k}");
        assert!(
            (control.plan().gain(k).unwrap() - gain).amax() < 1e-9,
            "{k}"
        );
        state = task.next(&state, &input);
    }
    let cost = Shooting::<f64, _, 3, 12>::new(&task, &from).cost(control.inputs());
    let expected = (from.transpose() * task.later * from)[0];
    assert!((cost / expected - 1.0).abs() < 1e-12);

    // It knows that, too.
    let decision = control.step(&from, Elapsed::seconds(0.0)).unwrap();
    assert_eq!(decision.status, Status::Solved);

    // Without any input, the state grows by a lot, and the digits that this costs come back in a second round.
    let mut rough = Ilqr::<f32, _, 3, 2, 12>::new(task, 1.0)
        .with_iterations(2)
        .with_tolerance(1e-6);
    rough.step(&from.cast(), Elapsed::START).unwrap();
    let gap = (rough.inputs().cast() - control.inputs()).amax() / control.inputs().amax();
    assert!(gap < 1e-5, "{gap}");
}

/// The same check as for `Mpc` in `optimize_reference.rs`, with the end of the rail as a limit. The file has
/// the costs of all the good ways that IPOPT found.
#[test]
fn every_plan_on_a_short_rail_is_one_that_ipopt_finds_as_well() {
    let answers = Answers::new(include_str!("reference/optimize.txt"));
    for i in 0..6 {
        let get = |what: &str| answers.get(&format!("plan{i}.{what}"));
        let from = Vector4::from_column_slice(get("start"));
        let [force, rail, guess] = *get("limits") else {
            panic!("three limits")
        };
        for (guess, has_bends) in [(guess, false), (guess, true), (-0.3, false), (-0.3, true)] {
            let task = SwingUp {
                step: 0.05,
                force,
                rail,
            };
            let mut control = Ilqr::<f64, _, 4, 1, 20, 2>::new(task, 0.05)
                .with_iterations(1000)
                .with_tolerance(1e-5)
                .with_limits(1e-4, 100.0);
            if has_bends {
                control = control.with_bends();
            }
            control.suggest(SMatrix::repeat(guess));
            let decision = control.step(&from, Elapsed::seconds(0.0)).unwrap();
            let ours = Shooting::<f64, _, 4, 20, 2>::new(&task, &from).cost(control.inputs());
            assert_eq!(decision.status, Status::Solved, "{i}: {decision:?}");
            // Leaving the rail by 0.1 mm saves a bit. Different ways are at least 5 % apart.
            let costs = get("costs");
            let same = |cost: &f64| (ours / cost - 1.0).abs() < 1e-3;
            assert!(costs.iter().any(same), "{i}: {ours} is not in {costs:?}");
            let plan = control.plan();
            let furthest = plan.states().row(0).amax().max(plan.end()[0].abs());
            assert!(furthest <= rail + 1e-4, "{i}: {furthest}");
            assert!((decision.excess - (furthest - rail).max(0.0)).abs() < 1e-12);
            assert!(control.inputs().amax() <= force);
        }
    }
}

/// A cart that has to stop at 0 in the last step, and whose motor can only give so much power.
#[derive(Clone, Copy)]
struct Stop {
    power: f64,
}

const LEG: usize = 20;

impl<S: Real> Task<S, 2, 1, 3> for Stop {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let dt = T::constant(0.1);
        Vector2::new(
            x[0] + x[1] * dt + u[0] * dt * dt * T::constant(0.5),
            x[1] + u[0] * dt,
        )
    }
    fn cost<T: Number<S>>(&self, _: usize, _: &Vector2<T>, u: &Vector1<T>) -> T {
        u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, _: &Vector2<T>) -> T {
        T::zero()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
    fn excess<T: Number<S>>(&self, k: usize, x: &Vector2<T>, u: &Vector1<T>) -> Vector3<T> {
        let last = T::constant(if k + 1 == LEG { 1.0 } else { 0.0 });
        Vector3::new(
            x[0] * last,
            x[1] * last,
            // It depends on the input itself, and it is not linear.
            x[1] * u[0] - T::constant(self.power),
        )
    }
    fn limit(&self, row: usize) -> Limit {
        if row < 2 {
            Limit::Zero
        } else {
            Limit::NotAbove
        }
    }
}

/// Without a limit for the power, the least squares are known: a force that falls evenly.
#[test]
fn a_cart_stops_where_it_has_to() {
    let from = Vector2::new(1.0, 0.0);
    let new = |power| {
        Ilqr::<f64, _, 2, 1, LEG, 3>::new(Stop { power }, 0.1)
            .with_iterations(200)
            .with_tolerance(1e-8)
            .with_limits(1e-8, 100.0)
    };
    let mut control = new(1e3);
    let decision = control.step(&from, Elapsed::seconds(0.0)).unwrap();
    assert_eq!(decision.status, Status::Solved, "{decision:?}");
    // How each input moves the state at the end: `effect * inputs = -from`, with the smallest inputs.
    let effect = SMatrix::<f64, 2, LEG>::from_fn(|row, k| {
        let later = 0.1 * (LEG - 1 - k) as f64;
        if row == 0 { 0.1 * (later + 0.05) } else { 0.1 }
    });
    let square: Matrix2<f64> = effect * effect.transpose();
    let expected = effect.transpose() * square.try_inverse().unwrap() * -from;
    let gap = (control.inputs().transpose() - expected).amax();
    assert!(gap < 1e-6, "{gap}");

    // With one, compare with the other solver, and with the second derivatives of the limit.
    let cost = |inputs: &SMatrix<f64, 1, LEG>| inputs.norm_squared();
    let power = 0.2;
    let mut mpc = Mpc::<f64, _, 2, 1, LEG, 3>::new(Stop { power }, 0.1)
        .with_passes(200_000)
        .with_tolerance(1e-6)
        .with_limits(1e-6, 100.0);
    let decision = mpc.step(&from, Elapsed::seconds(0.0)).unwrap();
    assert_eq!(decision.status, Status::Solved, "{decision:?}");
    assert!(
        cost(mpc.inputs()) > cost(control.inputs()) * 1.02,
        "it has to matter"
    );
    for mut control in [new(power), new(power).with_bends()] {
        let decision = control.step(&from, Elapsed::seconds(0.0)).unwrap();
        assert_eq!(decision.status, Status::Solved, "{decision:?}");
        let gap = (control.inputs() - mpc.inputs()).amax();
        assert!(gap < 1e-3, "{gap}");
        assert!((cost(control.inputs()) / cost(mpc.inputs()) - 1.0).abs() < 1e-5);
    }
}

const STEPS: usize = 30;
const DT: f32 = 0.025;

/// Counts how often the model is asked, and can turn nasty.
#[derive(Clone, Copy)]
struct Counted<'a> {
    calls: &'a Cell<u32>,
    /// The speed from which on the model gives NaN.
    broken_from: f64,
    rail: f64,
}

impl<'a> Counted<'a> {
    const fn new(calls: &'a Cell<u32>) -> Self {
        Self {
            calls,
            broken_from: f64::INFINITY,
            rail: 0.4,
        }
    }

    const fn task(&self) -> SwingUp {
        SwingUp {
            step: DT as f64,
            force: 5.0,
            rail: self.rail,
        }
    }
}

impl<S: Real> Task<S, 4, 1, 2> for Counted<'_> {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        self.calls.set(self.calls.get() + 1);
        let mut next = Task::<S, 4, 1, 2>::next(&self.task(), x, u);
        if x[1].value() > real(self.broken_from) {
            next[0] /= T::zero();
        }
        next
    }
    fn cost<T: Number<S>>(&self, k: usize, x: &Vector4<T>, u: &Vector1<T>) -> T {
        Task::<S, 4, 1, 2>::cost(&self.task(), k, x, u)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        Task::<S, 4, 1, 2>::final_cost(&self.task(), x)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(5.0))
    }
    fn excess<T: Number<S>>(&self, k: usize, x: &Vector4<T>, u: &Vector1<T>) -> Vector2<T> {
        Task::<S, 4, 1, 2>::excess(&self.task(), k, x, u)
    }
}

type Control<'a> = Ilqr<f32, Counted<'a>, 4, 1, STEPS, 2>;

fn control(task: Counted<'_>) -> Control<'_> {
    Ilqr::new(task, DT)
}

/// Whatever happens, a portion asks the model once for each step of the plan at most, and a real-time step
/// takes 7 passes at most.
#[test]
fn every_portion_is_limited_and_so_is_their_number() {
    let calls = Cell::new(0);
    let mut rng = Rng(3);
    for run in 0..60 {
        let task = Counted {
            // Some models break, and some rails are too short to stay on.
            broken_from: if run % 3 == 0 { 1.0 } else { f64::INFINITY },
            rail: if run % 2 == 0 { 0.4 } else { 0.01 },
            ..Counted::new(&calls)
        };
        let is_quick = run % 4 < 2;
        let mut control = if is_quick {
            control(task).in_real_time()
        } else {
            control(task).with_iterations(20)
        };
        if run % 5 == 0 {
            control = control.with_bends();
        }
        // It looks at the plan, forgets it if it leads nowhere, and looks once more. Then come the rounds.
        let sweep = if run % 5 == 0 { 12 } else { 3 };
        let most = if is_quick {
            2 + 2 * sweep + 3
        } else {
            2 + sweep + 20 * (sweep + 8)
        };
        for _ in 0..20 {
            // Jumps around, so that no plan ever fits.
            let state = Vector4::new(0.2, 1.0, 2.0, 5.0).map(|size| (size * rng.normal()) as f32);
            calls.set(0);
            assert!(control.begin(&state, Elapsed::seconds(DT)));
            assert_eq!(calls.get(), 0);
            let mut portions = 0;
            loop {
                calls.set(0);
                let answer = control.advance();
                portions += 1;
                assert!(calls.get() <= STEPS as u32, "{}", calls.get());
                if let Poll::Ready(answer) = answer {
                    if let Some(decision) = answer {
                        assert!(decision.input[0].abs() <= 5.0);
                        assert!(decision.passes <= most, "{decision:?}");
                        assert!(portions >= decision.passes);
                    }
                    break;
                }
            }
            // Each round can end with a look at the limits.
            assert!(portions <= most + 21, "{portions}");
        }
    }
}

fn plan_cost(task: &Counted<'_>, from: &Vector4<f32>, inputs: &SMatrix<f32, 1, STEPS>) -> f32 {
    Shooting::<f32, _, 4, STEPS, 2>::new(task, from).cost(inputs)
}

/// Whenever time is up, it takes at most 3 more portions, and there is a plan that can be used. More time
/// never makes it worse.
#[test]
fn a_plan_can_be_wrapped_up_at_any_moment() {
    let calls = Cell::new(0);
    let task = Counted {
        // Far away, because keeping a limit may cost something.
        rail: 40.0,
        ..Counted::new(&calls)
    };
    let state = Vector4::new(0.1, 0.0, 0.2, 0.0);
    let (mut first, mut last) = (None, f32::INFINITY);
    for portions in 0..200 {
        let mut control = control(task);
        assert!(control.begin(&state, Elapsed::START));
        let is_done = (0..portions).any(|_| control.advance().is_ready());
        if is_done {
            break;
        }
        control.wrap_up();
        let mut more = 0;
        let decision = loop {
            more += 1;
            if let Poll::Ready(decision) = control.advance() {
                break decision.expect("a valid state");
            }
        };
        assert!(more <= 3, "{portions}: {more} {decision:?}");
        assert!(control.plan().command(&state, 0.0).is_some());
        let cost = plan_cost(&task, &state, control.inputs());
        assert!(cost <= last * 1.0001, "{portions}: {cost} {last}");
        first = first.or(Some(cost));
        last = cost;
    }
    assert!(last < first.unwrap() * 0.6, "{first:?} {last}");
}

/// Nothing changes before a plan is ready, the time of an interrupted one counts, and a copy of the memory
/// goes on in the same way.
#[test]
fn interruptions_and_copies_change_nothing() {
    let calls = Cell::new(0);
    let state = Vector4::new(0.1, 0.0, 0.4, 0.0);
    let step = |factor: f32| Elapsed::seconds(DT * factor);
    let mut at_once = control(Counted::new(&calls)).in_real_time();
    at_once.step(&state, Elapsed::START).unwrap();
    let mut interrupted = at_once;
    let before = interrupted.state();
    let mut copy = control(Counted::new(&calls)).in_real_time();
    copy.restore(before);

    assert!(interrupted.begin(&Vector4::new(0.0, 0.0, 1.0, 0.0), step(1.0)));
    for _ in 0..4 {
        assert!(interrupted.advance().is_pending());
    }
    assert_eq!(interrupted.state(), before);
    let expected = at_once.step(&state, step(3.0));
    assert_eq!(interrupted.step(&state, step(2.0)), expected);
    assert_eq!(copy.step(&state, step(3.0)), expected);
    assert_eq!(interrupted.state(), at_once.state());
}

/// With no time to change anything, the plan just moves on, also by parts of a step.
#[test]
fn a_plan_that_works_out_moves_on_as_it_is() {
    let calls = Cell::new(0);
    let task = Counted {
        rail: 40.0,
        ..Counted::new(&calls)
    };
    let mut control = control(task);
    control
        .step(&Vector4::new(0.0, 0.5, 0.1, 0.0), Elapsed::START)
        .unwrap();
    let plan = control.plan();
    let mut control = control.with_iterations(0);
    let part = |k: usize, part: f32| {
        plan.states().column(k) * (1.0 - part) + plan.states().column(k + 1) * part
    };
    control
        .step(&part(0, 0.4), Elapsed::seconds(DT * 0.4))
        .unwrap();
    assert!((control.inputs()[0] - plan.inputs()[0]).abs() < 0.01);
    // That is 2 steps in all.
    let decision = control
        .step(&part(2, 0.0), Elapsed::seconds(DT * 1.6))
        .unwrap();
    assert!((control.inputs()[0] - plan.inputs()[2]).abs() < 0.01);
    assert!((control.inputs()[STEPS - 3] - plan.inputs()[STEPS - 1]).abs() < 0.05);
    assert_eq!((decision.status, decision.passes), (Status::OutOfTime, 1));
    // The gains move on as well.
    let (before, after) = (plan.gain(9).unwrap(), control.plan().gain(7).unwrap());
    assert_eq!(before, after);
}

/// A cart that goes to 0, but not too fast.
#[derive(Clone, Copy)]
struct Slow;

impl<S: Real> Task<S, 2, 1, 1> for Slow {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        Task::<S, 2, 1, 3>::next(&Stop { power: 0.0 }, x, u)
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        x[0].squared() + u[0].squared() * T::constant(0.01)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        x[0].squared() + x[1].squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &Vector2<T>, _: &Vector1<T>) -> Vector1<T> {
        Vector1::new(-x[1] - T::constant(0.5))
    }
}

/// What it has learned about a limit belongs to a moment, and has to move on with the plan. If all goes as
/// planned, there is nothing left to learn then.
#[test]
fn the_price_of_a_limit_moves_on_as_well() {
    let mut control = Ilqr::<f64, _, 2, 1, 60, 1>::new(Slow, 0.1)
        .with_iterations(200)
        .with_tolerance(1e-7)
        .with_limits(1e-7, 10.0);
    let from = Vector2::new(1.0, 0.0);
    let first = control.step(&from, Elapsed::seconds(0.0)).unwrap();
    assert_eq!(first.status, Status::Solved, "{first:?}");
    let plan = control.plan();
    let fastest = plan.states().row(1).amax();
    assert!((fastest - 0.5).abs() < 1e-6, "{fastest}");
    // At its end, the plan has been at 0 for long, so later steps change nothing.
    assert!(plan.end().amax() < 1e-4, "{}", plan.end());

    let mut control = control.with_iterations(1);
    let next = plan.states().column(5).into_owned();
    control.step(&next, Elapsed::seconds(0.5)).unwrap();
    for k in 0..55 {
        let change = control.inputs()[k] - plan.inputs()[k + 5];
        assert!(change.abs() < 1e-3, "{k}: {change}");
    }
}

#[test]
fn nonsense_is_noticed_and_forgotten() {
    let calls = Cell::new(0);
    let mut fine = control(Counted::new(&calls));
    let state = Vector4::new(0.0, 0.0, 0.3, 0.0);
    fine.step(&state, Elapsed::START).unwrap();
    let before = fine.state();
    assert_eq!(fine.step(&Vector4::repeat(f32::NAN), Elapsed::START), None);
    assert_eq!(fine.step(&state, Elapsed::seconds(-1.0)), None);
    assert_eq!(fine.step(&state, Elapsed::seconds(f32::NAN)), None);
    assert_eq!(fine.advance(), Poll::Ready(None));
    assert_eq!(fine.state(), before);

    // A model that is broken everywhere.
    for iterations in [0, 1, 50] {
        let task = Counted {
            broken_from: -1.0,
            ..Counted::new(&calls)
        };
        let mut broken = control(task).with_iterations(iterations);
        let before = broken.state();
        assert_eq!(broken.step(&Vector4::zeros(), Elapsed::START), None);
        assert_eq!(broken.state(), before);
    }

    // A plan that leads nowhere does not matter if there is another way.
    fine.suggest(SMatrix::repeat(f32::NAN));
    let decision = fine.step(&state, Elapsed::START).unwrap();
    assert_eq!(decision.status, Status::Solved, "{decision:?}");
}

/// How a real cart does if it is heavier than the model says, and its pendulum is shorter.
fn real_rates(x: &Vector4<f64>, force: f64) -> Vector4<f64> {
    let changed = rates::<f64, f64>(x, force * 0.9);
    let (sin, cos) = x[2].sin_cos();
    let turning = (9.81 * sin - changed[1] * cos) / 0.27;
    Vector4::new(x[1], changed[1], x[3], turning)
}

/// One round for each state is enough to swing up, to stay on the rail, and to recover from a push.
#[test]
fn one_round_per_step_swings_it_up() {
    let calls = Cell::new(0);
    let task = Counted::new(&calls);
    let mut control = control(task).in_real_time().with_limits(0.01, 3000.0);
    let mut world = Vector4::new(0.0, 0.0, 3.0, 0.0);
    let mut upright = [false; 2];
    for i in 0..400 {
        if i == 200 {
            upright[0] = world[2].cos() > 0.99;
            world += Vector4::new(0.0, 0.5, 0.0, 5.0);
        }
        let state = world.map(|x| x as f32);
        let decision = control.step(&state, Elapsed::seconds(DT)).unwrap();
        assert!(decision.passes <= 7, "{decision:?}");
        for _ in 0..5 {
            let force = f64::from(decision.input[0]);
            world = rk4(|x| real_rates(x, force), &world, f64::from(DT) / 5.0);
        }
        assert!(world[0].abs() < 0.45, "{i}: {world}");
    }
    upright[1] = world[2].cos() > 0.99;
    assert_eq!(upright, [true; 2]);
}

/// There is no feedback for such a set, and perhaps not the best plan, but nothing that is not allowed.
#[test]
fn a_valve_is_open_or_closed() {
    #[derive(Clone, Copy)]
    struct Tank;
    impl<S: Real> Task<S, 1, 1> for Tank {
        fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
            Vector1::new(x[0] * T::constant(0.9) + u[0] * T::constant(0.3))
        }
        fn cost<T: Number<S>>(&self, _: usize, x: &Vector1<T>, u: &Vector1<T>) -> T {
            (x[0] - T::one()).squared() + u[0].squared() * T::constant(1e-3)
        }
        fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
            (x[0] - T::one()).squared()
        }
        fn allowed(&self) -> impl Set<S, 1> {
            Choice {
                points: [Vector1::new(S::zero()), Vector1::new(S::one())],
            }
        }
    }
    let mut control = Ilqr::<f32, _, 1, 1, 10>::new(Tank, 1.0);
    let mut level = Vector1::new(0.0);
    for _ in 0..40 {
        let decision = control.step(&level, Elapsed::seconds(1.0)).unwrap();
        assert!(control.inputs().iter().all(|u| [0.0, 1.0].contains(u)));
        level = Tank.next(&level, &decision.input);
    }
    assert!((level[0] - 1.0_f32).abs() < 0.3, "{level}");
}

/// The gains of an LQR from a computer have the same sign as for a `StateFeedback`.
#[test]
fn a_plan_can_come_from_a_computer() {
    let calls = Cell::new(0);
    let task = Counted::new(&calls);
    let mut control = control(task);
    let from = Vector4::new(0.0, 0.0, 0.2, 0.0);
    control.step(&from, Elapsed::START).unwrap();
    let plan = control.plan();
    let gains = core::array::from_fn(|k| plan.gain(k).unwrap());
    let new = |seconds, inputs, end| {
        Plan::<f32, _, 4, 1, STEPS, 2>::new(task, seconds, inputs, *plan.states(), end, gains)
    };
    let copy = new(DT, *plan.inputs(), *plan.end()).unwrap();
    let aside = Vector4::new(0.01, 0.0, 0.02, -0.1);
    for (k, age) in [(0, 0.0), (7, 7.5 * DT), (29, 29.5 * DT)] {
        let state = plan.states().column(k) + aside;
        assert_eq!(copy.command(&state, age), plan.command(&state, age));
    }
    assert_eq!(copy.command(&aside, 30.5 * DT), None);
    assert!(plan.gain(STEPS).is_none());

    // It stands still at 0, so there the plan is the same as a gain.
    let gain = gains[20];
    let still = Plan::<f32, _, 4, 1, STEPS, 2>::new(
        task,
        DT,
        SMatrix::zeros(),
        SMatrix::zeros(),
        SVector::zeros(),
        [gain; STEPS],
    );
    let expected = StateFeedback::new(gain).command(&aside);
    assert_eq!(still.unwrap().command(&aside, 0.1), expected);

    assert!(new(0.0, *plan.inputs(), *plan.end()).is_none());
    assert!(new(f32::NAN, *plan.inputs(), *plan.end()).is_none());
    assert!(new(DT, SMatrix::repeat(f32::NAN), *plan.end()).is_none());
    assert!(new(DT, *plan.inputs(), SVector::repeat(f32::INFINITY)).is_none());
}

/// A pendulum with a motor of 5. It should stand on its head, which is at 0 rad.
#[derive(Clone, Copy)]
struct Upright;

impl<S: Real> Task<S, 2, 1> for Upright {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let c = T::constant;
        let speed = x[1] + (x[0].sin() * c(9.81) + u[0]) * c(0.05);
        Vector2::new(x[0] + speed * c(0.05), speed)
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        T::one() - x[0].cos() + (x[1].squared() + u[0].squared()) * T::constant(0.01)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        (T::one() - x[0].cos()) * T::constant(50.0) + x[1].squared() * T::constant(5.0)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(5.0))
    }
}

fn upright_after(x: Vector2<f32>, u: f32) -> Vector2<f32> {
    Task::<f32, 2, 1>::next(&Upright, &x, &Vector1::new(u))
}

/// What a simple feedback does from a state: straight back.
fn straight_back<const H: usize>(from: Vector2<f32>) -> SMatrix<f32, 1, H> {
    let mut x = from;
    SMatrix::from_fn(|_, _| {
        let u = (-20.0 * x[0] - 4.0 * x[1]).clamp(-5.0, 5.0);
        x = upright_after(x, u);
        u
    })
}

/// The docs of `suggest` say that its first input is for the state that comes next, without any time in between.
#[test]
fn a_suggested_plan_is_for_a_state_without_time_in_between() {
    let start = Vector2::new(0.3_f32, 0.0);
    // The largest angle on the way, if the first step comes after so much time.
    let furthest = |first: f32| {
        let mut control = Ilqr::<f32, _, 2, 1, 50>::new(Upright, 0.05);
        control.suggest(straight_back(start));
        let (mut x, mut furthest) = (start, 0.0_f32);
        for n in 0..100 {
            let time = Elapsed::seconds(if n == 0 { first } else { 0.05 });
            let decision = control.step(&x, time).unwrap();
            x = upright_after(x, decision.input[0]);
            furthest = furthest.max(x[0].abs());
        }
        furthest
    };
    assert!(furthest(0.0) < 0.31, "{}", furthest(0.0));
    // Moved on by one step, the same inputs let it fall, and it comes up on the other side.
    assert!(furthest(0.05) > 3.0, "{}", furthest(0.05));
}

/// The LQR that holds the pendulum upright, with nothing but the limit of the motor missing.
fn holds_upright() -> StateFeedback<f32, 2, 1> {
    let rates = Matrix2::new(0.0, 1.0, 9.81, 0.0);
    let model = design::sample(&rates, &Vector2::new(0.0, 1.0), 0.05);
    let gain = design::lqr(&model, &Matrix2::identity(), &Matrix1::new(0.1)).unwrap();
    StateFeedback::new(gain.cast())
}

/// From here, the motor can push it straight back. Plans of 1.5 s that start from zeros let it fall first, and come up on the other side.
/// With 0.75 s they do not.
#[test]
fn a_plan_that_starts_from_a_policy_takes_the_short_way() {
    /// The largest angle on the way, and the last one.
    macro_rules! way {
        ($planner:expr, $start:expr, $policy:expr) => {{
            let (mut control, mut x) = ($planner, Vector2::new($start, 0.0_f32));
            if let Some(policy) = $policy {
                assert!(control.suggest_from(&x, &policy));
            }
            let mut furthest = 0.0_f32;
            for n in 0..100 {
                let time = Elapsed::seconds(if n == 0 { 0.0 } else { 0.05 });
                let decision = control.step(&x, time).unwrap();
                x = upright_after(x, decision.input[0]);
                furthest = furthest.max(x[0].abs());
            }
            (furthest, x[0].abs())
        }};
    }
    let none = None::<StateFeedback<f32, 2, 1>>;
    let mpc = Mpc::<f32, _, 2, 1, 30>::new(Upright, 0.05);
    let ilqr = Ilqr::<f32, _, 2, 1, 30>::new(Upright, 0.05);
    let sampling = SamplingMpc::<f32, _, 2, 1, 30>::new(Upright, 0.05, Combine::Best);
    for start in [0.3, 0.02, -0.3] {
        let policy = Some(holds_upright());
        for (name, (furthest, last)) in [
            ("Mpc", way!(mpc, start, policy)),
            ("Ilqr", way!(ilqr, start, policy)),
            ("SamplingMpc", way!(sampling, start, policy)),
        ] {
            // The samples of the last one are random, so it is never quite still.
            assert!(furthest < start.abs() + 0.1, "{name} {start}: {furthest}");
            assert!(last < 0.05, "{name} {start}: {last}");
        }
    }
    for start in [0.3, -0.3] {
        for (name, (furthest, _)) in [
            ("Mpc", way!(mpc, start, none)),
            ("Ilqr", way!(ilqr, start, none)),
            ("SamplingMpc", way!(sampling, start, none)),
        ] {
            assert!(
                furthest > 6.0,
                "{name} {start}: it got better, {furthest}. Update the docs"
            );
        }
    }
}

/// A solver that looks around can hand over to one that is exact. Each input stays at its own step, whatever rounding does to the
/// times in between.
#[test]
fn a_plan_of_one_solver_starts_another() {
    let start = Vector2::new(0.3, 0.0_f32);
    let mut rng = Rng(7);
    for n in 1..2000_u16 {
        let step = f32::from(n) * 1e-4;
        let mut rough = SamplingMpc::<f32, _, 2, 1, 30>::new(Upright, step, Combine::Best);
        rough.suggest(SMatrix::from_fn(|_, _| {
            (rng.normal() as f32).clamp(-5.0, 5.0)
        }));
        let mut exact = Mpc::<f32, _, 2, 1, 30>::new(Upright, step);
        assert!(exact.suggest_from(&start, &rough.plan()));
        assert_eq!(exact.inputs(), rough.inputs(), "steps of {step} s");
    }
}

/// Says how old it is, and nothing after 0.12 s.
struct Aging;

impl Policy for Aging {
    type Scalar = f32;
    type State = Vector2<f32>;
    type Command = Vector1<f32>;

    fn command(&self, _: &Vector2<f32>, age: f32) -> Option<Vector1<f32>> {
        (age < 0.12).then_some(Vector1::new(age))
    }
}

#[test]
fn a_policy_is_asked_at_the_right_times_and_kept_to_the_limits() {
    let start = Vector2::new(0.1, 0.0);
    let mut control = Mpc::<f32, _, 2, 1, 3>::new(Upright, 0.05);
    assert!(control.suggest_from(&start, &Aging));
    let asked = control.inputs() - SMatrix::<f32, 1, 3>::new(0.0, 0.05, 0.1);
    assert!(asked.amax() < 1e-6, "{asked}");

    // The motor cannot do more than 5.
    assert!(control.suggest_from(&start, &Constant::new(Vector1::new(-80.0))));
    assert_eq!(*control.inputs(), SMatrix::<f32, 1, 3>::repeat(-5.0));

    // A policy that does not know what to do changes nothing.
    let mut longer = Ilqr::<f32, _, 2, 1, 4>::new(Upright, 0.05);
    longer.suggest(SMatrix::repeat(0.5));
    assert!(!longer.suggest_from(&start, &Aging));
    assert_eq!(*longer.inputs(), SMatrix::<f32, 1, 4>::repeat(0.5));
    let nowhere = Vector2::new(f32::NAN, 0.0);
    assert!(!longer.suggest_from(&nowhere, &holds_upright()));
    assert_eq!(*longer.inputs(), SMatrix::<f32, 1, 4>::repeat(0.5));
}

/// The docs of [`Mpc`] and [`Ilqr`] say what one wrong reading does to a plan, and how to refuse it.
#[test]
fn a_wrong_reading_that_is_refused_does_no_harm() {
    const DT: f32 = 0.05;
    /// Stands upright, and gets one wrong reading. Gives the furthest that it gets from there, and how many readings were
    /// refused.
    macro_rules! furthest {
        ($planner:expr, $refuses:expr, $wrong:expr, $seed:expr) => {{
            let mut rng = Rng($seed);
            let mut noise = |size: f32| rng.normal() as f32 * size;
            let mut control = $planner;
            let mut x = Vector2::new(noise(0.02), 0.0);
            control.suggest(straight_back(x));
            // Where the last plan leads, and the time since then.
            let (mut expected, mut time) = (None, 0.0);
            let (mut furthest, mut refused) = (0.0_f32, 0);
            for i in 0..260 {
                let mut reading = x + Vector2::new(noise(0.001), noise(0.01));
                if i == 60 {
                    reading += $wrong;
                }
                let far = |expected: &Vector2<f32>| {
                    let off = reading - expected;
                    off[0].abs() > 0.05 || off[1].abs() > 0.5
                };
                let u = if let Some(expected) = expected.take().filter(far)
                    && $refuses
                {
                    // Not twice in a row: what the next reading says as well is real.
                    refused += 1;
                    time += DT;
                    control.plan().command(&expected, DT).unwrap()[0]
                } else {
                    let decision = control.step(&reading, Elapsed::seconds(time)).unwrap();
                    expected = Some(upright_after(reading, decision.input[0]));
                    time = DT;
                    decision.input[0]
                };
                x = upright_after(x, u) + Vector2::new(0.0, noise(0.01));
                furthest = furthest.max(x[0].abs());
            }
            (furthest, refused)
        }};
    }
    // Plans of 1.5 s.
    let mpc = Mpc::<f32, _, 2, 1, 30>::new(Upright, DT)
        .with_feedback(Vector2::new(1.0, 0.01), Vector1::new(0.01));
    let ilqr = Ilqr::<f32, _, 2, 1, 30>::new(Upright, DT);
    for wrong in [Vector2::new(0.0, 5.0), Vector2::new(1.0, 0.0)] {
        for seed in 1..=10 {
            for (furthest, refused) in [
                furthest!(mpc, true, wrong, seed),
                furthest!(ilqr, true, wrong, seed),
                furthest!(ilqr.in_real_time(), true, wrong, seed),
            ] {
                assert_eq!(refused, 1, "{wrong} {seed}");
                assert!(furthest < 0.05, "{wrong} {seed}: {furthest}");
            }
        }
        // Otherwise, it goes around once.
        for (furthest, _) in [
            furthest!(mpc, false, wrong, 1),
            furthest!(ilqr, false, wrong, 1),
        ] {
            assert!(furthest > 3.0, "it got better: {furthest}. Update the docs");
        }
    }
}
