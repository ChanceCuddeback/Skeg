//! What a program with hard deadlines relies on: each portion of work is limited, there is an answer
//! whenever time is up, and a plan can be followed until the next one is ready.
#![cfg(feature = "nalgebra")]

#[path = "../examples/cart_pole/model.rs"]
mod cart;
mod common;

use core::{cell::Cell, task::Poll};

use cart::{SwingUp, rates};
use common::Rng;
use skeg::{
    Anytime, Constant, Controller, Elapsed, Policy,
    design::{lqr, sample},
    feedback::StateFeedback,
    kalman::Estimate,
    nalgebra::{Matrix1, Matrix2, SMatrix, SVector, Vector1, Vector2, Vector4},
    optimize::{
        Limit, Mhe, Mpc, Number, Observed, Optimizer, Plan, Problem, Seen, Status, Task,
        sets::{Everything, Range, Set},
    },
    real::{Real, real},
    sim::rk4,
};

const STEPS: usize = 30;
const DT: f64 = 0.025;

/// Counts how much it asks the model, and can turn nasty.
#[derive(Clone, Copy)]
struct Counted<'a> {
    calls: &'a Cell<u32>,
    /// The speed from which on the model gives NaN.
    broken_from: f64,
    rail: f64,
}

impl Counted<'_> {
    const fn task(&self) -> SwingUp {
        SwingUp {
            step: DT,
            force: 5.0,
            rail: self.rail,
        }
    }
}

impl<S: Real> Task<S, 4, 1, 2> for Counted<'_> {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        // One with all slopes takes about as long as two or more without.
        let is_plain = size_of::<T>() == size_of::<S>();
        self.calls
            .set(self.calls.get() + if is_plain { 1 } else { 2 });
        let mut next = Task::<S, 4, 1, 2>::next(&self.task(), x, u);
        if x[1].value() > real(self.broken_from) {
            next[0] /= T::zero();
        }
        next
    }
    fn cost<T: Number<S>>(&self, step: usize, x: &Vector4<T>, u: &Vector1<T>) -> T {
        Task::<S, 4, 1, 2>::cost(&self.task(), step, x, u)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        Task::<S, 4, 1, 2>::final_cost(&self.task(), x)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(5.0))
    }
    fn excess<T: Number<S>>(&self, step: usize, x: &Vector4<T>, u: &Vector1<T>) -> Vector2<T> {
        Task::<S, 4, 1, 2>::excess(&self.task(), step, x, u)
    }
}

/// How much an error counts, about the same as in the cost.
fn weights<S: Real>() -> (Vector4<S>, Vector1<S>) {
    (
        Vector4::new(2.0, 0.04, 2.0, 0.01).map(real),
        Vector1::new(real(0.02)),
    )
}

type Control<'a> = Mpc<f32, Counted<'a>, 4, 1, STEPS, 2>;

fn control(task: Counted<'_>) -> Control<'_> {
    let (state, input) = weights();
    Mpc::new(task, DT as f32).with_feedback(state, input)
}

/// An iteration of the solver can need anything between 4 and 28 passes. A portion must not.
#[test]
fn no_portion_of_a_plan_is_longer_than_a_gradient() {
    let calls = Cell::new(0);
    let mut rng = Rng(3);
    let mut most = 0;
    for run in 0..60 {
        let task = Counted {
            calls: &calls,
            // Some models break, and some rails are too short to stay on.
            broken_from: if run % 3 == 0 { 1.0 } else { f64::INFINITY },
            rail: if run % 2 == 0 { 0.4 } else { 0.01 },
        };
        let mut control = control(task).with_passes(400);
        for _ in 0..20 {
            // Jumps around, so that no plan ever fits.
            let state = Vector4::new(0.2, 1.0, 2.0, 5.0).map(|size| (size * rng.normal()) as f32);
            calls.set(0);
            assert!(control.begin(&state, Elapsed::seconds(DT as f32)));
            assert_eq!(calls.get(), 0);
            let mut all = 0;
            loop {
                calls.set(0);
                let answer = control.advance();
                most = most.max(calls.get());
                all += calls.get();
                if let Poll::Ready(answer) = answer {
                    if let Some(decision) = answer {
                        assert!(decision.input[0].abs() <= 5.0);
                        assert_eq!(all, decision.passes * STEPS as u32);
                    }
                    break;
                }
            }
            // The budget, and what it takes to begin and to finish.
            assert!(all <= 408 * STEPS as u32, "{all}");
        }
    }
    assert_eq!(most, 3 * STEPS as u32);
}

/// Whenever time is up, it takes at most 4 more portions, and there is a plan that can be used. More time
/// never makes it worse.
#[test]
fn a_plan_can_be_wrapped_up_at_any_moment() {
    let calls = Cell::new(0);
    let task = Counted {
        calls: &calls,
        broken_from: f64::INFINITY,
        // Far away, because keeping a limit may cost something.
        rail: 40.0,
    };
    let state = Vector4::new(0.1, 0.0, 0.2, 0.0);
    let (mut first_cost, mut last_cost) = (None, f32::INFINITY);
    for portions in 0..200 {
        let mut control = control(task);
        assert!(control.begin(&state, Elapsed::START));
        let mut done = false;
        for _ in 0..portions {
            done |= control.advance().is_ready();
        }
        if done {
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
        assert!(more <= 4, "{portions}: {more} {decision:?}");
        // It may just have been done.
        assert_ne!(decision.status, Status::Stuck);
        assert!(decision.input[0].abs() <= 5.0);
        assert!(control.plan().command(&state, 0.0).is_some());
        let cost = plan_cost(&task, &state, control.inputs().as_slice());
        assert!(cost <= last_cost * 1.0001, "{portions}: {cost} {last_cost}");
        first_cost = first_cost.or(Some(cost));
        last_cost = cost;
    }
    let first_cost = first_cost.unwrap();
    assert!(last_cost < first_cost * 0.6, "{first_cost} {last_cost}");
}

fn plan_cost(task: &Counted<'_>, from: &Vector4<f32>, inputs: &[f32]) -> f32 {
    let mut state = *from;
    let mut cost = 0.0;
    for (k, input) in inputs.iter().enumerate() {
        let input = Vector1::new(*input);
        cost += Task::<f32, 4, 1, 2>::cost(task, k, &state, &input);
        state = Task::<f32, 4, 1, 2>::next(task, &state, &input);
    }
    cost + Task::<f32, 4, 1, 2>::final_cost(task, &state)
}

/// A new state can come before the plan is ready. The time does not get lost.
#[test]
fn a_plan_that_was_interrupted_counts_as_time() {
    let calls = Cell::new(0);
    let task = Counted {
        calls: &calls,
        broken_from: f64::INFINITY,
        rail: 0.4,
    };
    let state = Vector4::new(0.1, 0.0, 0.4, 0.0);
    let step = |factor: f32| Elapsed::seconds(DT as f32 * factor);
    let mut at_once = control(task);
    at_once.step(&state, Elapsed::START).unwrap();
    let mut interrupted = at_once;
    let before = interrupted.state();
    assert!(interrupted.begin(&Vector4::new(0.0, 0.0, 1.0, 0.0), step(1.0)));
    for _ in 0..7 {
        assert!(interrupted.advance().is_pending());
    }
    assert_eq!(
        interrupted.state(),
        before,
        "nothing changes before it is ready"
    );
    assert_eq!(
        interrupted.step(&state, step(2.0)),
        at_once.step(&state, step(3.0))
    );
    assert_eq!(interrupted.state(), at_once.state());
}

/// It has the new plan already, but not its gains.
#[test]
fn an_interruption_at_the_last_moment_does_not_count_twice() {
    let calls = Cell::new(0);
    let task = Counted {
        calls: &calls,
        broken_from: f64::INFINITY,
        rail: 40.0,
    };
    // No time to change anything, so only the timing shows.
    let mut control = control(task).with_passes(0);
    let plan = SMatrix::<f32, 1, STEPS>::from_fn(|_, k| k as f32 * 0.1);
    control.suggest(plan);
    let (state, step) = (Vector4::zeros(), Elapsed::seconds(DT as f32));
    assert!(control.begin(&state, step));
    for _ in 0..3 {
        assert!(control.advance().is_pending());
    }
    assert!((control.inputs()[0] - 0.1).abs() < 1e-6);
    let before = control.plan();
    control.step(&state, step).unwrap();
    // One more step, and not two.
    assert!((control.inputs()[0] - before.inputs()[1]).abs() < 1e-6);
}

/// If all goes as planned, there is nothing to correct, also in the middle of a step.
#[test]
fn a_plan_that_works_out_stays_as_it_is() {
    let calls = Cell::new(0);
    let task = Counted {
        calls: &calls,
        broken_from: f64::INFINITY,
        rail: 40.0,
    };
    let mut control = control(task);
    control
        .step(&Vector4::new(0.0, 0.5, 0.1, 0.0), Elapsed::START)
        .unwrap();
    let plan = control.plan();
    let mut control = control.with_passes(0);
    let state = plan.states().column(0) * 0.6 + plan.states().column(1) * 0.4;
    control
        .step(&state, Elapsed::seconds(DT as f32 * 0.4))
        .unwrap();
    let off = control.inputs()[0] - plan.inputs()[0];
    assert!(off.abs() < 0.01, "{off}");
}

/// Without time for a single cost, it has not looked at the model yet.
#[test]
fn nonsense_is_noticed_without_time_to_look() {
    let calls = Cell::new(0);
    let broken = Counted {
        calls: &calls,
        broken_from: -1.0,
        rail: 0.4,
    };
    let mut control = control(broken).with_passes(0);
    let before = control.state();
    assert_eq!(control.step(&Vector4::zeros(), Elapsed::START), None);
    assert_eq!(control.state(), before);

    let mut optimizer = Optimizer::<f32, _, 1>::new(Toward(1.0)).with_passes(0);
    optimizer.suggest(Vector1::new(f32::NAN));
    assert_eq!(optimizer.solve(), None);
}

/// For a linear system and a long plan, the gains are those of an LQR.
#[test]
fn the_gains_of_a_plan_are_those_of_an_lqr() {
    #[derive(Clone, Copy)]
    struct Line(Matrix2<f64>, Vector2<f64>);
    impl<S: Real> Task<S, 2, 1> for Line {
        fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
            self.0.map(T::constant) * x + self.1.map(T::constant) * u[0]
        }
        fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
            x[0].squared() + u[0].squared()
        }
        fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
            x[0].squared()
        }
        fn allowed(&self) -> impl Set<S, 1> {
            Everything
        }
    }
    // It falls over by itself.
    let rates = Matrix2::new(0.0, 1.0, 9.0, 0.0);
    let system = sample(&rates, &Vector2::new(0.0, 1.0), 0.05);
    let (q, r) = (Vector2::new(3.0, 0.2), Vector1::new(0.1));
    let gain = lqr(
        &system,
        &Matrix2::from_diagonal(&q),
        &Matrix1::from_diagonal(&r),
    )
    .unwrap();

    let mut mpc = Mpc::<f64, _, 2, 1, 80>::new(Line(system.transition, system.input), 0.05)
        .with_tolerance(1e-3)
        .with_feedback(q, r);
    let from = Vector2::new(0.2, 0.0);
    mpc.step(&from, Elapsed::seconds(0.0)).unwrap();
    let plan = mpc.plan();
    let on_it = plan.command(&from, 0.0).unwrap();
    assert!((on_it - plan.inputs().column(0)).norm() < 1e-12);
    // Also at the end, because the next plan may come late.
    for k in [0, 40, 79] {
        let (age, state) = (k as f64 * 0.05, plan.states().column(k));
        for off in [Vector2::new(0.01, 0.0), Vector2::new(0.0, 0.01)] {
            let command = plan.command(&(state + off), age).unwrap();
            let expected = plan.inputs().column(k) - gain * off;
            assert!(
                (command - expected).norm() < 1e-8,
                "{k}: {command} {expected}"
            );
        }
    }
}

#[test]
fn a_plan_says_what_to_do_until_it_is_over() {
    let calls = Cell::new(0);
    let task = Counted {
        calls: &calls,
        broken_from: f64::INFINITY,
        rail: 0.4,
    };
    let state = Vector4::new(0.1, 0.0, 0.3, 0.0);
    let mut control = control(task);
    control.step(&state, Elapsed::START).unwrap();
    let plan = control.plan();
    assert!((plan.seconds() - 0.75).abs() < 1e-6);
    // Halfway through a step, it expects a state in between.
    for (age, k, part) in [(0.0, 0, 0.0), (0.0625, 2, 0.5), (0.7, 28, 0.0)] {
        let (here, next) = (plan.states().column(k), plan.states().column(k + 1));
        let expected = here + (next - here) * part;
        let command = plan.command(&expected, age).unwrap();
        assert!((command[0] - plan.inputs()[k]).abs() < 2e-3, "{age}");
    }
    assert_eq!(plan.command(&state, 0.7501), None);
    assert_eq!(plan.command(&state, -0.001), None);
    assert_eq!(plan.command(&state, f32::NAN), None);
    assert_eq!(plan.command(&Vector4::repeat(f32::NAN), 0.0), None);
    // However far off it is, the command is allowed.
    let far = plan.command(&Vector4::repeat(1e6), 0.1).unwrap();
    assert!((far[0].abs() - 5.0).abs() < 1e-6);

    // Other policies never expire.
    let off = Constant::<f32, Vector4<f32>, _>::new(0.0_f32);
    assert_eq!(off.command(&state, 1e9), Some(0.0));
    let feedback = StateFeedback::new(-Matrix1::new(2.0_f32));
    let command = Policy::command(&feedback, &Vector1::new(1.0), 1e9);
    assert_eq!(command, Some(Vector1::new(2.0)));
}

/// Balances after a swing-up. The state that it gets is off by about 1° and 1 cm each time, and the motor
/// has 90 % of the force that it should have. Returns how often it fell over again in 8 s.
fn falls(
    seed: u64,
    has_feedback: bool,
    mut decide: impl FnMut(&mut Rng, &mut Follower<'_, '_>),
) -> u32 {
    let calls = Cell::new(0);
    let task = Counted {
        calls: &calls,
        broken_from: f64::INFINITY,
        rail: 0.4,
    };
    let mut control = control(task).with_passes(50);
    if !has_feedback {
        control = Mpc::new(task, DT as f32).with_passes(50);
    }
    let mut rng = Rng(seed);
    let mut world = Vector4::new(0.0, 0.0, 3.0, 0.0);
    let (mut upright, mut falls) = (0, 0);
    let mut plan = None;
    for _ in 0..320 {
        decide(
            &mut rng,
            &mut Follower {
                control: &mut control,
                world: &mut world,
                plan: &mut plan,
            },
        );
        if world[2].cos() > 0.95 {
            upright += 1;
        } else {
            falls += u32::from(upright > 20);
            upright = 0;
        }
    }
    assert!(world[0].abs() < 0.6, "{world}");
    falls
}

struct Follower<'a, 'b> {
    control: &'a mut Control<'b>,
    world: &'a mut Vector4<f64>,
    plan: &'a mut Option<Plan<f32, Counted<'b>, 4, 1, STEPS, 2>>,
}

fn seen(world: &Vector4<f64>, rng: &mut Rng) -> Vector4<f32> {
    let noise = Vector4::new(0.01, 0.05, 0.02, 0.2).map(|sigma| sigma * rng.normal());
    (world + noise).map(|x| x as f32)
}

fn turn(world: &mut Vector4<f64>, command: f32, seconds: f64) {
    let force = f64::from(command) * 0.9;
    *world = rk4(|x| rates::<f64, f64>(x, force), world, seconds);
}

/// A step of the plan at a time, as an [`Mpc`] works on its own.
fn alone(rng: &mut Rng, it: &mut Follower<'_, '_>) {
    let time = Elapsed::seconds(DT as f32);
    let input = it.control.step(&seen(it.world, rng), time).unwrap().input;
    for _ in 0..5 {
        turn(it.world, input[0], DT / 5.0);
    }
}

/// The solver is slow: each plan is only ready when the next one begins. A loop that is five times as fast
/// follows the last one meanwhile.
fn followed(rng: &mut Rng, it: &mut Follower<'_, '_>) {
    let state = seen(it.world, rng);
    let time = Elapsed::seconds(DT as f32);
    it.control.step(&state, time).unwrap();
    for i in 0..5 {
        // It was made for the state of a step ago.
        let age = (DT * (1.0 + f64::from(i) / 5.0)) as f32;
        let state = seen(it.world, rng);
        let command = it
            .plan
            .as_ref()
            .map_or_else(Vector1::zeros, |plan| plan.command(&state, age).unwrap());
        turn(it.world, command[0], DT / 5.0);
    }
    *it.plan = Some(it.control.plan());
}

/// Without feedback, a small error in the state makes the last plan useless. The solver can then find
/// another good way to stand upright: once more around.
#[test]
fn feedback_keeps_it_from_falling_over() {
    let count = |has_feedback, decide: fn(&mut Rng, &mut Follower<'_, '_>)| {
        (1..=8)
            .map(|seed| falls(seed * 7919, has_feedback, decide))
            .sum::<u32>()
    };
    let (without, with, late) = (
        count(false, alone),
        count(true, alone),
        count(true, followed),
    );
    println!("{without} without feedback, {with} with it, {late} if plans are late");
    assert!(without > 2, "it does well here, so this proves nothing");
    assert_eq!((with, late), (0, 0));
}

/// A window of readings whose model counts how often it is asked.
struct Falling<'a>(&'a Cell<u32>);

impl<S: Real> Observed<S, 2, 0, 1, 1> for Falling<'_> {
    fn next<T: Number<S>>(
        &self,
        x: &Vector2<T>,
        _: &SVector<S, 0>,
        push: &Vector2<T>,
        dt: S,
    ) -> Vector2<T> {
        self.0.set(self.0.get() + 1);
        Vector2::new(
            x[0] + x[1] * dt,
            x[1] + x[0].sin() * dt + push[0] * T::constant(0.1),
        )
    }
    fn reading<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(x[0])
    }
    fn noise(&self) -> Vector1<S> {
        Vector1::new(real(0.01))
    }
    fn excess<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(x[1] - T::one())
    }
}

#[test]
fn no_portion_of_an_estimate_is_longer_than_a_gradient() {
    const WINDOW: u32 = 8;
    let calls = Cell::new(0);
    let mut rng = Rng(5);
    let start = Estimate::new(Vector2::zeros(), Matrix2::identity());
    let mut filter = Mhe::<f32, _, 2, 0, 1, { WINDOW as usize }, 1>::new(Falling(&calls), start)
        .with_passes(300);
    for i in 0..200 {
        calls.set(0);
        let seen = Seen {
            input: SVector::zeros(),
            // Nothing fits together, and it is faster than allowed.
            reading: Some(Vector1::new(rng.normal() as f32)),
        };
        assert!(filter.begin(&seen, Elapsed::seconds(0.1)));
        assert!(calls.get() <= 3 * WINDOW, "{}", calls.get());
        // Sometimes, time is up early.
        let belief = loop {
            calls.set(0);
            if i % 3 == 0 {
                filter.wrap_up();
            }
            let belief = filter.advance();
            assert!(calls.get() <= 3 * WINDOW, "{}", calls.get());
            if let Poll::Ready(belief) = belief {
                break belief.expect("a valid reading");
            }
        };
        // The last gradient may begin at 299, and counts as three.
        assert!(belief.passes <= 302, "{belief:?}");
        assert!(belief.state.iter().all(|x| x.is_finite()));
    }
}

/// A narrow curved valley with a wall, that counts as well.
#[derive(Clone, Copy)]
struct Valley<'a>(&'a Cell<u32>);

impl<S: Real> Problem<S, 2, 1> for Valley<'_> {
    fn cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        self.0.set(self.0.get() + 1);
        (T::one() - x[0]).squared() + (x[1] - x[0].squared()).squared() * T::constant(100.0)
    }
    fn allowed(&self) -> impl Set<S, 2> {
        Range::within(real(2.0))
    }
    fn excess<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(x[0] + x[1] - T::one())
    }
    fn limit(&self, _: usize) -> Limit {
        Limit::Zero
    }
}

/// The best choice is this number.
#[derive(Clone, Copy)]
struct Toward(f64);

impl<S: Real> Problem<S, 1> for Toward {
    fn cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
        (x[0] - T::constant(self.0)).squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
}

#[test]
fn an_optimizer_takes_new_problems_and_works_in_portions() {
    let calls = Cell::new(0);
    let mut optimizer = Optimizer::<f32, _, 2, 1>::new(Valley(&calls));
    assert!(optimizer.begin(&Valley(&calls), Elapsed::START));
    let answer = loop {
        calls.set(0);
        let answer = optimizer.advance();
        assert!(calls.get() <= 1);
        if let Poll::Ready(answer) = answer {
            break answer.unwrap();
        }
    };
    assert_eq!(answer.status, Status::Solved, "{answer:?}");
    // On the wall, where x + y = 1, the valley is at x² = 1 - x.
    let x = f32::midpoint(5.0_f32.sqrt(), -1.0);
    assert!(
        (answer.choice - Vector2::new(x, 1.0 - x)).norm() < 0.02,
        "{answer:?}"
    );

    let mut moving = Optimizer::<f32, _, 1>::new(Toward(1.0));
    for target in [3.0, -2.0] {
        let answer = moving.step(&Toward(target), Elapsed::START).unwrap();
        assert!(
            (f64::from(answer.choice[0]) - target).abs() < 0.01,
            "{answer:?}"
        );
    }

    let saved = optimizer.state();
    let mut other = Optimizer::<f32, _, 2, 1>::new(Valley(&calls));
    other.restore(saved);
    let again = other.step(&Valley(&calls), Elapsed::START).unwrap();
    assert!(again.passes < answer.passes / 2, "{again:?}");
    assert_eq!(other.step(&Valley(&calls), Elapsed::seconds(-1.0)), None);
}
