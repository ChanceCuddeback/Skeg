//! Tube MPC: the size of the tube, whole runs against Clarabel, and the promise that it makes.
#![cfg(feature = "nalgebra")]

#[path = "../examples/cart_pole/model.rs"]
#[allow(dead_code, reason = "this needs only a part of it")]
mod cart_pole;
mod common;
#[path = "common/plans.rs"]
mod plans;

use core::task::Poll;

use cart_pole::SwingUp;
use common::Rng;
use plans::Answers;
use skeg::{
    Anytime, Controller, Elapsed,
    design::{DesignError, Sampled, lqr, sample},
    nalgebra::{
        Matrix1, Matrix2, RowVector2, SMatrix, SVector, Vector1, Vector2, Vector3, Vector4,
    },
    optimize::{
        Decision, Limit, Number, Plan, Status, Task,
        exact::ExactMpc,
        ilqr::Ilqr,
        linear::{LinearMpc, LinearTask},
        sets::{Ball, Both, Cone, Everything, FlatCone, HalfSpace, Range, RoundCone, Set, Shrink},
        tube::{self, Careful, Reach, Rest, Tube, TubeMpc},
    },
    real::{Real, real},
};

fn answers() -> Answers {
    Answers::read(include_str!("reference/tube.txt"))
}

/// The example of Mayne, Seron and Raković (2005).
#[test]
fn errors_reach_as_far_as_their_series_says() {
    let known = answers();
    let model = Sampled {
        transition: Matrix2::new(1.0, 1.0, 0.0, 1.0),
        input: Vector2::new(0.5, 1.0),
    };
    let gain = lqr(&model, &Matrix2::identity(), &Matrix1::new(0.01)).unwrap();
    assert!((gain - known.get::<1, 2>("mayne", "gain")).amax() < 1e-9);
    let tube = Tube::new(model, gain, Matrix2::identity() * 0.1).unwrap();
    let directions: SMatrix<f64, 2, 12> = known.get("mayne", "directions");
    let reaches: SVector<f64, 12> = known.get("mayne", "reach");
    let rough = tube.cast::<f32>();
    for (direction, right) in directions.column_iter().zip(reaches.iter()) {
        let reach = tube.reach(&direction.into_owned());
        assert!(
            reach >= right * (1.0 - 1e-12) && reach <= right * (1.0 + 2e-6),
            "{reach}"
        );
        let reach = f64::from(rough.reach(&direction.into_owned().cast()));
        assert!((reach / right - 1.0).abs() < 1e-5, "{reach}");
    }
    assert!((tube.bounds()[0] - reaches[0]).abs() < 1e-6);
}

/// Follows a run of the reference, with the same gusts. Returns how far it is off at most.
fn replay<C, const N: usize, const M: usize, const W: usize, const T: usize>(
    known: &Answers,
    name: &str,
    model: &Sampled<f64, N, M>,
    control: &mut C,
    seconds: f64,
) -> f64
where
    C: Controller<Scalar = f64, Input = SVector<f64, N>, Output = Decision<f64, M>>,
{
    let gusts: SMatrix<f64, N, W> = known.get(name, "gusts");
    let pushes: SMatrix<f64, W, T> = known.get(name, "pushes");
    let commands: SMatrix<f64, M, T> = known.get(name, "commands");
    let states: SMatrix<f64, N, T> = known.get(name, "states");
    let drift: SVector<f64, N> = known.get(name, "drift");
    let mut state: SVector<f64, N> = known.get(name, "start");
    let mut worst = 0.0_f64;
    for t in 0..T {
        let time = Elapsed::seconds(if t == 0 { 0.0 } else { seconds });
        let decision = control.step(&state, time).unwrap();
        assert_eq!(decision.status, Status::Solved, "{name} {t}");
        state = model.transition * state
            + model.input * decision.input
            + drift
            + gusts * pushes.column(t);
        worst = worst
            .max((decision.input - commands.column(t)).amax())
            .max((state - states.column(t)).amax());
    }
    worst
}

fn model<const N: usize, const M: usize>(known: &Answers, name: &str) -> Sampled<f64, N, M> {
    Sampled {
        transition: known.get(name, "a"),
        input: known.get(name, "b"),
    }
}

#[test]
fn a_cart_in_gusts_does_the_same_as_with_clarabel() {
    let known = answers();
    let model = model::<2, 1>(&known, "cart");
    let (error, effort) = (known.get("cart", "error"), known.get("cart", "effort"));
    let gain = lqr(&model, &error, &effort).unwrap();
    let tube = Tube::<f64, 2, 1, 1>::new(model, gain, known.get("cart", "gusts")).unwrap();
    let push = Range::within(1.5);
    let limits = Range::new(Vector2::new(-1.0, -0.6), Vector2::new(1.0, 0.6));
    let task = LinearTask::new(model, error, effort, push)
        .unwrap()
        .with_outputs(Matrix2::identity(), limits);
    let task = tube.tighten(&task).unwrap();
    // Not less room than necessary, and hardly more.
    let right: Vector3<f64> = known.get("cart", "limits");
    let mut edge = Vector2::repeat(9.0);
    task.limits.project(&mut edge);
    let mut most = Vector1::new(9.0);
    task.inputs.project(&mut most);
    for (ours, right) in [edge[0], edge[1], most[0]].into_iter().zip(right.iter()) {
        assert!(
            ours <= right + 1e-12 && ours > right - 1e-6,
            "{ours} {right}"
        );
    }

    let planner = ExactMpc::<f64, 2, 1, 20, 60, 2>::new(task, 0.1).unwrap();
    let mut planner = planner.with_tolerance(1e-9).with_price(1e4);
    planner.set_target(known.get("cart", "target"), Vector1::zeros());
    let control = TubeMpc::new(planner, tube, push);
    let mut plain = control;
    let off = replay::<_, 2, 1, 1, 50>(&known, "cart", &model, &mut plain, 0.1);
    println!("cart: off by {off:.1e}");
    assert!(off < 1e-5, "{off}");
    assert_eq!(plain.surprises(), 0);
    // With a backup, it is the same run, although the target is behind the wall.
    let rest = Rest::new(&task, gain).unwrap();
    let mut safe = control.with_backup(rest, 1e-6);
    let off = replay::<_, 2, 1, 1, 50>(&known, "cart", &model, &mut safe, 0.1);
    println!("with a backup: off by {off:.1e}");
    assert!(off < 1e-5, "{off}");
    assert!(safe.has_backup() && safe.surprises() == 0 && safe.rescues() == 0);
}

/// The same gusts with a tube that grows. Each plan starts from the real state.
#[test]
fn a_growing_tube_does_the_same_as_with_clarabel() {
    let known = answers();
    let model = model::<2, 1>(&known, "grow");
    let (error, effort) = (known.get("grow", "error"), known.get("grow", "effort"));
    let gain = lqr(&model, &error, &effort).unwrap();
    let tube = Tube::<f64, 2, 1, 1>::new(model, gain, known.get("grow", "gusts")).unwrap();
    let limits = Range::new(Vector2::new(-1.0, -0.6), Vector2::new(1.0, 0.6));
    let task = LinearTask::new(model, error, effort, Range::within(1.5))
        .unwrap()
        .with_outputs(Matrix2::identity(), limits);
    let mut planner = ExactMpc::<f64, 2, 1, 20, 60, 2>::new(task, 0.1).unwrap();
    planner.set_target(known.get("grow", "target"), Vector1::zeros());
    let mut control = planner
        .with_tolerance(1e-9)
        .with_price(1e4)
        .with_tube(&tube)
        .unwrap();
    let off = replay::<_, 2, 1, 1, 50>(&known, "grow", &model, &mut control, 0.1);
    println!("growing: off by {off:.1e}");
    assert!(off < 1e-5, "{off}");
    let strong = Tube::<f64, 2, 1, 1>::new(model, gain, model.input * 3.0).unwrap();
    assert!(planner.with_tube(&strong).is_err());

    // It makes no difference whether it learns about the tube before or after the cast.
    let start = Vector2::new(0.8_f32, 0.1);
    let mut before = planner.with_tube(&tube).unwrap().cast::<f32>();
    let mut after = planner.cast::<f32>().with_tube(&tube.cast()).unwrap();
    let (before, after) = (
        before.step(&start, Elapsed::START).unwrap().input,
        after.step(&start, Elapsed::START).unwrap().input,
    );
    let without = planner
        .cast::<f32>()
        .step(&start, Elapsed::START)
        .unwrap()
        .input;
    assert!((before - after).amax() < 1e-4, "{before} {after}");
    assert!((before - without).amax() > 0.01, "{before} {without}");
}

#[test]
fn a_rocket_in_wind_does_the_same_as_with_clarabel() {
    let known = answers();
    let model = model::<6, 3>(&known, "rocket");
    let (error, effort) = (known.get("rocket", "error"), known.get("rocket", "effort"));
    let gain = lqr(&model, &error, &effort).unwrap();
    let tube = Tube::<f64, 6, 3, 3>::new(model, gain, known.get("rocket", "gusts")).unwrap();
    let engine = RoundCone {
        slope: 0.4,
        radius: 16.0,
    };
    let places = SMatrix::<f64, 3, 6>::identity();
    let task = LinearTask::new(model, error, effort, engine)
        .unwrap()
        .with_outputs(places, Cone { slope: 0.8 });
    let task = tube.tighten(&task).unwrap();
    let right: Vector3<f64> = known.get("rocket", "limits");
    let ours = Vector3::new(task.limits.by[2], task.inputs.by[2], task.inputs.set.radius);
    assert!((ours - right).amax() < 1e-4, "{ours} {right}");

    let planner = LinearMpc::<f64, 6, 3, 20, 3, _, _>::new(task, 0.25).unwrap();
    let mut planner = planner.with_tolerance(1e-8).with_rounds(100_000);
    planner.set_drift(known.get("rocket", "drift"));
    planner.set_target(SVector::zeros(), known.get("rocket", "usual"));
    let mut control = TubeMpc::new(planner, tube, engine);
    let off = replay::<_, 6, 3, 3, 40>(&known, "rocket", &model, &mut control, 0.25);
    println!("rocket: off by {off:.1e}");
    assert!(off < 1e-3, "{off}");
    assert_eq!(control.surprises(), 0);
}

const DT: f64 = 0.1;

/// A cart that waits at a wall, as in the example of the module.
fn cart() -> Sampled<f64, 2, 1> {
    let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
    sample(&rates, &Vector2::new(0.0, 1.0), DT)
}

fn cart_task() -> LinearTask<f64, 2, 1, 1> {
    LinearTask::new(
        cart(),
        Matrix2::identity(),
        Matrix1::new(0.1),
        Range::within(2.0),
    )
    .unwrap()
    .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0))
}

fn cart_tube(gust: f64) -> Tube<f64, 2, 1, 1> {
    let gain = lqr(&cart(), &Matrix2::identity(), &Matrix1::new(0.1)).unwrap();
    Tube::new(cart(), gain, cart().input * gust).unwrap()
}

type Planner<S> = ExactMpc<S, 2, 1, 20, 40, 1>;
type Waiting = TubeMpc<Planner<f32>, Range<f32, 1>, f32, 2, 1, 1>;

fn planner(task: LinearTask<f64, 2, 1, 1>) -> Planner<f32> {
    let planner = Planner::<f64>::new(task, DT).unwrap().cast::<f32>();
    let mut planner = planner.with_tolerance(1e-5);
    planner.set_target(Vector2::new(1.0, 0.0), Vector1::zeros());
    planner
}

fn careful(gust: f64) -> Waiting {
    let tube = cart_tube(gust);
    let planner = planner(tube.tighten(&cart_task()).unwrap());
    TubeMpc::new(planner, tube.cast(), Range::within(2.0))
}

/// The gusts that push the cart furthest at the end: each one in the direction that still counts then.
fn worst_gusts(tube: &Tube<f64, 2, 1, 1>, steps: usize) -> Vec<f64> {
    let closed = cart().transition - cart().input * tube.gain();
    let mut along = RowVector2::new(1.0, 0.0);
    let mut gusts: Vec<f64> = (0..steps)
        .map(|_| {
            let sign = (along * cart().input)[0].signum();
            along *= closed;
            sign
        })
        .collect();
    gusts.reverse();
    gusts
}

/// The worst gusts there are bring it right to the wall, and not beyond. A planner without a tube breaks the limit.
#[test]
fn the_worst_gusts_reach_the_wall_and_no_further() {
    const GUST: f64 = 0.2;
    /// Where the cart is at most, and on average after a while.
    fn furthest(mut control: impl FnMut(&Vector2<f32>, f32) -> f32) -> (f64, f64) {
        let mut rng = Rng(8);
        let worst = worst_gusts(&cart_tube(GUST), 100);
        let mut state = Vector2::zeros();
        let (mut most, mut sum) = (0.0_f64, 0.0);
        for k in 0..700 {
            // First anything, then the worst, again and again.
            let gust = if k % 200 < 100 {
                rng.normal().clamp(-1.0, 1.0)
            } else {
                worst[k % 200 - 100]
            };
            let input = control(&state.cast(), if k == 0 { 0.0 } else { DT as f32 });
            assert!(input.abs() <= 2.0);
            state = cart().transition * state + cart().input * (f64::from(input) + GUST * gust);
            most = most.max(state[0]);
            sum += if k < 100 { 0.0 } else { state[0] / 600.0 };
        }
        (most, sum)
    }
    let mut careful = careful(GUST);
    let fixed = furthest(|x, dt| {
        let decision = careful.step(x, Elapsed::seconds(dt)).unwrap();
        assert_eq!(decision.status, Status::Solved);
        decision.input[0]
    });
    assert_eq!(careful.surprises(), 0);
    let tube = cart_tube(GUST).cast();
    let mut growing = planner(cart_task()).with_tube(&tube).unwrap();
    let grown = furthest(|x, dt| {
        let decision = growing.step(x, Elapsed::seconds(dt)).unwrap();
        assert_eq!(decision.status, Status::Solved);
        decision.input[0]
    });
    let mut careless = planner(cart_task()).with_price(1e3);
    let too_far = furthest(|x, dt| careless.step(x, Elapsed::seconds(dt)).unwrap().input[0]);
    println!("{fixed:?} with a tube, {grown:?} with one that grows, {too_far:?} without");
    assert!(fixed.0 <= 1.0 + 1e-5 && fixed.0 > 0.999, "{fixed:?}");
    assert!(grown.0 <= 1.0 + 1e-5 && grown.0 > 0.99, "{grown:?}");
    assert!(too_far.0 > 1.001, "{too_far:?}");
    // The one that grows waits closer to the wall.
    assert!(grown.1 > fixed.1, "{grown:?}");
}

/// If the planner has enough time, a backup changes nothing, however close the wall is.
#[test]
fn a_backup_that_nobody_needs_does_not_get_in_the_way() {
    const GUST: f64 = 0.2;
    let tube = cart_tube(GUST);
    let worst = worst_gusts(&tube, 50);
    let rest = Rest::new(&cart_task(), *tube.gain()).unwrap().cast();
    let grown = planner(cart_task()).with_tube(&tube.cast()).unwrap();
    let grown = TubeMpc::new(grown, tube.cast(), Range::within(2.0));
    for name in ["fixed", "growing"] {
        let plain = if name == "fixed" {
            careful(GUST)
        } else {
            grown
        };
        let mut most = 0.0_f64;
        for seed in 0..10_u64 {
            let (mut plain, mut safe) = (plain, plain.with_backup(rest, 1e-3));
            let (mut rng, mut state) = (Rng(seed + 1), Vector2::<f64>::zeros());
            for k in 0..700 {
                let gust = match (k as u64 / 50 + seed) % 4 {
                    0 => rng.normal().clamp(-1.0, 1.0),
                    1 => worst[k % 50],
                    2 => -worst[k % 50],
                    _ => rng.normal().signum(),
                };
                let time = Elapsed::seconds(if k == 0 { 0.0 } else { DT as f32 });
                let input = safe.step(&state.cast(), time).unwrap().input[0];
                let right = plain.step(&state.cast(), time).unwrap().input[0];
                assert!((input - right).abs() < 1e-5, "{name}, {k}: {input} {right}");
                state = cart().transition * state + cart().input * (f64::from(input) + GUST * gust);
                most = most.max(state[0]);
            }
            assert!(safe.has_backup() && safe.rescues() == 0 && safe.surprises() == 0);
        }
        println!("{name}: {most} m at most");
        assert!(most <= 1.0 + 1e-5 && most > 0.99, "{name}: {most}");
    }
}

/// How a cart does if its planner has hardly any time.
#[derive(Debug, Default)]
struct Starved {
    /// How far it gets in either direction.
    furthest: f64,
    rescues: u32,
    late: u32,
    /// The mean distance from where it should be, or from the closest point that is allowed.
    error: f64,
}

/// Finishes a step, with time for so many portions of work.
fn finish_within<C, const M: usize>(control: &mut C, portions: u64) -> Decision<f32, M>
where
    C: Anytime<Output = Decision<f32, M>>,
{
    let mut done = 0;
    loop {
        if done == portions {
            control.wrap_up();
        }
        done += 1;
        if let Poll::Ready(decision) = control.advance() {
            return decision.expect("an input");
        }
    }
}

/// Sends the cart from one wall to the other, in random gusts and in the worst ones. After the first plan, there is time for
/// up to `portions` of work in each step.
fn starve<P: tube::Planner<f32, 2, 1> + Copy>(
    control: TubeMpc<P, Range<f32, 1>, f32, 2, 1, 1>,
    portions: u64,
    aim: impl Fn(&mut P, f32),
) -> Starved {
    const GUST: f64 = 0.2;
    let worst = worst_gusts(&cart_tube(GUST), 40);
    let mut result = Starved::default();
    for seed in 0..20 {
        let (mut control, mut rng) = (control, Rng(seed + 1));
        let mut state = Vector2::<f64>::zeros();
        for k in 0..320 {
            // It turns around while it is fast, or waits at the wall, or goes nowhere for long.
            let target: f64 = [1.0, -1.0, 1.0, 1.0, -1.0, 0.2, -1.0, 1.0][k / 10 % 8];
            aim(control.planner_mut(), target as f32);
            let time = Elapsed::seconds(if k == 0 { 0.0 } else { DT as f32 });
            assert!(control.begin(&state.cast(), time));
            let budget = if k == 0 {
                u64::MAX
            } else {
                rng.0 % (portions + 1)
            };
            let decision = finish_within(&mut control, budget);
            result.late += u32::from(decision.status == Status::OutOfTime);
            let push = if k % 80 < 40 {
                rng.normal().clamp(-1.0, 1.0)
            } else {
                worst[k % 80 - 40] * target.signum()
            };
            let input = f64::from(decision.input[0]);
            assert!(input.abs() <= 2.0);
            state = cart().transition * state + cart().input * (input + GUST * push);
            result.furthest = result.furthest.max(state[0].abs());
            result.error += (state[0] - target).abs() / 6400.0;
        }
        result.rescues += control.rescues();
    }
    result
}

#[test]
fn a_starved_planner_breaks_no_limit() {
    let tube = cart_tube(0.2);
    let task = tube.tighten(&cart_task()).unwrap();
    let rest = Rest::new(&task, *tube.gain()).unwrap().cast::<f32>();
    let push = Range::within(2.0);
    let there = |target| Vector2::new(target, 0.0);

    let exact = |task| {
        Planner::<f64>::new(task, DT)
            .unwrap()
            .cast::<f32>()
            .with_tolerance(1e-4)
    };
    let fixed = TubeMpc::new(exact(task), tube.cast(), push);
    let growing = exact(cart_task()).with_tube(&tube.cast()).unwrap();
    let growing = TubeMpc::new(growing, tube.cast(), push);
    let spread = LinearMpc::<f64, 2, 1, 20, 1>::new(task, DT).unwrap();
    let spread = TubeMpc::new(spread.cast::<f32>().with_tolerance(1e-4), tube.cast(), push);
    let aim = |planner: &mut Planner<f32>, target| {
        planner.set_target(there(target), Vector1::zeros());
    };
    let aim_spread = |planner: &mut LinearMpc<f32, 2, 1, 20, 1>, target| {
        planner.set_target(there(target), Vector1::zeros());
    };
    let mut broken = 0.0_f64;
    for portions in [0, 1, 3, 10] {
        println!("up to {portions} portions of work:");
        let runs = [
            ("exact, fixed", starve(fixed, portions, aim), {
                starve(fixed.with_backup(rest, 1e-3), portions, aim)
            }),
            ("exact, growing", starve(growing, portions, aim), {
                starve(growing.with_backup(rest, 1e-3), portions, aim)
            }),
            ("spread, fixed", starve(spread, portions, aim_spread), {
                starve(spread.with_backup(rest, 1e-3), portions, aim_spread)
            }),
        ];
        for (name, without, with) in runs {
            println!("  {name}: {without:.3?} without, {with:.3?} with a backup");
            assert!(with.late > 500, "{name}");
            // The slack, and some rounding.
            assert!(with.furthest <= 1.0011, "{name}: {with:?}");
            broken = broken.max(without.furthest);
        }
    }
    assert!(
        broken > 1.5,
        "it is no problem without a backup either: {broken}"
    );
}

/// Lands a rocket in the worst wind. After the first plan, there is time for up to `portions` of work in each step. Returns how
/// far it gets out of its cone at most, how far from its target it ends, and the number of rescues.
fn starve_rocket(is_safe: bool, portions: u64) -> (f64, f64, u32) {
    let known = answers();
    let model = model::<6, 3>(&known, "rocket");
    let (error, effort) = (known.get("rocket", "error"), known.get("rocket", "effort"));
    let gain = lqr(&model, &error, &effort).unwrap();
    let gusts: SMatrix<f64, 6, 3> = known.get("rocket", "gusts");
    let tube = Tube::<f64, 6, 3, 3>::new(model, gain, gusts).unwrap();
    let engine = RoundCone {
        slope: 0.4,
        radius: 16.0,
    };
    let cone = Cone { slope: 0.8 };
    let task = LinearTask::new(model, error, effort, engine)
        .unwrap()
        .with_outputs(SMatrix::<f64, 3, 6>::identity(), cone);
    let task = tube.tighten(&task).unwrap();
    // A bit above the tip of the cone that is left.
    let target = SVector::from([0.0, 0.0, task.limits.by[2] + 0.5, 0.0, 0.0, 0.0]);
    let drift: SVector<f64, 6> = known.get("rocket", "drift");
    let usual: Vector3<f64> = known.get("rocket", "usual");
    let planner = LinearMpc::<f64, 6, 3, 20, 3, _, _>::new(task, 0.25).unwrap();
    let mut planner = planner.cast::<f32>().with_tolerance(1e-3);
    planner.set_drift(drift.cast());
    planner.set_target(target.cast(), usual.cast());
    let engine = RoundCone {
        slope: 0.4_f32,
        radius: 16.0,
    };
    let mut control = TubeMpc::new(planner, tube.cast(), engine);
    if is_safe {
        control = control.with_backup(Rest::new(&task, gain).unwrap().cast(), 1e-2);
    }
    let (mut worst, mut last, mut rescues) = (0.0_f64, 0.0_f64, 0);
    for seed in 0..10 {
        let (mut control, mut rng) = (control, Rng(seed + 1));
        let mut state: SVector<f64, 6> = known.get("rocket", "start");
        for k in 0..80 {
            let time = Elapsed::seconds(if k == 0 { 0.0 } else { 0.25 });
            assert!(control.begin(&state.cast(), time));
            let budget = if k == 0 {
                u64::MAX
            } else {
                rng.0 % (portions + 1)
            };
            let input = finish_within(&mut control, budget).input.cast::<f64>();
            let push = Vector3::from_fn(|_, _| rng.normal().clamp(-1.0, 1.0).signum());
            state = model.transition * state + model.input * input + drift + gusts * push;
            let place = state.fixed_rows::<3>(0).into_owned();
            let mut inside = place;
            cone.project(&mut inside);
            worst = worst.max((place - inside).norm());
        }
        last = last.max((state - target).norm());
        rescues += control.rescues();
    }
    (worst, last, rescues)
}

#[test]
fn a_starved_rocket_stays_in_its_cone() {
    for portions in [0, 1, 3] {
        let (without, with) = (
            starve_rocket(false, portions),
            starve_rocket(true, portions),
        );
        println!("up to {portions} portions: {without:.3?} without a backup, {with:.3?} with one");
        // The slack.
        assert!(with.0 <= 0.01, "{with:?}");
        if portions == 0 {
            assert!(without.0 > 0.1 && with.2 >= 10, "{without:?} {with:?}");
        }
        assert!(with.1 < 0.5, "it does not land: {with:?}");
    }
}

/// The planner of a cart breaks down at any time, close to the wall as well, and the worst gusts come right after that.
#[test]
fn an_exact_planner_may_break_down_anywhere() {
    let tube = cart_tube(0.2);
    let worst = worst_gusts(&tube, 60);
    let rest = Rest::new(&cart_task(), *tube.gain()).unwrap().cast();
    let grown = planner(cart_task()).with_tube(&tube.cast()).unwrap();
    let control = TubeMpc::new(grown, tube.cast(), Range::within(2.0)).with_backup(rest, 1e-3);
    let mut most = 0.0_f64;
    for end in 1..60 {
        let mut control = control;
        let mut state = Vector2::<f64>::zeros();
        for k in 0..end + 60 {
            if k == end {
                let nowhere = Vector2::new(f32::MAX, 0.0);
                control.planner_mut().set_target(nowhere, Vector1::zeros());
            }
            let time = Elapsed::seconds(if k == 0 { 0.0 } else { DT as f32 });
            let input = control.step(&state.cast(), time).unwrap().input[0];
            let gust = if k < end { 1.0 } else { worst[k - end] };
            state = cart().transition * state + cart().input * (f64::from(input) + 0.2 * gust);
            most = most.max(state[0]);
        }
        assert!(control.rescues() == 60 && control.surprises() == 0, "{end}");
    }
    println!("{most} m at most");
    assert!(most <= 1.0 + 1.1e-3 && most > 0.98, "{most}");
}

/// The target makes no sense for a while, so the planner has nothing at all.
#[test]
fn a_planner_that_fails_is_no_problem() {
    let tube = cart_tube(0.2);
    let task = tube.tighten(&cart_task()).unwrap();
    let rest = Rest::new(&task, *tube.gain()).unwrap().cast::<f32>();
    let planner = LinearMpc::<f64, 2, 1, 20, 1>::new(task, DT).unwrap();
    let planner = planner.cast::<f32>().with_tolerance(1e-4);
    let dt = Elapsed::seconds(DT as f32);
    let there = |target| Vector2::new(target, 0.0);
    let (a, b) = (cart().transition.cast::<f32>(), cart().input.cast::<f32>());

    let mut control =
        TubeMpc::new(planner, tube.cast(), Range::within(2.0)).with_backup(rest, 1e-3);
    control
        .planner_mut()
        .set_target(there(1.0), Vector1::zeros());
    let mut state = Vector2::zeros();
    for k in 0..200 {
        let time = if k == 0 { Elapsed::START } else { dt };
        if k == 15 {
            control
                .planner_mut()
                .set_target(there(f32::MAX), Vector1::zeros());
        }
        let decision = control
            .step(&state, time)
            .unwrap_or_else(|| panic!("no input in step {k}"));
        if k >= 15 {
            assert_eq!(decision.status, Status::Stuck, "{k}");
        }
        state = a * state + b * (decision.input.add_scalar(if k < 100 { 0.2 } else { -0.2 }));
        assert!(state[0] < 1.0, "{state}");
    }
    assert!(control.rescues() >= 185 && control.surprises() == 0);
    // It has braked, and stays there.
    assert!(state[0] > 0.0 && state[1].abs() < 0.1, "{state}");

    // The memory is all that counts.
    let mut other = control;
    let mut third = TubeMpc::new(*control.planner(), *control.tube(), Range::within(2.0))
        .with_backup(rest, 1e-3);
    third.restore(control.state());
    assert_eq!(other.step(&state, dt), third.step(&state, dt));
    assert_eq!(other.state(), third.state());

    // If steps are missed, nobody knows whether the old plan still helps.
    let mut late = control;
    assert_eq!(late.step(&state, Elapsed::seconds(5.0 * DT as f32)), None);
    assert!(!late.has_backup());
    // The next good plan is enough again.
    late.planner_mut().set_target(there(0.5), Vector1::zeros());
    assert!(late.step(&state, dt).is_some() && late.has_backup());
}

/// A gust that nobody promised is noticed, counted and answered.
#[test]
fn a_surprise_starts_a_new_plan() {
    let mut control = careful(0.2);
    let dt = Elapsed::seconds(DT as f32);
    let mut state = Vector2::new(0.0_f32, 0.0);
    assert_eq!(control.planned(), None);
    let decision = control.step(&state, Elapsed::START).unwrap();
    state = cart().transition.cast::<f32>() * state + cart().input.cast::<f32>() * decision.input;
    let decision = control.step(&state, dt).unwrap();
    assert!(control.surprises() == 0 && decision.input[0] > 0.5);
    // Something throws it back.
    state = Vector2::new(-0.5, -0.5);
    control.step(&state, dt).unwrap();
    assert_eq!(control.surprises(), 1);
    assert_eq!(control.planned(), Some(&state));
    // The memory is all that counts, and what makes no sense is not remembered.
    let before = control.state();
    assert_eq!(control.step(&Vector2::new(f32::NAN, 0.0), dt), None);
    assert_eq!(control.step(&state, Elapsed::seconds(-1.0)), None);
    assert_eq!(control.advance(), Poll::Ready(None));
    assert_eq!(control.state(), before);
    let next = Vector2::new(-0.54, -0.35);
    let first = control.step(&next, dt).unwrap();
    control.step(&Vector2::zeros(), dt).unwrap();
    assert_eq!(control.surprises(), 2);
    control.restore(before);
    assert_eq!(control.step(&next, dt), Some(first));
    assert_eq!(control.surprises(), 1);
}

/// Not every error that is as large as it can be along each axis can really happen. If it does, the input would be too
/// strong.
#[test]
fn an_input_is_never_too_strong() {
    let mut control = careful(0.2);
    let start = Vector2::new(-0.9_f32, 0.0);
    let first = control.step(&start, Elapsed::START).unwrap().input;
    let once = cart().transition.cast::<f32>() * start + cart().input.cast::<f32>() * first;
    let off = control.tube().bounds() * 0.99;
    let dt = Elapsed::seconds(DT as f32);
    let decision = control.step(&(once - off), dt).unwrap();
    let wish = control.planner().inputs()[0] + (control.tube().gain() * off)[0];
    assert!(wish > 2.01 && control.surprises() == 0, "{wish}");
    assert!((decision.input[0] - 2.0).abs() < 1e-9);
}

/// The plan moves on with the clock, also if a step was missed or a plan was not finished.
#[test]
fn it_follows_the_clock() {
    fn check<P>(mut control: TubeMpc<P, Range<f32, 1>, f32, 2, 1, 1>)
    where
        P: tube::Planner<f32, 2, 1> + Copy,
    {
        let (a, b) = (cart().transition.cast::<f32>(), cart().input.cast::<f32>());
        let start = Vector2::new(-0.5, 0.0);
        let first = control.step(&start, Elapsed::START).unwrap();
        let once = a * start + b * first.input;
        // Hardly any time has passed, so the plan is where it was.
        let mut early = control;
        early.step(&start, Elapsed::seconds(0.04)).unwrap();
        assert_eq!(early.planned(), Some(&start));
        early.step(&once, Elapsed::seconds(0.06)).unwrap();
        assert!((early.planned().unwrap() - once).amax() < 1e-6);
        assert_eq!(early.surprises(), 0);

        // Slightly off. The gain pulls it back, and the plan stays the same.
        let gust = Vector2::new(0.0005, -0.01);
        let mut pushed = control;
        let right = control.clone().step(&once, Elapsed::seconds(0.1)).unwrap();
        let back = pushed.step(&(once + gust), Elapsed::seconds(0.1)).unwrap();
        let expected = right.input - control.tube().gain() * gust;
        assert!((back.input - expected).amax() < 1e-5);
        assert!((pushed.planned().unwrap() - once).amax() < 1e-6);

        // A plan that was not finished means that a step was missed. After the end of the plan as well.
        let mut late = control;
        assert!(late.begin(&once, Elapsed::seconds(0.1)));
        assert_eq!(late.surprises(), 0);
        late.step(&once, Elapsed::seconds(0.1)).unwrap();
        assert_eq!((late.planned(), late.surprises()), (Some(&once), 1));
        late.step(&once, Elapsed::seconds(60.0)).unwrap();
        assert_eq!(late.surprises(), 2);

        // Time is up at once, and there still is an input that is allowed.
        assert!(control.begin(&once, Elapsed::seconds(0.1)));
        control.wrap_up();
        let decision = control.finish().unwrap();
        assert!(decision.status == Status::OutOfTime && decision.input[0].abs() <= 2.0);
    }
    check(careful(0.2));
    let tube = cart_tube(0.2);
    let task = tube.tighten(&cart_task()).unwrap();
    let mut planner = LinearMpc::<f64, 2, 1, 20, 1>::new(task, DT)
        .unwrap()
        .cast::<f32>();
    planner.set_target(Vector2::new(1.0, 0.0), Vector1::zeros());
    check(TubeMpc::new(planner, tube.cast(), Range::within(2.0)));
}

#[test]
fn a_tube_that_cannot_be_is_refused() {
    let gust = cart().input * 0.2;
    let none = Tube::new(cart(), SMatrix::zeros(), gust);
    assert_eq!(none, Err(DesignError::NotStable));
    let nan = Tube::new(cart(), RowVector2::new(f64::NAN, 0.0), gust);
    assert_eq!(nan, Err(DesignError::NoSolution));
    // Nothing is left between gusts that are this strong.
    assert!(cart_tube(3.0).tighten(&cart_task()).is_none());
}

/// Whatever a push does, it does not leave the original set. And at some edges there is no room to spare.
#[test]
fn a_smaller_set_leaves_room_for_every_push() {
    fn check<F: Shrink<f64, 3, Output: Set<f64, 3>>>(
        set: &F,
        pushes: &SMatrix<f64, 3, 3>,
        slack: f64,
    ) -> bool {
        let small = set
            .shrink(&|along| (along.transpose() * pushes).lp_norm(1))
            .unwrap();
        let mut is_tight = false;
        for i in 0..2000_i32 {
            let wave = |f: f64| 3.0 * (f64::from(i) * f + f).sin();
            let mut point = Vector3::new(wave(1.3), wave(2.9), wave(0.7));
            let far = point;
            small.project(&mut point);
            for corner in 0..8 {
                let signs = Vector3::from_fn(|j, _| if corner >> j & 1 == 0 { 1.0 } else { -1.0 });
                let pushed = point + pushes * signs;
                let mut nearest = pushed;
                set.project(&mut nearest);
                assert!((nearest - pushed).amax() < 1e-12, "{i}: {point}");
                // How much further it could go the way that it came from.
                if (far - point).norm() > 0.1 {
                    let out = (far - point).normalize();
                    let mut further = pushed + out * slack;
                    let wish = further;
                    set.project(&mut further);
                    is_tight |= (wish - further).norm() > 0.0;
                }
            }
        }
        is_tight
    }
    // Pushes are sums of these, each times -1 to 1.
    let pushes = SMatrix::<f64, 3, 3>::new(0.1, 0.02, 0.0, 0.0, 0.05, 0.03, 0.02, 0.0, 0.06);
    let (slope, radius, height) = (0.7, 2.0, 1.5);
    assert!(!check(&Everything, &pushes, 1.0));
    assert!(check(&Range::within(0.5), &pushes, 1e-6));
    let center = Vector3::new(0.3, 0.0, -0.2);
    check(
        &Ball {
            center,
            radius: 1.0,
        },
        &pushes,
        0.05,
    );
    assert!(check(&Cone { slope }, &pushes, 0.05));
    assert!(check(&RoundCone { slope, radius }, &pushes, 0.05));
    assert!(check(&FlatCone { slope, height }, &pushes, 0.05));
    let direction = Vector3::new(1.0, -2.0, 0.5);
    check(
        &HalfSpace {
            direction,
            most: 0.7,
        },
        &pushes,
        1e-6,
    );
    let both = Both::<_, _, 2, 1> {
        first: Cone { slope },
        rest: Range::within(0.5),
    };
    assert!(check(&both, &pushes, 0.05));
    // Each part gets the room for its own numbers: 0.02 + 0.06 for the last one.
    let small = both.shrink(&|along: &Vector3<f64>| (along.transpose() * pushes).lp_norm(1));
    let mut edge = Vector3::new(0.0, 0.0, 9.0);
    small.unwrap().project(&mut edge);
    assert!((edge[2] - 0.42).abs() < 1e-12, "{edge}");
    let strong = |along: &Vector3<f64>| along.lp_norm(1) * 2.0;
    assert!(Ball { center, radius }.shrink(&strong).is_none());
    assert!(RoundCone { slope, radius }.shrink(&strong).is_none());
    assert!(FlatCone { slope, height }.shrink(&strong).is_none());
}

const SWING: SwingUp = SwingUp {
    step: 0.025,
    force: 5.0,
    rail: 0.4,
};

/// The same, but how hard it may push depends on where it is.
#[derive(Clone, Copy)]
struct Mixed;

impl<S: Real> Task<S, 4, 1, 2> for Mixed {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        Task::<S, 4, 1, 2>::next(&SWING, x, u)
    }
    fn cost<T: Number<S>>(&self, k: usize, x: &Vector4<T>, u: &Vector1<T>) -> T {
        Task::<S, 4, 1, 2>::cost(&SWING, k, x, u)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        Task::<S, 4, 1, 2>::final_cost(&SWING, x)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(5.0))
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &Vector4<T>, u: &Vector1<T>) -> Vector2<T> {
        let c = T::constant;
        Vector2::new(x[0] - c(0.4), x[2].sin() + u[0] * c(0.3) - c(3.0))
    }
}

/// The plan of a cart and pole that is about to run into the end of the rail, with gains.
fn swing_plan() -> Plan<f64, Mixed, 4, 1, 30, 2> {
    let mut control = Ilqr::<f64, _, 4, 1, 30, 2>::new(Mixed, 0.025);
    control
        .step(&Vector4::new(0.3, 0.5, 0.4, 0.0), Elapsed::seconds(0.0))
        .unwrap();
    control
        .plan()
        .with_feedback(Vector4::new(2.0, 0.04, 2.0, 0.01), Vector1::new(0.02))
}

/// Every gust alone, as a tiny one in the real model. Together, they push as far as the plan says.
#[test]
fn gusts_reach_as_far_as_a_simulation_says() {
    let plan = swing_plan();
    let gusts = SMatrix::<f64, 4, 2>::new(0.001, 0.0, 0.03, 0.01, 0.0, 0.002, -0.02, 0.05);
    let reach = plan.reach(&gusts);
    let run = |gust: Option<(usize, SVector<f64, 4>)>| {
        let mut state = plan.states().column(0).into_owned();
        let mut inputs = SMatrix::<f64, 1, 30>::zeros();
        let mut excess = SMatrix::<f64, 2, 30>::zeros();
        for k in 0..30 {
            // The law of the plan, without its limits.
            let off = state - plan.states().column(k);
            let input = plan.inputs().column(k) - plan.gain(k).unwrap() * off;
            state = Task::<f64, 4, 1, 2>::next(&Mixed, &state, &input);
            if let Some((step, push)) = gust
                && step == k
            {
                state += push;
            }
            inputs.set_column(k, &input);
            excess.set_column(k, &Task::<f64, 4, 1, 2>::excess(&Mixed, k, &state, &input));
        }
        (inputs, excess)
    };
    let calm = run(None);
    let mut sums = (
        SMatrix::<f64, 1, 30>::zeros(),
        SMatrix::<f64, 2, 30>::zeros(),
    );
    for step in 0..30 {
        for gust in gusts.column_iter() {
            let pushed = run(Some((step, gust * 1e-5)));
            sums.0 += (pushed.0 - calm.0).abs() * 1e5;
            sums.1 += (pushed.1 - calm.1).abs() * 1e5;
        }
    }
    let off = (reach.inputs - sums.0)
        .amax()
        .max((reach.excess - sums.1).amax());
    println!("off by {off:.1e} of {:.2e}", sums.1.max());
    assert!(off < 1e-4 * sums.0.max(), "{off}");
    assert!((reach.excess - sums.1).amax() < 1e-4 * sums.1.max());
}

/// A straight cart for the nonlinear solvers.
#[derive(Clone, Copy)]
struct Straight(LinearTask<f64, 2, 1, 1>);

impl<S: Real> Task<S, 2, 1, 1> for Straight {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let (a, b, c) = (self.0.model.transition, self.0.model.input, T::constant);
        Vector2::from_fn(|i, _| x[0] * c(a[(i, 0)]) + x[1] * c(a[(i, 1)]) + u[0] * c(b[i]))
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        (x[0] - T::one()).squared() + x[1].squared() + u[0].squared() * T::constant(0.1)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        let (off, p) = (x[0] - T::one(), self.0.last);
        off.squared() * T::constant(p[(0, 0)])
            + off * x[1] * T::constant(2.0 * p[(0, 1)])
            + x[1].squared() * T::constant(p[(1, 1)])
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(2.0))
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &Vector2<T>, _: &Vector1<T>) -> Vector1<T> {
        Vector1::new(x[0] - T::one())
    }
}

/// With the same gains, the nonlinear solver leaves the same room as the exact one, and finds the same plan.
#[test]
fn a_careful_task_gives_the_plan_of_the_growing_tube() {
    let tube = cart_tube(0.2);
    let mut exact = Planner::<f64>::new(cart_task(), DT)
        .unwrap()
        .with_tolerance(1e-10)
        .with_price(1e4)
        .with_tube(&tube)
        .unwrap();
    exact.set_target(Vector2::new(1.0, 0.0), Vector1::zeros());
    let start = Vector2::new(0.2, 0.3);
    exact.step(&start, Elapsed::seconds(0.0)).unwrap();

    let task = Careful::<_, f64, 20, 1>::new(Straight(cart_task()));
    let mut control = Ilqr::<f64, _, 2, 1, 20, 1>::new(task, DT)
        .with_tolerance(1e-9)
        .with_limits(1e-9, 1e3);
    for _ in 0..3 {
        let decision = control.step(&start, Elapsed::seconds(0.0)).unwrap();
        assert_eq!(decision.status, Status::Solved);
        let plan = control.plan();
        let (inputs, states) = (*plan.inputs(), *plan.states());
        let gains = [*tube.gain(); 20];
        let task = Straight(cart_task());
        let plan = Plan::<f64, _, 2, 1, 20, 1>::new(task, DT, inputs, states, *plan.end(), gains);
        let reach = plan.unwrap().reach(&(cart().input * 0.2));
        let growth = tube.growth(&Vector2::new(1.0, 0.0)).skip(1);
        for (ours, right) in reach.excess.iter().zip(growth) {
            assert!((ours - right).abs() < 1e-14);
        }
        control.task_mut().leave_room(&reach);
    }
    let off = (control.inputs() - exact.inputs()).amax();
    println!("off by {off:.1e}");
    assert!(off < 1e-6, "{off}");
}

/// The furthest that a cart gets from the middle while it swings up its pendulum on a rail of this length. Gusts push outward,
/// or inward if they are negative.
fn furthest_swing(rail: f64, gust: f64, is_careful: bool) -> f64 {
    let swing = SwingUp { rail, ..SWING };
    let gusts = Vector4::new(0.0, gust, 0.0, gust);
    let task = Careful::<_, f32, 30, 2>::new(swing);
    let mut control = Ilqr::<f32, _, 4, 1, 30, 2>::new(task, 0.025)
        .in_real_time()
        .with_limits(0.01, 3e3);
    let mut state = Vector4::new(0.0, 0.0, 3.1, 0.0);
    let mut most = 0.0_f64;
    for k in 0..400 {
        let time = Elapsed::seconds(if k == 0 { 0.0 } else { 0.025 });
        let input = control.step(&state.cast(), time).unwrap().input;
        if is_careful {
            let weights = Vector4::new(2.0, 0.04, 2.0, 0.01);
            let plan = control.plan().with_feedback(weights, Vector1::new(0.02));
            control.task_mut().leave_room(&plan.reach(&gusts.cast()));
        }
        state =
            Task::<f64, 4, 1, 2>::next(&swing, &state, &input.cast()) + gusts * state[0].signum();
        most = most.max(state[0].abs());
    }
    most
}

/// On short rails, with a single round for each plan, it cannot promise anything. But it goes too far less often, and less far.
#[test]
fn a_careful_swing_up_stays_closer_to_the_rail() {
    let mut runs = Vec::new();
    for rail in [0.2, 0.25, 0.3, 0.35] {
        for gust in [0.01, -0.01, 0.02, -0.02, 0.04, -0.04] {
            let over = |is_careful| (furthest_swing(rail, gust, is_careful) - rail).max(0.0);
            runs.push(Vector2::new(over(true), over(false)));
        }
    }
    let mean = runs.iter().sum::<Vector2<f64>>() / runs.len() as f64;
    let most = runs
        .iter()
        .fold(Vector2::zeros(), |most, run| run.sup(&most));
    println!("too far by {mean:.4?} on average and {most:.4?} at most, if careful and if not");
    assert!(mean[0] < 0.4 * mean[1] && most[0] < 0.4 * most[1]);
}

/// The tip of a cone moves up for all sides together, and something that must be 0 has no room.
#[test]
fn each_kind_of_limit_gets_its_room() {
    #[derive(Clone, Copy)]
    struct Kinds;
    impl<S: Real> Task<S, 1, 1, 5> for Kinds {
        fn next<T: Number<S>>(&self, x: &Vector1<T>, _: &Vector1<T>) -> Vector1<T> {
            *x
        }
        fn cost<T: Number<S>>(&self, _: usize, _: &Vector1<T>, u: &Vector1<T>) -> T {
            u[0].squared()
        }
        fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
            x[0].squared()
        }
        fn allowed(&self) -> impl Set<S, 1> {
            Everything
        }
        fn limit(&self, row: usize) -> Limit {
            let cone = [Limit::Side, Limit::Side, Limit::Axis];
            [Limit::NotAbove, cone[0], cone[1], cone[2], Limit::Zero][row]
        }
    }
    let mut task = Careful::<_, f64, 2, 5>::new(Kinds);
    let mut reach = Reach::<f64, 1, 2, 5>::none();
    let step = SVector::from([0.1, 3.0, 4.0, 0.5, 7.0]);
    reach.excess.set_column(1, &step);
    task.leave_room(&reach);
    let zero = Vector1::new(0.0);
    let room = |task: &Careful<Kinds, f64, 2, 5>, k| task.excess(k, &zero, &zero);
    assert_eq!(room(&task, 0), SVector::from([0.0; 5]));
    let right = SVector::from([0.1, 0.0, 0.0, -5.5, 0.0]);
    assert_eq!(room(&task, 1), right);
    reach.excess[(0, 0)] = f64::NAN;
    task.leave_room(&reach);
    assert_eq!(room(&task, 1), right);
    assert_eq!(room(&task, 0), SVector::from([0.0; 5]));
}
