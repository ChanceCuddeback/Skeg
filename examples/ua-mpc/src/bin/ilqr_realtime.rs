//! A pendulum on a cart that is planned anew every 25 ms, with a single round of iterative LQR each time.
//!
//! Own experiment, on the section on model-predictive control of the notes. The planner is `Ilqr` in `f32` with
//! 30 steps, as it would run on a chip, next to `Mpc` with the same task. Neither knows the truth: the real cart
//! is 10 % heavier than the model says, the real pendulum is 10 % heavier and shorter, and there is 50 % more
//! friction. After 5 s, somebody pushes both.
//!
//! `ilqr_realtime.png`:
//!
//! * Top left: the angle. Both swing it up and catch it after the push.
//! * Top right: where the cart is. The rail ends at 0.4 m. No planner knows how wrong its model is, so it can go
//!   over by some centimeters.
//! * Bottom left: how long each step took to compute on this computer, on a logarithmic scale. A round of iLQR
//!   takes the same time whatever happens. `Mpc` takes longest just when something happens.
//! * Bottom right: how much the whole run cost against the longest computing time of a step, for different
//!   limits on the computing. Each point is a mean over 40 runs with other starts and pushes. Better is down and to
//!   the left. Costs only compare if the rail is respected as well, so see the table that it prints.
//!
//! The times are the least of 5 tries for each step, so that they show the work and not what else this
//! computer does.
//!
//! Run: `cargo run --release -p ua-mpc --bin ilqr_realtime`

// The model that the planners believe in.
#[path = "../../../../crates/skeg/examples/cart_pole/model.rs"]
mod model;

use std::{hint::black_box, time::Instant};

use model::SwingUp;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Vector1, Vector4},
    optimize::{Decision, Mpc, Task, ilqr::Ilqr},
    sim::rk4,
};
use skeg_lab_plot::{Figure, LinePlot, Series};

/// The time between two plans in s.
const STEP: f32 = 0.025;
const AHEAD: usize = 30;
const RUNS: u64 = 40;
/// How long a run is, in steps.
const LENGTH: usize = 400;
const TASK: SwingUp = SwingUp {
    step: STEP as f64,
    force: 5.0,
    rail: 0.4,
};

/// How the real one moves. Compare `rates` in `model.rs`.
fn truth(x: &Vector4<f64>, force: f64) -> Vector4<f64> {
    let (cart, pendulum, length, friction, gravity) = (0.55, 0.11, 0.27, 0.15, 9.81);
    let (sin, cos) = x[2].sin_cos();
    let pull = (x[3] * x[3] * length - cos * gravity) * sin * pendulum;
    let speeding = (force - x[1] * friction + pull) / (sin * sin * pendulum + cart);
    Vector4::new(
        x[1],
        speeding,
        x[3],
        (sin * gravity - speeding * cos) / length,
    )
}

/// Where a run starts, and what happens to it.
struct Scene {
    start: Vector4<f64>,
    push: Vector4<f64>,
    /// The step at which it is pushed.
    at: usize,
}

struct Run {
    states: Vec<Vector4<f64>>,
    cost: f64,
    /// For each step, in µs.
    times: Vec<f64>,
}

impl Run {
    fn furthest(&self) -> f64 {
        self.states.iter().fold(0.0, |most, x| most.max(x[0].abs()))
    }

    fn is_up(&self) -> bool {
        self.states.last().is_some_and(|x| x[2].cos() > 0.99)
    }
}

/// Lets a planner control the real one. Computes each step `tries` times, and counts the fastest.
fn run<C>(mut control: C, scene: &Scene, tries: usize) -> Run
where
    C: Controller<Scalar = f32, Input = Vector4<f32>, Output = Decision<f32, 1>> + Clone,
{
    let mut x = scene.start;
    let mut run = Run {
        states: Vec::new(),
        cost: 0.0,
        times: Vec::new(),
    };
    for i in 0..LENGTH {
        if i == scene.at {
            x += scene.push;
        }
        run.states.push(x);
        let seen = x.map(|x| x as f32);
        let time = Elapsed::seconds(if i == 0 { 0.0 } else { STEP });
        let before = control.clone();
        let mut fastest = f64::INFINITY;
        let mut force = 0.0;
        for _ in 0..tries {
            control.clone_from(&before);
            let start = Instant::now();
            let decision = black_box(&mut control).step(black_box(&seen), time);
            fastest = fastest.min(start.elapsed().as_secs_f64() * 1e6);
            force = f64::from(decision.expect("a valid state").input[0]);
        }
        run.times.push(fastest);
        run.cost += Task::<f64, 4, 1, 2>::cost(&TASK, 0, &x, &Vector1::new(force));
        for _ in 0..5 {
            x = rk4(|x| truth(x, force), &x, f64::from(STEP) / 5.0);
        }
    }
    run
}

fn scenes() -> Vec<Scene> {
    let mut rng = StdRng::seed_from_u64(1);
    let mut around = |size: f64| rng.random_range(-size..size);
    (0..RUNS)
        .map(|_| Scene {
            start: Vector4::new(around(0.1), around(0.3), 3.0 + around(0.3), around(2.0)),
            push: Vector4::new(0.0, around(1.0), 0.0, around(6.0)),
            at: (200.0 + around(50.0)) as usize,
        })
        .collect()
}

/// The middle one and the largest.
fn summary(mut values: Vec<f64>) -> (f64, f64) {
    values.sort_by(f64::total_cmp);
    (values[values.len() / 2], values[values.len() - 1])
}

/// Prints a line of the table. Returns the longest computing time in one run, and the mean cost of all.
fn compare<C>(name: &str, control: &C) -> (f64, f64)
where
    C: Controller<Scalar = f32, Input = Vector4<f32>, Output = Decision<f32, 1>> + Clone,
{
    let runs: Vec<Run> = scenes()
        .iter()
        .map(|scene| run(control.clone(), scene, 1))
        .collect();
    let (median, longest) = summary(run(control.clone(), &show(), 5).times);
    let mean = runs.iter().map(|run| run.cost).sum::<f64>() / runs.len() as f64;
    let count = |what: fn(&Run) -> bool| runs.iter().filter(|run| what(run)).count();
    println!(
        "{name:26} {median:7.0} {longest:7.0} {mean:7.1} {:8} {:8}",
        count(|run| run.furthest() > 0.45),
        count(|run| !run.is_up()),
    );
    (longest, mean)
}

/// The run in the figure.
fn show() -> Scene {
    Scene {
        start: Vector4::new(0.0, 0.0, 3.0, 0.0),
        push: Vector4::new(0.0, 0.5, 0.0, 5.0),
        at: 200,
    }
}

fn ilqr(weight: f32) -> Ilqr<f32, SwingUp, 4, 1, AHEAD, 2> {
    Ilqr::new(TASK, STEP).with_limits(0.01, weight)
}

fn mpc(weight: f32) -> Mpc<f32, SwingUp, 4, 1, AHEAD, 2> {
    // As its documentation recommends, with the weights of the cost.
    Mpc::new(TASK, STEP)
        .with_limits(0.01, weight)
        .with_feedback(Vector4::new(2.0, 0.04, 2.0, 0.01), Vector1::new(0.02))
}

fn main() -> anyhow::Result<()> {
    println!(
        "Memory: Ilqr {} bytes, Mpc {} bytes",
        size_of_val(&ilqr(1e3)),
        size_of_val(&mpc(1e3))
    );
    println!(
        "{RUNS} runs of {} s. Times in µs.",
        LENGTH as f64 * f64::from(STEP)
    );
    println!("                            median longest    cost off rail   fallen");
    let mut points: [Vec<(f64, f64)>; 2] = [Vec::new(), Vec::new()];
    for weight in [1e3, 3e3] {
        println!("Limits with a weight of {weight}:");
        let rt = compare("Ilqr, 1 round", &ilqr(weight).in_real_time());
        let mut line = vec![rt];
        for rounds in [2, 5, 50] {
            let control = ilqr(weight).with_iterations(rounds);
            line.push(compare(&format!("Ilqr, {rounds} rounds"), &control));
        }
        let mut other = Vec::new();
        for passes in [10, 25, 50, 100, 300] {
            let control = mpc(weight).with_passes(passes);
            other.push(compare(&format!("Mpc, {passes} passes"), &control));
        }
        points = [line, other];
    }
    compare(
        "Ilqr with bends, 1 round",
        &ilqr(3e3).in_real_time().with_bends(),
    );

    let seconds: Vec<f64> = (0..LENGTH).map(|i| i as f64 * f64::from(STEP)).collect();
    let plot = |title: &str, unit: &str| {
        LinePlot::new()
            .title(title)
            .x_label("time in s")
            .y_label(unit)
    };
    let mut angle = plot("Angle from upright", "rad").y_range(-4.0, 10.0);
    let mut place = plot("Position on the rail", "m").y_range(-0.6, 0.9);
    let mut times = plot("Computing time per step", "µs")
        .log_y(true)
        .y_range(10.0, 1e4);
    let (one, many) = (
        run(ilqr(3e3).in_real_time(), &show(), 5),
        run(mpc(3e3).with_passes(50), &show(), 5),
    );
    for (name, run) in [("Ilqr, 1 round", &one), ("Mpc, 50 passes", &many)] {
        let row = |i: usize| -> Vec<f64> { run.states.iter().map(|x| x[i]).collect() };
        angle = angle.series(Series::line(&seconds, &row(2)).label(name));
        place = place.series(Series::line(&seconds, &row(0)).label(name));
        times = times.series(Series::line(&seconds, &run.times).label(name));
        println!(
            "In the figure, {name}: cost {:.1}, at most {:.2} m away",
            run.cost,
            run.furthest()
        );
    }
    let mut trade = LinePlot::new()
        .title("Cost of a run against computing time")
        .x_label("longest step in µs")
        .y_label("mean cost")
        .log_x(true);
    for (name, points) in [("Ilqr", &points[0]), ("Mpc", &points[1])] {
        let (x, y): (Vec<f64>, Vec<f64>) = points.iter().copied().unzip();
        trade = trade.series(Series::line(&x, &y).label(name));
    }
    let path = skeg_lab_examples::output_path("ua-mpc", "ilqr_realtime.png");
    Figure::new(2, 2)
        .panel_size(620, 420)
        .panel(angle)
        .panel(place)
        .panel(times)
        .panel(trade)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
