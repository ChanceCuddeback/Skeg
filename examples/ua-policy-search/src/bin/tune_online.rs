//! Improves a PID controller trial by trial on the running machine (own experiment for the notes' section "Weight
//! Perturbation with an Estimated Baseline").
//!
//! A slide has to move by 10 cm. Its gains were worked out for 1 kg and a motor that reacts at once. The real one weighs
//! 1.8 kg, its motor takes 60 ms, a weight pulls on it, and that, the friction and a noisy encoder make each trial
//! different. After each trial of 3 s, `skeg::tune::Tuner` gets one number, its cost, and changes the three gains a
//! little. It knows nothing else.
//!
//! * Top left: the cost of each trial, and what the present gains cost on average. The dashed line is the best that a
//!   search found that knows the average cost of any gains, and also starts from the first ones.
//! * Top right: the gains, divided by the first ones.
//! * Bottom: how the slide moves with the first gains and with the last ones, and the force that takes.
//!
//! Run: `cargo run --release -p ua-policy-search --bin tune_online`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_optimal::{
    nalgebra::Vector3,
    policy_search::Perturbation,
    skeg::{
        Controller, Elapsed,
        pid::{Gains, Pid, Tracking},
        tune::Tuner,
    },
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_policy_search::save;

const DT: f64 = 0.01;
const STEPS: usize = 300;
const TARGET: f64 = 0.1;
const TRIALS: usize = 600;

/// What one trial looked like.
struct Trial {
    cost: f64,
    position: Vec<f64>,
    force: Vec<f64>,
}

/// Moves the real slide to its target once.
fn experiment(gains: &Vector3<f32>, rng: &mut StdRng) -> Trial {
    let gains = Gains {
        proportional: gains[0],
        integral: gains[1],
        derivative: gains[2],
    };
    let mut pid = Pid::new(gains, -20.0, 20.0).with_smoothing(0.02);
    let (mass, reaction) = (1.8, 0.06);
    let (mut position, mut speed, mut force) = (0.0, 0.0, 0.0);
    let mut trial = Trial {
        cost: 0.0,
        position: Vec::new(),
        force: Vec::new(),
    };
    // The friction and the weight are never quite the same.
    let friction = (1.5 + Perturbation::Gaussian.sample(0.6, rng)).max(0.0);
    let pull = 2.0 + Perturbation::Gaussian.sample(0.6, rng);
    for _ in 0..STEPS {
        let measured = position + Perturbation::Gaussian.sample(2e-4, rng);
        let reading = Tracking {
            target: TARGET as f32,
            measured: measured as f32,
        };
        // An encoder never reads NaN, so there is always a command. If not, there is no force.
        let command = pid
            .step(&reading, Elapsed::seconds(DT as f32))
            .unwrap_or(0.0);
        // Ten short steps, because friction changes with the sign of the speed.
        for _ in 0..10 {
            let dt = DT / 10.0;
            force += (f64::from(command) - force) * dt / reaction;
            let grip = friction * (speed * 200.0_f64).tanh();
            speed += (force - pull - grip - 2.0 * speed) / mass * dt;
            position += speed * dt;
        }
        // Per second: the error in cm, and a bit for the work of the motor beyond holding the weight.
        let (error, work) = ((position - TARGET) * 100.0, force - pull);
        trial.cost += DT * (error * error + 0.02 * work * work);
        trial.position.push(position * 100.0);
        trial.force.push(force);
    }
    trial
}

/// The average cost over 40 trials, the same ones each time.
fn average(gains: &Vector3<f32>) -> f64 {
    (0..40)
        .map(|seed| experiment(gains, &mut StdRng::seed_from_u64(1000 + seed)).cost)
        .sum::<f64>()
        / 40.0
}

/// The best gains, by trying neighbors in all directions with smaller and smaller steps.
fn compass(mut best: Vector3<f32>, low: &Vector3<f32>, high: &Vector3<f32>) -> (Vector3<f32>, f64) {
    let mut lowest = average(&best);
    let mut factor = 1.3_f32;
    while factor > 1.005 {
        let mut is_better = false;
        for i in 0..3 {
            for factor in [factor, 1.0 / factor] {
                let mut next = best;
                next[i] = (next[i] * factor).clamp(low[i], high[i]);
                let cost = average(&next);
                if cost < lowest {
                    (best, lowest, is_better) = (next, cost, true);
                }
            }
        }
        if !is_better {
            factor = factor.sqrt();
        }
    }
    (best, lowest)
}

fn main() -> anyhow::Result<()> {
    // For 1 kg and a motor that reacts at once, these put all poles at -6 per second.
    let first = Vector3::new(108.0_f32, 216.0, 16.0);
    let (low, high) = (
        Vector3::new(20.0, 20.0, 5.0),
        Vector3::new(300.0, 400.0, 60.0),
    );
    let mut tuner = Tuner::new(first, Vector3::new(5.0, 15.0, 1.0), RATE).within(low, high);

    let mut rng = StdRng::seed_from_u64(3);
    let (mut costs, mut truth, mut gains) = (Vec::new(), Vec::new(), Vec::new());
    for trial in 0..=TRIALS {
        gains.push(tuner.best());
        if trial % 20 == 0 {
            truth.push(average(&tuner.best()));
        }
        let cost = experiment(&tuner.trial(), &mut rng).cost;
        costs.push(cost);
        anyhow::ensure!(tuner.learn(cost as f32).is_some(), "the cost is a number");
    }
    let last = tuner.best();
    let (best, lowest) = compass(first, &low, &high);
    println!("                 P      I      D   average cost");
    for (name, gains) in [
        ("first gains", first),
        ("after 600 trials", last),
        ("best", best),
    ] {
        println!(
            "{name:<16} {:>5.1} {:>6.1} {:>5.1} {:>8.3}",
            gains[0],
            gains[1],
            gains[2],
            average(&gains)
        );
    }
    let highest = costs.iter().copied().fold(0.0, f64::max);
    println!("The most that a trial cost on the way: {highest:.2}");

    let trials: Vec<f64> = (0..=TRIALS).map(|trial| trial as f64).collect();
    let some: Vec<f64> = trials.iter().copied().step_by(20).collect();
    let learning = LinePlot::new()
        .title("What a trial costs")
        .x_label("trial")
        .y_label("cost")
        .y_range(0.0, highest * 1.25)
        .series(Series::points(&trials, &costs).width(2).label("each trial"))
        .series(
            Series::line(&some, &truth)
                .width(3)
                .label("present gains, on average"),
        )
        .series(
            Series::line(&[0.0, TRIALS as f64], &[lowest, lowest])
                .dashed()
                .label("best gains"),
        );
    let mut paths = LinePlot::new()
        .title("Gains")
        .x_label("trial")
        .y_label("compared to the first")
        .y_range(0.0, 4.5);
    for (i, name) in ["proportional", "integral", "derivative"]
        .into_iter()
        .enumerate()
    {
        let gain: Vec<f64> = gains
            .iter()
            .map(|gain| f64::from(gain[i] / first[i]))
            .collect();
        paths = paths.series(Series::line(&trials, &gain).label(name));
    }
    let time: Vec<f64> = (1..=STEPS).map(|step| step as f64 * DT).collect();
    let mut moves = LinePlot::new()
        .title("A move")
        .x_label("time (s)")
        .y_label("position (cm)")
        .y_range(0.0, 25.0);
    let mut forces = LinePlot::new()
        .title("The force behind it")
        .x_label("time (s)")
        .y_label("force (N)")
        .y_range(-15.0, 25.0);
    for (name, gains) in [
        ("first gains", first),
        ("last gains", last),
        ("best gains", best),
    ] {
        let trial = experiment(&gains, &mut StdRng::seed_from_u64(77));
        moves = moves.series(Series::line(&time, &trial.position).label(name));
        forces = forces.series(Series::line(&time, &trial.force).label(name));
    }
    let figure = Figure::new(2, 2)
        .panel_size(680, 440)
        .panel(learning)
        .panel(paths)
        .panel(moves)
        .panel(forces);
    save(&figure, "tune_online")
}

/// How far to move, in sizes, for a trial that costs 1 more than usual.
const RATE: f32 = 0.5;
