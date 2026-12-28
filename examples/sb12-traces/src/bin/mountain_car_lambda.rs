//! SARSA(λ) with tile coding and replacing traces on the mountain car
//! (Sutton & Barto Fig. 12.10, and the mountain-car part of Fig. 12.14).
//!
//! * **left**: steps per episode, averaged over the first 50 episodes, against the step
//!   size (times the number of tilings, 8) for several λ. Lower is better.
//! * **right**: the best step size of every λ. One-step SARSA (`λ = 0`) is
//!   clearly the slowest to learn, λ around 0.96 is best, and at `λ = 0.99` the
//!   curve turns up again and large step sizes fail altogether.
//!
//! The trace of a mountain-car episode is worth having because all rewards are −1 and
//! the first episodes are long: with λ > 0 one episode informs every state it passed.
//!
//! Setup: 8 tilings of 8 × 8 tiles, γ = 1, ε = 0 (the zero initial values are optimistic
//! and make the car explore). Episodes are cut off after 5000 steps, without treating
//! the last state as terminal. The tilings differ from the book's software (which
//! hashes its tiles), so compare shapes, not digits.
//!
//! Run: `cargo run --release -p sb12-traces --bin mountain_car_lambda`

use sb12_traces::{CUTOFF, Sweep, TILINGS, mountain_car_steps};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::traces::{LinearTrace, TdLambda};

const RUNS: u64 = 60;
const EPISODES: usize = 50;
/// Curves leave the plot above this many steps per episode.
const Y_MAX: f64 = 340.0;
const LAMBDAS: [f64; 7] = [0.0, 0.68, 0.84, 0.92, 0.96, 0.98, 0.99];

fn main() -> anyhow::Result<()> {
    let steps: Vec<f64> = (1..=9).map(|i| 0.2 * f64::from(i)).collect();
    let mut left = LinePlot::new()
        .title("SARSA(λ), replacing traces")
        .x_label("α × number of tilings")
        .y_label("Steps per episode, first 50 episodes")
        .x_range(0.0, 2.4)
        .y_range(150.0, Y_MAX);
    let mut best = Vec::new();
    println!("Steps per episode at the best step size ({RUNS} runs of {EPISODES} episodes):");
    for (i, lambda) in LAMBDAS.into_iter().enumerate() {
        let mut errors = Vec::new();
        let sweep = Sweep::run(&steps, Y_MAX, |x| {
            let learner = |w| {
                TdLambda::new(w, x / TILINGS as f64, LinearTrace::Replacing).with_cutoff(CUTOFF)
            };
            let (mean, error) = mountain_car_steps(learner, lambda, EPISODES, RUNS);
            errors.push(error);
            mean
        });
        let (x, y) = sweep.best();
        let k = sweep.x.iter().position(|&v| v >= x).unwrap_or(0);
        println!(
            "  λ = {lambda:<4}  {y:.0} ± {:.0} at α = {x:.1}/8",
            errors[k]
        );
        best.push(y);
        let rank = i as f64 / (LAMBDAS.len() - 1) as f64;
        left = left.series(sweep.series(rank, Y_MAX).label(format!("λ = {lambda}")));
    }
    let right = LinePlot::new()
        .title("Best step size for every λ")
        .x_label("λ")
        .y_label("Steps per episode, first 50 episodes")
        .x_range(-0.02, 1.02)
        .series(Series::line(&LAMBDAS, &best))
        .series(Series::points(&LAMBDAS, &best));

    let path = skeg_lab_examples::output_path("sb12", "mountain_car_lambda.png");
    Figure::new(1, 2)
        .panel_size(640, 500)
        .panel(left)
        .panel(right)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
