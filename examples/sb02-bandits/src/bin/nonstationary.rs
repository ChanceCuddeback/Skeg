//! Tracking arms that change (Sutton & Barto, Exercise 2.5).
//!
//! All ten true means start at 0 and then take independent random-walk steps of
//! standard deviation 0.01 after every pull. Two ε-greedy agents (ε = 0.1) differ
//! only in how they average: by sample average, or with a constant α = 0.1.
//!
//! What to look at: the sample average gives a reward from long ago the same
//! weight as the latest one, so its estimates react more and more slowly, and
//! its share of best arms stops improving. The constant step size forgets the
//! past and keeps up. The dashed line is the mean of the best arm: the expected
//! maximum of ten random walks, 1.539 · 0.01 √t.
//!
//! Run: `cargo run --release -p sb02-bandits --bin nonstationary`

use sb02_bandits::{
    ARMS, Curve, average_curve, epsilon_greedy, mean, print_tail, print_tail_header, save,
    step_panel,
};
use skeg_lab_plot::{Figure, PALETTE, Series};
use skeg_lab_rl::bandit::{GaussianBandit, StepSize};

const TASKS: u64 = 2000;
const STEPS: usize = 10_000;
/// The curves are averaged over blocks of this many steps, to thin the plot.
const BLOCK: usize = 20;
/// Expected maximum of ten independent standard normal variables.
const MAX_OF_TEN: f64 = 1.5388;

fn main() -> anyhow::Result<()> {
    let settings = [
        ("sample average", StepSize::SampleAverage),
        ("constant α = 0.1", StepSize::Constant(0.1)),
    ];
    print_tail_header(TASKS, STEPS);
    let curves: Vec<(&str, Curve)> = settings
        .into_iter()
        .map(|(name, step)| {
            let curve = average_curve(
                TASKS,
                STEPS,
                |_| GaussianBandit::new(vec![0.0; ARMS]).with_drift(0.01),
                || epsilon_greedy(0.1, 0.0, step),
            );
            print_tail(name, &curve);
            (name, curve)
        })
        .collect();

    let mut reward = step_panel("Average reward", "Reward", [])
        .x_range(0.0, STEPS as f64)
        .y_range(0.0, 2.0);
    let mut optimal = step_panel("Best arm chosen", "% of tasks", [])
        .x_range(0.0, STEPS as f64)
        .y_range(0.0, 100.0);
    let steps: Vec<f64> = (0..STEPS / BLOCK)
        .map(|b| (b as f64 + 0.5) * BLOCK as f64)
        .collect();
    let thin = |y: &[f64]| y.chunks(BLOCK).map(mean).collect::<Vec<f64>>();
    for (name, c) in &curves {
        reward = reward.series(Series::line(&steps, &thin(&c.reward)).label(*name));
        optimal = optimal.series(Series::line(&steps, &thin(&c.optimal)).label(*name));
    }
    let best: Vec<f64> = steps.iter().map(|t| MAX_OF_TEN * 0.01 * t.sqrt()).collect();
    println!(
        "{:<34} {:>6.3}",
        "best arm (exact)",
        mean(&best[best.len() * 9 / 10..])
    );
    reward = reward.series(
        Series::line(&steps, &best)
            .label("mean of the best arm")
            .color(PALETTE[2])
            .dashed(),
    );
    let figure = Figure::new(1, 2)
        .panel_size(640, 440)
        .panel(reward)
        .panel(optimal);
    save(&figure, "nonstationary")
}
