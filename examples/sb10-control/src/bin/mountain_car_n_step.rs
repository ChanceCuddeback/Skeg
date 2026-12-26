//! n-step semi-gradient SARSA on the mountain car (S&B Figs. 10.3 and 10.4).
//!
//! * **Left** (Fig. 10.3): one-step against 8-step SARSA. The longer target carries the
//!   cost of a detour back over 8 steps at once. The first ten episodes are spent
//!   exploring and are about equally long; after that `n = 8` is clearly ahead, and one
//!   step slowly closes the gap.
//! * **Right** (Fig. 10.4): steps per episode over the first 50 episodes against the step
//!   size. The larger `n`, the smaller the best step size. An intermediate `n` is best,
//!   but not by much once every `n` has its own step size.
//!
//! Run: `cargo run --release -p sb10-control --bin mountain_car_n_step`

use sb10_control::{learning_curve, mean};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};

/// Runs per curve on the left, and per point on the right.
const RUNS: u64 = 50;
const SWEEP_RUNS: u64 = 50;
/// Points above this are left off the plot (as in the book).
const Y_MAX: f64 = 300.0;

fn main() -> anyhow::Result<()> {
    let x: Vec<f64> = (1..=500).map(f64::from).collect();
    let mut left = LinePlot::new()
        .title("Learning curves")
        .x_label("episode")
        .y_label("steps per episode")
        .log_y(true)
        .y_range(100.0, 1000.0);
    println!("Steps per episode, mean of {RUNS} runs:");
    for (n, alpha) in [(1, 0.5), (8, 0.3)] {
        let steps = learning_curve(n, alpha, 500, RUNS);
        println!(
            "  n = {n}, α = {alpha}/8: {:.0} in episode 1, {:.0} over episodes 2–10, {:.0} over 11–50, {:.0} over the last 50",
            steps[0],
            mean(&steps[1..10]),
            mean(&steps[10..50]),
            mean(&steps[450..])
        );
        left = left.series(Series::line(&x, &steps).label(format!("n = {n}, α = {alpha}/8")));
    }

    let mut right = LinePlot::new()
        .title("First 50 episodes")
        .x_label("α × number of tilings (8)")
        .y_label("steps per episode")
        .x_range(0.0, 2.0)
        .y_range(210.0, Y_MAX);
    println!("\nMean over the first 50 episodes and {SWEEP_RUNS} runs:");
    let sweeps: [(usize, &[f64]); 5] = [
        (1, &[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6]),
        (2, &[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4]),
        (4, &[0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2]),
        (8, &[0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
        (16, &[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]),
    ];
    for (k, (n, alphas)) in sweeps.into_iter().enumerate() {
        let points: Vec<(f64, f64)> = alphas
            .iter()
            .map(|&alpha| (alpha, mean(&learning_curve(n, alpha, 50, SWEEP_RUNS))))
            .collect();
        let (alpha, least) = points
            .iter()
            .copied()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("several step sizes");
        println!("  n = {n:<2} best {least:.0} steps at α = {alpha}/8");
        let (xs, ys): (Vec<f64>, Vec<f64>) = points.into_iter().filter(|p| p.1 <= Y_MAX).unzip();
        let color = Colormap::Viridis.color(0.22 * k as f64);
        right = right.series(
            Series::line(&xs, &ys)
                .label(format!("n = {n}"))
                .color(color),
        );
    }
    let path = skeg_lab_examples::output_path("sb10", "mountain_car_n_step.png");
    Figure::new(1, 2).panel(left).panel(right).save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
