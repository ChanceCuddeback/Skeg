//! The online λ-return algorithm on the 19-state random walk, and true online
//! TD(λ), which computes the same thing (Sutton & Barto Fig. 12.8).
//!
//! The curves are the RMS error at the end of each episode, averaged over the first
//! 10 episodes and 100 runs, against the step size α:
//!
//! * **left, dots**: the online λ-return algorithm, which redoes every update of the
//!   episode at every step. **Left, lines**: true online TD(λ), at the cost of
//!   ordinary TD(λ). The dots lie on the lines; the program also prints the
//!   largest difference between the two weight vectors at the end of any episode.
//! * **right**: TD(λ) with accumulating traces on the same walks (Fig. 12.6). It
//!   follows the left panel while α is small, and blows up when both α and λ are
//!   large. True online TD(λ) degrades much more slowly there, except at λ = 1.
//!
//! The features are one-hot, so this is a table; the learners do not know that.
//!
//! Run: `cargo run --release -p sb12-traces --bin true_online_random_walk`

use rand::{SeedableRng, rngs::StdRng};
use sb12_traces::Sweep;
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use skeg_lab_rl::RandomWalk;
use skeg_lab_rl::features::OneHot;
use skeg_lab_rl::traces::{
    LinearTrace, OnlineLambdaReturn, TdLambda, TraceLearner, TrueOnlineTd, predict_episode,
};

const RUNS: u64 = 100;
const EPISODES: usize = 10;
/// Errors above this are left off the plot.
const Y_MAX: f64 = 0.55;
const LAMBDAS: [f64; 8] = [0.0, 0.4, 0.8, 0.9, 0.95, 0.975, 0.99, 1.0];

/// Mean RMS error over the first `EPISODES` episodes, and the weights at the end of
/// every episode of every run.
fn evaluate<L: TraceLearner>(
    lambda: f64,
    new_learner: impl Fn(Vec<f64>) -> L,
) -> (f64, Vec<Vec<f64>>) {
    let map = OneHot { n_states: 21 };
    let mut weights = Vec::new();
    let mut total = 0.0;
    for run in 0..RUNS {
        let mut env = RandomWalk::nineteen();
        let mut learner = new_learner(vec![0.0; 21]);
        let mut rng = StdRng::seed_from_u64(run);
        for _ in 0..EPISODES {
            predict_episode(
                &mut env,
                &map,
                &mut learner,
                |_, _| (0, 1.0),
                |_| 1.0,
                |_| lambda,
                &mut rng,
            );
            total += env.rms_error(learner.weights());
            weights.push(learner.weights().to_vec());
        }
    }
    (total / (RUNS as f64 * EPISODES as f64), weights)
}

fn largest_difference(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn panel(title: &str) -> LinePlot {
    LinePlot::new()
        .title(title)
        .x_label("α")
        .y_label("RMS error, first 10 episodes")
        // The extra room on the right is for the legend.
        .x_range(0.0, 1.25)
        .y_range(0.22, Y_MAX)
}

fn main() -> anyhow::Result<()> {
    // Finer steps at small α, where the long-horizon methods have their minima.
    let alphas: Vec<f64> = [0.0, 0.01, 0.02, 0.03, 0.04]
        .into_iter()
        .chain((1..=20).map(|i| f64::from(i) * 0.05))
        .collect();
    let mut online = panel("Online λ-return (dots) = true online TD(λ) (lines)");
    let mut ordinary = panel("TD(λ), accumulating traces");
    let mut gap: f64 = 0.0;
    println!("Lowest RMS error over α, {RUNS} runs of {EPISODES} episodes:");
    println!("  λ       true online TD(λ)    TD(λ)");
    for (i, lambda) in LAMBDAS.into_iter().enumerate() {
        let rank = i as f64 / (LAMBDAS.len() - 1) as f64;
        let (mut dots_x, mut dots_y) = (Vec::new(), Vec::new());
        let fast = Sweep::run(&alphas, Y_MAX, |alpha| {
            let (error, w) = evaluate(lambda, |w| TrueOnlineTd::new(w, alpha));
            // The O(T²) algorithm only at a few step sizes.
            let shown = [0.01, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0];
            if shown.iter().any(|s| (s - alpha).abs() < 1e-9) {
                let (slow, w_slow) = evaluate(lambda, |w| OnlineLambdaReturn::new(w, alpha));
                gap = gap.max(largest_difference(&w, &w_slow));
                if slow <= Y_MAX {
                    dots_x.push(alpha);
                    dots_y.push(slow);
                }
            }
            error
        });
        let td = Sweep::run(&alphas, Y_MAX, |alpha| {
            evaluate(lambda, |w| {
                TdLambda::new(w, alpha, LinearTrace::Accumulating)
            })
            .0
        });
        let ((a1, e1), (a2, e2)) = (fast.best(), td.best());
        println!("  {lambda:<6}  {e1:.3} at α = {a1:.2}    {e2:.3} at α = {a2:.2}");
        let color = Colormap::Viridis.color(0.85 * rank);
        let label = format!("λ = {lambda}");
        online = online
            .series(fast.series(rank, Y_MAX).label(label.clone()))
            .series(Series::points(&dots_x, &dots_y).color(color));
        ordinary = ordinary.series(td.series(rank, Y_MAX).label(label));
    }
    println!("Largest difference between the weights of the two online algorithms: {gap:.1e}");

    let path = skeg_lab_examples::output_path("sb12", "true_online_random_walk.png");
    Figure::new(1, 2)
        .panel_size(680, 520)
        .panel(online)
        .panel(ordinary)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
