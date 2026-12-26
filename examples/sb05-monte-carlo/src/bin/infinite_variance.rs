//! Ordinary importance sampling with infinite variance (S&B Example 5.5, Fig. 5.4).
//!
//! One state, two actions. "Right" ends the episode with nothing. "Left" ends it with
//! reward 1 with probability 0.1 and otherwise comes back. The target policy always
//! goes left, so the true value is 1. The behavior policy flips a coin.
//!
//! What to look at:
//!
//! * The ten runs of ordinary importance sampling have not settled after ten million
//!   episodes. They drift down for long stretches and jump up when a rare long episode
//!   arrives, whose ratio `2ᵏ` is enormous. At the end all ten are still below 1, by
//!   up to 0.2: what is missing are episodes so rare that no run has seen them.
//!   One run even reaches 10 early on; the plot is cut at 3.
//! * The average does converge in the end, because its expectation is finite (it is
//!   exactly 1), but uselessly slowly. A ratio above `x` has a probability of about
//!   `x^−1.15`, so the error shrinks like `n^−0.13`: halving it takes about 200 times
//!   the data. With a finite variance the rate would be `n^−0.5`.
//! * Weighted importance sampling is exact from the first episode that ends by going
//!   left: all episodes with a nonzero weight have the return 1.
//!
//! Run: `cargo run --release -p sb05-monte-carlo --bin infinite_variance`

use rand::{SeedableRng, rngs::StdRng};
use sb05_monte_carlo::OneState;
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Colormap, Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::DiscreteStates;
use skeg_lab_rl::monte_carlo::{Episode, Estimator, OffPolicyPrediction, Visits};
use skeg_lab_rl::policy::TabularPolicy;

const RUNS: u32 = 10;
const EPISODES: u32 = 10_000_000;
/// Recorded points per factor of ten.
const PER_DECADE: f64 = 100.0;
/// Estimates above this are drawn along the upper edge.
const Y_MAX: f64 = 3.0;

fn main() -> anyhow::Result<()> {
    let mut env = OneState::default();
    let n = env.num_states();
    let target = TabularPolicy::deterministic(&[OneState::LEFT; 2], 2);
    let behavior = TabularPolicy::uniform(n, 2);

    let mut plot = LinePlot::new()
        .title(format!(
            "One state with true value 1, {RUNS} runs (cut at {Y_MAX})"
        ))
        .x_label("episodes (log scale)")
        .y_label("estimate")
        .log_x(true)
        .x_range(1.0, f64::from(EPISODES));
    let mut finals = Vec::new();
    let mut highest: f64 = 0.0;
    let mut slowest_weighted = 0;
    for run in 0..RUNS {
        let mut rng = StdRng::seed_from_u64(run.into());
        let mut ordinary = OffPolicyPrediction::new(n, Estimator::Ordinary, Visits::First, 1.0);
        let mut weighted = OffPolicyPrediction::new(n, Estimator::Weighted, Visits::First, 1.0);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        let mut next = 1.0;
        let mut weighted_from = None;
        for k in 1..=EPISODES {
            let episode = Episode::generate(&mut env, &behavior, &mut rng);
            ordinary.update(&episode, &target, &behavior);
            if weighted_from.is_none() || k % 1000 == 0 {
                weighted.update(&episode, &target, &behavior);
            }
            if weighted_from.is_none() && weighted.values()[0] > 0.0 {
                weighted_from = Some(k);
            }
            if f64::from(k) >= next {
                x.push(f64::from(k));
                y.push(ordinary.values()[0]);
                highest = highest.max(ordinary.values()[0]);
                next = f64::from(k) * 10f64.powf(1.0 / PER_DECADE);
            }
        }
        let first = weighted_from.expect("some episode ends by going left");
        slowest_weighted = slowest_weighted.max(first);
        println!(
            "Run {run}: ordinary {:.3}; weighted {:.12}, first nonzero after {first} episodes",
            ordinary.values()[0],
            weighted.values()[0]
        );
        finals.push(ordinary.values()[0]);
        let color = Colormap::Viridis.color(0.85 * f64::from(run) / f64::from(RUNS - 1));
        plot = plot.series(Series::line(&x, &y).color(color).width(1));
    }
    finals.sort_by(f64::total_cmp);
    println!(
        "Ordinary importance sampling after {EPISODES} episodes: {:.3} to {:.3}. Truth: 1.",
        finals[0],
        finals[finals.len() - 1]
    );
    println!("Weighted importance sampling: exact after at most {slowest_weighted} episodes.");

    let ends = [1.0, f64::from(EPISODES)];
    println!("Highest estimate of any run on the way: {highest:.1}.");
    plot = plot.y_range(0.0, Y_MAX).series(
        Series::line(&ends, &[1.0, 1.0])
            .label("true value")
            .color(PALETTE[1])
            .dashed(),
    );
    let path = output_path("sb05", "infinite_variance.png");
    Figure::new(1, 1)
        .panel_size(900, 500)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
