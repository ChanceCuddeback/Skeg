//! Gradient Monte Carlo with state aggregation on the 1000-state random walk
//! (S&B Example 9.1, Fig. 9.1).
//!
//! The 1000 states share 10 weights, one per group of 100, so the learned value is a
//! staircase. The steps minimize the error weighted by `μ`, the fraction of time spent
//! in each state (right). That shows in the outermost groups: the walk visits their
//! inner states far more often than their outer ones, so the step sits closer to the
//! values of the inner states and not at the group's plain average.
//!
//! The true values, `μ` and the best possible staircase (dashed) are exact, from the
//! linear equations of the model.
//!
//! Run: `cargo run --release -p sb09-prediction --bin state_aggregation`

use rand::{SeedableRng, rngs::StdRng};
use sb09_prediction::ThousandStates;
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::features::Aggregation;
use skeg_lab_rl::prediction::{LinearValue, gradient_monte_carlo};

const EPISODES: usize = 100_000;
const ALPHA: f64 = 2e-5;

fn main() -> anyhow::Result<()> {
    let mut problem = ThousandStates::new();
    let groups = Aggregation {
        lo: 0.0,
        hi: 1000.0,
        groups: 10,
    };
    let mut v = LinearValue::new(groups);
    let mut rng = StdRng::seed_from_u64(0);
    for _ in 0..EPISODES {
        gradient_monte_carlo(&mut problem.walk, &mut v, |_| 0, ALPHA, 1.0, &mut rng);
    }
    let mut best = LinearValue::new(groups);
    best.w = problem.model.best_weights(&groups, 1.0);

    println!("Gradient Monte Carlo, {EPISODES} episodes, α = {ALPHA}, 1 run");
    println!("group  learned    best   plain average of the true values");
    for (g, (learned, best)) in v.w.iter().zip(&best.w).enumerate() {
        let plain = problem.truth[g * 100..(g + 1) * 100].iter().sum::<f64>() / 100.0;
        println!("{:>5}  {learned:>7.3} {best:>7.3} {plain:>7.3}", g + 1);
    }
    println!(
        "√VE: learned {:.4}, smallest possible {:.4}",
        problem.root_ve(&v),
        problem.root_ve(&best)
    );
    println!(
        "μ: {:.5} at the start state, {:.5} at the edge",
        problem.mu[499], problem.mu[0]
    );

    let s = problem.numbers();
    let values = LinePlot::new()
        .title("Values with 10 groups of 100 states")
        .x_label("state")
        .y_label("value")
        .y_range(-1.0, 1.4)
        .series(Series::line(&s, &problem.truth).label("true value"))
        .series(Series::line(&s, &v.table(1000)).label("gradient Monte Carlo"))
        .series(
            Series::line(&s, &best.table(1000))
                .dashed()
                .label("smallest √VE"),
        );
    let distribution = LinePlot::new()
        .title("State distribution μ")
        .x_label("state")
        .y_label("fraction of time")
        .y_range(0.0, 0.015)
        .series(Series::line(&s, &problem.mu));
    let path = skeg_lab_examples::output_path("sb09", "state_aggregation.png");
    Figure::new(1, 2)
        .panel(values)
        .panel(distribution)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
