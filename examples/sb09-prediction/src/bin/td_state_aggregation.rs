//! Semi-gradient TD with state aggregation on the 1000-state random walk
//! (S&B Example 9.2, Fig. 9.2).
//!
//! * **Left**: TD(0) with 10 groups. TD settles at its fixed point (dashed, exact),
//!   which is flatter than the staircase with the smallest error: a group near the edge
//!   learns mostly from itself and from its inner neighbor, whose values lie closer
//!   to zero. Compare the outer groups here with `state_aggregation`.
//! * **Right**: n-step TD with 20 groups of 50. The error over the first 10 episodes
//!   against the step size looks like that of the tabular 19-state walk (Fig. 7.2, in
//!   `random_walk_td`), and an intermediate `n` is best again.
//!
//! Run: `cargo run --release -p sb09-prediction --bin td_state_aggregation`

use rand::{SeedableRng, rngs::StdRng};
use sb09_prediction::ThousandStates;
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use skeg_lab_rl::features::Aggregation;
use skeg_lab_rl::prediction::{LinearValue, TdConfig, semi_gradient_td};

const EPISODES: usize = 100_000;
const ALPHA: f64 = 2e-4;
/// Runs and episodes per point of the right panel.
const RUNS: u64 = 100;
const SHORT: usize = 10;
/// Errors above this are left off the plot (as in the book).
const Y_MAX: f64 = 0.55;

fn groups(groups: usize) -> Aggregation {
    Aggregation {
        lo: 0.0,
        hi: 1000.0,
        groups,
    }
}

/// RMS error over the states, averaged over the first `SHORT` episodes and `RUNS` runs.
fn early_error(problem: &ThousandStates, n: usize, alpha: f64) -> f64 {
    let cfg = TdConfig {
        n,
        alpha,
        gamma: 1.0,
    };
    let mut total = 0.0;
    for run in 0..RUNS {
        let mut walk = problem.walk.clone();
        let mut v = LinearValue::new(groups(20));
        let mut rng = StdRng::seed_from_u64(run);
        for _ in 0..SHORT {
            semi_gradient_td(&mut walk, &mut v, |_| 0, &cfg, &mut rng);
            total += problem.rms_error(&v);
        }
    }
    total / (RUNS as f64 * SHORT as f64)
}

fn main() -> anyhow::Result<()> {
    let mut problem = ThousandStates::new();
    let ten = groups(10);
    let mut v = LinearValue::new(ten);
    let cfg = TdConfig {
        n: 1,
        alpha: ALPHA,
        gamma: 1.0,
    };
    let mut rng = StdRng::seed_from_u64(0);
    for _ in 0..EPISODES {
        semi_gradient_td(&mut problem.walk, &mut v, |_| 0, &cfg, &mut rng);
    }
    let mut fixed = LinearValue::new(ten);
    fixed.w = problem.model.td_fixed_point(&ten, 1.0);
    let mut best = LinearValue::new(ten);
    best.w = problem.model.best_weights(&ten, 1.0);

    println!("TD(0), {EPISODES} episodes, α = {ALPHA}, 1 run");
    println!("group  learned  fixed point  smallest error");
    for g in 0..10 {
        println!(
            "{:>5}  {:>7.3}  {:>11.3}  {:>14.3}",
            g + 1,
            v.w[g],
            fixed.w[g],
            best.w[g]
        );
    }
    println!(
        "√VE: learned {:.4}, fixed point {:.4}, smallest possible {:.4}",
        problem.root_ve(&v),
        problem.root_ve(&fixed),
        problem.root_ve(&best)
    );
    let s = problem.numbers();
    let left = LinePlot::new()
        .title("TD(0), 10 groups, after 100 000 episodes")
        .x_label("state")
        .y_label("value")
        .y_range(-1.0, 1.4)
        .series(Series::line(&s, &problem.truth).label("true value"))
        .series(Series::line(&s, &v.table(1000)).label("semi-gradient TD(0)"))
        .series(
            Series::line(&s, &fixed.table(1000))
                .dashed()
                .label("TD fixed point"),
        );

    println!("\nn-step TD, 20 groups, mean over the first {SHORT} episodes and {RUNS} runs:");
    let mut right = LinePlot::new()
        .title("n-step TD, 20 groups")
        .x_label("α")
        .y_label("RMS error, first 10 episodes")
        .x_range(0.0, 1.25)
        .y_range(0.2, Y_MAX);
    for k in 0..10 {
        let n = 1 << k;
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        let alphas = [0.0, 0.0125, 0.025]
            .into_iter()
            .chain((1..=20).map(|i| 0.05 * f64::from(i)));
        for alpha in alphas {
            let error = early_error(&problem, n, alpha);
            if error > Y_MAX && alpha > 0.1 {
                break;
            }
            xs.push(alpha);
            ys.push(error);
        }
        let (alpha, least) = xs
            .iter()
            .zip(&ys)
            .min_by(|a, b| a.1.total_cmp(b.1))
            .expect("several step sizes");
        println!("  n = {n:<4} lowest error {least:.3} at α = {alpha:.2}");
        right = right.series(
            Series::line(&xs, &ys)
                .label(format!("n = {n}"))
                .color(Colormap::Viridis.color(0.095 * f64::from(k))),
        );
    }
    let path = skeg_lab_examples::output_path("sb09", "td_state_aggregation.png");
    Figure::new(1, 2).panel(left).panel(right).save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
