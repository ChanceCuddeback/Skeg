//! Many offset tilings against a single one on the 1000-state random walk
//! (S&B Fig. 9.10).
//!
//! Both approximators generalize over 200 states. A single tiling is state aggregation
//! with 5 groups and cannot do better than a coarse staircase. With 50 tilings, each
//! shifted by 4 states from the last, neighboring states share most but not all of
//! their tiles, so the learned function is much finer at the same width.
//!
//! The step size is divided by the number of tilings, so that both start equally fast:
//! 1e-4 for one tiling and 1e-4 / 50 for each of the 50.
//!
//! The values bend back toward zero at both ends after 5000 episodes. The walk is
//! rarely there, and the tiles that only cover the ends have hardly been trained. `μ`
//! is small there too, so this costs little in `VE`.
//!
//! Run: `cargo run --release -p sb09-prediction --bin tile_coding`

use rand::{SeedableRng, rngs::StdRng};
use sb09_prediction::{Cached, ThousandStates};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::features::TileCoding;
use skeg_lab_rl::prediction::{LinearValue, gradient_monte_carlo};

const EPISODES: usize = 5000;
const RUNS: u64 = 30;
const ALPHA: f64 = 1e-4;

fn main() -> anyhow::Result<()> {
    let problem = ThousandStates::new();
    let s = problem.numbers();
    let mut errors = LinePlot::new()
        .title("Learning curves")
        .x_label("episodes")
        .y_label("√VE")
        .y_range(0.0, 0.5);
    let mut values = LinePlot::new()
        .title("Values after one run of 5000 episodes")
        .x_label("state")
        .y_label("value")
        .y_range(-1.0, 1.4)
        .series(Series::line(&s, &problem.truth).label("true value"));
    println!("Gradient Monte Carlo, mean of {RUNS} runs:");
    for (tilings, name) in [(1, "1 tiling"), (50, "50 tilings")] {
        let tiles = Cached::new(&TileCoding::new(&[(0.0, 1000.0)], &[5], tilings), 1000);
        let alpha = ALPHA / tilings as f64;
        let (x, y) = problem.learning_curve(&tiles, (EPISODES, 50, RUNS), |walk, v, rng| {
            gradient_monte_carlo(walk, v, |_| 0, alpha, 1.0, rng);
        });
        let mut best = LinearValue::new(tiles.clone());
        best.w = problem.model.best_weights(&tiles, 1.0);
        println!(
            "  {name:<10} √VE {:.3} after 1000 episodes, {:.3} after {EPISODES} (smallest possible {:.4})",
            y[20],
            y[y.len() - 1],
            problem.root_ve(&best)
        );
        errors = errors.series(Series::line(&x, &y).label(name));

        let mut v = LinearValue::new(tiles);
        let mut walk = problem.walk.clone();
        let mut rng = StdRng::seed_from_u64(0);
        for _ in 0..EPISODES {
            gradient_monte_carlo(&mut walk, &mut v, |_| 0, alpha, 1.0, &mut rng);
        }
        values = values.series(Series::line(&s, &v.table(1000)).label(name));
    }
    let path = skeg_lab_examples::output_path("sb09", "tile_coding.png");
    Figure::new(1, 2).panel(errors).panel(values).save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
