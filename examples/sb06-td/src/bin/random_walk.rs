//! TD(0) and constant-α Monte Carlo on the five-state random walk (S&B Example 6.2,
//! both panels).
//!
//! * **Left**: the values that one TD(0) run has learned after 0, 1, 10 and 100
//!   episodes. The first episode changes a single value, because all estimates start
//!   equal and only the step into a terminal state has a nonzero TD error.
//! * **Right**: the RMS error over the five states, averaged over 100 runs. TD(0)
//!   (solid, blue) gets lower and gets there sooner than Monte Carlo (dashed, red). With a
//!   constant step size no curve goes to zero: a larger α is faster at first and
//!   noisier later.
//!
//! Run: `cargo run --release -p sb06-td --bin random_walk`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use skeg_lab_rl::{RandomWalk, n_step_td};

const RUNS: u64 = 100;
const EPISODES: usize = 100;
/// Longer than practically any episode of this walk, which makes n-step TD the same as
/// constant-α Monte Carlo.
const MONTE_CARLO: usize = 1000;

/// Values to start from: 0.5 for the five states, 0 for the two terminals.
fn initial_values() -> Vec<f64> {
    vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0]
}

/// RMS error after 0, 1, …, `EPISODES` episodes, averaged over the runs.
fn learning_curve(n: usize, alpha: f64) -> Vec<f64> {
    let mut mean = vec![0.0; EPISODES + 1];
    for run in 0..RUNS {
        let mut env = RandomWalk::new(5, 0.0);
        let mut rng = StdRng::seed_from_u64(run);
        let mut v = initial_values();
        for m in &mut mean {
            *m += env.rms_error(&v) / RUNS as f64;
            n_step_td(&mut env, &mut v, |_| 0, n, alpha, 1.0, &mut rng);
        }
    }
    mean
}

fn main() -> anyhow::Result<()> {
    let mut env = RandomWalk::new(5, 0.0);
    let states: Vec<f64> = (1..=5).map(f64::from).collect();
    let mut left = LinePlot::new()
        .title("Values learned by TD(0), α = 0.1, one run")
        .x_label("State (1 = A, …, 5 = E)")
        .y_label("Estimated value")
        .y_range(0.0, 1.3);
    let mut rng = StdRng::seed_from_u64(0);
    let mut v = initial_values();
    println!("TD(0), one run, α = 0.1:");
    for episode in 0..=EPISODES {
        if [0, 1, 10, 100].contains(&episode) {
            println!("  after {episode:>3} episodes: {:.3?}", &v[..5]);
            let rank = f64::from(
                [0, 1, 10, 100]
                    .iter()
                    .position(|&e| e == episode)
                    .map_or(0, |i| i as u8),
            );
            left = left.series(
                Series::line(&states, &v[..5])
                    .label(format!("{episode} episodes"))
                    .color(Colormap::Viridis.color(0.28 * rank)),
            );
        }
        n_step_td(&mut env, &mut v, |_| 0, 1, 0.1, 1.0, &mut rng);
    }
    let truth = env.true_values();
    println!("  true values:        {truth:.3?}");
    left = left.series(Series::line(&states, &truth).label("true values").dashed());

    let mut right = LinePlot::new()
        .title(format!("RMS error, mean of {RUNS} runs"))
        .x_label("Episodes")
        .y_label("RMS error over the states")
        .x_range(0.0, EPISODES as f64)
        .y_range(0.0, 0.27);
    println!("RMS error, mean of {RUNS} runs:   lowest   after {EPISODES} episodes");
    let methods = [
        ("TD", 1, &[0.05, 0.1, 0.15][..]),
        ("MC", MONTE_CARLO, &[0.01, 0.02, 0.03, 0.04][..]),
    ];
    for (name, n, alphas) in methods {
        for (i, &alpha) in alphas.iter().enumerate() {
            let curve = learning_curve(n, alpha);
            let best = curve.iter().copied().fold(f64::INFINITY, f64::min);
            println!(
                "  {name}, α = {alpha:<4}                   {best:.3}    {:.3}",
                curve[EPISODES]
            );
            let shade = i as f64 / (alphas.len() - 1) as f64;
            let line = Series::indexed(&curve).label(format!("{name}, α = {alpha}"));
            right = right.series(if n == 1 {
                line.color(Colormap::RdBu.color(0.24 * shade))
            } else {
                line.color(Colormap::RdBu.color(1.0 - 0.24 * shade))
                    .dashed()
            });
        }
    }

    let path = skeg_lab_examples::output_path("sb06", "random_walk.png");
    Figure::new(1, 2)
        .panel_size(620, 460)
        .panel(left)
        .panel(right)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
