//! Divergence on Baird's counterexample (Sutton & Barto, 2nd ed., Fig. 11.2).
//!
//! Every reward is 0, so `w = 0` is a perfect solution, and there are more weights
//! than states. Semi-gradient off-policy TD(0) still sends the weights to infinity
//! (left), and so does the expected update applied to all states at once (right),
//! which has no randomness to blame. Step size 0.01, 1000 steps or sweeps.
//!
//! The growth is a property of the expected update `w += α (b − A w)`: one eigenvalue
//! of `−A` is positive, so no step size `α > 0` is small enough. The program prints the
//! eigenvalue and the growth it predicts. The behavior policy visits all states
//! equally, while the target policy would stay in the seventh, where bootstrapping
//! is harmless. Look for `w8`, which every state shares, and `w7`.
//!
//! The first state of the sampled run is drawn uniformly. The curve on the left
//! depends on the seed, its divergence does not.
//!
//! Run: `cargo run --release -p sb11-off-policy --bin baird`

use rand::{SeedableRng, rngs::StdRng};
use sb11_off_policy::{History, show};
use skeg_lab_core::linalg::eigenvalues;
use skeg_lab_plot::{Figure, LinePlot};
use skeg_lab_rl::off_policy::{Counterexample, semi_gradient_td};

const ALPHA: f64 = 0.01;
const STEPS: usize = 1000;
const SEEDS: u64 = 100;

/// Weights over `STEPS` sampled updates.
fn sampled(seed: u64) -> History {
    let mut task = Counterexample::baird();
    let gamma = task.gamma();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut w = Counterexample::baird_initial_weights();
    let mut history = History::default();
    history.push(&w);
    for _ in 0..STEPS {
        let (_, _, step) = task.next_step(&mut rng);
        semi_gradient_td(&mut w, &step, ALPHA, gamma);
        history.push(&w);
    }
    history
}

fn main() -> anyhow::Result<()> {
    let problem = Counterexample::baird().problem();
    let update = problem.td_matrix() * -1.0;
    let fastest = eigenvalues(update.as_ref())?
        .last()
        .map_or(f64::NAN, |e| e.re);
    println!("Largest eigenvalue of the expected update: {fastest:+.4} (unstable if positive)");
    println!(
        "Predicted growth over {STEPS} sweeps at α = {ALPHA}: × {:.1}",
        (1.0 + ALPHA * fastest).powf(STEPS as f64)
    );

    let td = sampled(0);
    println!(
        "Semi-gradient TD, after {STEPS} steps:  w = {}",
        show(td.last())
    );
    let grown = (0..SEEDS)
        .filter(|&seed| sampled(seed).max_abs() > 20.0)
        .count();
    println!("  largest weight more than doubled in {grown} of {SEEDS} runs");

    let mut w = Counterexample::baird_initial_weights();
    let mut dp = History::default();
    dp.push(&w);
    for _ in 0..STEPS {
        problem.semi_gradient_sweep(&mut w, ALPHA);
        dp.push(&w);
    }
    println!(
        "Semi-gradient DP, after {STEPS} sweeps: w = {}",
        show(dp.last())
    );

    let top = 1.1 * td.max_abs().max(dp.max_abs());
    let panel = |title: &str, x: &str| {
        LinePlot::new()
            .title(title)
            .x_label(x)
            .y_label("Weight")
            // Room on the right for the legend.
            .x_range(0.0, 1.25 * STEPS as f64)
            .y_range(-0.1 * top, top)
    };
    let path = skeg_lab_examples::output_path("sb11", "baird.png");
    Figure::new(1, 2)
        .panel_size(620, 460)
        .panel(td.plot(panel("Semi-gradient off-policy TD", "Steps"), &[]))
        .panel(dp.plot(panel("Semi-gradient DP", "Sweeps"), &[]))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
