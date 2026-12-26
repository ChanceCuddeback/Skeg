//! Fourier against polynomial features on the 1000-state random walk (S&B Fig. 9.5).
//!
//! Gradient Monte Carlo with bases of order 5, 10 and 20. The true value function is
//! nearly a straight line, so both bases can represent it well, and the difference lies
//! in how fast they learn. Powers of `s` on `[0, 1]` are nearly parallel to each
//! other, so gradient descent moves slowly along most combinations of them; the
//! cosines are close to orthogonal. The order hardly matters for either: a straight
//! line needs little more than the first few features.
//!
//! The step sizes are the usual ones for this figure: 1e-4 for the polynomials and 5e-5
//! for the Fourier basis. The program also prints the smallest error that each basis
//! allows, which is far below what 5000 episodes reach.
//!
//! Run: `cargo run --release -p sb09-prediction --bin fourier_vs_polynomial`

use sb09_prediction::{Cached, ThousandStates};
use skeg_lab_plot::plotters::style::RGBColor;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::features::{FeatureMap, Fourier, Polynomial};
use skeg_lab_rl::prediction::{LinearValue, gradient_monte_carlo};

const EPISODES: usize = 5000;
const RUNS: u64 = 30;

/// Mix a color with white; the lower orders are drawn paler.
fn pale(RGBColor(r, g, b): RGBColor, amount: f64) -> RGBColor {
    let mix = |c: u8| (f64::from(c) + amount * (255.0 - f64::from(c))) as u8;
    RGBColor(mix(r), mix(g), mix(b))
}

/// The learning curve of one basis, after printing its numbers.
fn curve(
    problem: &ThousandStates,
    name: &str,
    basis: &impl FeatureMap,
    alpha: f64,
) -> (Vec<f64>, Vec<f64>) {
    let features = Cached::new(basis, 1000);
    let mut best = LinearValue::new(features.clone());
    best.w = problem.model.best_weights(&features, 1.0);
    let (x, y) = problem.learning_curve(&features, (EPISODES, 50, RUNS), |walk, v, rng| {
        gradient_monte_carlo(walk, v, |_| 0, alpha, 1.0, rng);
    });
    println!(
        "{name:<22} √VE {:.3} after 1000 episodes, {:.3} after {EPISODES} (smallest possible {:.4})",
        y[20],
        y[y.len() - 1],
        problem.root_ve(&best)
    );
    (x, y)
}

fn main() -> anyhow::Result<()> {
    let problem = ThousandStates::new();
    let bounds = [(0.0, 999.0)];
    let mut plot = LinePlot::new()
        .title("Gradient Monte Carlo, 1000-state random walk")
        .x_label("episodes")
        .y_label("√VE")
        .y_range(0.0, 0.5);
    println!("Mean of {RUNS} runs:");
    for (shade, order) in [5, 10, 20].into_iter().enumerate() {
        let color = |k: usize| pale(PALETTE[k], 0.6 - 0.3 * shade as f64);
        let basis = Polynomial::new(&bounds, order);
        let (x, y) = curve(
            &problem,
            &format!("polynomial, order {order}"),
            &basis,
            1e-4,
        );
        plot = plot.series(
            Series::line(&x, &y)
                .color(color(1))
                .label(format!("polynomial, order {order}")),
        );
        let basis = Fourier::new(&bounds, order);
        let (x, y) = curve(&problem, &format!("Fourier, order {order}"), &basis, 5e-5);
        plot = plot.series(
            Series::line(&x, &y)
                .color(color(0))
                .label(format!("Fourier, order {order}")),
        );
    }
    let path = skeg_lab_examples::output_path("sb09", "fourier_vs_polynomial.png");
    Figure::new(1, 1)
        .panel_size(760, 520)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
