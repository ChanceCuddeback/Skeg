//! Tsitsiklis and Van Roy's counterexample (Sutton & Barto, 2nd ed., Example 11.1).
//! The book has no figure of the growth; this one is ours.
//!
//! Two states with estimated values `w` and `2w`, rewards 0. The first leads to the
//! second, which repeats with probability `1 − ε`. Dynamic programming with the best
//! least-squares fit after every backup multiplies `w` by a constant each time,
//! `γ (6 − 4ε) / 5`, so it diverges if `γ > 5 / (6 − 4ε)`: a complete fit is no safer
//! than a small gradient step.
//!
//! * Left: `|w|` over the iterations, on both sides of the boundary.
//! * Middle: the growth factor against `γ`, solid for equally weighted states and
//!   dashed for the on-policy weighting, which stays below 1.
//! * Right: the stability boundary in the `(ε, γ)` plane, found by bisection on the
//!   library's backup (dots) and from the formula (line). Above the line it diverges;
//!   for `ε > 1/4` no `γ ≤ 1` does.
//!
//! Run: `cargo run --release -p sb11-off-policy --bin tsitsiklis_van_roy`

use skeg_lab_core::grid::linspace;
use skeg_lab_plot::plotters::style::RGBColor;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::off_policy::LinearProblem;

/// What one backup does to `w = 1`; the map is linear, so this is the growth rate.
fn growth(gamma: f64, epsilon: f64, on_policy: bool) -> f64 {
    let mut problem = LinearProblem::tsitsiklis_van_roy(gamma, epsilon);
    if on_policy {
        problem = problem.with_weighting(vec![epsilon, 1.0]);
    }
    problem.projected_backup(&[1.0])[0]
}

/// The `γ` where the growth factor crosses 1, or `None` if it stays below for `γ ≤ 1`.
fn critical_gamma(epsilon: f64) -> Option<f64> {
    if growth(1.0, epsilon, false) <= 1.0 {
        return None;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if growth(mid, epsilon, false) > 1.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

fn main() -> anyhow::Result<()> {
    let mut runs = LinePlot::new()
        .title("Repeated backups, ε = 0.05")
        .x_label("Iteration")
        .y_label("|w|")
        .x_range(0.0, 65.0)
        .log_y(true);
    println!("Growth factor per backup (states weighted equally):");
    for gamma in [0.99, 0.95, 0.862, 0.8] {
        let problem = LinearProblem::tsitsiklis_van_roy(gamma, 0.05);
        let mut w = vec![1.0];
        let mut size = vec![1.0];
        for _ in 0..50 {
            w = problem.projected_backup(&w);
            size.push(w[0].abs());
        }
        println!(
            "  γ = {gamma:<5} ε = 0.05: {:.4}, |w| after 50 backups: {:.3e}",
            growth(gamma, 0.05, false),
            size[50]
        );
        runs = runs.series(Series::indexed(&size).label(format!("γ = {gamma}")));
    }

    let gammas = linspace(0.5, 1.0, 51);
    let mut factors = LinePlot::new()
        .title("Growth factor (dashed: on-policy)")
        .x_label("γ")
        .y_label("Factor per backup")
        .x_range(0.5, 1.0)
        .y_range(0.3, 1.6);
    for (k, epsilon) in [0.01, 0.1, 0.25, 0.5].into_iter().enumerate() {
        let curve = |on_policy| -> Vec<f64> {
            gammas
                .iter()
                .map(|&g| growth(g, epsilon, on_policy))
                .collect()
        };
        factors = factors
            .series(
                Series::line(&gammas, &curve(false))
                    .label(format!("ε = {epsilon}"))
                    .color(PALETTE[k]),
            )
            .series(
                Series::line(&gammas, &curve(true))
                    .color(PALETTE[k])
                    .dashed(),
            );
    }
    factors = factors.series(
        Series::line(&[0.5, 1.0], &[1.0, 1.0])
            .color(RGBColor(90, 90, 90))
            .width(1),
    );

    let epsilons = linspace(0.0, 0.25, 101);
    let formula: Vec<f64> = epsilons.iter().map(|e| 5.0 / (6.0 - 4.0 * e)).collect();
    let (mut found_e, mut found_g) = (Vec::new(), Vec::new());
    println!("Stability boundary:");
    for epsilon in linspace(0.0, 0.24, 13) {
        if let Some(gamma) = critical_gamma(epsilon) {
            println!(
                "  ε = {epsilon:.2}: γ = {gamma:.5} (formula {:.5})",
                5.0 / (6.0 - 4.0 * epsilon)
            );
            found_e.push(epsilon);
            found_g.push(gamma);
        }
    }
    let boundary = LinePlot::new()
        .title("Stability boundary: diverges above")
        .x_label("ε")
        .y_label("γ")
        .x_range(0.0, 0.4)
        .y_range(0.8, 1.02)
        .series(Series::line(&epsilons, &formula).label("5 / (6 − 4ε)"))
        .series(Series::points(&found_e, &found_g).label("Bisection"));

    let path = skeg_lab_examples::output_path("sb11", "tsitsiklis_van_roy.png");
    Figure::new(1, 3)
        .panel_size(500, 420)
        .panel(runs)
        .panel(factors)
        .panel(boundary)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
