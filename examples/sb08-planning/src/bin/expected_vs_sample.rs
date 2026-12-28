//! One expected update or many sample updates (§8.5, Fig. 8.7)?
//!
//! A state–action pair has `b` equally likely successors, whose values are right. An
//! expected update looks at all of them and removes the whole error, but nothing is
//! gained until it is finished. In the same time, `b` sample updates can be done.
//! After `t` of them the error is `√((b − 1) / (b t))` of what it was (lines). Points
//! are a simulation of the same thing, so they check the formula.
//!
//! Look at the start of the curves: for large `b`, a small part of the time that one
//! expected update takes is enough to remove most of the error. In a large problem the
//! rest of that time is better spent on other pairs.
//!
//! Run: `cargo run --release -p sb08-planning --bin expected_vs_sample`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use skeg_lab_rl::planning::{sample_update_error, simulate_sample_updates};

/// Trials per `b`: many where they are cheap, since a small `b` also gives the most
/// scatter, and never fewer than 300.
fn trials(b: usize) -> usize {
    (3_000_000 / b).clamp(300, 40_000)
}

fn main() -> anyhow::Result<()> {
    let mut rng = StdRng::seed_from_u64(0);
    let mut plot = LinePlot::new()
        .title("Fig. 8.7: error left after the same amount of work")
        .x_label("Computations of max Q(s', a'), as a multiple of b")
        .y_label("RMS error (initial error = 1)")
        .x_range(0.0, 2.0)
        .y_range(0.0, 1.05)
        .series(
            Series::line(&[0.0, 1.0, 1.0, 2.0], &[1.0, 1.0, 0.0, 0.0])
                .label("expected update")
                .width(3),
        );
    println!("RMS error left after sample updates");
    println!("     b   after 10 % of b    after b      simulated after b   half the error after");
    let branching = [2, 10, 100, 1000, 10_000];
    for (i, &b) in branching.iter().enumerate() {
        let color = Colormap::Viridis.color(0.85 * i as f64 / (branching.len() - 1) as f64);
        // Every t for small b, about 400 points for large b.
        let stride = (b / 200).max(1);
        let ts: Vec<usize> = (1..=2 * b).step_by(stride).collect();
        let x: Vec<f64> = ts.iter().map(|&t| t as f64 / b as f64).collect();
        let y: Vec<f64> = ts.iter().map(|&t| sample_update_error(b, t)).collect();

        let simulated = simulate_sample_updates(b, 2 * b, trials(b), &mut rng);
        // Ten points along the curve, or all of them if there are fewer.
        let marks: Vec<usize> = (1..=2 * b).step_by((b / 5).max(1)).collect();
        let mx: Vec<f64> = marks.iter().map(|&t| t as f64 / b as f64).collect();
        let my: Vec<f64> = marks.iter().map(|&t| simulated[t - 1]).collect();

        let tenth = if b >= 10 {
            format!("{:.4}", sample_update_error(b, b / 10))
        } else {
            "-".to_owned()
        };
        let half = (1..=2 * b).find(|&t| sample_update_error(b, t) <= 0.5);
        println!(
            "{b:>6} {tenth:>17} {:>10.4} {:>22.4}   {}",
            sample_update_error(b, b),
            simulated[b - 1],
            half.map_or_else(
                || "-".to_owned(),
                |t| format!("{t} updates ({:.2} % of b)", 100.0 * t as f64 / b as f64)
            )
        );
        plot = plot
            .series(
                Series::line(&x, &y)
                    .label(format!("sample, b = {b}"))
                    .color(color),
            )
            .series(Series::points(&mx, &my).color(color));
    }
    let path = output_path("sb08", "expected_vs_sample.png");
    Figure::new(1, 1)
        .panel_size(760, 480)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
