//! Three errors, three answers: VE, BE and PBE on the smallest problem that separates
//! them (Sutton & Barto, 2nd ed., §11.4). Not a figure of the book; its Fig. 11.3 is a
//! sketch of the same geometry.
//!
//! Two states and one weight, with estimated values `w` and `2w`.
//!
//! * Left: the three errors as functions of `w`. Each is a parabola with its own
//!   minimum. The PBE reaches zero, and it is nowhere above the BE.
//! * Right: the plane of all value functions `(v(1), v(2))`. The gray line holds those
//!   the feature can express. The true values lie off it. The projection of the true
//!   values onto the line minimizes the VE. At the TD fixed point the Bellman backup
//!   leaves the line, but projects back to where it started (dashed segment). The
//!   projection is not perpendicular on the page because the states are weighted 4 : 1.
//!
//! Run: `cargo run --release -p sb11-off-policy --bin value_error_geometry`

use skeg_lab_core::Mat;
use skeg_lab_core::grid::linspace;
use skeg_lab_plot::plotters::style::RGBColor;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::off_policy::LinearProblem;

type Measure = fn(&LinearProblem, &[f64]) -> f64;

const GRAY: RGBColor = RGBColor(130, 130, 130);

fn problem() -> LinearProblem {
    let p = [[0.4, 0.6], [0.7, 0.3]];
    LinearProblem::new(
        Mat::from_fn(2, 2, |i, j| p[i][j]),
        vec![0.0, 2.0],
        vec![0.8, 0.2],
        Mat::from_fn(2, 1, |i, _| (i + 1) as f64),
        0.8,
    )
}

fn main() -> anyhow::Result<()> {
    let problem = problem();
    let truth = problem.true_values();
    println!("True values: ({:.3}, {:.3})", truth[0], truth[1]);

    let cases: [(&str, f64, Measure); 3] = [
        ("VE", problem.min_ve()[0], LinearProblem::ve),
        ("BE", problem.min_be()[0], LinearProblem::be),
        ("PBE", problem.td_fixed_point()[0], LinearProblem::pbe),
    ];
    println!("Minimum of   w        VE       BE       PBE");
    for (name, w, _) in &cases {
        println!(
            "  {name:<4}  {w:>8.3} {:>8.3} {:>8.3} {:>8.3}",
            problem.ve(&[*w]),
            problem.be(&[*w]),
            problem.pbe(&[*w])
        );
    }

    let ws = linspace(0.0, 8.5, 426);
    let top = 6.0;
    let mut errors = LinePlot::new()
        .title("Errors of the weight w (dots: minima)")
        .x_label("w")
        .y_label("Mean squared error")
        .x_range(0.0, 8.5)
        .y_range(-0.2, top);
    let mut plane = LinePlot::new()
        .title("Value functions")
        .x_label("v(1)")
        .y_label("v(2)")
        .x_range(0.0, 10.0)
        .y_range(0.0, 14.0)
        .series(
            Series::line(&[0.0, 6.2], &[0.0, 12.4])
                .label("Representable")
                .color(GRAY),
        );
    for (k, (name, w, error)) in cases.iter().enumerate() {
        // Leave out what is above the panel; plotters would draw it along the edge.
        let (xs, ys): (Vec<f64>, Vec<f64>) = ws
            .iter()
            .map(|&w| (w, error(&problem, &[w])))
            .filter(|&(_, e)| e <= top)
            .unzip();
        errors = errors
            .series(Series::line(&xs, &ys).label(*name).color(PALETTE[k]))
            .series(
                Series::points(&[*w], &[error(&problem, &[*w])])
                    .color(PALETTE[k])
                    .width(6),
            );
    }

    let segment = |a: &[f64], b: &[f64], color: RGBColor| {
        Series::line(&[a[0], b[0]], &[a[1], b[1]])
            .color(color)
            .dashed()
    };
    let td = problem.values(&[cases[2].1]);
    let backup = problem.bellman(&td);
    plane = plane
        .series(segment(&truth, &problem.values(&[cases[0].1]), PALETTE[0]))
        .series(segment(&td, &backup, PALETTE[2]));
    for (k, (name, w, _)) in cases.iter().enumerate() {
        let v = problem.values(&[*w]);
        plane = plane.series(
            Series::points(&[v[0]], &[v[1]])
                .label(format!("Smallest {name}"))
                .color(PALETTE[k])
                .width(6),
        );
    }
    plane = plane
        .series(
            Series::points(&[truth[0]], &[truth[1]])
                .label("True values")
                .color(RGBColor(0, 0, 0))
                .width(6),
        )
        .series(
            Series::points(&[backup[0]], &[backup[1]])
                .label("Backup of the TD fixed point")
                .color(PALETTE[3])
                .width(6),
        );

    let path = skeg_lab_examples::output_path("sb11", "value_error_geometry.png");
    Figure::new(1, 2)
        .panel_size(600, 480)
        .panel(errors)
        .panel(plane)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
