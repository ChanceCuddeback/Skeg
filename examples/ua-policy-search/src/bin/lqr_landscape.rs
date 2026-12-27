//! What an LQR costs as a function of its gain, and the way down from several gains (the notes' example "The set of
//! stabilizing K can be non-convex", and their section on gradient descent for LQR).
//!
//! * Left: a flat cut through the nine numbers of `K` for `x[k+1] = x[k] + u[k]` with three states. It goes through
//!   the two gains of the notes and the best one. Both work, and the point halfway between them does
//!   not: the set of gains that work, in color, has a dent. White is where the cost is infinite.
//! * Right: a brick on ice, where the gain has only two numbers. Gradient descent finds the best gain from everywhere,
//!   first straight down and then slowly along the valley. Policy iteration takes a few large steps.
//!
//! Run: `cargo run --release -p ua-policy-search --bin lqr_landscape`

use skeg_lab_optimal::{
    nalgebra::{Matrix1, Matrix2, Matrix3, RowVector2, Vector2},
    policy_search::{Direction, LqrSearch, Time},
};
use skeg_lab_plot::{Figure, LinePlot, Series, plotters::style::RGBColor};
use ua_policy_search::{save, with_map};

const RED: RGBColor = RGBColor(214, 39, 40);
const ORANGE: RGBColor = RGBColor(255, 127, 14);
const BLACK: RGBColor = RGBColor(0, 0, 0);

/// The cut through the example with three states.
fn dent() -> LinePlot {
    let one = Matrix3::identity();
    let search = LqrSearch {
        time: Time::Discrete,
        a: one,
        b: one,
        q: one,
        r: one,
        starts: one,
    };
    // For these matrices, the best gain is 1 / φ, the golden ratio.
    let best = one * (5f64.sqrt() - 1.0) / 2.0;
    let first = Matrix3::new(1.0, 0.0, -10.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    let second = Matrix3::new(1.0, -10.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0);
    let at = |p: f64, q: f64| best + (first - best) * p + (second - best) * q;
    let cost = |p: f64, q: f64| search.evaluate(&at(p, q)).map(|found| found.cost);

    println!("Three states, A = B = Q = R = 1:");
    for (name, p, q) in [
        ("K1", 1.0, 0.0),
        ("K2", 0.0, 1.0),
        ("halfway", 0.5, 0.5),
        ("best", 0.0, 0.0),
    ] {
        let cost = cost(p, q).map_or_else(|| "infinitely much".into(), |cost| format!("{cost:.2}"));
        println!("  {name} costs {cost}");
    }
    for (name, start) in [("K1", first), ("K2", second)] {
        if let Some(path) = search.descend(start, Direction::Gradient, 1.0, 5000) {
            let off = (path.gains[path.gains.len() - 1] - best).norm();
            println!(
                "  gradient descent from {name}: {} steps, off by {off:.1e}",
                path.gains.len() - 1
            );
        }
    }
    let plot = LinePlot::new()
        .title("Gains that work can have a dent between them")
        .x_label("part of K1")
        .y_label("part of K2");
    with_map(plot, [-0.4, 1.4], [-0.4, 1.4], [0.6, 4.0], |p, q| {
        cost(p, q).map(f64::log10)
    })
    .series(Series::line(&[1.0, 0.0], &[0.0, 1.0]).color(RED))
    .series(
        Series::points(&[1.0, 0.0], &[0.0, 1.0])
            .color(RED)
            .width(6)
            .label("K1, K2"),
    )
    .series(
        Series::points(&[0.5], &[0.5])
            .color(BLACK)
            .width(6)
            .label("halfway: unstable"),
    )
    .series(
        Series::points(&[0.0], &[0.0])
            .color(ORANGE)
            .width(7)
            .label("best"),
    )
}

/// Paths downhill for a brick on ice.
fn valley() -> anyhow::Result<LinePlot> {
    let search = LqrSearch {
        time: Time::Continuous,
        a: Matrix2::new(0.0, 1.0, 0.0, 0.0),
        b: Vector2::new(0.0, 1.0),
        q: Matrix2::identity(),
        r: Matrix1::identity(),
        starts: Matrix2::identity(),
    };
    let best = RowVector2::new(1.0, 3f64.sqrt());
    let plot = LinePlot::new()
        .title("All ways down end at the best gain")
        .x_label("gain of the position")
        .y_label("gain of the speed");
    let mut plot = with_map(plot, [-0.5, 9.0], [-0.5, 9.5], [0.5, 2.0], |k, d| {
        let found = search.evaluate(&RowVector2::new(k, d))?;
        Some(found.cost.log10())
    });
    println!("A brick on ice:");
    let starts = [[7.0, 0.5], [0.12, 0.6], [6.5, 6.0], [0.15, 5.5]];
    for (i, start) in starts.into_iter().enumerate() {
        let start = RowVector2::from(start);
        let path = search
            .descend(start, Direction::Gradient, 0.05, 5000)
            .ok_or_else(|| anyhow::anyhow!("the start must stabilize the brick"))?;
        let steps = path
            .gains
            .iter()
            .position(|gain| (gain - best).norm() < 1e-3)
            .unwrap_or(usize::MAX);
        println!(
            "  from {:.2} and {:.2}, cost {:.1}: {steps} steps to 0.001",
            start[0], start[1], path.costs[0]
        );
        let line = |gains: &[RowVector2<f64>]| -> (Vec<f64>, Vec<f64>) {
            gains.iter().map(|gain| (gain[0], gain[1])).unzip()
        };
        let (x, y) = line(&path.gains);
        let mut series = Series::line(&x, &y).color(RED);
        if i == 0 {
            series = series.label("gradient descent");
        }
        plot = plot
            .series(series)
            .series(Series::points(&x[..1], &y[..1]).color(RED).width(5));
        if i == 0 {
            let mut gains = vec![start];
            gains.extend(search.policy_iteration(start, 6).unwrap_or_default());
            println!(
                "  policy iteration from there: {:.0e} off after 6 steps",
                (gains[6] - best).norm()
            );
            let (x, y) = line(&gains);
            plot = plot
                .series(Series::line(&x, &y).color(BLACK).label("policy iteration"))
                .series(Series::points(&x, &y).color(BLACK).width(4));
        }
    }
    Ok(plot.series(
        Series::points(&best.as_slice()[..1], &best.as_slice()[1..])
            .color(ORANGE)
            .width(7)
            .label("best"),
    ))
}

fn main() -> anyhow::Result<()> {
    let figure = Figure::new(1, 2)
        .panel_size(640, 600)
        .panel(dent())
        .panel(valley()?);
    save(&figure, "lqr_landscape")
}
