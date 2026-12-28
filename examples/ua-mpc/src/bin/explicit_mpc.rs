//! The whole policy of model predictive control for a brick on ice, worked out in advance.
//!
//! This shows what the notes say in "Explicit model-predictive control" in the chapter on trajectory
//! optimization: the best policy is linear in pieces, on polytopes, and has no jumps.
//!
//! * Left: the regions. In the one in the middle, no limit matters, and the policy is the LQR. Further out,
//!   the plan touches more and more limits. Outside of all regions, no plan ends well.
//! * Right: the push as a function of position and speed. It is a ramp between two plateaus at full power,
//!   but with several slopes.
//! * The number of regions for longer plans is printed. It grows with every step, and the time to find them
//!   grows faster. That is why this is only for small problems.
//!
//! Run: `cargo run --release -p ua-mpc --bin explicit_mpc`

use std::time::Instant;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    explicit_mpc::{Constrained, Explicit, Lookup},
    invariant::Polytope,
    nalgebra::{DVector, Matrix1, Matrix2, Vector2},
};
use skeg_lab_plot::{
    Colormap, Figure, LinePlot, Plot3d, Series, Series3d, plotters::style::RGBColor,
};
use ua_mpc::{brick, outline, within};

const DT: f64 = 0.5;
const REACH: Vector2<f64> = Vector2::new(6.0, 2.5);

fn problem(steps: usize) -> anyhow::Result<Constrained<2, 1>> {
    let states = within(REACH.as_slice());
    let inputs = within(&[1.0]);
    let (error, effort) = (Matrix2::identity(), Matrix1::new(0.5));
    Constrained::stabilizing(brick(DT), error, effort, states, inputs, steps)
        .ok_or_else(|| anyhow::anyhow!("no terminal set"))
}

/// Half-way to white.
fn pale(RGBColor(r, g, b): RGBColor) -> RGBColor {
    RGBColor(r / 2 + 127, g / 2 + 127, b / 2 + 127)
}

fn regions(policy: &Explicit<2, 1>) -> LinePlot {
    let mut plot = LinePlot::new()
        .title(format!(
            "{} regions, colored by touched limits",
            policy.regions.len()
        ))
        .x_label("position (m)")
        .y_label("speed (m/s)")
        .x_range(-REACH.x, REACH.x)
        .y_range(-REACH.y, REACH.y);
    // Dots as a filling.
    let most = policy.regions.iter().map(|r| r.active).max().unwrap_or(1);
    let dots = |region: &Polytope| -> (Vec<f64>, Vec<f64>) {
        let xs = linspace(-REACH.x, REACH.x, 280);
        let vs = linspace(-REACH.y, REACH.y, 220);
        xs.iter()
            .flat_map(|&x| vs.iter().map(move |&v| (x, v)))
            .filter(|&(x, v)| region.contains(&DVector::from_column_slice(&[x, v]), 0.0))
            .unzip()
    };
    for region in &policy.regions {
        let (x, v) = dots(&region.set);
        let color = Colormap::Viridis.color(region.active as f64 / most as f64);
        plot = plot.series(Series::points(&x, &v).color(pale(color)).width(2));
    }
    for region in &policy.regions {
        plot = plot.series(
            outline(&region.set)
                .color(Colormap::Gray.color(0.1))
                .width(1),
        );
    }
    plot
}

fn surface(policy: &Lookup<2, 1>) -> Plot3d {
    // A line, but only where there is a plan.
    let line = |points: Vec<Vector2<f64>>| {
        let known: Vec<(Vector2<f64>, f64)> = points
            .into_iter()
            .filter_map(|x| Some((x, policy.command(&x)?[0])))
            .collect();
        let pick = |f: fn(&(Vector2<f64>, f64)) -> f64| known.iter().map(f).collect::<Vec<f64>>();
        Series3d::line(&pick(|p| p.0.x), &pick(|p| p.0.y), &pick(|p| p.1))
    };
    let mut plot = Plot3d::new()
        .title("Push (N)")
        .axis_labels("position", "speed", "push")
        .view(0.7, 0.55);
    for v in linspace(-0.97 * REACH.y, 0.97 * REACH.y, 41) {
        let points = linspace(-REACH.x, REACH.x, 241);
        let points = points.iter().map(|&x| Vector2::new(x, v)).collect();
        let color = Colormap::Viridis.color((v / REACH.y + 1.0) * 0.45);
        plot = plot.series(line(points).color(color));
    }
    for x in linspace(-0.97 * REACH.x, 0.97 * REACH.x, 31) {
        let points = linspace(-REACH.y, REACH.y, 201);
        let points = points.iter().map(|&v| Vector2::new(x, v)).collect();
        plot = plot.series(line(points).color(Colormap::Gray.color(0.65)));
    }
    plot
}

fn main() -> anyhow::Result<()> {
    println!("steps  regions  comparisons  seconds  largest gap to the quadratic program");
    let mut rng = StdRng::seed_from_u64(1);
    let mut figure = Figure::new(1, 2).panel_size(640, 520);
    for steps in 1..=5 {
        let problem = problem(steps)?;
        let start = Instant::now();
        let policy = Explicit::new(&problem);
        let lookup = Lookup::new(&policy);
        let seconds = start.elapsed().as_secs_f64();
        let mut gap = 0.0_f64;
        for _ in 0..200 {
            let x = REACH.map(|reach| reach * rng.random_range(-1.0..1.0));
            if let (Ok(online), Some(offline)) = (problem.plan(&x), lookup.command(&x)) {
                gap = gap.max((online.inputs[0] - offline).amax());
            }
        }
        println!(
            "{steps:>5}  {:>7}  {:>11}  {seconds:>7.2}  {gap:.0e}",
            policy.regions.len(),
            lookup.depth()
        );
        if steps == 4 {
            figure = figure.panel(regions(&policy)).panel(surface(&lookup));
        }
    }
    let file = skeg_lab_examples::output_path("ua-mpc", "explicit_mpc.png");
    figure.save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
