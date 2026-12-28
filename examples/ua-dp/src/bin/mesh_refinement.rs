//! How accurate value iteration on a mesh is, for the double integrator (own experiment about the errors by discretization that the
//! notes ask about in the exercise on value iteration for minimum-time problems).
//!
//! `mesh_refinement.png`, the largest error in a square around 0 over the size of a cell:
//! * With a quadratic cost and a fixed step, the error to the exact cost with the same step shrinks with the square of the cell.
//! * If the step shrinks together with the cells, the error to the exact cost without steps shrinks in proportion to the cell only.
//!   With a fixed mesh, a shorter step alone makes it worse (second panel): each step blurs a bit.
//! * The shortest time to the single point 0 is hard: with half the cells, a sixth of the error is gone. On a grid that fits the system, it is as
//!   small as the step allows, but only from every second node.
//!
//! Run: `cargo run --release -p ua-dp --bin mesh_refinement`

use skeg::{
    mesh::{Axis, Grid},
    nalgebra::{Matrix2, Vector1, Vector2},
};
use skeg_lab_examples::output_path;
use skeg_lab_optimal::{
    dp::{Effort, NotConverged, Table, ValueIteration},
    systems::DoubleIntegrator,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_dp::{PANEL, held_cost, least_time, spread, worst};

fn square(cell: f64) -> Grid<f64, 2> {
    let axis = Axis::range(-3.0, 3.0, (6.0 / cell).round() as usize + 1);
    Grid::new([axis, axis])
}

fn quadratic(cell: f64, step: f64) -> Result<Table<2, 1>, NotConverged> {
    let effort = Effort::new(Vector1::new(1.0));
    let solution = ValueIteration::new(square(cell), step)
        .with_tolerance(1e-6)
        .solve_smooth(&DoubleIntegrator, &effort, Vector2::norm_squared, |_| false)?;
    Ok(solution.cost_to_go)
}

/// Largest error in a square, compared to `xᵀ S x`.
fn gap(found: &Table<2, 1>, s: &Matrix2<f64>) -> f64 {
    worst(1.0, |x| {
        found.value(x).map_or(f64::NAN, |j| j[0]) - x.dot(&(s * x))
    })
}

/// The slope between the last two points in the plot.
fn order(cells: &[f64], errors: &[f64]) -> f64 {
    let k = cells.len() - 1;
    (errors[k - 1] / errors[k]).ln() / (cells[k - 1] / cells[k]).ln()
}

fn main() -> anyhow::Result<()> {
    let cells = [0.3, 0.2, 0.1, 0.05, 0.03];
    let root = 3.0_f64.sqrt();
    let always = Matrix2::new(root, 1.0, 1.0, root);
    let (mut fixed, mut both, mut times) = (Vec::new(), Vec::new(), Vec::new());
    println!("cell  | quadratic: step 0.2 s, step = cell | shortest time, step = cell");
    for cell in cells {
        fixed.push(gap(&quadratic(cell, 0.2)?, &held_cost(0.2, 1.0)));
        both.push(gap(&quadratic(cell, cell)?, &always));
        let time = ValueIteration::new(square(cell), cell).solve(
            &DoubleIntegrator,
            &spread(-1.0, 1.0, 3),
            |_, _| 1.0,
            |x| x.amax() < 1e-9,
        )?;
        times.push(worst(1.0, |x| {
            time.cost_to_go.value(x).map_or(f64::NAN, |j| j[0]) - least_time(x)
        }));
        let k = fixed.len() - 1;
        println!(
            "{cell:.3} | {:.4} {:.4} | {:.3}",
            fixed[k], both[k], times[k]
        );
    }
    println!(
        "Orders at the end: {:.2} with a fixed step, {:.2} with step = cell, {:.2} for the time",
        order(&cells, &fixed),
        order(&cells, &both),
        order(&cells, &times)
    );

    // Where full force leads from node to node: speeds at multiples of h, positions at multiples of h² / 2.
    let steps = [0.4_f64, 0.2, 0.1];
    let mut fitting = Vec::new();
    for h in steps {
        let positions = 2 * (3.2 / (0.5 * h * h)).round() as usize + 1;
        let speeds = 2 * (2.0 / h).round() as usize + 1;
        let grid = Grid::new([
            Axis::range(-3.2, 3.2, positions),
            Axis::range(-2.0, 2.0, speeds),
        ]);
        let time = ValueIteration::new(grid, h).solve(
            &DoubleIntegrator,
            &spread(-1.0, 1.0, 3),
            |_, _| 1.0,
            |x| x.amax() < 1e-9,
        )?;
        let middle = (positions / 2 + speeds / 2) % 2;
        let error = (0..grid.nodes())
            .filter(|node| (node / speeds + node % speeds) % 2 == middle)
            .map(|node| (grid.point(node), time.cost_to_go.table()[node][0]))
            .filter(|(x, _)| x.amax() <= 1.0)
            .map(|(x, found)| (found - least_time(&x)).abs())
            .fold(0.0, f64::max);
        println!("Shortest time on a grid that fits, h = {h}: {error:.3} s");
        fitting.push(error);
    }

    let shorter = [0.4, 0.2, 0.1, 0.05, 0.02, 0.01];
    let mut by_step = Vec::new();
    for step in shorter {
        by_step.push(gap(&quadratic(0.1, step)?, &always));
        println!(
            "Quadratic, cells of 0.1, step {step}: {:.4}",
            by_step[by_step.len() - 1]
        );
    }

    let refine = LinePlot::new()
        .title("Largest error over cell size")
        .x_label("cell")
        .y_label("error")
        .log_x(true)
        .log_y(true)
        .x_range(0.02, 1.0)
        .y_range(0.005, 60.0)
        .series(Series::line(&cells, &fixed).label("quadratic, step 0.2 s"))
        .series(Series::line(&cells, &both).label("quadratic, step = cell"))
        .series(Series::line(&cells, &times).label("time, step = cell"))
        .series(Series::line(&steps, &fitting).label("time, grid that fits"));
    let step = LinePlot::new()
        .title("Quadratic cost, cells of 0.1")
        .x_label("step in s")
        .y_label("error")
        .log_x(true)
        .log_y(true)
        .series(Series::line(&shorter, &by_step));
    let path = output_path("ua-dp", "mesh_refinement.png");
    Figure::new(1, 2)
        .panel_size(PANEL.0 + 80, PANEL.1 + 20)
        .panel(refine)
        .panel(step)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
