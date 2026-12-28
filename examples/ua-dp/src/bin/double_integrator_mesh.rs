//! Value iteration for the double integrator, "a brick on ice": the example of the notes on dynamic programming for the double
//! integrator, with their mesh, inputs and costs.
//!
//! * `double_integrator_mesh.png`, top row: the shortest time to 0 with a force of at most 1. The policy is full force
//!   to one side or the other, without ever having heard of that. But it brakes earlier than at the known switching curve `q = −q̇ |q̇| / 2` (black).
//!   That is not a mistake in the program, and Drake gives the same numbers: between nodes, the mesh treats a state as a random one of its
//!   neighbors, and to reach a small disc by chance takes longer. Steps of 10 ms are too short for cells of this size; see `mesh_refinement`.
//! * Bottom row: the cost `q² + q̇² + u²`. The force changes gradually, along straight lines near 0, where it is a linear controller.
//! * The panels on the right compare the cost-to-go from rest with the exact one. The mesh of the notes ends
//!   in a disc around 0 and not in 0. A grid on which full force leads from node to node blurs nothing, and gives the exact
//!   time at every second node, up to the fact that it can switch only every 0.2 s. The exact quadratic cost
//!   is that without a limit of the force, so part of the gap far from 0 is due to the limit.
//!
//! Run: `cargo run --release -p ua-dp --bin double_integrator_mesh`

use skeg::{
    mesh::{Axis, Grid},
    nalgebra::{Vector1, Vector2},
};
use skeg_lab_core::grid::linspace;
use skeg_lab_examples::{output_path, timed};
use skeg_lab_optimal::{
    dp::{Solution, ValueIteration},
    systems::DoubleIntegrator,
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use ua_dp::{PANEL, heat, held_cost, least_time, spread};

const BOX: ((f64, f64), (f64, f64)) = ((-3.0, 3.0), (-4.0, 4.0));

fn maps(solution: &Solution<2, 1>, name: &str, top: f64) -> (LinePlot, LinePlot) {
    let value = |x: &Vector2<f64>| solution.cost_to_go.value(x).map_or(f64::NAN, |j| j[0]);
    let force = |x: &Vector2<f64>| solution.policy.value(x).map_or(f64::NAN, |u| u[0]);
    let cost = heat(
        &format!("{name}, from 0 (dark) to {top}"),
        BOX,
        (0.0, top),
        &Colormap::Viridis,
        value,
    );
    let policy = heat(
        "Force, from -1 (blue) to 1 (red)",
        BOX,
        (-1.0, 1.0),
        &Colormap::RdBu,
        force,
    );
    let label = |plot: LinePlot| plot.x_label("position").y_label("speed");
    (label(cost), label(policy))
}

fn main() -> anyhow::Result<()> {
    let grid = Grid::new([Axis::range(-3.0, 3.0, 31), Axis::range(-4.0, 4.0, 51)]);
    let settings = ValueIteration::new(grid, 0.01);
    let inputs = spread(-1.0, 1.0, 9);
    let none = |_: &Vector2<f64>| false;
    let fastest = timed("Shortest time", || {
        let cost = |x: &Vector2<f64>, _: &_| f64::from(u8::from(x.norm_squared() >= 0.05));
        settings.solve(&DoubleIntegrator, &inputs, cost, none)
    })?;
    let quadratic = timed("Quadratic cost", || {
        let cost = |x: &Vector2<f64>, u: &Vector1<f64>| x.norm_squared() + u.norm_squared();
        settings.solve(&DoubleIntegrator, &inputs, cost, none)
    })?;
    // A step of full force changes the speed by one point, and the position by a whole number of points.
    let fitting = Grid::new([Axis::range(-4.0, 4.0, 401), Axis::range(-3.0, 3.0, 31)]);
    let exact = timed("Shortest time on the grid that fits", || {
        ValueIteration::new(fitting, 0.2).solve(
            &DoubleIntegrator,
            &spread(-1.0, 1.0, 3),
            |_, _| 1.0,
            |x| x.amax() < 1e-9,
        )
    })?;

    let s = held_cost(0.01, 1.0);
    println!(
        "From rest at q  | time: exact, mesh of the notes, fitting grid | quadratic: no limit, mesh"
    );
    for q in [0.4, 1.0, 2.0] {
        let x = Vector2::new(q, 0.0);
        let at =
            |solution: &Solution<2, 1>| solution.cost_to_go.value(&x).map_or(f64::NAN, |j| j[0]);
        println!(
            "  {q:.1}           | {:.3} {:.3} {:.3} | {:.3} {:.3}",
            least_time(&x),
            at(&fastest),
            at(&exact),
            x.dot(&(s * x)),
            at(&quadratic)
        );
    }

    let speeds = linspace(BOX.1.0, BOX.1.1, 101);
    let curve: Vec<_> = speeds.iter().map(|v| -0.5 * v * v.abs()).collect();
    let (time, force) = maps(&fastest, "Time to the disc in s", 9.0);
    let inside: (Vec<f64>, Vec<f64>) = curve
        .iter()
        .zip(&speeds)
        .filter(|(q, _)| q.abs() <= 3.0)
        .unzip();
    let black = Colormap::Gray.color(0.0);
    let force = force.series(Series::line(&inside.0, &inside.1).color(black).width(2));
    let (cost, gentle) = maps(&quadratic, "Quadratic cost-to-go", 60.0);

    let slice = |solution: &Solution<2, 1>, points: &[f64]| -> Vec<f64> {
        let value = |q: &f64| solution.cost_to_go.value(&Vector2::new(*q, 0.0));
        points
            .iter()
            .map(|q| value(q).map_or(f64::NAN, |j| j[0]))
            .collect()
    };
    let positions = linspace(-3.0, 3.0, 121);
    // Every second node.
    let nodes: Vec<f64> = (-15..=15).map(|k| f64::from(k) * 0.2).collect();
    let right = |f: &dyn Fn(&Vector2<f64>) -> f64| -> Vec<f64> {
        positions
            .iter()
            .map(|&q| f(&Vector2::new(q, 0.0)))
            .collect()
    };
    let times = LinePlot::new()
        .title("Time to 0 from rest")
        .x_label("position")
        .y_label("s")
        .y_range(0.0, 6.0)
        .series(Series::line(&positions, &right(&least_time)).label("exact"))
        .series(Series::line(&positions, &slice(&fastest, &positions)).label("mesh of the notes"))
        .series(Series::points(&nodes, &slice(&exact, &nodes)).label("grid that fits"));
    let costs = LinePlot::new()
        .title("Quadratic cost-to-go from rest")
        .x_label("position")
        .y_label("cost")
        .y_range(0.0, 25.0)
        .series(Series::line(&positions, &right(&|x| x.dot(&(s * x)))).label("exact, no limit"))
        .series(
            Series::line(&positions, &slice(&quadratic, &positions)).label("mesh of the notes"),
        );

    let path = output_path("ua-dp", "double_integrator_mesh.png");
    Figure::new(2, 3)
        .panel_size(PANEL.0, PANEL.1)
        .panel(time)
        .panel(force)
        .panel(times)
        .panel(cost)
        .panel(gentle)
        .panel(costs)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
