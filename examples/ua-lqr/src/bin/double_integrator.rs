//! LQR for the double integrator ("LQR for the Double Integrator" and "Finite-horizon LQR" in Tedrake's notes, and
//! "Linear Final Boundary Value Problems").
//!
//! `double_integrator.png`:
//!
//! * Left: the best way to bring a brick on ice to rest at 0. The ellipses are states from which that costs the same,
//!   `xᵀSx`. Each path crosses them inward, but not by the shortest way: the input only pushes up or down.
//! * Middle: `S` for a limited time and no cost for the last state. With more time left, it settles at the solution on
//!   paper for an infinite time (dashed): `√3` and `1`.
//! * Right: from rest to rest over 1 m in exactly 2 s with the least energy, with a kick on the way. LQR would never quite
//!   arrive. This one decides at each moment what is best for the time that is left.
//!
//! Run: `cargo run --release -p ua-lqr --bin double_integrator`

use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    System,
    lqr::lqr,
    nalgebra::{Matrix1, Matrix2, Vector1, Vector2},
    systems::DoubleIntegrator,
    tracking::{Arrival, finite_horizon},
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, PALETTE, Series};
use ua_lqr::column;

fn main() -> anyhow::Result<()> {
    let (a, b) = DoubleIntegrator.jacobians(&Vector2::zeros(), &Vector1::zeros());
    let (q, r) = (Matrix2::identity(), Matrix1::new(1.0));
    let (gain, cost) = lqr(&a, &b, &q, &r)?;
    let root = 3.0_f64.sqrt();
    println!("K = [{:.12}, {:.12}]", gain[0], gain[1]);
    println!("S = {cost:.12}");
    println!(
        "largest difference to [1, √3] and [√3, 1; 1, √3]: {:.1e}",
        (gain - Vector2::new(1.0, root).transpose())
            .amax()
            .max((cost - Matrix2::new(root, 1.0, 1.0, root)).amax())
    );

    let mut plane = LinePlot::new()
        .title("Optimal paths and equal costs")
        .x_label("position (m)")
        .y_label("velocity (m/s)")
        .x_range(-3.0, 3.0)
        .y_range(-3.0, 3.0);
    // x = L⁻ᵀ (cos, sin) √level lies on xᵀSx = level.
    let factor = cost.cholesky().expect("S is positive").l().transpose();
    let angles = linspace(0.0, core::f64::consts::TAU, 200);
    for k in 1..=7 {
        let size = f64::from(k) * 0.6;
        let ring: Vec<_> = angles
            .iter()
            .map(|t| {
                let on_circle = Vector2::new(t.cos(), t.sin()) * size;
                factor
                    .solve_upper_triangular(&on_circle)
                    .expect("S is positive")
            })
            .collect();
        plane = plane.series(
            Series::line(&column(&ring, 0), &column(&ring, 1))
                .color(Colormap::Gray.color(0.75))
                .width(1),
        );
    }
    for k in 0..12 {
        let angle = core::f64::consts::TAU * f64::from(k) / 12.0;
        let start = Vector2::new(angle.cos(), angle.sin()) * 2.7;
        let states = DoubleIntegrator.simulate(&start, 0.01, 1000, |_, x| -gain * x);
        plane =
            plane.series(Series::line(&column(&states, 0), &column(&states, 1)).color(PALETTE[0]));
    }

    let left = linspace(0.0, 6.0, 121);
    let values = left
        .iter()
        .map(|&t| Ok(finite_horizon(&a, &b, &q, &r, &Matrix2::zeros(), t)?.1))
        .collect::<Result<Vec<_>, skeg_lab_optimal::lqr::LqrError>>()?;
    for t in [1.0, 3.0, 6.0] {
        let (_, value) = finite_horizon(&a, &b, &q, &r, &Matrix2::zeros(), t)?;
        println!(
            "{t} s left: S is {:.1e} from its limit",
            (value - cost).amax()
        );
    }
    let mut limited = LinePlot::new()
        .title("Cost-to-go for a limited time")
        .x_label("time left (s)")
        .y_label("elements of S")
        .y_range(0.0, 2.4);
    for (k, (i, j, name)) in [(0, 0, "position"), (0, 1, "both"), (1, 1, "velocity")]
        .into_iter()
        .enumerate()
    {
        let y: Vec<f64> = values.iter().map(|s| s[(i, j)]).collect();
        limited = limited.series(Series::line(&left, &y).label(name).color(PALETTE[k]));
    }
    for limit in [root, 1.0] {
        limited = limited.series(
            Series::line(&[0.0, 6.0], &[limit; 2])
                .dashed()
                .width(1)
                .color(Colormap::Gray.color(0.4)),
        );
    }

    // The input is held for 5 ms, and the last one until the end.
    let arrival = Arrival::new(&a, &b, &Matrix2::zeros(), &r)?;
    let target = Vector2::new(1.0, 0.0);
    let (steps, dt) = (400, 0.005);
    let fly = |kick: f64| {
        let mut x = Vector2::zeros();
        let (mut states, mut inputs) = (vec![x], Vec::new());
        let mut u = Vector1::zeros();
        for k in 0..steps {
            u = arrival
                .command(&x, &target, 2.0 - k as f64 * dt)
                .unwrap_or(u);
            x = DoubleIntegrator.step(&x, &u, dt);
            if k == 160 {
                x[1] += kick;
            }
            states.push(x);
            inputs.push(u[0]);
        }
        (states, inputs)
    };
    let times = linspace(0.0, 2.0, steps + 1);
    let mut arriving = LinePlot::new()
        .title("At rest at 1 m after 2 s")
        .x_label("time (s)")
        .y_label("position (m), and input / 4 (m/s²)")
        .y_range(-1.1, 1.8);
    for (kick, name, color) in [(0.0, "calm", PALETTE[0]), (-0.7, "with a kick", PALETTE[1])] {
        let (states, inputs) = fly(kick);
        let end = states[steps];
        let energy = inputs.iter().map(|u| u * u * dt).sum::<f64>();
        println!(
            "arrival, kick of {kick} m/s: ends at {:.4} m with {:.4} m/s, energy {energy:.3} (on paper without a kick: 1.5)",
            end[0], end[1]
        );
        let quarter: Vec<f64> = inputs.iter().map(|u| u / 4.0).collect();
        arriving = arriving
            .series(
                Series::line(&times, &column(&states, 0))
                    .label(name)
                    .color(color),
            )
            .series(
                Series::line(&times[..steps], &quarter)
                    .dashed()
                    .width(1)
                    .color(color),
            );
    }

    let path = skeg_lab_examples::output_path("ua-lqr", "double_integrator.png");
    Figure::new(1, 3)
        .panel_size(520, 460)
        .panel(plane)
        .panel(limited)
        .panel(arriving)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
