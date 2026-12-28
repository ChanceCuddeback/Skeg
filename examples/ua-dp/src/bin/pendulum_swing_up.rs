//! Value iteration for the simple pendulum: the example of the notes on dynamic programming for the simple pendulum, with a motor of 3 N m, which
//! is too weak to lift it (that takes 4.9 N m).
//!
//! `pendulum_swing_up.png`:
//! * The cost-to-go and the policy. The angle starts over at 2π, and upright is π. The lines are the closed loop from
//!   four starts. From rest near the bottom, it swings back first, and both ways round lead to the top.
//! * The angle and the torque over time. The policy found by trying nine torques is compared with the one that takes the best torque from the slope of the
//!   cost-to-go.
//!
//! Run: `cargo run --release -p ua-dp --bin pendulum_swing_up`

use core::f64::consts::{PI, TAU};

use skeg::{
    Policy,
    mesh::{Axis, Grid},
    nalgebra::{Vector1, Vector2},
};
use skeg_lab_examples::{output_path, timed};
use skeg_lab_optimal::{
    System,
    dp::{Effort, Table, ValueIteration},
    systems::Pendulum,
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use ua_dp::{PANEL, heat, spread, swing_up_cost};

const STEP: f64 = 0.01;
const SECONDS: f64 = 6.0;

/// The states and torques of the closed loop, and its cost.
fn run(policy: &Table<2, 1>, start: Vector2<f64>) -> (Vec<Vector2<f64>>, Vec<f64>, f64) {
    let (mut torques, mut cost) = (Vec::new(), 0.0);
    let steps = (SECONDS / STEP) as usize;
    let path = Pendulum::default().simulate(&start, STEP, steps, |t, x| {
        let u = policy.command(x, t).expect("a state");
        torques.push(u[0]);
        let wrapped = Vector2::new(x[0].rem_euclid(TAU), x[1]);
        cost += STEP * swing_up_cost(&wrapped, &u);
        u
    });
    (path, torques, cost)
}

fn main() -> anyhow::Result<()> {
    let system = Pendulum::default();
    let grid = Grid::new([Axis::around(0.0, TAU, 50), Axis::range(-10.0, 10.0, 51)]);
    let settings = ValueIteration::new(grid, STEP)
        .with_discount(0.999)
        .with_tolerance(1e-6);
    let none = |_: &Vector2<f64>| false;
    let listed = timed("Nine torques", || {
        settings.solve(&system, &spread(-3.0, 3.0, 9), swing_up_cost, none)
    })?;
    let smooth = timed("Any torque", || {
        let effort = Effort::new(Vector1::new(1.0)).within(Vector1::new(3.0));
        settings.solve_smooth(
            &system,
            &effort,
            |x| swing_up_cost(x, &Vector1::zeros()),
            none,
        )
    })?;

    let starts = [
        Vector2::new(0.1, 0.0),
        Vector2::new(1.0, -2.0),
        Vector2::new(4.0, 3.0),
        Vector2::new(PI - 0.5, 0.0),
    ];
    println!(
        "Start            | cost over {SECONDS} s with nine torques, with any | off in the end"
    );
    for start in starts {
        let ((path, _, a), (other, _, b)) =
            (run(&listed.policy, start), run(&smooth.policy, start));
        let off = |path: &[Vector2<f64>]| path.last().map_or(f64::NAN, |x| (x[0] - PI).sin().abs());
        println!(
            "  {:5.2} {:5.2}    | {a:6.2} {b:6.2} | {:.4} {:.4}",
            start[0],
            start[1],
            off(&path),
            off(&other)
        );
    }
    let mut upright = 0;
    for i in 0..24 {
        for j in 0..17 {
            let start = Vector2::new(TAU * f64::from(i) / 24.0, f64::from(j) - 8.0);
            let end = run(&listed.policy, start).0.pop().expect("a path");
            upright += usize::from(end[0].cos() < -0.99 && end[1].abs() < 0.3);
        }
    }
    println!(
        "Upright after {SECONDS} s from {upright} of {} starts",
        24 * 17
    );

    let range = ((0.0, TAU), (-10.0, 10.0));
    let mut maps = [
        heat(
            "Cost-to-go, from 0 (dark) to 70",
            range,
            (0.0, 70.0),
            &Colormap::Viridis,
            |x| listed.cost_to_go.value(x).map_or(f64::NAN, |j| j[0]),
        ),
        heat(
            "Torque, from -3 (blue) to 3 (red)",
            range,
            (-3.0, 3.0),
            &Colormap::RdBu,
            |x| listed.policy.value(x).map_or(f64::NAN, |u| u[0]),
        ),
    ]
    .map(|map| map.x_label("angle").y_label("speed"));
    for (map, shade) in maps.iter_mut().zip([1.0, 0.0]) {
        for start in starts {
            let (path, _, _) = run(&listed.policy, start);
            // In pieces, because it must not cross the picture when it starts over.
            let mut piece: (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
            let mut pieces = Vec::new();
            for x in &path {
                let angle = x[0].rem_euclid(TAU);
                if piece.0.last().is_some_and(|last| (last - angle).abs() > PI) {
                    pieces.push(core::mem::take(&mut piece));
                }
                piece.0.push(angle);
                piece.1.push(x[1]);
            }
            pieces.push(piece);
            for (x, y) in &pieces {
                let line = Series::line(x, y)
                    .color(Colormap::Gray.color(shade))
                    .width(2);
                *map = map.clone().series(line);
            }
        }
    }
    let [cost, policy] = maps;

    let mut angles = LinePlot::new()
        .title("Angle from rest near the bottom")
        .x_label("s")
        .y_label("rad (upright: ±π)")
        .y_range(-4.0, 5.0);
    let mut torques = LinePlot::new()
        .title("Torque")
        .x_label("s")
        .y_label("N m")
        .y_range(-4.0, 6.0);
    for (name, solution) in [("nine torques", &listed), ("any torque", &smooth)] {
        let (path, torque, _) = run(&solution.policy, starts[0]);
        let times: Vec<f64> = (0..path.len()).map(|k| k as f64 * STEP).collect();
        let angle: Vec<f64> = path.iter().map(|x| x[0]).collect();
        angles = angles.series(Series::line(&times, &angle).label(name));
        torques = torques.series(Series::line(&times[1..], &torque).label(name));
    }
    let path = output_path("ua-dp", "pendulum_swing_up.png");
    Figure::new(2, 2)
        .panel_size(PANEL.0 + 100, PANEL.1)
        .panel(cost)
        .panel(policy)
        .panel(angles)
        .panel(torques)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
