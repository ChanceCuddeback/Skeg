//! The swing-up of the pendulum as a table for a chip (own experiment): dynamic programming runs on a computer, and what is left for the loop is
//! a lookup in `f32`.
//!
//! * How large the table is, and how long a lookup takes on this computer, for two to four states. It needs the same work in every state.
//! * `policy_on_chip.png`, left: the average cost of a swing-up over the size of the table. One kilobyte is enough, and with half of it, the policy fails.
//!   Right: the same over how often the loop runs. The table was made for 100 Hz. Down to 10 Hz it hardly matters, and at 5 Hz it fails.
//! * `swing_up.rs`: the table as a Rust module to compile into flash.
//!
//! Run: `cargo run --release -p ua-dp --bin policy_on_chip`

use core::f64::consts::TAU;
use std::{hint::black_box, time::Instant};

use skeg::{
    Policy,
    mesh::{Axis, Grid, Mesh},
    nalgebra::{SVector, Vector1, Vector2},
};
use skeg_lab_examples::output_path;
use skeg_lab_optimal::{
    System,
    dp::{NotConverged, ValueIteration, on_chip, rust_source},
    systems::Pendulum,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_dp::{PANEL, spread, swing_up_cost};

type Chip = Mesh<f32, Vec<[f32; 1]>, 2, 1>;

fn table(angles: usize, speeds: usize) -> Result<Chip, NotConverged> {
    let grid = Grid::new([
        Axis::around(0.0, TAU, angles),
        Axis::range(-10.0, 10.0, speeds),
    ]);
    let solution = ValueIteration::new(grid, 0.01)
        .with_discount(0.999)
        .with_tolerance(1e-5)
        .solve(
            &Pendulum::default(),
            &spread(-3.0, 3.0, 9),
            swing_up_cost,
            |_| false,
        )?;
    Ok(on_chip(&solution.policy))
}

/// How many of 60 starts end upright after 8 s if the loop runs every `hold` milliseconds, and the average cost.
fn swing_ups(policy: &Chip, hold: usize) -> (usize, f64) {
    const FINE: f64 = 1e-3;
    let system = Pendulum::default();
    let (mut upright, mut total) = (0, 0.0);
    for k in 0..60 {
        let start = Vector2::new(
            TAU * f64::from(k % 12) / 12.0,
            3.0 * f64::from(k / 12) - 6.0,
        );
        let (mut torque, mut step) = (Vector1::zeros(), 0);
        let end = system.simulate(&start, FINE, 8000, |_, x| {
            if step % hold == 0 {
                let reading = x.map(|x| x as f32);
                torque = policy
                    .command(&reading, 0.0)
                    .expect("a state")
                    .map(f64::from);
            }
            step += 1;
            total +=
                FINE * swing_up_cost(&Vector2::new(x[0].rem_euclid(TAU), x[1]), &torque) / 60.0;
            torque
        })[8000];
        upright += usize::from(end[0].cos() < -0.99 && end[1].abs() < 0.3);
    }
    (upright, total)
}

/// Bytes of the table, and nanoseconds per lookup in random-looking places: from N + 1 corners, and from all.
fn nanoseconds<const N: usize>(points: usize) -> (usize, f64, f64) {
    const CALLS: usize = 10_000;
    let grid = Grid::<f32, N>::new([Axis::range(-1.0, 1.0, points); N]);
    let mesh = Mesh::new(
        grid,
        (0..grid.nodes()).map(|k| [k as f32]).collect::<Vec<_>>(),
    );
    let states: Vec<SVector<f32, N>> = (0..1024)
        .map(|k| SVector::from_fn(|i, _| ((k * (7 + 4 * i) + i) as f32).sin()))
        .collect();
    let time = |look_up: &dyn Fn(&SVector<f32, N>) -> Option<Vector1<f32>>| {
        // The best of many, because other programs also run here.
        (0..300)
            .map(|_| {
                let start = Instant::now();
                for k in 0..CALLS {
                    black_box(look_up(black_box(&states[k % 1024])));
                }
                start.elapsed().as_secs_f64() * 1e9 / CALLS as f64
            })
            .fold(f64::INFINITY, f64::min)
    };
    let bytes = size_of_val(mesh.table());
    (
        bytes,
        time(&|x| mesh.value(x)),
        time(&|x| mesh.multilinear(x)),
    )
}

fn main() -> anyhow::Result<()> {
    println!("States | table     | N + 1 corners | all corners");
    for (n, (bytes, simplex, all)) in [
        (2, nanoseconds::<2>(51)),
        (3, nanoseconds::<3>(21)),
        (4, nanoseconds::<4>(15)),
    ] {
        println!("  {n}    | {bytes:6} B  | {simplex:6.1} ns     | {all:6.1} ns");
    }

    println!("\nTable        | upright | average cost, at 100 Hz");
    let (mut sizes, mut costs) = (Vec::new(), Vec::new());
    for (angles, speeds) in [(12, 13), (16, 17), (24, 25), (36, 37), (50, 51), (100, 101)] {
        let policy = table(angles, speeds)?;
        let bytes = size_of_val(policy.table());
        let (upright, cost) = swing_ups(&policy, 10);
        println!("  {bytes:6} B   | {upright} of 60 | {cost:.3}");
        sizes.push(bytes as f64);
        costs.push(cost);
    }

    let policy = table(50, 51)?;
    println!("\nLoop      | upright | average cost, with 10200 B");
    let (mut rates, mut by_rate) = (Vec::new(), Vec::new());
    for hold in [1, 2, 5, 10, 20, 50, 100, 200, 250] {
        let (upright, cost) = swing_ups(&policy, hold);
        let rate = 1000.0 / hold as f64;
        println!("  {rate:4.0} Hz | {upright} of 60 | {cost:.3}");
        rates.push(rate);
        by_rate.push(cost);
    }

    let source = output_path("ua-dp", "swing_up.rs");
    std::fs::write(&source, rust_source(&policy, "SWING_UP"))?;
    println!("Wrote {}", source.display());
    let plot = |title: &str, label: &str, x: &[f64], y: &[f64]| {
        LinePlot::new()
            .title(title)
            .x_label(label)
            .y_label("average cost of a swing-up")
            .log_x(true)
            .y_range(0.0, 1.1 * y.iter().copied().fold(0.0, f64::max))
            .series(Series::line(x, y))
            .series(Series::points(x, y))
    };
    let path = output_path("ua-dp", "policy_on_chip.png");
    Figure::new(1, 2)
        .panel_size(PANEL.0 + 40, PANEL.1)
        .panel(plot(
            "At 100 Hz",
            "size of the table in bytes",
            &sizes,
            &costs,
        ))
        .panel(plot(
            "With 10 kB",
            "rate of the loop in Hz",
            &rates,
            &by_rate,
        ))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
