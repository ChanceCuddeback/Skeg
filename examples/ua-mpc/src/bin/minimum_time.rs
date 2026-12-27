//! The fastest way to stop a brick on ice at a point.
//!
//! This is the example "Trajectory optimization for the Double Integrator" of the notes, which finds by hand that
//! 2.83 s are enough from 2 m away, with steps of 0.01 s. The answer in continuous time is known: full power one
//! way, then the other, and 2 √2 = 2.828 s.
//!
//! * Left: ways to the origin from eight states. They all end along the same two parabolas (gray), on
//!   which a brick at full power just comes to rest at the origin.
//! * Middle: the push. With long steps, the smallest number of them leaves some time to spare, so many plans are
//!   equally fast, and this is one from the middle. With short steps, only full power is left.
//! * Right: how much longer it takes than the known answer. It is never faster, and here less than a step
//!   slower.
//!
//! Run: `cargo run --release -p ua-mpc --bin minimum_time`

use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    minimum_time::MinimumTime,
    nalgebra::{Matrix2, Vector2},
    skeg::design::Sampled,
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use ua_mpc::{brick, path, within};

/// The fastest time in continuous time.
fn known(x: &Vector2<f64>) -> f64 {
    let flip = if x.x + x.y * x.y.abs() / 2.0 >= 0.0 {
        1.0
    } else {
        -1.0
    };
    let (q, v) = (x.x * flip, x.y * flip);
    v + 2.0 * (v * v / 2.0 + q).max(0.0).sqrt()
}

fn problem(model: Sampled<f64, 2, 1>) -> MinimumTime<2, 1> {
    MinimumTime {
        model,
        inputs: within(&[1.0]),
        target: Vector2::zeros(),
    }
}

fn main() -> anyhow::Result<()> {
    let start = Vector2::new(-2.0, 0.0);
    // The model of the notes moves the position with the speed before the push (Euler's method).
    let euler = Sampled {
        transition: Matrix2::new(1.0, 0.01, 0.0, 1.0),
        input: Vector2::new(0.0, 0.01),
    };
    let plan = problem(euler).solve(&start, 400)?;
    println!(
        "As in the notes: {} steps of 0.01 s; theirs has 283",
        plan.steps()
    );

    let speeds = linspace(-2.2, 2.2, 101);
    let parabola: Vec<Vector2<f64>> = speeds
        .iter()
        .map(|&v| Vector2::new(-v * v.abs() / 2.0, v))
        .collect();
    let mut plane = LinePlot::new()
        .title("Position and speed")
        .x_label("position (m)")
        .y_label("speed (m/s)")
        .y_range(-2.3, 2.3)
        .series(path(&parabola).color(Colormap::Gray.color(0.75)).width(5));
    for (i, (q, v)) in [
        (-2.0, 0.0),
        (2.0, 0.0),
        (2.0, 1.0),
        (-2.0, -1.0),
        (-0.5, 1.5),
        (0.5, -1.5),
        (-3.0, 1.0),
        (3.0, -1.0),
    ]
    .into_iter()
    .enumerate()
    {
        let plan = problem(brick(0.05)).solve(&Vector2::new(q, v), 400)?;
        let color = Colormap::Viridis.color(i as f64 / 8.0);
        plane = plane
            .series(path(&plan.states).color(color).width(2))
            .series(Series::points(&[q], &[v]).color(color).width(5));
    }

    let mut push = LinePlot::new()
        .title("Push from 2 m away")
        .x_label("time (s)")
        .y_label("push (N)")
        .y_range(-1.2, 1.9);
    for dt in [0.4, 0.1, 0.03] {
        let plan = problem(brick(dt)).solve(&start, 1000)?;
        // Each push holds for a whole step.
        let mut stairs = Vec::new();
        for (k, u) in plan.inputs.iter().enumerate() {
            stairs.push(Vector2::new(k as f64 * dt, u[0]));
            stairs.push(Vector2::new((k + 1) as f64 * dt, u[0]));
        }
        push = push.series(path(&stairs).label(format!("steps of {dt} s")).width(2));
    }

    let mut late = LinePlot::new()
        .title("Slower than the known answer")
        .x_label("length of a step (s)")
        .y_label("seconds")
        .log_x(true)
        .y_range(0.0, 0.65);
    let lengths = [0.4, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03];
    println!("\nstep (s)   from (-2, 0)   from (1, 1)   from (-1, 2), in seconds");
    let starts = [(-2.0, 0.0), (1.0, 1.0), (-1.0, 2.0)].map(|(q, v)| Vector2::new(q, v));
    let mut gaps = vec![Vec::new(); starts.len()];
    for dt in lengths {
        print!("{dt:>8}");
        for (start, gaps) in starts.iter().zip(&mut gaps) {
            let time = problem(brick(dt)).solve(start, 1000)?.steps() as f64 * dt;
            print!("   {time:>10.3}");
            gaps.push(time - known(start));
        }
        println!();
    }
    println!(
        "   known   {:>10.3}   {:>10.3}   {:>10.3}",
        known(&starts[0]),
        known(&starts[1]),
        known(&starts[2])
    );
    for (start, gaps) in starts.iter().zip(&gaps) {
        anyhow::ensure!(gaps.iter().all(|gap| *gap > -1e-9), "faster than possible");
        let label = format!("from ({}, {})", start.x, start.y);
        late = late.series(Series::line(&lengths, gaps).label(label).width(2));
    }
    late = late.series(
        Series::line(&lengths, &lengths)
            .label("one step")
            .color(Colormap::Gray.color(0.6))
            .dashed(),
    );
    let file = skeg_lab_examples::output_path("ua-mpc", "minimum_time.png");
    Figure::new(1, 3)
        .panel_size(520, 440)
        .panel(plane)
        .panel(push)
        .panel(late)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
