//! Two stiff legs walk down a slope (the example on the compass gait in the notes on walking), and a motor at the hip
//! that helps (an own experiment on the "transverse LQR" of the notes on limit cycles).
//!
//! * Upper left: angle and rate of both legs, from the start of the notes without a motor. The path settles on a cycle: the
//!   upper part is the leg on the ground, and the lower loop the swinging one.
//! * Upper right: the distance from the cycle at each step, without and with the motor. The slopes are the largest
//!   multipliers (dashed).
//! * Lower left: whether the walker still walks after 20 steps if the standing leg starts slower or faster than it should. The motor
//!   (30 N m, a new torque every 5 ms) makes the range wider.
//! * Lower right: the torque after a push. It is small and dies out: on the cycle no motor is needed.
//!
//! Run: `cargo run --release -p ua-legs --bin compass_gait`

use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    hybrid::{Moment, Precision, find_cycle, simulate},
    skeg::nalgebra::{Matrix1, SMatrix, Vector1, Vector4},
    transverse::OrbitLqr,
    walking::CompassGait,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_legs::portrait;

fn main() -> anyhow::Result<()> {
    let walker = CompassGait::default();
    let precise = Precision::default();
    let start = Vector4::new(0.0, 0.0, 0.4, -2.0);
    let none = |_: &Moment<'_, 4>| Vector1::zeros();
    let run = simulate(&walker, &precise, 0, start, 20.0, none);
    let settled = run.events[run.events.len() - 1].after;
    let cycle = find_cycle(&walker, &precise, 0, &settled, &Vector1::zeros(), 3.0)?;
    println!("Compass gait on a slope of {} rad:", walker.slope);
    println!(
        "  a step takes {:.6} s and is {:.4} m long",
        cycle.seconds(),
        walker.stride(&cycle.start())
    );
    println!("  state after an impact {:.6?}", cycle.start().as_slice());
    let show = |values: &[skeg_lab_core::C64]| {
        let texts = values.iter().map(|m| format!("{:.4}{:+.4}i", m.re, m.im));
        texts.collect::<Vec<_>>().join(", ")
    };
    println!(
        "  multipliers without a motor: {}",
        show(&cycle.multipliers())
    );

    let weight = SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0));
    let lqr = OrbitLqr::transverse::<3>(&walker, &cycle, &weight, &Matrix1::new(0.1), 500)?;
    println!(
        "  multipliers with the hip motor: {}",
        show(&lqr.multipliers)
    );
    let motor = |now: &Moment<'_, 4>| {
        lqr.by_state(0, now.state)
            .map_or_else(Vector1::zeros, |(u, _)| u)
    };

    let mut cycles = LinePlot::new()
        .title("From the start of the notes to the cycle")
        .x_label("angle (rad)")
        .y_label("rate (rad/s)")
        .x_range(-0.4, 0.4)
        .y_range(-2.6, 3.0);
    for (i, label) in ["standing leg", "swinging leg"].into_iter().enumerate() {
        for (k, line) in portrait(&run, i, i + 2).into_iter().enumerate() {
            let line = line.color(PALETTE[i]).width(1);
            cycles = cycles.series(if k == 0 { line.label(label) } else { line });
        }
    }

    let push = Vector4::new(0.0, 0.0, -0.02, 0.05);
    let mut distances = LinePlot::new()
        .title("Distance from the cycle after a small push")
        .x_label("step")
        .y_label("|state − cycle| after the impact")
        .log_y(true)
        .y_range(1e-9, 10.0);
    let mut pushed = Vec::new();
    for (i, label) in ["no motor", "hip motor"].into_iter().enumerate() {
        let run = if i == 0 {
            simulate(&walker, &precise, 0, cycle.start() + push, 12.0, none)
        } else {
            simulate(&walker, &precise, 0, cycle.start() + push, 12.0, motor)
        };
        let gaps: Vec<f64> = run
            .events
            .iter()
            .map(|e| (e.after - cycle.start()).norm())
            .collect();
        let steps: Vec<f64> = (1..=gaps.len()).map(|k| k as f64).collect();
        let size = if i == 0 {
            cycle.multipliers()[0].norm()
        } else {
            lqr.multipliers[0].norm()
        };
        let guide: Vec<f64> = steps.iter().map(|k| gaps[0] * size.powf(k - 1.0)).collect();
        println!(
            "  {label}: {:.1e} after step 1, {:.1e} after step 10",
            gaps[0], gaps[9]
        );
        distances = distances
            .series(Series::line(&steps, &gaps).color(PALETTE[i]).label(label))
            .series(
                Series::line(&steps, &guide)
                    .color(PALETTE[i])
                    .dashed()
                    .width(1),
            );
        pushed.push(run);
    }

    // The motor gets a new torque every 5 ms, of at most 30 N m. Far from the cycle the nearest place on it can jump.
    let quick = Precision {
        tolerance: 1e-8,
        ..precise
    };
    let walks = |change: f64, with_motor: bool| {
        let mut x = cycle.start() + Vector4::new(0.0, 0.0, change, 0.0);
        let (mut steps, mut last) = (0, 0);
        for sample in 0..4000 {
            let u = lqr.by_state(0, &x).filter(|_| with_motor);
            let u = u.map_or(0.0, |(u, _)| u[0].clamp(-30.0, 30.0));
            let run = simulate(&walker, &quick, 0, x, 0.005, |_| Vector1::new(u));
            x = run.state;
            if let Some(event) = run.events.first() {
                (steps, last) = (steps + 1, sample);
                if walker.stride(&event.after) < 0.2 {
                    return false;
                }
                if steps == 20 {
                    return (event.after - cycle.start()).norm() < 0.05;
                }
            }
            // No step for 2 s, or it spins.
            if sample - last > 400 || x.amax() > 20.0 {
                return false;
            }
        }
        false
    };
    let mut ranges = LinePlot::new()
        .title("Which changes of the standing leg's rate it survives")
        .x_label("change at the start of a step (rad/s)")
        .y_label("walks (1) or falls (0)")
        .y_range(-0.1, 1.5);
    let changes = linspace(-0.5, 1.0, 301);
    for (i, label) in ["no motor", "hip motor"].into_iter().enumerate() {
        let good: Vec<bool> = changes.iter().map(|&c| walks(c, i == 1)).collect();
        // The range around no change.
        let zero = changes.partition_point(|&c| c < -1e-9);
        let low = (0..=zero)
            .rev()
            .take_while(|&k| good[k])
            .last()
            .map_or(0.0, |k| changes[k]);
        let high = (zero..good.len())
            .take_while(|&k| good[k])
            .last()
            .map_or(0.0, |k| changes[k]);
        println!("  {label}: walks on after a change of {low:.3} to {high:.3} rad/s");
        let level: Vec<f64> = good
            .iter()
            .map(|&g| {
                if g {
                    1.0 - 0.04 * i as f64
                } else {
                    0.04 * i as f64
                }
            })
            .collect();
        ranges = ranges.series(
            Series::line(&changes, &level)
                .color(PALETTE[i])
                .label(label),
        );
    }

    let (mut times, mut torques) = (Vec::new(), Vec::new());
    for piece in &pushed[1].pieces {
        times.extend(&piece.path.times);
        torques.extend(piece.path.inputs.iter().map(|u| u[0]));
    }
    let worst = torques.iter().fold(0.0_f64, |m, u: &f64| m.max(u.abs()));
    println!("  largest torque after the push: {worst:.3} N m");
    let torque = LinePlot::new()
        .title("Torque of the hip motor after the push")
        .x_label("time (s)")
        .y_label("torque (N m)")
        .x_range(0.0, 6.0)
        .series(Series::line(&times, &torques));

    let path = skeg_lab_examples::output_path("ua-legs", "compass_gait.png");
    Figure::new(2, 2)
        .panel_size(620, 440)
        .panel(cycles)
        .panel(distances)
        .panel(ranges)
        .panel(torque)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
