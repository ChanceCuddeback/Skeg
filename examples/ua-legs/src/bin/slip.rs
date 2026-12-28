//! A mass on a springy leg runs (the examples on the spring-loaded inverted pendulum in the notes on running).
//!
//! * Left: the height of the next flight over that of this one, with the leg always at 30° at the touchdown. The map
//!   crosses the diagonal twice: near 0.877 m its slope is below 1 and the runner settles there by itself, and near 0.917 m
//!   it is above 1.
//! * Middle: the touchdown angle that gives the wanted next height at once (deadbeat control), for three heights.
//! * Right: running over ground that goes up and down by up to 5 cm. A fixed angle gets lost. Deadbeat control that knows
//!   the ground keeps the height. So does, for about 20 hops, a runner that does *not* know the ground, but turns its leg
//!   during the fall just so that the angle is right whenever the foot lands (after Ernst, Geyer and Blickhan). But it
//!   never looks at its height either, and at this height tiny errors grow by two thirds with each hop, until they show.
//!
//! Run: `cargo run --release -p ua-legs --bin slip`

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    hybrid::{Moment, Precision, simulate},
    skeg::nalgebra::{Vector1, Vector4},
    walking::Slip,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_legs::staircase;

/// Dimensionless energy of the notes.
const ENERGY: f64 = 1.61;
/// The height to keep in m.
const WANTED: f64 = 0.95;
const HOPS: usize = 40;

/// The value at `x` on straight lines through points with increasing `xs`.
fn lookup(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let k = xs.partition_point(|&v| v < x).clamp(1, xs.len() - 1);
    let part = ((x - xs[k - 1]) / (xs[k] - xs[k - 1])).clamp(0.0, 1.0);
    ys[k - 1] + (ys[k] - ys[k - 1]) * part
}

fn main() -> anyhow::Result<()> {
    let runner = Slip::default();
    let precise = Precision::default();
    let energy = runner.scaled_energy(ENERGY);
    let weight = runner.mass * runner.gravity;
    let thirty = 30_f64.to_radians();
    let next = |z: f64, angle: f64| runner.hop(&precise, energy, z, angle);

    // The map at a fixed angle.
    let heights = linspace(thirty.cos() + 1e-4, 0.95, 60);
    let after: Vec<f64> = heights
        .iter()
        .map(|&z| next(z, thirty).map_or(f64::NAN, |h| h.height))
        .collect();
    println!(
        "Runner of {} kg with a leg of {} m, touchdown at 30°:",
        runner.mass, runner.length
    );
    for ends in heights.windows(2).zip(after.windows(2)) {
        let ([z0, z1], [n0, n1]) = ends else {
            unreachable!("pairs")
        };
        if (n0 - z0) * (n1 - z1) < 0.0 {
            let mut z = 0.5 * (z0 + z1);
            for _ in 0..20 {
                let hop = next(z, thirty).expect("between two that run");
                z -= (hop.height - z) / (hop.by_height - 1.0);
            }
            let hop = next(z, thirty).expect("between two that run");
            println!(
                "  {z:.5} m repeats, with slope {:.4}, {:.3} m/s, {:.3} m per hop",
                hop.by_height, hop.speed, hop.distance
            );
        }
    }
    let gray = RGBColor(160, 160, 160);
    let mut map = LinePlot::new()
        .title("Height of the next flight, leg at 30°")
        .x_label("height now (m)")
        .y_label("next height (m)")
        .x_range(0.866, 0.95)
        .y_range(0.866, 1.0)
        .series(Series::line(&heights, &heights).color(gray).width(1))
        .series(
            Series::line(&heights, &after)
                .color(PALETTE[0])
                .label("map"),
        );
    for (i, start) in [0.9145, 0.9187].into_iter().enumerate() {
        let (x, y) = staircase(start, 12, |z| next(z, thirty).map(|h| h.height));
        let label = format!("from {start} m");
        map = map.series(
            Series::line(&x, &y)
                .color(PALETTE[i + 1])
                .width(1)
                .label(label),
        );
    }

    // Deadbeat control.
    let within = [38_f64.to_radians(), 8_f64.to_radians()];
    let mut law = LinePlot::new()
        .title("Touchdown angle for the wanted next height")
        .x_label("height now (m)")
        .y_label("angle (degrees)")
        .y_range(10.0, 45.0);
    let now = linspace(0.88, 1.3, 60);
    for (i, target) in [0.9, WANTED, 1.1].into_iter().enumerate() {
        let angles = now.iter().map(|&z| {
            runner
                .deadbeat(&precise, energy, z, target, within)
                .map_or(f64::NAN, f64::to_degrees)
        });
        let angles: Vec<f64> = angles.collect();
        law = law.series(
            Series::line(&now, &angles)
                .color(PALETTE[i])
                .label(format!("to {target} m")),
        );
    }

    // The leg angle over the time since the highest point, for a runner that does not know how high the ground is.
    let grounds = linspace(0.055, -0.055, 45);
    let steps = grounds.iter().map(|&ground| {
        let left = energy - weight * ground;
        let height = WANTED - ground;
        runner.deadbeat(&precise, left, height, height, within)
    });
    let angles: Vec<f64> = steps.collect::<Option<_>>().expect("in reach");
    let times: Vec<f64> = grounds
        .iter()
        .zip(&angles)
        .map(|(g, a)| (2.0 * (WANTED - g - runner.length * a.cos()) / runner.gravity).sqrt())
        .collect();
    println!(
        "Blind runner: the leg goes from {:.2}° to {:.2}° between {:.0} ms and {:.0} ms after the highest point",
        angles[0].to_degrees(),
        angles[44].to_degrees(),
        1e3 * times[0],
        1e3 * times[44]
    );

    let level = runner
        .deadbeat(&precise, energy, WANTED, WANTED, within)
        .expect("in reach");
    let mut rng = StdRng::seed_from_u64(3);
    let ground: Vec<f64> = (0..HOPS).map(|_| rng.random_range(-0.05..0.05)).collect();
    let mut rough = LinePlot::new()
        .title("Highest points above rough ground")
        .x_label("hop")
        .y_label("height (m)")
        .y_range(-0.1, 1.8);
    let index: Vec<f64> = (0..=HOPS).map(|k| k as f64).collect();
    let hop = runner
        .hop(&precise, energy, WANTED, level)
        .expect("in reach");
    println!(
        "An error of the height grows by {:.3} per hop at a fixed angle of {:.3}°",
        hop.by_height,
        level.to_degrees()
    );
    println!("On rough ground, wanted {WANTED} m:");
    for (i, label) in [
        "fixed angle",
        "deadbeat, sees the ground",
        "blind, swings the leg",
    ]
    .into_iter()
    .enumerate()
    {
        let (mut height, mut all) = (WANTED, vec![WANTED]);
        for &g in &ground {
            // Seen from the ground of this step.
            let (left, above) = (energy - weight * g, height - g);
            let landed = match i {
                0 => runner
                    .hop(&precise, left, above, level)
                    .filter(|h| h.speed > 0.0)
                    .map(|h| h.height),
                1 => {
                    let angle = runner.deadbeat(&precise, left, above, WANTED - g, within);
                    angle
                        .and_then(|a| runner.hop(&precise, left, above, a))
                        .map(|h| h.height)
                }
                _ => {
                    // The time since the highest point is −ż / g.
                    let leg = |now: &Moment<'_, 4>| {
                        let falling = -now.state[3] / runner.gravity;
                        Vector1::new(lookup(&times, &angles, falling))
                    };
                    let speed = runner.apex_speed(left, above).expect("enough energy");
                    let start = Vector4::new(0.0, above, speed, 0.0);
                    let once = Precision {
                        max_events: 3,
                        ..precise
                    };
                    let run = simulate(&runner, &once, Slip::FALL, start, 3.0, leg);
                    (run.events.len() == 3).then_some(run.state[1])
                }
            };
            let Some(landed) = landed else { break };
            height = landed + g;
            all.push(height);
        }
        let worst = all.iter().fold(0.0_f64, |m, z| m.max((z - WANTED).abs()));
        let end = if all.len() > HOPS {
            "runs all the way".into()
        } else {
            format!("falls after {} hops", all.len() - 1)
        };
        println!("  {label}: {end}, up to {:.2} mm off", 1e3 * worst);
        let line = Series::line(&index[..all.len()], &all)
            .color(PALETTE[i])
            .label(label);
        rough = rough.series(if i == 2 { line.dashed().width(4) } else { line });
    }
    rough = rough.series(
        Series::points(&index[1..], &ground)
            .color(gray)
            .label("ground"),
    );

    let path = skeg_lab_examples::output_path("ua-legs", "slip.png");
    Figure::new(1, 3)
        .panel_size(560, 480)
        .panel(map)
        .panel(law)
        .panel(rough)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
