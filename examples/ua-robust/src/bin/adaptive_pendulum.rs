//! A pendulum follows a motion without knowing its mass, and learns it on the way (own experiment for "Online estimation and adaptive control" in the notes).
//!
//! The controller starts from 30 % of the true parameters. After 15 s, somebody doubles the mass. Everything runs in `f32`, 500 times per second,
//! with noise on both sensors, as on a chip.
//!
//! `adaptive_pendulum.png`:
//!
//! * Top: the tracking error, with adaptation and with the first guess kept.
//! * Bottom: the parameters. `m g l` is found within a second or two, because the motion shows it most. The damping comes last and stays inexact, which does not harm the
//!   task: a controller of this kind learns only what the task needs.
//!
//! Run: `cargo run --release -p ua-robust --bin adaptive_pendulum`

use std::time::Instant;

use rand::{SeedableRng, rngs::StdRng};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Vector1, Vector2, Vector3},
};
use skeg_lab_optimal::{
    System,
    identify::{Adaptive, PendulumForces, Tracking},
    systems::Pendulum,
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use ua_robust::normal;

const DT: f64 = 2e-3;
const SECONDS: f64 = 30.0;
const NOISE: f64 = 2e-3;

fn lumped(p: &Pendulum) -> Vector3<f64> {
    let inertia = p.mass * p.length * p.length;
    Vector3::new(inertia, p.damping, p.mass * p.gravity * p.length)
}

fn main() -> anyhow::Result<()> {
    let light = Pendulum::default();
    let heavy = Pendulum { mass: 2.0, ..light };
    let steps = (SECONDS / DT) as usize;
    let times: Vec<f64> = (0..steps).map(|k| k as f64 * DT).collect();
    let mut errors = LinePlot::new()
        .title("Tracking error")
        .y_label("rad")
        .y_range(-0.7, 0.7);
    let mut learned = Vec::new();
    println!("                 RMS error from 10 to 15 s, and from 25 to 30 s");
    for (name, rate) in [("first guess kept", 0.0), ("adaptive", 1.0)] {
        let mut control = Adaptive::new(
            PendulumForces,
            (lumped(&light) * 0.3).cast::<f32>(),
            5.0,
            Vector1::new(1.0),
            Vector3::new(0.1, 0.1, 20.0) * rate,
        )
        .with_limits(Vector3::new(0.01, 0.0, 0.0), Vector3::new(5.0, 1.0, 50.0));
        let mut rng = StdRng::seed_from_u64(1);
        let mut x = Vector2::zeros();
        let (mut off, mut spent) = (Vec::with_capacity(steps), 0.0);
        learned.clear();
        for &t in &times {
            let (s, c) = (2.0 * t).sin_cos();
            let (s2, c2) = (3.3 * t).sin_cos();
            let input = Tracking {
                q: Vector1::new((x[0] + NOISE * normal(&mut rng)) as f32),
                v: Vector1::new((x[1] + 5.0 * NOISE * normal(&mut rng)) as f32),
                wanted_q: Vector1::new((s + 0.5 * s2) as f32),
                wanted_v: Vector1::new((2.0 * c + 1.65 * c2) as f32),
                wanted_a: Vector1::new((-4.0 * s - 5.445 * s2) as f32),
            };
            off.push(x[0] - s - 0.5 * s2);
            learned.push(control.parameters().cast::<f64>());
            let before = Instant::now();
            let u = control.step(&input, Elapsed::seconds(DT as f32));
            spent += before.elapsed().as_secs_f64();
            let u = u.ok_or_else(|| anyhow::anyhow!("no command"))?;
            let plant = if t < 15.0 { light } else { heavy };
            x = plant.step(&x, &u.cast(), DT);
        }
        let rms = |from: f64| {
            let part = &off[(from / DT) as usize..((from + 5.0) / DT) as usize];
            (part.iter().map(|e| e * e).sum::<f64>() / part.len() as f64).sqrt()
        };
        println!(
            "{name:<18} {:.4} rad, {:.4} rad, {:.0} ns per step",
            rms(10.0),
            rms(25.0),
            1e9 * spent / steps as f64
        );
        errors = errors.series(Series::line(&times, &off).label(name));
    }
    let mut parameters = LinePlot::new()
        .title("Parameters, relative to those of the light pendulum")
        .x_label("s")
        .y_range(0.0, 3.6);
    let truth = lumped(&light);
    for (i, name) in ["m l^2", "damping", "m g l"].into_iter().enumerate() {
        let values: Vec<f64> = learned.iter().map(|p| p[i] / truth[i]).collect();
        parameters = parameters.series(Series::line(&times, &values).label(name));
    }
    parameters = parameters.series(
        Series::line(&[0.0, 15.0, 15.0, 30.0], &[1.0, 1.0, 2.0, 2.0])
            .color(Colormap::Gray.color(0.3))
            .dashed()
            .label("true mass"),
    );
    let path = skeg_lab_examples::output_path("ua-robust", "adaptive_pendulum.png");
    Figure::new(2, 1)
        .panel_size(900, 340)
        .panel(errors)
        .panel(parameters)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
