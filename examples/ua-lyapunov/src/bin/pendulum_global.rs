//! A damped pendulum comes to rest from everywhere: a proof without knowing about energy.
//!
//! After the notes' "Global stability of the simple pendulum via SOS". The variables are `s = sin θ`, `1 − cos θ` and `θ̇`, so
//! the equations are polynomial without any error. The program looks for any quadratic `V` in them that falls everywhere except at the two
//! states of rest.
//!
//! Look at the contours: `V` resembles the energy but is tilted. Along `θ̇ = 0`, the energy does not fall, and `V` does.
//! The right panel shows both along one motion.
//!
//! Run: `cargo run --release -p ua-lyapunov --bin pendulum_global`

use std::f64::consts::PI;

use skeg::nalgebra::{self, Vector1, Vector2, vector};
use skeg_lab_core::{Mat, grid::linspace};
use skeg_lab_optimal::{System, region::global, sos::Polynomial, systems::Pendulum};
use skeg_lab_plot::{Figure, ImagePlot, LinePlot, Series};

fn main() -> anyhow::Result<()> {
    let model = Pendulum::default();
    let inertia = model.mass * model.length * model.length;
    let weight = model.mass * model.gravity * model.length;
    let [s, c, w] = Polynomial::variables();
    // c is 1 − cos θ, so that everything is 0 at rest.
    let rates = [
        &w - &c * &w,
        &s * &w,
        (&w * -model.damping - &s * weight) * (1.0 / inertia),
    ];
    let circle = &s * &s + &c * &c - &c * 2.0;
    let found = global::<3>(&rates, &[circle], 2, &[vector![0.0, 2.0, 0.0]])?;
    // Any multiple works. This one has the potential energy at θ = 90°.
    let v = &found.v * (weight / found.v.at(&[1.0, 1.0, 0.0]));
    println!("V = {v:.4}  (x0 = sin θ, x1 = 1 − cos θ, x2 = dθ/dt)");
    println!(
        "Energy = {:.4} x2² + {weight:.4} x1, and x0² + x1² = 2 x1",
        0.5 * inertia
    );
    for (proof, name) in found.certificates.iter().zip(["V", "−dV/dt"]) {
        println!(
            "{name} is a sum of {} squares: smallest eigenvalue {:.2}, needed {:.1e}",
            proof.squares().len(),
            proof.smallest,
            proof.needed
        );
    }
    let value = |x: &Vector2<f64>| v.at(&[x[0].sin(), 1.0 - x[0].cos(), x[1]]);
    let energy = |x: &Vector2<f64>| model.energy(x) + weight;

    let (rows, columns) = (201, 321);
    let speeds = linspace(10.0, -10.0, rows);
    let angles = linspace(-2.0 * PI, 2.0 * PI, columns);
    // Bands show the shape of the contours.
    let bands = |f: &dyn Fn(&Vector2<f64>) -> f64, title: &str| {
        let data = Mat::from_fn(rows, columns, |i, j| {
            (f(&vector![angles[j], speeds[i]]) / 1.25).floor().min(12.0)
        });
        ImagePlot::new(data)
            .title(format!("{title}: θ from −2π to 2π, speed from −10 to 10"))
            .stretch()
    };

    let motion = model.simulate(&vector![3.0, 0.0], 0.01, 1000, |_, _| Vector1::zeros());
    let times: Vec<f64> = (0..motion.len()).map(|k| k as f64 * 0.01).collect();
    let along = |f: &dyn Fn(&Vector2<f64>) -> f64| -> Vec<f64> { motion.iter().map(f).collect() };
    let lines = LinePlot::new()
        .title("Along one motion from θ = 3")
        .x_label("time in s")
        .series(Series::line(&times, &along(&value)).label("V"))
        .series(Series::line(&times, &along(&energy)).label("energy"));
    let path = skeg_lab_examples::output_path("ua-lyapunov", "pendulum_global.png");
    Figure::new(1, 3)
        .panel_size(480, 400)
        .panel(bands(&value, "V"))
        .panel(bands(&energy, "Energy"))
        .panel(lines)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
