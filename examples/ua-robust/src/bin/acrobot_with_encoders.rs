//! An acrobot balances with encoders only (the notes' notebook `acrobot_w_encoders`).
//!
//! Only both angles are measured. An observer estimates the velocities, and an LQR acts on the estimate.
//!
//! * `acrobot_with_encoders.png`, left: the angles, from the start of the notebook. Even for this small push of 0.1 rad, the way back leads far out,
//!   because the estimated velocities are wrong at first.
//! * Middle: the error of the estimate.
//! * Right: how the push at the start may be. With the state measured, the LQR gets back from the most. The observer costs a part of that, and if
//!   it uses straight lines, as on the chip, more than half of what is left.
//!
//! Run: `cargo run --release -p ua-robust --bin acrobot_with_encoders`

use std::f64::consts::PI;

use skeg::nalgebra::{Matrix1, Matrix2, Matrix2x4, SMatrix, Vector1, Vector4};
use skeg_lab_optimal::{System, output_feedback::Balance, robust::Cost, systems::Acrobot};
use skeg_lab_plot::{Figure, LinePlot, Series};

const DT: f64 = 2e-3;

fn main() -> anyhow::Result<()> {
    let acrobot = Acrobot::default();
    let q = SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0));
    let cost = Cost::new(q, Matrix1::new(1.0));
    let upright = Vector4::new(PI, 0.0, 0.0, 0.0);
    let balance = Balance::new(
        &acrobot,
        Matrix2x4::identity(),
        (upright, Vector1::zeros()),
        &cost,
        (SMatrix::identity(), Matrix2::identity() * 0.1),
    )?;
    println!("K = {:.1}", balance.gain);
    let poles: Vec<String> = balance.poles().iter().map(|p| format!("{p:.2}")).collect();
    println!("eigenvalues: {}", poles.join(", "));

    let push = Vector4::new(0.1, -0.1, 0.0, 0.0);
    let steps = 4000;
    let (x, e) = balance.simulate(&acrobot, &acrobot, (upright + push, upright), DT, steps);
    let times: Vec<f64> = (0..=steps).map(|k| k as f64 * DT).collect();
    let column = |f: &dyn Fn(usize) -> f64| -> Vec<f64> { (0..=steps).map(f).collect() };
    let mut angles = LinePlot::new()
        .title("Angles")
        .x_label("s")
        .y_label("rad")
        .y_range(-0.8, 2.0);
    let mut errors = LinePlot::new()
        .title("Error of the estimate")
        .x_label("s")
        .y_label("rad and rad/s")
        .x_range(0.0, 1.5);
    for (i, name) in ["shoulder", "elbow"].into_iter().enumerate() {
        angles =
            angles.series(Series::line(&times, &column(&|k| x[k][i] - upright[i])).label(name));
    }
    for (i, name) in ["shoulder", "elbow", "shoulder velocity", "elbow velocity"]
        .into_iter()
        .enumerate()
    {
        errors = errors.series(Series::line(&times, &column(&|k| x[k][i] - e[k][i])).label(name));
    }

    // Which pushes of the form s · (0.1, −0.1) can each one take?
    let linear = balance.linear();
    let sizes: Vec<f64> = (0..=60).map(|k| 0.05 * f64::from(k)).collect();
    let mut recover = LinePlot::new()
        .title("Largest angle on the way back")
        .x_label("push in units of (0.1, -0.1) rad")
        .y_label("rad")
        .x_range(0.0, 3.0)
        .y_range(0.0, 7.0);
    println!("Largest push that it gets back from, in units of the one in the notebook:");
    for (name, kind) in [
        ("state measured", 0),
        ("observer", 1),
        ("observer, straight lines", 2),
    ] {
        let mut most = Vec::new();
        for size in &sizes {
            let start = upright + push * *size;
            let path = match kind {
                0 => acrobot.simulate(&start, DT, steps, |_, x| balance.command(x)),
                1 => {
                    balance
                        .simulate(&acrobot, &acrobot, (start, upright), DT, steps)
                        .0
                }
                _ => {
                    balance
                        .simulate(&acrobot, &linear, (start, upright), DT, steps)
                        .0
                }
            };
            let off = |x: &Vector4<f64>| (x[0] - PI).abs().max(x[1].abs());
            if off(&path[steps]).is_nan() || off(&path[steps]) > 0.1 {
                break;
            }
            most.push(path.iter().map(off).fold(0.0, f64::max));
        }
        println!("  {name}: {:.2}", sizes[most.len() - 1]);
        recover = recover.series(
            Series::line(&sizes[..most.len()], &most)
                .width(3)
                .label(name),
        );
    }
    let path = skeg_lab_examples::output_path("ua-robust", "acrobot_with_encoders.png");
    Figure::new(1, 3)
        .panel_size(500, 420)
        .panel(angles)
        .panel(errors)
        .panel(recover)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
