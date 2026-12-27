//! A brick on ice from -2 m to rest at 0: convex problems against the known optimum (after the notebook
//! `double_integrator`).
//!
//! * Top left: the least effort `∫ u² dt` for a force of at most 1 N, for four durations. With much time, the
//!   force is a straight line. The less there is, the more of it is cut off at the limit, and at 2.83 s
//!   (2 √2) only full force and full brake are left. That is the shortest time.
//! * Top right: the same motions as speed over position.
//! * Bottom left: what "small" means. The sum of the squares spreads the work; the sum of the sizes leaves the
//!   force at 0 for as long as it can; the largest size does whatever is not the largest at the moment.
//! * Bottom right: how far the planned force without limits is from the exact line, for more and more steps.
//!   With Euler steps, as in the notebook, the error falls with the step. With steps that hold the
//!   force and are otherwise exact, it falls with its square.
//!
//! Run: `cargo run --release -p ua-trajopt --bin double_integrator_plans`

use skeg::nalgebra::{self, Vector1, Vector2, matrix};
use skeg_lab_optimal::transcription::{Limits, LinearAnswer, LinearPlan, Norm};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_trajopt::element;

/// To rest at 0 in this time, with the least effort.
fn plan(duration: f64, steps: usize, is_euler: bool) -> LinearPlan<2, 1> {
    let dt = duration / steps as f64;
    let mut plan = if is_euler {
        LinearPlan::new(matrix![1.0, dt; 0.0, 1.0], matrix![0.0; dt], steps)
    } else {
        LinearPlan::held(&matrix![0.0, 1.0; 0.0, 0.0], &matrix![0.0; 1.0], dt, steps)
    };
    plan.start = Vector2::new(-2.0, 0.0);
    plan.end = Limits::at(Vector2::zeros());
    plan.input_weight = Vector1::new(dt);
    plan
}

/// The input as a staircase.
fn stairs(best: &LinearAnswer<2, 1>, duration: f64) -> (Vec<f64>, Vec<f64>) {
    let dt = duration / best.inputs.len() as f64;
    best.inputs
        .iter()
        .enumerate()
        .flat_map(|(k, u)| [(k as f64 * dt, u[0]), ((k + 1) as f64 * dt, u[0])])
        .unzip()
}

fn main() -> anyhow::Result<()> {
    let mut forces = LinePlot::new()
        .title("Least effort with |u| ≤ 1 N")
        .x_label("time in s")
        .y_label("force in N")
        .y_range(-1.2, 1.9);
    let mut phases = LinePlot::new()
        .title("The same motions")
        .x_label("position in m")
        .y_label("speed in m/s")
        .y_range(0.0, 2.0);
    println!("Least effort with a force of at most 1 N:");
    for duration in [2.83, 3.0, 3.5, 5.0] {
        let mut plan = plan(duration, 100, false);
        plan.input = Limits::within(Vector1::new(1.0));
        let best = plan.transcribe()?;
        let full = best.inputs.iter().filter(|u| u[0].abs() > 0.999).count();
        println!(
            "  {duration} s: ∫u² = {:.4}, at the limit for {full} % of the time",
            best.cost
        );
        let (t, u) = stairs(&best, duration);
        let label = format!("{duration} s");
        forces = forces.series(Series::line(&t, &u).label(label.clone()));
        phases = phases.series(
            Series::line(&element(&best.states, 0), &element(&best.states, 1)).label(label),
        );
    }

    let mut norms = LinePlot::new()
        .title("What to keep small: |q| + 0.5 |v| + 2 |u| for 5 s")
        .x_label("time in s")
        .y_label("force in N")
        .y_range(-1.2, 1.9);
    println!("Three ways to measure size, 50 steps of 0.1 s:");
    for (norm, label) in [
        (Norm::Two, "sum of squares"),
        (Norm::One, "sum of sizes"),
        (Norm::Infinity, "largest size"),
    ] {
        let mut plan = plan(5.0, 50, false);
        plan.input = Limits::within(Vector1::new(1.0));
        plan.norm = norm;
        plan.state_weight = Vector2::new(1.0, 0.5);
        plan.input_weight = Vector1::new(2.0);
        let (best, shot) = (plan.transcribe()?, plan.shoot()?);
        println!(
            "  {label}: cost {:.6}, by shooting {:.6}, no force in {} steps",
            best.cost,
            shot.cost,
            best.inputs.iter().filter(|u| u[0].abs() < 1e-6).count()
        );
        let (t, u) = stairs(&best, 5.0);
        norms = norms.series(Series::line(&t, &u).label(label));
    }

    let counts = [5, 10, 20, 40, 80, 160, 320];
    let mut errors = LinePlot::new()
        .title("Error of the planned force in 3 s, no limit")
        .x_label("steps")
        .y_label("largest error in N")
        .log_x(true)
        .log_y(true)
        .y_range(1e-6, 100.0);
    println!("Largest error of the force against 12 (T/2 − t) q / T³ in the middle of each step:");
    for (is_euler, label) in [(true, "Euler steps"), (false, "exact steps")] {
        let error = |steps: usize| -> anyhow::Result<f64> {
            let duration = 3.0_f64;
            let best = plan(duration, steps, is_euler).transcribe()?;
            let exact = |t: f64| 24.0 * (duration / 2.0 - t) / duration.powi(3);
            let dt = duration / steps as f64;
            let gaps = best
                .inputs
                .iter()
                .enumerate()
                .map(|(k, u)| (u[0] - exact((k as f64 + 0.5) * dt)).abs());
            Ok(gaps.fold(0.0, f64::max))
        };
        let gaps = counts
            .iter()
            .map(|&steps| error(steps))
            .collect::<anyhow::Result<Vec<_>>>()?;
        println!(
            "  {label}: {:.2e} with 20 steps, {:.2e} with 320",
            gaps[2], gaps[6]
        );
        let x: Vec<f64> = counts.iter().map(|&n| n as f64).collect();
        errors = errors.series(Series::line(&x, &gaps).label(label));
    }
    for (slope, color) in [(1, PALETTE[0]), (2, PALETTE[1])] {
        let x = [5.0, 320.0];
        let y = x.map(|n: f64| 2.0 * (5.0 / n).powi(slope));
        errors = errors.series(Series::line(&x, &y).color(color).width(1).dashed());
    }

    let path = skeg_lab_examples::output_path("ua-trajopt", "double_integrator_plans.png");
    Figure::new(2, 2)
        .panel_size(620, 420)
        .panel(forces)
        .panel(phases)
        .panel(norms)
        .panel(errors)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
