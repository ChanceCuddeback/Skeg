//! A pendulum swings up with a weak motor, by direct collocation (the first example of the notebook
//! `dircol`).
//!
//! The motor gives 3 N m, and holding the pendulum level takes 4.9 N m, so it has to swing back first. The cost is
//! `∫ 10 u² dt`, and the time is free.
//!
//! * Left: the first guess is a straight line, which no pendulum can follow. The plan is one swing back
//!   and one up. The dots are the 21 knots.
//! * Middle: the torque. It is a straight line between knots.
//! * Right: the error in each segment, for 21 even knots and after adding knots where the error is
//!   above 1e-4. The model that plays the torques ends as far from the top as the program prints.
//!
//! Run: `cargo run --release -p ua-trajopt --bin pendulum_dircol`

use skeg_lab_optimal::{Trajectory, systems::Pendulum, transcription::segment_errors};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_trajopt::{element, pendulum, play, times};

/// The segments as a staircase of their errors.
fn stairs(plan: &Trajectory<2, 1>) -> (Vec<f64>, Vec<f64>) {
    let errors = segment_errors(&Pendulum::default(), plan);
    plan.times
        .windows(2)
        .zip(errors)
        .flat_map(|(ends, error)| [(ends[0], error), (ends[1], error)])
        .unzip()
}

fn main() -> anyhow::Result<()> {
    let (problem, guess) = pendulum();
    let plan = skeg_lab_examples::timed("21 knots", || problem.collocate(&guess))?;
    let refined = problem.clone().refine(&guess, 1e-4, 8)?;
    println!(
        "Cost {:.4} in {:.3} s after {} iterations; KKT: {:.1e} slope, {:.1e} violation",
        plan.cost,
        plan.trajectory.end(),
        plan.optimum.iterations,
        plan.optimum.residuals.stationarity,
        plan.optimum.residuals.feasibility
    );
    let system = &problem.system;
    for (label, plan) in [("even", &plan), ("refined", &refined)] {
        let path = &plan.trajectory;
        let end = play(system, path, &path.states[0], 8000)[8000];
        println!(
            "{label}: {} knots, cost {:.4}, the model ends {:.1e} from the top",
            path.times.len(),
            plan.cost,
            (end - problem.end.low).amax()
        );
    }

    let path = &plan.trajectory;
    let fine = times(path, 400);
    let states: Vec<_> = fine.iter().map(|&t| path.state(t)).collect();
    let phase = LinePlot::new()
        .title("From hanging to upright")
        .x_label("angle in rad")
        .y_label("speed in rad/s")
        .y_range(-9.0, 14.0)
        .series(
            Series::line(&element(&guess.states, 0), &element(&guess.states, 1))
                .label("first guess")
                .color(PALETTE[1]),
        )
        .series(
            Series::line(&element(&states, 0), &element(&states, 1))
                .label("plan")
                .color(PALETTE[0]),
        )
        .series(
            Series::points(&element(&path.states, 0), &element(&path.states, 1)).color(PALETTE[0]),
        );
    let torque = LinePlot::new()
        .title("Torque, at most 3 N m")
        .x_label("time in s")
        .y_label("torque in N m")
        .y_range(-3.5, 4.5)
        .series(
            Series::line(&path.times, &element(&path.inputs, 0))
                .label("21 even knots")
                .color(PALETTE[0]),
        )
        .series(
            Series::line(
                &refined.trajectory.times,
                &element(&refined.trajectory.inputs, 0),
            )
            .label(format!("{} knots, refined", refined.trajectory.times.len()))
            .color(PALETTE[1]),
        );
    let mut errors = LinePlot::new()
        .title("Drift of the state in each segment")
        .x_label("time in s")
        .y_label("error in rad or rad/s")
        .log_y(true)
        .y_range(1e-7, 1.0);
    for (label, plan) in [("21 even knots", &plan), ("refined to 1e-4", &refined)] {
        let (t, error) = stairs(&plan.trajectory);
        errors = errors.series(Series::line(&t, &error).label(label));
    }
    let file = skeg_lab_examples::output_path("ua-trajopt", "pendulum_dircol.png");
    Figure::new(1, 3)
        .panel_size(480, 420)
        .panel(phase)
        .panel(torque)
        .panel(errors)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
