//! The acrobot swings up with a motor at the elbow only, by direct collocation (the acrobot example of the notebook
//! `dircol`).
//!
//! The torque is at most 8 N m, the cost is `∫ 10 u² dt` and the duration, and the guess is the one that the notes
//! give. The plan is that of SNOPT and IPOPT to 10 digits.
//!
//! * Left: both angles. The plan (line) and a simulation that plays the torque without feedback
//!   (dashed) part long before the top: 21 knots are few for a motion this wild.
//! * Middle: the torque of the plan, and what is applied with LQR gains along it.
//! * Right: the same angles with these gains. Now the acrobot arrives.
//!
//! Run: `cargo run --release -p ua-trajopt --bin acrobot_dircol`

use skeg::nalgebra::{SMatrix, Vector4};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_trajopt::{acrobot, element, follow, gains, play, times};

const STEPS: usize = 4000;

fn main() -> anyhow::Result<()> {
    let (problem, guess) = acrobot();
    let plan = skeg_lab_examples::timed("21 knots", || problem.collocate(&guess))?;
    println!(
        "Cost {:.6} in {:.4} s after {} iterations; KKT: {:.1e} slope, {:.1e} violation",
        plan.cost,
        plan.trajectory.end(),
        plan.optimum.iterations,
        plan.optimum.residuals.stationarity,
        plan.optimum.residuals.feasibility
    );
    let (system, path) = (&problem.system, &plan.trajectory);
    let q = SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0));
    let gains = gains(system, path, &q, 1.0, &q, STEPS);
    let alone = play(system, path, &path.states[0], STEPS);
    let tracked = follow(system, path, &gains, &path.states[0], STEPS);
    let fine = times(path, STEPS);
    let states: Vec<_> = fine.iter().map(|&t| path.state(t)).collect();
    for (label, run) in [("without feedback", &alone), ("with LQR gains", &tracked)] {
        let off = run[STEPS] - problem.end.low;
        println!("  {label}: the angles end {:.1e} rad off", off.xy().amax());
    }

    let angles = |title: &str, run: &[Vector4<f64>]| {
        let mut plot = LinePlot::new()
            .title(title)
            .x_label("time in s")
            .y_label("angle in rad")
            .y_range(-5.0, 9.0);
        for (i, label) in ["shoulder", "elbow"].into_iter().enumerate() {
            plot = plot
                .series(
                    Series::line(&fine, &element(&states, i))
                        .label(label)
                        .color(PALETTE[i]),
                )
                .series(
                    Series::line(&fine, &element(run, i))
                        .color(PALETTE[i])
                        .dashed(),
                );
        }
        plot
    };
    let applied: Vec<f64> = (0..STEPS)
        .map(|k| {
            let off = tracked[k] - states[k];
            (path.input(fine[k]) + gains[k] * off)[0]
        })
        .collect();
    let torque = LinePlot::new()
        .title("Torque at the elbow")
        .x_label("time in s")
        .y_label("torque in N m")
        .y_range(-12.0, 20.0)
        .series(Series::line(&path.times, &element(&path.inputs, 0)).label("plan"))
        .series(Series::line(&fine[..STEPS], &applied).label("with LQR gains"));
    let file = skeg_lab_examples::output_path("ua-trajopt", "acrobot_dircol.png");
    Figure::new(1, 3)
        .panel_size(480, 420)
        .panel(angles("Plan, and playing its torque (dashed)", &alone))
        .panel(torque)
        .panel(angles("Plan, and with LQR gains (dashed)", &tracked))
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
