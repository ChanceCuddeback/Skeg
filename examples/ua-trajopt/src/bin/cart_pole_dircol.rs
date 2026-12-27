//! A cart swings up its pole, by direct collocation (the cart-pole example of the notebook `dircol`).
//!
//! The cost is `∫ 10 u² dt` and the duration, with 21 knots, and the first guess is a straight line. There are many
//! optima. From this guess, SNOPT, which the notebook uses, ends in another one, with a cost of 36628.
//!
//! * Left: position and angle. Dots are knots.
//! * Middle: the force.
//! * Right: how far the angle is from the plan when a simulation plays the force, and when it also adds the gains
//!   of a finite-horizon LQR along the plan. Upright, small errors grow by themselves, so the plan alone is
//!   not enough.
//!
//! Run: `cargo run --release -p ua-trajopt --bin cart_pole_dircol`

use skeg::nalgebra::{SMatrix, Vector4};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_trajopt::{cart_pole, element, follow, gains, play, times};

const STEPS: usize = 4000;

fn main() -> anyhow::Result<()> {
    let (problem, guess) = cart_pole();
    let plan = skeg_lab_examples::timed("21 knots", || problem.collocate(&guess))?;
    println!(
        "Cost {:.3} in {:.4} s after {} iterations; KKT: {:.1e} slope, {:.1e} violation",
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
    let off = |run: &[Vector4<f64>]| -> Vec<f64> {
        run.iter()
            .zip(&states)
            .map(|(x, planned)| (x[1] - planned[1]).abs().max(1e-9))
            .collect()
    };
    println!(
        "At the end, the pole is {:.1e} rad from upright without feedback and {:.1e} rad with it",
        (alone[STEPS] - problem.end.low)[1].abs(),
        (tracked[STEPS] - problem.end.low)[1].abs()
    );

    let mut motion = LinePlot::new()
        .title("Swing-up of the cart-pole")
        .x_label("time in s")
        .y_label("m, rad")
        .y_range(-3.0, 5.5);
    for (i, label) in ["position of the cart in m", "angle of the pole in rad"]
        .into_iter()
        .enumerate()
    {
        motion = motion
            .series(
                Series::line(&fine, &element(&states, i))
                    .label(label)
                    .color(PALETTE[i]),
            )
            .series(Series::points(&path.times, &element(&path.states, i)).color(PALETTE[i]));
    }
    let force = LinePlot::new()
        .title("Force on the cart")
        .x_label("time in s")
        .y_label("force in N")
        .series(Series::line(&path.times, &element(&path.inputs, 0)))
        .series(Series::points(&path.times, &element(&path.inputs, 0)).color(PALETTE[0]));
    let gap = LinePlot::new()
        .title("Angle: distance from the plan")
        .x_label("time in s")
        .y_label("rad")
        .log_y(true)
        .y_range(1e-6, 1e2)
        .series(Series::line(&fine, &off(&alone)).label("force of the plan"))
        .series(Series::line(&fine, &off(&tracked)).label("with LQR gains"));
    let file = skeg_lab_examples::output_path("ua-trajopt", "cart_pole_dircol.png");
    Figure::new(1, 3)
        .panel_size(480, 420)
        .panel(motion)
        .panel(force)
        .panel(gap)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
