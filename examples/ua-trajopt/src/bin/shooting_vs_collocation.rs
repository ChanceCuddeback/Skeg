//! Shooting against transcription: "the tail wags the dog" (our own experiment on the section on computational
//! considerations).
//!
//! An inverted pendulum has to go from 0.3 rad to upright, for longer and longer plans, in steps of 0.05 s. The cost is
//! `∫ (θ² + 0.1 θ̇² + 0.1 u²) dt`, with the last state given.
//!
//! * Left: how strongly the last state depends on the first input, compared with the last one. It grows with
//!   `e^(4.2 T)`, which is what the pendulum does when it falls. Shooting has to work with these numbers.
//! * Middle: iterations until both find the same plan. Shooting stops where its line ends.
//! * Right: how far the adjoint gradient of the cost is from small differences, along the inputs of a plan of 1.5 s, for
//!   three sizes of the difference. The adjoint takes one sweep; small differences take 60 simulations, and
//!   there is no size that is right for all.
//!
//! Run: `cargo run --release -p ua-trajopt --bin shooting_vs_collocation`

use skeg::nalgebra::{self, DVector, Vector2, matrix};
use skeg_lab_optimal::{
    nlp::Program,
    systems::Pendulum,
    transcription::{Guess, Limits, Problem, Shooting},
};
use skeg_lab_plot::{Figure, LinePlot, Series};

use core::f64::consts::PI;

const STEP: f64 = 0.05;

fn problem(steps: usize) -> (Problem<Pendulum, 2, 1>, Guess<2, 1>) {
    let duration = steps as f64 * STEP;
    let (from, to) = (Vector2::new(PI + 0.3, 0.0), Vector2::new(PI, 0.0));
    let mut problem = Problem::new(Pendulum::default(), steps + 1, (duration, duration));
    problem.start = Limits::at(from);
    problem.end = Limits::at(to);
    problem.cost.goal = to;
    problem.cost.state = matrix![1.0, 0.0; 0.0, 0.1];
    problem.cost.input = matrix![0.1];
    (problem, Guess::line(from, to, duration))
}

fn main() -> anyhow::Result<()> {
    let (mut durations, mut wagging) = (Vec::new(), Vec::new());
    let (mut direct, mut shot) = ((Vec::new(), Vec::new()), (Vec::new(), Vec::new()));
    println!("duration  first/last input  transcription  shooting");
    for steps in [10, 20, 30, 40, 60, 80, 100, 120, 160] {
        let duration = steps as f64 * STEP;
        let (problem, guess) = problem(steps);
        let shooting = Shooting::new(&problem);
        let plan = problem.transcribe(&guess)?;
        // How the last angle changes with each input, at the plan.
        let inputs = DVector::from_fn(steps, |k, _| plan.trajectory.inputs[k][0]);
        let slopes = shooting.jacobian(&inputs);
        let along = |k: usize| {
            let of_k = slopes.iter().filter(|entry| entry.1 == k);
            of_k.map(|entry| entry.2.abs()).fold(0.0, f64::max)
        };
        durations.push(duration);
        wagging.push(along(0) / along(steps - 1));
        direct.0.push(duration);
        direct.1.push(plan.optimum.iterations as f64);
        let outcome = match problem.shoot(&guess) {
            Ok(other) if (other.cost - plan.cost).abs() < 1e-6 * plan.cost => {
                shot.0.push(duration);
                shot.1.push(other.optimum.iterations as f64);
                format!("{} iterations", other.optimum.iterations)
            }
            Ok(other) => format!("another plan, cost {:.4} for {:.4}", other.cost, plan.cost),
            Err(stuck) => format!("fails: {stuck}"),
        };
        println!(
            "{duration:>6.1} s  {:>16.1e}  {:>2} iterations  {outcome}",
            wagging[wagging.len() - 1],
            plan.optimum.iterations
        );
    }

    let (problem, _) = problem(30);
    let shooting = Shooting::new(&problem);
    let inputs = DVector::from_fn(30, |k, _| (0.7 * k as f64).sin());
    let exact = shooting.sweep(&inputs).gradient;
    let mut gradients = LinePlot::new()
        .title("Small differences against the adjoint")
        .x_label("time of the input in s")
        .y_label("relative gap")
        .log_y(true)
        .y_range(1e-13, 1e2);
    let ts: Vec<f64> = (0..30).map(|k| f64::from(k) * STEP).collect();
    for size in [1e-2, 1e-5, 1e-9] {
        let gaps: Vec<f64> = (0..30)
            .map(|k| {
                let cost = |change: f64| {
                    let mut moved = inputs.clone();
                    moved[k] += change;
                    shooting.cost(&moved)
                };
                let small = (cost(size) - cost(-size)) / (2.0 * size);
                ((small - exact[k]) / exact[k]).abs().max(1e-16)
            })
            .collect();
        println!(
            "Differences of {size:.0e}: gradient off by up to {:.1e}",
            gaps.iter().copied().fold(0.0, f64::max)
        );
        gradients =
            gradients.series(Series::line(&ts, &gaps).label(format!("difference {size:.0e}")));
    }

    let file = skeg_lab_examples::output_path("ua-trajopt", "shooting_vs_collocation.png");
    Figure::new(1, 3)
        .panel_size(480, 420)
        .panel(
            LinePlot::new()
                .title("Effect of the first input over the last")
                .x_label("duration of the plan in s")
                .y_label("ratio")
                .log_y(true)
                .series(Series::line(&durations, &wagging)),
        )
        .panel(
            LinePlot::new()
                .title("Iterations until the plan is found")
                .x_label("duration of the plan in s")
                .y_label("iterations")
                .y_range(0.0, 60.0)
                .series(Series::line(&direct.0, &direct.1).label("direct transcription"))
                .series(Series::line(&shot.0, &shot.1).label("direct shooting")),
        )
        .panel(gradients)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
