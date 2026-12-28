//! A glider lands on a perch like a bird (the case study at the end of the chapter; notebook `perching`).
//!
//! It comes in at 7 m/s, 3.5 m away, without an engine, and has to arrive with less than 2 m/s. Only the elevator moves.
//!
//! * Top: the way of the glider, with its body and elevator every tenth of a second. It pitches up until the wing
//!   stalls and is little more than a parachute.
//! * Bottom left: speed and pitch. (Up is negative here.)
//! * Bottom middle: the elevator, which may turn at 13 rad/s. A small price on its speed keeps it calm.
//! * Bottom right: five starts, each at another height, with LQR gains along the plan (solid) and without (dashed).
//!
//! The limits of the elevator are mirrored here. With those of the notes and the signs of the model, no solver finds a way; see
//! `skeg_lab_optimal::glider`.
//!
//! Run: `cargo run --release -p ua-trajopt --bin perching`

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6};

use skeg::nalgebra::{self, SMatrix, SVector, Vector1, matrix};
use skeg_lab_optimal::{
    glider::Glider,
    transcription::{Guess, Limits, Problem},
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_trajopt::{element, follow, gains, play, times};

const STEPS: usize = 2000;

fn problem(knots: usize) -> Problem<Glider, 7, 1> {
    const INF: f64 = f64::INFINITY;
    let glider = Glider::default();
    let k = knots as f64;
    let parts = (k - 1.0) / k;
    let mut problem = Problem::new(glider, knots, (0.5 * parts, 2.0 * parts));
    problem.start = Limits::at(SVector::from([-3.5, 0.1, 0.0, 0.0, 7.0, 0.0, 0.0]));
    problem.end = Limits {
        low: SVector::from([0.0, 0.0, -1.0, -INF, -2.0, -2.0, -INF]),
        high: SVector::from([0.0, 0.0, -FRAC_PI_6, INF, 2.0, 2.0, INF]),
    };
    let (down, up) = glider.elevator_limits;
    problem.state = Limits {
        low: SVector::from([-3.5, -1.0, -FRAC_PI_2, down, -INF, -INF, -INF]),
        high: SVector::from([1.0, 1.0, FRAC_PI_2, up, INF, INF, INF]),
    };
    problem.input = Limits::within(Vector1::new(13.0));
    problem.cost.input = matrix![100.0];
    problem.cost.goal[2] = -FRAC_PI_4;
    problem.cost.end =
        SMatrix::from_diagonal(&SVector::from([10.0, 10.0, 1.0, 10.0, 1.0, 1.0, 1.0]));
    problem
}

/// The body and the elevator as a line from the nose to the tail.
fn outline(glider: &Glider, x: &SVector<f64, 7>) -> (Vec<f64>, Vec<f64>) {
    let along = |angle: f64, length: f64| (length * angle.cos(), -length * angle.sin());
    let nose = along(x[2], 0.1);
    let hinge = along(x[2], -glider.hinge);
    let tail = along(x[2] + x[3], -0.07);
    (
        vec![x[0] + nose.0, x[0] + hinge.0, x[0] + hinge.0 + tail.0],
        vec![x[1] + nose.1, x[1] + hinge.1, x[1] + hinge.1 + tail.1],
    )
}

fn main() -> anyhow::Result<()> {
    let coarse = problem(25);
    let guess = Guess::line(coarse.start.low, coarse.cost.goal, 0.8);
    let first = skeg_lab_examples::timed("25 knots", || coarse.collocate(&guess))?;
    let problem = problem(41);
    let plan = skeg_lab_examples::timed("41 knots", || {
        problem.collocate(&(&first.trajectory).into())
    })?;
    let path = &plan.trajectory;
    let end = path.states[40];
    println!(
        "Cost {:.5} in {:.4} s after {} and {} iterations; arrives with {:.2} m/s, pitch {:.2} rad",
        plan.cost,
        path.end(),
        first.optimum.iterations,
        plan.optimum.iterations,
        end[4].hypot(end[5]),
        end[2]
    );

    let glider = &problem.system;
    let fine = times(path, STEPS);
    let states: Vec<_> = fine.iter().map(|&t| path.state(t)).collect();
    let mut way = LinePlot::new()
        .title("The glider every 0.1 s. The perch is at (0, 0)")
        .x_label("x in m")
        .y_label("z in m")
        .x_range(-3.9, 0.5)
        .y_range(-0.45, 0.85)
        .series(
            Series::line(&element(&states, 0), &element(&states, 1))
                .color(PALETTE[1])
                .label("center of mass"),
        );
    for i in 0..=8 {
        let x = path.state(0.1 * f64::from(i));
        let (xs, zs) = outline(glider, &x);
        way = way.series(Series::line(&xs, &zs).color(PALETTE[0]).width(4));
    }
    way = way.series(
        Series::points(&[0.0], &[0.0])
            .color(PALETTE[2])
            .width(6)
            .label("perch"),
    );

    let speed: Vec<f64> = states.iter().map(|x| x[4].hypot(x[5])).collect();
    let motion = LinePlot::new()
        .title("Speed and pitch")
        .x_label("time in s")
        .y_label("m/s, rad")
        .y_range(-2.0, 10.0)
        .series(Series::line(&fine, &speed).label("speed in m/s"))
        .series(Series::line(&fine, &element(&states, 2)).label("pitch in rad"));
    let elevator = LinePlot::new()
        .title("Elevator")
        .x_label("time in s")
        .y_label("rad, rad/s")
        .y_range(-3.0, 5.0)
        .series(Series::line(&fine, &element(&states, 3)).label("angle in rad"))
        .series(Series::line(&path.times, &element(&path.inputs, 0)).label("its speed in rad/s"));

    // The weights are those of the notebook.
    let q = SVector::from([10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0]);
    let last = SVector::from([400.0, 400.0, 1.0 / 9.0, 1.0 / 9.0, 1.0, 1.0, 1.0 / 9.0]);
    let gains = gains(
        glider,
        path,
        &SMatrix::from_diagonal(&q),
        0.1,
        &SMatrix::from_diagonal(&last),
        STEPS,
    );
    let mut starts = LinePlot::new()
        .title("Other heights: with gains, without (dashed)")
        .x_label("x in m")
        .y_label("z in m")
        .x_range(-3.6, 0.3)
        .y_range(-0.6, 0.8);
    println!("Distance from the perch at the end, by the height of the start:");
    for (i, shift) in [-0.08, -0.04, 0.0, 0.04, 0.08].into_iter().enumerate() {
        let mut start = path.states[0];
        start[1] += shift;
        let tracked = follow(glider, path, &gains, &start, STEPS);
        let alone = play(glider, path, &start, STEPS);
        let miss = |run: &[SVector<f64, 7>]| 100.0 * run[STEPS][0].hypot(run[STEPS][1]);
        println!(
            "  {:.2} m: {:.1} cm with gains, {:.1} cm without",
            start[1],
            miss(&tracked),
            miss(&alone)
        );
        let color = PALETTE[i];
        starts = starts
            .series(Series::line(&element(&tracked, 0), &element(&tracked, 1)).color(color))
            .series(
                Series::line(&element(&alone, 0), &element(&alone, 1))
                    .color(color)
                    .width(1)
                    .dashed(),
            );
    }

    let file = skeg_lab_examples::output_path("ua-trajopt", "perching.png");
    Figure::new(2, 2)
        .panel_size(680, 420)
        .panel(way)
        .panel(motion)
        .panel(starts)
        .panel(elevator)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
