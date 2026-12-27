//! The cycle of the van der Pol oscillator, and two ways to stay on it (the example on finding its limit cycle, and the
//! section on transverse LQR, in the notes on limit cycles).
//!
//! The cycle is found with Newton's method on the return map. The start is on the cycle but a quarter of a period behind the
//! clock, and pushed a bit off it.
//!
//! * Left: feedback across the cycle only takes back the push. Feedback by the clock leaves the cycle to
//!   catch up on the outside.
//! * Middle: the input. Catching up costs many times more.
//! * Right: the size of the gains around the cycle. Feedback that ignores time asks for less.
//!
//! Run: `cargo run --release -p ua-legs --bin van_der_pol_orbit`

use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    hybrid::{Moment, Precision, Run, Section, find_cycle, simulate},
    skeg::nalgebra::{Matrix1, SMatrix, Vector1, Vector2},
    systems::VanDerPol,
    transverse::OrbitLqr,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_legs::portrait;

/// The integral of the squared input (trapezoids).
fn effort(run: &Run<2, 1>) -> f64 {
    let pairs = run
        .pieces
        .iter()
        .flat_map(|p| p.path.times.windows(2).zip(p.path.inputs.windows(2)));
    pairs
        .map(|(t, u)| 0.5 * (t[1] - t[0]) * (u[0][0].powi(2) + u[1][0].powi(2)))
        .sum()
}

fn main() -> anyhow::Result<()> {
    let system = Section {
        system: VanDerPol::default(),
        normal: Vector2::new(-1.0, 0.0),
        offset: 0.0,
    };
    let precise = Precision::default();
    let guess = Vector2::new(0.0, 1.0);
    let cycle = find_cycle(&system, &precise, 0, &guess, &Vector1::zeros(), 30.0)?;
    println!("van der Pol oscillator with μ = 1:");
    println!("  period {:.10} s (known: 6.6632868593)", cycle.seconds());
    println!("  multiplier {:.4e}", cycle.multipliers()[0].re);

    let (q, r) = (SMatrix::identity(), Matrix1::new(1.0));
    let across = OrbitLqr::transverse::<1>(&system, &cycle, &q, &r, 1000)?;
    let timed = OrbitLqr::timed(&system, &cycle, &q, &r, 1000)?;

    let quarter = 0.25 * cycle.seconds();
    let late = cycle.pieces[0].path.state(cycle.seconds() - quarter) + Vector2::new(0.3, -0.3);
    let seconds = 2.0 * cycle.seconds();
    let by_state = simulate(
        &system,
        &precise,
        0,
        late,
        seconds,
        |now: &Moment<'_, 2>| {
            across
                .by_state(0, now.state)
                .map_or_else(Vector1::zeros, |(u, _)| u)
        },
    );
    let by_time = simulate(
        &system,
        &precise,
        0,
        late,
        seconds,
        |now: &Moment<'_, 2>| timed.by_time(now.time, now.state),
    );

    let black = RGBColor(20, 20, 20);
    let once = simulate(&system, &precise, 0, cycle.start(), cycle.seconds(), |_| {
        Vector1::zeros()
    });
    let mut states = LinePlot::new()
        .title("From a push, a quarter of a period late")
        .x_label("position")
        .y_label("velocity")
        .x_range(-3.0, 3.0)
        .y_range(-3.2, 4.4);
    let mut inputs = LinePlot::new()
        .title("Input")
        .x_label("time (s)")
        .y_label("input")
        .y_range(-5.0, 7.0);
    for (i, (label, run)) in [("across the cycle", &by_state), ("by the clock", &by_time)]
        .into_iter()
        .enumerate()
    {
        println!(
            "  {label}: ∫ u² = {:.4}, at the end {:.1e} from the cycle",
            effort(run),
            {
                let place = across.locate(0, &run.state).expect("finite");
                place.offset.norm()
            }
        );
        for (k, line) in portrait(run, 0, 1).into_iter().enumerate() {
            let line = line.color(PALETTE[i]);
            states = states.series(if k == 0 { line.label(label) } else { line });
        }
        for (k, piece) in run.pieces.iter().enumerate() {
            let u: Vec<f64> = piece.path.inputs.iter().map(|u| u[0]).collect();
            let line = Series::line(&piece.path.times, &u).color(PALETTE[i]);
            inputs = inputs.series(if k == 0 { line.label(label) } else { line });
        }
    }

    for (i, line) in portrait(&once, 0, 1).into_iter().enumerate() {
        let line = line.color(black).width(1);
        states = states.series(if i == 0 { line.label("cycle") } else { line });
    }

    let phases = linspace(0.0, cycle.seconds(), 400);
    let mut sizes = LinePlot::new()
        .title("Size of the gains along the cycle")
        .x_label("phase (s)")
        .y_label("|K|")
        .y_range(0.0, 5.5);
    for (i, (label, lqr)) in [("across the cycle", &across), ("by the clock", &timed)]
        .into_iter()
        .enumerate()
    {
        let places = phases.iter().map(|&t| lqr.at_time(t, &cycle.start()));
        let (gains, costs): (Vec<f64>, Vec<f64>) = places
            .map(|p| (lqr.gain(&p).norm(), lqr.cost(&p).norm()))
            .unzip();
        let largest = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        println!(
            "  {label}: largest gain {:.3}, largest cost matrix {:.3}",
            largest(&gains),
            largest(&costs)
        );
        sizes = sizes.series(Series::line(&phases, &gains).color(PALETTE[i]).label(label));
    }

    let path = skeg_lab_examples::output_path("ua-legs", "van_der_pol_orbit.png");
    Figure::new(1, 3)
        .panel_size(560, 480)
        .panel(states)
        .panel(inputs)
        .panel(sizes)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
