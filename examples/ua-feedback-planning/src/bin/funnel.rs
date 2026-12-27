//! A funnel around a swing-up that ends where the LQR at the top can take over (the notes' example "Pendulum: transitioning from swing-up to
//! balance", which is only a title there).
//!
//! * Left: the plan from hanging down to the top, the funnel around it (blue ellipses), and the region of the LQR
//!   (pink), into which the last ellipse fits. Some random starts from the first ellipses are in black.
//! * Right: how far out in the funnel these starts are, from 0 on the plan to 1 at the edge. None gets out.
//!
//! The funnel comes from simulations. That is no proof, but the number of fresh samples says how sure one can be.
//!
//! Run: `cargo run --release -p ua-feedback-planning --bin funnel`

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::{Policy, nalgebra::Vector2, region::Funnel};
use skeg_lab_examples::timed;
use skeg_lab_optimal::{
    System,
    funnel::{self, Search},
    systems::Pendulum,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_feedback_planning::{LIMIT, PERIOD, STEP, edge, plan, top, weights};

const BLACK: RGBColor = RGBColor(0, 0, 0);

fn main() -> anyhow::Result<()> {
    let system = Pendulum::default();
    let mut rng = StdRng::seed_from_u64(1);
    let search = Search {
        period: PERIOD,
        streak: 1000,
        most: 20_000,
    };
    let (_, root) = top(&system, &search, &mut rng);
    let path =
        plan(system, root, &Vector2::new(0.1, 0.0)).ok_or_else(|| anyhow::anyhow!("no way up"))?;
    let (states, inputs) = (&path.states, &path.inputs);
    let mut knots = funnel::stabilize(
        &system,
        states,
        inputs,
        STEP,
        &weights(),
        &root.shape,
        [true, false],
    )
    .ok_or_else(|| anyhow::anyhow!("no gains"))?;
    let end = knots.len() - 1;
    let last = funnel::level_that_fits(&knots[end].region, &root, 1.0)
        .ok_or_else(|| anyhow::anyhow!("the plan does not end in the region of the LQR"))?;
    for knot in &mut knots {
        knot.region.level =
            funnel::level_of_half_a_turn(&knot.region).expect("a positive definite shape");
    }
    knots[end].region.level = last;
    let searched = timed("Search", || {
        funnel::shrink(&system, &mut knots, STEP, LIMIT, &search, &mut rng)
    });
    println!(
        "  {} simulations, {} of which failed",
        searched.simulations, searched.failures
    );
    let funnel = Funnel::new(&knots, STEP).with_limit(LIMIT);
    let fresh = funnel::check(
        &system,
        &funnel,
        PERIOD,
        10_000,
        &mut StdRng::seed_from_u64(99),
    );
    println!(
        "{} of {} fresh starts leave the funnel. So with 99 % confidence, at most {:.3} % of all do.",
        fresh.failures,
        fresh.samples,
        100.0 * fresh.failures_at_most(0.99)
    );

    let mut plane = LinePlot::new()
        .title("Swing-up funnel")
        .x_label("angle / rad")
        .y_label("rate / (rad/s)");
    for knot in &knots {
        let (x, y) = edge(&knot.region);
        plane = plane.series(Series::line(&x, &y).color(PALETTE[0]).width(1));
    }
    // The end can be half a turn to either side.
    let mut goal = root;
    goal.center = states[end] - root.offset(&states[end]);
    let (x, y) = edge(&goal);
    plane = plane.series(Series::line(&x, &y).color(PALETTE[3]).width(3));

    let mut outside = LinePlot::new()
        .title("Random starts in the funnel")
        .x_label("time / s")
        .y_label("value, as part of the level")
        .y_range(0.0, 1.05);
    for _ in 0..25 {
        let first = rng.random_range(0..10);
        let mut x = funnel::sample(&knots[first].region, None, &mut rng)
            .expect("a positive definite shape");
        let (mut times, mut parts, mut seen) = (Vec::new(), Vec::new(), Vec::new());
        let mut age = first as f64 * STEP;
        while let (Some(region), Some(u)) = (funnel.region(age), funnel.command(&x, age)) {
            times.push(age);
            parts.push(region.value(&x) / region.level);
            seen.push(x);
            x = system.step(&x, &u, PERIOD);
            age += PERIOD;
        }
        anyhow::ensure!(
            age > funnel.seconds() - 0.5 * PERIOD,
            "a start got lost at {age}"
        );
        let (angle, rate): (Vec<_>, Vec<_>) = seen.iter().map(|x| (x[0], x[1])).unzip();
        plane = plane.series(Series::line(&angle, &rate).color(BLACK).width(1));
        outside = outside.series(Series::line(&times, &parts).color(PALETTE[0]).width(1));
    }
    let (x, y): (Vec<_>, Vec<_>) = states.iter().map(|x| (x[0], x[1])).unzip();
    plane = plane.series(Series::line(&x, &y).color(PALETTE[1]).width(3));

    let file = skeg_lab_examples::output_path("ua-feedback-planning", "funnel.png");
    Figure::new(1, 2)
        .panel_size(700, 520)
        .panel(plane)
        .panel(outside)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
