//! An LQR-tree at work in the numbers of a chip (own experiment on the rules of composition in the notes' chapter on
//! feedback motion planning).
//!
//! The tree grows in `f64` on a computer. Its table then becomes `f32`, and `skeg::region::Switch` runs it, which needs no
//! heap and no planner. After 4 s, something hits the pendulum.
//!
//! * Upper left: the angle. The blow at 4 s throws the pendulum out of the region of the LQR, and it goes once around to get
//!   back.
//! * Upper right: which stage is at work. It only goes down, towards 0, the LQR, except after the blow.
//! * Lower left: how far out in its region the state is, from 0 to 1.
//! * Lower right: the torque.
//!
//! Printed: the size of the table and the measured time of a call. On a small chip, expect it to be some hundred
//! times longer.
//!
//! Run: `cargo run --release -p ua-feedback-planning --bin switching_on_chip`

use core::{f64::consts::PI, hint::black_box};
use std::time::Instant;

use rand::{SeedableRng, rngs::StdRng};
use skeg::{
    Controller, Elapsed,
    feedback::StateFeedback,
    nalgebra::Vector2,
    region::{Funnel, Knot, Region, Stage, Switch},
};
use skeg_lab_optimal::{System, funnel::Search, lqr_trees::LqrTree, systems::Pendulum};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_feedback_planning::{LIMIT, PERIOD, STEP, anywhere, growth, plan, top};

fn main() -> anyhow::Result<()> {
    let system = Pendulum::default();
    let mut rng = StdRng::seed_from_u64(1);
    let search = Search {
        period: PERIOD,
        streak: 500,
        most: 20_000,
    };
    let (gain, root) = top(&system, &search, &mut rng);
    let mut tree = LqrTree::new(root, gain, LIMIT, STEP);
    tree.cover(
        &system,
        anywhere,
        |x| plan(system, root, x),
        &growth(search),
        (100, 30),
        &mut rng,
    );

    // What the chip gets.
    let single = |value: f64| value as f32;
    let tables: Vec<Vec<Knot<f32, 2, 1>>> = tree
        .branches()
        .iter()
        .map(|branch| branch.knots.iter().map(Knot::cast).collect())
        .collect();
    let region: Region<f32, 2> = root.cast();
    let hold = StateFeedback::towards(region.center, gain.cast()).with_limit(single(LIMIT));
    let mut stages = vec![Stage::Hold {
        region,
        policy: hold,
    }];
    stages.extend(
        tables
            .iter()
            .map(|knots| Stage::Follow(Funnel::new(knots, single(STEP)).with_limit(single(LIMIT)))),
    );
    let knots: usize = tables.iter().map(Vec::len).sum();
    println!(
        "{} funnels with {knots} knots: {} bytes of table",
        tables.len(),
        knots * size_of::<Knot<f32, 2, 1>>()
    );

    let mut control = Switch::new(&stages);
    let mut x = Vector2::new(0.05, 0.0);
    let mut lost = 0;
    let (mut times, mut angles, mut stage) = (Vec::new(), Vec::new(), Vec::new());
    let (mut parts, mut torques) = (Vec::new(), Vec::new());
    for k in 0..1600 {
        let time = f64::from(k) * PERIOD;
        if k == 800 {
            // A blow.
            x[1] += 6.0;
        }
        let torque = if let Some(choice) = control.step(&x.cast(), Elapsed::seconds(single(PERIOD)))
        {
            times.push(time);
            angles.push(x[0]);
            stage.push(choice.stage as f64);
            parts.push(f64::from(choice.fraction));
            torques.push(f64::from(choice.command[0]));
            choice.command.cast()
        } else {
            lost += 1;
            skeg::nalgebra::Vector1::zeros()
        };
        x = system.step(&x, &torque, PERIOD);
    }
    let off = root.offset(&x);
    println!(
        "After 8 s, it is {:.1e} rad off. {lost} of 1600 states were in no region.",
        off[0].abs()
    );

    // The time of a call, over random states: each one looks at all stages, as nothing is remembered.
    let states: Vec<Vector2<f32>> = (0..1000).map(|_| anywhere(&mut rng).cast()).collect();
    // The shortest of 20 rounds, because other programs run here as well.
    let time = |x: &Vector2<f32>| {
        let round = || {
            let start = Instant::now();
            for _ in 0..20 {
                let mut fresh = Switch::new(black_box(&stages));
                black_box(fresh.step(black_box(x), Elapsed::seconds(0.005)));
            }
            start.elapsed().as_secs_f64() * 1e9 / 20.0
        };
        (0..20).map(|_| round()).fold(f64::INFINITY, f64::min)
    };
    let mut per_call: Vec<f64> = states.iter().map(time).collect();
    per_call.sort_by(f64::total_cmp);
    println!(
        "Time of a call on this computer: median {:.0} ns, longest {:.0} ns, and {:.0} ns if no region fits",
        per_call[500],
        per_call[999],
        time(&Vector2::new(0.0, 100.0))
    );

    let panel = |title: &str, label: &str, values: &[f64]| {
        LinePlot::new()
            .title(title)
            .x_label("time / s")
            .y_label(label)
            .x_range(0.0, 8.0)
            .series(Series::line(&times, values).color(PALETTE[0]))
    };
    // Relative to the top at first.
    let turns: Vec<f64> = angles.iter().map(|angle| angle / PI).collect();
    let file = skeg_lab_examples::output_path("ua-feedback-planning", "switching_on_chip.png");
    Figure::new(2, 2)
        .panel_size(640, 380)
        .panel(panel("Angle", "half turns", &turns))
        .panel(panel("Stage at work, 0 is the LQR", "stage", &stage))
        .panel(panel("Place in its region", "part of the level", &parts).y_range(0.0, 1.05))
        .panel(panel("Torque", "N m", &torques))
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
