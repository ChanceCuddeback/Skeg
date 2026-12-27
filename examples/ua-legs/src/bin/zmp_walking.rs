//! From footsteps to a motion of the center of mass (the example on the ZMP planner in the notes on humanoids).
//!
//! * Top: seen from above. The zero-moment point goes from foot to foot, and the center of mass sways only a little
//!   between them.
//! * Lower left: sideways over time. The center of mass sets off *before* the zero-moment point does.
//! * Lower right (an own experiment): the same regulator in a loop at 200 Hz, which sees only the next part of the reference. The
//!   distance from the plan falls about as the formula says, by e with each 0.7 s of preview, down to what holding the input for 5 ms costs.
//!
//! It also prints how long one call of the preview controller takes on this computer.
//!
//! Run: `cargo run --release -p ua-legs --bin zmp_walking`

use std::{hint::black_box, time::Instant};

use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    skeg::nalgebra::Vector2,
    zmp::{Preview, ZmpPlan, ZmpPlanner, ZmpReference},
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_legs::entry;

/// Seconds between two calls of the preview controller.
const DT: f64 = 0.005;

/// The largest distance from the plan with a preview of `W` steps.
fn preview_error<const W: usize>(
    planner: &ZmpPlanner,
    reference: &ZmpReference<2>,
    plan: &ZmpPlan<2>,
) -> f64 {
    let preview = Preview::<f32, W>::new(planner, DT).expect("sensible numbers");
    let (mut x, mut v, mut worst) = (plan.position(0.0), plan.velocity(0.0), 0.0_f64);
    let steps = (reference.end() / DT) as usize;
    for k in 0..steps {
        let t = k as f64 * DT;
        worst = worst.max((x - plan.position(t)).norm());
        let u = Vector2::from_fn(|axis, _| {
            let ahead = core::array::from_fn(|i| reference.value(t + i as f64 * DT)[axis] as f32);
            f64::from(
                preview
                    .command(x[axis] as f32, v[axis] as f32, &ahead)
                    .expect("finite"),
            )
        });
        x += v * DT + u * (0.5 * DT * DT);
        v += u * DT;
    }
    worst
}

fn main() -> anyhow::Result<()> {
    let feet: Vec<_> = (0..6)
        .map(|i| Vector2::new(0.5 * f64::from(i), if i % 2 == 0 { -0.05 } else { 0.05 }))
        .collect();
    let reference = ZmpReference::footsteps(&feet, 1.0, 0.5);
    let planner = ZmpPlanner::default();
    let start = Vector2::zeros();
    let plan = planner.plan(&reference, start, start);
    let gains = planner.gains();
    println!("Feedback gains {:.5} and {:.5}", gains[0], gains[1]);
    println!("Cost of the plan {:.6}", plan.cost(0.0, &start, &start));

    let times = linspace(0.0, reference.end(), 800);
    let wanted: Vec<_> = times.iter().map(|&t| reference.value(t)).collect();
    let zmp: Vec<_> = times.iter().map(|&t| plan.zmp(t)).collect();
    let mass: Vec<_> = times.iter().map(|&t| plan.position(t)).collect();
    let miss = wanted
        .iter()
        .zip(&zmp)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max);
    println!(
        "The zero-moment point misses the reference by up to {:.1} cm",
        100.0 * miss
    );

    let gray = RGBColor(170, 170, 170);
    let mut above = LinePlot::new()
        .title("Seen from above")
        .x_label("forward (m)")
        .y_label("sideways (m)")
        .x_range(-0.3, 2.8)
        .y_range(-0.25, 0.4);
    for foot in &feet {
        // A foot is 30 cm long and 10 cm wide.
        let x: Vec<f64> = [-0.15, 0.15, 0.15, -0.15, -0.15]
            .iter()
            .map(|d| foot[0] + d)
            .collect();
        let y: Vec<f64> = [-0.05, -0.05, 0.05, 0.05, -0.05]
            .iter()
            .map(|d| foot[1] + d)
            .collect();
        above = above.series(Series::line(&x, &y).color(gray).width(1));
    }
    let mut sideways = LinePlot::new()
        .title("Sideways over time")
        .x_label("time (s)")
        .y_label("sideways (m)")
        .y_range(-0.08, 0.13);
    for (i, (label, points)) in [
        ("wanted zero-moment point", &wanted),
        ("zero-moment point", &zmp),
        ("center of mass", &mass),
    ]
    .into_iter()
    .enumerate()
    {
        let (x, y) = (entry(points, 0), entry(points, 1));
        above = above.series(Series::line(&x, &y).color(PALETTE[i]).label(label));
        sideways = sideways.series(Series::line(&times, &y).color(PALETTE[i]).label(label));
    }

    let errors = [
        (20, preview_error::<20>(&planner, &reference, &plan)),
        (40, preview_error::<40>(&planner, &reference, &plan)),
        (80, preview_error::<80>(&planner, &reference, &plan)),
        (160, preview_error::<160>(&planner, &reference, &plan)),
        (320, preview_error::<320>(&planner, &reference, &plan)),
        (480, preview_error::<480>(&planner, &reference, &plan)),
        (640, preview_error::<640>(&planner, &reference, &plan)),
        (960, preview_error::<960>(&planner, &reference, &plan)),
    ];
    println!("Largest distance from the plan with preview at 200 Hz:");
    for (steps, error) in errors {
        println!(
            "  {:.2} s ({steps} steps): {:.2} mm",
            f64::from(steps) * DT,
            1e3 * error
        );
    }
    let seconds: Vec<f64> = errors
        .iter()
        .map(|&(steps, _)| f64::from(steps) * DT)
        .collect();
    let errors: Vec<f64> = errors.iter().map(|&(_, e)| e).collect();
    let guide: Vec<f64> = seconds
        .iter()
        .map(|t| 0.5 * (-0.5 * gains[1] * t).exp())
        .collect();
    let windows = LinePlot::new()
        .title("How far ahead it has to see")
        .x_label("preview (s)")
        .y_label("largest distance from the plan (m)")
        .log_y(true)
        .y_range(1e-4, 5.0)
        .series(
            Series::line(&seconds, &guide)
                .color(gray)
                .width(1)
                .label("exp(−k₂ t / 2) / 2"),
        )
        .series(
            Series::line(&seconds, &errors)
                .color(PALETTE[0])
                .label("preview control"),
        )
        .series(Series::points(&seconds, &errors).color(PALETTE[0]).width(4));

    let preview = Preview::<f32, 320>::new(&planner, DT).expect("sensible numbers");
    let ahead: [f32; 320] = core::array::from_fn(|i| 0.01 * i as f32);
    let calls = 200_000;
    let clock = Instant::now();
    for k in 0..calls {
        black_box(preview.command(black_box(k as f32 * 1e-5), 0.1, black_box(&ahead)));
    }
    let each = clock.elapsed().as_secs_f64() / f64::from(calls);
    println!(
        "One call with 320 steps of preview in f32: {:.0} ns",
        1e9 * each
    );

    let path = skeg_lab_examples::output_path("ua-legs", "zmp_walking.png");
    Figure::new(1, 3)
        .panel_size(620, 440)
        .panel(above)
        .panel(sideways)
        .panel(windows)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
