//! A wheel without a rim on a slope (the examples on the rimless wheel in the notes on walking).
//!
//! * Left: the speed after an impact over the speed after the last one, with the formula as lines and the simulation as
//!   points. The rolling speed is where the map crosses the diagonal. Its slope there is `cos²(2α) = ½`, so an
//!   error halves with each step, which the staircase shows. Slow wheels fall back and forth and come to rest.
//! * Right: which starts roll for ever (blue) and which come to rest (orange), with the cycle in black. Look for the
//!   blue strips below: a wheel thrown uphill that turns around with enough speed left.
//!
//! Run: `cargo run --release -p ua-legs --bin rimless_wheel`

use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    hybrid::{Precision, find_cycle, simulate},
    skeg::nalgebra::{SVector, Vector2},
    walking::RimlessWheel,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_legs::{portrait, staircase};

const BLACK: RGBColor = RGBColor(20, 20, 20);

/// The speed just after the first impact.
fn after_impact(wheel: &RimlessWheel, start: Vector2<f64>) -> Option<f64> {
    let quick = Precision {
        tolerance: 1e-7,
        max_step: 0.05,
        event: 1e-8,
        max_events: 1,
    };
    let run = simulate(wheel, &quick, 0, start, 30.0, |_| SVector::zeros());
    run.events.first().map(|e| e.after[1])
}

fn rolls(wheel: &RimlessWheel, mut speed: f64) -> bool {
    let rolling = wheel.rolling_speed();
    for _ in 0..60 {
        let Some(next) = wheel.next_speed(speed) else {
            return false;
        };
        speed = next;
    }
    rolling.is_some_and(|r| (speed - r).abs() < 1e-3)
}

fn main() -> anyhow::Result<()> {
    let wheel = RimlessWheel {
        slope: 0.15,
        ..RimlessWheel::default()
    };
    let rolling = wheel.rolling_speed().expect("steep enough");
    let guess = Vector2::new(wheel.after_down(), 3.0);
    let precise = Precision::default();
    let cycle = find_cycle(
        &wheel,
        &precise,
        RimlessWheel::DOWN,
        &guess,
        &SVector::zeros(),
        9.0,
    )?;
    println!("8 spokes of 1 m on a slope of 0.15 rad:");
    println!(
        "  rolling speed after an impact {rolling:.6} rad/s, by simulation {:.6}",
        cycle.start()[1]
    );
    println!("  a step takes {:.4} s", cycle.seconds());
    println!(
        "  multiplier cos²(2α) = {:.6}, by simulation {:.6}",
        wheel.multiplier(),
        cycle.multipliers()[0].re
    );
    println!("  the least slope that rolls: {:.4} rad", {
        let (mut flat, mut steep) = (0.0, 0.15);
        for _ in 0..40 {
            let slope = 0.5 * (flat + steep);
            match (RimlessWheel { slope, ..wheel }).rolling_speed() {
                Some(_) => steep = slope,
                None => flat = slope,
            }
        }
        steep
    });

    let [down, up] = wheel.thresholds();
    let mut map = LinePlot::new()
        .title("Speed after an impact")
        .x_label("this step (rad/s)")
        .y_label("next step (rad/s)")
        .x_range(-4.0, 4.0)
        .y_range(-3.0, 4.4)
        .series(
            Series::line(&[-4.0, 4.0], &[-4.0, 4.0])
                .color(RGBColor(160, 160, 160))
                .width(1),
        );
    let close = 1e-6;
    for (i, ends) in [
        (-4.0, up - close),
        (up + close, down - close),
        (down + close, 4.0),
    ]
    .into_iter()
    .enumerate()
    {
        let x = linspace(ends.0, ends.1, 200);
        let y: Vec<f64> = x
            .iter()
            .map(|&w| wheel.next_speed(w).expect("not at a threshold"))
            .collect();
        let line = Series::line(&x, &y).color(PALETTE[0]);
        map = map.series(if i == 0 { line.label("formula") } else { line });
    }
    let speeds = linspace(-3.9, 3.9, 27);
    let simulated: Vec<f64> = speeds
        .iter()
        .map(|&w| {
            let angle = if w > 0.0 {
                wheel.after_down()
            } else {
                wheel.after_up()
            };
            after_impact(&wheel, Vector2::new(angle, w)).unwrap_or(f64::NAN)
        })
        .collect();
    let (x, y) = staircase(3.5, 6, |w| wheel.next_speed(w));
    map = map
        .series(
            Series::points(&speeds, &simulated)
                .color(PALETTE[1])
                .label("simulation"),
        )
        .series(
            Series::line(&x, &y)
                .color(BLACK)
                .width(1)
                .label("staircase"),
        );

    let mut starts = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
    for angle in linspace(wheel.after_down() + 1e-3, wheel.after_up() - 1e-3, 50) {
        for speed in linspace(-4.0, 4.0, 90) {
            let good =
                after_impact(&wheel, Vector2::new(angle, speed)).is_some_and(|w| rolls(&wheel, w));
            let group = &mut starts[usize::from(!good)];
            group.0.push(angle);
            group.1.push(speed);
        }
    }
    let share = starts[0].0.len() as f64 / (50.0 * 90.0);
    println!(
        "  {:.0} % of the starts on the right roll for ever",
        100.0 * share
    );
    let mut basins = LinePlot::new()
        .title("Which starts roll for ever")
        .x_label("angle of the spoke (rad)")
        .y_label("speed (rad/s)")
        .x_range(wheel.after_down() - 0.03, wheel.after_up() + 0.03)
        .y_range(-4.1, 5.8);
    for ((x, y), (color, label)) in starts.iter().zip([
        (RGBColor(150, 190, 225), "rolls"),
        (RGBColor(245, 200, 150), "comes to rest"),
    ]) {
        basins = basins.series(Series::points(x, y).color(color).width(3).label(label));
    }
    let run = simulate(&wheel, &precise, 0, cycle.start(), cycle.seconds(), |_| {
        SVector::zeros()
    });
    for line in portrait(&run, 0, 1) {
        basins = basins.series(line.color(BLACK).width(3));
    }
    basins = basins.series(
        Series::line(
            &[wheel.after_up(), wheel.after_down()],
            &[run.events.first().map_or(rolling, |e| e.before[1]), rolling],
        )
        .color(BLACK)
        .width(1)
        .label("cycle and impact"),
    );

    let path = skeg_lab_examples::output_path("ua-legs", "rimless_wheel.png");
    Figure::new(1, 2)
        .panel_size(620, 520)
        .panel(map)
        .panel(basins)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
