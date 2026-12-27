//! Energy shaping swings up a pendulum whose motor is too weak to lift it (the notes' example "Energy Shaping for the
//! Pendulum", notebook `energy_shaping`).
//!
//! The motor has 3 N m, and it takes 4.9 to hold the pendulum horizontally.
//!
//! * Left: with the pump alone, all paths go to the orbit on which a pendulum without friction just reaches the top
//!   (gray), and follow it round and round.
//! * Middle: with the LQR close to the top, in the ellipse in which it works. The notes switch at a level of 2 and
//!   call that arbitrary. Here, simulations say how far it can go: 4.56, close to the exact 4.566.
//! * Right: the energy that is missing never grows while the pump works.
//!
//! Run: `cargo run --release -p ua-swing-up --bin pendulum_energy_shaping`

use core::f64::consts::PI;

use rand::{SeedableRng, rngs::StdRng};
use skeg::{
    Policy,
    feedback::StateFeedback,
    nalgebra::{Matrix1, Matrix2, Vector1, Vector2},
};
use skeg_lab_optimal::{
    System,
    energy::PendulumPump,
    funnel::{self, Search, Weights},
    systems::Pendulum,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_swing_up::{run, stages};

const GRAY: RGBColor = RGBColor(170, 170, 170);

/// The phase plane, with the orbit that leads to the top.
fn plane(title: &str) -> LinePlot {
    let mut plot = LinePlot::new()
        .title(title)
        .x_label("angle / rad")
        .y_label("rate / (rad/s)")
        .x_range(0.0, 2.0 * PI)
        .y_range(-11.0, 11.0);
    let angles: Vec<f64> = (0..=300)
        .map(|i| -2.0 + 11.42 * f64::from(i) / 300.0)
        .collect();
    for sign in [-1.0, 1.0] {
        let rate = |x: &f64| sign * (4.0 * 9.81 * (1.0 + x.cos())).sqrt();
        let rates: Vec<_> = angles.iter().map(rate).collect();
        plot = plot.series(Series::line(&angles, &rates).color(GRAY).width(3));
    }
    plot
}

/// Adds a path, in a new line for each turn.
fn draw(mut plot: LinePlot, path: &[Vector2<f64>], color: RGBColor) -> LinePlot {
    let turn = |x: &Vector2<f64>| (x[0] / (2.0 * PI)).floor();
    for part in path.chunk_by(|a, b| (turn(a) - turn(b)).abs() < 0.5) {
        let (x, y): (Vec<_>, Vec<_>) = part
            .iter()
            .map(|x| (x[0] - 2.0 * PI * turn(x), x[1]))
            .unzip();
        plot = plot.series(Series::line(&x, &y).color(color));
    }
    plot
}

fn main() -> anyhow::Result<()> {
    let pendulum = Pendulum::default();
    let pump = PendulumPump {
        pendulum,
        gain: 0.1,
        limit: 3.0,
    };
    let starts = [
        Vector2::new(0.1, 0.0),
        Vector2::new(-1.0, 0.5),
        Vector2::new(0.5, 10.0),
    ];

    let up = Vector2::new(PI, 0.0);
    let weights = Weights {
        state: Matrix2::new(10.0, 0.0, 0.0, 1.0),
        input: Matrix1::new(1.0),
    };
    let (gain, mut top) = funnel::hold(&pendulum, &up, &Vector1::zeros(), &weights, [true, false])
        .expect("a pendulum can be held at the top");
    let hold = StateFeedback::towards(up, gain).with_limit(pump.limit);
    top.level = funnel::level_of_half_a_turn(&top).expect("a proper shape");
    let search = Search {
        period: 0.005,
        streak: 1000,
        most: 20_000,
    };
    let mut rng = StdRng::seed_from_u64(1);
    let searched = funnel::shrink_region(&pendulum, &hold, &mut top, 4.0, &search, &mut rng);
    let fresh = funnel::check_region(&pendulum, &hold, &top, 0.005, 4.0, 5000, &mut rng);
    println!(
        "The LQR works up to x'Sx = {:.3}, after {} simulations. {} of {} fresh starts fail,",
        top.level, searched.simulations, fresh.failures, fresh.samples
    );
    println!(
        "so at most {:.2} % of all do, with 99 % confidence.",
        100.0 * fresh.failures_at_most(0.99)
    );

    let mut alone = plane("The pump alone, 8 s");
    let mut both = plane("With an LQR at the top, 8 s");
    let mut energy = LinePlot::new()
        .title("Energy above that of the top, pump alone")
        .x_label("time / s")
        .y_label("energy / J")
        .x_range(0.0, 8.0);
    let list = stages(top, hold, pump);
    for (start, color) in starts.into_iter().zip(PALETTE) {
        let label = format!("from ({}, {})", start[0], start[1]);
        let path = pendulum.simulate(&start, 0.005, 1600, |t, x| {
            pump.command(x, t).expect("a finite state")
        });
        alone = draw(alone, &path, color);
        let times: Vec<f64> = (0..path.len()).map(|k| 0.005 * k as f64).collect();
        let excess: Vec<f64> = path.iter().map(|x| pump.excess(x)).collect();
        energy = energy.series(Series::line(&times, &excess).color(color).label(&label));

        let result = run(&pendulum, &list, start, 0.005, 8.0);
        both = draw(both, &result.states, color);
        let caught = result.caught.expect("the LQR gets it");
        let last = result.states[result.states.len() - 1];
        println!(
            "{label}: the LQR takes over after {caught:.2} s, and after 8 s it is {:.1e} rad off.",
            top.offset(&last)[0].abs()
        );
    }
    // The ellipse in which the LQR works.
    let root = top
        .shape
        .cholesky()
        .expect("a proper shape")
        .l()
        .transpose();
    let edge = (0..=60).map(|i| {
        let (sin, cos) = (f64::from(i) * PI / 30.0).sin_cos();
        let ball = Vector2::new(cos, sin) * top.level.sqrt();
        up + root.solve_upper_triangular(&ball).expect("no zero")
    });
    let (x, y): (Vec<_>, Vec<_>) = edge.map(|x| (x[0], x[1])).unzip();
    both = both.series(Series::line(&x, &y).color(PALETTE[3]).width(3));

    let path = skeg_lab_examples::output_path("ua-swing-up", "pendulum_energy_shaping.png");
    Figure::new(1, 3)
        .panel_size(560, 460)
        .panel(alone)
        .panel(both)
        .panel(energy)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
