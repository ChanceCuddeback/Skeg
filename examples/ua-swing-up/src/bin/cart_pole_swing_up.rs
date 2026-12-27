//! A cart swings up a pole by energy shaping on top of partial feedback linearization (section "Cart-Pole" of the
//! notes' chapter on the acrobot and the cart-pole, with its example phase plot).
//!
//! The law chooses the acceleration of the cart, which feeds energy to the pole. Two more terms keep the cart near the
//! middle. Close to the top, an LQR takes over.
//!
//! * Left: the pole swings higher and higher, on to the orbit that leads to the top (gray), and stays there.
//! * Middle: the cart moves by up to 2 m, and slowly gets back to the middle once the pole stands.
//! * Right: the force, limited to 30 N. The cart and the pole weigh 108 N.
//!
//! Run: `cargo run --release -p ua-swing-up --bin cart_pole_swing_up`

use core::f64::consts::PI;

use skeg::{
    feedback::StateFeedback,
    nalgebra::{Matrix1, Matrix4, Vector1, Vector4},
};
use skeg_lab_optimal::{
    energy::CartPolePump,
    funnel::{self, Weights},
    systems::CartPole,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_swing_up::{run, stages};

const PERIOD: f64 = 0.005;

fn main() -> anyhow::Result<()> {
    let robot = CartPole::default();
    let pump = CartPolePump {
        robot,
        gain: 5.0,
        position: 2.0,
        speed: 2.0,
        limit: 30.0,
    };
    let up = Vector4::new(0.0, PI, 0.0, 0.0);
    let weights = Weights {
        state: Matrix4::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0)),
        input: Matrix1::new(1.0),
    };
    let angles = [false, true, false, false];
    let (gain, mut top) = funnel::hold(&robot, &up, &Vector1::zeros(), &weights, angles)
        .expect("a pole can be held at the top");
    // Chosen by hand. Larger regions catch it earlier, but push the cart further.
    top.level = 300.0;
    let hold = StateFeedback::towards(up, gain).with_limit(pump.limit);
    let list = stages(top, hold, pump);
    let result = run(
        &robot,
        &list,
        Vector4::new(0.0, 0.1, 0.0, 0.0),
        PERIOD,
        20.0,
    );

    let caught = result.caught.expect("the LQR gets it");
    let furthest = result.states.iter().map(|x| x[0].abs()).fold(0.0, f64::max);
    let strongest = result.commands.iter().map(|u| u.abs()).fold(0.0, f64::max);
    let last = top.offset(&result.states[result.states.len() - 1]);
    println!(
        "The LQR takes over after {caught:.2} s. It took over {} time(s).",
        result.catches
    );
    println!("The cart moves by at most {furthest:.2} m, with at most {strongest:.0} N.");
    println!(
        "After 20 s it is off by {:.1e} m and {:.1e} rad.",
        last[0].abs(),
        last[1].abs()
    );

    let gray = RGBColor(170, 170, 170);
    let mut plane = LinePlot::new()
        .title("Pole")
        .x_label("angle / rad")
        .y_label("rate / (rad/s)");
    let (angle, rate): (Vec<_>, Vec<_>) = result.states.iter().map(|x| (x[1], x[3])).unzip();
    let low = angle.iter().copied().fold(f64::INFINITY, f64::min) - 0.5;
    let high = angle.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 0.5;
    let angles: Vec<f64> = (0..=300)
        .map(|i| low + (high - low) * f64::from(i) / 300.0)
        .collect();
    for sign in [-1.0, 1.0] {
        let orbit = |x: &f64| sign * (4.0 * 9.81 * (1.0 + x.cos())).sqrt();
        let rates: Vec<_> = angles.iter().map(orbit).collect();
        plane = plane.series(Series::line(&angles, &rates).color(gray).width(3));
    }
    let position: Vec<f64> = result.states.iter().map(|x| x[0]).collect();
    let path = skeg_lab_examples::output_path("ua-swing-up", "cart_pole_swing_up.png");
    let over_time = |title: &str, label: &str, values: &[f64]| {
        LinePlot::new()
            .title(title)
            .x_label("time / s")
            .y_label(label)
            .series(Series::line(&result.times, values).color(PALETTE[0]))
    };
    Figure::new(1, 3)
        .panel_size(560, 460)
        .panel(plane.series(Series::line(&angle, &rate).color(PALETTE[0])))
        .panel(over_time("Cart", "position / m", &position))
        .panel(over_time("Motor", "force / N", &result.commands))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
