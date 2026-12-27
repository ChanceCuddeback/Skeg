//! Spong's swing-up of the acrobot, with the gains of Drake's `AcrobotSpongController` (section "Acrobot" on swing-up control in the
//! notes).
//!
//! The elbow is kept almost straight, and a torque along its motion pumps energy into the whole. Close to the top, an LQR
//! takes over, and often it cannot hold on: the region is far wider than what it can catch. Then the pump goes on.
//!
//! * Left: the height of the hand over the shoulder, which is 3 m at the top, with 2 m for the second link. From another
//!   start it takes a very different time. The motion is chaotic, so there is nothing to learn from which one is faster.
//! * Right: the energy above that of the top. The pump takes it to 0 within seconds, and then it takes luck to come by the
//!   top slowly enough.
//!
//! Run: `cargo run --release -p ua-swing-up --bin acrobot_swing_up`

use core::f64::consts::PI;

use skeg::{
    feedback::StateFeedback,
    nalgebra::{Matrix1, Matrix4, Vector1, Vector4},
};
use skeg_lab_optimal::{
    energy::AcrobotPump,
    funnel::{self, Weights},
    systems::Acrobot,
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_swing_up::{run, stages};

const PERIOD: f64 = 0.001;

fn main() -> anyhow::Result<()> {
    let robot = Acrobot::default();
    let pump = AcrobotPump::default();
    let up = Vector4::new(PI, 0.0, 0.0, 0.0);
    let weights = Weights {
        state: Matrix4::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0)),
        input: Matrix1::new(1.0),
    };
    let angles = [true, true, false, false];
    let (gain, mut top) = funnel::hold(&robot, &up, &Vector1::zeros(), &weights, angles)
        .expect("an acrobot can be held at the top");
    // Where Drake switches.
    top.level = 1000.0;
    let hold = StateFeedback::towards(up, gain).with_limit(pump.limit);
    let list = stages(top, hold, pump);

    let mut height = LinePlot::new()
        .title("Hand")
        .x_label("time / s")
        .y_label("height / m")
        .x_range(0.0, 12.0)
        .y_range(-3.2, 4.8);
    let mut energy = LinePlot::new()
        .title("Energy above that of the top")
        .x_label("time / s")
        .y_label("energy / J")
        .x_range(0.0, 12.0)
        .y_range(-55.0, 25.0);
    for (start, color) in [0.1, 0.5].into_iter().zip(PALETTE) {
        let result = run(
            &robot,
            &list,
            Vector4::new(start, 0.0, 0.0, 0.0),
            PERIOD,
            30.0,
        );
        let last = top.offset(&result.states[result.states.len() - 1]);
        match result.caught {
            Some(caught) => println!(
                "From {start} rad: stands from {caught:.1} s on, after {} catches. After 30 s it is {:.1e} rad off.",
                result.catches,
                last.xy().amax()
            ),
            None => println!("From {start} rad: does not stand after 30 s."),
        }
        // A twentieth of the points is enough to draw.
        let seen: Vec<_> = result
            .times
            .iter()
            .zip(&result.states)
            .take(12_000)
            .step_by(20)
            .collect();
        let times: Vec<f64> = seen.iter().map(|(t, _)| **t).collect();
        let hand: Vec<f64> = seen
            .iter()
            .map(|(_, x)| -x[0].cos() - 2.0 * (x[0] + x[1]).cos())
            .collect();
        let excess: Vec<f64> = seen.iter().map(|(_, x)| pump.excess(x)).collect();
        let label = format!("from {start} rad");
        height = height.series(Series::line(&times, &hand).color(color).label(&label));
        energy = energy.series(Series::line(&times, &excess).color(color).label(&label));
    }
    let path = skeg_lab_examples::output_path("ua-swing-up", "acrobot_swing_up.png");
    Figure::new(1, 2)
        .panel_size(700, 460)
        .panel(height)
        .panel(energy)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
