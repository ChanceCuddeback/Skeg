//! What it takes to be robust: H∞ control and LQR for an acrobot upright (own experiment for "Robust LQR as H∞" in the notes).
//!
//! Something pushes both joints. The LQR is best if the pushes are white noise. An H∞ controller promises that no disturbance
//! costs more than `γ²` times its own energy.
//!
//! * `hinf_vs_lqr.png`, left: how much a push at each frequency is amplified. The LQR has a peak at low
//!   frequencies, which H∞ flattens until nothing stands out.
//! * Right: average cost against worst case, for all promises `γ` from the smallest possible one up. The curve starts at the LQR. The first
//!   bit of robustness is nearly free, and the last one costs a lot. A design near the bend is the sensible one.
//!
//! Run: `cargo run --release -p ua-robust --bin hinf_vs_lqr`

use skeg::nalgebra::{Matrix1, SMatrix, Vector1, Vector4};
use skeg_lab_core::grid::logspace;
use skeg_lab_optimal::{
    System,
    robust::{Cost, Disturbed},
    systems::Acrobot,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_robust::amplification;

fn main() -> anyhow::Result<()> {
    let upright = Vector4::new(std::f64::consts::PI, 0.0, 0.0, 0.0);
    let (a, b) = Acrobot::default().jacobians(&upright, &Vector1::zeros());
    let pushes = SMatrix::<f64, 4, 2>::new(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0);
    let system = Disturbed::continuous(a, b, pushes);
    let q = SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0));
    let cost = Cost::new(q, Matrix1::new(1.0));

    let lqr = system.lqr(&cost)?;
    let best = system.best_hinf(&cost, 1e-4)?.gamma;
    println!("smallest possible γ: {best:.2}");
    println!("             average cost   worst gain   largest entry of K");
    let show = |name: &str, gain: &SMatrix<f64, 1, 4>| {
        println!(
            "{name:<12} {:>12.0} {:>12.2} {:>12.0}",
            system.average_cost(&cost, gain),
            system.worst_gain(&cost, gain),
            gain.amax()
        );
    };
    show("LQR", &lqr.gain);

    let omega = logspace(-2.0, 2.5, 300);
    let mut spectrum = LinePlot::new()
        .title("Cost of a push at each frequency")
        .x_label("rad/s")
        .y_label("amplification")
        .log_x(true)
        .y_range(0.0, 95.0)
        .series(
            Series::line(&omega, &amplification(&system, &cost, &lqr.gain, &omega)).label("LQR"),
        );
    for factor in [1.3, 1.02] {
        let robust = system.hinf(&cost, factor * best)?;
        show(&format!("γ = {factor} best"), &robust.gain);
        spectrum = spectrum.series(
            Series::line(&omega, &amplification(&system, &cost, &robust.gain, &omega))
                .label(format!("H-infinity, {factor} x best")),
        );
    }

    let (mut average, mut worst) = (Vec::new(), Vec::new());
    for more in logspace(-2.0, 1.5, 60) {
        let gain = system.hinf(&cost, best * (1.0 + more))?.gain;
        average.push(system.average_cost(&cost, &gain));
        worst.push(system.worst_gain(&cost, &gain));
    }
    let trade = LinePlot::new()
        .title("The price of a promise")
        .x_label("average cost under white noise")
        .y_label("worst gain")
        .series(Series::line(&average, &worst).label("H-infinity"))
        .series(
            Series::points(
                &[system.average_cost(&cost, &lqr.gain)],
                &[system.worst_gain(&cost, &lqr.gain)],
            )
            .label("LQR"),
        );
    let path = skeg_lab_examples::output_path("ua-robust", "hinf_vs_lqr.png");
    Figure::new(1, 2)
        .panel_size(620, 460)
        .panel(spectrum)
        .panel(trade)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
