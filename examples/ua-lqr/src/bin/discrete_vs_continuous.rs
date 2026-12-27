//! What a controller loses that acts only every `h` seconds ("Discrete-time vs Continuous-time LQR" in Tedrake's notes).
//!
//! A pendulum is held upright. `discrete_vs_continuous.png`:
//!
//! * Left: how far the cost-to-go `S` in discrete time is from that in continuous time. With steps by Euler's method and a
//!   cost of `h Q`, as in the notebook, the error shrinks like `h`: much of it is not the controller's fault, but the
//!   model's. With exact steps and the exact cost between them, only the price of holding the input is left, and it shrinks like
//!   `h²`.
//! * Middle: what the pendulum really costs, relative to an input that changes all the time. The gain of continuous time is
//!   fine for short steps, then worse and worse, and at last it makes the pendulum fall over. The one designed for the step never does.
//! * Right: the first of those gains does not depend on `h`; the best one becomes smaller for longer steps.
//!
//! Run: `cargo run --release -p ua-lqr --bin discrete_vs_continuous`

use core::f64::consts::PI;

use skeg_lab_optimal::{
    System,
    lqr::{Sampled, cost_of_gain, dlqr, dlqr_cost_of_gain, lqr, sample},
    nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2},
    systems::{DoubleIntegrator, Pendulum},
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};

/// The cost-to-go of any gain that acts once per step.
fn held(step: &Sampled<2, 1>, gain: &RowVector2<f64>) -> Option<Matrix2<f64>> {
    // `uᵀRu + 2 xᵀNu` for `u = −K x`, all as a part of `Q`.
    let mixed = step.n * gain;
    let q = step.q - mixed - mixed.transpose();
    dlqr_cost_of_gain(&step.a, &step.b, &q, &step.r, gain).ok()
}

fn main() -> anyhow::Result<()> {
    let one = Matrix2::identity();
    let (q, r) = (one, Matrix1::new(1.0));

    // The notebook's numbers.
    let (a, b) = DoubleIntegrator.jacobians(&Vector2::zeros(), &Vector1::zeros());
    let (_, limit) = lqr(&a, &b, &q, &r)?;
    println!(
        "double integrator: eigenvalues of S: {:.4?} in continuous time",
        limit.symmetric_eigenvalues().as_slice()
    );
    for h in [1.0, 0.1, 0.01] {
        let (_, cost) = dlqr(&(one + a * h), &(b * h), &(q * h), &(r * h))?;
        println!(
            "  steps of {h} s by Euler: {:.4?}",
            cost.symmetric_eigenvalues().as_slice()
        );
    }

    let pendulum = Pendulum::default();
    let (a, b) = pendulum.jacobians(&Vector2::new(PI, 0.0), &Vector1::zeros());
    let (best, limit) = lqr(&a, &b, &q, &r)?;
    let start = Vector2::new(0.1, 0.0);
    let price = |s: &Matrix2<f64>| start.dot(&(s * start));
    // The same as `limit`; here it checks the whole chain.
    let continuous = price(&cost_of_gain(&a, &b, &q, &r, &best)?);

    let steps: Vec<f64> = (0..=60)
        .map(|k| 10_f64.powf(-3.0 + 0.05 * f64::from(k)))
        .collect();
    let steps: Vec<f64> = steps.into_iter().filter(|h| *h <= 0.6).collect();
    let mut euler = Vec::new();
    let mut exact = Vec::new();
    let mut designed = Vec::new();
    let mut read_off = (Vec::new(), Vec::new());
    let mut gains = Vec::new();
    for &h in &steps {
        let step = sample(&a, &b, &q, &r, h);
        let (gain, cost) = step.lqr()?;
        let (_, rough) = dlqr(&(one + a * h), &(b * h), &(q * h), &(r * h))?;
        euler.push((rough - limit).amax() / limit.amax());
        exact.push((cost - limit).amax() / limit.amax());
        designed.push(price(&cost) / continuous);
        gains.push(gain[0]);
        if let Some(cost) = held(&step, &best) {
            read_off.0.push(h);
            read_off.1.push(price(&cost) / continuous);
        }
    }
    let order = |errors: &[f64]| (errors[10] / errors[0]).log10() / (steps[10] / steps[0]).log10();
    println!(
        "pendulum: S by Euler has order {:.2}, exact steps {:.2}",
        order(&euler),
        order(&exact)
    );
    let last = read_off.0.last().copied().unwrap_or(0.0);
    println!(
        "the gain of continuous time works up to steps of {:.0} ms",
        1000.0 * last
    );
    for wanted in [0.01, 0.05, 0.1, 0.2] {
        let step = sample(&a, &b, &q, &r, wanted);
        let (gain, cost) = step.lqr()?;
        let other = held(&step, &best).map_or_else(
            || "falls over".to_owned(),
            |s| format!("costs {:.3}", price(&s) / continuous),
        );
        println!(
            "  {:.0} ms: designed for it costs {:.3} with a first gain of {:.1}; that of continuous time ({:.1}) {other}",
            1000.0 * wanted,
            price(&cost) / continuous,
            gain[0],
            best[0]
        );
    }

    let errors = LinePlot::new()
        .title("Error of the cost-to-go")
        .x_label("step h (s)")
        .y_label("relative error of S")
        .log_x(true)
        .log_y(true)
        .y_range(1e-6, 1e3)
        .series(
            Series::line(&steps, &euler)
                .label("Euler, h Q")
                .color(PALETTE[1]),
        )
        .series(
            Series::line(&steps, &exact)
                .label("exact")
                .color(PALETTE[0]),
        );
    let short = steps.iter().filter(|h| **h <= 0.4).count();
    let steep = read_off.1.iter().filter(|cost| **cost <= 3.0).count();
    let costs = LinePlot::new()
        .title("Cost of holding the input")
        .x_label("step h (s)")
        .y_label("cost / cost in continuous time")
        .x_range(0.0, 0.4)
        .y_range(0.9, 3.0)
        .series(
            Series::line(&read_off.0[..steep], &read_off.1[..steep])
                .label("gain of continuous time")
                .color(PALETTE[1]),
        )
        .series(
            Series::line(&steps[..short], &designed[..short])
                .label("designed for h")
                .color(PALETTE[0]),
        );
    let sizes = LinePlot::new()
        .title("Gain on the angle")
        .x_label("step h (s)")
        .y_label("gain (N m/rad)")
        .x_range(0.0, 0.4)
        .y_range(0.0, 1.5 * best[0])
        .series(
            Series::line(&[0.0, 0.4], &[best[0]; 2])
                .label("of continuous time")
                .color(PALETTE[1]),
        )
        .series(
            Series::line(&steps[..short], &gains[..short])
                .label("designed for h")
                .color(PALETTE[0]),
        );
    let path = skeg_lab_examples::output_path("ua-lqr", "discrete_vs_continuous.png");
    Figure::new(1, 3)
        .panel_size(520, 440)
        .panel(errors)
        .panel(costs)
        .panel(sizes)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
