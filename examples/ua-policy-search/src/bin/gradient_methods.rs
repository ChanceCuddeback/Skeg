//! How fast three ways of policy search reach the best LQR gain, for a pole on a cart that must not fall (own
//! experiment for the notes' sections "Policy Evaluation" and "True gradient descent").
//!
//! The figure shows how much more than the best gain each step costs, on two logarithmic axes. The gradient needs
//! hundreds of steps, because the cost is a narrow valley. The natural gradient measures distance by what a gain does
//! to the inputs, and needs six. Policy iteration (Hewer's method) also doubles the number of right digits in each
//! step at the end. With one input as here, the two point the same way, and only their step sizes differ.
//!
//! Run: `cargo run --release -p ua-policy-search --bin gradient_methods`

use core::f64::consts::PI;

use skeg_lab_optimal::{
    System,
    nalgebra::{Matrix1, Matrix4, Vector1, Vector4},
    policy_search::{Direction, LqrSearch, Time},
    skeg::design::{lqr, sample},
    systems::CartPole,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_policy_search::save;

fn main() -> anyhow::Result<()> {
    let upright = Vector4::new(0.0, PI, 0.0, 0.0);
    let small = CartPole {
        cart: 1.0,
        pole: 0.2,
        length: 0.5,
        gravity: 9.81,
    };
    let (rates, input) = small.jacobians(&upright, &Vector1::zeros());
    let model = sample(&rates, &input, 0.05);
    let (q, r) = (Matrix4::identity(), Matrix1::new(0.1));
    let search = LqrSearch {
        time: Time::Discrete,
        a: model.transition,
        b: model.input,
        q,
        r,
        starts: Matrix4::identity() * 0.01,
    };
    let best = lqr(&model, &q, &r)?;
    // It balances, but timidly: as if each newton cost a thousand times more.
    let start = lqr(&model, &q, &(r * 1000.0))?;
    let lowest = search
        .evaluate(&best)
        .ok_or_else(|| anyhow::anyhow!("the best gain works"))?
        .cost;

    let mut plot = LinePlot::new()
        .title("Balancing a pole: three ways to the best gain")
        .x_label("step, counted from 1")
        .y_label("extra cost, as a part of the lowest")
        .log_x(true)
        .log_y(true)
        .y_range(1e-13, 1e2);
    println!("Lowest cost {lowest:.4}. Steps until it costs 1 %, 0.0001 % more:");
    for (name, direction, longest, steps) in [
        ("gradient", Direction::Gradient, 1e4, 20_000),
        ("natural gradient", Direction::Natural, 10.0, 2000),
        ("policy iteration", Direction::GaussNewton, 0.5, 20),
    ] {
        let path = search
            .descend(start, direction, longest, steps)
            .ok_or_else(|| anyhow::anyhow!("the first gain works"))?;
        let gaps: Vec<f64> = path.costs.iter().map(|cost| cost / lowest - 1.0).collect();
        let when = |gap: f64| {
            gaps.iter()
                .position(|now| *now < gap)
                .map_or_else(|| "never".into(), |step| step.to_string())
        };
        println!("  {name}: {}, {}", when(1e-2), when(1e-6));
        let x: Vec<f64> = (1..=gaps.len()).map(|step| step as f64).collect();
        plot = plot.series(Series::line(&x, &gaps).label(name));
    }
    save(
        &Figure::new(1, 1).panel_size(860, 560).panel(plot),
        "gradient_methods",
    )
}
