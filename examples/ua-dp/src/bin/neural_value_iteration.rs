//! Fitted value iteration with a neural network: the examples of the notes on neural fitted value iteration and on continuous neural
//! fitted value iteration, for the double integrator with the cost `q² + q̇² + u²`, steps of 0.1 s and a discount of 0.9 per step.
//!
//! `neural_value_iteration.png`:
//! * The cost-to-go from rest: exact, from a network that tries 17 forces, and from one that takes the best force from its own slope.
//!   Neither network ever sees the exact one.
//! * The force from rest. Trying gives stairs. The slope of the network gives a line that is nearly straight, but it is less accurate than the cost.
//! * The average error of the cost over the rounds. In the beginning, it shrinks by the discount in each round, because each round looks one step
//!   further ahead. Then the error of fitting is left.
//!
//! Run: `cargo run --release -p ua-dp --bin neural_value_iteration`

use skeg::{
    mesh::{Axis, Grid},
    nalgebra::{Vector1, Vector2},
};
use skeg_lab_core::grid::linspace;
use skeg_lab_examples::{output_path, timed};
use skeg_lab_optimal::{
    dp::Effort,
    neural::{Input, Training, ValueNetwork},
    systems::DoubleIntegrator,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_dp::{PANEL, held_cost, spread};

const CHUNKS: usize = 12;
const ROUNDS: usize = 10;

fn main() -> anyhow::Result<()> {
    let grid = Grid::new([Axis::range(-5.0, 5.0, 17), Axis::range(-4.0, 4.0, 17)]);
    let states: Vec<_> = (0..grid.nodes()).map(|k| grid.point(k)).collect();
    // A few rounds at a time, to look at the error in between.
    let training = Training {
        time_step: 0.1,
        discount: 0.9,
        rounds: ROUNDS,
        steps: 25,
        learning_rate: 1e-2,
        ..Training::default()
    };
    let s = held_cost(training.time_step, training.discount);
    let exact = |x: &Vector2<f64>| x.dot(&(s * x));
    // The best gain, from the same S: u = −(R + Bᵀ S B)⁻¹ Bᵀ S A x, with everything discounted.
    let (h, discount) = (training.time_step, training.discount);
    let b = Vector2::new(0.5 * h * h, h);
    let gain = |x: &Vector2<f64>| {
        let ahead = Vector2::new(x[0] + h * x[1], x[1]);
        -discount * b.dot(&(s * ahead)) / (h + discount * b.dot(&(s * b)))
    };

    let inputs = spread(-8.0, 8.0, 17);
    let cost = |x: &Vector2<f64>, u: &Vector1<f64>| x.norm_squared() + u.norm_squared();
    let effort = Effort::new(Vector1::new(1.0));
    let blank = ValueNetwork::new(
        [Input::Number { size: 5.0 }, Input::Number { size: 4.0 }],
        &[16, 16],
        1,
    )
    .with_cost_of(20.0);
    let error = |network: &ValueNetwork<2>| {
        let gaps = states.iter().zip(network.values(&states));
        gaps.map(|(x, j)| (j - exact(x)).abs()).sum::<f64>() / states.len() as f64
    };

    let (mut tried, mut smooth) = (blank.clone(), blank);
    let mut errors = [vec![error(&tried)], vec![error(&smooth)]];
    timed("Trying 17 forces", || {
        for _ in 0..CHUNKS {
            training.fit(&mut tried, &DoubleIntegrator, &states, &inputs, cost);
            errors[0].push(error(&tried));
        }
    });
    timed("With the best force", || {
        for _ in 0..CHUNKS {
            training.fit_smooth(
                &mut smooth,
                &DoubleIntegrator,
                &states,
                &effort,
                Vector2::norm_squared,
            );
            errors[1].push(error(&smooth));
        }
    });
    let mean = states.iter().map(exact).sum::<f64>() / states.len() as f64;
    println!("Average cost-to-go: {mean:.2}");
    println!(
        "Average error: {:.3} trying forces, {:.3} with the best one",
        errors[0][CHUNKS], errors[1][CHUNKS]
    );

    let positions = linspace(-4.0, 4.0, 81);
    let rest = |f: &dyn Fn(&Vector2<f64>) -> f64| -> Vec<f64> {
        positions
            .iter()
            .map(|&q| f(&Vector2::new(q, 0.0)))
            .collect()
    };
    let first = |x: &Vector2<f64>| training.best(&tried, &DoubleIntegrator, &inputs, cost, x)[0];
    let second = |x: &Vector2<f64>| training.best_smooth(&smooth, &DoubleIntegrator, &effort, x)[0];
    let gap = rest(&|x| (second(x) - gain(x)).abs());
    println!(
        "Largest error of the force from rest, up to 4 m away: {:.2} of {:.2}",
        gap.iter().copied().fold(0.0, f64::max),
        gain(&Vector2::new(-4.0, 0.0))
    );

    let plot = |title: &str, y: &str| LinePlot::new().title(title).x_label("position").y_label(y);
    let costs = plot("Cost-to-go from rest", "cost")
        .y_range(-1.0, 22.0)
        .series(Series::line(&positions, &rest(&exact)).label("exact"))
        .series(Series::line(&positions, &rest(&|x| tried.value(x))).label("trying 17 forces"))
        .series(Series::line(&positions, &rest(&|x| smooth.value(x))).label("best force"));
    let forces = plot("Force from rest", "force")
        .y_range(-3.0, 4.0)
        .series(Series::line(&positions, &rest(&gain)).label("exact"))
        .series(Series::line(&positions, &rest(&first)).label("trying 17 forces"))
        .series(Series::line(&positions, &rest(&second)).label("best force"));
    let rounds: Vec<f64> = (0..=CHUNKS).map(|k| (ROUNDS * k) as f64).collect();
    let learning = LinePlot::new()
        .title("Average error of the cost")
        .x_label("round")
        .y_label("error")
        .log_y(true)
        .series(Series::line(&rounds, &errors[0]).label("trying 17 forces"))
        .series(Series::line(&rounds, &errors[1]).label("best force"));
    let path = output_path("ua-dp", "neural_value_iteration.png");
    Figure::new(1, 3)
        .panel_size(PANEL.0, PANEL.1)
        .panel(costs)
        .panel(forces)
        .panel(learning)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
