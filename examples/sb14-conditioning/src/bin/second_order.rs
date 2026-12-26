//! Second-order conditioning (S&B §14.2.4): a stimulus learns from another stimulus.
//!
//! B starts with a strong association to the US. From then on A comes before B, and the US
//! never comes again. In animals A becomes a CS nevertheless, for a while.
//!
//! * **Left**, the TD model (presence representation). When B switches on, the prediction jumps up,
//!   and that TD error strengthens A. Temporal-difference learning treats a good prediction
//!   like the US itself. But B is being extinguished at the same time, so A first gains and
//!   then loses strength.
//! * **Middle**, the Rescorla–Wagner model. It sees one trial with A, B and no US. The error
//!   is negative from the first trial, so A can only become an inhibitor. This model
//!   cannot explain second-order conditioning.
//! * **Right**: how much A gains depends on `λ`. A long trace also charges A for the US that
//!   fails to come after B. Beyond about `λ = 0.5` this eats up the gain, and with `λ = 1`
//!   nothing is left: only the outcome of the whole trial counts then, and that is no US.
//!
//! The timing and the parameters are ours.
//!
//! Run: `cargo run --release -p sb14-conditioning --bin second_order`

use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::conditioning::{Representation, RescorlaWagner, TdModel, TdModelConfig, Trial};

const A: usize = 0;
const B: usize = 1;
const TRIALS: usize = 100;

/// Strengths of A and B after each trial of the second phase.
fn td_model(lambda: f64) -> (Vec<f64>, Vec<f64>) {
    let config = TdModelConfig {
        alpha: 0.05,
        gamma: 0.95,
        lambda,
    };
    let first = Trial::new(14).cs(B, 6..10).us(10..11, 1.0);
    let second = Trial::new(14).cs(A, 2..6).cs(B, 6..10);
    let mut model = TdModel::new(Representation::Presence, 2, 14, config);
    for _ in 0..1000 {
        model.trial(&first);
    }
    let (mut a, mut b) = (vec![0.0], vec![model.weights(B)[0]]);
    for _ in 0..TRIALS {
        model.trial(&second);
        a.push(model.weights(A)[0]);
        b.push(model.weights(B)[0]);
    }
    (a, b)
}

fn rescorla_wagner() -> (Vec<f64>, Vec<f64>) {
    let mut model = RescorlaWagner::new(2, 0.05);
    model.w[B] = 1.0;
    let (mut a, mut b) = (vec![0.0], vec![1.0]);
    for _ in 0..TRIALS {
        model.trial(&[1.0, 1.0], 0.0);
        a.push(model.w[A]);
        b.push(model.w[B]);
    }
    (a, b)
}

fn panel(title: &str, (a, b): &(Vec<f64>, Vec<f64>)) -> LinePlot {
    LinePlot::new()
        .title(title)
        .x_label("Trial (A, then B, no US)")
        .y_label("Associative strength")
        .y_range(-0.6, 1.3)
        .series(Series::indexed(a).color(PALETTE[0]).label("A"))
        .series(
            Series::indexed(b)
                .color(PALETTE[1])
                .label("B, trained before"),
        )
        .series(
            Series::line(&[0.0, TRIALS as f64], &[0.0, 0.0])
                .color(PALETTE[5])
                .width(1),
        )
}

/// Highest value and the trial where it is reached.
fn peak(a: &[f64]) -> (usize, f64) {
    a.iter().copied().enumerate().fold(
        (0, 0.0),
        |best, cur| if cur.1 > best.1 { cur } else { best },
    )
}

fn main() -> anyhow::Result<()> {
    let lambda = 0.5;
    let td = td_model(lambda);
    let rw = rescorla_wagner();
    let (trial, highest) = peak(&td.0);
    println!("TD model, λ = {lambda}: A peaks at {highest:.3} after {trial} trials");
    println!(
        "Rescorla–Wagner: A never exceeds {:.3} and ends at {:.3}",
        peak(&rw.0).1,
        rw.0[TRIALS]
    );

    println!("\nPeak strength of A against λ:");
    let lambdas: Vec<f64> = (0..=20).map(|i| f64::from(i) / 20.0).collect();
    let peaks: Vec<f64> = lambdas.iter().map(|&l| peak(&td_model(l).0).1).collect();
    for (l, p) in lambdas.iter().zip(&peaks).step_by(4) {
        println!("  λ = {l:.1}: {p:.3}");
    }
    let sweep = LinePlot::new()
        .title("The price of a long trace")
        .x_label("λ")
        .y_label("Peak strength of A")
        .series(Series::line(&lambdas, &peaks));

    let path = skeg_lab_examples::output_path("sb14", "second_order.png");
    Figure::new(1, 3)
        .panel_size(480, 400)
        .panel(panel(&format!("TD model, λ = {lambda}"), &td))
        .panel(panel("Rescorla–Wagner model", &rw))
        .panel(sweep)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
