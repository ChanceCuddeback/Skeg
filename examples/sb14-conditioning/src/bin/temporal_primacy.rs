//! Temporal primacy (S&B §14.2.4): in the TD model the stimulus that comes first wins.
//!
//! B is trained alone until it predicts the US. Then A joins with an *earlier* onset, and both
//! last until the US. By the logic of blocking A should learn nothing, because B already predicts
//! the US.
//!
//! * **Left**, the TD model (presence representation): A gains and B loses, although B had a
//!   head start and is closer to the US. When A comes on nothing is predicted yet, so
//!   A finds errors to learn from; once A predicts, B brings no news. Blocking needs equal onsets.
//! * **Middle**, the Rescorla–Wagner model: it does not see the order within a trial, so A is blocked.
//! * **Right**: the final strengths against the head start of A in the TD model. With no head start
//!   A is blocked. A step or two is enough to turn the outcome around.
//!
//! The timing and the parameters are ours.
//!
//! Run: `cargo run --release -p sb14-conditioning --bin temporal_primacy`

use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::conditioning::{Representation, RescorlaWagner, TdModel, TdModelConfig, Trial};

const A: usize = 0;
const B: usize = 1;
const TRIALS: usize = 300;
/// Steps from the onset of B to the US.
const B_LENGTH: usize = 5;
const US: usize = 20;

/// Strengths of A and B after each of `trials` trials with both.
fn td_model(head_start: usize, trials: usize) -> (Vec<f64>, Vec<f64>) {
    let config = TdModelConfig {
        alpha: 0.05,
        gamma: 0.95,
        lambda: 0.9,
    };
    let onset = US - B_LENGTH;
    let alone = Trial::new(US + 1).cs(B, onset..US).us(US..US + 1, 1.0);
    let both = alone.clone().cs(A, onset - head_start..US);
    let mut model = TdModel::new(Representation::Presence, 2, US + 1, config);
    for _ in 0..1000 {
        model.trial(&alone);
    }
    let (mut a, mut b) = (vec![0.0], vec![model.weights(B)[0]]);
    for _ in 0..trials {
        model.trial(&both);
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
        model.trial(&[1.0, 1.0], 1.0);
        a.push(model.w[A]);
        b.push(model.w[B]);
    }
    (a, b)
}

fn panel(title: &str) -> LinePlot {
    LinePlot::new()
        .title(title)
        .y_label("Associative strength")
        .y_range(-0.4, 1.4)
}

fn main() -> anyhow::Result<()> {
    let head_start = 8;
    let (a, b) = td_model(head_start, TRIALS);
    println!("A comes {head_start} steps before B, which was trained before:");
    println!(
        "  TD model:        A {:.3} -> {:.3}, B {:.3} -> {:.3}",
        a[0], a[TRIALS], b[0], b[TRIALS]
    );
    let td = panel(&format!("TD model, A {head_start} steps earlier"))
        .x_label("Trial with A and B")
        .series(Series::indexed(&a).label("A, earlier onset"))
        .series(Series::indexed(&b).label("B, trained before"));
    let (a, b) = rescorla_wagner();
    println!(
        "  Rescorla–Wagner: A {:.3} -> {:.3}, B {:.3} -> {:.3}",
        a[0], a[TRIALS], b[0], b[TRIALS]
    );
    let rw = panel("Rescorla–Wagner model")
        .x_label("Trial with A and B")
        .series(Series::indexed(&a).label("A, earlier onset"))
        .series(Series::indexed(&b).label("B, trained before"));

    println!("\nFinal strengths in the TD model against the head start of A:");
    let head_starts = 0..=US - B_LENGTH;
    let x: Vec<f64> = head_starts.clone().map(|h| h as f64).collect();
    let (final_a, final_b): (Vec<f64>, Vec<f64>) = head_starts
        .map(|h| {
            let (a, b) = td_model(h, 5000);
            (a[5000], b[5000])
        })
        .unzip();
    for h in [0, 1, 2, 4, 8, 15] {
        println!("  {h:>2} steps: A {:.3}, B {:.3}", final_a[h], final_b[h]);
    }
    let sweep = panel("TD model, final strengths")
        .x_label("Steps from the onset of A to that of B")
        .series(Series::line(&x, &final_a).color(PALETTE[0]).label("A"))
        .series(Series::line(&x, &final_b).color(PALETTE[1]).label("B"));

    let path = skeg_lab_examples::output_path("sb14", "temporal_primacy.png");
    Figure::new(1, 3)
        .panel_size(480, 400)
        .panel(td)
        .panel(rw)
        .panel(sweep)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
