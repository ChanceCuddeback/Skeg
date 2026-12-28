//! Blocking (S&B §14.2.1–14.2.4): a stimulus that adds nothing new is not learned about.
//!
//! In the first phase a light A is followed by the US until it predicts it. In the second a
//! tone B is added, on and off together with A. B comes before the US as reliably
//! as A does, and yet hardly any association forms. The control group gets only the second phase,
//! and there A and B share the strength equally.
//!
//! Both models explain this by learning from errors: A already predicts the US, so
//! there is no error left for B. Look at the lower curve in each panel. For the Rescorla–Wagner
//! model a trial is one event; in the TD model (presence representation) each lasts 10 steps.
//! There `w` stays below 1 even for A: with one weight for the whole
//! stimulus the prediction cannot rise towards the US as the discount asks.
//! With these identical timings B's weight is exactly zero at the fixed point in both models.
//! The little that remains is due to the finite number of trials and the finite step size.
//!
//! The trial numbers and parameters are ours; the text describes the effect without a figure.
//!
//! Run: `cargo run --release -p sb14-conditioning --bin blocking`

use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::conditioning::{Representation, RescorlaWagner, TdModel, TdModelConfig, Trial};

const A: usize = 0;
const B: usize = 1;
/// Trials in each phase.
const PHASE: usize = 80;

/// Strengths of A and B after each trial, from trial 0.
type History = Vec<[f64; 2]>;

fn rescorla_wagner(first_phase: usize) -> History {
    let mut model = RescorlaWagner::new(2, 0.08);
    let mut history = vec![[0.0; 2]];
    for k in 0..first_phase + PHASE {
        let b = if k < first_phase { 0.0 } else { 1.0 };
        model.trial(&[1.0, b], 1.0);
        history.push([model.w[A], model.w[B]]);
    }
    history
}

fn td_model(first_phase: usize) -> History {
    let config = TdModelConfig {
        alpha: 0.02,
        gamma: 0.97,
        lambda: 0.95,
    };
    let single = Trial::new(20).cs(A, 2..12).us(12..13, 1.0);
    let compound = single.clone().cs(B, 2..12);
    let mut model = TdModel::new(Representation::Presence, 2, 20, config);
    let mut history = vec![[0.0; 2]];
    for k in 0..first_phase + PHASE {
        model.trial(if k < first_phase { &single } else { &compound });
        history.push([model.weights(A)[0], model.weights(B)[0]]);
    }
    history
}

fn panel(title: &str, blocked: &History, control: &History) -> LinePlot {
    let line = |history: &History, id: usize, offset: usize| {
        let x: Vec<f64> = (0..history.len()).map(|k| (k + offset) as f64).collect();
        let y: Vec<f64> = history.iter().map(|w| w[id]).collect();
        Series::line(&x, &y)
    };
    let start = PHASE as f64;
    LinePlot::new()
        .title(title)
        .x_label("Trial (B joins at the dashed line)")
        .y_label("Associative strength")
        .y_range(-0.05, 1.5)
        .series(
            Series::line(&[start, start], &[-0.05, 1.05])
                .color(PALETTE[4])
                .dashed(),
        )
        .series(line(blocked, A, 0).color(PALETTE[0]).label("A"))
        .series(
            line(blocked, B, 0)
                .color(PALETTE[1])
                .label("B, after training on A"),
        )
        .series(
            line(control, B, PHASE)
                .color(PALETTE[2])
                .dashed()
                .label("B, control group (dashed)"),
        )
}

fn main() -> anyhow::Result<()> {
    let mut figure = Figure::new(1, 2).panel_size(560, 420);
    println!("Strength after {PHASE} trials of A and {PHASE} trials of A with B:");
    println!("                       A       B    B in the control group");
    let groups = [
        (
            "Rescorla–Wagner model",
            rescorla_wagner(PHASE),
            rescorla_wagner(0),
        ),
        ("TD model", td_model(PHASE), td_model(0)),
    ];
    for (name, blocked, control) in groups {
        let ([a, b], [_, c]) = (blocked[2 * PHASE], control[PHASE]);
        println!("{name:<22} {a:.3}   {b:.3}   {c:.3}");
        figure = figure.panel(panel(name, &blocked, &control));
    }
    let path = skeg_lab_examples::output_path("sb14", "blocking.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
