//! The CS–US interval (S&B §14.2.4): how well a stimulus is conditioned depends on when the
//! US follows, and on how the model represents time.
//!
//! The interval is the number of steps from the CS onset to the US. Every point is a separate
//! training run. The strength is the highest prediction between the onset and the US.
//!
//! * **Left**, delay conditioning: the CS lasts until the US. The presence representation
//!   has one weight for the whole CS. The longer the CS, the more steps there are in which
//!   nothing happens, and the lower the compromise. The points are the fixed point worked out
//!   by hand (`fixed_point`). The complete serial compound has a weight for each moment and
//!   loses nothing.
//! * **Middle**, trace conditioning: the CS lasts four steps, whatever the interval. For the
//!   presence representation the CS is gone when the US comes. Only the eligibility
//!   trace links them, so the strength falls like `(γλ)^gap`. The serial compound and the
//!   microstimuli go on after the offset, which serves as a memory.
//! * **Right**: delay conditioning once more, the prediction at the CS *onset* after 30 trials
//!   only. The ideal is `γ^(interval − 1)`. The serial compound shares nothing between moments, so
//!   the news travels back only as fast as the trace carries it; long intervals need more trials.
//!
//! In animals conditioning is best at some short interval, and poorer at still shorter ones. Only
//! the microstimuli show this after long training: right after the onset their features change so slowly that
//! those just before the US are the same as those just after it, when there is nothing to
//! predict. At interval zero every model learns nothing, because no feature comes before the US.
//!
//! The intervals and the parameters are ours.
//!
//! Run: `cargo run --release -p sb14-conditioning --bin isi`

use sb14_conditioning::REPRESENTATIONS;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::conditioning::{Representation, TdModel, TdModelConfig, Trial};

const GAMMA: f64 = 0.97;
const LAMBDA: f64 = 0.9;
/// Step size and number of trials for the strengths after long training. The step is small
/// because the weights also change within a trial, which shifts where they settle.
const LONG: (f64, usize) = (0.004, 10_000);
/// The same for the panel on early learning.
const EARLY: (f64, usize) = (0.02, 30);
const ONSET: usize = 1;
const MAX_INTERVAL: usize = 40;
const MAX_STEPS: usize = ONSET + MAX_INTERVAL + 1;
/// Length of the CS in trace conditioning.
const SHORT: usize = 4;

/// The predictions from the CS onset up to the US after `trials` trials with step size `alpha`.
fn condition(
    representation: Representation,
    interval: usize,
    length: usize,
    (alpha, trials): (f64, usize),
) -> Vec<f64> {
    let us = ONSET + interval;
    let trial = Trial::new(us + 1)
        .cs(0, ONSET..ONSET + length)
        .us(us..us + 1, 1.0);
    let config = TdModelConfig {
        alpha,
        gamma: GAMMA,
        lambda: LAMBDA,
    };
    let mut model = TdModel::new(representation, 1, MAX_STEPS, config);
    for _ in 0..trials {
        model.trial(&trial);
    }
    model.predictions(&trial)[ONSET..us].to_vec()
}

fn strongest(predictions: &[f64]) -> f64 {
    predictions.iter().copied().fold(0.0, f64::max)
}

/// Where the presence weight settles in delay conditioning. In a trial the TD error is
/// `−(1 − γ) w` before the last step of the CS and `1 − w` in it, each weighted by the trace
/// `z`; the sum is zero for `w = z_last / (z_last + (1 − γ) Σ z)` over the earlier `z`.
fn fixed_point(interval: usize) -> f64 {
    let (mut z, mut earlier) = (0.0, 0.0);
    for _ in 0..interval {
        earlier += z;
        z = GAMMA * LAMBDA * z + 1.0;
    }
    z / (z + (1.0 - GAMMA) * earlier)
}

fn main() -> anyhow::Result<()> {
    let intervals: Vec<usize> = (1..=MAX_INTERVAL).collect();
    let x: Vec<f64> = intervals.iter().map(|&n| n as f64).collect();
    let panel = |title: &str, y: &str| {
        LinePlot::new()
            .title(title)
            .x_label("Steps from CS onset to US")
            .y_label(y)
            .x_range(0.0, MAX_INTERVAL as f64)
            .y_range(0.0, 1.5)
    };
    let mut delay = panel("Delay conditioning", "Highest prediction before the US");
    let mut trace = panel(
        &format!("Trace conditioning (CS of {SHORT} steps)"),
        "Highest prediction before the US",
    );
    let mut early = panel("Delay, after 30 trials", "Prediction at the CS onset");

    println!("Highest prediction before the US, for intervals of 5, 20 and 40 steps:");
    for (i, (name, representation)) in REPRESENTATIONS.into_iter().enumerate() {
        let sweep =
            |f: &dyn Fn(usize) -> f64| -> Vec<f64> { intervals.iter().map(|&n| f(n)).collect() };
        let long = sweep(&|n| strongest(&condition(representation, n, n, LONG)));
        let short = sweep(&|n| strongest(&condition(representation, n, n.min(SHORT), LONG)));
        let onset = sweep(&|n| condition(representation, n, n, EARLY)[0]);
        for (kind, y) in [("delay", &long), ("trace", &short)] {
            println!(
                "  {name:<25} {kind}: {:.3}  {:.3}  {:.3}",
                y[4], y[19], y[39]
            );
        }
        let line = |y: &[f64]| Series::line(&x, y).color(PALETTE[i]).label(name);
        delay = delay.series(line(&long));
        trace = trace.series(line(&short));
        early = early.series(line(&onset));
    }
    let by_hand: Vec<f64> = intervals.iter().map(|&n| fixed_point(n)).collect();
    delay = delay.series(
        Series::points(&x, &by_hand)
            .color(PALETTE[3])
            .label("presence, by hand"),
    );
    let ideal: Vec<f64> = x.iter().map(|n| GAMMA.powf(n - 1.0)).collect();
    early = early.series(
        Series::line(&x, &ideal)
            .color(PALETTE[3])
            .dashed()
            .label("discounted US (dashed)"),
    );

    let path = skeg_lab_examples::output_path("sb14", "isi.png");
    Figure::new(1, 3)
        .panel_size(480, 420)
        .panel(delay)
        .panel(trace)
        .panel(early)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
