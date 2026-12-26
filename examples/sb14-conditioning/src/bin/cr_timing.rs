//! The course of the US prediction within a trial (S&B §14.2.4), for the three
//! ways to represent a stimulus over time.
//!
//! The CS comes on at step 5 and stays on until the US at step 30. Animals respond in
//! anticipation, and the response tends to be largest around the time of the US. If the
//! response follows the prediction, the representation decides what it can look like.
//! Each panel shows the prediction during a trial, after more and more training.
//!
//! * **Complete serial compound**: one weight per step, so in the end the prediction is exactly the
//!   discounted US, an exponential that rises to 1 (dashed) and stops at the US.
//! * **Presence**: a single weight. The prediction can only switch on and off with the CS, at a
//!   height between the two ends of the ideal curve. The model has no idea of time.
//! * **Microstimuli**: overlapping bumps that get wider with the time since the onset. The
//!   prediction rises gradually, but it peaks several steps *before* the US. Right after the
//!   US there is nothing left to predict, and the blurred features cannot jump from 1 to 0,
//!   so the curve starts to fall early and goes on past the US.
//! * **Microstimuli, also for the US**: in Ludvig, Sutton & Kehoe (2008) the US is a stimulus
//!   as well and leaves its own microstimuli. Their negative weights cancel what is
//!   left of the prediction after the US, and the peak moves up to it.
//!
//! The timing and the parameters are ours, so compare the shapes with the book and not the numbers.
//!
//! Run: `cargo run --release -p sb14-conditioning --bin cr_timing`

use sb14_conditioning::REPRESENTATIONS;
use skeg_lab_plot::{Colormap, Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::conditioning::{TdModel, TdModelConfig, Trial};

const STEPS: usize = 45;
const ONSET: usize = 5;
const US: usize = 30;
const CONFIG: TdModelConfig = TdModelConfig {
    alpha: 0.05,
    gamma: 0.97,
    lambda: 0.95,
};
/// The trial numbers after which the prediction is drawn.
const SHOWN: [usize; 5] = [2, 10, 30, 100, 2000];

fn main() -> anyhow::Result<()> {
    let trial = Trial::new(STEPS).cs(0, ONSET..US).us(US..US + 1, 1.0);
    // The same trial, where the US also acts as a stimulus of its own from its onset.
    let us_as_stimulus = trial.clone().cs(1, US..US + 1);
    let [(_, serial), (_, micro), (_, presence)] = REPRESENTATIONS;
    let panels = [
        ("Complete serial compound", serial, &trial),
        ("Presence", presence, &trial),
        ("Microstimuli", micro, &trial),
        ("Microstimuli, also for the US", micro, &us_as_stimulus),
    ];
    let time: Vec<f64> = (0..STEPS).map(|t| t as f64).collect();
    let ideal: Vec<f64> = (ONSET..US)
        .map(|t| CONFIG.gamma.powf((US - 1 - t) as f64))
        .collect();
    let mut figure = Figure::new(2, 2).panel_size(560, 380);
    println!(
        "After {} trials:            onset   last step before the US   highest at step",
        SHOWN[4]
    );
    for (name, representation, trial) in panels {
        let mut model = TdModel::new(representation, 2, STEPS, CONFIG);
        let mut plot = LinePlot::new()
            .title(name)
            .x_label("Step in the trial (CS on at 5, US at 30)")
            .y_label("Prediction")
            .y_range(-0.1, 1.7);
        let mut done = 0;
        for (i, trials) in SHOWN.into_iter().enumerate() {
            for _ in done..trials {
                model.trial(trial);
            }
            done = trials;
            let shade = Colormap::Viridis.color(0.85 * (1.0 - i as f64 / 4.0));
            plot = plot.series(
                Series::line(&time, &model.predictions(trial))
                    .color(shade)
                    .label(format!("after {trials} trials")),
            );
        }
        let v = model.predictions(trial);
        let highest = (0..STEPS).fold(0, |best, t| if v[t] > v[best] { t } else { best });
        println!(
            "  {name:<30} {:.3}   {:.3}                     {highest}",
            v[ONSET],
            v[US - 1]
        );
        figure = figure.panel(
            plot.series(
                Series::line(&time[ONSET..US], &ideal)
                    .color(PALETTE[1])
                    .dashed()
                    .label("discounted US (dashed)"),
            ),
        );
    }
    let path = skeg_lab_examples::output_path("sb14", "cr_timing.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
