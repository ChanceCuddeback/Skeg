//! The width of coarse-coding features (S&B Example 9.3, Fig. 9.8).
//!
//! 50 overlapping intervals learn a square wave from noise-free samples at random
//! points. Wide intervals generalize broadly at first and narrow ones hardly at all,
//! so after 10 samples the estimates look very different. After 10 240 samples they look
//! almost the same: the width decides how learning starts, while the number of
//! features decides how fine the final function can be.
//!
//! The step size is 0.2 divided by the number of active features, so one sample closes
//! 20% of the error at its point whatever the width.
//!
//! Run: `cargo run --release -p sb09-prediction --bin coarse_coding`

use std::fmt::Write as _;

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg_lab_core::grid::linspace;
use skeg_lab_plot::plotters::style::RGBColor;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::features::{CoarseCoding, FeatureMap, add_scaled};
use skeg_lab_rl::prediction::LinearValue;

const GRAY: RGBColor = RGBColor(130, 130, 130);
const FEATURES: usize = 50;
const SAMPLES: [usize; 6] = [10, 40, 160, 640, 2560, 10_240];

/// 1 on the middle half of `[0, 2]`, 0 elsewhere.
fn square(x: f64) -> f64 {
    f64::from(u8::from((0.5..1.5).contains(&x)))
}

fn main() -> anyhow::Result<()> {
    let grid = linspace(0.0, 2.0, 401);
    let truth: Vec<f64> = grid.iter().map(|&x| square(x)).collect();
    let mut fig = Figure::new(2, 3).panel_size(440, 320);
    let mut panels: Vec<LinePlot> = SAMPLES
        .iter()
        .map(|n| {
            LinePlot::new()
                .title(format!("{n} samples"))
                .x_label("x")
                .y_label("value")
                .y_range(-0.4, 2.2)
                .series(Series::line(&grid, &truth).color(GRAY).label("target"))
        })
        .collect();
    println!("RMS error by the number of samples (1 run, the same samples for all widths):");
    println!("width  {}", SAMPLES.map(|n| format!("{n:>7}")).join(""));
    for (k, width) in [0.2, 0.4, 1.0].into_iter().enumerate() {
        let features = CoarseCoding {
            centers: linspace(0.0, 2.0, FEATURES)
                .into_iter()
                .map(|c| vec![c])
                .collect(),
            radius: width / 2.0,
        };
        let mut v = LinearValue::new(features);
        let mut rng = StdRng::seed_from_u64(1);
        let mut errors = String::new();
        let mut seen = 0;
        for (panel, n) in panels.iter_mut().zip(SAMPLES) {
            while seen < n {
                let x = rng.random_range(0.0..2.0);
                let active = v.features.features(&[x]);
                let alpha = 0.2 / active.len() as f64;
                let error = square(x) - v.value(&[x]);
                add_scaled(&mut v.w, alpha * error, &active);
                seen += 1;
            }
            let y: Vec<f64> = grid.iter().map(|&x| v.value(&[x])).collect();
            let mse = y
                .iter()
                .zip(&truth)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / grid.len() as f64;
            write!(errors, "{:>7.3}", mse.sqrt())?;
            *panel = std::mem::take(panel).series(
                Series::line(&grid, &y)
                    .color(PALETTE[k])
                    .label(format!("width {width}")),
            );
        }
        println!("{width:<6} {errors}");
    }
    for panel in panels {
        fig = fig.panel(panel);
    }
    let path = skeg_lab_examples::output_path("sb09", "coarse_coding.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
