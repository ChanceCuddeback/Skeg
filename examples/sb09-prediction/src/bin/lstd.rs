//! Least-squares TD against TD(0): how much each learns from the same episodes
//! (S&B §9.8; not a figure in the book).
//!
//! The task is the 1000-state random walk with 20 groups of 50 states. LSTD and TD(0)
//! have the same solution, the TD fixed point, whose error is the dashed line. TD(0)
//! has to choose between a large step size, which starts fast and stays noisy, and a
//! small one, which is slow. LSTD solves for the fixed point of the data seen so far. It
//! leads for the first 50 episodes and keeps improving. A step size of 0.05 catches up
//! with it after some 500 episodes, but only because it was picked for that length.
//!
//! It has a price: the update touches a 20 × 20 matrix where TD(0) touches one weight.
//! And `ε`, the ridge term, is a parameter after all: with `ε = 10` LSTD starts more
//! slowly than TD(0) with a large step size.
//!
//! Run: `cargo run --release -p sb09-prediction --bin lstd`

use rand::{SeedableRng, rngs::StdRng};
use sb09_prediction::ThousandStates;
use skeg_lab_plot::plotters::style::RGBColor;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::features::{Aggregation, FeatureMap};
use skeg_lab_rl::prediction::{JumpWalk, LinearValue, Lstd, TdConfig, semi_gradient_td};

const GRAY: RGBColor = RGBColor(130, 130, 130);
const RUNS: u64 = 30;
const EPISODES: usize = 1000;
/// Where the error is measured: 1, 2, 4, … and the end.
const CHECKS: [usize; 11] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, EPISODES];

/// Mean `√VE` at `CHECKS`. `start` makes a fresh learner, which adds one episode per
/// call and returns its weights.
fn curve<L>(
    problem: &ThousandStates,
    groups: Aggregation,
    mut start: impl FnMut() -> L,
    mut learn: impl FnMut(&mut L, &mut JumpWalk, &mut StdRng) -> Vec<f64>,
) -> Vec<f64> {
    let mut error = vec![0.0; CHECKS.len()];
    let mut walk = problem.walk.clone();
    for run in 0..RUNS {
        let mut learner = start();
        let mut rng = StdRng::seed_from_u64(run);
        let mut v = LinearValue::new(groups);
        let mut seen = 0;
        for (e, check) in error.iter_mut().zip(CHECKS) {
            while seen < check {
                v.w = learn(&mut learner, &mut walk, &mut rng);
                seen += 1;
            }
            *e += problem.root_ve(&v) / RUNS as f64;
        }
    }
    error
}

fn main() -> anyhow::Result<()> {
    let problem = ThousandStates::new();
    let groups = Aggregation {
        lo: 0.0,
        hi: 1000.0,
        groups: 20,
    };
    let mut fixed = LinearValue::new(groups);
    fixed.w = problem.model.td_fixed_point(&groups, 1.0);
    let floor = problem.root_ve(&fixed);

    let x = CHECKS.map(|n| n as f64);
    let mut plot = LinePlot::new()
        .title("LSTD and TD(0), 1000-state random walk, 20 groups")
        .x_label("episodes")
        .y_label("√VE")
        .log_x(true)
        .y_range(0.0, 0.75);
    println!("√VE, mean of {RUNS} runs; the TD fixed point has {floor:.4}");
    println!(
        "{:<18}{:>8}{:>8}{:>8}{:>8}",
        "episodes", 1, 16, 128, EPISODES
    );
    let mut add = |name: String, color, dashed: bool, y: &[f64]| {
        println!(
            "{name:<18}{:>8.3}{:>8.3}{:>8.3}{:>8.3}",
            y[0], y[4], y[7], y[10]
        );
        let series = Series::line(&x, y).color(color).label(name);
        plot = std::mem::take(&mut plot).series(if dashed { series.dashed() } else { series });
    };
    for (k, epsilon) in [0.1, 10.0].into_iter().enumerate() {
        let y = curve(
            &problem,
            groups,
            || Lstd::new(groups.dim(), epsilon, 1.0),
            |lstd, walk, rng| {
                lstd.observe_episode(walk, &groups, |_| 0, rng);
                lstd.weights()
            },
        );
        add(format!("LSTD, ε = {epsilon}"), PALETTE[k], false, &y);
    }
    for (k, alpha) in [0.2, 0.05, 0.01].into_iter().enumerate() {
        let cfg = TdConfig {
            n: 1,
            alpha,
            gamma: 1.0,
        };
        let y = curve(
            &problem,
            groups,
            || LinearValue::new(groups),
            |v, walk, rng| {
                semi_gradient_td(walk, v, |_| 0, &cfg, rng);
                v.w.clone()
            },
        );
        add(format!("TD(0), α = {alpha}"), PALETTE[k + 2], false, &y);
    }
    add("TD fixed point".into(), GRAY, true, &[floor; 11]);

    let path = skeg_lab_examples::output_path("sb09", "lstd.png");
    Figure::new(1, 1)
        .panel_size(760, 520)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
