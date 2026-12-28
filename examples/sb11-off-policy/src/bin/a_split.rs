//! What the residual gradient converges to (Sutton & Barto, 2nd ed., Examples 11.2
//! and 11.3).
//!
//! **A-split**: A leads to B or C by a coin toss; B then pays 1 and C pays 0. The true
//! values are 1/2, 1 and 0. The naive residual gradient minimizes the squared TD error,
//! which also punishes the jump from A to B or C, and settles on 1/2, 3/4, 1/4 although
//! it has one weight per state. Drawing the next state twice (double sampling) removes
//! that bias and gives the true values.
//!
//! **A-presplit**: the coin is tossed before the start, so A1 always leads to B and A2
//! to C, and the two share a weight. Every transition is deterministic, so a second
//! sample is a copy of the first and changes nothing. The smallest Bellman error really
//! is at 1/2, 3/4, 1/4: here the objective is wrong, not the way it is sampled.
//!
//! Semi-gradient TD finds 1/2, 1, 0 in both. Look at the solid lines (B) and the dashed
//! lines (C); A, not drawn, tends to 1/2 for every method.
//!
//! Step size 0.02, mean of 50 runs of 1000 episodes; two updates per episode.
//!
//! Run: `cargo run --release -p sb11-off-policy --bin a_split`

use rand::{SeedableRng, rngs::StdRng};
use sb11_off_policy::{History, show};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::off_policy::{
    Counterexample, naive_residual_gradient, residual_gradient, semi_gradient_td,
};

const ALPHA: f64 = 0.02;
const EPISODES: usize = 1000;
const RUNS: u64 = 50;

#[derive(Clone, Copy)]
enum Method {
    Td,
    Naive,
    DoubleSampling,
}

/// Weights (A, B, C) after every episode, averaged over the runs.
fn learn(task: &Counterexample, method: Method) -> History {
    let gamma = task.gamma();
    let mut mean = vec![vec![0.0; 3]; EPISODES + 1];
    for run in 0..RUNS {
        let mut env = task.clone();
        let mut rng = StdRng::seed_from_u64(run);
        let mut w = vec![0.0; 3];
        for row in &mut mean[1..] {
            // Both problems have exactly two steps per episode.
            for _ in 0..2 {
                let (_, s, step) = env.next_step(&mut rng);
                match method {
                    Method::Td => semi_gradient_td(&mut w, &step, ALPHA, gamma),
                    Method::Naive => naive_residual_gradient(&mut w, &step, ALPHA, gamma),
                    Method::DoubleSampling => {
                        let second = env.resample(s, &mut rng);
                        residual_gradient(&mut w, &step, &second, ALPHA, gamma)
                    }
                };
            }
            for (m, w) in row.iter_mut().zip(&w) {
                *m += w / RUNS as f64;
            }
        }
    }
    let mut history = History::default();
    for row in &mean {
        history.push(row);
    }
    history
}

fn main() -> anyhow::Result<()> {
    let mut figure = Figure::new(1, 2).panel_size(620, 440);
    for (name, task) in [
        ("A-split", Counterexample::a_split()),
        ("A-presplit", Counterexample::a_presplit()),
    ] {
        let problem = task.problem();
        println!("{name}, weights (A, B, C)");
        println!("  Smallest VE:  {}", show(&problem.min_ve()));
        println!("  Smallest BE:  {}", show(&problem.min_be()));
        println!("  TD fixed point: {}", show(&problem.td_fixed_point()));
        for w in [[0.5, 1.0, 0.0], [0.5, 0.75, 0.25]] {
            println!(
                "  At {}: squared TD error {:.4}, BE {:.4}, VE {:.4}",
                show(&w),
                task.squared_td_error(&w),
                problem.be(&w),
                problem.ve(&w)
            );
        }
        let mut plot = LinePlot::new()
            .title(format!("{name}: B solid, C dashed"))
            .x_label("Episodes")
            .y_label("Estimated value")
            .x_range(0.0, EPISODES as f64)
            .y_range(-0.15, 1.45);
        // On A-presplit double sampling and the naive method coincide, so the first is
        // drawn wide, underneath.
        for (k, label, method) in [
            (
                2,
                "Residual gradient, double sampling",
                Method::DoubleSampling,
            ),
            (1, "Naive residual gradient", Method::Naive),
            (0, "Semi-gradient TD", Method::Td),
        ] {
            let history = learn(&task, method);
            println!("  {label}: {}", show(history.last()));
            let width = if k == 2 { 5 } else { 2 };
            let line = |component| {
                // Every tenth episode: wide strokes render badly on very short segments.
                let (x, y): (Vec<f64>, Vec<f64>) = history
                    .component(component)
                    .into_iter()
                    .enumerate()
                    .step_by(10)
                    .map(|(episode, value)| (episode as f64, value))
                    .unzip();
                Series::line(&x, &y).color(PALETTE[k]).width(width)
            };
            plot = plot.series(line(1).label(label)).series(line(2).dashed());
        }
        figure = figure.panel(plot);
    }
    let path = skeg_lab_examples::output_path("sb11", "a_split.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
