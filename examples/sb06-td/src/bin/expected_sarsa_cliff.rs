//! SARSA, Q-learning and Expected SARSA on the cliff walk against the step size
//! (S&B Fig. 6.3).
//!
//! * **Interim** (dashed): mean return over the first 100 episodes.
//! * **Asymptotic** (solid): mean return over 100 000 episodes.
//!
//! The world is deterministic, so all randomness comes from the policy. Expected SARSA
//! averages over that and can use α = 1 without harm. SARSA samples its next action; a
//! large α makes its values jump with every sample, so in the long run it needs a small
//! one, which in turn is slow at first. Q-learning also has no noise in its target, but
//! it learns the path along the edge and falls off while exploring.
//!
//! For α near 1, SARSA's long-run return falls far below the plotted range (the table has
//! the numbers), and its interim return is then the better of the two: the damage comes
//! only after more episodes.
//!
//! The book averages 50 000 runs (interim) and 10 runs (asymptotic). This binary uses
//! 400 runs and 1 run to stay within a minute, enough for smooth curves.
//!
//! Run: `cargo run --release -p sb06-td --bin expected_sarsa_cliff`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::td_control::expected_sarsa;
use skeg_lab_rl::{GridWorld, TabularConfig, Training, q_learning, sarsa};

const INTERIM: (usize, u64) = (100, 400);
const ASYMPTOTIC: (usize, u64) = (100_000, 1);

type Learner = fn(&mut GridWorld, &TabularConfig, &mut StdRng) -> Training;

/// Mean return per episode over all episodes and runs.
fn performance(learner: Learner, alpha: f64, (episodes, runs): (usize, u64)) -> f64 {
    let cfg = TabularConfig {
        episodes,
        alpha,
        ..TabularConfig::default() // γ = 1, ε = 0.1, Q starts at 0
    };
    let total: f64 = (0..runs)
        .map(|seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            learner(&mut GridWorld::cliff_walking(), &cfg, &mut rng)
                .returns
                .iter()
                .sum::<f64>()
        })
        .sum();
    total / (episodes as f64 * runs as f64)
}

fn main() -> anyhow::Result<()> {
    let learners: [(&str, Learner); 3] = [
        ("SARSA", sarsa),
        ("Q-learning", q_learning),
        ("Expected SARSA", |env, cfg, rng| {
            expected_sarsa(env, cfg, cfg.epsilon, rng)
        }),
    ];
    let alphas: Vec<f64> = (2..=20).map(|i| f64::from(i) * 0.05).collect();
    let mut plot = LinePlot::new()
        .title("Cliff walking, ε = 0.1: return per episode")
        .x_label("Step size α")
        .y_label("Sum of rewards per episode")
        .x_range(0.1, 1.0)
        .y_range(-160.0, 40.0);
    println!(
        "Interim: {} episodes, {} runs. Asymptotic: {} episodes, {} runs.",
        INTERIM.0, INTERIM.1, ASYMPTOTIC.0, ASYMPTOTIC.1
    );
    println!("                              best (at α)      at α = 0.1   at α = 1");
    for ((name, learner), color) in learners.into_iter().zip(PALETTE) {
        for (kind, amount) in [("asymptotic", ASYMPTOTIC), ("interim", INTERIM)] {
            let y: Vec<f64> = alphas
                .iter()
                .map(|&alpha| performance(learner, alpha, amount))
                .collect();
            let best = (0..y.len()).fold(0, |b, i| if y[i] > y[b] { i } else { b });
            println!(
                "  {name:<15}{kind:<11}{:>7.1} ({:.2})   {:>10.1}   {:>8.1}",
                y[best],
                alphas[best],
                y[0],
                y[y.len() - 1]
            );
            let line = Series::line(&alphas, &y)
                .label(format!("{name}, {kind}"))
                .color(color);
            plot = plot.series(if kind == "interim" {
                line.dashed()
            } else {
                line
            });
        }
    }
    let path = skeg_lab_examples::output_path("sb06", "expected_sarsa_cliff.png");
    Figure::new(1, 1)
        .panel_size(860, 560)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
