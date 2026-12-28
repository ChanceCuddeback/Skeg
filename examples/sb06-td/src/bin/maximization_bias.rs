//! Maximization bias, and its cure by double learning (S&B Example 6.7, Fig. 6.5).
//!
//! From state A, "right" ends the episode with reward 0. "Left" leads to B, where each of
//! ten actions pays a random reward with mean −0.1. Left is the wrong choice, and an
//! ε-greedy policy with ε = 0.1 that knows this goes left in 5 % of the episodes.
//!
//! * **Left panel**: how often each method goes left. Q-learning is drawn to B, because
//!   the largest of ten noisy estimates is usually positive. It recovers only slowly,
//!   and after 300 episodes is still above 5 %. Double Q-learning comes down much sooner.
//! * **Right panel**: the estimate of going left, averaged over the runs. The true value
//!   is −0.1. Q-learning gives a positive number for the first half of
//!   the training. Both approach −0.1 slowly, since a method that stops going left also
//!   stops learning about it.
//!
//! The book does not say how many actions B has; ten is the choice made here.
//!
//! Run: `cargo run --release -p sb06-td --bin maximization_bias`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::td_control::{MaximizationBias, OneStepTarget, one_step_control};
use skeg_lab_rl::{TabularConfig, Training};

const RUNS: u64 = 10_000;
/// Runs for the value estimates, which need one training per number of episodes.
const VALUE_RUNS: u64 = 2000;
const EPISODES: usize = 300;
const B_ACTIONS: usize = 10;

fn train(target: OneStepTarget, episodes: usize, seed: u64) -> Training {
    let cfg = TabularConfig {
        episodes,
        ..TabularConfig::default() // α = 0.1, γ = 1, ε = 0.1, Q starts at 0
    };
    let mut env = MaximizationBias::new(B_ACTIONS);
    let shape = env.clone();
    let mut rng = StdRng::seed_from_u64(seed);
    one_step_control(&mut env, &cfg, target, |s| shape.actions_in(s), &mut rng)
}

fn main() -> anyhow::Result<()> {
    let greedy = 0.0;
    let methods = [
        (
            "Q-learning",
            OneStepTarget::Expected {
                target_epsilon: greedy,
            },
        ),
        (
            "Double Q-learning",
            OneStepTarget::DoubleExpected {
                target_epsilon: greedy,
            },
        ),
    ];
    let mut choice = LinePlot::new()
        .title(format!("Left actions from A, {RUNS} runs"))
        .x_label("Episode")
        .y_label("% of runs that go left")
        .x_range(0.0, EPISODES as f64)
        .y_range(0.0, 100.0);
    let mut value = LinePlot::new()
        .title(format!("Estimated value of going left, {VALUE_RUNS} runs"))
        .x_label("Episodes")
        .y_label("Mean estimate of Q(A, left)")
        .x_range(0.0, EPISODES as f64)
        .y_range(-0.15, 0.2);
    let episodes: Vec<f64> = (1..=EPISODES).map(|k| k as f64).collect();
    let checkpoints: Vec<usize> = (0..=EPISODES).step_by(20).collect();
    let at: Vec<f64> = checkpoints.iter().map(|&k| k as f64).collect();
    println!(
        "{RUNS} runs (values: {VALUE_RUNS})  % left: peak   episode 100   last 10    Q(A, left) at the end"
    );
    for (name, target) in methods {
        let mut left = vec![0.0; EPISODES];
        for seed in 0..RUNS {
            // Going left takes two steps, going right takes one.
            for (l, &length) in left.iter_mut().zip(&train(target, EPISODES, seed).lengths) {
                *l += f64::from(u8::from(length == 2)) * 100.0 / RUNS as f64;
            }
        }
        let estimates: Vec<f64> = checkpoints
            .iter()
            .map(|&k| {
                (0..VALUE_RUNS)
                    .map(|seed| {
                        let q = train(target, k, seed).q;
                        q.get(MaximizationBias::A, MaximizationBias::LEFT)
                    })
                    .sum::<f64>()
                    / VALUE_RUNS as f64
            })
            .collect();
        println!(
            "  {name:<30}{:>8.1}   {:>11.1}   {:>7.1}   {:>14.3}",
            left.iter().copied().fold(0.0, f64::max),
            left[99],
            left[EPISODES - 10..].iter().sum::<f64>() / 10.0,
            estimates[estimates.len() - 1]
        );
        choice = choice.series(Series::line(&episodes, &left).label(name));
        value = value.series(Series::line(&at, &estimates).label(name));
    }
    let ends = [0.0, EPISODES as f64];
    choice = choice.series(
        Series::line(&ends, &[5.0, 5.0])
            .label("optimal, 5 %")
            .dashed(),
    );
    let truth = MaximizationBias::MEAN_REWARD;
    value = value.series(
        Series::line(&ends, &[truth, truth])
            .label("true value")
            .dashed(),
    );

    let path = skeg_lab_examples::output_path("sb06", "maximization_bias.png");
    Figure::new(1, 2)
        .panel_size(620, 460)
        .panel(choice)
        .panel(value)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
