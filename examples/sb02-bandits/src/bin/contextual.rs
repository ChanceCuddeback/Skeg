//! Associative search (Sutton & Barto, §2.9 and Exercise 2.10).
//!
//! Two arms and two cases, A and B, drawn at random before each pull:
//!
//! | | arm 1 | arm 2 |
//! |---|---|---|
//! | case A | 0.1 | 0.2 |
//! | case B | 0.9 | 0.8 |
//!
//! An agent that cannot tell the cases apart sees two arms that both pay 0.5 on
//! average, so nothing it does matters: its best score is 0.5. An agent that is
//! told the case can learn arm 2 for A and arm 1 for B, worth 0.55.
//!
//! Both agents are ε-greedy with sample averages and ε = 0.1. The informed one is
//! the same agent, one copy per case. It approaches 0.545, not 0.55, because it
//! loses 0.1 in the 5% of pulls where exploration picks the wrong arm.
//!
//! Run: `cargo run --release -p sb02-bandits --bin contextual`

use sb02_bandits::{Curve, average_curve, mean, save, step_panel};
use skeg_lab_plot::{Figure, PALETTE, Series};
use skeg_lab_rl::bandit::{
    ContextualBandit, EpsilonGreedy, GaussianBandit, PerContext, StepSize, ValueAgent,
};

const TASKS: u64 = 20_000;
const STEPS: usize = 1000;
/// Standard deviation of the rewards. The exercise only gives the means.
const NOISE: f64 = 0.1;
/// The curves are averaged over blocks of this many steps.
const BLOCK: usize = 20;

fn cases<R: rand::Rng>(rng: &mut R) -> ContextualBandit<GaussianBandit> {
    let tasks =
        [[0.1, 0.2], [0.9, 0.8]].map(|means| GaussianBandit::new(means.to_vec()).with_noise(NOISE));
    ContextualBandit::new(tasks.to_vec(), rng)
}

fn main() -> anyhow::Result<()> {
    let exact = cases(&mut sb02_bandits::agent_rng(0));
    let (blind_best, informed_best) = (exact.best_without_context(), exact.best_with_context());
    println!("Best possible: {blind_best:.3} without the case, {informed_best:.3} with it");

    let agent = || ValueAgent::new(2, 0.0, StepSize::SampleAverage, EpsilonGreedy(0.1));
    let curves: [(&str, Curve); 2] = [
        ("case hidden", average_curve(TASKS, STEPS, cases, agent)),
        (
            "case shown",
            average_curve(TASKS, STEPS, cases, || PerContext::new(2, agent())),
        ),
    ];
    println!("Mean over steps {}–{STEPS}, {TASKS} runs:", STEPS / 2 + 1);
    let mut plot = step_panel("Exercise 2.10, ε-greedy with ε = 0.1", "Average reward", [])
        .x_range(0.0, STEPS as f64)
        .y_range(0.48, 0.58);
    let steps: Vec<f64> = (0..STEPS / BLOCK)
        .map(|b| (b as f64 + 0.5) * BLOCK as f64)
        .collect();
    for (name, c) in &curves {
        println!("  {name:<12} {:.4}", mean(&c.reward[STEPS / 2..]));
        let y: Vec<f64> = c.reward.chunks(BLOCK).map(mean).collect();
        plot = plot.series(Series::line(&steps, &y).label(*name));
    }
    for (k, best) in [blind_best, informed_best].into_iter().enumerate() {
        plot = plot.series(
            Series::line(&[0.0, STEPS as f64], &[best, best])
                .color(PALETTE[k])
                .dashed(),
        );
    }
    save(
        &Figure::new(1, 1).panel_size(720, 440).panel(plot),
        "contextual",
    )
}
