//! Parameter study of the bandit algorithms (Sutton & Barto, Fig. 2.6).
//!
//! Each point is the reward per step over the first 1000 steps, averaged over 2000
//! tasks of the 10-armed testbed, for one setting of the method's own parameter:
//! ε, the step size α, the UCB constant c, or the optimistic initial value Q₁.
//!
//! What to look at: every curve is an inverted U. Too little exploration locks in
//! mistakes, too much wastes pulls. A method is easy to tune if its hump is
//! broad. UCB reaches the highest point on this testbed.
//!
//! Run: `cargo run --release -p sb02-bandits --bin parameter_study`

use sb02_bandits::{ARMS, STEPS, TASKS, epsilon_greedy, mean, save, study, testbed_curve, ucb};
use skeg_lab_plot::{Figure, LinePlot};
use skeg_lab_rl::bandit::{BanditAgent, GradientAgent, StepSize};

fn score<A: BanditAgent>(agent: impl Fn() -> A) -> f64 {
    mean(&testbed_curve(0.0, agent).reward)
}

fn main() -> anyhow::Result<()> {
    println!("Best mean reward over the first {STEPS} steps ({TASKS} tasks per setting):");
    let average = StepSize::SampleAverage;
    let plot = LinePlot::new()
        .title("Average reward over the first 1000 steps")
        .x_label("Parameter: ε, α, c or Q₁")
        .y_label("Reward per step")
        .log_x(true)
        .y_range(0.9, 1.75);
    let plot = study(plot, "ε-greedy (ε)", -7..=-2, |eps| {
        score(|| epsilon_greedy(eps, 0.0, average))
    });
    let plot = study(plot, "gradient bandit (α)", -5..=2, |alpha| {
        score(|| GradientAgent::new(ARMS, alpha, Some(average)))
    });
    let plot = study(plot, "UCB (c)", -4..=2, |c| score(|| ucb(c)));
    let plot = study(
        plot,
        "optimistic greedy, α = 0.1 (Q₁)",
        -2..=2,
        |initial| score(|| epsilon_greedy(0.0, initial, StepSize::Constant(0.1))),
    );
    save(
        &Figure::new(1, 1).panel_size(800, 500).panel(plot),
        "parameter_study",
    )
}
