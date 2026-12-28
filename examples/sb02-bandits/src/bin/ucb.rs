//! Upper-confidence-bound action selection (Sutton & Barto, Fig. 2.4).
//!
//! UCB with c = 2 against ε-greedy with ε = 0.1, both with sample averages.
//!
//! What to look at: UCB does better except at the start, because it explores the
//! arms that might be best instead of any arm. The spike at step 11 (Exercise
//! 2.8) has a simple cause: the first ten steps try every arm once. At step 11
//! all bonuses are equal, so the agent takes the arm with the best first reward.
//! That arm's bonus then shrinks while the others grow, and the agent leaves it.
//! With c = 1 the bonus counts for less against the reward differences, so the
//! agent leaves the good arm less often and the drop after the spike is smaller.
//!
//! Run: `cargo run --release -p sb02-bandits --bin ucb`

use sb02_bandits::{
    STEPS, TASKS, epsilon_greedy, print_tail, print_tail_header, save, step_panel, testbed_curve,
    ucb,
};
use skeg_lab_plot::Figure;
use skeg_lab_rl::bandit::StepSize;

fn main() -> anyhow::Result<()> {
    let names = ["UCB, c = 2", "ε-greedy, ε = 0.1", "UCB, c = 1"];
    let curves = [
        testbed_curve(0.0, || ucb(2.0)),
        testbed_curve(0.0, || epsilon_greedy(0.1, 0.0, StepSize::SampleAverage)),
        testbed_curve(0.0, || ucb(1.0)),
    ];
    print_tail_header(TASKS, STEPS);
    for (name, c) in names.iter().zip(&curves) {
        print_tail(name, c);
    }
    for k in [0, 2] {
        print!("{}, reward at steps 9–14:", names[k]);
        for r in &curves[k].reward[8..14] {
            print!(" {r:.2}");
        }
        println!();
    }
    let lines = |n: usize| {
        names
            .into_iter()
            .zip(curves.iter().map(move |c| &c.reward[..n]))
    };
    let figure = Figure::new(1, 2)
        .panel_size(640, 440)
        .panel(step_panel("Average reward", "Reward", lines(STEPS)).y_range(0.0, 2.0))
        .panel(step_panel("The first 60 steps", "Reward", lines(60)).y_range(0.0, 1.8));
    save(&figure, "ucb")
}
