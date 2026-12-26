//! ε-greedy on the 10-armed testbed (Sutton & Barto, Fig. 2.2).
//!
//! Sample averages with ε = 0 (greedy), 0.01 and 0.1, averaged over 2000 tasks.
//!
//! What to look at: the greedy agent keeps up for the first few dozen steps, then
//! stays with whatever arm paid well early, and in about two thirds of the tasks that is
//! the wrong one. ε = 0.1 finds the best arm sooner, but can never pull it more
//! than 91% of the time. ε = 0.01 improves more slowly; its ceiling is higher
//! (99.1%), so it would overtake later than the 1000 steps shown.
//!
//! Run: `cargo run --release -p sb02-bandits --bin epsilon_greedy`

use sb02_bandits::{
    STEPS, TASKS, epsilon_greedy, print_tail, print_tail_header, save, step_panel, testbed_curve,
};
use skeg_lab_plot::Figure;
use skeg_lab_rl::bandit::StepSize;

fn main() -> anyhow::Result<()> {
    let names = ["ε = 0 (greedy)", "ε = 0.01", "ε = 0.1"];
    let curves = [0.0, 0.01, 0.1]
        .map(|eps| testbed_curve(0.0, || epsilon_greedy(eps, 0.0, StepSize::SampleAverage)));
    print_tail_header(TASKS, STEPS);
    for (name, c) in names.iter().zip(&curves) {
        print_tail(name, c);
    }
    let rewards = names.into_iter().zip(curves.iter().map(|c| &c.reward[..]));
    let optimal = names.into_iter().zip(curves.iter().map(|c| &c.optimal[..]));
    let figure = Figure::new(1, 2)
        .panel_size(640, 440)
        .panel(step_panel("Average reward", "Reward", rewards).y_range(0.0, 2.0))
        .panel(step_panel("Best arm chosen", "% of tasks", optimal).y_range(0.0, 130.0));
    save(&figure, "epsilon_greedy")
}
