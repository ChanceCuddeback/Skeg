//! Optimistic initial values (Sutton & Barto, Fig. 2.3, with Exercises 2.6 and 2.7).
//!
//! With a constant step size α = 0.1, a purely greedy agent that starts from
//! estimates of +5 competes with ε-greedy (ε = 0.1) that starts from 0. True means
//! are around 0, so every arm disappoints the optimist and it tries them all.
//!
//! What to look at:
//!
//! * The optimist is worse at first, because it explores more, then better,
//!   because its exploration ends by itself.
//! * Its spike at step 11 (Exercise 2.6): in the first ten steps it tries each arm
//!   once, in random order. Then the arm with the best first reward still has the
//!   highest estimate, and that is the best arm far more often than chance. The
//!   estimate drops again and the agent goes back to the others.
//! * The third curve is not in the book's figure: the same optimist with the
//!   unbiased step size of Exercise 2.7. Its first reward replaces the initial
//!   value, so the optimism lasts only until every arm has been tried once. It then
//!   simply stays with what looks best. That is far better early on, but the true
//!   optimist keeps comparing for longer and passes it after some 350 steps.
//!
//! Run: `cargo run --release -p sb02-bandits --bin optimistic`

use sb02_bandits::{
    STEPS, TASKS, epsilon_greedy, print_tail, print_tail_header, save, step_panel, testbed_curve,
};
use skeg_lab_plot::Figure;
use skeg_lab_rl::bandit::StepSize;

fn main() -> anyhow::Result<()> {
    let settings = [
        ("Q₁ = 5, ε = 0", 0.0, 5.0, StepSize::Constant(0.1)),
        ("Q₁ = 0, ε = 0.1", 0.1, 0.0, StepSize::Constant(0.1)),
        (
            "Q₁ = 5, ε = 0, unbiased α",
            0.0,
            5.0,
            StepSize::Unbiased(0.1),
        ),
    ];
    let curves = settings
        .map(|(_, eps, initial, step)| testbed_curve(0.0, || epsilon_greedy(eps, initial, step)));
    print_tail_header(TASKS, STEPS);
    for ((name, ..), c) in settings.iter().zip(&curves) {
        print_tail(name, c);
    }
    print!("Optimist, % optimal at steps 9–13:");
    for p in &curves[0].optimal[8..13] {
        print!(" {p:.1}");
    }
    println!();

    let lines = |n: usize| {
        settings
            .iter()
            .zip(&curves)
            .map(move |((name, ..), c)| (*name, &c.optimal[..n]))
    };
    let figure = Figure::new(1, 2)
        .panel_size(640, 440)
        .panel(step_panel("Best arm chosen", "% of tasks", lines(STEPS)).y_range(0.0, 130.0))
        .panel(step_panel("The first 60 steps", "% of tasks", lines(60)).y_range(0.0, 110.0));
    save(&figure, "optimistic")
}
