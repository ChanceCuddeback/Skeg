//! The gradient bandit with and without a baseline (Sutton & Barto, Fig. 2.5).
//!
//! The testbed is shifted: true means are drawn around +4 instead of 0. With the
//! average reward as baseline the shift does not matter, since only differences
//! from the average count. Without a baseline every reward is large and positive,
//! so each pull raises the preference of its own arm, good or bad, and the
//! agent commits to an arm long before it knows which one is best.
//!
//! What to look at: both curves with a baseline stay well above their partner
//! without one. A large α = 0.4 learns fast but settles too early in some
//! tasks; α = 0.1 is slower and ends higher.
//!
//! Run: `cargo run --release -p sb02-bandits --bin gradient`

use sb02_bandits::{
    ARMS, STEPS, TASKS, print_tail, print_tail_header, save, step_panel, testbed_curve,
};
use skeg_lab_plot::Figure;
use skeg_lab_rl::bandit::{GradientAgent, StepSize};

fn main() -> anyhow::Result<()> {
    let average = Some(StepSize::SampleAverage);
    let settings = [
        ("α = 0.1, baseline", 0.1, average),
        ("α = 0.4, baseline", 0.4, average),
        ("α = 0.1, no baseline", 0.1, None),
        ("α = 0.4, no baseline", 0.4, None),
    ];
    let curves = settings.map(|(_, alpha, baseline)| {
        testbed_curve(4.0, || GradientAgent::new(ARMS, alpha, baseline))
    });
    print_tail_header(TASKS, STEPS);
    for ((name, ..), c) in settings.iter().zip(&curves) {
        print_tail(name, c);
    }
    let lines = settings
        .iter()
        .zip(&curves)
        .map(|((name, ..), c)| (*name, &c.optimal[..]));
    let figure = Figure::new(1, 1).panel_size(800, 480).panel(
        step_panel(
            "Gradient bandit, true means around +4",
            "Best arm chosen, % of tasks",
            lines,
        )
        .y_range(0.0, 130.0),
    );
    save(&figure, "gradient")
}
