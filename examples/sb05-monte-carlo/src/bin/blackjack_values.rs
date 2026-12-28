//! Monte Carlo evaluation of a blackjack policy (S&B Example 5.1, Fig. 5.1).
//!
//! The policy sticks on 20 and 21 and otherwise hits. First-visit Monte Carlo
//! estimates its state values from simulated games, after 10 000 and after 500 000
//! of them. The right column is the exact solution, which the book does not show.
//!
//! What to look at:
//!
//! * After 10 000 games the bottom row (no usable ace) is recognizable, but the top
//!   row is still rough: a usable ace is rare, so those states have seen few games.
//! * After 500 000 games both rows look like the exact ones. The remaining errors are
//!   about one standard error, `σ / √n`. That is what an average of `n` independent
//!   returns should have: they are sampling noise, not a flaw of the method.
//! * The values jump up at 20 and 21, where the policy sticks. The drop at the left
//!   edge of the surface is a dealer's ace.
//!
//! Here a natural (ace and ten at once) is not part of the state "21 with a usable
//! ace"; see `skeg_lab_rl::blackjack`.
//!
//! Run: `cargo run --release -p sb05-monte-carlo --bin blackjack_values`

use rand::{SeedableRng, rngs::StdRng};
use sb05_monte_carlo::{differences, value_surface};
use skeg_lab_examples::output_path;
use skeg_lab_plot::Figure;
use skeg_lab_rl::blackjack::{Blackjack, DECISION_STATES, stick_on_20_policy};
use skeg_lab_rl::monte_carlo::{Episode, McPrediction, Visits};
use skeg_lab_rl::policy::TabularPolicy;
use skeg_lab_rl::{DiscreteStates, policy_evaluation};

const CHECKPOINTS: [u32; 2] = [10_000, 500_000];

fn main() -> anyhow::Result<()> {
    let mut env = Blackjack::new();
    let actions = stick_on_20_policy();
    let exact = policy_evaluation(&env.to_mdp(), &actions, 1.0, 1e-14, 1000);
    let policy = TabularPolicy::deterministic(&actions, 2);

    let mut rng = StdRng::seed_from_u64(0);
    let mut mc = McPrediction::new(env.num_states(), Visits::First, 1.0);
    let mut columns = Vec::new();
    let mut played = 0;
    for games in CHECKPOINTS {
        while played < games {
            mc.update(&Episode::generate(&mut env, &policy, &mut rng));
            played += 1;
        }
        println!("After {games} games:");
        for (name, states) in [("usable ace", 100..200), ("no usable ace", 0..100)] {
            let (rms, max) = differences(mc.values(), &exact, states.clone());
            let fewest = states.map(|s| mc.counts()[s]).min().unwrap_or(0);
            println!(
                "  {name:<14} RMS error {rms:.4}, largest {max:.4}, \
                 fewest visits to a state {fewest}"
            );
        }
        columns.push((format!("{games} games"), mc.values().to_vec()));
    }
    // Are the errors as large as chance makes them? Returns are −1, 0 or 1, so their
    // variance is E[G²] − V², and E[G²] ≤ 1.
    let normalized: f64 = (0..DECISION_STATES)
        .map(|s| {
            let variance = (1.0 - exact[s] * exact[s]).max(1e-12);
            (mc.values()[s] - exact[s]).powi(2) * mc.counts()[s] as f64 / variance
        })
        .sum::<f64>()
        / DECISION_STATES as f64;
    println!(
        "Mean of (error / standard error)² at the end: {normalized:.2} \
         (about 1 if they are sampling noise)"
    );
    columns.push(("exact".into(), exact));

    let mut figure = Figure::new(2, 3).panel_size(460, 400);
    for (usable_ace, row) in [(true, "usable ace"), (false, "no usable ace")] {
        for (name, values) in &columns {
            figure = figure.panel(value_surface(format!("{row}, {name}"), values, usable_ace));
        }
    }
    let path = output_path("sb05", "blackjack_values.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
