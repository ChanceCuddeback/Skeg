//! The recycling robot, an MDP small enough to understand completely (Sutton &
//! Barto, 2nd ed., Example 3.3).
//!
//! With a low battery the robot can search (and risk a rescue that costs 3), wait
//! for cans, or go back to the charger. The program prints the transition table, then
//! solves the problem for many settings. The book leaves the numbers open; here
//! searching finds 2 cans per step, `α = 0.7` and `γ = 0.9`.
//!
//! What to look at:
//!
//! * Left: the value of each action with a low battery, against the probability `β`
//!   that the battery survives a search. The best action is the highest line. Waiting
//!   and recharging do not depend on `β` themselves; their lines bend upward where
//!   searching becomes the best choice, because the robot will search later on.
//! * Right: which action is best when the reward for waiting varies too. With a high
//!   battery the robot always searches, because here that finds more cans and carries
//!   no risk.
//!
//! The figure has no counterpart in the book.
//!
//! Run: `cargo run --release -p sb03-mdp --bin recycling_robot`

use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::mdp::{action_values, value_iteration};
use skeg_lab_rl::mdps::RecyclingRobot;

const GAMMA: f64 = 0.9;
const ROBOT: RecyclingRobot = RecyclingRobot {
    alpha: 0.7,
    beta: 0.5,
    r_search: 2.0,
    r_wait: 1.0,
    rescue: -3.0,
};
const STATES: [&str; 2] = ["high", "low"];
const ACTIONS: [&str; 3] = ["search", "wait", "recharge"];

/// Optimal action values `[state][action]` and the optimal action in each state.
fn solve(robot: &RecyclingRobot) -> ([[f64; 3]; 2], [usize; 2]) {
    let mdp = robot.to_mdp();
    let best = value_iteration(&mdp, GAMMA, 1e-12, 10_000);
    let q = action_values(&mdp, &best.values, GAMMA);
    (
        [0, 1].map(|s| [0, 1, 2].map(|a| q.get(s, a))),
        [best.policy[0], best.policy[1]],
    )
}

fn main() -> anyhow::Result<()> {
    println!(
        "Transitions for alpha = {}, beta = {}:",
        ROBOT.alpha, ROBOT.beta
    );
    println!("  state  action     next   prob  reward");
    let mdp = ROBOT.to_mdp();
    for (s, state) in STATES.iter().enumerate() {
        for a in mdp.legal_actions(s) {
            for o in mdp.outcomes(s, a) {
                println!(
                    "  {state:<6} {:<10} {:<6} {:.2}  {:>5.1}",
                    ACTIONS[a], STATES[o.next], o.prob, o.reward
                );
            }
        }
    }

    println!("\nOptimal policy (V* and best action) as the battery gets more reliable:");
    println!("  beta  V*(high)            V*(low)");
    for beta in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0] {
        let (q, best) = solve(&RecyclingRobot { beta, ..ROBOT });
        println!(
            "  {beta:.2}  {:>6.2} {:<10}  {:>6.2} {:<10}",
            q[0][best[0]], ACTIONS[best[0]], q[1][best[1]], ACTIONS[best[1]]
        );
    }

    // Left panel: action values with a low battery.
    let betas: Vec<f64> = (0..=200).map(|i| f64::from(i) / 200.0).collect();
    let solved: Vec<_> = betas
        .iter()
        .map(|&beta| solve(&RecyclingRobot { beta, ..ROBOT }))
        .collect();
    let mut left = LinePlot::new()
        .title("Low battery: value of each action (r_wait = 1)")
        .x_label("β: probability that a search does not empty the battery")
        .y_label("Q*(low, action)")
        .y_range(8.0, 24.0);
    for (a, name) in ACTIONS.iter().enumerate() {
        let q: Vec<f64> = solved.iter().map(|(q, _)| q[1][a]).collect();
        left = left.series(Series::line(&betas, &q).label(*name));
    }
    if let Some(i) = solved.windows(2).position(|w| w[0].1[1] != w[1].1[1]) {
        println!(
            "\nWith r_wait = 1 the best action with a low battery changes from {} to {} near beta = {:.2}",
            ACTIONS[solved[i].1[1]],
            ACTIONS[solved[i + 1].1[1]],
            betas[i + 1]
        );
    }

    // Right panel: the best action for a low battery over (β, r_wait).
    let mut regions = [const { (Vec::new(), Vec::new()) }; 3];
    let mut high_always_searches = true;
    for i in 0..=50 {
        for j in 0..=50 {
            let (beta, r_wait) = (f64::from(i) / 50.0, 1.98 * f64::from(j) / 50.0);
            let (_, best) = solve(&RecyclingRobot {
                beta,
                r_wait,
                ..ROBOT
            });
            high_always_searches &= best[0] == RecyclingRobot::SEARCH;
            regions[best[1]].0.push(beta);
            regions[best[1]].1.push(r_wait);
        }
    }
    println!("With a high battery, searching is best everywhere: {high_always_searches}");
    let mut right = LinePlot::new()
        .title("Low battery: best action")
        .x_label("β: probability that a search does not empty the battery")
        .y_label("r_wait: cans per step while waiting")
        .x_range(-0.02, 1.02)
        .y_range(-0.05, 2.6);
    for ((x, y), name) in regions.iter().zip(ACTIONS) {
        right = right.series(Series::points(x, y).width(4).label(name));
    }

    let path = skeg_lab_examples::output_path("sb03", "recycling_robot.png");
    Figure::new(1, 2).panel(left).panel(right).save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
