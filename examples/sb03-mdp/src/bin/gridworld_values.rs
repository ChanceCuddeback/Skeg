//! A grid world under the random policy and under the optimal one (Sutton & Barto,
//! 2nd ed., Examples 3.5 and 3.8, Figs. 3.2 and 3.5).
//!
//! A step off the 5 × 5 grid costs 1. From A (top row, second cell) every action pays
//! 10 and jumps to the bottom row; from B (top row, fourth cell) every action pays 5
//! and jumps two rows down. The discount is 0.9.
//!
//! What to look at:
//!
//! * Random policy: A is worth less than its reward of 10, because it drops the agent
//!   near the bottom edge, where random steps often leave the grid. B is worth more
//!   than 5, because it drops the agent in the middle.
//! * Optimal policy: go to A again and again. Each round takes 5 steps, so A is worth
//!   `10 / (1 − 0.9⁵) = 24.4`, and a cell `d` steps away from it `0.9ᵈ` times that.
//!   Two cells are exceptions: B, where every action jumps, and the top right
//!   corner, which takes the jump because walking around B is slower. In cells with
//!   several arrows, all of them are optimal.
//!
//! Both value functions agree with the book's figures to the printed decimal.
//!
//! Run: `cargo run --release -p sb03-mdp --bin gridworld_values`

use sb03_mdp::{GridPanel, save_grids};
use skeg_lab_rl::gridworld::ARROWS;
use skeg_lab_rl::mdp::{evaluate_policy_exact, greedy_actions, random_policy, value_iteration};
use skeg_lab_rl::mdps::special_grid;

const GAMMA: f64 = 0.9;

fn print_grid(title: &str, cells: &[String]) {
    println!("{title}");
    for row in cells.chunks(5) {
        println!("  {}", row.join(" "));
    }
}

fn main() -> anyhow::Result<()> {
    let mdp = special_grid();
    let format =
        |values: &[f64]| -> Vec<String> { values.iter().map(|v| format!("{v:>5.1}")).collect() };

    let random = evaluate_policy_exact(&mdp, &random_policy(&mdp), GAMMA)
        .expect("a discounted problem always has a solution");
    print_grid(
        "Random policy, V (solved as a linear system):",
        &format(&random),
    );

    let optimal = value_iteration(&mdp, GAMMA, 1e-12, 10_000);
    print_grid(
        &format!("V* ({} sweeps of value iteration):", optimal.iterations),
        &format(&optimal.values),
    );
    let best: Vec<Vec<usize>> = (0..mdp.num_states())
        .map(|s| greedy_actions(&mdp, &optimal.values, GAMMA, s, 1e-9))
        .collect();
    let arrows: Vec<String> = best
        .iter()
        .map(|a| format!("{:>5}", a.iter().map(|&a| ARROWS[a]).collect::<String>()))
        .collect();
    print_grid("All optimal actions:", &arrows);

    let path = skeg_lab_examples::output_path("sb03", "gridworld_values.png");
    save_grids(
        &path,
        &[
            GridPanel::values("V of the random policy (Fig. 3.2)", 5, &random),
            GridPanel::values("V* (Fig. 3.5)", 5, &optimal.values),
            GridPanel::arrows("All optimal actions (Fig. 3.5)", 5, best),
        ],
        3,
        75,
    )?;
    println!("Wrote {}", path.display());
    Ok(())
}
