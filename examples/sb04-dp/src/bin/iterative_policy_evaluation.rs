//! Iterative policy evaluation on a small grid world (Sutton & Barto, 2nd ed.,
//! Example 4.1, Fig. 4.1).
//!
//! On a 4 × 4 grid every step costs 1 until the agent reaches the top left or bottom
//! right corner. The program evaluates the random policy with two-array sweeps from
//! `V = 0`, and after some of the sweeps shows the values and the policy that is
//! greedy for them.
//!
//! What to look at:
//!
//! * After `k` sweeps, `V(s)` is minus the expected number of steps the agent takes
//!   within its next `k`. The knowledge of the corners spreads by one cell per sweep.
//! * The greedy policy is optimal from the third sweep on, long before the values have
//!   converged. This is why value iteration and modified policy iteration may
//!   stop evaluating early.
//! * The second figure compares two-array sweeps with in-place ones, which need
//!   about 40 % fewer here.
//!
//! The figure agrees with the book except for one rounding: after two sweeps the cells
//! next to the corners are at exactly −1.75, printed as −1.8 here and −1.7 in the book.
//!
//! Run: `cargo run --release -p sb04-dp --bin iterative_policy_evaluation`

use sb04_dp::{CellMark, GridPanel, pale, save_grids};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use skeg_lab_rl::gridworld::ARROWS;
use skeg_lab_rl::mdp::{
    Sweep, evaluate_policy_exact, greedy_actions, policy_evaluation_sweep, random_policy,
    value_iteration,
};
use skeg_lab_rl::mdps::small_grid;

/// Sweeps shown in the figure; the book shows the same, and the limit.
const SHOWN: [usize; 5] = [0, 1, 2, 3, 10];
const SWEEPS: usize = 400;

fn main() -> anyhow::Result<()> {
    let mdp = small_grid();
    let policy = random_policy(&mdp);
    let exact = evaluate_policy_exact(&mdp, &policy, 1.0)
        .expect("the random walk reaches a corner from everywhere");
    let greedy = |values: &[f64]| -> Vec<Vec<usize>> {
        (0..mdp.num_states())
            .map(|s| greedy_actions(&mdp, values, 1.0, s, 1e-9))
            .collect()
    };
    let optimal = greedy(&value_iteration(&mdp, 1.0, 1e-12, 100).values);

    // Sweep, keeping the value function each time.
    let run = |sweep| -> Vec<Vec<f64>> {
        let mut values = vec![0.0; mdp.num_states()];
        let mut history = vec![values.clone()];
        for _ in 0..SWEEPS {
            policy_evaluation_sweep(&mdp, &policy, 1.0, &mut values, sweep);
            history.push(values.clone());
        }
        history
    };
    let two_array = run(Sweep::TwoArray);
    let in_place = run(Sweep::InPlace);

    let mut panels = Vec::new();
    let mut show = |name: &str, values: &[f64]| {
        let actions = greedy(values);
        println!("{name}");
        for (v, a) in values.chunks(4).zip(actions.chunks(4)) {
            let v: Vec<String> = v.iter().map(|v| format!("{v:>5.1}")).collect();
            let a: Vec<String> = a
                .iter()
                .map(|a| format!("{:<4}", a.iter().map(|&a| ARROWS[a]).collect::<String>()))
                .collect();
            println!("  {}    {}", v.join(" "), a.join(" "));
        }
        panels.push(GridPanel {
            title: name.into(),
            cols: 4,
            cells: values
                .iter()
                .map(|v| {
                    let color = pale(&Colormap::Viridis, 1.0 + v / 22.0);
                    (CellMark::Text(format!("{v:.1}")), color)
                })
                .collect(),
            axes: None,
        });
        panels.push(GridPanel {
            title: "greedy policy".into(),
            cols: 4,
            cells: actions
                .into_iter()
                .map(|a| (CellMark::Arrows(a), pale(&Colormap::Gray, 1.0)))
                .collect(),
            axes: None,
        });
    };
    for k in SHOWN {
        show(&format!("k = {k}"), &two_array[k]);
    }
    show("k = ∞ (exact)", &exact);

    // Optimal means that every greedy action is among the optimal ones.
    let is_optimal = |values: &[f64]| {
        greedy(values)
            .iter()
            .zip(&optimal)
            .all(|(g, best)| g.iter().all(|a| best.contains(a)))
    };
    let first_optimal = (0..=SWEEPS)
        .rev()
        .take_while(|&k| is_optimal(&two_array[k]))
        .last();
    if let Some(k) = first_optimal {
        println!("The greedy policy is optimal from sweep {k} on.");
    }
    let error = |history: &[Vec<f64>]| -> Vec<f64> {
        history
            .iter()
            .map(|v| {
                v.iter()
                    .zip(&exact)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
            })
            .collect()
    };
    let (e_two, e_one) = (error(&two_array), error(&in_place));
    let within = |e: &[f64]| e.iter().position(|&e| e < 1e-3);
    if let (Some(two), Some(one)) = (within(&e_two), within(&e_one)) {
        println!("Sweeps until every value is within 0.001: two arrays {two}, in place {one}");
    }

    let path = skeg_lab_examples::output_path("sb04", "iterative_policy_evaluation.png");
    save_grids(&path, &panels, 4, 65)?;
    println!("Wrote {}", path.display());

    let shown = 251;
    let path = skeg_lab_examples::output_path("sb04", "policy_evaluation_convergence.png");
    Figure::new(1, 1)
        .panel_size(720, 440)
        .panel(
            LinePlot::new()
                .title("Evaluating the random policy on the 4 × 4 grid")
                .x_label("Sweeps")
                .y_label("Largest error of V")
                .log_y(true)
                .series(Series::indexed(&e_two[..shown]).label("two arrays"))
                .series(Series::indexed(&e_one[..shown]).label("in place")),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
