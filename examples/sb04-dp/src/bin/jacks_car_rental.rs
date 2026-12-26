//! Jack's car rental solved by policy iteration (Sutton & Barto, 2nd ed.,
//! Example 4.2, Fig. 4.2, and Exercise 4.7).
//!
//! Two locations rent out cars at $10 each. Demand is random, so Jack moves up to
//! five cars overnight, at $2 each, to have them where they will be needed. On
//! average as many cars come back to the first location as are wanted there; at the
//! second, four are wanted per day but only two come back.
//!
//! The first figure shows every policy of policy iteration, starting from "never
//! move". A cell gives the number of cars moved from the first to the second location
//! (negative: the other way) for the stock at the end of the day. The second does
//! the same for Exercise 4.7: one car per night goes from the first to the second
//! location for free, and keeping more than 10 cars at a location costs $4 per
//! night. The third shows both optimal value functions.
//!
//! What to look at:
//!
//! * Four improvements suffice for 441 states and up to 11 actions. The first one
//!   overreacts: it is greedy for the values of "never move", so it corrects an
//!   imbalance as if there were no other night to do it. The second is already
//!   close to the optimal policy.
//! * In the original problem the optimal move changes smoothly with the stock. The
//!   parking cost breaks this up: Jack moves more cars when that brings a location
//!   down to 10, and fewer when it would push the other one above 10. The free shuttle
//!   makes moving one car the usual choice when the first location has many.
//!
//! Requests and returns are not cut off: the model puts the whole tail of each Poisson
//! distribution on "all cars rented" and "location full". As a check, value iteration
//! must reach the same values.
//!
//! Run: `cargo run --release -p sb04-dp --bin jacks_car_rental`

use sb04_dp::{CellMark, GridPanel, pale, save_grids};
use skeg_lab_examples::{output_path, timed};
use skeg_lab_plot::{Colormap, Figure, PALETTE, Plot3d, Series3d};
use skeg_lab_rl::mdp::{PolicyStep, policy_iteration_steps, value_iteration};
use skeg_lab_rl::mdps::JackCarRental;

const GAMMA: f64 = 0.9;

/// Solve `jack` from the never-move policy and compare with value iteration.
fn solve(name: &str, jack: &JackCarRental) -> Vec<PolicyStep> {
    println!("{name}");
    let mdp = timed("  building the model", || jack.to_mdp());
    let steps = timed("  policy iteration", || {
        policy_iteration_steps(&mdp, &jack.never_move(), GAMMA, 1e-9, 100)
    });
    let check = timed("  value iteration", || {
        value_iteration(&mdp, GAMMA, 1e-9, 10_000)
    });
    for (k, pair) in steps.windows(2).enumerate() {
        let changed = pair[0]
            .policy
            .iter()
            .zip(&pair[1].policy)
            .filter(|(a, b)| a != b)
            .count();
        println!("  π{k} → π{}: {changed} states change", k + 1);
    }
    let best = &steps[steps.len() - 1];
    let gap = best
        .values
        .iter()
        .zip(&check.values)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let (lo, hi) = range(&best.values);
    println!("  V* from {lo:.1} (no cars) to {hi:.1} (both full)");
    println!(
        "  value iteration: {} sweeps, largest difference in V {gap:.1e}, same policy: {}",
        check.iterations,
        best.policy == check.policy
    );
    steps
}

fn range(values: &[f64]) -> (f64, f64) {
    values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        })
}

fn policy_panel(jack: &JackCarRental, title: String, policy: &[usize]) -> GridPanel {
    GridPanel {
        title,
        cols: jack.max_cars + 1,
        cells: policy
            .iter()
            .map(|&a| {
                let t = a as f64 / (2 * jack.max_move) as f64;
                (
                    CellMark::Text(jack.net_move(a).to_string()),
                    pale(&Colormap::RdBu, t),
                )
            })
            .collect(),
        axes: Some((
            "cars at the second location".into(),
            "cars at the first location".into(),
        )),
    }
}

/// The value function as a wire mesh over the two stocks.
fn value_mesh(jack: &JackCarRental, title: &str, values: &[f64]) -> Plot3d {
    let n = jack.max_cars + 1;
    let cars: Vec<f64> = (0..n).map(|c| c as f64).collect();
    let mut plot = Plot3d::new()
        .title(title)
        .axis_labels("cars at 2nd", "cars at 1st", "V*")
        .range(2, 400.0, 640.0)
        .view(-0.7, 0.35);
    for i in 0..n {
        let fixed = vec![i as f64; n];
        let row: Vec<f64> = (0..n).map(|j| values[jack.state(i, j)]).collect();
        let col: Vec<f64> = (0..n).map(|j| values[jack.state(j, i)]).collect();
        plot = plot
            .series(Series3d::line(&cars, &fixed, &row).color(PALETTE[0]))
            .series(Series3d::line(&fixed, &cars, &col).color(PALETTE[0]));
    }
    plot
}

fn main() -> anyhow::Result<()> {
    let original = JackCarRental::default();
    let variant = JackCarRental::exercise_4_7();
    let mut meshes = Vec::new();
    for (name, file, jack) in [
        ("Example 4.2", "jacks_car_rental.png", &original),
        (
            "Exercise 4.7 (free shuttle, parking cost)",
            "jacks_car_rental_exercise_4_7.png",
            &variant,
        ),
    ] {
        let steps = solve(name, jack);
        let last = steps.len() - 1;
        let panels: Vec<GridPanel> = steps
            .iter()
            .enumerate()
            .map(|(k, step)| {
                let optimal = if k == last { " (optimal)" } else { "" };
                policy_panel(jack, format!("π{k}{optimal}"), &step.policy)
            })
            .collect();
        let path = output_path("sb04", file);
        save_grids(&path, &panels, 3, 21)?;
        println!("  Wrote {}", path.display());
        meshes.push(value_mesh(jack, name, &steps[last].values));
    }

    let path = output_path("sb04", "jacks_car_rental_values.png");
    let mut figure = Figure::new(1, 2).panel_size(560, 460);
    for mesh in meshes {
        figure = figure.panel(mesh);
    }
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
