//! Where should expected updates go (§8.6, Fig. 8.8)?
//!
//! Random undiscounted tasks: two actions, `b` equally likely successors per pair, and
//! a 0.1 chance to end on every step. One planner updates all pairs in turn. The other
//! simulates episodes from the start state with its ε-greedy policy and updates what it
//! meets. The figure shows the exact value of the greedy policy at the start state.
//!
//! On-policy updates win early, since they go only to states that matter from here. The
//! lead lasts longer the smaller `b` is and the larger the state space. Then uniform
//! updates pass, because the on-policy planner keeps repeating updates that change
//! nothing and rarely tests alternatives. The crossing point is printed; for
//! `b = 1` it comes after about one uniform sweep of 1000 states and three of 10 000.
//! The book used 200 tasks per curve; this
//! uses fewer (printed) to stay within its time budget, so the curves are rougher.
//!
//! Rewards are standard normal per successor, and the final transition pays 0. Tasks are
//! shared by the two planners.
//!
//! Run: `cargo run --release -p sb08-planning --bin trajectory_sampling`

use rand::{SeedableRng, rngs::StdRng};
use sb08_planning::{mean, standard_error};
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use skeg_lab_rl::planning::{UpdateOrder, expected_updates, random_mdp};
use skeg_lab_rl::{policy_evaluation, value_iteration};

const ORDERS: [(&str, UpdateOrder); 2] = [
    ("on-policy", UpdateOrder::OnPolicy { epsilon: 0.1 }),
    ("uniform", UpdateOrder::Uniform),
];
const START: usize = 0;
/// Points per curve.
const POINTS: usize = 25;
/// Evaluation error is at most about ten times this: each step ends with chance 0.1.
const TOL: f64 = 1e-3;

struct Panel {
    states: usize,
    branching: &'static [usize],
    updates: usize,
    tasks: u64,
}

/// For each order, each checkpoint and each task: the value of the greedy policy at the
/// start. Also the mean optimal value.
fn experiment(p: &Panel, b: usize, checkpoints: &[usize]) -> ([Vec<Vec<f64>>; 2], f64) {
    let mut out = [(); 2].map(|()| vec![Vec::new(); checkpoints.len()]);
    let mut optimal = 0.0;
    for seed in 0..p.tasks {
        let mut rng = StdRng::seed_from_u64(seed);
        let mdp = random_mdp(p.states, 2, b, 0.1, &mut rng);
        optimal += value_iteration(&mdp, 1.0, TOL, 1000).values[START] / p.tasks as f64;
        for (values, (_, order)) in out.iter_mut().zip(ORDERS) {
            let mut i = 0;
            expected_updates(&mdp, START, order, p.updates, &mut rng, |k, q| {
                if checkpoints.get(i) == Some(&k) {
                    let v = policy_evaluation(&mdp, &q.greedy_policy(), 1.0, TOL, 1000);
                    values[i].push(v[START]);
                    i += 1;
                }
            });
        }
    }
    (out, optimal)
}

fn main() -> anyhow::Result<()> {
    let panels = [
        Panel {
            states: 1000,
            branching: &[1, 3, 10],
            updates: 20_000,
            tasks: 100,
        },
        Panel {
            states: 10_000,
            branching: &[1],
            updates: 200_000,
            tasks: 30,
        },
    ];
    let mut figure = Figure::new(1, 2).panel_size(620, 460);
    for p in &panels {
        // Evenly spaced, with a few more where the curves rise.
        let checkpoints: Vec<usize> = [p.updates / 200, p.updates / 100, p.updates / 50]
            .into_iter()
            .chain((1..=POINTS).map(|i| i * p.updates / POINTS))
            .collect();
        let x: Vec<f64> = checkpoints.iter().map(|&k| k as f64 / 1000.0).collect();
        let mut plot = LinePlot::new()
            .title(format!(
                "{} states (solid: on-policy, dashed: uniform)",
                p.states
            ))
            .x_label(format!(
                "Expected updates (thousands), mean of {} tasks",
                p.tasks
            ))
            .y_label("Value of the greedy policy at the start")
            .x_range(0.0, p.updates as f64 / 1000.0);
        println!("{} states, mean of {} tasks", p.states, p.tasks);
        println!("   b   planner     value after 4 %/20 %/100 % of the updates   optimal");
        let shown = [3, POINTS / 5 + 2, POINTS + 2];
        let mut top: f64 = 0.0;
        for (i, &b) in p.branching.iter().enumerate() {
            let (curves, optimal) = experiment(p, b, &checkpoints);
            let color = Colormap::Viridis.color(0.4 * i as f64);
            let means = curves
                .each_ref()
                .map(|c| -> Vec<f64> { c.iter().map(|v| mean(v)).collect() });
            for (((name, order), tasks), y) in ORDERS.iter().zip(&curves).zip(&means) {
                let cells: Vec<String> = shown
                    .iter()
                    .map(|&j| format!("{:.2} ± {:.2}", y[j], standard_error(&tasks[j])))
                    .collect();
                println!(
                    "  {b:>2}   {name:<9}   {}   {optimal:>10.2}",
                    cells.join("   ")
                );
                top = y.iter().copied().fold(top, f64::max);
                let series = Series::line(&x, y).color(color);
                let series = match order {
                    UpdateOrder::OnPolicy { .. } => series.label(format!("b = {b}")),
                    UpdateOrder::Uniform => series.dashed(),
                };
                plot = plot.series(series);
            }
            let [on_policy, uniform] = &means;
            if let Some(j) = (0..x.len()).find(|&j| uniform[j] > on_policy[j]) {
                let sweeps = checkpoints[j] as f64 / (2 * p.states) as f64;
                println!(
                    "       uniform ahead from {} updates on ({sweeps:.1} sweeps)",
                    checkpoints[j]
                );
            }
        }
        figure = figure.panel(plot.y_range(0.0, 1.3 * top));
    }
    let path = output_path("sb08", "trajectory_sampling.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
