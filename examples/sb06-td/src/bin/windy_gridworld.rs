//! SARSA on the windy grid world (S&B Example 6.5), with king's moves (Exercise 6.9)
//! and random wind (Exercise 6.10).
//!
//! * **Left**: episodes finished against time steps used, averaged over runs. The slope
//!   is one over the episode length, so a line that gets steeper means a shorter route.
//! * **Right**: the optimal routes under a steady wind, from dynamic programming: 15
//!   steps with four moves, 7 with king's moves. The gray bars give the strength of the
//!   upward wind in each column. A ninth action that stays put does not shorten the route.
//!
//! The table also gives the best mean length that is possible while exploring with
//! ε = 0.1, about two steps more than the shortest route for four moves. SARSA stays
//! some steps above that, because α = 0.5 keeps its values moving. With random wind the
//! targets are noisy too and the gap is large. For the same reason the greedy policy at
//! the end of training goes in circles in some runs.
//!
//! Run: `cargo run --release -p sb06-td --bin windy_gridworld`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use skeg_lab_rl::windy_grid::{Moves, WindyGrid};
use skeg_lab_rl::{FiniteMdp, TabularConfig, rollout, sarsa, value_iteration};

const RUNS: u64 = 100;
const TIME_STEPS: usize = 8000;

/// Mean steps to the goal of the best policy that explores at rate `epsilon`: iterate
/// `V(s) = ε meanₐ Q(s, a) + (1 − ε) maxₐ Q(s, a)`. On-policy learning cannot do better.
fn best_while_exploring(mdp: &FiniteMdp, epsilon: f64, start: usize) -> f64 {
    let mut v = vec![0.0; mdp.num_states()];
    for _ in 0..2000 {
        for s in (0..v.len()).filter(|&s| !mdp.is_terminal(s)) {
            let actions = mdp.num_actions();
            let mean = (0..actions)
                .map(|a| mdp.q_value(&v, 1.0, s, a))
                .sum::<f64>()
                / actions as f64;
            v[s] = epsilon * mean + (1.0 - epsilon) * mdp.greedy(&v, 1.0, s).1;
        }
    }
    -v[start]
}

fn main() -> anyhow::Result<()> {
    let cfg = TabularConfig {
        episodes: 1500,
        alpha: 0.5,
        ..TabularConfig::default() // γ = 1, ε = 0.1, Q starts at 0
    };
    let worlds = [
        ("four moves", WindyGrid::new(Moves::Four)),
        ("king's moves", WindyGrid::new(Moves::King)),
        ("king's moves and stay", WindyGrid::new(Moves::KingAndStay)),
        (
            "king's moves, random wind",
            WindyGrid::new(Moves::King).with_random_wind(),
        ),
    ];

    let mut curves = LinePlot::new()
        .title(format!("SARSA, α = 0.5, ε = 0.1, mean of {RUNS} runs"))
        .x_label("Time steps")
        .y_label("Episodes finished")
        .x_range(0.0, TIME_STEPS as f64)
        .y_range(0.0, 340.0);
    let mut routes = LinePlot::new()
        .title("Optimal routes, steady wind")
        .x_label("Column")
        .y_label("Row, counted from the bottom")
        .x_range(-0.5, 9.5)
        .y_range(-0.5, 9.5);
    let (columns, wind): (Vec<f64>, Vec<f64>) = worlds[0]
        .1
        .wind()
        .iter()
        .enumerate()
        .map(|(c, &w)| (c as f64, w as f64))
        .unzip();
    routes = routes.series(
        Series::bars(&columns, &wind)
            .label("wind strength")
            .color(Colormap::Gray.color(0.85))
            .width(100),
    );

    println!("Steps per episode (SARSA: mean of {RUNS} runs)");
    println!(
        "                                    best with   SARSA, episodes   greedy policy after"
    );
    println!(
        "                            optimal   ε = 0.1   1001–1500         training (runs that arrive)"
    );
    for (name, mut world) in worlds {
        let optimal = value_iteration(&world.to_mdp(), 1.0, 1e-10, 10_000);

        let mut finished = vec![0.0; TIME_STEPS / 20 + 1];
        let (mut late, mut greedy, mut arrived) = (0.0, 0.0, 0.0);
        for seed in 0..RUNS {
            let mut rng = StdRng::seed_from_u64(seed);
            let t = sarsa(&mut world, &cfg, &mut rng);
            late += t.lengths[1000..].iter().sum::<usize>() as f64 / (500 * RUNS) as f64;
            let mut time = 0;
            for length in &t.lengths {
                time += length;
                for f in finished.iter_mut().skip(time.div_ceil(20)) {
                    *f += 1.0 / RUNS as f64;
                }
            }
            // A greedy policy that goes in circles is cut off after 200 steps.
            let mut test = world.clone();
            test.max_steps = 200;
            let (path, _) = rollout(&mut test, &t.q.greedy_policy(), &mut rng);
            if path.last() == Some(&world.goal()) {
                arrived += 1.0;
                greedy += (path.len() - 1) as f64;
            }
        }
        println!(
            "  {name:<26}{:>7.2}   {:>7.2}   {late:>9.2}         {:>7.2} ({arrived})",
            -optimal.values[world.start()],
            best_while_exploring(&world.to_mdp(), cfg.epsilon, world.start()),
            greedy / arrived
        );
        let time: Vec<f64> = (0..finished.len()).map(|i| (20 * i) as f64).collect();
        curves = curves.series(Series::line(&time, &finished).label(name));

        if name == "four moves" || name == "king's moves" {
            let mut rng = StdRng::seed_from_u64(0);
            let (path, _) = rollout(&mut world, &optimal.policy, &mut rng);
            let (x, y): (Vec<f64>, Vec<f64>) = path
                .iter()
                .map(|&s| {
                    let (row, col) = world.coords(s);
                    (col as f64, (world.rows() - 1 - row) as f64)
                })
                .unzip();
            let label = format!("{name}: {} steps", path.len() - 1);
            routes = routes.series(Series::line(&x, &y).label(label).width(3));
        }
    }
    routes = routes
        .series(Series::points(&[0.0], &[3.0]).label("start").width(7))
        .series(Series::points(&[7.0], &[3.0]).label("goal").width(7));

    let path = skeg_lab_examples::output_path("sb06", "windy_gridworld.png");
    Figure::new(1, 2)
        .panel_size(680, 500)
        .panel(curves)
        .panel(routes)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
