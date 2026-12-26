//! Semi-gradient SARSA on the mountain car (S&B Example 10.1, Figs. 10.1 and 10.2).
//!
//! * `mountain_car_cost_to_go.png` (Fig. 10.1): the cost-to-go `−maxₐ q̂(s, a)`, the
//!   number of steps the agent expects to need, at five moments of one run. In the first
//!   episode it only grows where the car has been, along the spiral of its swings in
//!   the valley. The car leaves those states because they have become the worst ones
//!   it knows; that is the exploration, since `ε = 0`. In the end the surface has the ridge
//!   that separates "enough speed to reach the goal" from "swing back first". The last
//!   panel is the path of the car after training: left, right, left as far as the wall,
//!   and out.
//! * `mountain_car_learning.png` (Fig. 10.2): steps per episode for three step sizes. The
//!   largest learns fastest, and the smallest has not caught up after 500 episodes.
//!
//! Run: `cargo run --release -p sb10-control --bin mountain_car`

use rand::{SeedableRng, rngs::StdRng};
use sb10_control::{learning_curve, mean, new_values, settings};
use skeg_lab_core::grid::linspace;
use skeg_lab_plot::{Colormap, Figure, LinePlot, Plot3d, Series, Series3d};
use skeg_lab_rl::control::{LinearQ, semi_gradient_sarsa};
use skeg_lab_rl::env::Environment;
use skeg_lab_rl::features::TileCoding;
use skeg_lab_rl::mountain_car::MountainCar;

const RUNS: u64 = 50;
const EPISODES: usize = 500;
/// Step size of the run whose surfaces are drawn, times the number of tilings.
const SURFACE_ALPHA: f64 = 0.3;
/// The first surface shows the values in the middle of episode 1.
const FIRST_STEPS: usize = 428;

/// The cost-to-go as a wire frame, colored by velocity.
fn surface(title: String, q: &LinearQ<TileCoding>) -> Plot3d {
    const LINES: usize = 41;
    let (x_lo, x_hi) = MountainCar::POSITION;
    let (v_lo, v_hi) = MountainCar::VELOCITY;
    let xs = linspace(x_lo, x_hi, LINES);
    let vs = linspace(v_lo, v_hi, LINES);
    let cost = |x: f64, v: f64| -q.max(&[x, v]);
    let mut plot = Plot3d::new()
        .title(title)
        .axis_labels("position", "velocity", "cost")
        .view(0.7, 0.55);
    for (k, &v) in vs.iter().enumerate() {
        let z: Vec<f64> = xs.iter().map(|&x| cost(x, v)).collect();
        let color = Colormap::Viridis.color(0.9 * k as f64 / LINES as f64);
        plot = plot.series(Series3d::line(&xs, &[v; LINES], &z).color(color));
    }
    for &x in xs.iter().step_by(2) {
        let z: Vec<f64> = vs.iter().map(|&v| cost(x, v)).collect();
        let gray = Colormap::Gray.color(0.65);
        plot = plot.series(Series3d::line(&[x; LINES], &vs, &z).color(gray));
    }
    plot
}

/// Positions and velocities of one greedy episode from rest at the bottom.
fn drive(q: &LinearQ<TileCoding>) -> (Vec<f64>, Vec<f64>) {
    let mut rng = StdRng::seed_from_u64(0);
    let mut env = MountainCar::new(1000);
    let mut obs = env.reset_to(-0.5, 0.0);
    let (mut x, mut v) = (vec![obs[0]], vec![obs[1]]);
    loop {
        let step = env.step(q.epsilon_greedy(&obs, 0.0, &mut rng));
        x.push(step.observation[0]);
        v.push(step.observation[1]);
        if step.done() {
            return (x, v);
        }
        obs = step.observation;
    }
}

fn surfaces() -> anyhow::Result<()> {
    let cfg = settings(1, SURFACE_ALPHA);
    let mut fig = Figure::new(2, 3).panel_size(480, 420);

    // The same seed gives the same first episode; the time limit stops it half-way.
    let mut early = new_values();
    let mut rng = StdRng::seed_from_u64(0);
    let mut short = MountainCar::new(FIRST_STEPS);
    let cut = semi_gradient_sarsa(&mut short, &mut early, &cfg, &mut rng);
    anyhow::ensure!(cut.truncated, "episode 1 is too short to look inside");
    fig = fig.panel(surface(format!("Episode 1, step {FIRST_STEPS}"), &early));

    let mut env = MountainCar::default();
    let mut q = new_values();
    let mut rng = StdRng::seed_from_u64(0);
    println!("One run, α = {SURFACE_ALPHA}/8, ε = 0:");
    for episode in 1..=9000 {
        let summary = semi_gradient_sarsa(&mut env, &mut q, &cfg, &mut rng);
        if [1, 12, 104, 1000, 9000].contains(&episode) {
            println!(
                "  episode {episode:>4}: {:>4} steps, cost-to-go from the bottom {:.0}",
                summary.length,
                -q.max(&[-0.5, 0.0])
            );
            if episode > 1 {
                fig = fig.panel(surface(format!("Episode {episode}"), &q));
            }
        }
    }
    let (x, v) = drive(&q);
    println!(
        "  after training, from rest at x = -0.5: {} steps",
        x.len() - 1
    );
    fig = fig.panel(
        LinePlot::new()
            .title("Path after episode 9000")
            .x_label("position")
            .y_label("velocity")
            .x_range(-1.2, 0.5)
            .y_range(-0.07, 0.07)
            .series(Series::line(&x, &v)),
    );
    let path = skeg_lab_examples::output_path("sb10", "mountain_car_cost_to_go.png");
    fig.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

fn main() -> anyhow::Result<()> {
    surfaces()?;
    let x: Vec<f64> = (1..=EPISODES).map(|e| e as f64).collect();
    let mut plot = LinePlot::new()
        .title("Mountain car, semi-gradient SARSA")
        .x_label("episode")
        .y_label("steps per episode")
        .log_y(true)
        .y_range(100.0, 1000.0);
    println!("\nSteps per episode, mean of {RUNS} runs:");
    for alpha in [0.1, 0.2, 0.5] {
        let steps = learning_curve(1, alpha, EPISODES, RUNS);
        println!(
            "  α = {alpha}/8: {:.0} in episode 1, {:.0} over episodes 41–50, {:.0} over the last 50",
            steps[0],
            mean(&steps[40..50]),
            mean(&steps[EPISODES - 50..])
        );
        plot = plot.series(Series::line(&x, &steps).label(format!("α = {alpha}/8")));
    }
    let path = skeg_lab_examples::output_path("sb10", "mountain_car_learning.png");
    Figure::new(1, 1)
        .panel_size(760, 520)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
