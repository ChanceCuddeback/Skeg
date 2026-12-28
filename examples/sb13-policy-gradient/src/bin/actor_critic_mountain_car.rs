//! Actor–critic with tile coding on the mountain car (S&B §13.5; the task is Example 10.1).
//! The book solves this task with action values only; this is the policy-gradient answer.
//!
//! Actor and critic share the features: 8 tilings of 8 × 8 tiles over position and
//! velocity. The softmax actor has one set of weights per action. Nothing adds
//! exploration: the policy starts uniformly random, and the critic starts at 0, which
//! is far too high when every step costs −1. Each action is thus a disappointment at first,
//! and the policy moves away from whatever it just tried.
//!
//! * **Left**: steps per episode. Both learners end a little below the dashed line, a rule
//!   that pushes in the direction of motion. Traces speed up the first episodes but do not
//!   change where learning ends, each method with step sizes picked by hand from a few. They
//!   were needed on the short corridor, where the critic was blind, but these features tell
//!   the states apart.
//! * **Middle**: the learned policy, as the mean throttle from full reverse (blue) to full
//!   forward (red). It is much like the rule: push the way the car already moves.
//!   In white areas the actions are equally likely, mostly because the car never went there.
//! * **Right**: the critic's estimate of the steps to go, for the states that were visited
//!   (elsewhere it is still 0). It is largest at low speed and for a climb that
//!   will not make it to the top. The rim of the visited area is a fast spiral to the goal.
//!
//! Run: `cargo run --release -p sb13-policy-gradient --bin actor_critic_mountain_car`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_core::{Mat, linalg::max_abs};
use skeg_lab_plot::{Colormap, Figure, ImagePlot, LinePlot, PALETTE, Series};
use skeg_lab_rl::Environment;
use skeg_lab_rl::actor_critic::{ActorCritic, ActorCriticConfig, LinearSoftmax};
use skeg_lab_rl::features::TileCoding;
use skeg_lab_rl::mountain_car::MountainCar;

const RUNS: u64 = 20;
const EPISODES: usize = 500;
const MAX_STEPS: usize = 5000;
const TILINGS: usize = 8;

type Learner = ActorCritic<LinearSoftmax<TileCoding>, TileCoding>;

/// Train one learner. The step sizes are given per tiling.
fn train(alpha_w: f64, alpha_theta: f64, lambda: f64, seed: u64) -> (Vec<f64>, Learner) {
    let tiles = TileCoding::new(&MountainCar::bounds(), &[8, 8], TILINGS);
    let config = ActorCriticConfig {
        alpha_w: alpha_w / TILINGS as f64,
        alpha_theta: alpha_theta / TILINGS as f64,
        lambda_w: lambda,
        lambda_theta: lambda,
        gamma: 1.0,
    };
    let mut learner = ActorCritic::new(LinearSoftmax::new(tiles.clone(), 3), tiles, config);
    let mut env = MountainCar::new(MAX_STEPS);
    let mut rng = StdRng::seed_from_u64(seed);
    let steps = (0..EPISODES)
        .map(|_| learner.episode(&mut env, &mut rng).steps as f64)
        .collect();
    (steps, learner)
}

/// Mean episode length of the rule "full throttle in the direction of motion".
fn energy_pumping() -> f64 {
    let mut env = MountainCar::new(MAX_STEPS);
    let mut rng = StdRng::seed_from_u64(0);
    let episodes = 1000;
    let mut total = 0;
    for _ in 0..episodes {
        let mut velocity = env.reset(&mut rng)[1];
        loop {
            total += 1;
            let step = env.step(if velocity < 0.0 { 0 } else { 2 });
            if step.done() {
                break;
            }
            velocity = step.observation[1];
        }
    }
    f64::from(total) / f64::from(episodes)
}

/// Sample `f(position, velocity)` on a grid, with the velocity pointing up.
fn field(f: impl Fn(&[f64]) -> f64) -> Mat {
    let n = 80;
    let [(x_lo, x_hi), (v_lo, v_hi)] = MountainCar::bounds();
    let at = |lo: f64, hi: f64, i: usize| lo + (hi - lo) * (i as f64 + 0.5) / n as f64;
    Mat::from_fn(n, n, |i, j| f(&[at(x_lo, x_hi, j), at(v_hi, v_lo, i)]))
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn main() -> anyhow::Result<()> {
    let rule = energy_pumping();
    println!("Pushing in the direction of motion: {rule:.0} steps");
    println!("Actor–critic, mean of {RUNS} runs of {EPISODES} episodes:\n");
    println!("                      episodes 1–10    91–100   last 100   worst run, last 100");

    let mut curves = LinePlot::new()
        .title(format!("Mountain car ({RUNS} runs)"))
        .x_label("Episode")
        .y_label("Steps per episode")
        .log_y(true)
        .y_range(80.0, 2000.0);
    let episodes: Vec<f64> = (1..=EPISODES).map(|k| k as f64).collect();
    let mut shown = None;
    for (i, (name, alpha_w, alpha_theta, lambda)) in [
        ("one-step (λ = 0)", 0.2, 0.2, 0.0),
        ("traces, λ = 0.9", 0.1, 0.02, 0.9),
    ]
    .into_iter()
    .enumerate()
    {
        let runs: Vec<(Vec<f64>, Learner)> = (0..RUNS)
            .map(|seed| train(alpha_w, alpha_theta, lambda, seed))
            .collect();
        let average: Vec<f64> = (0..EPISODES)
            .map(|k| runs.iter().map(|(steps, _)| steps[k]).sum::<f64>() / RUNS as f64)
            .collect();
        let worst = runs
            .iter()
            .map(|(steps, _)| mean(&steps[EPISODES - 100..]))
            .fold(0.0, f64::max);
        println!(
            "{name:<20} {:>12.0} {:>10.0} {:>10.0} {worst:>12.0}",
            mean(&average[..10]),
            mean(&average[90..100]),
            mean(&average[EPISODES - 100..]),
        );
        curves = curves.series(
            Series::line(&episodes, &average)
                .color(PALETTE[i])
                .label(name),
        );
        shown = runs.into_iter().next().map(|(_, learner)| learner);
    }
    curves = curves.series(
        Series::line(&[1.0, EPISODES as f64], &[rule, rule])
            .dashed()
            .color(PALETTE[2])
            .label("push along the velocity"),
    );

    let learner = shown.expect("there was a last run");
    let throttle = field(|s| {
        let p = learner.policy.probs(s);
        p[2] - p[0]
    });
    let to_go = field(|s| -learner.value(s));
    let most = max_abs(to_go.as_ref());
    let path = skeg_lab_examples::output_path("sb13", "actor_critic_mountain_car.png");
    Figure::new(1, 3)
        .panel_size(480, 420)
        .panel(curves)
        .panel(
            ImagePlot::new(throttle)
                .title("Mean throttle (position →, velocity ↑)")
                .colormap(Colormap::RdBu)
                .range(-1.0, 1.0),
        )
        .panel(
            ImagePlot::new(to_go)
                .title(format!("Steps to go, 0 to {most:.0}"))
                .range(0.0, most)
                .colormap(Colormap::Viridis),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
