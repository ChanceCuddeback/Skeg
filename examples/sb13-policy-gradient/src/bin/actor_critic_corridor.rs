//! What a bootstrapping critic does when it cannot tell the states apart: actor–critic
//! methods (S&B §13.5) on the short corridor (Example 13.1), next to REINFORCE
//! with baseline (Fig. 13.2). The combination is ours, not a figure of the book.
//!
//! The three cells of the corridor look alike, so the critic is a single number `w` and
//! the policy a single probability `p` of moving right. The best is `p = 2 − √2`, for a
//! return of −11.66.
//!
//! One-step actor–critic fails here, and not by bad luck. Every state has the value `w`, so
//! the TD error is `−1 + w − w = −1` for every step except the last: the critic never says
//! that one step was better than another. At the goal there is no next state, so
//! `δ = −1 − w`, which is large and positive since `w ≈ −(episode length)`. Only the step
//! into the goal is ever praised, and that step is always *right*. The constant −1 cancels
//! on average (the mean score is zero), so the policy drifts to always moving right, which
//! never reaches the goal because the middle cell is reversed. REINFORCE has the same useless
//! critic, but only as a baseline; its returns do tell the steps apart.
//!
//! The actor's eligibility trace passes the praise back to earlier steps. The expected actor
//! step has an exact form for every `λ` ([`drift`]). The **right** panel shows the policy where it
//! is zero, next to what the learner finds. Every `λ < 1` settles at a policy that moves right
//! too often; only `λ = 1` follows the true gradient. The **left** panel shows the policy during
//! learning. With `λ = 1` and these step sizes some runs are lost: in a long episode the trace
//! grows until one update pushes the policy to an extreme, where it hardly moves any more.
//!
//! Run: `cargo run --release -p sb13-policy-gradient --bin actor_critic_corridor`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_core::{Mat, linalg};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::actor_critic::{ActorCritic, ActorCriticConfig, LinearSoftmax};
use skeg_lab_rl::corridor::RIGHT;
use skeg_lab_rl::features::Polynomial;
use skeg_lab_rl::{ReinforceConfig, ShortCorridor, SoftmaxPolicy, reinforce};

const RUNS: u64 = 50;
const EPISODES: usize = 1000;
/// Episodes between two points of a learning curve.
const EVERY: usize = 20;
/// Step sizes of REINFORCE with baseline in Fig. 13.2, used for every method here.
const ALPHA_THETA: f64 = 1.0 / 512.0;
const ALPHA_W: f64 = 1.0 / 64.0;
/// Like the book, start almost always moving left.
const P_START: f64 = 0.05;

/// Preferences for which the probability of moving right is `p`.
fn theta_for(p: f64) -> Vec<f64> {
    let mut theta = vec![0.0; 2];
    theta[RIGHT] = (p / (1.0 - p)).ln();
    theta
}

/// The only feature there is: the constant 1.
fn constant() -> Polynomial {
    Polynomial::new(&[(0.0, 1.0)], 0)
}

/// Runs that ended at an almost deterministic policy, which hardly ever finishes.
fn lost(runs: &[Vec<f64>]) -> usize {
    let nearly_deterministic = |p: &f64| !(0.05..0.95).contains(p);
    runs.iter()
        .filter(|run| run.last().is_some_and(nearly_deterministic))
        .count()
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(f64::total_cmp);
    let half = x.len() / 2;
    0.5 * (x[half] + x[(x.len() - 1) / 2])
}

/// Actor–critic with trace decay `lambda` for the actor: `P(right)` after every
/// [`EVERY`] episodes. The critic has no trace: it would not help a single number.
fn actor_critic(
    lambda: f64,
    (alpha_theta, alpha_w): (f64, f64),
    p_start: f64,
    episodes: usize,
    seed: u64,
) -> Vec<f64> {
    let mut policy = LinearSoftmax::new(constant(), 2);
    policy.theta = theta_for(p_start);
    let config = ActorCriticConfig {
        alpha_w,
        alpha_theta,
        lambda_w: 0.0,
        lambda_theta: lambda,
        gamma: 1.0,
    };
    let mut learner = ActorCritic::new(policy, constant(), config);
    let mut env = ShortCorridor::default();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut p = vec![p_start];
    for _ in 0..episodes / EVERY {
        for _ in 0..EVERY {
            learner.episode(&mut env, &mut rng);
        }
        p.push(learner.policy.probs(&[1.0])[RIGHT]);
    }
    p
}

/// The same for REINFORCE. It returns only its final policy, so every point is a new
/// run of a different length; with the same seed they are parts of one long run.
fn reinforce_with_baseline(seed: u64) -> Vec<f64> {
    (0..=EPISODES / EVERY)
        .map(|k| {
            let one_hot = |_: &[f64], a: usize, out: &mut [f64]| {
                out.fill(0.0);
                out[a] = 1.0;
            };
            let mut policy = SoftmaxPolicy::new(theta_for(P_START), 2, one_hot);
            let config = ReinforceConfig {
                episodes: k * EVERY,
                alpha: ALPHA_THETA,
                gamma: 1.0,
                baseline_alpha: Some(ALPHA_W),
            };
            let mut rng = StdRng::seed_from_u64(seed);
            reinforce(
                &mut ShortCorridor::default(),
                &mut policy,
                &config,
                &mut rng,
            );
            policy.probs(&[1.0])[RIGHT]
        })
        .collect()
}

/// The direction of the expected actor step at `p`, up to a positive factor.
///
/// With the critic at its fixed point, `δ` is −1 before the last step and `L − 1` at the
/// last, `L` being the mean episode length. A step that is followed by `m` more then gets
/// the credit `λ^m (L + λ/(1 − λ)) − 1/(1 − λ)`. The constant cancels against the mean
/// score, so the sign only depends on how much more `E[λ^m]` is after right than after left,
/// summed over the visits to the three cells. For `λ = 1` use a value just below.
fn drift(p: f64, lambda: f64) -> f64 {
    let q = 1.0 - p;
    // Moves among the cells: right with probability p, except reversed in cell 1.
    let moves = [[q, p, 0.0], [p, 0.0, q], [0.0, q, 0.0]];
    let identity = |i, j| if i == j { 1.0 } else { 0.0 };
    // m(s) = E[λ^(steps to the goal)], where the goal itself has m = 1.
    let lhs = Mat::from_fn(3, 3, |i, j| identity(i, j) - lambda * moves[i][j]);
    let rhs = Mat::from_fn(3, 1, |i, _| if i == 2 { lambda * p } else { 0.0 });
    let m = linalg::solve(lhs.as_ref(), rhs.as_ref());
    // Expected visits, starting in cell 0.
    let lhs = Mat::from_fn(3, 3, |i, j| identity(i, j) - moves[j][i]);
    let rhs = Mat::from_fn(3, 1, |i, _| if i == 0 { 1.0 } else { 0.0 });
    let visits = linalg::solve(lhs.as_ref(), rhs.as_ref());
    visits[(0, 0)] * (m[(1, 0)] - m[(0, 0)])
        + visits[(1, 0)] * (m[(0, 0)] - m[(2, 0)])
        + visits[(2, 0)] * (1.0 - m[(1, 0)])
}

/// The `p` at which the expected actor step vanishes, by bisection.
fn resting_policy(lambda: f64) -> f64 {
    let (mut lo, mut hi) = (0.01, 1.0 - 1e-6);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if drift(mid, lambda) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn main() -> anyhow::Result<()> {
    let p_star = ShortCorridor::OPTIMAL_P_RIGHT;
    let v_star = ShortCorridor::expected_return(p_star);
    println!("Best policy: P(right) = {p_star:.3}, return {v_star:.2}");
    println!("{RUNS} runs of {EPISODES} episodes, α_θ = 2⁻⁹, α_w = 2⁻⁶:\n");

    let steps = (ALPHA_THETA, ALPHA_W);
    let learn = |lambda| {
        (0..RUNS)
            .map(|seed| actor_critic(lambda, steps, P_START, EPISODES, seed))
            .collect()
    };
    let methods: [(&str, Vec<Vec<f64>>); 5] = [
        (
            "REINFORCE with baseline",
            (0..RUNS).map(reinforce_with_baseline).collect(),
        ),
        ("one-step actor–critic", learn(0.0)),
        ("actor–critic, λ = 0.5", learn(0.5)),
        ("actor–critic, λ = 0.9", learn(0.9)),
        ("actor–critic, λ = 1", learn(1.0)),
    ];

    let episodes: Vec<f64> = (0..=EPISODES / EVERY).map(|k| (k * EVERY) as f64).collect();
    let mut curves = LinePlot::new()
        .title(format!("Short corridor (median of {RUNS} runs)"))
        .x_label("Episode")
        .y_label("P(right)")
        .y_range(0.0, 1.6)
        .series(
            Series::line(&[0.0, EPISODES as f64], &[p_star, p_star])
                .dashed()
                .color(PALETTE[5])
                .label("best policy (dashed)"),
        );
    println!("                          median P(right)   its return   runs lost");
    for (i, (name, runs)) in methods.iter().enumerate() {
        let medians: Vec<f64> = (0..episodes.len())
            .map(|k| median(runs.iter().map(|run| run[k]).collect()))
            .collect();
        let p = medians[medians.len() - 1];
        println!(
            "{name:<26}     {p:.3}        {:>8.2}       {}",
            ShortCorridor::expected_return(p),
            lost(runs)
        );
        curves = curves.series(
            Series::line(&episodes, &medians)
                .color(PALETTE[i])
                .label(*name),
        );
    }

    // Small steps, long runs and a start in the middle, to see where each λ settles.
    println!("\nWhere the actor settles (α_θ = 2⁻¹¹, α_w = 2⁻⁸, 10 runs of 10 000 episodes):");
    println!("     λ    exact   learned   return of the exact policy");
    let lambdas = [0.2, 0.4, 0.6, 0.8, 0.9, 1.0];
    let steps = (ALPHA_THETA / 4.0, ALPHA_W / 4.0);
    let mut learned = Vec::new();
    for lambda in lambdas {
        let last = |run: Vec<f64>| run[run.len() - 1];
        let p = (0..10)
            .map(|seed| last(actor_critic(lambda, steps, 0.5, 10_000, seed)))
            .sum::<f64>()
            / 10.0;
        let exact = resting_policy(lambda.min(1.0 - 1e-6));
        println!(
            "  {lambda:>4}    {exact:.3}    {p:.3}    {:.2}",
            ShortCorridor::expected_return(exact)
        );
        learned.push(p);
    }
    let grid: Vec<f64> = (1..100).map(|i| f64::from(i) / 100.0).collect();
    let exact: Vec<f64> = grid.iter().map(|&l| resting_policy(l)).collect();
    let bias = LinePlot::new()
        .title("Where the actor settles")
        .x_label("λ of the actor's trace")
        .y_label("P(right)")
        .y_range(0.5, 1.0)
        .series(
            Series::line(&[0.0, 1.0], &[p_star, p_star])
                .dashed()
                .color(PALETTE[5])
                .label("best policy"),
        )
        .series(
            Series::line(&grid, &exact)
                .color(PALETTE[0])
                .label("expected step is zero"),
        )
        .series(
            Series::points(&lambdas, &learned)
                .width(5)
                .color(PALETTE[1])
                .label("learned (mean of 10 runs)"),
        );

    let path = skeg_lab_examples::output_path("sb13", "actor_critic_corridor.png");
    Figure::new(1, 2)
        .panel_size(620, 430)
        .panel(curves)
        .panel(bias)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
