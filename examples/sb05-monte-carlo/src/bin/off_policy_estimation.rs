//! Ordinary against weighted importance sampling (S&B Example 5.4, Fig. 5.3).
//!
//! The value of one blackjack state (dealer shows 2, player holds 13 with a usable
//! ace) under the policy that sticks on 20 and 21, estimated from games in which a
//! coin decides between hitting and sticking. The curves are the mean squared error
//! over 100 independent runs. The dashed line is the exact error of ordinary
//! importance sampling, `Var(ρ G) / n`, from the model of the game.
//!
//! What to look at:
//!
//! * Ordinary importance sampling is unbiased, but starts with an error of several
//!   units although returns lie in [−1, 1]: a game with four hits counts 32-fold.
//! * Weighted importance sampling can never leave the range of the returns, so its
//!   error is small from the start. It grows a little at first, because most runs begin
//!   with games of ratio zero and an estimate that is still 0, close to the truth.
//! * After some twenty games the two are equally good. Their variances for large `n`
//!   are almost the same here, because the true value is small compared with the
//!   returns.
//!
//! The per-decision estimator (§5.9) is not drawn. Only the last reward of a game is
//! nonzero, so it equals the ordinary one.
//!
//! Run: `cargo run --release -p sb05-monte-carlo --bin off_policy_estimation`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::blackjack::{Blackjack, Hand, stick_on_20_policy};
use skeg_lab_rl::monte_carlo::{Episode, Estimator, OffPolicyPrediction, Visits};
use skeg_lab_rl::policy::TabularPolicy;
use skeg_lab_rl::{DiscreteStates, FiniteMdp, policy_evaluation};

const RUNS: u32 = 100;
const GAMES: usize = 10_000;
/// The curves are drawn from where they come below this error.
const Y_MAX: f64 = 5.0;

/// `E[(ρ G)²]` for games from each state under the coin-flipping policy.
///
/// Only the last reward of a game is nonzero, so the second moment has a Bellman
/// equation of its own: `M(s) = Σₐ π²/b Σ p [r² + M(s')]`. A game has at most ten
/// decisions or so, which bounds the number of sweeps needed.
fn second_moments(mdp: &FiniteMdp, target: &[usize]) -> Vec<f64> {
    let mut m = vec![0.0; mdp.num_states()];
    for _ in 0..50 {
        for s in (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s)) {
            // π is 1 for the target's action and b is 1/2.
            m[s] = 2.0
                * mdp
                    .outcomes(s, target[s])
                    .iter()
                    .map(|o| o.prob * (o.reward * o.reward + m[o.next]))
                    .sum::<f64>();
        }
    }
    m
}

fn main() -> anyhow::Result<()> {
    let mut env = Blackjack::new();
    let start = Hand {
        sum: 13,
        dealer: 2,
        usable_ace: true,
    }
    .index();
    let actions = stick_on_20_policy();
    let mdp = env.to_mdp();
    let truth = policy_evaluation(&mdp, &actions, 1.0, 1e-14, 1000)[start];
    let variance = second_moments(&mdp, &actions)[start] - truth * truth;
    println!("Exact value {truth:.5} (the book estimates −0.27726 from 10⁸ games)");
    println!("Exact variance of one ordinary estimate: {variance:.2}");

    let target = TabularPolicy::deterministic(&actions, 2);
    let behavior = TabularPolicy::uniform(env.num_states(), 2);
    let methods = [
        ("ordinary", Estimator::Ordinary),
        ("weighted", Estimator::Weighted),
    ];
    let mut mse = vec![vec![0.0; GAMES]; methods.len()];
    for run in 0..RUNS {
        let mut rng = StdRng::seed_from_u64(run.into());
        let mut estimates =
            methods.map(|(_, e)| OffPolicyPrediction::new(env.num_states(), e, Visits::First, 1.0));
        for game in 0..GAMES {
            let episode = Episode::generate_from(&mut env, start, &behavior, &mut rng);
            for (estimate, curve) in estimates.iter_mut().zip(&mut mse) {
                estimate.update(&episode, &target, &behavior);
                curve[game] += (estimate.values()[start] - truth).powi(2) / f64::from(RUNS);
            }
        }
    }

    println!("Mean squared error over {RUNS} runs:");
    println!("   games   ordinary (exact)   weighted");
    for n in [1, 10, 100, 1000, 10_000] {
        println!(
            "{n:>8}   {:.4} ({:.4})   {:.4}",
            mse[0][n - 1],
            variance / n as f64,
            mse[1][n - 1]
        );
    }

    let games: Vec<f64> = (1..=GAMES).map(|n| n as f64).collect();
    let theory: Vec<f64> = games.iter().map(|n| variance / n).collect();
    let mut plot = LinePlot::new()
        .title(format!("Value of one blackjack state, {RUNS} runs"))
        .x_label("games (log scale)")
        .y_label("mean squared error")
        .log_x(true)
        .y_range(0.0, Y_MAX);
    for ((name, _), (curve, color)) in methods.iter().zip(mse.iter().zip(PALETTE)) {
        let shown = curve.iter().take_while(|&&e| e > Y_MAX).count();
        plot = plot.series(
            Series::line(&games[shown..], &curve[shown..])
                .label(format!("{name} importance sampling"))
                .color(color),
        );
    }
    let shown = theory.iter().take_while(|&&t| t > Y_MAX).count();
    plot = plot.series(
        Series::line(&games[shown..], &theory[shown..])
            .label("ordinary, exact")
            .color(PALETTE[2])
            .dashed(),
    );
    let path = output_path("sb05", "off_policy_estimation.png");
    Figure::new(1, 1)
        .panel_size(800, 500)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
