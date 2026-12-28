//! n-step SARSA, tree backup and Q(σ) on-policy, on the windy grid world with random wind
//! (S&B §7.5 and §7.6). **This is not a figure from the book**, which has no experiment
//! for these methods.
//!
//! Each curve is the mean return per episode over the first 100 episodes against the
//! step size α, for ε-greedy control with ε = 0.1. Higher is better.
//!
//! * SARSA has the better best point of the two extremes, tree backup is far less
//!   sensitive to a large α. SARSA samples its next actions, which carries rewards back
//!   further but adds noise.
//! * Q(σ) with σ = 0.5 lies between or above them, and lowering σ from 1 toward 0 over the
//!   episodes does best here: sampling first, expectations later. With n = 6 the
//!   difference is clear, with n = 3 it is small.
//! * The dashed curve is σ = 1 with the control variate, which is Eq. 7.17 taken
//!   literally. It is no longer n-step SARSA. At small α it performs about the same. At
//!   larger α the values diverge and the curve ends: an episode that repeats one
//!   state–action pair adds the same correction several times. All other curves are
//!   without it. For on-policy learning there is little reason to use it.
//!
//! Run: `cargo run --release -p sb07-n-step --bin q_sigma`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::QTable;
use skeg_lab_rl::n_step::{ActionPolicy, Backup, NStepConfig, SigmaSchedule, n_step_episode};
use skeg_lab_rl::windy_grid::{Moves, WindyGrid};

const RUNS: u64 = 100;
const EPISODES: usize = 100;
/// An action value this large can only come from divergence; no episode is that long.
const DIVERGED: f64 = 1e5;

/// Mean return per episode, or `None` if the values diverged in some run.
fn mean_return(n: usize, backup: Backup, alpha: f64) -> Option<f64> {
    let config = NStepConfig {
        n,
        backup,
        alpha,
        gamma: 1.0,
    };
    let policy = ActionPolicy::EpsilonGreedy(0.1);
    let mut total = 0.0;
    for seed in 0..RUNS {
        let mut env = WindyGrid::new(Moves::Four).with_random_wind();
        // Short enough that a diverging run stops before its values overflow.
        env.max_steps = 1000;
        let mut q = QTable::new(70, 4, 0.0);
        let mut rng = StdRng::seed_from_u64(seed);
        for episode in 0..EPISODES {
            let (ret, _) = n_step_episode(
                &mut env, &mut q, &config, &policy, &policy, episode, &mut rng,
            );
            total += ret;
            let bounded = |s: usize| q.row(s).iter().all(|v| v.abs() < DIVERGED);
            if !(0..70).all(bounded) {
                return None;
            }
        }
    }
    Some(total / (RUNS as f64 * EPISODES as f64))
}

fn main() -> anyhow::Result<()> {
    let q_sigma = |sigma, control_variate| Backup::QSigma {
        sigma,
        control_variate,
    };
    let methods = [
        ("n-step SARSA (σ = 1)", Backup::Sarsa),
        ("tree backup (σ = 0)", Backup::TreeBackup),
        (
            "Q(σ), σ = 0.5",
            q_sigma(SigmaSchedule::Constant(0.5), false),
        ),
        (
            "Q(σ), σ = 0.95ᵏ in episode k",
            q_sigma(SigmaSchedule::Decay(0.95), false),
        ),
        (
            "σ = 1 with control variate",
            q_sigma(SigmaSchedule::Constant(1.0), true),
        ),
    ];
    let alphas: Vec<f64> = (1..=8).map(|i| f64::from(i) * 0.1).collect();
    println!("Mean return over the first {EPISODES} episodes, {RUNS} runs");
    let mut figure = Figure::new(1, 2).panel_size(640, 500);
    for n in [3, 6] {
        println!("n = {n}:                            best (at α)      diverged from");
        let mut plot = LinePlot::new()
            .title(format!("Windy grid, random wind, n = {n}"))
            .x_label("Step size α")
            .y_label(format!("Return per episode, first {EPISODES} episodes"))
            .x_range(0.1, 0.8)
            .y_range(-500.0, 100.0);
        for (i, (name, backup)) in methods.into_iter().enumerate() {
            let y: Vec<f64> = alphas
                .iter()
                .map_while(|&alpha| mean_return(n, backup, alpha))
                .collect();
            let best = (0..y.len()).fold(0, |b, i| if y[i] > y[b] { i } else { b });
            let diverged = alphas
                .get(y.len())
                .map_or_else(|| "never".to_owned(), |a| format!("α = {a:.1}"));
            println!(
                "  {name:<30}{:>7.1} ({:.1})      {diverged}",
                y[best], alphas[best]
            );
            let line = Series::line(&alphas[..y.len()], &y).label(name);
            plot = plot.series(if i == 4 { line.dashed() } else { line });
        }
        figure = figure.panel(plot);
    }
    let path = skeg_lab_examples::output_path("sb07", "q_sigma.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
