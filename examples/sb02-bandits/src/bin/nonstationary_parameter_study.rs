//! Parameter study on drifting arms (Sutton & Barto, Exercise 2.11).
//!
//! The arms of Exercise 2.5 (all equal at first, random-walk steps of 0.01), but
//! for 200 000 steps. Each point is the reward per step over the second half, so
//! only lasting performance counts. The exercise asks for the methods of Fig. 2.6
//! plus ε-greedy with a constant α = 0.1.
//!
//! What to look at: compare with `parameter_study`, where UCB came first.
//!
//! * ε-greedy with a constant step size is now clearly best, and with ε near 0.01
//!   it comes close to a player who always knows the best arm (printed). Both its
//!   estimates and its exploration stay alive.
//! * The same agent with sample averages loses more than one unit of reward.
//! * UCB with sample averages needs c around 128 instead of 1. The means drift
//!   several units apart and old averages go stale, so only a huge bonus makes it
//!   check the other arms often enough.
//! * The optimistic agent explores only at the start, so its parameter hardly
//!   matters after 100 000 steps. The gradient bandit commits to one arm and
//!   then rarely tries another. Its baseline here is a constant-step average.
//!
//! Only 40 runs per setting fit the time budget, and the curves of the methods
//! that can get stuck are ragged for that reason. Every method faces the same drift
//! and the same noise, which removes much of the luck from the comparison.
//!
//! Run: `cargo run --release -p sb02-bandits --bin nonstationary_parameter_study`

use sb02_bandits::{ARMS, OwnStream, agent_rng, epsilon_greedy, save, study, ucb};
use skeg_lab_plot::{Figure, LinePlot};
use skeg_lab_rl::bandit::{Bandit, BanditAgent, GaussianBandit, GradientAgent, StepSize, run};

const RUNS: u64 = 40;
const STEPS: usize = 200_000;

fn drifting(seed: u64) -> OwnStream<GaussianBandit> {
    OwnStream::new(seed, |_| {
        GaussianBandit::new(vec![0.0; ARMS]).with_drift(0.01)
    })
}

/// Mean reward over the second half of the steps, averaged over the runs.
fn score<A: BanditAgent>(agent: impl Fn() -> A) -> f64 {
    let mut total = 0.0;
    for seed in 0..RUNS {
        let mut bandit = drifting(seed);
        run(
            &mut bandit,
            &mut agent(),
            STEPS,
            &mut agent_rng(seed),
            |p| {
                if p.step >= STEPS / 2 {
                    total += p.reward;
                }
            },
        );
    }
    total / (RUNS as f64 * (STEPS / 2) as f64)
}

/// The same average for a player who always knows the best arm.
fn best_possible() -> f64 {
    let mut total = 0.0;
    for seed in 0..RUNS {
        let mut bandit = drifting(seed);
        let mut unused = agent_rng(seed);
        for step in 0..STEPS {
            if step >= STEPS / 2 {
                total += bandit.best_mean();
            }
            bandit.pull(0, &mut unused);
        }
    }
    total / (RUNS as f64 * (STEPS / 2) as f64)
}

fn main() -> anyhow::Result<()> {
    println!(
        "Best mean reward over steps {}–{STEPS} ({RUNS} runs per setting):",
        STEPS / 2 + 1
    );
    let constant = StepSize::Constant(0.1);
    let average = StepSize::SampleAverage;
    let best = best_possible();
    let plot = LinePlot::new()
        .title("Drifting arms: average reward over steps 100 001–200 000")
        .x_label("Parameter: ε, α, c or Q₁")
        .y_label("Reward per step")
        .log_x(true)
        .y_range(1.0, 8.5);
    let plot = study(plot, "ε-greedy, sample average (ε)", -10..=-2, |eps| {
        score(|| epsilon_greedy(eps, 0.0, average))
    });
    let plot = study(plot, "ε-greedy, constant α = 0.1 (ε)", -10..=-2, |eps| {
        score(|| epsilon_greedy(eps, 0.0, constant))
    });
    let plot = study(plot, "gradient bandit (α)", -10..=2, |alpha| {
        score(|| GradientAgent::new(ARMS, alpha, Some(constant)))
    });
    let plot = study(plot, "UCB, sample average (c)", -4..=8, |c| {
        score(|| ucb(c))
    });
    let plot = study(
        plot,
        "optimistic greedy, α = 0.1 (Q₁)",
        -2..=5,
        |initial| score(|| epsilon_greedy(0.0, initial, constant)),
    );
    println!("{:<42} {best:.3}", "always the best arm");
    save(
        &Figure::new(1, 1).panel_size(900, 560).panel(plot),
        "nonstationary_parameter_study",
    )
}
