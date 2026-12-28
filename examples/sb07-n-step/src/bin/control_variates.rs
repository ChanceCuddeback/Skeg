//! Variance of off-policy n-step methods with and without control variates (S&B §7.3 to
//! §7.5). **This is not a figure from the book.**
//!
//! The task is evaluation on the 4 × 3 grid world of Russell & Norvig. The behavior policy
//! is uniformly random. The target policy takes the optimal action with probability 0.7 and
//! each other action with 0.1, so one action can have a ratio of 2.8 and the product
//! of n ratios can reach 2.8ⁿ.
//!
//! * **Left**: the spread of the first update of an episode when the estimates are already
//!   exact. The mean update is then zero for every method, and what remains is noise.
//! * **Right**: RMS error of the action values after 200 episodes from a zero start.
//!
//! The noise of the importance-sampling methods grows quickly with n. The control variate
//! lowers it, allows a larger step size and ends at about half the error. Tree backup uses
//! no ratios and stays quiet at every n; its price is slow learning at small α, because
//! the weight π(a | s) at each step cuts the sampled path short.
//!
//! Splitting the product into per-decision ratios alone does not help here; it is the
//! noisiest method, even for n = 1. The reason is where the ratio acts. Eq. 7.11
//! multiplies the *error* `G − Q`, which is small once the values are good. The per-decision
//! form without control variate multiplies the *values* inside `G`, so ρ = 0 reads as a return
//! of 0. The control variate repairs exactly that.
//!
//! Run: `cargo run --release -p sb07-n-step --bin control_variates`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::n_step::{ActionPolicy, Backup, Trajectory, n_step_evaluation};
use skeg_lab_rl::policy::TabularPolicy;
use skeg_lab_rl::{
    DiscreteStates, Environment, FiniteMdp, GridWorld, QTable, TabularConfig, value_iteration,
};

const SAMPLES: usize = 50_000;
const RUNS: u64 = 100;
const EPISODES: usize = 200;
/// Steps per update in the right panel.
const N: usize = 4;

/// The exact action values of `policy`, by iterating the Bellman equation.
fn exact_values(mdp: &FiniteMdp, policy: &TabularPolicy) -> QTable {
    let (states, actions) = (mdp.num_states(), mdp.num_actions());
    let mut v = vec![0.0; states];
    let mut q = QTable::new(states, actions, 0.0);
    for _ in 0..1000 {
        for s in (0..states).filter(|&s| !mdp.is_terminal(s)) {
            for a in 0..actions {
                *q.get_mut(s, a) = mdp.q_value(&v, 1.0, s, a);
            }
            v[s] = ActionPolicy::Fixed(policy).expected_value(&q, s);
        }
    }
    q
}

struct Problem {
    env: GridWorld,
    mdp: FiniteMdp,
    behavior: TabularPolicy,
    target: TabularPolicy,
    exact: QTable,
}

impl Problem {
    fn new() -> Self {
        let env = GridWorld::russell_norvig();
        let mdp = env.to_mdp();
        let optimal = value_iteration(&mdp, 1.0, 1e-12, 10_000).policy;
        let behavior = TabularPolicy::uniform(12, 4);
        let mut target = behavior.clone();
        for (s, &best) in optimal.iter().enumerate() {
            let mut row = [0.1; 4];
            row[best] = 0.7;
            target.set(s, &row);
        }
        let exact = exact_values(&mdp, &target);
        Self {
            env,
            mdp,
            behavior,
            target,
            exact,
        }
    }

    /// The first `n` steps of an episode under the behavior policy.
    fn sample(&mut self, n: usize, sigma: f64, rng: &mut StdRng) -> Trajectory {
        let mut path = Trajectory::default();
        self.env.reset(rng);
        loop {
            let s = self.env.state();
            let a = self.behavior.sample(s, rng);
            path.states.push(s);
            path.actions.push(a);
            path.rho
                .push(self.target.prob(s, a) / self.behavior.prob(s, a));
            path.sigma.push(sigma);
            if path.terminated || path.rewards.len() == n {
                return path;
            }
            let step = self.env.step(a);
            path.rewards.push(step.reward);
            path.terminated = step.terminated;
        }
    }

    /// Mean and standard deviation of the first update at the exact values.
    fn update_noise(&mut self, n: usize, backup: Backup) -> (f64, f64) {
        let sigma = if backup == Backup::TreeBackup {
            0.0
        } else {
            1.0
        };
        let mut rng = StdRng::seed_from_u64(0);
        let (mut sum, mut squares) = (0.0, 0.0);
        for _ in 0..SAMPLES {
            let path = self.sample(n, sigma, &mut rng);
            let policy = ActionPolicy::Fixed(&self.target);
            let horizon = path.rewards.len();
            let (g, weight) = path.target(&self.exact, backup, &policy, 0, horizon, 1.0);
            let update = weight * (g - self.exact.get(path.states[0], path.actions[0]));
            sum += update;
            squares += update * update;
        }
        let mean = sum / SAMPLES as f64;
        (mean, (squares / SAMPLES as f64 - mean * mean).sqrt())
    }

    /// RMS error over all state–action pairs after learning, averaged over the runs.
    fn learning_error(&mut self, backup: Backup, alpha: f64) -> f64 {
        let cfg = TabularConfig {
            episodes: EPISODES,
            alpha,
            ..TabularConfig::default()
        };
        let mut total = 0.0;
        for seed in 0..RUNS {
            let mut rng = StdRng::seed_from_u64(seed);
            let q = n_step_evaluation(
                &mut self.env,
                &cfg,
                N,
                backup,
                &self.behavior,
                &self.target,
                &mut rng,
            )
            .q;
            let (mut squares, mut count) = (0.0, 0.0);
            for s in (0..12).filter(|&s| !self.mdp.is_terminal(s)) {
                for (got, want) in q.row(s).iter().zip(self.exact.row(s)) {
                    squares += (got - want).powi(2);
                    count += 1.0;
                }
            }
            total += f64::sqrt(squares / count) / RUNS as f64;
        }
        total
    }
}

fn main() -> anyhow::Result<()> {
    let mut problem = Problem::new();
    let methods = [
        ("product of all ratios (Eq. 7.11)", Backup::Sarsa),
        (
            "per decision",
            Backup::PerDecision {
                control_variate: false,
            },
        ),
        (
            "per decision, control variate (Eq. 7.14)",
            Backup::PerDecision {
                control_variate: true,
            },
        ),
        ("tree backup", Backup::TreeBackup),
    ];
    let ns = [1, 2, 3, 4, 6, 8];
    let alphas = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5];
    let mut noise = LinePlot::new()
        .title("Noise of one update at the exact values")
        .x_label("n")
        .y_label("Standard deviation of the update")
        .log_y(true)
        .y_range(0.03, 100.0);
    let mut error = LinePlot::new()
        .title(format!(
            "Learning, n = {N}, {EPISODES} episodes, mean of {RUNS} runs"
        ))
        .x_label("Step size α")
        .y_label("RMS error of the action values")
        .log_x(true)
        .y_range(0.0, 1.5);
    println!(
        "Standard deviation of one update, {SAMPLES} samples; lowest RMS error for n = {N}, {RUNS} runs"
    );
    println!(
        "{:<42}{}   lowest error (at α)",
        "",
        ns.map(|n| format!("n = {n:<4}")).concat()
    );
    for (name, backup) in methods {
        let spread = ns.map(|n| problem.update_noise(n, backup).1);
        let errors = alphas.map(|alpha| problem.learning_error(backup, alpha));
        let best = (0..errors.len()).fold(0, |b, i| if errors[i] < errors[b] { i } else { b });
        println!(
            "{name:<42}{}   {:.3} ({})",
            spread.map(|s| format!("{s:<8.3}")).concat(),
            errors[best],
            alphas[best]
        );
        // Past the plotted range the error only grows.
        let shown = errors.iter().take_while(|e| **e < 1.2).count();
        noise = noise.series(Series::line(&ns.map(|n| n as f64), &spread).label(name));
        error = error.series(Series::line(&alphas[..shown], &errors[..shown]).label(name));
    }

    let path = skeg_lab_examples::output_path("sb07", "control_variates.png");
    Figure::new(1, 2)
        .panel_size(660, 500)
        .panel(noise)
        .panel(error)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
