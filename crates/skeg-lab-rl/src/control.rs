//! On-policy control with linear function approximation (S&B Ch. 10).
//!
//! The action value is `q̂(s, a, w) = w · x(s, a)`, a [`LinearQ`]. Each action has its
//! own block of weights over the same state features ([`PerAction`]). The agent acts
//! ε-greedily on `q̂`, and `q̂` learns the values of that same policy.
//!
//! **Episodic tasks** (§10.1–10.2): [`semi_gradient_sarsa`] moves `q̂(sₜ, aₜ)` toward
//! `n` rewards plus `γⁿ q̂(sₜ₊ₙ, aₜ₊ₙ)`. `n = 1` is semi-gradient SARSA.
//!
//! **Continuing tasks** (§10.3, §10.5) have no end and so no return to add up, and with
//! function approximation a discount does not help: §10.4 shows that it does not even
//! change which policy is best. The objective is instead the average reward per step
//! `r(π)`. What a state is worth is how much more than average is collected from
//! there on, its *differential* value:
//!
//! ```text
//! δ = Σ (r − r̄) + q̂(sₜ₊ₙ, aₜ₊ₙ, w) − q̂(sₜ, aₜ, w)      (sum over n rewards)
//! r̄ ← r̄ + β δ
//! w ← w + α δ x(sₜ, aₜ)
//! ```
//!
//! [`DifferentialSarsa`] learns the average `r̄` together with the values. Updating
//! `r̄` with `δ` rather than with `r − r̄` gives a less noisy estimate.

use rand::{Rng, RngExt};

use crate::env::DiscreteActions;
use crate::features::{FeatureMap, FeatureVec, PerAction, add_scaled, dot};
use crate::policy::argmax_random_tie;
use crate::prediction::Window;

/// A linear action-value function `q̂(s, a, w) = w · x(s, a)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearQ<F> {
    /// The state features, with one block of weights per action.
    pub features: PerAction<F>,
    /// The weights `w`.
    pub w: Vec<f64>,
}

impl<F: FeatureMap> LinearQ<F> {
    /// All weights zero.
    pub fn new(states: F, n_actions: usize) -> Self {
        let features = PerAction::new(states, n_actions);
        let w = vec![0.0; features.dim()];
        Self { features, w }
    }

    /// `q̂(state, a)` for every action `a`.
    pub fn values(&self, state: &[f64]) -> Vec<f64> {
        self.features.values(&self.w, state)
    }

    /// `maxₐ q̂(state, a)`.
    pub fn max(&self, state: &[f64]) -> f64 {
        self.values(state)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// A random action with probability `epsilon`, otherwise the best one, with ties
    /// broken at random.
    pub fn epsilon_greedy<R: Rng + ?Sized>(
        &self,
        state: &[f64],
        epsilon: f64,
        rng: &mut R,
    ) -> usize {
        if rng.random_bool(epsilon) {
            rng.random_range(0..self.features.n_actions)
        } else {
            argmax_random_tie(&self.values(state), rng)
        }
    }
}

/// Settings of [`semi_gradient_sarsa`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SarsaConfig {
    /// Rewards per target; 1 is one-step SARSA.
    pub n: usize,
    /// Step size `α`. With tile coding, a fraction of `1 / tilings`.
    pub alpha: f64,
    /// Discount `γ`.
    pub gamma: f64,
    /// Exploration rate. 0 can be enough when the initial values are optimistic,
    /// because every action then looks better until it has been tried.
    pub epsilon: f64,
}

/// What happened in one training episode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpisodeSummary {
    /// Number of steps.
    pub length: usize,
    /// Sum of the rewards, not discounted.
    pub total_reward: f64,
    /// The episode was cut off by a time limit.
    pub truncated: bool,
}

/// n-step semi-gradient SARSA for **one episode** (S&B §10.1–10.2), updating `q` online.
///
/// The caller owns the loop over episodes, so it can record learning curves, look at
/// `q` in between, change the settings, or stop once the policy is good enough.
///
/// # Panics
///
/// If `cfg.n` is zero.
pub fn semi_gradient_sarsa<E, F, R>(
    env: &mut E,
    q: &mut LinearQ<F>,
    cfg: &SarsaConfig,
    rng: &mut R,
) -> EpisodeSummary
where
    E: DiscreteActions,
    F: FeatureMap,
    R: Rng + ?Sized,
{
    let mut window = Window::new(cfg.n);
    let mut obs = env.reset(rng);
    let mut action = q.epsilon_greedy(&obs, cfg.epsilon, rng);
    let (mut length, mut total_reward) = (0, 0.0);
    loop {
        let step = env.step(action);
        length += 1;
        total_reward += step.reward;
        window.push(q.features.features(&obs, action), step.reward);
        obs.clone_from(&step.observation);
        action = q.epsilon_greedy(&obs, cfg.epsilon, rng);
        let next = if step.terminated {
            FeatureVec::new()
        } else {
            q.features.features(&obs, action)
        };
        // One update per step; at the end, one for every step still waiting.
        while window.is_full() || step.done() {
            let bootstrap = dot(&q.w, &next);
            let Some((x, delta)) = window.pop(&q.w, bootstrap, cfg.gamma) else {
                return EpisodeSummary {
                    length,
                    total_reward,
                    truncated: step.truncated,
                };
            };
            add_scaled(&mut q.w, cfg.alpha * delta, &x);
        }
    }
}

/// Settings of [`DifferentialSarsa`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferentialConfig {
    /// Rewards per target; 1 is one-step SARSA.
    pub n: usize,
    /// Step size `α` of the values.
    pub alpha: f64,
    /// Step size `β` of the average reward.
    pub beta: f64,
    /// Exploration rate.
    pub epsilon: f64,
}

/// Differential semi-gradient SARSA for continuing tasks (S&B §10.3 and §10.5).
///
/// The estimate `r̄` is noisy: `δ` has the scale of the values, not of the rewards, so
/// a constant `β` keeps it moving. Average it over time before reading it.
///
/// Differential values are only defined up to a constant, because the update sees
/// nothing but differences of `q̂`. Compare them after subtracting an offset.
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialSarsa<F> {
    /// The differential action values.
    pub q: LinearQ<F>,
    /// The estimate `r̄` of the average reward per step.
    pub average_reward: f64,
    /// The settings; they may be changed between runs.
    pub config: DifferentialConfig,
}

impl<F: FeatureMap> DifferentialSarsa<F> {
    /// Start from zero values and a zero average reward.
    pub fn new(states: F, n_actions: usize, config: DifferentialConfig) -> Self {
        Self {
            q: LinearQ::new(states, n_actions),
            average_reward: 0.0,
            config,
        }
    }

    /// Reset `env`, learn for `steps` steps, and return the mean reward received.
    ///
    /// Call it repeatedly to follow the learning; what has been learned is kept. The
    /// last `n − 1` steps of a call get no update, since their targets are not
    /// complete.
    ///
    /// # Panics
    ///
    /// If the environment ends an episode, or `config.n` is zero.
    pub fn run<E, R>(&mut self, env: &mut E, steps: usize, rng: &mut R) -> f64
    where
        E: DiscreteActions,
        R: Rng + ?Sized,
    {
        let cfg = self.config;
        let mut window = Window::new(cfg.n);
        let mut obs = env.reset(rng);
        let mut action = self.q.epsilon_greedy(&obs, cfg.epsilon, rng);
        let mut total = 0.0;
        for _ in 0..steps {
            let step = env.step(action);
            assert!(!step.done(), "differential SARSA is for continuing tasks");
            total += step.reward;
            window.push(self.q.features.features(&obs, action), step.reward);
            obs = step.observation;
            action = self.q.epsilon_greedy(&obs, cfg.epsilon, rng);
            if window.is_full() {
                // Subtracting r̄ from each of the n rewards is the same as
                // subtracting n r̄ from the bootstrap value.
                let next = self.q.features.features(&obs, action);
                let bootstrap = dot(&self.q.w, &next) - cfg.n as f64 * self.average_reward;
                if let Some((x, delta)) = window.pop(&self.q.w, bootstrap, 1.0) {
                    self.average_reward += cfg.beta * delta;
                    add_scaled(&mut self.q.w, cfg.alpha * delta, &x);
                }
            }
        }
        total / steps as f64
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::env::{DiscreteStates, Environment};
    use crate::features::{OneHot, TileCoding};
    use crate::mountain_car::MountainCar;
    use crate::queuing::{AccessControl, relative_value_iteration};
    use crate::random_walk::RandomWalk;
    use crate::tabular::{TabularConfig, n_step_sarsa};

    fn tiles() -> TileCoding {
        TileCoding::new(&MountainCar::bounds(), &[8, 8], 8)
    }

    /// The random walk with a real choice: action 1 is a no-op variant of action 0, so
    /// ties, exploration and the random stream are all exercised.
    struct TwoArms(RandomWalk);

    impl Environment for TwoArms {
        type Action = usize;
        fn observation_dim(&self) -> usize {
            1
        }
        fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
            self.0.reset(rng)
        }
        fn step(&mut self, action: usize) -> crate::env::Step {
            let mut step = self.0.step(0);
            step.reward -= 0.01 * action as f64;
            step
        }
    }

    impl DiscreteActions for TwoArms {
        fn num_actions(&self) -> usize {
            2
        }
    }

    impl DiscreteStates for TwoArms {
        fn num_states(&self) -> usize {
            self.0.num_states()
        }
        fn state(&self) -> usize {
            self.0.state()
        }
    }

    #[test]
    fn one_hot_features_reproduce_tabular_n_step_sarsa() {
        for n in [1, 3, 500] {
            let mut env = TwoArms(RandomWalk::nineteen());
            let tabular = TabularConfig {
                episodes: 30,
                alpha: 0.2,
                gamma: 0.95,
                epsilon: 0.3,
                q_init: 0.0,
            };
            let table = n_step_sarsa(&mut env, &tabular, n, &mut StdRng::seed_from_u64(4));

            let cfg = SarsaConfig {
                n,
                alpha: 0.2,
                gamma: 0.95,
                epsilon: 0.3,
            };
            let mut q = LinearQ::new(OneHot { n_states: 21 }, 2);
            let mut rng = StdRng::seed_from_u64(4);
            for episode in 0..30 {
                let summary = semi_gradient_sarsa(&mut env, &mut q, &cfg, &mut rng);
                assert_eq!(summary.length, table.lengths[episode]);
                assert!((summary.total_reward - table.returns[episode]).abs() < 1e-12);
            }
            for s in 0..21 {
                for a in 0..2 {
                    let (got, want) = (q.w[a * 21 + s], table.q.get(s, a));
                    assert!((got - want).abs() < 1e-12, "n = {n}, ({s}, {a})");
                }
            }
        }
    }

    /// One episode of one-step SARSA written out by hand, without the window.
    fn one_step(env: &mut MountainCar, q: &mut LinearQ<TileCoding>, alpha: f64, rng: &mut StdRng) {
        let mut s = env.reset(rng);
        let mut a = q.epsilon_greedy(&s, 0.1, rng);
        loop {
            let step = env.step(a);
            let a2 = q.epsilon_greedy(&step.observation, 0.1, rng);
            let next = if step.terminated {
                0.0
            } else {
                q.values(&step.observation)[a2]
            };
            let delta = step.reward + next - q.values(&s)[a];
            let x = q.features.features(&s, a);
            add_scaled(&mut q.w, alpha * delta, &x);
            if step.done() {
                return;
            }
            (s, a) = (step.observation, a2);
        }
    }

    #[test]
    fn a_window_of_one_is_one_step_sarsa_with_shared_features() {
        let mut env = MountainCar::new(500); // some episodes are truncated, some finish
        let mut by_hand = LinearQ::new(tiles(), 3);
        let mut q = by_hand.clone();
        let cfg = SarsaConfig {
            n: 1,
            alpha: 0.05,
            gamma: 1.0,
            epsilon: 0.1,
        };
        let mut rngs = [StdRng::seed_from_u64(5), StdRng::seed_from_u64(5)];
        let mut truncated = 0;
        for _ in 0..20 {
            one_step(&mut env, &mut by_hand, 0.05, &mut rngs[0]);
            let summary = semi_gradient_sarsa(&mut env, &mut q, &cfg, &mut rngs[1]);
            truncated += usize::from(summary.truncated);
        }
        assert!((1..20).contains(&truncated), "{truncated} truncated");
        for (a, b) in q.w.iter().zip(&by_hand.w) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
    }

    #[test]
    fn mountain_car_is_solved() {
        for (n, alpha) in [(1, 0.5 / 8.0), (8, 0.3 / 8.0)] {
            let mut env = MountainCar::default();
            let mut q = LinearQ::new(tiles(), 3);
            let mut cfg = SarsaConfig {
                n,
                alpha,
                gamma: 1.0,
                epsilon: 0.0,
            };
            let mut rng = StdRng::seed_from_u64(6);
            for _ in 0..300 {
                semi_gradient_sarsa(&mut env, &mut q, &cfg, &mut rng);
            }
            cfg.alpha = 0.0; // evaluate without learning
            let total: usize = (0..100)
                .map(|_| semi_gradient_sarsa(&mut env, &mut q, &cfg, &mut rng).length)
                .sum();
            assert!(total < 100 * 150, "n = {n}: {} steps", total / 100);
        }
    }

    #[test]
    fn differential_sarsa_approaches_the_best_average_reward() {
        let mut env = AccessControl::default();
        let epsilon = 0.1;
        // The learner explores forever, so its yardstick is the best ε-greedy policy.
        let exact = relative_value_iteration(&env.model(), epsilon, 1e-10, 10_000);
        for n in [1, 4] {
            let cfg = DifferentialConfig {
                n,
                alpha: 0.01,
                beta: 0.01,
                epsilon,
            };
            let mut agent = DifferentialSarsa::new(OneHot { n_states: 44 }, 2, cfg);
            let mut rng = StdRng::seed_from_u64(7);
            agent.run(&mut env, 400_000, &mut rng);
            // Measured while learning goes on. A constant step size keeps flipping close
            // decisions, so any one snapshot of the policy can be unlucky. Accepting
            // everyone would be more than 0.2 below the best.
            let gain = agent.run(&mut env, 400_000, &mut rng);
            let best = exact.average_reward;
            assert!(gain > best - 0.05, "n = {n}: {gain} vs {best}");
            assert!(gain < best + 0.02, "n = {n}: {gain} beats the best, {best}");
            // The estimate scatters, but must scatter around what is earned.
            let mut estimate = 0.0;
            for _ in 0..100 {
                agent.run(&mut env, 1000, &mut rng);
                estimate += agent.average_reward / 100.0;
            }
            assert!(
                (estimate - gain).abs() < 0.15,
                "n = {n}: {estimate} vs {gain}"
            );
        }
    }

    #[test]
    fn the_values_and_the_average_reward_move_together() {
        // Each step adds α δ to one table entry and β δ to r̄, so with tabular features
        // the sum of all entries stays α/β times r̄. This fixes the free constant.
        let mut env = AccessControl::default();
        let cfg = DifferentialConfig {
            n: 1,
            alpha: 0.02,
            beta: 0.01,
            epsilon: 0.1,
        };
        let mut agent = DifferentialSarsa::new(OneHot { n_states: 44 }, 2, cfg);
        agent.run(&mut env, 10_000, &mut StdRng::seed_from_u64(8));
        assert!(agent.average_reward > 1.0);
        let sum: f64 = agent.q.w.iter().sum();
        assert!((sum - 2.0 * agent.average_reward).abs() < 1e-9);
    }

    #[test]
    #[should_panic(expected = "continuing tasks")]
    fn differential_sarsa_rejects_an_episodic_task() {
        let cfg = DifferentialConfig {
            n: 1,
            alpha: 0.1,
            beta: 0.1,
            epsilon: 0.1,
        };
        DifferentialSarsa::new(OneHot { n_states: 21 }, 1, cfg).run(
            &mut RandomWalk::nineteen(),
            100_000,
            &mut StdRng::seed_from_u64(0),
        );
    }
}
