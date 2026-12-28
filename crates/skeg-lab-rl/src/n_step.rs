//! Off-policy multi-step learning of action values (S&B Ch. 7).
//!
//! An n-step target uses `n` sampled transitions and then bootstraps. If the actions
//! come from a behavior policy `b` but the values of a target policy `π` are wanted,
//! the later actions were drawn with the wrong probabilities. The methods here differ
//! in how they correct for that ([`Backup`]):
//!
//! * **Importance sampling** (§7.3) scales the whole error by the product of the
//!   ratios `ρ = π(a | s) / b(a | s)`. The product can be huge or zero.
//! * **Per-decision importance sampling** (§7.4) weighs each reward only with the
//!   ratios of the actions before it. A **control variate** then puts the current
//!   estimate in place of what a small `ρ` cuts away, so that `ρ = 0` means "keep the
//!   estimate" and not "the return was 0".
//! * **Tree backup** (§7.5) needs no ratios. At each step it takes the expectation
//!   over all actions and follows the sampled one with weight `π(a | s)`.
//! * **Q(σ)** (§7.6) chooses at every step between sampling (`σ = 1`) and the
//!   expectation (`σ = 0`), or a mixture.
//!
//! The last three are one recursion, computed backward from the horizon `h`. With
//! `Q' = Q(sₜ₊₁, aₜ₊₁)`, `V̄ = Σₐ π(a | sₜ₊₁) Q(sₜ₊₁, a)`, and `σ`, `ρ` and `π` taken at
//! step `t+1`,
//!
//! ```text
//! Gₜ = rₜ₊₁ + γ { σ [ρ Gₜ₊₁ + c (V̄ − ρ Q')] + (1 − σ) [V̄ + π (Gₜ₊₁ − Q')] },
//! ```
//!
//! starting from `G = Q(s_h, a_h)`, or from the last reward if the episode terminated.
//! Here `c = 1` with the control variate, which is the return of S&B Eq. 7.17, and
//! `c = 0` without. Per-decision importance sampling is `σ = 1`, tree backup is
//! `σ = 0`.
//!
//! The switch `c` matters even on-policy, where `ρ = 1`. Without the control variate,
//! `σ = 1` is n-step SARSA update by update. With it, every step still adds
//! `V̄ − Q'`, which has mean 0 but is not 0; for `n = 1` the target is that of Expected
//! SARSA whatever `σ` is.
//!
//! The control variate is only as good as the current `Q`. It removes variance when `Q`
//! is near the true values, and can add some when `Q` is far off. It can also make
//! learning unstable: if an episode repeats one state–action pair, up to `n − 1` copies of
//! `V̄ − Q'` pull on the same entry, so a step size that is safe for n-step SARSA can
//! overshoot.
//!
//! On-policy n-step TD and n-step SARSA are in [`td`](crate::td) and
//! [`tabular`](crate::tabular).

use rand::Rng;

use crate::env::{DiscreteActions, DiscreteStates};
use crate::policy::TabularPolicy;
use crate::tabular::{QTable, TabularConfig, Training, epsilon_greedy};
use crate::td_control::expected_value;

/// A policy that acts, or that is learned about.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActionPolicy<'a> {
    /// ε-greedy with respect to the action values being learned (control). At `ε = 0`
    /// it is the greedy policy. Tied greedy actions share the greedy probability.
    EpsilonGreedy(f64),
    /// A fixed policy (evaluation).
    Fixed(&'a TabularPolicy),
}

impl ActionPolicy<'_> {
    /// Draw an action in state `s`.
    pub fn sample<R: Rng + ?Sized>(&self, q: &QTable, s: usize, rng: &mut R) -> usize {
        match self {
            Self::EpsilonGreedy(epsilon) => epsilon_greedy(q, s, *epsilon, rng),
            Self::Fixed(policy) => policy.sample(s, rng),
        }
    }

    /// The probability of action `a` in state `s`.
    #[expect(
        clippy::float_cmp,
        reason = "a tie means bit-identical values, e.g. all still at q_init"
    )]
    pub fn prob(&self, q: &QTable, s: usize, a: usize) -> f64 {
        match self {
            Self::EpsilonGreedy(epsilon) => {
                let best = q.max(s);
                let explore = epsilon / q.num_actions() as f64;
                if q.get(s, a) == best {
                    let ties = q.row(s).iter().filter(|&&v| v == best).count() as f64;
                    explore + (1.0 - epsilon) / ties
                } else {
                    explore
                }
            }
            Self::Fixed(policy) => policy.prob(s, a),
        }
    }

    /// The expected action value `Σₐ π(a | s) Q(s, a)`.
    pub fn expected_value(&self, q: &QTable, s: usize) -> f64 {
        match self {
            Self::EpsilonGreedy(epsilon) => expected_value(q.row(s), *epsilon),
            Self::Fixed(policy) => policy.row(s).iter().zip(q.row(s)).map(|(p, v)| p * v).sum(),
        }
    }
}

/// The degree of sampling `σ` of [`Backup::QSigma`]: 1 samples, 0 takes expectations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SigmaSchedule {
    /// The same `σ` at every step.
    Constant(f64),
    /// 1 at every even step of an episode and 0 at every odd step.
    Alternating,
    /// `σ = rateᵏ` in episode `k` (from 0). Early on the values are poor, and sampling
    /// carries rewards back further. Later the expectation is the better choice,
    /// because it is less noisy.
    Decay(f64),
}

impl SigmaSchedule {
    /// `σ` for the action taken at step `t` of episode `episode`.
    pub fn value(self, episode: usize, t: usize) -> f64 {
        match self {
            Self::Constant(sigma) => sigma,
            Self::Alternating => f64::from(u8::from(t % 2 == 0)),
            Self::Decay(rate) => rate.powf(episode as f64),
        }
    }
}

/// How an n-step target corrects for the difference between the policies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Backup {
    /// n-step SARSA with importance sampling (§7.3, Eq. 7.11): the ordinary n-step
    /// return, with the error scaled by `ρₜ₊₁ ⋯ ρₜ₊ₙ`. On-policy it is
    /// [`n_step_sarsa`](crate::tabular::n_step_sarsa).
    Sarsa,
    /// n-step Expected SARSA (§7.2 and §7.3): bootstraps from `V̄(sₜ₊ₙ)`, so the last
    /// action is not sampled and its ratio drops out of the product.
    ExpectedSarsa,
    /// Per-decision importance sampling (§7.4), with or without the control variate
    /// of Eq. 7.14.
    PerDecision {
        /// Whether to add `V̄ − ρ Q'` at every step.
        control_variate: bool,
    },
    /// Tree backup (§7.5): expectations at every step, no importance sampling.
    TreeBackup,
    /// Q(σ) (§7.6).
    QSigma {
        /// `σ` for each step.
        sigma: SigmaSchedule,
        /// Whether sampled steps use the control variate, as in Eq. 7.17.
        control_variate: bool,
    },
}

impl Backup {
    /// `σ` at step `t` of an episode; methods that weigh the whole error sample
    /// throughout.
    fn sigma(self, episode: usize, t: usize) -> f64 {
        match self {
            Self::Sarsa | Self::ExpectedSarsa | Self::PerDecision { .. } => 1.0,
            Self::TreeBackup => 0.0,
            Self::QSigma { sigma, .. } => sigma.value(episode, t),
        }
    }
}

/// One episode as it is generated, with what the off-policy corrections need.
///
/// `ρ` and `σ` are fixed when the action is drawn. The probabilities `π(a | s)` in the
/// expectations are not stored, because they follow the current action values.
#[derive(Clone, Debug, Default)]
pub struct Trajectory {
    /// States `s₀, s₁, …`.
    pub states: Vec<usize>,
    /// Actions `a₀, a₁, …`, one per state. The one drawn in a terminal state is unused.
    pub actions: Vec<usize>,
    /// Rewards; `rewards[t]` follows `actions[t]`, so it is `rₜ₊₁`.
    pub rewards: Vec<f64>,
    /// `π(aₜ | sₜ) / b(aₜ | sₜ)` when `aₜ` was drawn.
    pub rho: Vec<f64>,
    /// Degree of sampling for `aₜ`.
    pub sigma: Vec<f64>,
    /// Whether the last state is terminal.
    pub terminated: bool,
}

impl Trajectory {
    /// Append state `s`, reached at step `t`, and draw an action in it.
    fn act<R: Rng + ?Sized>(
        &mut self,
        q: &QTable,
        s: usize,
        behavior: &ActionPolicy<'_>,
        target: &ActionPolicy<'_>,
        rng: &mut R,
    ) {
        let a = behavior.sample(q, s, rng);
        self.states.push(s);
        self.actions.push(a);
        self.rho.push(target.prob(q, s, a) / behavior.prob(q, s, a));
    }

    /// The target `G` for `Q(s_τ, a_τ)` that uses the steps up to `horizon`, and the
    /// importance weight on the error `G − Q(s_τ, a_τ)` (1 for the methods that apply
    /// their ratios inside `G`).
    ///
    /// # Panics
    ///
    /// If `tau >= horizon`, or fewer than `horizon` steps are recorded.
    pub fn target(
        &self,
        q: &QTable,
        backup: Backup,
        policy: &ActionPolicy<'_>,
        tau: usize,
        horizon: usize,
        gamma: f64,
    ) -> (f64, f64) {
        assert!(tau < horizon, "a target needs at least one reward");
        let terminal = self.terminated && horizon == self.rewards.len();
        let expected_last = match backup {
            Backup::Sarsa => false,
            Backup::ExpectedSarsa => true,
            Backup::PerDecision { control_variate }
            | Backup::QSigma {
                control_variate, ..
            } => {
                return (
                    self.recursive(q, policy, tau, horizon, gamma, control_variate),
                    1.0,
                );
            }
            Backup::TreeBackup => {
                return (self.recursive(q, policy, tau, horizon, gamma, true), 1.0);
            }
        };
        let mut g = 0.0;
        let mut discount = 1.0;
        for r in &self.rewards[tau..horizon] {
            g += discount * r;
            discount *= gamma;
        }
        let mut last_ratio = horizon;
        if !terminal {
            let s = self.states[horizon];
            if expected_last {
                g += discount * policy.expected_value(q, s);
            } else {
                g += discount * q.get(s, self.actions[horizon]);
                last_ratio += 1;
            }
        }
        (g, self.rho[tau + 1..last_ratio].iter().product())
    }

    /// The recursion of the module docs, from `horizon` back to `tau`.
    fn recursive(
        &self,
        q: &QTable,
        policy: &ActionPolicy<'_>,
        tau: usize,
        horizon: usize,
        gamma: f64,
        control_variate: bool,
    ) -> f64 {
        let terminal = self.terminated && horizon == self.rewards.len();
        let mut g = if terminal {
            0.0
        } else {
            q.get(self.states[horizon], self.actions[horizon])
        };
        for k in (tau + 1..=horizon).rev() {
            if terminal && k == horizon {
                g = self.rewards[k - 1];
                continue;
            }
            let (s, a, rho, sigma) = (self.states[k], self.actions[k], self.rho[k], self.sigma[k]);
            let next = q.get(s, a);
            let mean = policy.expected_value(q, s);
            let sampled = if control_variate {
                mean + rho * (g - next)
            } else {
                rho * g
            };
            let expected = mean + policy.prob(q, s, a) * (g - next);
            g = self.rewards[k - 1] + gamma * (sigma * sampled + (1.0 - sigma) * expected);
        }
        g
    }
}

/// Settings of an n-step update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NStepConfig {
    /// Number of steps before bootstrapping.
    pub n: usize,
    /// How the target is formed.
    pub backup: Backup,
    /// Step size `α`.
    pub alpha: f64,
    /// Discount `γ`.
    pub gamma: f64,
}

/// Run one episode with actions from `behavior` and update `q` toward the values of
/// `target` after every step, `n` steps late. `episode` is the index of the episode; it
/// matters only for [`SigmaSchedule::Decay`]. Returns the undiscounted return and the
/// number of steps.
///
/// `behavior` must give a positive probability to every action that `target` can take.
/// Otherwise the ratios miss part of the target policy and the values are wrong.
///
/// # Panics
///
/// If `config.n` is zero.
pub fn n_step_episode<E, R>(
    env: &mut E,
    q: &mut QTable,
    config: &NStepConfig,
    behavior: &ActionPolicy<'_>,
    target: &ActionPolicy<'_>,
    episode: usize,
    rng: &mut R,
) -> (f64, usize)
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let n = config.n;
    assert!(n > 0, "n must be at least 1");
    env.reset(rng);
    let mut trajectory = Trajectory::default();
    trajectory.act(q, env.state(), behavior, target, rng);
    trajectory.sigma.push(config.backup.sigma(episode, 0));
    let mut done = false;
    let mut t = 0;
    loop {
        if !done {
            let step = env.step(trajectory.actions[t]);
            trajectory.rewards.push(step.reward);
            trajectory.terminated = step.terminated;
            done = step.done();
            trajectory.act(q, env.state(), behavior, target, rng);
            trajectory.sigma.push(config.backup.sigma(episode, t + 1));
        }
        // τ is the step whose estimate is updated now.
        if let Some(tau) = (t + 1).checked_sub(n) {
            let steps = trajectory.rewards.len();
            let horizon = (tau + n).min(steps);
            let (g, weight) =
                trajectory.target(q, config.backup, target, tau, horizon, config.gamma);
            let entry = q.get_mut(trajectory.states[tau], trajectory.actions[tau]);
            *entry += config.alpha * weight * (g - *entry);
            if done && tau + 1 == steps {
                return (trajectory.rewards.iter().sum(), steps);
            }
        }
        t += 1;
    }
}

fn train<E, R>(
    env: &mut E,
    cfg: &TabularConfig,
    config: &NStepConfig,
    behavior: &ActionPolicy<'_>,
    target: &ActionPolicy<'_>,
    rng: &mut R,
) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let mut q = QTable::new(env.num_states(), env.num_actions(), cfg.q_init);
    let (returns, lengths) = (0..cfg.episodes)
        .map(|episode| n_step_episode(env, &mut q, config, behavior, target, episode, rng))
        .unzip();
    Training {
        q,
        returns,
        lengths,
    }
}

/// n-step control: act ε-greedily at rate `cfg.epsilon` and learn the values of the
/// policy that is ε-greedy at rate `target_epsilon`. Equal rates are on-policy;
/// `target_epsilon = 0` learns about the greedy policy.
///
/// # Panics
///
/// If `n` is zero, or if learning diverges so far that the values become NaN (too large
/// a step size, see the note on control variates in the [module docs](self)).
pub fn n_step_control<E, R>(
    env: &mut E,
    cfg: &TabularConfig,
    n: usize,
    backup: Backup,
    target_epsilon: f64,
    rng: &mut R,
) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let config = NStepConfig {
        n,
        backup,
        alpha: cfg.alpha,
        gamma: cfg.gamma,
    };
    let behavior = ActionPolicy::EpsilonGreedy(cfg.epsilon);
    let target = ActionPolicy::EpsilonGreedy(target_epsilon);
    train(env, cfg, &config, &behavior, &target, rng)
}

/// n-step off-policy evaluation: act with `behavior` and learn the action values of
/// `target`. `cfg.epsilon` is not used.
///
/// # Panics
///
/// If `n` is zero.
pub fn n_step_evaluation<E, R>(
    env: &mut E,
    cfg: &TabularConfig,
    n: usize,
    backup: Backup,
    behavior: &TabularPolicy,
    target: &TabularPolicy,
    rng: &mut R,
) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let config = NStepConfig {
        n,
        backup,
        alpha: cfg.alpha,
        gamma: cfg.gamma,
    };
    let (behavior, target) = (ActionPolicy::Fixed(behavior), ActionPolicy::Fixed(target));
    train(env, cfg, &config, &behavior, &target, rng)
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;
    use crate::gridworld::GridWorld;
    use crate::mdp::{FiniteMdp, Outcome};
    use crate::tabular::n_step_sarsa;
    use crate::td_control::expected_sarsa;
    use crate::windy_grid::{Moves, WindyGrid};

    const GAMMA: f64 = 0.9;

    fn sigma(value: f64, control_variate: bool) -> Backup {
        Backup::QSigma {
            sigma: SigmaSchedule::Constant(value),
            control_variate,
        }
    }

    fn largest_gap(a: &QTable, b: &QTable) -> f64 {
        (0..a.num_states())
            .flat_map(|s| a.row(s).iter().zip(b.row(s)))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    fn windy(n: usize, backup: Backup) -> Training {
        let cfg = TabularConfig {
            episodes: 60,
            alpha: 0.3,
            ..TabularConfig::default()
        };
        let mut env = WindyGrid::new(Moves::Four).with_random_wind();
        n_step_control(
            &mut env,
            &cfg,
            n,
            backup,
            cfg.epsilon,
            &mut StdRng::seed_from_u64(4),
        )
    }

    #[test]
    fn on_policy_sarsa_is_n_step_sarsa() {
        let cfg = TabularConfig {
            episodes: 60,
            alpha: 0.3,
            ..TabularConfig::default()
        };
        for n in [1, 3, 8] {
            let mut env = WindyGrid::new(Moves::Four).with_random_wind();
            let sarsa = n_step_sarsa(&mut env, &cfg, n, &mut StdRng::seed_from_u64(4));
            let t = windy(n, Backup::Sarsa);
            assert_eq!(t.lengths, sarsa.lengths, "n = {n}");
            assert_eq!(t.q, sarsa.q, "n = {n}");
        }
    }

    #[test]
    fn on_policy_sigma_1_is_n_step_sarsa_update_by_update() {
        // Compared target by target, over every path: in a long run the last bit of
        // a sum can break a tie between actions, and the runs then part ways.
        let (mdp, behavior, _, q) = random_problem();
        let policy = ActionPolicy::Fixed(&behavior);
        for n in 1..=4 {
            let sampling = [
                sigma(1.0, false),
                Backup::PerDecision {
                    control_variate: false,
                },
            ];
            let mut with_control_variate: f64 = 0.0;
            for (_, path) in paths(&mdp, &behavior, &behavior, n, sampling[0], 0, 0) {
                let target = |backup| path.target(&q, backup, &policy, 0, n, GAMMA);
                let (sarsa, weight) = target(Backup::Sarsa);
                assert!((weight - 1.0).abs() < 1e-12);
                for backup in sampling {
                    let (g, w) = target(backup);
                    assert!((g - sarsa).abs() < 1e-12 && (w - 1.0).abs() < 1e-12);
                }
                let (g, _) = target(sigma(1.0, true));
                with_control_variate = with_control_variate.max((g - sarsa).abs());
            }
            // Eq. 7.17 as it stands keeps the mean of the target but not its value.
            assert!(with_control_variate > 0.1, "n = {n}");
        }
    }

    #[test]
    fn sigma_0_is_tree_backup() {
        for n in [1, 3, 8] {
            let tree = windy(n, Backup::TreeBackup);
            for control_variate in [false, true] {
                let t = windy(n, sigma(0.0, control_variate));
                assert_eq!(t.q, tree.q);
                assert_eq!(t.returns, tree.returns);
            }
        }
    }

    #[test]
    fn one_step_expectations_are_expected_sarsa() {
        let cfg = TabularConfig {
            episodes: 60,
            alpha: 0.3,
            ..TabularConfig::default()
        };
        // On-policy, and with the greedy target (Q-learning).
        for target_epsilon in [cfg.epsilon, 0.0] {
            let mut env = WindyGrid::new(Moves::Four).with_random_wind();
            let rng = || StdRng::seed_from_u64(4);
            let expected = expected_sarsa(&mut env, &cfg, target_epsilon, &mut rng());
            for backup in [
                Backup::TreeBackup,
                Backup::ExpectedSarsa,
                Backup::PerDecision {
                    control_variate: true,
                },
                sigma(0.5, true),
            ] {
                let t = n_step_control(&mut env, &cfg, 1, backup, target_epsilon, &mut rng());
                assert_eq!(t.lengths, expected.lengths, "{backup:?}");
                assert!(largest_gap(&t.q, &expected.q) < 1e-9, "{backup:?}");
            }
        }
    }

    /// Two states that never terminate, three actions, random numbers for the rest.
    fn random_problem() -> (FiniteMdp, TabularPolicy, TabularPolicy, QTable) {
        let mut rng = StdRng::seed_from_u64(9);
        let mut mdp = FiniteMdp::new(2, 3);
        let mut q = QTable::new(2, 3, 0.0);
        for s in 0..2 {
            for a in 0..3 {
                let p: f64 = rng.random();
                let outcomes = [(p, 0), (1.0 - p, 1)].map(|(prob, next)| Outcome {
                    prob,
                    next,
                    reward: rng.random_range(-1.0..1.0),
                });
                mdp.set(s, a, outcomes.to_vec());
                *q.get_mut(s, a) = rng.random_range(-1.0..1.0);
            }
        }
        let mut behavior = TabularPolicy::uniform(2, 3);
        behavior.set(0, &[0.5, 0.3, 0.2]);
        let mut target = TabularPolicy::uniform(2, 3);
        target.set(0, &[0.1, 0.2, 0.7]);
        target.set(1, &[0.6, 0.0, 0.4]);
        (mdp, behavior, target, q)
    }

    /// Every path of `n` steps from `(s, a)` with its exact probability.
    fn paths(
        mdp: &FiniteMdp,
        behavior: &TabularPolicy,
        target: &TabularPolicy,
        n: usize,
        backup: Backup,
        s: usize,
        a: usize,
    ) -> Vec<(f64, Trajectory)> {
        let start = Trajectory {
            states: vec![s],
            actions: vec![a],
            rho: vec![1.0],
            sigma: vec![backup.sigma(0, 0)],
            ..Trajectory::default()
        };
        let mut paths = vec![(1.0, start)];
        for t in 0..n {
            let mut longer = Vec::new();
            for (p, path) in &paths {
                for o in mdp.outcomes(path.states[t], path.actions[t]) {
                    for a2 in 0..mdp.num_actions() {
                        let mut path = path.clone();
                        path.rewards.push(o.reward);
                        path.states.push(o.next);
                        path.actions.push(a2);
                        let b = behavior.prob(o.next, a2);
                        path.rho.push(target.prob(o.next, a2) / b);
                        path.sigma.push(backup.sigma(0, t + 1));
                        longer.push((p * o.prob * b, path));
                    }
                }
            }
            paths = longer;
        }
        paths
    }

    /// Mean and variance of the update `weight · (G − Q(s, a))` over all paths.
    fn moments(q: &QTable, n: usize, backup: Backup, s: usize, a: usize) -> (f64, f64) {
        let (mdp, behavior, target, _) = random_problem();
        let policy = ActionPolicy::Fixed(&target);
        let (mut mean, mut square) = (0.0, 0.0);
        for (p, path) in paths(&mdp, &behavior, &target, n, backup, s, a) {
            let (g, weight) = path.target(q, backup, &policy, 0, n, GAMMA);
            let update = weight * (g - q.get(s, a));
            mean += p * update;
            square += p * update * update;
        }
        (mean, square - mean * mean)
    }

    /// `n` applications of the Bellman operator of the target policy to `q`.
    fn bellman(n: usize) -> QTable {
        let (mdp, _, target, mut q) = random_problem();
        for _ in 0..n {
            let v: Vec<f64> = (0..2)
                .map(|s| ActionPolicy::Fixed(&target).expected_value(&q, s))
                .collect();
            for s in 0..2 {
                for a in 0..3 {
                    *q.get_mut(s, a) = mdp.q_value(&v, GAMMA, s, a);
                }
            }
        }
        q
    }

    #[test]
    fn importance_sampling_has_the_mean_of_the_target_policy() {
        // Averaged over all paths that the behavior policy can take, each update must
        // point at the n-step target of the *target* policy.
        let (_, _, _, q) = random_problem();
        for n in 1..=4 {
            for (s, a) in [(0, 0), (1, 1)] {
                let want = bellman(n).get(s, a) - q.get(s, a);
                for backup in [
                    Backup::Sarsa,
                    Backup::ExpectedSarsa,
                    Backup::PerDecision {
                        control_variate: false,
                    },
                    Backup::PerDecision {
                        control_variate: true,
                    },
                ] {
                    let (mean, _) = moments(&q, n, backup, s, a);
                    assert!((mean - want).abs() < 1e-12, "n = {n}, {backup:?}");
                }
            }
        }
    }

    #[test]
    fn control_variates_and_tree_backups_reduce_the_variance() {
        // At the true action values, where the control variate is exact.
        let q = bellman(500);
        for (s, a) in [(0, 0), (1, 1)] {
            let variance = |backup| moments(&q, 4, backup, s, a).1;
            let whole = variance(Backup::Sarsa);
            let plain = variance(Backup::PerDecision {
                control_variate: false,
            });
            let controlled = variance(Backup::PerDecision {
                control_variate: true,
            });
            let tree = variance(Backup::TreeBackup);
            assert!(
                tree < controlled && controlled < plain && plain < whole,
                "tree {tree:.3}, with {controlled:.3}, without {plain:.3}, whole {whole:.3}"
            );
        }
    }

    #[test]
    fn off_policy_evaluation_converges_to_the_exact_values() {
        // The 4 × 3 world with slip: behavior uniform, target mostly goes up or right.
        let mut env = GridWorld::russell_norvig();
        let mdp = env.to_mdp();
        let behavior = TabularPolicy::uniform(12, 4);
        let mut target = behavior.clone();
        for s in 0..12 {
            target.set(s, &[0.4, 0.4, 0.1, 0.1]);
        }
        let mut v = [0.0; 12];
        for _ in 0..1000 {
            for s in (0..12).filter(|&s| !mdp.is_terminal(s)) {
                v[s] = (0..4)
                    .map(|a| target.prob(s, a) * mdp.q_value(&v, 1.0, s, a))
                    .sum();
            }
        }
        let (b, pi) = (ActionPolicy::Fixed(&behavior), ActionPolicy::Fixed(&target));
        for backup in [
            Backup::Sarsa,
            Backup::ExpectedSarsa,
            Backup::PerDecision {
                control_variate: false,
            },
            Backup::PerDecision {
                control_variate: true,
            },
            Backup::TreeBackup,
            Backup::QSigma {
                sigma: SigmaSchedule::Alternating,
                control_variate: true,
            },
        ] {
            let config = NStepConfig {
                n: 3,
                backup,
                alpha: 0.02,
                gamma: 1.0,
            };
            let mut rng = StdRng::seed_from_u64(0);
            let mut q = QTable::new(12, 4, 0.0);
            let mut mean = QTable::new(12, 4, 0.0);
            // A constant step size keeps fluctuating, so average the second half.
            let (burn_in, kept) = (5_000, 15_000);
            for episode in 0..burn_in + kept {
                n_step_episode(&mut env, &mut q, &config, &b, &pi, episode, &mut rng);
                if episode >= burn_in {
                    for s in 0..12 {
                        for a in 0..4 {
                            *mean.get_mut(s, a) += q.get(s, a) / kept as f64;
                        }
                    }
                }
            }
            for s in (0..12).filter(|&s| !mdp.is_terminal(s)) {
                for a in 0..4 {
                    let (got, want) = (mean.get(s, a), mdp.q_value(&v, 1.0, s, a));
                    assert!(
                        (got - want).abs() < 0.04,
                        "{backup:?}: q({s}, {a}) = {got:.3}, exact {want:.3}"
                    );
                }
            }
        }
    }

    #[test]
    fn sigma_schedules() {
        for (schedule, episode, t, want) in [
            (SigmaSchedule::Constant(0.3), 5, 1, 0.3),
            (SigmaSchedule::Alternating, 7, 2, 1.0),
            (SigmaSchedule::Alternating, 7, 3, 0.0),
            (SigmaSchedule::Decay(0.5), 0, 3, 1.0),
            (SigmaSchedule::Decay(0.5), 2, 3, 0.25),
        ] {
            let got = schedule.value(episode, t);
            assert!((got - want).abs() < 1e-12, "{schedule:?}: {got}");
        }
    }
}
