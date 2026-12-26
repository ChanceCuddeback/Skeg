//! Actor–critic methods and continuous actions (S&B Ch. 13).
//!
//! REINFORCE ([`policy_gradient`](crate::policy_gradient)) waits for the end of the
//! episode and weighs every action by the whole return that followed it. An
//! actor–critic method does not wait. A learned value function, the *critic*,
//! judges each action one step later by the TD error
//!
//! ```text
//! δ = r + γ v̂(s') − v̂(s),
//! ```
//!
//! which estimates how much better the action turned out than the policy's average.
//! The policy, the *actor*, moves along `δ ∇ ln π(a | s)`. This cuts the variance
//! and learns online, at the price of a bias wherever the critic is wrong.
//!
//! * [`ActorCritic::one_step_episode`]: the one-step method (§13.5).
//! * [`ActorCritic::episode`]: with an eligibility trace for the critic and another
//!   for the actor (§13.5). `λ = 0` is the one-step method; `λ = 1` weighs actions
//!   by full returns again, like REINFORCE with a baseline.
//! * [`ContinuingActorCritic`]: for tasks that never end (§13.6). It maximizes the
//!   average reward per step, and learns that average along the way.
//!
//! The learners only need two things from a policy: draw an action, and compute the
//! score `∇ ln π(a | s)`. That is the [`DifferentiablePolicy`] trait, so the same
//! code runs a softmax over discrete actions ([`LinearSoftmax`], or the dense
//! [`SoftmaxPolicy`]) and a normal distribution over real-valued actions
//! ([`GaussianPolicy`], §13.7).
//!
//! Two environments come with exact answers to compare against: [`ScalarLqr`], a
//! linear plant with quadratic cost, and [`MdpEnv`], which samples any
//! [`FiniteMdp`]; [`average_reward`] computes the long-run reward rate of a policy.

use std::f64::consts::PI;

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use skeg_lab_core::{Mat, linalg};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::features::{FeatureMap, FeatureVec, add_scaled, dot};
use crate::mdp::{FiniteMdp, Outcome};
use crate::policy::TabularPolicy;
use crate::policy_gradient::{Features, SoftmaxPolicy, sample_index};

/// A stochastic policy `π_θ(a | s)` that can be improved by gradient ascent.
pub trait DifferentiablePolicy {
    /// What the policy chooses: an index or a real number.
    type Action: Clone;

    /// The parameters `θ`.
    fn params(&self) -> &[f64];

    /// The parameters `θ`, for updating.
    fn params_mut(&mut self) -> &mut [f64];

    /// Draw an action from `π(· | obs)`.
    fn sample<R: Rng + ?Sized>(&self, obs: &[f64], rng: &mut R) -> Self::Action;

    /// `ln π(action | obs)`, a log density if the actions are continuous.
    fn log_prob(&self, obs: &[f64], action: &Self::Action) -> f64;

    /// Replace the contents of `out` with the nonzero entries of the score
    /// function `∇_θ ln π(action | obs)`.
    fn score(&self, obs: &[f64], action: &Self::Action, out: &mut FeatureVec);
}

/// The existing dense softmax policy, so that any action features can be used.
impl<F: Features> DifferentiablePolicy for SoftmaxPolicy<F> {
    type Action = usize;

    fn params(&self) -> &[f64] {
        &self.theta
    }

    fn params_mut(&mut self) -> &mut [f64] {
        &mut self.theta
    }

    fn sample<R: Rng + ?Sized>(&self, obs: &[f64], rng: &mut R) -> usize {
        Self::sample(self, obs, rng)
    }

    fn log_prob(&self, obs: &[f64], action: &usize) -> f64 {
        self.probs(obs)[*action].ln()
    }

    fn score(&self, obs: &[f64], action: &usize, out: &mut FeatureVec) {
        out.clear();
        out.extend(self.grad_log(obs, *action).into_iter().enumerate());
    }
}

/// A softmax policy with a separate block of preferences for every action,
/// `h(s, a) = θ_a · x(s)`, over sparse state features.
///
/// It is [`SoftmaxPolicy`] for the features of [`PerAction`](crate::features::PerAction),
/// but its score costs only as much as the active features, which matters with
/// thousands of tiles.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearSoftmax<F> {
    /// The parameters, one block of `features.dim()` per action.
    pub theta: Vec<f64>,
    features: F,
    n_actions: usize,
}

impl<F: FeatureMap> LinearSoftmax<F> {
    /// All preferences zero, so every action starts equally likely.
    pub fn new(features: F, n_actions: usize) -> Self {
        Self {
            theta: vec![0.0; features.dim() * n_actions],
            features,
            n_actions,
        }
    }

    fn probs_from(&self, x: &[(usize, f64)]) -> Vec<f64> {
        let mut p: Vec<f64> = self
            .theta
            .chunks_exact(self.features.dim())
            .take(self.n_actions)
            .map(|block| dot(block, x))
            .collect();
        // Subtract the maximum before exponentiating, so that nothing overflows.
        let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for h in &mut p {
            *h = (*h - max).exp();
        }
        let total: f64 = p.iter().sum();
        for h in &mut p {
            *h /= total;
        }
        p
    }

    /// Action probabilities `π(· | obs)`.
    pub fn probs(&self, obs: &[f64]) -> Vec<f64> {
        self.probs_from(&self.features.features(obs))
    }
}

impl<F: FeatureMap> DifferentiablePolicy for LinearSoftmax<F> {
    type Action = usize;

    fn params(&self) -> &[f64] {
        &self.theta
    }

    fn params_mut(&mut self) -> &mut [f64] {
        &mut self.theta
    }

    fn sample<R: Rng + ?Sized>(&self, obs: &[f64], rng: &mut R) -> usize {
        sample_index(&self.probs(obs), rng)
    }

    fn log_prob(&self, obs: &[f64], action: &usize) -> f64 {
        self.probs(obs)[*action].ln()
    }

    /// Block `b` of the score is `(1{b = a} − π(b | s)) x(s)`.
    fn score(&self, obs: &[f64], action: &usize, out: &mut FeatureVec) {
        let x = self.features.features(obs);
        let n = self.features.dim();
        out.clear();
        for (b, p) in self.probs_from(&x).into_iter().enumerate() {
            let scale = f64::from(u8::from(b == *action)) - p;
            out.extend(x.iter().map(|&(i, xi)| (b * n + i, scale * xi)));
        }
    }
}

/// A normal distribution over a real-valued action (§13.7). The mean is linear in
/// one set of features and the logarithm of the standard deviation in another:
///
/// ```text
/// μ(s) = θ_μ · x_μ(s),     σ(s) = exp(θ_σ · x_σ(s)).
/// ```
///
/// The exponential keeps `σ` positive whatever the parameters. The policy learns
/// how much to explore: when wide sampling costs more than it finds, `σ` shrinks.
/// The score of the mean is `(a − μ) / σ² · x_μ`, so it grows like `1/σ` as the
/// policy becomes certain; step sizes that were fine at first can become too large.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianPolicy<M, S> {
    /// The parameters: first `θ_μ`, then `θ_σ`.
    pub theta: Vec<f64>,
    mean_features: M,
    std_features: S,
}

impl<M: FeatureMap, S: FeatureMap> GaussianPolicy<M, S> {
    /// All parameters zero: the standard normal distribution in every state.
    pub fn new(mean_features: M, std_features: S) -> Self {
        Self {
            theta: vec![0.0; mean_features.dim() + std_features.dim()],
            mean_features,
            std_features,
        }
    }

    /// The mean action `μ(obs)`.
    pub fn mean(&self, obs: &[f64]) -> f64 {
        dot(&self.theta, &self.mean_features.features(obs))
    }

    /// The standard deviation `σ(obs)`.
    pub fn std_dev(&self, obs: &[f64]) -> f64 {
        let theta = &self.theta[self.mean_features.dim()..];
        dot(theta, &self.std_features.features(obs)).exp()
    }
}

impl<M: FeatureMap, S: FeatureMap> DifferentiablePolicy for GaussianPolicy<M, S> {
    type Action = f64;

    fn params(&self) -> &[f64] {
        &self.theta
    }

    fn params_mut(&mut self) -> &mut [f64] {
        &mut self.theta
    }

    fn sample<R: Rng + ?Sized>(&self, obs: &[f64], rng: &mut R) -> f64 {
        let noise: f64 = StandardNormal.sample(rng);
        self.mean(obs) + self.std_dev(obs) * noise
    }

    fn log_prob(&self, obs: &[f64], action: &f64) -> f64 {
        let sigma = self.std_dev(obs);
        let z = (action - self.mean(obs)) / sigma;
        -0.5 * z * z - sigma.ln() - 0.5 * (2.0 * PI).ln()
    }

    fn score(&self, obs: &[f64], action: &f64, out: &mut FeatureVec) {
        let sigma = self.std_dev(obs);
        let z = (action - self.mean(obs)) / sigma;
        out.clear();
        for (i, xi) in self.mean_features.features(obs) {
            out.push((i, z / sigma * xi));
        }
        let offset = self.mean_features.dim();
        for (i, xi) in self.std_features.features(obs) {
            out.push((offset + i, (z * z - 1.0) * xi));
        }
    }
}

/// Settings of [`ActorCritic`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActorCriticConfig {
    /// Critic step size `α_w`.
    pub alpha_w: f64,
    /// Actor step size `α_θ`.
    pub alpha_theta: f64,
    /// Trace decay `λ_w` of the critic.
    pub lambda_w: f64,
    /// Trace decay `λ_θ` of the actor.
    pub lambda_theta: f64,
    /// Discount `γ`.
    pub gamma: f64,
}

/// What happened in one training episode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpisodeStats {
    /// Sum of the rewards, not discounted.
    pub total_reward: f64,
    /// Number of steps.
    pub steps: usize,
    /// Whether the episode ended in a terminal state rather than by a time limit.
    pub terminated: bool,
}

/// An actor–critic learner for episodic tasks (§13.5): a policy, and a linear
/// critic `v̂(s) = w · x(s)`.
///
/// The actor's step carries the factor `γᵗ` that the policy gradient theorem asks
/// for when the objective is the discounted value of the start state. A step that
/// ends in a terminal state does not bootstrap; one that is cut off by a time limit does.
#[derive(Clone, Debug)]
pub struct ActorCritic<P, F> {
    /// The actor.
    pub policy: P,
    /// The critic's weights `w`.
    pub w: Vec<f64>,
    /// Step sizes, trace decays and the discount.
    pub config: ActorCriticConfig,
    features: F,
}

impl<P: DifferentiablePolicy, F: FeatureMap> ActorCritic<P, F> {
    /// A learner that starts from `policy` and a critic that is zero everywhere.
    pub fn new(policy: P, features: F, config: ActorCriticConfig) -> Self {
        Self {
            policy,
            w: vec![0.0; features.dim()],
            config,
            features,
        }
    }

    /// The critic's estimate `v̂(obs)`.
    pub fn value(&self, obs: &[f64]) -> f64 {
        dot(&self.w, &self.features.features(obs))
    }

    /// The TD error of `step` for a state with features `x`, and the features of
    /// the next state.
    fn td_error(&self, x: &[(usize, f64)], step: &Step) -> (f64, FeatureVec) {
        let next = self.features.features(&step.observation);
        let bootstrap = if step.terminated {
            0.0
        } else {
            self.config.gamma * dot(&self.w, &next)
        };
        (step.reward + bootstrap - dot(&self.w, x), next)
    }

    /// Train on one episode with the one-step method. Each TD error credits only
    /// the action that was just taken:
    /// `w += α_w δ x(s)` and `θ += α_θ γᵗ δ ∇ ln π(a | s)`.
    pub fn one_step_episode<E, R>(&mut self, env: &mut E, rng: &mut R) -> EpisodeStats
    where
        E: Environment<Action = P::Action>,
        R: Rng + ?Sized,
    {
        let mut obs = env.reset(rng);
        let mut x = self.features.features(&obs);
        let mut score = FeatureVec::new();
        let mut discount = 1.0;
        let mut total_reward = 0.0;
        for steps in 1.. {
            let action = self.policy.sample(&obs, rng);
            let step = env.step(action.clone());
            let (delta, next) = self.td_error(&x, &step);
            self.policy.score(&obs, &action, &mut score);
            add_scaled(&mut self.w, self.config.alpha_w * delta, &x);
            let scale = self.config.alpha_theta * discount * delta;
            add_scaled(self.policy.params_mut(), scale, &score);
            discount *= self.config.gamma;
            total_reward += step.reward;
            if step.done() {
                return EpisodeStats {
                    total_reward,
                    steps,
                    terminated: step.terminated,
                };
            }
            (obs, x) = (step.observation, next);
        }
        unreachable!("the loop only ends with the episode")
    }

    /// Train on one episode with eligibility traces. The traces remember which
    /// weights and which choices led here, so that a TD error also credits earlier
    /// steps, faded by `γλ` per step:
    ///
    /// ```text
    /// z_w ← γ λ_w z_w + x(s),    z_θ ← γ λ_θ z_θ + γᵗ ∇ ln π(a | s),
    /// w += α_w δ z_w,            θ += α_θ δ z_θ.
    /// ```
    ///
    /// The step size of an accumulating trace adds up over repeated visits, so a
    /// large `λ` needs a smaller step.
    pub fn episode<E, R>(&mut self, env: &mut E, rng: &mut R) -> EpisodeStats
    where
        E: Environment<Action = P::Action>,
        R: Rng + ?Sized,
    {
        let ActorCriticConfig {
            alpha_w,
            alpha_theta,
            lambda_w,
            lambda_theta,
            gamma,
        } = self.config;
        let mut z_w = vec![0.0; self.w.len()];
        let mut z_theta = vec![0.0; self.policy.params().len()];
        let mut obs = env.reset(rng);
        let mut x = self.features.features(&obs);
        let mut score = FeatureVec::new();
        let mut discount = 1.0;
        let mut total_reward = 0.0;
        for steps in 1.. {
            let action = self.policy.sample(&obs, rng);
            let step = env.step(action.clone());
            let (delta, next) = self.td_error(&x, &step);
            self.policy.score(&obs, &action, &mut score);
            decay(&mut z_w, gamma * lambda_w);
            add_scaled(&mut z_w, 1.0, &x);
            decay(&mut z_theta, gamma * lambda_theta);
            add_scaled(&mut z_theta, discount, &score);
            axpy(&mut self.w, alpha_w * delta, &z_w);
            axpy(self.policy.params_mut(), alpha_theta * delta, &z_theta);
            discount *= gamma;
            total_reward += step.reward;
            if step.done() {
                return EpisodeStats {
                    total_reward,
                    steps,
                    terminated: step.terminated,
                };
            }
            (obs, x) = (step.observation, next);
        }
        unreachable!("the loop only ends with the episode")
    }
}

/// `z *= factor`.
fn decay(z: &mut [f64], factor: f64) {
    for zi in z {
        *zi *= factor;
    }
}

/// `y += a x` for dense vectors.
fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// Settings of [`ContinuingActorCritic`]. There is no discount: see there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuingConfig {
    /// Critic step size `α_w`.
    pub alpha_w: f64,
    /// Actor step size `α_θ`.
    pub alpha_theta: f64,
    /// Step size `α_r` of the average-reward estimate. Do not make it tiny: the values of all
    /// visited states drift up or down together until the estimate has arrived, and
    /// states that are rarely visited are left behind.
    pub alpha_reward: f64,
    /// Trace decay `λ_w` of the critic.
    pub lambda_w: f64,
    /// Trace decay `λ_θ` of the actor.
    pub lambda_theta: f64,
}

/// An actor–critic learner with traces for tasks that never end (§13.6).
///
/// Without an end or a discount the return is infinite, so the objective is the
/// average reward per step, `r(π)`. Rewards count by how much they beat that average:
///
/// ```text
/// δ = r − r̄ + v̂(s') − v̂(s),     r̄ += α_r δ,
/// ```
///
/// and `v̂` learns *differential* values: how much more reward than average follows
/// a state. They are only determined up to a constant. The traces decay by `λ` alone.
#[derive(Clone, Debug)]
pub struct ContinuingActorCritic<P, F> {
    /// The actor.
    pub policy: P,
    /// The critic's weights `w`.
    pub w: Vec<f64>,
    /// The learned estimate `r̄` of the average reward.
    pub average_reward: f64,
    config: ContinuingConfig,
    features: F,
    z_w: Vec<f64>,
    z_theta: Vec<f64>,
    /// Current observation; `None` before the first step.
    obs: Option<Vec<f64>>,
}

impl<P: DifferentiablePolicy, F: FeatureMap> ContinuingActorCritic<P, F> {
    /// A learner that starts from `policy`, with a zero critic and `r̄ = 0`.
    pub fn new(policy: P, features: F, config: ContinuingConfig) -> Self {
        Self {
            w: vec![0.0; features.dim()],
            average_reward: 0.0,
            z_w: vec![0.0; features.dim()],
            z_theta: vec![0.0; policy.params().len()],
            obs: None,
            policy,
            config,
            features,
        }
    }

    /// The differential value `v̂(obs)`.
    pub fn value(&self, obs: &[f64]) -> f64 {
        dot(&self.w, &self.features.features(obs))
    }

    /// Learn for `steps` more steps and return the rewards. The first call resets
    /// `env`; later calls go on from where the last one stopped, so always pass the
    /// same environment.
    ///
    /// # Panics
    ///
    /// If the environment ends an episode.
    pub fn run<E, R>(&mut self, env: &mut E, steps: usize, rng: &mut R) -> Vec<f64>
    where
        E: Environment<Action = P::Action>,
        R: Rng + ?Sized,
    {
        let cfg = self.config;
        let mut obs = self.obs.take().unwrap_or_else(|| env.reset(rng));
        let mut x = self.features.features(&obs);
        let mut score = FeatureVec::new();
        let mut rewards = Vec::with_capacity(steps);
        for _ in 0..steps {
            let action = self.policy.sample(&obs, rng);
            let step = env.step(action.clone());
            assert!(!step.done(), "a continuing task must not end");
            let next = self.features.features(&step.observation);
            let delta = step.reward - self.average_reward + dot(&self.w, &next) - dot(&self.w, &x);
            self.average_reward += cfg.alpha_reward * delta;
            self.policy.score(&obs, &action, &mut score);
            decay(&mut self.z_w, cfg.lambda_w);
            add_scaled(&mut self.z_w, 1.0, &x);
            decay(&mut self.z_theta, cfg.lambda_theta);
            add_scaled(&mut self.z_theta, 1.0, &score);
            axpy(&mut self.w, cfg.alpha_w * delta, &self.z_w);
            axpy(
                self.policy.params_mut(),
                cfg.alpha_theta * delta,
                &self.z_theta,
            );
            rewards.push(step.reward);
            (obs, x) = (step.observation, next);
        }
        self.obs = Some(obs);
        rewards
    }
}

/// A scalar linear plant with a quadratic cost, the smallest continuous-action
/// problem with a known answer:
///
/// ```text
/// x' = a x + b u + noise,     reward = −(q x² + r u²).
/// ```
///
/// Episodes start at a random `x` and are cut off (never terminated) after
/// `max_steps`. For the policy `u = −k x + σ ε`, with `ε` standard normal, the
/// discounted value is `−(p x² + c)` with constants from [`cost`](Self::cost), so the
/// optimal gain, the value of any gain and the exact policy gradient have closed
/// forms. This is the discrete-time linear–quadratic regulator.
#[derive(Clone, Debug)]
pub struct ScalarLqr {
    /// Plant pole `a`; the plant is unstable without control if `|a| > 1`.
    pub a: f64,
    /// Input gain `b`.
    pub b: f64,
    /// State cost `q`.
    pub q: f64,
    /// Control cost `r`.
    pub r: f64,
    /// Standard deviation of the process noise.
    pub noise: f64,
    /// Episodes start uniformly in `[−start, start]`.
    pub start: f64,
    /// Steps after which an episode is truncated.
    pub max_steps: usize,
    x: f64,
    steps: usize,
    rng: Xoshiro256PlusPlus,
}

impl ScalarLqr {
    /// The plant `x' = a x + b u` with cost `q x² + r u²`. No process noise, starts
    /// in `[−1, 1]`, episodes of 20 steps; change the public fields for others.
    ///
    /// # Panics
    ///
    /// If `b` is zero, `q` is negative or `r` is not positive.
    pub fn new(a: f64, b: f64, q: f64, r: f64) -> Self {
        assert!(b != 0.0, "the control must reach the state");
        assert!(q >= 0.0 && r > 0.0, "need q >= 0 and r > 0");
        Self {
            a,
            b,
            q,
            r,
            noise: 0.0,
            start: 1.0,
            max_steps: 20,
            x: 0.0,
            steps: 0,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
        }
    }

    /// The gain `k` of the optimal policy `u = −k x` for discount `gamma`.
    ///
    /// The discount only rescales the plant: the problem is the undiscounted one for
    /// `√γ a` and `√γ b`. Its Riccati equation for the cost coefficient `p`,
    /// `p = q + a² p − (a b p)² / (r + b² p)`, is a quadratic with one root `p > 0` for
    /// `q > 0`. Without a state cost, doing nothing is free and the gain is 0.
    pub fn optimal_gain(&self, gamma: f64) -> f64 {
        if self.q <= 0.0 {
            return 0.0;
        }
        let (a2, b2) = (gamma * self.a * self.a, gamma * self.b * self.b);
        // b² p² + (r − a² r − q b²) p − q r = 0.
        let half = 0.5 * (self.r - a2 * self.r - self.q * b2);
        let p = ((half * half + b2 * self.q * self.r).sqrt() - half) / b2;
        gamma * self.a * self.b * p / (self.r + b2 * p)
    }

    /// The constants `(p, c)` of the expected discounted cost `p x² + c` from state
    /// `x` under `u = −k x + σ ε`, for an episode that is never cut off. Infinite if
    /// the closed loop grows faster than the discount shrinks it, or if `gamma` is 1
    /// and noise keeps costing something for ever.
    pub fn cost(&self, k: f64, sigma: f64, gamma: f64) -> (f64, f64) {
        let pole = self.a - self.b * k;
        let contraction = 1.0 - gamma * pole * pole;
        let per_step = self.q + self.r * k * k;
        let p = if per_step <= 0.0 {
            0.0
        } else if contraction <= 0.0 {
            return (f64::INFINITY, f64::INFINITY);
        } else {
            per_step / contraction
        };
        let spread = (self.b * sigma).powi(2) + self.noise.powi(2);
        let c = discounted_sum(self.r * sigma * sigma + gamma * p * spread, gamma);
        (p, c)
    }

    /// The objective `J(k, σ)`: the expected discounted reward of an episode that is
    /// never cut off, averaged over the start states.
    pub fn objective(&self, k: f64, sigma: f64, gamma: f64) -> f64 {
        let (p, c) = self.cost(k, sigma, gamma);
        -(p * self.start * self.start / 3.0 + c)
    }

    /// The exact policy gradient `(∂J/∂k, ∂J/∂σ)` for a gain with finite cost.
    pub fn gradient(&self, k: f64, sigma: f64, gamma: f64) -> (f64, f64) {
        let pole = self.a - self.b * k;
        let contraction = 1.0 - gamma * pole * pole;
        let (p, _) = self.cost(k, sigma, gamma);
        let dp = 2.0 * (self.r * k - gamma * pole * self.b * p) / contraction;
        // Discounted sum of the squared disturbances that enter the state.
        let spread = (self.b * sigma).powi(2) + self.noise.powi(2);
        let excitation = self.start * self.start / 3.0 + discounted_sum(gamma * spread, gamma);
        let slope = 2.0 * sigma * (self.r + gamma * p * self.b * self.b);
        let dc = discounted_sum(slope, gamma);
        (-dp * excitation, -dc)
    }
}

/// `Σₜ γᵗ amount = amount / (1 − γ)`, which is 0 for nothing at all even if `γ = 1`.
fn discounted_sum(amount: f64, gamma: f64) -> f64 {
    if amount.abs() > 0.0 {
        amount / (1.0 - gamma)
    } else {
        0.0
    }
}

impl Environment for ScalarLqr {
    type Action = f64;

    fn observation_dim(&self) -> usize {
        1
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.x = self.start * rng.random_range(-1.0..1.0);
        self.steps = 0;
        vec![self.x]
    }

    fn step(&mut self, u: f64) -> Step {
        let reward = -(self.q * self.x * self.x + self.r * u * u);
        let noise: f64 = StandardNormal.sample(&mut self.rng);
        self.x = self.a * self.x + self.b * u + self.noise * noise;
        self.steps += 1;
        Step {
            observation: vec![self.x],
            reward,
            terminated: false,
            truncated: self.steps >= self.max_steps,
        }
    }
}

/// Samples a [`FiniteMdp`] as an environment, always starting in the same state.
/// The observation is the state index, for [`OneHot`](crate::features::OneHot) features.
/// Without terminal states the task goes on forever.
#[derive(Clone, Debug)]
pub struct MdpEnv {
    mdp: FiniteMdp,
    start: usize,
    state: usize,
    rng: Xoshiro256PlusPlus,
}

impl MdpEnv {
    /// Sample `mdp` from the state `start`.
    ///
    /// # Panics
    ///
    /// If `start` is out of range or terminal.
    pub fn new(mdp: FiniteMdp, start: usize) -> Self {
        assert!(
            start < mdp.num_states() && !mdp.is_terminal(start),
            "cannot start in state {start}"
        );
        Self {
            mdp,
            start,
            state: start,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
        }
    }

    /// The model that is sampled.
    pub fn mdp(&self) -> &FiniteMdp {
        &self.mdp
    }
}

impl Environment for MdpEnv {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        1
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.state = self.start;
        vec![self.state as f64]
    }

    fn step(&mut self, action: usize) -> Step {
        let outcomes = self.mdp.outcomes(self.state, action);
        let probs: Vec<f64> = outcomes.iter().map(|o| o.prob).collect();
        let Outcome { next, reward, .. } = outcomes[sample_index(&probs, &mut self.rng)];
        self.state = next;
        Step {
            observation: vec![next as f64],
            reward,
            terminated: self.mdp.is_terminal(next),
            truncated: false,
        }
    }
}

impl DiscreteActions for MdpEnv {
    fn num_actions(&self) -> usize {
        self.mdp.num_actions()
    }
}

impl DiscreteStates for MdpEnv {
    fn num_states(&self) -> usize {
        self.mdp.num_states()
    }

    fn state(&self) -> usize {
        self.state
    }
}

/// The exact average reward per step `r(π)` of `policy` in a continuing MDP: the
/// expected reward under the distribution over states in which the policy settles.
///
/// That distribution solves `μ P = μ` with `Σ μ = 1`. The policy must have a single
/// recurrent class (it must settle in the same way from every start state);
/// otherwise the system is singular and the result is meaningless.
///
/// # Panics
///
/// If the MDP has a terminal state, or `policy` has the wrong size.
pub fn average_reward(mdp: &FiniteMdp, policy: &TabularPolicy) -> f64 {
    let n = mdp.num_states();
    assert!(
        (0..n).all(|s| !mdp.is_terminal(s)),
        "the average reward needs a continuing task"
    );
    assert!(
        policy.num_states() == n && policy.num_actions() == mdp.num_actions(),
        "policy and MDP have different sizes"
    );
    let mut reward = vec![0.0; n];
    // Rows of (Pᵀ − I) μ = 0; the last one is redundant and becomes Σ μ = 1.
    let mut m = Mat::from_fn(n, n, |i, j| if i == j { -1.0 } else { 0.0 });
    for s in 0..n {
        for a in 0..mdp.num_actions() {
            for o in mdp.outcomes(s, a) {
                let p = policy.prob(s, a) * o.prob;
                m[(o.next, s)] += p;
                reward[s] += p * o.reward;
            }
        }
    }
    for s in 0..n {
        m[(n - 1, s)] = 1.0;
    }
    let rhs = Mat::from_fn(n, 1, |i, _| if i == n - 1 { 1.0 } else { 0.0 });
    let mu = linalg::solve(m.as_ref(), rhs.as_ref());
    (0..n).map(|s| mu[(s, 0)] * reward[s]).sum()
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;
    use crate::features::{Fourier, OneHot, Polynomial};

    /// Compare the score with central differences of the log-probability.
    fn check_score<P: DifferentiablePolicy>(mut policy: P, obs: &[f64], action: &P::Action) {
        let mut score = FeatureVec::new();
        policy.score(obs, action, &mut score);
        let mut dense = vec![0.0; policy.params().len()];
        add_scaled(&mut dense, 1.0, &score);
        let h = 1e-5;
        for (i, g) in dense.into_iter().enumerate() {
            let theta = policy.params()[i];
            policy.params_mut()[i] = theta + h;
            let up = policy.log_prob(obs, action);
            policy.params_mut()[i] = theta - h;
            let down = policy.log_prob(obs, action);
            policy.params_mut()[i] = theta;
            let fd = (up - down) / (2.0 * h);
            assert!((g - fd).abs() < 1e-7, "parameter {i}: {g} vs {fd}");
        }
    }

    #[test]
    fn softmax_score_matches_finite_differences() {
        let mut policy = LinearSoftmax::new(Fourier::new(&[(0.0, 1.0)], 2), 3);
        for (i, t) in policy.theta.iter_mut().enumerate() {
            *t = (i as f64 * 1.7).sin();
        }
        let p = policy.probs(&[0.3]);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for a in 0..3 {
            check_score(policy.clone(), &[0.3], &a);
        }
        let dense = SoftmaxPolicy::new(
            vec![0.4, -1.0],
            2,
            |obs: &[f64], a: usize, out: &mut [f64]| {
                out.fill(0.0);
                out[a] = obs[0];
            },
        );
        check_score(dense, &[0.7], &1);
    }

    #[test]
    fn gaussian_score_matches_finite_differences() {
        let basis = Polynomial::new(&[(0.0, 1.0)], 1);
        let mut policy = GaussianPolicy::new(basis.clone(), basis);
        policy.theta = vec![0.2, -0.5, -0.4, 0.3];
        for action in [-1.0, 0.1, 2.0] {
            check_score(policy.clone(), &[1.3], &action);
        }
    }

    /// The table of probabilities that a softmax policy over one-hot states represents.
    fn table(policy: &LinearSoftmax<OneHot>, n_states: usize, n_actions: usize) -> TabularPolicy {
        let mut out = TabularPolicy::uniform(n_states, n_actions);
        for s in 0..n_states {
            out.set(s, &policy.probs(&[s as f64]));
        }
        out
    }

    /// Three states and two actions with a terminal state 3, stochastic everywhere.
    fn small_episodic() -> FiniteMdp {
        let o = |prob, next, reward| Outcome { prob, next, reward };
        let mut m = FiniteMdp::new(4, 2);
        m.set(0, 0, vec![o(0.7, 1, 1.0), o(0.3, 2, 0.0)]);
        m.set(0, 1, vec![o(0.9, 2, -1.0), o(0.1, 0, 0.5)]);
        m.set(1, 0, vec![o(0.5, 0, 2.0), o(0.5, 3, 0.0)]);
        m.set(1, 1, vec![o(0.4, 2, 1.0), o(0.6, 1, 0.3)]);
        m.set(2, 0, vec![o(1.0, 3, 4.0)]);
        m.set(2, 1, vec![o(0.8, 1, 0.0), o(0.2, 3, -2.0)]);
        m.set_terminal(3);
        m
    }

    #[test]
    fn policy_gradient_theorem_holds_on_a_small_mdp() {
        let (gamma, m) = (0.9, small_episodic());
        let mut policy = LinearSoftmax::new(OneHot { n_states: 3 }, 2);
        policy.theta = vec![0.3, -0.2, 0.8, -0.5, 0.4, 0.1];
        let values = |policy: &LinearSoftmax<OneHot>| {
            let pi = table(policy, 3, 2);
            let mut v = vec![0.0; 4];
            for _ in 0..500 {
                for s in 0..3 {
                    v[s] = (0..2)
                        .map(|a| pi.prob(s, a) * m.q_value(&v, gamma, s, a))
                        .sum();
                }
            }
            v
        };

        // Discounted visits to each state, from the start state 0.
        let pi = table(&policy, 3, 2);
        let mut now = vec![1.0, 0.0, 0.0, 0.0];
        let mut visits = [0.0; 3];
        for _ in 0..500 {
            let mut next = vec![0.0; 4];
            for s in 0..3 {
                visits[s] += now[s];
                for a in 0..2 {
                    for o in m.outcomes(s, a) {
                        next[o.next] += gamma * now[s] * pi.prob(s, a) * o.prob;
                    }
                }
            }
            now = next;
        }

        // ∇J = Σ_s η(s) Σ_a q(s, a) π(a | s) ∇ ln π(a | s).
        let v = values(&policy);
        let mut grad = vec![0.0; 6];
        let mut score = FeatureVec::new();
        for (s, visits) in visits.iter().enumerate() {
            for a in 0..2 {
                policy.score(&[s as f64], &a, &mut score);
                let weight = visits * m.q_value(&v, gamma, s, a) * pi.prob(s, a);
                add_scaled(&mut grad, weight, &score);
            }
        }

        let h = 1e-5;
        for (i, g) in grad.iter().enumerate() {
            let mut shifted = policy.clone();
            shifted.theta[i] += h;
            let up = values(&shifted)[0];
            shifted.theta[i] -= 2.0 * h;
            let fd = (up - values(&shifted)[0]) / (2.0 * h);
            assert!((g - fd).abs() < 1e-7, "{i}: {g} vs {fd}");
        }
    }

    /// Remembers what the wrapped environment did.
    struct Recorder<E> {
        env: E,
        first: Vec<f64>,
        steps: Vec<(usize, Step)>,
    }

    impl<E: Environment<Action = usize>> Environment for Recorder<E> {
        type Action = usize;

        fn observation_dim(&self) -> usize {
            self.env.observation_dim()
        }

        fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
            self.steps.clear();
            self.first = self.env.reset(rng);
            self.first.clone()
        }

        fn step(&mut self, action: usize) -> Step {
            let step = self.env.step(action);
            self.steps.push((action, step.clone()));
            step
        }
    }

    /// `Σₜ Eₜ x(sₜ)` and `Σₜ γᵗ Eₜ ∇ ln π(aₜ | sₜ)` with the λ-return errors
    /// `Eₜ = δₜ + decay Eₜ₊₁`: what traces must add up to while nothing changes. The
    /// two sums have their own decay; `offset` is subtracted from every reward.
    fn forward_view(
        rec: &Recorder<MdpEnv>,
        policy: &LinearSoftmax<OneHot>,
        w: &[f64],
        (gamma, offset): (f64, f64),
        (decay_w, decay_theta): (f64, f64),
    ) -> (Vec<f64>, Vec<f64>) {
        let value = |obs: &[f64]| w[obs[0] as usize];
        let mut critic = vec![0.0; w.len()];
        let mut actor = vec![0.0; policy.params().len()];
        let mut score = FeatureVec::new();
        let (mut e_w, mut e_theta) = (0.0, 0.0);
        for t in (0..rec.steps.len()).rev() {
            let obs = if t == 0 {
                &rec.first
            } else {
                &rec.steps[t - 1].1.observation
            };
            let (action, step) = &rec.steps[t];
            let next = if step.terminated {
                0.0
            } else {
                value(&step.observation)
            };
            let delta = step.reward - offset + gamma * next - value(obs);
            e_w = delta + decay_w * e_w;
            e_theta = delta + decay_theta * e_theta;
            critic[obs[0] as usize] += e_w;
            policy.score(obs, action, &mut score);
            let discount = gamma.powi(i32::try_from(t).expect("short"));
            add_scaled(&mut actor, discount * e_theta, &score);
        }
        (critic, actor)
    }

    fn assert_change(new: &[f64], old: &[f64], step: f64, want: &[f64], what: &str) {
        for ((n, o), w) in new.iter().zip(old).zip(want) {
            let got = (n - o) / step;
            assert!((got - w).abs() < 1e-4, "{what}: {got} vs {w}");
        }
    }

    #[test]
    fn traces_add_up_to_the_forward_view() {
        // Tiny steps keep policy and critic where they are during the run.
        let (step, gamma) = (1e-8, 0.9);
        let start = |features| {
            let mut policy = LinearSoftmax::new(features, 2);
            policy.theta = vec![0.3, -0.2, 0.8, 0.0, -0.5, 0.4, 0.1, 0.0];
            policy
        };
        let features = OneHot { n_states: 4 };
        let w = vec![0.7, -0.4, 1.1, 5.0];
        let mut rng = StdRng::seed_from_u64(4);

        let policy = start(features);
        let config = ActorCriticConfig {
            alpha_w: step,
            alpha_theta: step,
            lambda_w: 0.8,
            lambda_theta: 0.5,
            gamma,
        };
        let mut rec = Recorder {
            env: MdpEnv::new(small_episodic(), 0),
            first: Vec::new(),
            steps: Vec::new(),
        };
        let mut long_episodes = 0;
        for _ in 0..20 {
            let mut agent = ActorCritic::new(policy.clone(), features, config);
            agent.w.clone_from(&w);
            long_episodes += u32::from(agent.episode(&mut rec, &mut rng).steps > 3);
            let decays = (gamma * config.lambda_w, gamma * config.lambda_theta);
            let (critic, actor) = forward_view(&rec, &policy, &w, (gamma, 0.0), decays);
            assert_change(&agent.w, &w, step, &critic, "critic");
            assert_change(&agent.policy.theta, &policy.theta, step, &actor, "actor");
        }
        assert!(long_episodes > 0, "traces need episodes with several steps");

        // The continuing learner: no discount, and rewards relative to r̄ (fixed here).
        let o = |prob, next, reward| Outcome { prob, next, reward };
        let mut ring = FiniteMdp::new(4, 2);
        for s in 0..4 {
            ring.set(s, 0, vec![o(1.0, (s + 1) % 4, s as f64)]);
            ring.set(s, 1, vec![o(0.5, s, 1.0), o(0.5, (s + 2) % 4, -1.0)]);
        }
        let config = ContinuingConfig {
            alpha_w: step,
            alpha_theta: step,
            alpha_reward: 0.0,
            lambda_w: 0.8,
            lambda_theta: 0.5,
        };
        let mut rec = Recorder {
            env: MdpEnv::new(ring, 0),
            first: Vec::new(),
            steps: Vec::new(),
        };
        let mut agent = ContinuingActorCritic::new(policy.clone(), features, config);
        agent.w.clone_from(&w);
        agent.average_reward = 0.6;
        agent.run(&mut rec, 25, &mut rng);
        let (critic, actor) = forward_view(&rec, &policy, &w, (1.0, 0.6), (0.8, 0.5));
        assert_change(&agent.w, &w, step, &critic, "continuing critic");
        assert_change(
            &agent.policy.theta,
            &policy.theta,
            step,
            &actor,
            "continuing actor",
        );
    }

    #[test]
    fn without_traces_the_method_is_one_step_actor_critic() {
        let config = ActorCriticConfig {
            alpha_w: 0.1,
            alpha_theta: 0.05,
            lambda_w: 0.0,
            lambda_theta: 0.0,
            gamma: 0.9,
        };
        let features = OneHot { n_states: 4 };
        let learner = ActorCritic::new(LinearSoftmax::new(features, 2), features, config);
        let (mut one_step, mut traces) = (learner.clone(), learner);
        let mut env = MdpEnv::new(small_episodic(), 0);
        let (mut rng1, mut rng2) = (StdRng::seed_from_u64(3), StdRng::seed_from_u64(3));
        for _ in 0..200 {
            let a = one_step.one_step_episode(&mut env, &mut rng1);
            let b = traces.episode(&mut env, &mut rng2);
            assert_eq!(a, b);
        }
        assert!(one_step.w[0].abs() > 0.1, "nothing was learned");
        let pairs = one_step.w.iter().zip(&traces.w);
        for (a, b) in pairs.chain(one_step.policy.theta.iter().zip(&traces.policy.theta)) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
    }

    #[test]
    fn a_cut_off_episode_bootstraps_and_a_finished_one_does_not() {
        // One step of reward −x² from a truncated episode: δ = r + γ v̂(x') − v̂(x).
        let constant = Polynomial::new(&[(0.0, 1.0)], 0);
        let policy = GaussianPolicy::new(constant.clone(), constant.clone());
        let config = ActorCriticConfig {
            alpha_w: 1.0,
            alpha_theta: 0.0,
            lambda_w: 0.0,
            lambda_theta: 0.0,
            gamma: 0.5,
        };
        let mut rng = StdRng::seed_from_u64(0);
        let mut learner = ActorCritic::new(policy, constant.clone(), config);
        learner.w[0] = 10.0;
        let mut env = ScalarLqr::new(0.0, 1.0, 0.0, 1.0);
        env.max_steps = 1;
        let stats = learner.episode(&mut env, &mut rng);
        assert!(!stats.terminated);
        assert!((learner.w[0] - (stats.total_reward + 5.0)).abs() < 1e-12);

        // The same with a terminal state: no γ v̂(s').
        let mut m = FiniteMdp::new(2, 1);
        let finish = Outcome {
            prob: 1.0,
            next: 1,
            reward: 3.0,
        };
        m.set(0, 0, vec![finish]);
        m.set_terminal(1);
        let policy = LinearSoftmax::new(constant.clone(), 1);
        let mut learner = ActorCritic::new(policy, constant, config);
        learner.w[0] = 10.0;
        assert!(learner.episode(&mut MdpEnv::new(m, 0), &mut rng).terminated);
        assert!((learner.w[0] - 3.0).abs() < 1e-12);
    }

    fn plant() -> ScalarLqr {
        ScalarLqr::new(1.1, 0.5, 1.0, 0.5)
    }

    #[test]
    fn lqr_gain_solves_the_riccati_equation() {
        // Iterate the Riccati recursion of the discounted problem from p = 0.
        let env = plant();
        let gamma = 0.9;
        let (mut p, mut k) = (0.0, 0.0);
        for _ in 0..1000 {
            k = gamma * env.a * env.b * p / (env.r + gamma * env.b * env.b * p);
            p = env.q + env.r * k * k + gamma * (env.a - env.b * k).powi(2) * p;
        }
        assert!((env.optimal_gain(gamma) - k).abs() < 1e-12);
        assert!((env.cost(k, 0.0, gamma).0 - p).abs() < 1e-10);
    }

    #[test]
    fn lqr_edge_cases_have_finite_costs() {
        // No state cost: doing nothing is free, even though the plant is unstable.
        let free = ScalarLqr::new(1.2, 1.0, 0.0, 1.0);
        assert!(free.optimal_gain(0.9).abs() < 1e-15);
        assert_eq!(free.cost(0.0, 0.0, 0.9), (0.0, 0.0));
        // No discount: finite without noise, infinite with it.
        let plant = ScalarLqr::new(1.1, 0.5, 1.0, 0.5);
        let k = plant.optimal_gain(1.0);
        let (p, c) = plant.cost(k, 0.0, 1.0);
        assert!(p.is_finite() && c.abs() < 1e-15);
        let (dk, _) = plant.gradient(k, 0.0, 1.0);
        assert!(dk.abs() < 1e-9, "dJ/dk = {dk} at the optimum");
        assert!(plant.cost(k, 0.1, 1.0).1.is_infinite());
    }

    #[test]
    fn lqr_gain_approaches_the_continuous_time_regulator() {
        // ẋ = 0.7 x + 2 u with cost ∫ 3 x² + 0.5 u² dt, in small steps without discount.
        let m = |v: f64| Mat::from_fn(1, 1, |_, _| v);
        let (a, b, q, r) = (m(0.7), m(2.0), m(3.0), m(0.5));
        let want = skeg_lab_control::lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref())
            .expect("controllable")
            .k[(0, 0)];
        let dt = 1e-5;
        let env = ScalarLqr::new(1.0 + 0.7 * dt, 2.0 * dt, 3.0 * dt, 0.5 * dt);
        let got = env.optimal_gain(1.0);
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
    }

    #[test]
    fn lqr_gradient_matches_finite_differences_and_vanishes_at_the_optimum() {
        let mut env = plant();
        env.noise = 0.2;
        let (gamma, k, sigma, h) = (0.9, 0.7, 0.3, 1e-5);
        let (dk, ds) = env.gradient(k, sigma, gamma);
        let j = |k, sigma| env.objective(k, sigma, gamma);
        let fd_k = (j(k + h, sigma) - j(k - h, sigma)) / (2.0 * h);
        let fd_s = (j(k, sigma + h) - j(k, sigma - h)) / (2.0 * h);
        assert!((dk - fd_k).abs() < 1e-6, "{dk} vs {fd_k}");
        assert!((ds - fd_s).abs() < 1e-6, "{ds} vs {fd_s}");
        let (dk, _) = env.gradient(env.optimal_gain(gamma), sigma, gamma);
        assert!(dk.abs() < 1e-10, "gradient at the optimum: {dk}");
    }

    /// Features `1, x, x²`: the exact value of a linear policy is among them.
    fn quadratic() -> Polynomial {
        Polynomial::new(&[(0.0, 1.0)], 2)
    }

    /// Mean `θ₀ + θ₁ x` and a standard deviation that is the same everywhere.
    fn linear_gaussian() -> GaussianPolicy<Polynomial, Polynomial> {
        GaussianPolicy::new(
            Polynomial::new(&[(0.0, 1.0)], 1),
            Polynomial::new(&[(0.0, 1.0)], 0),
        )
    }

    #[test]
    fn with_an_exact_critic_the_mean_actor_step_is_the_policy_gradient() {
        let mut env = plant();
        env.max_steps = 40;
        let (gamma, k, sigma) = (0.8, 0.5, 0.5f64);
        let mut policy = linear_gaussian();
        policy.theta = vec![0.0, -k, sigma.ln()];
        let alpha = 1e-9; // so small that the policy stays put
        let config = ActorCriticConfig {
            alpha_w: 0.0,
            alpha_theta: alpha,
            lambda_w: 0.0,
            lambda_theta: 0.0,
            gamma,
        };
        let (p, c) = env.cost(k, sigma, gamma);
        let mut learner = ActorCritic::new(policy, quadratic(), config);
        learner.w = vec![-c, 0.0, -p];
        let before = learner.policy.theta.clone();
        let mut rng = StdRng::seed_from_u64(1);
        let episodes = 40_000;
        for _ in 0..episodes {
            learner.one_step_episode(&mut env, &mut rng);
        }
        let mean_step =
            |i: usize| (learner.policy.theta[i] - before[i]) / (alpha * f64::from(episodes));
        let (dk, ds) = env.gradient(k, sigma, gamma);
        // θ₁ = −k and θ₂ = ln σ.
        assert!(
            (mean_step(1) / -dk - 1.0).abs() < 0.05,
            "{} vs {}",
            mean_step(1),
            -dk
        );
        let want = sigma * ds;
        assert!(
            (mean_step(2) / want - 1.0).abs() < 0.05,
            "{} vs {want}",
            mean_step(2)
        );
    }

    #[test]
    fn gaussian_actor_learns_the_optimal_gain() {
        // An integrator: stable enough for the discounted cost of no control at all to
        // be finite. From a gain of infinite cost there is no gradient to follow.
        let gamma = 0.9;
        let mut env = ScalarLqr::new(1.0, 0.5, 1.0, 0.5);
        assert!(env.cost(0.0, 0.0, gamma).0.is_finite());
        assert!(plant().cost(0.0, 0.0, gamma).0.is_infinite());
        let best = env.optimal_gain(gamma);
        let config = ActorCriticConfig {
            alpha_w: 0.05,
            alpha_theta: 0.005,
            lambda_w: 0.5,
            lambda_theta: 0.5,
            gamma,
        };
        for seed in 0..3 {
            let mut policy = linear_gaussian();
            policy.theta[2] = 0.5f64.ln();
            let mut learner = ActorCritic::new(policy, quadratic(), config);
            let mut rng = StdRng::seed_from_u64(seed);
            for _ in 0..3000 {
                learner.episode(&mut env, &mut rng);
            }
            let theta = &learner.policy.theta;
            assert!((theta[1] + best).abs() < 0.05, "{theta:?}, best {best}");
            assert!(theta[0].abs() < 0.05, "the mean needs no offset: {theta:?}");
            assert!(theta[2].exp() < 0.1, "sigma did not shrink: {theta:?}");
        }
    }

    /// A machine that wears out: action 0 runs it (reward falls with wear, and it
    /// wears one step with probability 0.5), action 1 repairs it at a cost.
    fn machine() -> FiniteMdp {
        let o = |prob, next, reward| Outcome { prob, next, reward };
        let mut m = FiniteMdp::new(4, 2);
        for (s, reward) in [2.0, 1.5, 0.5, -1.0].into_iter().enumerate() {
            let worse = (s + 1).min(3);
            m.set(s, 0, vec![o(0.5, s, reward), o(0.5, worse, reward)]);
            m.set(s, 1, vec![o(1.0, 0, -1.0)]);
        }
        m
    }

    #[test]
    fn average_reward_of_a_two_state_chain() {
        // From 0 to 1 with probability 0.2, back with 0.6: μ = (3/4, 1/4).
        let o = |prob, next, reward| Outcome { prob, next, reward };
        let mut m = FiniteMdp::new(2, 1);
        m.set(0, 0, vec![o(0.2, 1, 1.0), o(0.8, 0, 1.0)]);
        m.set(1, 0, vec![o(0.6, 0, 5.0), o(0.4, 1, 5.0)]);
        let r = average_reward(&m, &TabularPolicy::uniform(2, 1));
        assert!((r - 2.0).abs() < 1e-12, "{r}");
    }

    #[test]
    fn continuing_actor_critic_approaches_the_best_average_reward() {
        let m = machine();
        let best = (0..16usize)
            .filter(|bits| bits & 0b1000 != 0) // repair at last, or it stays broken
            .map(|bits| {
                let actions: Vec<usize> = (0..4).map(|s| bits >> s & 1).collect();
                average_reward(&m, &TabularPolicy::deterministic(&actions, 2))
            })
            .fold(f64::NEG_INFINITY, f64::max);
        let features = OneHot { n_states: 4 };
        let config = ContinuingConfig {
            alpha_w: 0.05,
            alpha_theta: 0.02,
            alpha_reward: 0.005,
            lambda_w: 0.5,
            lambda_theta: 0.5,
        };
        for seed in 0..3 {
            let policy = LinearSoftmax::new(features, 2);
            let start = average_reward(&m, &table(&policy, 4, 2));
            let mut learner = ContinuingActorCritic::new(policy, features, config);
            let mut rng = StdRng::seed_from_u64(seed);
            learner.run(&mut MdpEnv::new(m.clone(), 0), 200_000, &mut rng);
            let end = average_reward(&m, &table(&learner.policy, 4, 2));
            assert!(
                end > best - 0.03 && start < best - 0.5,
                "seed {seed}: from {start:.3} to {end:.3}, best {best:.3}"
            );
            assert!((learner.average_reward - end).abs() < 0.15);
        }
    }
}
