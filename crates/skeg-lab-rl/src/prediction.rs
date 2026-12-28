//! On-policy prediction with linear function approximation (S&B Ch. 9).
//!
//! A table has one entry per state. Here the value is `v̂(s, w) = w · x(s)` with
//! fewer weights than states, so an update at one state also changes others, and no
//! `w` is right everywhere. The quality measure is the mean squared value error
//! `VE(w) = Σ μ(s) [v(s) − v̂(s, w)]²` ([`mean_squared_value_error`]), where `μ`
//! is the fraction of time spent in `s`.
//!
//! Every learner moves `v̂(sₜ)` toward a target `U` with `w += α [U − v̂(sₜ)] x(sₜ)`:
//!
//! | Function | Target `U` | Settles at |
//! |---|---|---|
//! | [`gradient_monte_carlo`] (§9.3) | the full return | the minimum of `VE` |
//! | [`semi_gradient_td`] (§9.3–9.4) | `n` rewards, then `v̂` | the TD fixed point (`n = 1`) |
//! | [`emphatic_td`] (§9.11) | the same, weighted by emphasis | depends on the interest |
//!
//! The TD target contains `w` itself, but the update does not differentiate through
//! it. That makes it a *semi*-gradient, and it stops at a slightly different place:
//! the `w` with `A w = b`, `A = E[xₜ (xₜ − γ xₜ₊₁)ᵀ]`, `b = E[rₜ₊₁ xₜ]`. [`Lstd`] (§9.8)
//! estimates `A⁻¹` and `b` from the data and solves for that point directly: no step
//! size and better use of the data, but `O(d²)` work per step instead of `O(d)`.
//!
//! [`Memory`] (§9.9–9.10) has no weights at all. It stores examples and averages
//! those near a query when it is asked.
//!
//! [`JumpWalk`] is the test problem, the 1000-state random walk of Example 9.1. It
//! is small enough to solve exactly as a [`RewardProcess`], so the true values, `μ`,
//! the TD fixed point and the best possible `w` are all known.

use std::collections::VecDeque;

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};
use skeg_lab_core::Mat;
use skeg_lab_core::linalg::{pinv, solve};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::features::{FeatureMap, FeatureVec, add_scaled, dot};

/// A linear state-value function `v̂(s, w) = w · x(s)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearValue<F> {
    /// The feature map `x`.
    pub features: F,
    /// The weights `w`.
    pub w: Vec<f64>,
}

impl<F: FeatureMap> LinearValue<F> {
    /// All weights zero.
    pub fn new(features: F) -> Self {
        let w = vec![0.0; features.dim()];
        Self { features, w }
    }

    /// `v̂(state, w)`.
    pub fn value(&self, state: &[f64]) -> f64 {
        dot(&self.w, &self.features.features(state))
    }

    /// The values of the states whose observations are `[0], [1], …, [n − 1]`.
    pub fn table(&self, n: usize) -> Vec<f64> {
        (0..n).map(|s| self.value(&[s as f64])).collect()
    }
}

/// `VE = Σ μ(s) [v(s) − v̂(s)]²` (S&B Eq. 9.1). The figures plot its square root.
///
/// # Panics
///
/// If the slices have different lengths.
pub fn mean_squared_value_error(estimate: &[f64], truth: &[f64], mu: &[f64]) -> f64 {
    assert!(
        estimate.len() == truth.len() && truth.len() == mu.len(),
        "one estimate, one true value and one weight per state"
    );
    estimate
        .iter()
        .zip(truth)
        .zip(mu)
        .map(|((e, v), m)| m * (v - e).powi(2))
        .sum()
}

/// Settings of the temporal-difference learners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TdConfig {
    /// Rewards per target. 1 is TD(0); at least the episode length is Monte Carlo.
    pub n: usize,
    /// Step size `α`. For features with about `k` ones, `1 / (τ k)` learns in about `τ` visits.
    pub alpha: f64,
    /// Discount `γ`.
    pub gamma: f64,
}

/// The last `n` steps that still wait for their target: features and reward.
///
/// This is the bookkeeping that n-step methods share, for state values here and for
/// action values in [`control`](crate::control).
#[derive(Debug)]
pub(crate) struct Window {
    n: usize,
    steps: VecDeque<(FeatureVec, f64)>,
}

impl Window {
    pub(crate) fn new(n: usize) -> Self {
        assert!(n > 0, "n must be at least 1");
        Self {
            n,
            steps: VecDeque::new(),
        }
    }

    /// Add the features at time `t` and the reward that followed.
    pub(crate) fn push(&mut self, x: FeatureVec, reward: f64) {
        self.steps.push_back((x, reward));
    }

    /// Whether the oldest step has its `n` rewards.
    pub(crate) fn is_full(&self) -> bool {
        self.steps.len() >= self.n
    }

    /// Remove the oldest step. Returns its features and its n-step TD error: the
    /// discounted rewards in the window, plus `bootstrap` discounted by the window's
    /// length, minus the current estimate.
    pub(crate) fn pop(
        &mut self,
        w: &[f64],
        bootstrap: f64,
        gamma: f64,
    ) -> Option<(FeatureVec, f64)> {
        // Backward, G ← r + γ G needs no powers of γ.
        let target = self
            .steps
            .iter()
            .rev()
            .fold(bootstrap, |g, (_, r)| r + gamma * g);
        let (x, _) = self.steps.pop_front()?;
        let delta = target - dot(w, &x);
        Some((x, delta))
    }
}

/// Gradient Monte Carlo prediction for one episode (S&B §9.3): record it, then move
/// `v̂(sₜ)` toward the return that followed, for `t = 0, 1, …`.
///
/// The return does not depend on `w`, so this is true stochastic gradient descent on
/// `VE`. If the episode was truncated, the missing tail is replaced by the current
/// estimate at the last state.
pub fn gradient_monte_carlo<E, F, R>(
    env: &mut E,
    v: &mut LinearValue<F>,
    mut policy: impl FnMut(&[f64]) -> usize,
    alpha: f64,
    gamma: f64,
    rng: &mut R,
) where
    E: DiscreteActions,
    F: FeatureMap,
    R: Rng + ?Sized,
{
    let mut obs = env.reset(rng);
    let mut episode = Vec::new();
    let mut g = loop {
        let step = env.step(policy(&obs));
        episode.push((v.features.features(&obs), step.reward));
        if step.done() {
            break if step.terminated {
                0.0
            } else {
                v.value(&step.observation)
            };
        }
        obs = step.observation;
    };
    // Turn the rewards into returns, back to front, then update front to back.
    for (_, r) in episode.iter_mut().rev() {
        g = *r + gamma * g;
        *r = g;
    }
    for (x, g) in &episode {
        let error = g - dot(&v.w, x);
        add_scaled(&mut v.w, alpha * error, x);
    }
}

/// n-step semi-gradient TD for one episode (S&B §9.3–9.4), updating online:
/// `w += α [G_{t:t+n} − v̂(sₜ, w)] x(sₜ)`, where the target adds `n` rewards and
/// bootstraps from `v̂(sₜ₊ₙ, w)`. `n = 1` is semi-gradient TD(0).
///
/// # Panics
///
/// If `cfg.n` is zero.
pub fn semi_gradient_td<E, F, R>(
    env: &mut E,
    v: &mut LinearValue<F>,
    policy: impl FnMut(&[f64]) -> usize,
    cfg: &TdConfig,
    rng: &mut R,
) where
    E: DiscreteActions,
    F: FeatureMap,
    R: Rng + ?Sized,
{
    weighted_td(env, v, policy, cfg, |_| 1.0, rng);
}

/// n-step semi-gradient TD with interest and emphasis for one episode (S&B §9.11).
///
/// `interest(s) ≥ 0` says how much an accurate value at `s` matters. The update at
/// time `t` is multiplied by the emphasis `Mₜ = Iₜ + γⁿ Mₜ₋ₙ`: a state also counts
/// when a state of interest `n` steps earlier bootstraps from it.
///
/// Interest 1 everywhere is *not* [`semi_gradient_td`]: the emphasis then still
/// grows along the episode.
///
/// # Panics
///
/// If `cfg.n` is zero.
pub fn emphatic_td<E, F, R>(
    env: &mut E,
    v: &mut LinearValue<F>,
    policy: impl FnMut(&[f64]) -> usize,
    cfg: &TdConfig,
    mut interest: impl FnMut(&[f64]) -> f64,
    rng: &mut R,
) where
    E: DiscreteActions,
    F: FeatureMap,
    R: Rng + ?Sized,
{
    let carry = cfg.gamma.powi(i32::try_from(cfg.n).unwrap_or(i32::MAX));
    // M of the last n steps; the front is n steps old once the queue is full.
    let mut emphasis: VecDeque<f64> = VecDeque::new();
    let weight = |obs: &[f64]| {
        let old = if emphasis.len() == cfg.n {
            emphasis.pop_front().unwrap_or(0.0)
        } else {
            0.0
        };
        let m = interest(obs) + carry * old;
        emphasis.push_back(m);
        m
    };
    weighted_td(env, v, policy, cfg, weight, rng);
}

/// n-step TD whose update at each visited state is multiplied by `weight(state)`,
/// called once per step in the order of the visits.
fn weighted_td<E, F, R>(
    env: &mut E,
    v: &mut LinearValue<F>,
    mut policy: impl FnMut(&[f64]) -> usize,
    cfg: &TdConfig,
    mut weight: impl FnMut(&[f64]) -> f64,
    rng: &mut R,
) where
    E: DiscreteActions,
    F: FeatureMap,
    R: Rng + ?Sized,
{
    let mut window = Window::new(cfg.n);
    let mut weights = VecDeque::new();
    let mut obs = env.reset(rng);
    loop {
        let step = env.step(policy(&obs));
        window.push(v.features.features(&obs), step.reward);
        weights.push_back(weight(&obs));
        let next = if step.terminated {
            FeatureVec::new()
        } else {
            v.features.features(&step.observation)
        };
        // One update per step; at the end, one for every step still waiting.
        while window.is_full() || step.done() {
            let bootstrap = dot(&v.w, &next);
            let Some((x, delta)) = window.pop(&v.w, bootstrap, cfg.gamma) else {
                return;
            };
            let m = weights.pop_front().unwrap_or(0.0);
            add_scaled(&mut v.w, cfg.alpha * m * delta, &x);
        }
        obs = step.observation;
    }
}

/// Least-squares TD (S&B §9.8): solve for the TD fixed point instead of walking there.
///
/// It keeps `b = Σ r x` and the inverse of `A = ε I + Σ x (x − γ x')ᵀ`. Each
/// transition adds a rank-one term to `A`, so the Sherman–Morrison formula updates
/// the inverse in `O(d²)`. The answer is `w = A⁻¹ b`.
///
/// `ε` is a ridge term that makes the first inverse exist. It replaces the step size
/// as the thing to choose, and it matters most at the start. LSTD never forgets,
/// which is a drawback when the policy changes.
#[derive(Clone, Debug, PartialEq)]
pub struct Lstd {
    dim: usize,
    gamma: f64,
    /// `A⁻¹`, row by row.
    inv_a: Vec<f64>,
    b: Vec<f64>,
}

impl Lstd {
    /// No data yet, for `dim` features.
    ///
    /// # Panics
    ///
    /// If `epsilon` is not positive.
    pub fn new(dim: usize, epsilon: f64, gamma: f64) -> Self {
        assert!(epsilon > 0.0, "LSTD needs epsilon > 0 to start");
        let mut inv_a = vec![0.0; dim * dim];
        for i in 0..dim {
            inv_a[i * dim + i] = 1.0 / epsilon;
        }
        Self {
            dim,
            gamma,
            inv_a,
            b: vec![0.0; dim],
        }
    }

    /// Add one transition: features `x`, the reward, and the features `next` of the
    /// state that followed (empty if it is terminal).
    pub fn update(&mut self, x: &[(usize, f64)], reward: f64, next: &[(usize, f64)]) {
        let d = self.dim;
        // Column A⁻¹ x and row (x − γ x')ᵀ A⁻¹.
        let col: Vec<f64> = self.inv_a.chunks_exact(d).map(|row| dot(row, x)).collect();
        let mut row = vec![0.0; d];
        for (scale, features) in [(1.0, x), (-self.gamma, next)] {
            for &(i, xi) in features {
                for (r, a) in row.iter_mut().zip(&self.inv_a[i * d..(i + 1) * d]) {
                    *r += scale * xi * a;
                }
            }
        }
        let denominator = 1.0 + dot(&row, x);
        for (a_row, c) in self.inv_a.chunks_exact_mut(d).zip(&col) {
            for (a, r) in a_row.iter_mut().zip(&row) {
                *a -= c * r / denominator;
            }
        }
        add_scaled(&mut self.b, reward, x);
    }

    /// Run one episode under `policy` and add all of its transitions.
    pub fn observe_episode<E, R>(
        &mut self,
        env: &mut E,
        features: &impl FeatureMap,
        mut policy: impl FnMut(&[f64]) -> usize,
        rng: &mut R,
    ) where
        E: DiscreteActions,
        R: Rng + ?Sized,
    {
        let mut obs = env.reset(rng);
        let mut x = features.features(&obs);
        loop {
            let step = env.step(policy(&obs));
            let next = if step.terminated {
                FeatureVec::new()
            } else {
                features.features(&step.observation)
            };
            self.update(&x, step.reward, &next);
            if step.done() {
                return;
            }
            x = next;
            obs = step.observation;
        }
    }

    /// The solution `w = A⁻¹ b` for the data so far.
    pub fn weights(&self) -> Vec<f64> {
        self.inv_a
            .chunks_exact(self.dim)
            .map(|row| row.iter().zip(&self.b).map(|(a, b)| a * b).sum())
            .collect()
    }
}

/// Stored `(state, target)` examples, averaged only when a value is asked for
/// (S&B §9.9–9.10).
///
/// There is no parametric form to be wrong about, and accuracy improves with every
/// example near the query. The cost is a search through the memory for each query.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Memory {
    examples: Vec<(Vec<f64>, f64)>,
}

impl Memory {
    /// Store one example.
    pub fn push(&mut self, state: &[f64], target: f64) {
        self.examples.push((state.to_vec(), target));
    }

    /// Number of examples.
    pub fn len(&self) -> usize {
        self.examples.len()
    }

    /// Whether nothing is stored yet.
    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    /// The mean target of the `k` examples nearest to `state` (Euclidean), or `None`
    /// if there are no examples or `k` is zero.
    pub fn nearest(&self, state: &[f64], k: usize) -> Option<f64> {
        let mut by_distance: Vec<(f64, f64)> = self
            .examples
            .iter()
            .map(|(s, target)| (squared_distance(s, state), *target))
            .collect();
        by_distance.sort_by(|a, b| a.0.total_cmp(&b.0));
        by_distance.truncate(k);
        let count = by_distance.len();
        (count > 0).then(|| by_distance.iter().map(|p| p.1).sum::<f64>() / count as f64)
    }

    /// The average of all targets, weighted by `kernel(state, example)`: how much an
    /// example says about the query. `None` if all weights are zero.
    pub fn kernel_average(
        &self,
        state: &[f64],
        kernel: impl Fn(&[f64], &[f64]) -> f64,
    ) -> Option<f64> {
        let (sum, total) = self
            .examples
            .iter()
            .fold((0.0, 0.0), |(sum, total), (s, target)| {
                let k = kernel(state, s);
                (sum + k * target, total + k)
            });
        (total > 0.0).then(|| sum / total)
    }
}

fn squared_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}

/// The Gaussian kernel `exp(−|a − b|² / 2 width²)`, for [`Memory::kernel_average`].
pub fn gaussian_kernel(width: f64) -> impl Fn(&[f64], &[f64]) -> f64 {
    move |a, b| (-squared_distance(a, b) / (2.0 * width * width)).exp()
}

/// An episodic Markov reward process with a known model: an environment together with
/// a fixed policy. Solving it gives the numbers that the learners should approach.
///
/// Only non-terminal states are listed. A row of `transitions` that sums to less than
/// 1 ends the episode with the rest of the probability. The observation of state `s`
/// is taken to be `[s]`.
#[derive(Clone, Debug)]
pub struct RewardProcess {
    /// `P(s' | s)` between non-terminal states.
    pub transitions: Mat,
    /// Expected reward on leaving each state.
    pub rewards: Vec<f64>,
    /// Probability that an episode starts in each state.
    pub start: Vec<f64>,
}

impl RewardProcess {
    /// Number of non-terminal states.
    pub fn len(&self) -> usize {
        self.rewards.len()
    }

    /// Whether there are no states.
    pub fn is_empty(&self) -> bool {
        self.rewards.is_empty()
    }

    /// The true values, from the Bellman equation `(I − γ P) v = r`.
    pub fn values(&self, gamma: f64) -> Vec<f64> {
        let system = self.identity() - scaled(&self.transitions, gamma);
        solve_vec(&system, &self.rewards)
    }

    /// The on-policy distribution `μ` (S&B §9.2): expected visits per episode,
    /// `η = h + Pᵀ η` with start distribution `h`, divided by their sum.
    pub fn state_distribution(&self) -> Vec<f64> {
        let system = self.identity() - self.transitions.transpose();
        let visits = solve_vec(&system, &self.start);
        let total: f64 = visits.iter().sum();
        visits.iter().map(|v| v / total).collect()
    }

    /// The weights where semi-gradient TD(0) settles (S&B Eq. 9.12): `w = A⁻¹ b` with
    /// `A = Xᵀ D (I − γ P) X` and `b = Xᵀ D r`. The rows of `X` are `x(s)`, and `D` has
    /// `μ` on its diagonal.
    ///
    /// With linearly dependent features the weights are not unique, and this returns
    /// the shortest; the values are the same for all of them.
    ///
    /// # Panics
    ///
    /// If the model contains numbers that are not finite.
    pub fn td_fixed_point(&self, features: &impl FeatureMap, gamma: f64) -> Vec<f64> {
        let x = self.design(features);
        let mu = self.state_distribution();
        let weighted = Mat::from_fn(x.nrows(), x.ncols(), |s, i| mu[s] * x[(s, i)]);
        let expected_next = &self.transitions * &x;
        let a = weighted.transpose() * (&x - scaled(&expected_next, gamma));
        let b = weighted.transpose() * column(&self.rewards);
        to_vec(&(pinv(a.as_ref()).expect("finite model") * b))
    }

    /// The weights with the smallest `VE`, where gradient Monte Carlo settles: least
    /// squares on the true values, weighted by `μ`.
    ///
    /// # Panics
    ///
    /// If the model contains numbers that are not finite.
    pub fn best_weights(&self, features: &impl FeatureMap, gamma: f64) -> Vec<f64> {
        let x = self.design(features);
        let mu = self.state_distribution();
        let v = self.values(gamma);
        let a = Mat::from_fn(x.nrows(), x.ncols(), |s, i| mu[s].sqrt() * x[(s, i)]);
        let b = Mat::from_fn(v.len(), 1, |s, _| mu[s].sqrt() * v[s]);
        to_vec(&(pinv(a.as_ref()).expect("finite model") * b))
    }

    fn identity(&self) -> Mat {
        Mat::identity(self.len(), self.len())
    }

    /// One row of features per state.
    fn design(&self, features: &impl FeatureMap) -> Mat {
        let mut x = Mat::zeros(self.len(), features.dim());
        for s in 0..self.len() {
            for (i, xi) in features.features(&[s as f64]) {
                x[(s, i)] = xi;
            }
        }
        x
    }
}

fn scaled(a: &Mat, factor: f64) -> Mat {
    Mat::from_fn(a.nrows(), a.ncols(), |i, j| factor * a[(i, j)])
}

fn column(v: &[f64]) -> Mat {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn to_vec(column: &Mat) -> Vec<f64> {
    column.col(0).iter().copied().collect()
}

fn solve_vec(a: &Mat, b: &[f64]) -> Vec<f64> {
    to_vec(&solve(a.as_ref(), column(b).as_ref()))
}

/// The random walk of S&B Example 9.1: `n` states in a row, and every step jumps to
/// one of the `reach` nearest states on the left or on the right, all equally likely.
///
/// Near an edge some of those states do not exist. Their probability goes to the
/// terminal on that side, so the closer to the edge, the likelier the end. Ending on
/// the left pays −1 and on the right +1. Episodes start in the middle, and the single
/// action has no effect.
///
/// States `0..n` are the non-terminal ones from left to right (the book counts from
/// 1), `n` is the left terminal and `n + 1` the right one. The observation is
/// `[state]`.
#[derive(Clone, Debug)]
pub struct JumpWalk {
    n: usize,
    reach: usize,
    rng: Xoshiro256PlusPlus,
    state: usize,
    done: bool,
}

impl JumpWalk {
    /// `n` states, with jumps of 1 to `reach`.
    ///
    /// # Panics
    ///
    /// If `n` or `reach` is zero.
    pub fn new(n: usize, reach: usize) -> Self {
        assert!(n > 0 && reach > 0, "a walk needs states and jumps");
        Self {
            n,
            reach,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            state: Self::start(n),
            done: true,
        }
    }

    /// The walk of Example 9.1: 1000 states, 100 neighbors on each side.
    pub fn thousand() -> Self {
        Self::new(1000, 100)
    }

    /// Number of non-terminal states.
    pub fn len(&self) -> usize {
        self.n
    }

    /// Always `false`: a walk has at least one state.
    pub fn is_empty(&self) -> bool {
        false
    }

    /// State 500 of 1000 in the book's count from 1.
    fn start(n: usize) -> usize {
        (n - 1) / 2
    }

    /// The exact model, from which the true values and `μ` follow.
    pub fn model(&self) -> RewardProcess {
        let p = 0.5 / self.reach as f64;
        // Probability of a jump past the edge when `inside` states lie before it.
        let exit = |inside: usize| p * self.reach.saturating_sub(inside) as f64;
        RewardProcess {
            transitions: Mat::from_fn(self.n, self.n, |i, j| {
                if i != j && i.abs_diff(j) <= self.reach {
                    p
                } else {
                    0.0
                }
            }),
            rewards: (0..self.n)
                .map(|s| exit(self.n - 1 - s) - exit(s))
                .collect(),
            start: (0..self.n)
                .map(|s| f64::from(u8::from(s == Self::start(self.n))))
                .collect(),
        }
    }
}

impl Environment for JumpWalk {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        1
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.state = Self::start(self.n);
        self.done = false;
        vec![self.state as f64]
    }

    /// The action is ignored.
    ///
    /// # Panics
    ///
    /// If the episode has ended.
    fn step(&mut self, _action: usize) -> Step {
        assert!(!self.done, "step called on a finished episode; call reset");
        let jump = self.rng.random_range(1..=self.reach);
        let (next, reward) = if self.rng.random_bool(0.5) {
            let s = self.state + jump;
            if s < self.n {
                (s, 0.0)
            } else {
                (self.n + 1, 1.0)
            }
        } else {
            self.state
                .checked_sub(jump)
                .map_or((self.n, -1.0), |s| (s, 0.0))
        };
        self.state = next;
        self.done = next >= self.n;
        Step {
            observation: vec![next as f64],
            reward,
            terminated: self.done,
            truncated: false,
        }
    }
}

impl DiscreteActions for JumpWalk {
    fn num_actions(&self) -> usize {
        1
    }
}

impl DiscreteStates for JumpWalk {
    fn num_states(&self) -> usize {
        self.n + 2
    }

    fn state(&self) -> usize {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;
    use crate::features::{Aggregation, OneHot};
    use crate::random_walk::RandomWalk;
    use crate::td::n_step_td;

    fn assert_close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!((a - b).abs() < tol, "entry {i}: {a} vs {b}");
        }
    }

    /// A small walk with five groups. The groups are wide and the discount is well
    /// below 1, so the TD fixed point and the best fit are far apart.
    const GAMMA: f64 = 0.9;
    fn small() -> (JumpWalk, Aggregation) {
        let groups = Aggregation {
            lo: 0.0,
            hi: 50.0,
            groups: 5,
        };
        (JumpWalk::new(50, 5), groups)
    }

    /// Weights averaged over the second half of training, which removes most of the
    /// noise that a constant step size leaves.
    fn averaged(episodes: usize, mut learn: impl FnMut(&mut LinearValue<Aggregation>)) -> Vec<f64> {
        let mut v = LinearValue::new(small().1);
        let mut sum = vec![0.0; v.w.len()];
        for episode in 0..episodes {
            learn(&mut v);
            if episode >= episodes / 2 {
                sum.iter_mut().zip(&v.w).for_each(|(s, w)| *s += w);
            }
        }
        sum.iter()
            .map(|s| s / (episodes - episodes / 2) as f64)
            .collect()
    }

    #[test]
    fn single_step_jumps_give_the_ordinary_random_walk() {
        let truth = RandomWalk::nineteen().true_values();
        assert_close(&JumpWalk::new(19, 1).model().values(1.0), &truth, 1e-12);
    }

    #[test]
    fn the_thousand_state_model_matches_simulation() {
        let mut walk = JumpWalk::thousand();
        let model = walk.model();
        let v = model.values(1.0);
        let mu = model.state_distribution();
        // Mirror image, except that 1000 states have no middle one.
        for s in 0..1000 {
            assert!((v[s] + v[999 - s]).abs() < 1e-9);
        }
        assert!((mu.iter().sum::<f64>() - 1.0).abs() < 1e-12);

        let mut rng = StdRng::seed_from_u64(0);
        let mut visits = [0.0; 10];
        let (mut total, mut wins) = (0.0, 0.0);
        let episodes = 20_000;
        for _ in 0..episodes {
            walk.reset(&mut rng);
            loop {
                visits[walk.state() / 100] += 1.0;
                total += 1.0;
                let step = walk.step(0);
                if step.done() {
                    wins += step.reward;
                    break;
                }
            }
        }
        // The standard error of the mean return is 0.007.
        assert!((wins / f64::from(episodes) - v[499]).abs() < 0.025);
        for (k, count) in visits.iter().enumerate() {
            let exact: f64 = mu[k * 100..(k + 1) * 100].iter().sum();
            assert!((count / total - exact).abs() < 0.004, "group {k}");
        }
    }

    #[test]
    fn td_and_lstd_reach_the_td_fixed_point() {
        let (mut walk, groups) = small();
        let model = walk.model();
        let fixed = model.td_fixed_point(&groups, GAMMA);
        let best = model.best_weights(&groups, GAMMA);
        // The test means nothing if the two solutions are the same.
        assert!((fixed[0] - best[0]).abs() > 0.05, "{fixed:?} vs {best:?}");

        let cfg = TdConfig {
            n: 1,
            alpha: 0.005,
            gamma: GAMMA,
        };
        let mut rng = StdRng::seed_from_u64(1);
        let td = averaged(20_000, |v| {
            semi_gradient_td(&mut walk, v, |_| 0, &cfg, &mut rng);
        });
        assert_close(&td, &fixed, 0.01);

        let mut lstd = Lstd::new(5, 0.01, GAMMA);
        for _ in 0..10_000 {
            lstd.observe_episode(&mut walk, &groups, |_| 0, &mut rng);
        }
        assert_close(&lstd.weights(), &fixed, 0.01);
    }

    #[test]
    fn gradient_monte_carlo_reaches_the_smallest_value_error() {
        let (mut walk, groups) = small();
        let best = walk.model().best_weights(&groups, GAMMA);
        let mut rng = StdRng::seed_from_u64(2);
        let mc = averaged(20_000, |v| {
            gradient_monte_carlo(&mut walk, v, |_| 0, 0.002, GAMMA, &mut rng);
        });
        assert_close(&mc, &best, 0.01);
    }

    #[test]
    fn the_best_weights_cannot_be_improved() {
        let (walk, groups) = small();
        let model = walk.model();
        let (truth, mu) = (model.values(1.0), model.state_distribution());
        let mut v = LinearValue::new(groups);
        v.w = model.best_weights(&groups, 1.0);
        let least = mean_squared_value_error(&v.table(50), &truth, &mu);
        for i in 0..5 {
            for step in [-1e-3, 1e-3] {
                let mut other = v.clone();
                other.w[i] += step;
                assert!(mean_squared_value_error(&other.table(50), &truth, &mu) > least);
            }
        }
    }

    #[test]
    fn one_hot_features_reproduce_tabular_n_step_td() {
        for n in [1, 4, 1000] {
            let mut env = RandomWalk::nineteen();
            let mut table = vec![0.0; 21];
            let mut v = LinearValue::new(OneHot { n_states: 21 });
            let cfg = TdConfig {
                n,
                alpha: 0.3,
                gamma: 0.95,
            };
            for seed in 0..20 {
                let mut rng = StdRng::seed_from_u64(seed);
                n_step_td(&mut env, &mut table, |_| 0, n, 0.3, 0.95, &mut rng);
                let mut rng = StdRng::seed_from_u64(seed);
                semi_gradient_td(&mut env, &mut v, |_| 0, &cfg, &mut rng);
            }
            assert_close(&v.w, &table, 1e-12);
        }
    }

    #[test]
    fn a_window_longer_than_the_episode_is_monte_carlo() {
        let (mut walk, groups) = small();
        let mut mc = LinearValue::new(groups);
        let mut td = LinearValue::new(groups);
        let cfg = TdConfig {
            n: 100_000,
            alpha: 0.05,
            gamma: GAMMA,
        };
        for seed in 0..20 {
            let mut rng = StdRng::seed_from_u64(seed);
            gradient_monte_carlo(&mut walk, &mut mc, |_| 0, 0.05, GAMMA, &mut rng);
            let mut rng = StdRng::seed_from_u64(seed);
            semi_gradient_td(&mut walk, &mut td, |_| 0, &cfg, &mut rng);
        }
        assert_close(&td.w, &mc.w, 1e-12);
    }

    #[test]
    fn sherman_morrison_matches_a_direct_solve() {
        let mut rng = StdRng::seed_from_u64(3);
        let d = 6;
        let mut lstd = Lstd::new(d, 0.5, 0.8);
        let mut a = Mat::from_fn(d, d, |i, j| if i == j { 0.5 } else { 0.0 });
        let mut b = vec![0.0; d];
        for _ in 0..40 {
            let mut draw = || -> Vec<f64> { (0..d).map(|_| rng.random_range(-1.0..1.0)).collect() };
            let (x, next) = (draw(), draw());
            let reward = x[0] - next[1];
            let sparse = |x: &[f64]| -> FeatureVec { x.iter().copied().enumerate().collect() };
            lstd.update(&sparse(&x), reward, &sparse(&next));
            for i in 0..d {
                b[i] += reward * x[i];
                for j in 0..d {
                    a[(i, j)] += x[i] * (x[j] - 0.8 * next[j]);
                }
            }
        }
        assert_close(&lstd.weights(), &solve_vec(&a, &b), 1e-9);
    }

    /// Four states in a row, reward 1 per step, then the end: values 4, 3, 2, 1.
    struct Chain(usize);

    impl Environment for Chain {
        type Action = usize;
        fn observation_dim(&self) -> usize {
            1
        }
        fn reset<R: Rng + ?Sized>(&mut self, _rng: &mut R) -> Vec<f64> {
            self.0 = 0;
            vec![0.0]
        }
        fn step(&mut self, _action: usize) -> Step {
            self.0 += 1;
            Step {
                observation: vec![self.0 as f64],
                reward: 1.0,
                terminated: self.0 == 4,
                truncated: false,
            }
        }
    }

    impl DiscreteActions for Chain {
        fn num_actions(&self) -> usize {
            1
        }
    }

    #[test]
    fn interest_moves_the_accuracy_to_where_it_is_wanted() {
        // S&B Example 9.4: two weights for four states. Without interest each weight
        // is the mean of its pair. With all interest in the first state, two-step
        // TD gets that state exactly right.
        let mut rng = StdRng::seed_from_u64(0);
        let pairs = Aggregation {
            lo: 0.0,
            hi: 4.0,
            groups: 2,
        };
        let cfg = TdConfig {
            n: 2,
            alpha: 0.01,
            gamma: 1.0,
        };
        let mut plain = LinearValue::new(pairs);
        let mut emphatic = LinearValue::new(pairs);
        for _ in 0..5000 {
            semi_gradient_td(&mut Chain(0), &mut plain, |_| 0, &cfg, &mut rng);
            emphatic_td(
                &mut Chain(0),
                &mut emphatic,
                |_| 0,
                &cfg,
                |s| if s[0] < 0.5 { 1.0 } else { 0.0 },
                &mut rng,
            );
        }
        // Updating the pair in turn favors the later state by α/2 per step.
        assert_close(&plain.w, &[3.5, 1.5], 0.01);
        assert_close(&emphatic.w, &[4.0, 2.0], 1e-9);
    }

    #[test]
    fn a_kernel_of_shared_features_averages_the_group() {
        // The dot product of aggregation features is 1 within a group and 0 outside.
        let groups = small().1;
        let mut memory = Memory::default();
        for (s, target) in [(1.0, 2.0), (8.0, 4.0), (12.0, 100.0)] {
            memory.push(&[s], target);
        }
        let shared = |a: &[f64], b: &[f64]| {
            let (a, b) = (groups.features(a), groups.features(b));
            f64::from(u8::from(a[0].0 == b[0].0))
        };
        assert_eq!(memory.kernel_average(&[5.0], shared), Some(3.0));
        assert_eq!(memory.kernel_average(&[45.0], shared), None);
        // A narrow kernel looks only at the nearest example, a wide one at all of them.
        let narrow = memory.kernel_average(&[8.2], gaussian_kernel(0.1)).unwrap();
        let wide = memory.kernel_average(&[8.2], gaussian_kernel(1e6)).unwrap();
        assert!((narrow - 4.0).abs() < 1e-9 && (wide - 106.0 / 3.0).abs() < 1e-6);
        assert_eq!(memory.nearest(&[8.2], 1), Some(4.0));
        assert_eq!(memory.nearest(&[2.0], 2), Some(3.0));
        assert_eq!(Memory::default().nearest(&[0.0], 1), None);
    }
}
