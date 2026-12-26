//! Monte Carlo prediction and control, on- and off-policy (S&B Ch. 5).
//!
//! Monte Carlo methods learn from whole episodes. The value of a state is an
//! expected return, so the average of the returns seen after visiting it is an
//! estimate that needs no model and does not lean on any other estimate.
//!
//! **Prediction.** [`McPrediction`] averages returns after the first visit to a
//! state in each episode, or after every visit (§5.1).
//!
//! **Control.** Averaging returns per state–action pair and acting greedily on the
//! averages improves the policy, but only if every pair keeps being tried. The
//! three controllers differ in how they arrange that:
//!
//! | Function | Exploration | Policy learned |
//! |---|---|---|
//! | [`monte_carlo_es`] (§5.3) | episodes start in a random pair | greedy |
//! | [`on_policy_mc_control`] (§5.4) | the policy itself is ε-greedy | ε-greedy |
//! | [`off_policy_mc_control`] (§5.7) | a separate behavior policy | greedy |
//!
//! [`monte_carlo_control`](crate::monte_carlo_control) is a fourth: every-visit
//! updates with a constant step size, for problems that change over time.
//!
//! **Off-policy learning** (§5.5) evaluates a *target* policy `π` on episodes made
//! by a *behavior* policy `b`. Returns under `b` have the wrong expectation;
//! multiplying each by the importance-sampling ratio
//! `ρ = Π π(aₖ | sₖ) / b(aₖ | sₖ)`, over the actions taken from the visit to the
//! end, corrects it. [`Estimator`] lists the ways to do that, which trade bias
//! against variance.
//!
//! **Episodes cut off by a time limit** have no complete return. All methods here
//! then add the discounted current estimate of the last state's value to the last
//! reward, instead of pretending that the state is terminal.

use rand::{Rng, RngExt};

use crate::env::{DiscreteActions, DiscreteStates};
use crate::policy::{TabularPolicy, epsilon_greedy_probs};
use crate::tabular::{QTable, Training, epsilon_greedy};

/// An environment whose episodes can begin in a state of the caller's choice.
///
/// Exploring starts need this, and so does estimating the value of one particular
/// state (S&B Example 5.4).
pub trait ChosenStarts: DiscreteStates {
    /// The states in which a decision is made, i.e. the possible starts.
    fn start_states(&self) -> Vec<usize>;

    /// Begin a new episode in `state` and return its observation. Like
    /// [`reset`](crate::Environment::reset) in every other respect.
    ///
    /// # Panics
    ///
    /// Implementations panic if `state` is not a valid start.
    fn reset_to<R: Rng + ?Sized>(&mut self, state: usize, rng: &mut R) -> Vec<f64>;
}

/// One recorded episode: `s₀, a₀, r₁, s₁, …, r_T, s_T`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Episode {
    /// `s₀ … s_T`, one more than there are actions.
    pub states: Vec<usize>,
    /// `a₀ … a_{T−1}`.
    pub actions: Vec<usize>,
    /// `r₁ … r_T`.
    pub rewards: Vec<f64>,
    /// Whether `s_T` is terminal, as opposed to cut off by a time limit.
    pub terminated: bool,
}

impl Episode {
    /// Reset `env` and follow `policy` to the end of the episode.
    pub fn generate<E, R>(env: &mut E, policy: &TabularPolicy, rng: &mut R) -> Self
    where
        E: DiscreteStates + DiscreteActions,
        R: Rng + ?Sized,
    {
        env.reset(rng);
        Self::play(env, |s| policy.sample(s, rng))
    }

    /// Like [`generate`](Self::generate), but begin in state `start`.
    pub fn generate_from<E, R>(
        env: &mut E,
        start: usize,
        policy: &TabularPolicy,
        rng: &mut R,
    ) -> Self
    where
        E: ChosenStarts + DiscreteActions,
        R: Rng + ?Sized,
    {
        env.reset_to(start, rng);
        Self::play(env, |s| policy.sample(s, rng))
    }

    /// Act by `choose` from the current state of `env`, which must have been reset.
    pub fn play<E>(env: &mut E, mut choose: impl FnMut(usize) -> usize) -> Self
    where
        E: DiscreteStates + DiscreteActions,
    {
        let mut episode = Self {
            states: vec![env.state()],
            ..Self::default()
        };
        loop {
            let action = choose(env.state());
            let step = env.step(action);
            episode.states.push(env.state());
            episode.actions.push(action);
            episode.rewards.push(step.reward);
            if step.done() {
                episode.terminated = step.terminated;
                return episode;
            }
        }
    }

    /// Number of steps `T`.
    pub fn len(&self) -> usize {
        self.actions.len()
    }

    /// Whether no action was taken.
    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }

    /// `r₁ + … + r_T`, undiscounted.
    pub fn total_reward(&self) -> f64 {
        self.rewards.iter().sum()
    }

    /// The steps from last to first, as `(t, reward)`. The last reward of a
    /// truncated episode carries `gamma * tail`, with `tail` the value of `s_T`.
    fn backward(&self, gamma: f64, tail: f64) -> impl Iterator<Item = (usize, f64)> + '_ {
        let last = self.len().saturating_sub(1);
        let extra = if self.terminated { 0.0 } else { gamma * tail };
        self.rewards
            .iter()
            .enumerate()
            .rev()
            .map(move |(t, &r)| (t, if t == last { r + extra } else { r }))
    }

    /// For every step, whether it is the first with its `key(s, a)`.
    fn first_visits(&self, n_keys: usize, key: impl Fn(usize, usize) -> usize) -> Vec<bool> {
        let mut seen = vec![false; n_keys];
        self.states
            .iter()
            .zip(&self.actions)
            .map(|(&s, &a)| !std::mem::replace(&mut seen[key(s, a)], true))
            .collect()
    }

    fn last_state(&self) -> usize {
        self.states[self.len()]
    }
}

/// Which visits to a state within one episode count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visits {
    /// Only the first. The returns averaged for a state are then independent, so
    /// the estimate is unbiased.
    First,
    /// All of them. More data per episode, but returns from one episode overlap,
    /// which makes the estimate biased for any finite number of episodes.
    Every,
}

/// Monte Carlo prediction of `V^π` by averaging returns (S&B §5.1).
///
/// Feed it episodes generated by the policy to evaluate.
#[derive(Clone, Debug)]
pub struct McPrediction {
    visits: Visits,
    gamma: f64,
    values: Vec<f64>,
    counts: Vec<u64>,
}

impl McPrediction {
    /// An estimator for `n_states` states that has seen no data; all values are 0.
    ///
    /// # Panics
    ///
    /// If `gamma` is outside `[0, 1]`.
    pub fn new(n_states: usize, visits: Visits, gamma: f64) -> Self {
        assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
        Self {
            visits,
            gamma,
            values: vec![0.0; n_states],
            counts: vec![0; n_states],
        }
    }

    /// Fold in one episode: `V(sₜ) += (Gₜ − V(sₜ)) / N(sₜ)` for each counted visit.
    pub fn update(&mut self, episode: &Episode) {
        let first = episode.first_visits(self.values.len(), |s, _| s);
        let tail = self.values[episode.last_state()];
        let mut g = 0.0;
        for (t, r) in episode.backward(self.gamma, tail) {
            g = r + self.gamma * g;
            if self.visits == Visits::Every || first[t] {
                let s = episode.states[t];
                self.counts[s] += 1;
                self.values[s] += (g - self.values[s]) / self.counts[s] as f64;
            }
        }
    }

    /// The estimates `V(s)`; 0 for states never visited.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Number of returns averaged for each state.
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }
}

/// How returns made by the behavior policy are turned into an estimate for the
/// target policy.
///
/// Every estimator is a ratio of two sums over visits, `V = Σ x / Σ w`. Below, `G`
/// is the return from the visit on, and `ρ_k` is the ratio over the actions from
/// the visit up to and including the one that earned the `k`-th reward after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Estimator {
    /// `x = ρ G`, `w = 1` (§5.5). Unbiased (first visit), but one huge ratio can
    /// dominate the average, and the variance can be infinite (Example 5.5).
    Ordinary,
    /// `x = ρ G`, `w = ρ` (§5.5). Biased, though the bias vanishes with more data.
    /// No single return gets a weight above 1, so the variance is much smaller.
    Weighted,
    /// `x = Σ γᵏ⁻¹ ρ_k r_k`, `w = 1` (§5.9). A reward cannot depend on later
    /// actions, so their ratios have expectation 1 and only add variance. Leaving
    /// them out keeps the estimator unbiased.
    PerDecision,
    /// Discounting-aware, `w = 1` (§5.8). Discounting is read as ending the return
    /// with probability `1 − γ` after every step. Each partial return then needs
    /// only the ratios of the steps it covers. With `γ = 1` this is
    /// [`Ordinary`](Self::Ordinary).
    DiscountingOrdinary,
    /// The same partial returns, normalized by the sum of their own weights (§5.8).
    /// With `γ = 1` this is [`Weighted`](Self::Weighted).
    DiscountingWeighted,
}

/// What must be known about the rest of an episode to form every estimator's terms
/// one step earlier. All of it obeys one-step backward recursions, so an episode of
/// length `T` costs `O(T)`, although the partial returns of §5.8 are a double sum.
#[derive(Clone, Copy, Debug)]
struct Suffix {
    /// Return `G`.
    g: f64,
    /// Full ratio `ρ_{t:T−1}`.
    rho: f64,
    /// Per-decision return `Σ γᵏ⁻¹ ρ_k r_k`.
    per_decision: f64,
    /// Total weight of the partial returns:
    /// `(1−γ) Σ_h γ^{h−t−1} ρ_{t:h−1} + γ^{T−t−1} ρ_{t:T−1}`.
    partial_weight: f64,
    /// The flat (undiscounted) partial returns, summed with those weights.
    partial: f64,
}

impl Suffix {
    /// After the last step: no reward to come, and an empty product of ratios.
    const END: Self = Self {
        g: 0.0,
        rho: 1.0,
        per_decision: 0.0,
        partial_weight: 1.0,
        partial: 0.0,
    };

    /// Prepend a step with ratio `rho` and reward `r`.
    fn prepend(self, rho: f64, r: f64, gamma: f64) -> Self {
        let partial_weight = rho * (1.0 - gamma + gamma * self.partial_weight);
        Self {
            g: r + gamma * self.g,
            rho: rho * self.rho,
            per_decision: rho * (r + gamma * self.per_decision),
            partial_weight,
            // `r` belongs to every partial return that starts here.
            partial: partial_weight * r + rho * gamma * self.partial,
        }
    }

    /// The visit's contribution `(x, w)`.
    fn terms(self, estimator: Estimator) -> (f64, f64) {
        match estimator {
            Estimator::Ordinary => (self.rho * self.g, 1.0),
            Estimator::Weighted => (self.rho * self.g, self.rho),
            Estimator::PerDecision => (self.per_decision, 1.0),
            Estimator::DiscountingOrdinary => (self.partial, 1.0),
            Estimator::DiscountingWeighted => (self.partial, self.partial_weight),
        }
    }
}

/// Fold `(x, w)` into the running ratio `value = Σ x / Σ w` with `total = Σ w`.
/// A visit of zero weight says nothing and changes nothing.
fn accumulate(value: &mut f64, total: &mut f64, (x, w): (f64, f64)) {
    if w > 0.0 {
        *total += w;
        *value += (x - w * *value) / *total;
    }
}

/// `π(a | s) / b(a | s)`.
///
/// # Panics
///
/// If `b` gives probability 0 to an action that was taken.
fn ratio(target: &TabularPolicy, behavior: &TabularPolicy, s: usize, a: usize) -> f64 {
    let b = behavior.prob(s, a);
    assert!(
        b > 0.0,
        "the behavior policy never takes action {a} in state {s}"
    );
    target.prob(s, a) / b
}

/// Off-policy prediction of the state values `V^π` (S&B §5.5–5.9).
///
/// Holds one running weighted average per state, updated incrementally as in §5.6:
/// `C(s) += w`, `V(s) += (x − w V(s)) / C(s)`, with the terms of an [`Estimator`].
#[derive(Clone, Debug)]
pub struct OffPolicyPrediction {
    estimator: Estimator,
    visits: Visits,
    gamma: f64,
    values: Vec<f64>,
    weights: Vec<f64>,
}

impl OffPolicyPrediction {
    /// An estimator for `n_states` states that has seen no data; all values are 0.
    ///
    /// # Panics
    ///
    /// If `gamma` is outside `[0, 1]`.
    pub fn new(n_states: usize, estimator: Estimator, visits: Visits, gamma: f64) -> Self {
        assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
        Self {
            estimator,
            visits,
            gamma,
            values: vec![0.0; n_states],
            weights: vec![0.0; n_states],
        }
    }

    /// Fold in one episode generated by `behavior`.
    ///
    /// # Panics
    ///
    /// If the episode has an action that `behavior` never takes.
    pub fn update(&mut self, episode: &Episode, target: &TabularPolicy, behavior: &TabularPolicy) {
        let first = episode.first_visits(self.values.len(), |s, _| s);
        let tail = self.values[episode.last_state()];
        let mut suffix = Suffix::END;
        for (t, r) in episode.backward(self.gamma, tail) {
            let (s, a) = (episode.states[t], episode.actions[t]);
            suffix = suffix.prepend(ratio(target, behavior, s, a), r, self.gamma);
            if self.visits == Visits::Every || first[t] {
                accumulate(
                    &mut self.values[s],
                    &mut self.weights[s],
                    suffix.terms(self.estimator),
                );
            }
        }
    }

    /// The estimates `V(s)`; 0 for states without data.
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Off-policy prediction of the action values `Q^π` (S&B §5.6).
///
/// Like [`OffPolicyPrediction`], except that the action of the visit itself is
/// given, so its probability does not enter the ratio.
#[derive(Clone, Debug)]
pub struct OffPolicyActionValues {
    estimator: Estimator,
    visits: Visits,
    gamma: f64,
    q: QTable,
    weights: QTable,
}

impl OffPolicyActionValues {
    /// An estimator that has seen no data; every `Q(s, a)` is `q_init` until its
    /// first return replaces it.
    ///
    /// # Panics
    ///
    /// If `gamma` is outside `[0, 1]`.
    pub fn new(
        n_states: usize,
        n_actions: usize,
        estimator: Estimator,
        visits: Visits,
        gamma: f64,
        q_init: f64,
    ) -> Self {
        assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
        Self {
            estimator,
            visits,
            gamma,
            q: QTable::new(n_states, n_actions, q_init),
            weights: QTable::new(n_states, n_actions, 0.0),
        }
    }

    /// Fold in one episode generated by `behavior`.
    ///
    /// # Panics
    ///
    /// If the episode has an action that `behavior` never takes.
    pub fn update(&mut self, episode: &Episode, target: &TabularPolicy, behavior: &TabularPolicy) {
        let n_a = self.q.num_actions();
        let first = episode.first_visits(self.q.num_states() * n_a, |s, a| s * n_a + a);
        let end = episode.last_state();
        let tail = expected_value(&self.q, target.row(end), end);
        let mut suffix = Suffix::END;
        for (t, r) in episode.backward(self.gamma, tail) {
            let (s, a) = (episode.states[t], episode.actions[t]);
            if self.visits == Visits::Every || first[t] {
                accumulate(
                    self.q.get_mut(s, a),
                    self.weights.get_mut(s, a),
                    suffix.prepend(1.0, r, self.gamma).terms(self.estimator),
                );
            }
            suffix = suffix.prepend(ratio(target, behavior, s, a), r, self.gamma);
        }
    }

    /// The estimates `Q(s, a)`.
    pub fn q(&self) -> &QTable {
        &self.q
    }
}

/// `Σₐ π(a | s) Q(s, a)`.
fn expected_value(q: &QTable, probs: &[f64], s: usize) -> f64 {
    q.row(s).iter().zip(probs).map(|(q, p)| q * p).sum()
}

/// Settings shared by the Monte Carlo controllers. There is no step size: every
/// `Q(s, a)` is an average of returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct McControlConfig {
    /// Number of training episodes.
    pub episodes: usize,
    /// Discount `γ`.
    pub gamma: f64,
    /// Value of `Q(s, a)` before its first return, which replaces it entirely. It
    /// still matters: above any achievable return it sends the greedy policy to
    /// untried actions, below any achievable return it keeps to tried ones.
    pub q_init: f64,
}

impl Default for McControlConfig {
    fn default() -> Self {
        Self {
            episodes: 10_000,
            gamma: 1.0,
            q_init: 0.0,
        }
    }
}

/// What a Monte Carlo controller returns.
#[derive(Clone, Debug)]
pub struct McControl {
    /// The learned action values, with the return and length of each episode.
    pub training: Training,
    /// The learned deterministic policy, one action per state. In states without
    /// data it is the initial policy.
    pub policy: Vec<usize>,
}

/// Running averages of returns per state–action pair.
struct ActionAverages {
    q: QTable,
    counts: Vec<u64>,
    returns: Vec<f64>,
    lengths: Vec<usize>,
}

impl ActionAverages {
    fn new(n_states: usize, n_actions: usize, cfg: &McControlConfig) -> Self {
        assert!((0.0..=1.0).contains(&cfg.gamma), "gamma must be in [0, 1]");
        Self {
            q: QTable::new(n_states, n_actions, cfg.q_init),
            counts: vec![0; n_states * n_actions],
            returns: Vec::with_capacity(cfg.episodes),
            lengths: Vec::with_capacity(cfg.episodes),
        }
    }

    /// First-visit update; `tail` is the value of the last state if truncated.
    fn update(&mut self, episode: &Episode, gamma: f64, tail: f64) {
        let n_a = self.q.num_actions();
        let first = episode.first_visits(self.counts.len(), |s, a| s * n_a + a);
        let mut g = 0.0;
        for (t, r) in episode.backward(gamma, tail) {
            g = r + gamma * g;
            if first[t] {
                let (s, a) = (episode.states[t], episode.actions[t]);
                let n = &mut self.counts[s * n_a + a];
                *n += 1;
                let entry = self.q.get_mut(s, a);
                *entry += (g - *entry) / *n as f64;
            }
        }
        self.returns.push(episode.total_reward());
        self.lengths.push(episode.len());
    }

    fn finish(self, policy: Vec<usize>) -> McControl {
        McControl {
            training: Training {
                q: self.q,
                returns: self.returns,
                lengths: self.lengths,
            },
            policy,
        }
    }
}

/// Monte Carlo control with exploring starts (S&B §5.3).
///
/// Each episode starts in a uniformly random decision state with a uniformly random
/// action and then follows the current deterministic policy. Afterwards the policy
/// becomes greedy in the states that were visited. `initial_policy` is followed in
/// a state until the first visit to it.
///
/// Returns from all episodes count equally, also those of early, poor policies.
/// That is why the values approach the optimal ones slowly where the policy
/// changed late.
///
/// # Panics
///
/// If `initial_policy` does not have one action per state, or `gamma` is outside
/// `[0, 1]`.
pub fn monte_carlo_es<E, R>(
    env: &mut E,
    initial_policy: &[usize],
    cfg: &McControlConfig,
    rng: &mut R,
) -> McControl
where
    E: ChosenStarts + DiscreteActions,
    R: Rng + ?Sized,
{
    assert_eq!(
        initial_policy.len(),
        env.num_states(),
        "one action per state"
    );
    let mut policy = initial_policy.to_vec();
    let mut averages = ActionAverages::new(env.num_states(), env.num_actions(), cfg);
    let starts = env.start_states();
    for _ in 0..cfg.episodes {
        env.reset_to(starts[rng.random_range(0..starts.len())], rng);
        let mut forced = Some(rng.random_range(0..env.num_actions()));
        let episode = Episode::play(env, |s| forced.take().unwrap_or(policy[s]));
        let end = episode.last_state();
        let tail = averages.q.get(end, policy[end]);
        averages.update(&episode, cfg.gamma, tail);
        for &s in &episode.states[..episode.len()] {
            policy[s] = averages.q.greedy(s);
        }
    }
    averages.finish(policy)
}

/// On-policy first-visit Monte Carlo control for ε-soft policies (S&B §5.4).
///
/// Acts ε-greedily on `Q` and averages returns per state–action pair. The result is
/// the best policy *among the ε-soft ones*: `Q` holds the values of a policy that
/// keeps exploring, so near danger its greedy action can differ from the optimal
/// policy's. The returned `policy` is greedy for `Q`, without the exploration.
///
/// # Panics
///
/// If `epsilon` or `gamma` is outside `[0, 1]`.
pub fn on_policy_mc_control<E, R>(
    env: &mut E,
    cfg: &McControlConfig,
    epsilon: f64,
    rng: &mut R,
) -> McControl
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let mut averages = ActionAverages::new(env.num_states(), env.num_actions(), cfg);
    for _ in 0..cfg.episodes {
        env.reset(rng);
        let episode = Episode::play(env, |s| epsilon_greedy(&averages.q, s, epsilon, rng));
        let end = episode.last_state();
        let probs = epsilon_greedy_probs(averages.q.row(end), epsilon);
        let tail = expected_value(&averages.q, &probs, end);
        averages.update(&episode, cfg.gamma, tail);
    }
    let policy = averages.q.greedy_policy();
    averages.finish(policy)
}

/// The behavior policy of [`off_policy_mc_control`].
#[derive(Clone, Debug, PartialEq)]
pub enum Behavior {
    /// The same policy throughout. It should give every action a positive
    /// probability in every state.
    Fixed(TabularPolicy),
    /// The current target policy with probability `1 − ε`, otherwise a uniformly
    /// random action. Long stretches then agree with the target, which gives longer
    /// useful tails (see [`off_policy_mc_control`]).
    EpsilonGreedy(f64),
}

/// Off-policy Monte Carlo control by weighted importance sampling (S&B §5.7).
///
/// The target policy is greedy for `Q`; the behavior policy explores. Going back
/// from the end of an episode, `Q(s, a)` moves toward the return with the weight
/// `W` of the later actions, and `W` is divided by `b(a | s)`. At the first action
/// that is not greedy the target would never have continued like this, so the ratio
/// is zero and the rest of the episode is dropped.
///
/// So the method only learns from the *tails* of episodes after the last
/// exploratory action, and early states of long episodes learn slowly.
///
/// **It needs a problem in which the greedy policy always reaches the end.** If the
/// target policy can go round in circles, the only tails that both follow it and end
/// are the lucky ones. The circling is never seen, `Q` stays too high, and the policy
/// may never be corrected, however many episodes are run. In the 4 × 3 grid world of
/// [`GridWorld::russell_norvig`](crate::GridWorld::russell_norvig) this does happen,
/// and in the [racetrack](crate::racetrack) it can leave the car standing on the start
/// line.
///
/// `training.returns` are those of the behavior policy.
///
/// # Panics
///
/// If a fixed behavior policy has the wrong size, or `ε` or `gamma` is outside
/// `[0, 1]`.
pub fn off_policy_mc_control<E, R>(
    env: &mut E,
    behavior: &Behavior,
    cfg: &McControlConfig,
    rng: &mut R,
) -> McControl
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let (n_s, n_a) = (env.num_states(), env.num_actions());
    assert!((0.0..=1.0).contains(&cfg.gamma), "gamma must be in [0, 1]");
    let mut q = QTable::new(n_s, n_a, cfg.q_init);
    let mut weights = QTable::new(n_s, n_a, 0.0);
    let mut policy = q.greedy_policy();
    // The probabilities of following action `target` ε-greedily.
    let soft = |target: usize, epsilon: f64| {
        let mut row = vec![epsilon / n_a as f64; n_a];
        row[target] += 1.0 - epsilon;
        row
    };
    let mut b = match behavior {
        Behavior::Fixed(p) => {
            assert!(
                p.num_states() == n_s && p.num_actions() == n_a,
                "behavior policy does not fit the environment"
            );
            p.clone()
        }
        &Behavior::EpsilonGreedy(epsilon) => {
            assert!((0.0..=1.0).contains(&epsilon), "epsilon must be in [0, 1]");
            let mut p = TabularPolicy::uniform(n_s, n_a);
            for (s, &a) in policy.iter().enumerate() {
                p.set(s, &soft(a, epsilon));
            }
            p
        }
    };
    let mut returns = Vec::with_capacity(cfg.episodes);
    let mut lengths = Vec::with_capacity(cfg.episodes);
    for _ in 0..cfg.episodes {
        let episode = Episode::generate(env, &b, rng);
        let tail = q.max(episode.last_state());
        let (mut g, mut w) = (0.0, 1.0);
        // First step of the tail that was learned from.
        let mut learned_from = episode.len();
        for (t, r) in episode.backward(cfg.gamma, tail) {
            let (s, a) = (episode.states[t], episode.actions[t]);
            g = r + cfg.gamma * g;
            accumulate(q.get_mut(s, a), weights.get_mut(s, a), (w * g, w));
            policy[s] = q.greedy(s);
            learned_from = t;
            if a != policy[s] {
                break;
            }
            w /= b.prob(s, a);
        }
        // Only now: the ratios above need the probabilities the episode was made with.
        if let &Behavior::EpsilonGreedy(epsilon) = behavior {
            for &s in &episode.states[learned_from..episode.len()] {
                b.set(s, &soft(policy[s], epsilon));
            }
        }
        returns.push(episode.total_reward());
        lengths.push(episode.len());
    }
    McControl {
        training: Training {
            q,
            returns,
            lengths,
        },
        policy,
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::gridworld::GridWorld;
    use crate::mdp::{FiniteMdp, Outcome, policy_evaluation, value_iteration};

    const ALL: [Estimator; 5] = [
        Estimator::Ordinary,
        Estimator::Weighted,
        Estimator::PerDecision,
        Estimator::DiscountingOrdinary,
        Estimator::DiscountingWeighted,
    ];

    /// A small MDP whose episodes all end within three steps, so that they can be
    /// enumerated: states 0 and 1 at time 0, 2 and 3 at time 1, 4 and 5 at time 2,
    /// and 6 terminal.
    fn layered_mdp() -> FiniteMdp {
        let mut m = FiniteMdp::new(7, 2);
        let o = |prob, next, reward| Outcome { prob, next, reward };
        for layer in 0..3 {
            let s = 2 * layer;
            let (lo, hi) = if layer == 2 { (6, 6) } else { (s + 2, s + 3) };
            m.set(s, 0, vec![o(0.7, lo, 1.0), o(0.3, hi, -2.0)]);
            m.set(s, 1, vec![o(0.4, lo, 0.5), o(0.6, 6, 3.0)]);
            m.set(s + 1, 0, vec![o(1.0, hi, 0.0)]);
            m.set(s + 1, 1, vec![o(0.5, lo, -1.0), o(0.5, hi, 4.0)]);
        }
        m.set_terminal(6);
        m
    }

    fn policies() -> (TabularPolicy, TabularPolicy) {
        let mut target = TabularPolicy::uniform(7, 2);
        let mut behavior = TabularPolicy::uniform(7, 2);
        for s in 0..6 {
            let p = 0.15 * (s + 1) as f64;
            target.set(s, &[p, 1.0 - p]);
            behavior.set(s, &[0.6, 0.4]);
        }
        (target, behavior)
    }

    /// Every episode from state 0 with its probability under `policy`.
    fn enumerate(mdp: &FiniteMdp, policy: &TabularPolicy) -> Vec<(f64, Episode)> {
        let start = Episode {
            states: vec![0],
            ..Episode::default()
        };
        let mut open = vec![(1.0, start)];
        let mut done = Vec::new();
        while let Some((p, episode)) = open.pop() {
            let s = *episode.states.last().expect("starts with one state");
            if mdp.is_terminal(s) {
                done.push((
                    p,
                    Episode {
                        terminated: true,
                        ..episode
                    },
                ));
                continue;
            }
            for a in 0..mdp.num_actions() {
                for o in mdp.outcomes(s, a) {
                    let mut e = episode.clone();
                    e.states.push(o.next);
                    e.actions.push(a);
                    e.rewards.push(o.reward);
                    open.push((p * policy.prob(s, a) * o.prob, e));
                }
            }
        }
        done
    }

    /// The MDP in which the only action follows `policy`, so that deterministic
    /// policy evaluation gives the exact value of a stochastic policy.
    fn value_under(mdp: &FiniteMdp, policy: &TabularPolicy, gamma: f64) -> Vec<f64> {
        let mut m = FiniteMdp::new(mdp.num_states(), 1);
        for s in 0..mdp.num_states() {
            if mdp.is_terminal(s) {
                m.set_terminal(s);
                continue;
            }
            let mixed = (0..mdp.num_actions())
                .flat_map(|a| {
                    mdp.outcomes(s, a).iter().map(move |o| Outcome {
                        prob: o.prob * policy.prob(s, a),
                        ..*o
                    })
                })
                .collect();
            m.set(s, 0, mixed);
        }
        policy_evaluation(&m, &vec![0; mdp.num_states()], gamma, 1e-13, 10_000)
    }

    fn suffix_at_start(
        e: &Episode,
        target: &TabularPolicy,
        behavior: &TabularPolicy,
        gamma: f64,
    ) -> Suffix {
        e.backward(gamma, 0.0).fold(Suffix::END, |acc, (t, r)| {
            acc.prepend(ratio(target, behavior, e.states[t], e.actions[t]), r, gamma)
        })
    }

    #[test]
    fn every_estimator_has_the_right_expectation() {
        // No sampling: sum over all episodes of the behavior policy. Then
        // E[x] = V^π(s₀) and E[w] = 1 for each of the five estimators.
        let mdp = layered_mdp();
        let (target, behavior) = policies();
        let episodes = enumerate(&mdp, &behavior);
        let total: f64 = episodes.iter().map(|(p, _)| p).sum();
        assert!((total - 1.0).abs() < 1e-12);
        for gamma in [0.0, 0.6, 1.0] {
            let truth = value_under(&mdp, &target, gamma)[0];
            // Without the correction the expectation is another number.
            assert!((value_under(&mdp, &behavior, gamma)[0] - truth).abs() > 0.1);
            for estimator in ALL {
                let (mut ex, mut ew) = (0.0, 0.0);
                for (p, e) in &episodes {
                    let (x, w) = suffix_at_start(e, &target, &behavior, gamma).terms(estimator);
                    ex += p * x;
                    ew += p * w;
                }
                assert!((ex - truth).abs() < 1e-12, "{estimator:?}: {ex} vs {truth}");
                assert!((ew - 1.0).abs() < 1e-12, "{estimator:?}: E[w] = {ew}");
            }
        }
    }

    #[test]
    fn recursions_match_the_sums_of_the_definitions() {
        let (target, behavior) = policies();
        let gamma: f64 = 0.8;
        for (_, e) in enumerate(&layered_mdp(), &behavior) {
            let big_t = e.len();
            let rho = |h: usize| -> f64 {
                (0..h)
                    .map(|k| ratio(&target, &behavior, e.states[k], e.actions[k]))
                    .product()
            };
            let flat = |h: usize| e.rewards[..h].iter().sum::<f64>();
            let last = gamma.powf((big_t - 1) as f64) * rho(big_t);
            let (mut x, mut w) = (last * flat(big_t), last);
            for h in 1..big_t {
                let c = (1.0 - gamma) * gamma.powf((h - 1) as f64) * rho(h);
                x += c * flat(h);
                w += c;
            }
            let per_decision: f64 = (0..big_t)
                .map(|k| gamma.powf(k as f64) * rho(k + 1) * e.rewards[k])
                .sum();
            let got = suffix_at_start(&e, &target, &behavior, gamma);
            assert!((got.partial - x).abs() < 1e-12);
            assert!((got.partial_weight - w).abs() < 1e-12);
            assert!((got.per_decision - per_decision).abs() < 1e-12);
        }
    }

    #[test]
    fn discounting_aware_estimators_reduce_to_the_plain_ones_without_discounting() {
        let (target, behavior) = policies();
        for (_, e) in enumerate(&layered_mdp(), &behavior) {
            let values = |estimator| {
                let mut p = OffPolicyPrediction::new(7, estimator, Visits::First, 1.0);
                p.update(&e, &target, &behavior);
                p.values().to_vec()
            };
            for (aware, plain) in [
                (Estimator::DiscountingOrdinary, Estimator::Ordinary),
                (Estimator::DiscountingWeighted, Estimator::Weighted),
            ] {
                for (a, b) in values(aware).iter().zip(values(plain)) {
                    assert!((a - b).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn all_estimators_are_plain_averages_when_target_and_behavior_agree() {
        let (_, behavior) = policies();
        let episodes = enumerate(&layered_mdp(), &behavior);
        for visits in [Visits::First, Visits::Every] {
            let mut plain = McPrediction::new(7, visits, 0.9);
            for (_, e) in &episodes {
                plain.update(e);
            }
            for estimator in ALL {
                let mut off = OffPolicyPrediction::new(7, estimator, visits, 0.9);
                for (_, e) in &episodes {
                    off.update(e, &behavior, &behavior);
                }
                for (a, b) in off.values().iter().zip(plain.values()) {
                    assert!((a - b).abs() < 1e-12, "{estimator:?}");
                }
            }
        }
    }

    #[test]
    fn incremental_update_equals_the_ratio_of_sums() {
        let (target, behavior) = policies();
        let episodes = enumerate(&layered_mdp(), &behavior);
        for estimator in ALL {
            let mut p = OffPolicyPrediction::new(7, estimator, Visits::First, 0.7);
            let (mut sx, mut sw) = (0.0, 0.0);
            for (_, e) in &episodes {
                p.update(e, &target, &behavior);
                let (x, w) = suffix_at_start(e, &target, &behavior, 0.7).terms(estimator);
                sx += x;
                sw += w;
            }
            assert!((p.values()[0] - sx / sw).abs() < 1e-12, "{estimator:?}");
        }
    }

    #[test]
    fn first_and_every_visit_count_as_defined() {
        // State 0 twice, rewards 1 then 2: first visit averages G₀ = 3 alone,
        // every visit averages 3 and 2.
        let e = Episode {
            states: vec![0, 0, 1],
            actions: vec![0, 0],
            rewards: vec![1.0, 2.0],
            terminated: true,
        };
        for (visits, value, count) in [(Visits::First, 3.0, 1), (Visits::Every, 2.5, 2)] {
            let mut p = McPrediction::new(2, visits, 1.0);
            p.update(&e);
            assert!((p.values()[0] - value).abs() < 1e-12);
            assert_eq!(p.counts()[0], count);
        }
    }

    #[test]
    fn truncated_episodes_bootstrap_from_the_last_state() {
        let ended = Episode {
            states: vec![1, 2],
            actions: vec![0],
            rewards: vec![10.0],
            terminated: true,
        };
        let cut = Episode {
            states: vec![0, 1],
            actions: vec![0],
            rewards: vec![1.0],
            terminated: false,
        };
        let mut p = McPrediction::new(3, Visits::First, 0.5);
        p.update(&ended);
        p.update(&cut);
        assert!((p.values()[0] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn off_policy_action_values_converge_to_the_truth() {
        let mdp = layered_mdp();
        let (target, behavior) = policies();
        let gamma = 0.9;
        let v = value_under(&mdp, &target, gamma);
        // Feed each episode as often as its probability says, so that averages are
        // expectations up to rounding of the counts.
        let episodes = enumerate(&mdp, &behavior);
        for estimator in ALL {
            let mut p = OffPolicyActionValues::new(7, 2, estimator, Visits::First, gamma, 0.0);
            for (prob, e) in &episodes {
                for _ in 0..(prob * 2e4).round() as usize {
                    p.update(e, &target, &behavior);
                }
            }
            for a in 0..2 {
                let (got, want) = (p.q().get(0, a), mdp.q_value(&v, gamma, 0, a));
                assert!((got - want).abs() < 0.01, "{estimator:?}: {got} vs {want}");
            }
        }
    }

    /// Exact value of following `actions` with probability `1 − ε`, else random.
    fn soft_value(mdp: &FiniteMdp, actions: &[usize], epsilon: f64) -> Vec<f64> {
        let mut q = QTable::new(mdp.num_states(), mdp.num_actions(), 0.0);
        for (s, &a) in actions.iter().enumerate() {
            *q.get_mut(s, a) = 1.0;
        }
        value_under(mdp, &TabularPolicy::epsilon_greedy(&q, epsilon), 1.0)
    }

    #[test]
    fn on_policy_control_finds_the_best_soft_policy() {
        // The best ε-soft policy is the optimum of an MDP whose actions are carried
        // out with probability 1 − ε and replaced by a random one otherwise.
        let epsilon = 0.1;
        let mut env = GridWorld::russell_norvig();
        let mdp = env.to_mdp();
        let mut soft = mdp.clone();
        for s in (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s)) {
            for a in 0..4 {
                let mixed = (0..4)
                    .flat_map(|b| {
                        let p = epsilon / 4.0 + if a == b { 1.0 - epsilon } else { 0.0 };
                        mdp.outcomes(s, b).iter().map(move |o| Outcome {
                            prob: p * o.prob,
                            ..*o
                        })
                    })
                    .collect();
                soft.set(s, a, mixed);
            }
        }
        let best = value_iteration(&soft, 1.0, 1e-12, 10_000).values[env.start()];
        let cfg = McControlConfig {
            episodes: 40_000,
            ..McControlConfig::default()
        };
        let run = on_policy_mc_control(&mut env, &cfg, epsilon, &mut StdRng::seed_from_u64(0));
        let got = soft_value(&mdp, &run.policy, epsilon)[env.start()];
        assert!(got > best - 0.02, "{got} vs best ε-soft {best}");
        let learned = run.training.q.max(env.start());
        assert!((learned - best).abs() < 0.05, "Q {learned} vs {best}");
    }
}
