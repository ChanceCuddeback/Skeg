//! Multi-armed bandits (Sutton & Barto, Chapter 2).
//!
//! A bandit is reinforcement learning with a single state: pick one of `k` arms,
//! receive a random reward, repeat. What is left is the tension between
//! *exploiting* the arm that looks best and *exploring* the others.
//!
//! The module is made of small parts that combine:
//!
//! * **Problems** implement [`Bandit`]: [`GaussianBandit`] (fixed or drifting
//!   arms) and [`ContextualBandit`] (several bandits, one of them active at a time).
//! * **Averaging rules**, [`StepSize`], turn rewards into an estimate. Every rule is
//!   the same update, `estimate += step · (reward − estimate)`, with another step.
//! * **Selection rules** implement [`Select`]: [`EpsilonGreedy`] and [`Ucb`].
//! * **Agents** implement [`BanditAgent`]. [`ValueAgent`] joins an averaging rule, an
//!   initial value and a selection rule. [`GradientAgent`] learns preferences
//!   instead of values. [`PerContext`] gives any agent one copy per context.
//!
//! One loop, [`run`], connects any problem to any agent.
//!
//! | Method | Section | Built as |
//! |---|---|---|
//! | ε-greedy, sample average | 2.2–2.4 | `ValueAgent` + `SampleAverage` + `EpsilonGreedy` |
//! | ε-greedy, constant `α` | 2.5 | the same with `Constant(α)` |
//! | optimistic greedy | 2.6 | a high `initial` and `EpsilonGreedy(0.0)` |
//! | unbiased constant step | Exercise 2.7 | the same with `Unbiased(α)` |
//! | upper confidence bound | 2.7 | `ValueAgent` + `Ucb { c }` |
//! | gradient bandit | 2.8 | `GradientAgent` |
//! | associative search | 2.9 | `PerContext` around any of them |
//!
//! ```
//! use rand::{SeedableRng, rngs::StdRng};
//! use skeg_lab_rl::bandit::{EpsilonGreedy, GaussianBandit, StepSize, ValueAgent, run};
//!
//! let mut rng = StdRng::seed_from_u64(0);
//! let mut bandit = GaussianBandit::new(vec![0.0, 2.0, 1.0]);
//! let mut agent = ValueAgent::new(3, 0.0, StepSize::SampleAverage, EpsilonGreedy(0.1));
//! let mut optimal = 0;
//! run(&mut bandit, &mut agent, 1000, &mut rng, |pull| {
//!     optimal += usize::from(pull.optimal);
//! });
//! assert!(optimal > 800);
//! ```

use rand::{Rng, RngExt};
use rand_distr::{Distribution, StandardNormal};

use crate::policy::argmax_random_tie;
use crate::policy_gradient::sample_index;

/// A bandit problem. Besides paying rewards it knows its own true means, so that
/// an experiment can tell whether the agent picked the best arm.
pub trait Bandit {
    /// Number of arms.
    fn num_arms(&self) -> usize;

    /// What the agent may observe before it chooses: an index below the number of
    /// contexts. A plain bandit always shows 0.
    fn context(&self) -> usize {
        0
    }

    /// True mean reward of `arm` for the next pull.
    fn mean(&self, arm: usize) -> f64;

    /// Pull `arm`, return its reward, and let the problem move on.
    fn pull<R: Rng + ?Sized>(&mut self, arm: usize, rng: &mut R) -> f64;

    /// The mean of the best arm for the next pull.
    fn best_mean(&self) -> f64 {
        (0..self.num_arms())
            .map(|a| self.mean(a))
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Arms with normally distributed rewards, optionally with means that drift.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianBandit {
    means: Vec<f64>,
    noise: f64,
    drift: f64,
}

impl GaussianBandit {
    /// Fixed arms with the given means and rewards of variance 1.
    ///
    /// # Panics
    ///
    /// If `means` is empty.
    pub fn new(means: Vec<f64>) -> Self {
        assert!(!means.is_empty(), "a bandit needs at least one arm");
        Self {
            means,
            noise: 1.0,
            drift: 0.0,
        }
    }

    /// One random task of the k-armed testbed (§2.3): each mean is drawn from
    /// `N(center, 1)`. The book uses `k = 10` and center 0, or 4 in Fig. 2.5.
    pub fn testbed<R: Rng + ?Sized>(k: usize, center: f64, rng: &mut R) -> Self {
        Self::new((0..k).map(|_| center + normal(rng)).collect())
    }

    /// Set the standard deviation of the rewards.
    #[must_use]
    pub fn with_noise(mut self, noise: f64) -> Self {
        self.noise = noise;
        self
    }

    /// Let every mean take an independent random-walk step of standard deviation
    /// `drift` after each pull. Exercise 2.5 uses equal initial means and 0.01.
    #[must_use]
    pub fn with_drift(mut self, drift: f64) -> Self {
        self.drift = drift;
        self
    }

    /// The current true means.
    pub fn means(&self) -> &[f64] {
        &self.means
    }
}

fn normal<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    StandardNormal.sample(rng)
}

impl Bandit for GaussianBandit {
    fn num_arms(&self) -> usize {
        self.means.len()
    }

    fn mean(&self, arm: usize) -> f64 {
        self.means[arm]
    }

    fn pull<R: Rng + ?Sized>(&mut self, arm: usize, rng: &mut R) -> f64 {
        let reward = self.means[arm] + self.noise * normal(rng);
        if self.drift > 0.0 {
            for m in &mut self.means {
                *m += self.drift * normal(rng);
            }
        }
        reward
    }
}

/// Associative search (§2.9): before every pull one of several bandits is chosen
/// at random, all equally likely, and the agent sees which one.
///
/// Whether the agent *uses* what it sees is up to the agent. The simple agents
/// ignore the context; wrapped in [`PerContext`] they do not.
#[derive(Clone, Debug, PartialEq)]
pub struct ContextualBandit<B> {
    tasks: Vec<B>,
    active: usize,
}

impl<B: Bandit> ContextualBandit<B> {
    /// Switch at random between `tasks`.
    ///
    /// # Panics
    ///
    /// If `tasks` is empty or the tasks differ in their number of arms.
    pub fn new<R: Rng + ?Sized>(tasks: Vec<B>, rng: &mut R) -> Self {
        assert!(!tasks.is_empty(), "need at least one task");
        assert!(
            tasks.iter().all(|t| t.num_arms() == tasks[0].num_arms()),
            "every task needs the same arms"
        );
        let active = rng.random_range(0..tasks.len());
        Self { tasks, active }
    }

    /// Number of contexts.
    pub fn num_contexts(&self) -> usize {
        self.tasks.len()
    }

    /// The best expected reward without using the context: always pull the arm
    /// whose mean, averaged over the contexts, is highest.
    pub fn best_without_context(&self) -> f64 {
        (0..self.num_arms())
            .map(|a| self.average(|task| task.mean(a)))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The best expected reward when the context is used: the best arm of each.
    pub fn best_with_context(&self) -> f64 {
        self.average(Bandit::best_mean)
    }

    fn average(&self, f: impl Fn(&B) -> f64) -> f64 {
        self.tasks.iter().map(f).sum::<f64>() / self.tasks.len() as f64
    }
}

impl<B: Bandit> Bandit for ContextualBandit<B> {
    fn num_arms(&self) -> usize {
        self.tasks[0].num_arms()
    }

    fn context(&self) -> usize {
        self.active
    }

    fn mean(&self, arm: usize) -> f64 {
        self.tasks[self.active].mean(arm)
    }

    fn pull<R: Rng + ?Sized>(&mut self, arm: usize, rng: &mut R) -> f64 {
        let reward = self.tasks[self.active].pull(arm, rng);
        self.active = rng.random_range(0..self.tasks.len());
        reward
    }
}

/// How far an estimate moves toward each new reward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepSize {
    /// `1/n` for the `n`-th reward: the plain average (§2.4). The first reward
    /// replaces the initial value entirely. Right when the arms do not change.
    SampleAverage,
    /// A constant `α`: recent rewards weigh more, so the estimate can follow a
    /// moving target (§2.5). The initial value fades but never quite disappears.
    Constant(f64),
    /// `α / ōₙ` with `ōₙ = ōₙ₋₁ + α (1 − ōₙ₋₁)` and `ō₀ = 0` (Exercise 2.7). The
    /// weights fade like those of a constant `α`, but the first step is 1, so the
    /// first reward replaces the initial value. Optimism then only lasts until
    /// every arm has been tried once.
    Unbiased(f64),
}

/// A number learned from samples one at a time, without storing them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    value: f64,
    count: u64,
    /// `ōₙ` of [`StepSize::Unbiased`].
    trace: f64,
}

impl Estimate {
    /// An estimate that has seen nothing and starts at `initial`.
    pub fn new(initial: f64) -> Self {
        Self {
            value: initial,
            count: 0,
            trace: 0.0,
        }
    }

    /// The current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Number of samples seen.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Move toward `sample` by the step that `rule` prescribes.
    pub fn update(&mut self, sample: f64, rule: StepSize) {
        self.count += 1;
        let step = match rule {
            StepSize::SampleAverage => 1.0 / self.count as f64,
            StepSize::Constant(alpha) => alpha,
            StepSize::Unbiased(alpha) => {
                self.trace += alpha * (1.0 - self.trace);
                alpha / self.trace
            }
        };
        self.value += step * (sample - self.value);
    }
}

/// A rule that picks an arm from the current estimates.
pub trait Select {
    /// Choose an arm, an index into `estimates`.
    fn select<R: Rng + ?Sized>(&self, estimates: &[Estimate], rng: &mut R) -> usize;
}

/// With this probability a uniformly random arm, otherwise the one with the
/// highest estimate, ties broken at random. `EpsilonGreedy(0.0)` is purely greedy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EpsilonGreedy(pub f64);

impl Select for EpsilonGreedy {
    /// # Panics
    ///
    /// If ε is not a probability.
    fn select<R: Rng + ?Sized>(&self, estimates: &[Estimate], rng: &mut R) -> usize {
        if rng.random_bool(self.0) {
            return rng.random_range(0..estimates.len());
        }
        let values: Vec<f64> = estimates.iter().map(Estimate::value).collect();
        argmax_random_tie(&values, rng)
    }
}

/// Upper confidence bound (§2.7): the arm with the highest
/// `Q(a) + c √(ln t / N(a))`.
///
/// The square root measures how uncertain the estimate still is. It shrinks each
/// time the arm is pulled and grows slowly while it is not, so exploration goes
/// to the arms that could still turn out best. An arm never pulled comes first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ucb {
    /// Strength of the exploration bonus.
    pub c: f64,
}

impl Select for Ucb {
    fn select<R: Rng + ?Sized>(&self, estimates: &[Estimate], rng: &mut R) -> usize {
        let t = 1 + estimates.iter().map(Estimate::count).sum::<u64>();
        let log_t = (t as f64).ln();
        let bounds: Vec<f64> = estimates
            .iter()
            .map(|e| {
                if e.count == 0 {
                    f64::INFINITY
                } else {
                    e.value + self.c * (log_t / e.count as f64).sqrt()
                }
            })
            .collect();
        argmax_random_tie(&bounds, rng)
    }
}

/// Something that plays a bandit and learns from the rewards.
pub trait BanditAgent {
    /// Choose an arm after seeing `context`.
    fn act<R: Rng + ?Sized>(&mut self, context: usize, rng: &mut R) -> usize;

    /// `arm`, pulled in `context`, paid `reward`.
    fn learn(&mut self, context: usize, arm: usize, reward: f64);
}

/// An agent that estimates the value of every arm and selects by those estimates.
/// It ignores the context.
#[derive(Clone, Debug, PartialEq)]
pub struct ValueAgent<S> {
    estimates: Vec<Estimate>,
    step: StepSize,
    select: S,
}

impl<S: Select> ValueAgent<S> {
    /// An agent for `k` arms whose estimates all start at `initial`.
    ///
    /// An `initial` value above any likely reward makes even a greedy agent
    /// explore: each arm it tries disappoints, so it moves on to the next (§2.6).
    pub fn new(k: usize, initial: f64, step: StepSize, select: S) -> Self {
        Self {
            estimates: vec![Estimate::new(initial); k],
            step,
            select,
        }
    }

    /// The current estimates, one per arm.
    pub fn estimates(&self) -> &[Estimate] {
        &self.estimates
    }
}

impl<S: Select> BanditAgent for ValueAgent<S> {
    fn act<R: Rng + ?Sized>(&mut self, _context: usize, rng: &mut R) -> usize {
        self.select.select(&self.estimates, rng)
    }

    fn learn(&mut self, _context: usize, arm: usize, reward: f64) {
        self.estimates[arm].update(reward, self.step);
    }
}

/// The gradient bandit (§2.8): a preference `H(a)` per arm, played through the
/// softmax `π(a) = exp H(a) / Σ exp H(b)`. It ignores the context.
///
/// After reward `R` for arm `A` every preference moves by
///
/// ```text
/// H(a) ← H(a) + α (R − baseline) (1{a = A} − π(a)).
/// ```
///
/// On average this is a step of size `α` along the gradient of the expected
/// reward. The baseline does not change that average, because it does not depend
/// on the arm; it only reduces the variance. Without one, rewards that are all
/// far above zero push up whatever arm was tried first.
#[derive(Clone, Debug, PartialEq)]
pub struct GradientAgent {
    alpha: f64,
    preferences: Vec<f64>,
    /// Softmax of `preferences`, refreshed after every update.
    probs: Vec<f64>,
    baseline: Option<(StepSize, Estimate)>,
}

impl GradientAgent {
    /// An agent for `k` arms with equal preferences.
    ///
    /// `baseline` says how the rewards are averaged into a baseline; `None` uses
    /// zero. The average covers the rewards *before* the current one. (The first
    /// printing of the book included it; the errata correct this, since a baseline
    /// that depends on the arm just pulled would bias the gradient.) The first
    /// reward is its own baseline, so the first pull changes nothing.
    pub fn new(k: usize, alpha: f64, baseline: Option<StepSize>) -> Self {
        Self {
            alpha,
            preferences: vec![0.0; k],
            probs: vec![1.0 / k as f64; k],
            baseline: baseline.map(|rule| (rule, Estimate::new(0.0))),
        }
    }

    /// The preferences `H`.
    pub fn preferences(&self) -> &[f64] {
        &self.preferences
    }

    /// The probability of each arm.
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }

    fn refresh_probs(&mut self) {
        // Subtract the maximum before exponentiating, so that nothing overflows.
        let max = self
            .preferences
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        for (p, h) in self.probs.iter_mut().zip(&self.preferences) {
            *p = (h - max).exp();
        }
        let total: f64 = self.probs.iter().sum();
        for p in &mut self.probs {
            *p /= total;
        }
    }
}

impl BanditAgent for GradientAgent {
    fn act<R: Rng + ?Sized>(&mut self, _context: usize, rng: &mut R) -> usize {
        sample_index(&self.probs, rng)
    }

    fn learn(&mut self, _context: usize, arm: usize, reward: f64) {
        let baseline = match &mut self.baseline {
            None => 0.0,
            Some((rule, average)) => {
                if average.count() == 0 {
                    // The first reward is its own baseline, and the average starts there.
                    *average = Estimate::new(reward);
                }
                let before = average.value();
                average.update(reward, *rule);
                before
            }
        };
        let push = self.alpha * (reward - baseline);
        for (a, (h, p)) in self.preferences.iter_mut().zip(&self.probs).enumerate() {
            *h += push * (f64::from(u8::from(a == arm)) - p);
        }
        self.refresh_probs();
    }
}

/// One independent copy of an agent per context: the simplest contextual agent.
#[derive(Clone, Debug, PartialEq)]
pub struct PerContext<A> {
    agents: Vec<A>,
}

impl<A: BanditAgent + Clone> PerContext<A> {
    /// Copy `agent` for each of `num_contexts` contexts.
    pub fn new(num_contexts: usize, agent: A) -> Self {
        Self {
            agents: vec![agent; num_contexts],
        }
    }

    /// The copies, by context.
    pub fn agents(&self) -> &[A] {
        &self.agents
    }
}

impl<A: BanditAgent> BanditAgent for PerContext<A> {
    fn act<R: Rng + ?Sized>(&mut self, context: usize, rng: &mut R) -> usize {
        self.agents[context].act(context, rng)
    }

    fn learn(&mut self, context: usize, arm: usize, reward: f64) {
        self.agents[context].learn(context, arm, reward);
    }
}

/// What happened in one step of [`run`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pull {
    /// Step number, from 0.
    pub step: usize,
    /// The context shown to the agent.
    pub context: usize,
    /// The arm it chose.
    pub arm: usize,
    /// The reward it received.
    pub reward: f64,
    /// Whether no other arm had a higher true mean at that moment.
    pub optimal: bool,
}

/// Let `agent` play `bandit` for `steps` pulls, and hand each pull to `record`.
pub fn run<R: Rng + ?Sized>(
    bandit: &mut impl Bandit,
    agent: &mut impl BanditAgent,
    steps: usize,
    rng: &mut R,
    mut record: impl FnMut(Pull),
) {
    for step in 0..steps {
        let context = bandit.context();
        let arm = agent.act(context, rng);
        let optimal = bandit.mean(arm) >= bandit.best_mean();
        let reward = bandit.pull(arm, rng);
        agent.learn(context, arm, reward);
        record(Pull {
            step,
            context,
            arm,
            reward,
            optimal,
        });
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    const REWARDS: [f64; 5] = [1.0, -2.0, 0.5, 4.0, 3.0];

    fn estimate(initial: f64, rule: StepSize) -> f64 {
        let mut e = Estimate::new(initial);
        for r in REWARDS {
            e.update(r, rule);
        }
        e.value()
    }

    /// `Σ α (1 − α)^(n − i) Rᵢ`, the part of a constant-α estimate due to rewards.
    fn recency_weighted(alpha: f64) -> f64 {
        REWARDS
            .iter()
            .rev()
            .enumerate()
            .map(|(age, r)| alpha * (1.0 - alpha).powf(age as f64) * r)
            .sum()
    }

    #[test]
    fn sample_average_equals_the_batch_mean() {
        let mean = REWARDS.iter().sum::<f64>() / REWARDS.len() as f64;
        assert!((estimate(100.0, StepSize::SampleAverage) - mean).abs() < 1e-12);
    }

    #[test]
    fn constant_step_is_a_recency_weighted_average() {
        let (alpha, initial) = (0.3_f64, 5.0);
        let want = (1.0 - alpha).powi(5) * initial + recency_weighted(alpha);
        assert!((estimate(initial, StepSize::Constant(alpha)) - want).abs() < 1e-12);
    }

    #[test]
    fn unbiased_step_has_the_same_weights_without_the_initial_value() {
        // Same exponential weights, rescaled to sum to one over the rewards.
        let alpha = 0.3_f64;
        let want = recency_weighted(alpha) / (1.0 - (1.0 - alpha).powi(5));
        for initial in [0.0, 5.0, -1e3] {
            let got = estimate(initial, StepSize::Unbiased(alpha));
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
    }

    /// Expected reward of the softmax policy with preferences `h`.
    fn expected_reward(h: &[f64], means: &[f64]) -> f64 {
        let e: Vec<f64> = h.iter().map(|v| v.exp()).collect();
        let z: f64 = e.iter().sum();
        e.iter().zip(means).map(|(p, q)| p / z * q).sum()
    }

    #[test]
    fn gradient_bandit_ascends_the_expected_reward_on_average() {
        // Rewards equal to the means keep the sum over arms exact: rewards enter
        // the update linearly, so noise would average out.
        let means = [4.0, 5.5, 3.0];
        let alpha = 0.2;
        for baseline in [None, Some(StepSize::SampleAverage)] {
            let mut agent = GradientAgent::new(3, alpha, baseline);
            for (arm, reward) in [(0, 4.2), (2, 3.1), (1, 6.0), (0, 3.0)] {
                agent.learn(0, arm, reward);
            }
            let h = agent.preferences().to_vec();
            let mut mean_step = [0.0; 3];
            for (arm, &q) in means.iter().enumerate() {
                let mut next = agent.clone();
                next.learn(0, arm, q);
                for (m, (new, old)) in mean_step.iter_mut().zip(next.preferences().iter().zip(&h)) {
                    *m += agent.probs()[arm] * (new - old);
                }
            }
            for (a, step) in mean_step.iter().enumerate() {
                let shifted = |d: f64| {
                    let mut h = h.clone();
                    h[a] += d;
                    expected_reward(&h, &means)
                };
                let slope = (shifted(1e-5) - shifted(-1e-5)) / 2e-5;
                assert!(
                    (step - alpha * slope).abs() < 1e-9,
                    "{baseline:?}, arm {a}: {step} vs {}",
                    alpha * slope
                );
            }
        }
    }

    #[test]
    fn equal_rewards_teach_a_gradient_bandit_with_a_baseline_nothing() {
        for rule in [
            StepSize::SampleAverage,
            StepSize::Constant(0.1),
            StepSize::Unbiased(0.1),
        ] {
            let mut agent = GradientAgent::new(2, 0.1, Some(rule));
            for t in 0..20 {
                agent.learn(0, t % 2, 4.0);
            }
            for p in agent.probs() {
                assert!((p - 0.5).abs() < 1e-12, "{rule:?}: {:?}", agent.probs());
            }
        }
    }

    #[test]
    fn gradient_bandit_survives_huge_preferences() {
        let mut agent = GradientAgent::new(2, 1.0, None);
        agent.learn(0, 1, 1e6);
        assert!((agent.probs()[1] - 1.0).abs() < 1e-12);
        assert!(agent.probs().iter().all(|p| p.is_finite()));
    }

    #[test]
    fn ucb_tries_every_arm_first_and_then_follows_the_bound() {
        let mut rng = StdRng::seed_from_u64(0);
        let mut agent = ValueAgent::new(4, 0.0, StepSize::SampleAverage, Ucb { c: 1.0 });
        let mut seen = [false; 4];
        for _ in 0..4 {
            let arm = agent.act(0, &mut rng);
            assert!(!seen[arm], "arm {arm} repeated before all were tried");
            seen[arm] = true;
            agent.learn(0, arm, 0.0);
        }
        // Arm 0 is better by 0.1 but tried more often: at t = 8 its bound is
        // 0.1 + √(ln 8 / 4) = 0.82, below √(ln 8 / 1) = 1.44 of the others.
        for _ in 0..3 {
            agent.learn(0, 0, 0.4 / 3.0);
        }
        assert!((agent.estimates()[0].value() - 0.1).abs() < 1e-12);
        assert_ne!(agent.act(0, &mut rng), 0);
        // With almost no bonus it is greedy.
        agent.select.c = 0.01;
        assert_eq!(agent.act(0, &mut rng), 0);
    }

    #[test]
    fn epsilon_greedy_finds_the_best_arm_and_keeps_exploring() {
        // In the long run the best arm gets 1 − ε + ε/k = 0.92 of the pulls.
        let mut rng = StdRng::seed_from_u64(3);
        let mut bandit = GaussianBandit::new(vec![0.0, 0.0, 3.0, 0.0, 0.0]);
        let mut agent = ValueAgent::new(5, 0.0, StepSize::SampleAverage, EpsilonGreedy(0.1));
        let mut hits = 0;
        run(&mut bandit, &mut agent, 21_000, &mut rng, |p| {
            hits += usize::from(p.step >= 1000 && p.optimal);
        });
        assert!((hits as f64 / 2e4 - 0.92).abs() < 0.01, "{hits}");
    }

    #[test]
    fn optimistic_greedy_tries_every_arm() {
        // From 5 a constant α = 0.1 leaves every tried arm below the untried ones.
        let mut rng = StdRng::seed_from_u64(0);
        let mut agent = ValueAgent::new(10, 5.0, StepSize::Constant(0.1), EpsilonGreedy(0.0));
        let mut counts = [0; 10];
        let mut bandit = GaussianBandit::new(vec![0.0; 10]);
        run(&mut bandit, &mut agent, 10, &mut rng, |p| {
            counts[p.arm] += 1;
        });
        assert_eq!(counts, [1; 10]);
    }

    #[test]
    fn drifting_means_spread_like_a_random_walk() {
        // After n steps of size 0.01 the variance of each mean is n · 10⁻⁴.
        let mut rng = StdRng::seed_from_u64(0);
        let arms = 2000;
        let mut bandit = GaussianBandit::new(vec![0.0; arms]).with_drift(0.01);
        for _ in 0..400 {
            bandit.pull(0, &mut rng);
        }
        let var = bandit.means().iter().map(|m| m * m).sum::<f64>() / arms as f64;
        assert!((var - 0.04).abs() < 0.005, "{var}");
    }

    /// The two tasks of Exercise 2.10.
    fn exercise_2_10(rng: &mut StdRng) -> ContextualBandit<GaussianBandit> {
        let tasks = [[0.1, 0.2], [0.9, 0.8]];
        ContextualBandit::new(
            tasks
                .map(|m| GaussianBandit::new(m.to_vec()).with_noise(0.1))
                .to_vec(),
            rng,
        )
    }

    #[test]
    fn exercise_2_10_has_the_known_answers() {
        let bandit = exercise_2_10(&mut StdRng::seed_from_u64(0));
        assert!((bandit.best_without_context() - 0.5).abs() < 1e-12);
        assert!((bandit.best_with_context() - 0.55).abs() < 1e-12);
    }

    #[test]
    fn only_the_contextual_agent_beats_one_half() {
        fn mean_reward(agent: &mut impl BanditAgent) -> f64 {
            let steps = 40_000;
            let mut rng = StdRng::seed_from_u64(1);
            let mut bandit = exercise_2_10(&mut rng);
            let mut total = 0.0;
            run(&mut bandit, agent, steps, &mut rng, |p| total += p.reward);
            total / steps as f64
        }
        let mut agent = ValueAgent::new(2, 0.0, StepSize::SampleAverage, EpsilonGreedy(0.1));
        let informed = mean_reward(&mut PerContext::new(2, agent.clone()));
        let blind = mean_reward(&mut agent);
        // The informed agent loses 0.1 on the ε/2 of pulls that go astray. The
        // standard error is dominated by which task comes up: 0.35 / √40 000.
        assert!((blind - 0.5).abs() < 0.007, "{blind}");
        assert!((informed - 0.545).abs() < 0.007, "{informed}");
    }
}
