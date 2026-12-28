//! One-step TD beyond SARSA and Q-learning: Expected SARSA, double learning and
//! batch updating (S&B Ch. 6).
//!
//! **Expected SARSA** (§6.6) replaces the sampled next action in the SARSA target
//! by the mean over a target policy `π`,
//!
//! ```text
//! Q(s, a) += α [r + γ Σₐ' π(a' | s') Q(s', a') − Q(s, a)].
//! ```
//!
//! The choice of `a'` then adds no noise, so larger step sizes work. `π` need not be
//! the policy that acts. Here it is ε-greedy with its own `target_epsilon`: equal to
//! the exploration rate it is on-policy, and at 0 the mean becomes a maximum, which
//! is Q-learning.
//!
//! **Double learning** (§6.7) removes maximization bias. The largest of several noisy
//! estimates is too high on average, because the maximum picks out the lucky errors.
//! With two independent tables, one names the best action and the other says what it
//! is worth, so the errors of the first do not enter the value. [`MaximizationBias`]
//! is the small problem that shows the effect (Example 6.7).
//!
//! **Batch updating** (§6.3) sweeps over a fixed set of episodes until the values
//! settle. Constant-α Monte Carlo then gives the mean return seen from each state,
//! which fits the data best. TD(0) gives the exact values of the most likely Markov
//! model of the data, which predicts new data better
//! ([`certainty_equivalence`]).
//!
//! As in [`tabular`](crate::tabular), the next action is drawn before each update,
//! so methods that differ only in the target use the same random numbers.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};
use rand_distr::{Distribution, Normal};
use skeg_lab_core::Mat;
use skeg_lab_core::linalg::solve;

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::policy::argmax_random_tie;
use crate::tabular::{QTable, TabularConfig, Training};

/// The target that [`one_step_control`] moves `Q(s, a)` toward. Both use an
/// ε-greedy target policy with exploration rate `target_epsilon`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OneStepTarget {
    /// The expected next value under the target policy; Q-learning at
    /// `target_epsilon = 0`.
    Expected {
        /// Exploration rate of the target policy.
        target_epsilon: f64,
    },
    /// The same with two tables: the target policy comes from the table that is
    /// updated, the values come from the other. Double Q-learning at
    /// `target_epsilon = 0`.
    DoubleExpected {
        /// Exploration rate of the target policy.
        target_epsilon: f64,
    },
}

/// Mean of `values` under the policy that is ε-greedy with respect to `chooser`.
/// Tied greedy actions share the greedy probability.
#[expect(
    clippy::float_cmp,
    reason = "a tie means bit-identical values, e.g. all still at q_init"
)]
fn epsilon_greedy_mean(chooser: &[f64], values: &[f64], epsilon: f64) -> f64 {
    let best = chooser.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (mut sum, mut greedy_sum, mut ties) = (0.0, 0.0, 0.0);
    for (&c, &v) in chooser.iter().zip(values) {
        sum += v;
        if c == best {
            greedy_sum += v;
            ties += 1.0;
        }
    }
    epsilon * sum / values.len() as f64 + (1.0 - epsilon) * greedy_sum / ties
}

/// `Σₐ π(a) Q(s, a)` for the policy that is ε-greedy with respect to `row = Q(s, ·)`.
pub(crate) fn expected_value(row: &[f64], epsilon: f64) -> f64 {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = row.iter().sum::<f64>() / row.len() as f64;
    epsilon * mean + (1.0 - epsilon) * max
}

/// One-step TD control with ε-greedy behavior (rate `cfg.epsilon`), for problems
/// where the number of actions depends on the state: `actions_in(s)` says how many
/// of the actions `0, 1, …` exist in `s`. Entries of the table for actions that do
/// not exist stay at `cfg.q_init`.
///
/// Double learning acts on the mean of its two tables and returns that mean.
///
/// # Panics
///
/// If `actions_in` returns 0 or more than the environment's number of actions.
pub fn one_step_control<E, R>(
    env: &mut E,
    cfg: &TabularConfig,
    target: OneStepTarget,
    actions_in: impl Fn(usize) -> usize,
    rng: &mut R,
) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    // `q` drives the behavior. With double learning it is the mean of `pair`.
    let mut q = QTable::new(env.num_states(), env.num_actions(), cfg.q_init);
    let mut pair = [q.clone(), q.clone()];
    let mut returns = Vec::with_capacity(cfg.episodes);
    let mut lengths = Vec::with_capacity(cfg.episodes);
    let act = |q: &QTable, s: usize, rng: &mut R| {
        let row = &q.row(s)[..actions_in(s)];
        if rng.random_bool(cfg.epsilon) {
            rng.random_range(0..row.len())
        } else {
            argmax_random_tie(row, rng)
        }
    };
    for _ in 0..cfg.episodes {
        env.reset(rng);
        let mut s = env.state();
        let mut a = act(&q, s, rng);
        let mut total = 0.0;
        let mut steps = 0;
        loop {
            let step = env.step(a);
            total += step.reward;
            steps += 1;
            let s2 = env.state();
            let a2 = act(&q, s2, rng);
            let n2 = actions_in(s2);
            let discount = if step.terminated { 0.0 } else { cfg.gamma };
            match target {
                OneStepTarget::Expected { target_epsilon } => {
                    let next = expected_value(&q.row(s2)[..n2], target_epsilon);
                    let entry = q.get_mut(s, a);
                    *entry += cfg.alpha * (step.reward + discount * next - *entry);
                }
                OneStepTarget::DoubleExpected { target_epsilon } => {
                    let i = usize::from(rng.random_bool(0.5));
                    let next = epsilon_greedy_mean(
                        &pair[i].row(s2)[..n2],
                        &pair[1 - i].row(s2)[..n2],
                        target_epsilon,
                    );
                    let entry = pair[i].get_mut(s, a);
                    *entry += cfg.alpha * (step.reward + discount * next - *entry);
                    *q.get_mut(s, a) = 0.5 * (pair[0].get(s, a) + pair[1].get(s, a));
                }
            }
            if step.done() {
                break;
            }
            (s, a) = (s2, a2);
        }
        returns.push(total);
        lengths.push(steps);
    }
    Training {
        q,
        returns,
        lengths,
    }
}

/// Expected SARSA (S&B §6.6). `target_epsilon = cfg.epsilon` is on-policy;
/// `target_epsilon = 0` learns about the greedy policy, which is Q-learning.
pub fn expected_sarsa<E, R>(
    env: &mut E,
    cfg: &TabularConfig,
    target_epsilon: f64,
    rng: &mut R,
) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let n = env.num_actions();
    let target = OneStepTarget::Expected { target_epsilon };
    one_step_control(env, cfg, target, |_| n, rng)
}

/// Double Q-learning (S&B §6.7). After each step a fair coin picks the table to
/// update. That table names the greedy action in `s'`; the other table supplies its
/// value. Returns the mean of the two tables.
///
/// The bias does not vanish, it changes sign: the estimates are now too low rather
/// than too high. This can cost exploration. In a deterministic world with initial
/// values above the true ones, Q-learning stays optimistic, so its greedy policy
/// tries everything. Double Q-learning can lose that: on the cliff walk with
/// `ε = 0.1` many values fall below the true ones, and it often stays on a detour.
pub fn double_q_learning<E, R>(env: &mut E, cfg: &TabularConfig, rng: &mut R) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    double_expected_sarsa(env, cfg, 0.0, rng)
}

/// Double Expected SARSA (S&B Exercise 6.13). The target policy is ε-greedy with
/// respect to the table being updated and takes its action values from the other
/// table. `target_epsilon = 0` is [`double_q_learning`].
pub fn double_expected_sarsa<E, R>(
    env: &mut E,
    cfg: &TabularConfig,
    target_epsilon: f64,
    rng: &mut R,
) -> Training
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let n = env.num_actions();
    let target = OneStepTarget::DoubleExpected { target_epsilon };
    one_step_control(env, cfg, target, |_| n, rng)
}

/// The maximization-bias problem of S&B Example 6.7.
///
/// Episodes start in state [`A`](Self::A), which has two actions.
/// [`RIGHT`](Self::RIGHT) ends the episode with reward 0. [`LEFT`](Self::LEFT) leads
/// with reward 0 to [`B`](Self::B), where each of many actions ends the episode with
/// a reward drawn from a normal distribution with mean −0.1 and variance 1. Left is
/// therefore the wrong choice, but among many noisy estimates in B one is usually
/// positive, and a method that takes their maximum is drawn to the left.
///
/// The number of actions depends on the state; pass
/// [`actions_in`](Self::actions_in) to [`one_step_control`].
#[derive(Clone, Debug)]
pub struct MaximizationBias {
    b_actions: usize,
    reward: Normal<f64>,
    rng: Xoshiro256PlusPlus,
    state: usize,
}

impl MaximizationBias {
    /// The start state.
    pub const A: usize = 0;
    /// The state with many actions of equal, slightly negative value.
    pub const B: usize = 1;
    /// The terminal state.
    pub const TERMINAL: usize = 2;
    /// The action in A that leads to B.
    pub const LEFT: usize = 0;
    /// The action in A that ends the episode with reward 0.
    pub const RIGHT: usize = 1;
    /// Mean reward of every action in B, and so the true value of going left.
    pub const MEAN_REWARD: f64 = -0.1;

    /// The problem with `b_actions` actions in state B.
    ///
    /// # Panics
    ///
    /// If `b_actions` is below 2.
    pub fn new(b_actions: usize) -> Self {
        assert!(b_actions >= 2, "state B needs at least 2 actions");
        Self {
            b_actions,
            reward: Normal::new(Self::MEAN_REWARD, 1.0).expect("the standard deviation is finite"),
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            state: Self::TERMINAL,
        }
    }

    /// Number of actions that exist in state `s`.
    pub fn actions_in(&self, s: usize) -> usize {
        if s == Self::B { self.b_actions } else { 2 }
    }
}

impl Environment for MaximizationBias {
    type Action = usize;

    /// `[state]`.
    fn observation_dim(&self) -> usize {
        1
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.state = Self::A;
        vec![Self::A as f64]
    }

    /// # Panics
    ///
    /// If `action` does not exist in the current state or the episode has ended.
    fn step(&mut self, action: usize) -> Step {
        assert!(
            self.state != Self::TERMINAL,
            "step called on a finished episode; call reset"
        );
        assert!(
            action < self.actions_in(self.state),
            "no action {action} in state {}",
            self.state
        );
        let (next, reward) = match (self.state, action) {
            (Self::A, Self::LEFT) => (Self::B, 0.0),
            (Self::A, _) => (Self::TERMINAL, 0.0),
            _ => (Self::TERMINAL, self.reward.sample(&mut self.rng)),
        };
        self.state = next;
        Step {
            observation: vec![next as f64],
            reward,
            terminated: next == Self::TERMINAL,
            truncated: false,
        }
    }
}

impl DiscreteActions for MaximizationBias {
    /// The largest number of actions in any state.
    fn num_actions(&self) -> usize {
        self.b_actions
    }
}

impl DiscreteStates for MaximizationBias {
    fn num_states(&self) -> usize {
        3
    }

    fn state(&self) -> usize {
        self.state
    }
}

/// One recorded episode under a fixed policy, for batch prediction.
#[derive(Clone, Debug, PartialEq)]
pub struct Episode {
    /// The visited states `s₀ … s_T`, one more than there are rewards.
    pub states: Vec<usize>,
    /// The rewards `r₁ … r_T`.
    pub rewards: Vec<f64>,
    /// Whether `s_T` is terminal. If not, the episode was cut off and the value of
    /// `s_T` stands in for the rest of the return.
    pub terminated: bool,
}

impl Episode {
    /// Record one episode of `env` under `policy`.
    pub fn record<E, R>(env: &mut E, mut policy: impl FnMut(usize) -> usize, rng: &mut R) -> Self
    where
        E: DiscreteStates + DiscreteActions,
        R: Rng + ?Sized,
    {
        env.reset(rng);
        let mut states = vec![env.state()];
        let mut rewards = Vec::new();
        loop {
            let step = env.step(policy(env.state()));
            states.push(env.state());
            rewards.push(step.reward);
            if step.done() {
                return Self {
                    states,
                    rewards,
                    terminated: step.terminated,
                };
            }
        }
    }

    /// The factor on the value of the state after step `t`: 0 at a true terminal.
    fn discount(&self, t: usize, gamma: f64) -> f64 {
        if self.terminated && t + 1 == self.rewards.len() {
            0.0
        } else {
            gamma
        }
    }
}

/// Settings of the batch methods.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchConfig {
    /// Step size `α`. The increments of a whole sweep are added up, so `α` times the
    /// number of visits to any one state must stay below about 1.
    pub alpha: f64,
    /// Discount `γ`.
    pub gamma: f64,
    /// Stop when no value changes by more than this in a sweep.
    pub tol: f64,
    /// Stop after this many sweeps in any case.
    pub max_sweeps: usize,
}

/// Repeat sweeps of summed increments until the values settle. `increments` adds
/// the errors of one episode, computed from fixed values, to its last argument.
fn batch(
    episodes: &[Episode],
    values: &mut [f64],
    cfg: &BatchConfig,
    increments: impl Fn(&Episode, &[f64], &mut [f64]),
) -> usize {
    let mut sum = vec![0.0; values.len()];
    for sweep in 1..=cfg.max_sweeps {
        sum.fill(0.0);
        for episode in episodes {
            increments(episode, values, &mut sum);
        }
        let mut change: f64 = 0.0;
        for (v, d) in values.iter_mut().zip(&sum) {
            *v += cfg.alpha * d;
            change = change.max((cfg.alpha * d).abs());
        }
        if change <= cfg.tol {
            return sweep;
        }
    }
    cfg.max_sweeps
}

/// Batch TD(0) prediction (S&B §6.3): sum `r + γ V(s') − V(s)` over every step of
/// every episode with `V` held fixed, apply `α` times the sums, and repeat.
/// Converges to [`certainty_equivalence`] if every state is left at least once.
/// Returns the number of sweeps.
///
/// Values of states that do not occur in `episodes` are left alone.
pub fn batch_td(episodes: &[Episode], values: &mut [f64], cfg: &BatchConfig) -> usize {
    batch(episodes, values, cfg, |episode, v, sum| {
        for (t, r) in episode.rewards.iter().enumerate() {
            let (s, s2) = (episode.states[t], episode.states[t + 1]);
            sum[s] += r + episode.discount(t, cfg.gamma) * v[s2] - v[s];
        }
    })
}

/// Batch constant-α Monte Carlo prediction (S&B §6.3): as [`batch_td`], but with the
/// error `Gₜ − V(sₜ)` of the whole return, at every visit. Converges to the mean
/// return observed from each state. Returns the number of sweeps.
pub fn batch_mc(episodes: &[Episode], values: &mut [f64], cfg: &BatchConfig) -> usize {
    batch(episodes, values, cfg, |episode, v, sum| {
        // Backward: Gₜ = rₜ₊₁ + γ Gₜ₊₁. A cut-off episode starts from V(s_T).
        let mut g = v[episode.states[episode.rewards.len()]];
        for (t, r) in episode.rewards.iter().enumerate().rev() {
            g = r + episode.discount(t, cfg.gamma) * g;
            sum[episode.states[t]] += g - v[episode.states[t]];
        }
    })
}

/// The certainty-equivalence values: estimate transition probabilities and mean
/// rewards by counting, then solve the Bellman equations of that model exactly. This
/// is where [`batch_td`] ends up. States that are never left get value 0, where
/// `batch_td` keeps their initial value.
///
/// With `gamma = 1` the equations have no unique solution if the data contain a loop
/// that no episode leaves; the values are then not finite.
///
/// With `N(s, s')` observed transitions, `N(s)` departures and total reward `R(s)`,
/// the equations are `N(s) V(s) − γ Σ N(s, s') V(s') = R(s)`.
pub fn certainty_equivalence(episodes: &[Episode], n_states: usize, gamma: f64) -> Vec<f64> {
    let mut a = Mat::zeros(n_states, n_states);
    let mut b = Mat::zeros(n_states, 1);
    let mut left = vec![false; n_states];
    for episode in episodes {
        for (t, r) in episode.rewards.iter().enumerate() {
            let (s, s2) = (episode.states[t], episode.states[t + 1]);
            left[s] = true;
            a[(s, s)] += 1.0;
            a[(s, s2)] -= episode.discount(t, gamma);
            b[(s, 0)] += r;
        }
    }
    for (s, _) in left.iter().enumerate().filter(|&(_, &l)| !l) {
        a[(s, s)] = 1.0;
    }
    let v = solve(a.as_ref(), b.as_ref());
    (0..n_states).map(|s| v[(s, 0)]).collect()
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;
    use crate::gridworld::{Cell, GridWorld};
    use crate::mdp::FiniteMdp;
    use crate::random_walk::RandomWalk;
    use crate::tabular::q_learning;

    fn assert_close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < tol, "entry {i}: {g} vs {w}");
        }
    }

    #[test]
    fn expected_sarsa_with_a_greedy_target_is_q_learning() {
        let cfg = TabularConfig {
            episodes: 200,
            ..TabularConfig::default()
        };
        let mut env = GridWorld::cliff_walking();
        let a = q_learning(&mut env, &cfg, &mut StdRng::seed_from_u64(3));
        let b = expected_sarsa(&mut env, &cfg, 0.0, &mut StdRng::seed_from_u64(3));
        assert_eq!(a.returns, b.returns);
        assert_eq!(a.q, b.q);
    }

    /// Exact action values of the best policy among those that explore at rate
    /// `epsilon`: iterate `V(s) = ε meanₐ Q(s, a) + (1 − ε) maxₐ Q(s, a)`.
    fn exact_q(mdp: &FiniteMdp, epsilon: f64) -> Vec<Vec<f64>> {
        let mut v = vec![0.0; mdp.num_states()];
        let lookahead = |v: &[f64], s: usize| -> Vec<f64> {
            (0..mdp.num_actions())
                .map(|a| mdp.q_value(v, 1.0, s, a))
                .collect()
        };
        for _ in 0..2000 {
            for s in (0..v.len()).filter(|&s| !mdp.is_terminal(s)) {
                v[s] = expected_value(&lookahead(&v, s), epsilon);
            }
        }
        (0..v.len()).map(|s| lookahead(&v, s)).collect()
    }

    #[test]
    fn off_policy_learning_finds_the_exact_values_of_the_target_policy() {
        // Behavior is uniformly random. The world is deterministic, so the expected
        // targets carry no noise and a constant step size converges exactly.
        // target ε = 0 covers Q-learning and double Q-learning.
        let mut env = GridWorld::new(3, 3, (0, 0));
        env.step_reward = -1.0;
        env.set(2, 2, Cell::Terminal(0.0));
        let cfg = TabularConfig {
            episodes: 3000,
            alpha: 0.5,
            epsilon: 1.0,
            ..TabularConfig::default()
        };
        for target_epsilon in [0.0, 0.3, 1.0] {
            let want = exact_q(&env.to_mdp(), target_epsilon);
            for target in [
                OneStepTarget::Expected { target_epsilon },
                OneStepTarget::DoubleExpected { target_epsilon },
            ] {
                let mut rng = StdRng::seed_from_u64(0);
                let t = one_step_control(&mut env, &cfg, target, |_| 4, &mut rng);
                for (s, row) in want.iter().enumerate().take(8) {
                    assert_close(t.q.row(s), row, 1e-6);
                }
            }
        }
    }

    #[test]
    fn mean_over_a_double_target_uses_the_other_table() {
        // Greedy for the first row is action 1; its value in the second row is 5.
        let v = epsilon_greedy_mean(&[0.0, 1.0], &[3.0, 5.0], 0.2);
        assert!((v - (0.1 * 3.0 + 0.9 * 5.0)).abs() < 1e-12);
        // Same row in both roles: the plain expectation.
        let row = [0.5, -1.0, 0.5];
        assert!((epsilon_greedy_mean(&row, &row, 0.3) - expected_value(&row, 0.3)).abs() < 1e-12);
    }

    /// Fraction of runs that go left in each episode of Example 6.7, and the mean
    /// over runs of the final Q(A, left).
    fn go_left(target: OneStepTarget, runs: u64) -> (Vec<f64>, f64) {
        let cfg = TabularConfig {
            episodes: 300,
            ..TabularConfig::default()
        };
        let mut left = vec![0.0; cfg.episodes];
        let mut q_left = 0.0;
        for seed in 0..runs {
            let mut env = MaximizationBias::new(10);
            let shape = env.clone();
            let mut rng = StdRng::seed_from_u64(seed);
            let t = one_step_control(&mut env, &cfg, target, |s| shape.actions_in(s), &mut rng);
            for (l, &len) in left.iter_mut().zip(&t.lengths) {
                *l += f64::from(u8::from(len == 2)) / runs as f64;
            }
            q_left += t.q.get(MaximizationBias::A, MaximizationBias::LEFT) / runs as f64;
        }
        (left, q_left)
    }

    #[test]
    fn double_q_learning_is_not_drawn_to_the_noisy_state() {
        let greedy = 0.0;
        let single = OneStepTarget::Expected {
            target_epsilon: greedy,
        };
        let double = OneStepTarget::DoubleExpected {
            target_epsilon: greedy,
        };
        let (q, q_value) = go_left(single, 1000);
        let (dq, dq_value) = go_left(double, 1000);
        let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        let peak = |x: &[f64]| x.iter().copied().fold(0.0, f64::max);
        // Q-learning first learns to prefer left; double Q-learning never does.
        assert!(peak(&q) > 0.6, "peak {:.3}", peak(&q));
        assert!(peak(&dq[20..]) < 0.5, "peak {:.3}", peak(&dq[20..]));
        // Near the end double Q-learning is close to the 5 % of pure exploration.
        let (q_end, dq_end) = (mean(&q[250..]), mean(&dq[250..]));
        assert!(q_end > dq_end + 0.02, "{q_end:.3} vs {dq_end:.3}");
        assert!((0.045..0.08).contains(&dq_end), "{dq_end:.3}");
        // The true value is −0.1, and both start at 0.
        assert!(q_value > dq_value, "{q_value:.3} vs {dq_value:.3}");
    }

    const BATCH: BatchConfig = BatchConfig {
        alpha: 0.01,
        gamma: 1.0,
        tol: 1e-12,
        max_sweeps: 100_000,
    };

    #[test]
    fn you_are_the_predictor() {
        // S&B Example 6.4. A = 0, B = 1, terminal = 2: one episode A, 0, B, 0;
        // six episodes B, 1; one episode B, 0.
        let from_b = |r: f64| Episode {
            states: vec![1, 2],
            rewards: vec![r],
            terminated: true,
        };
        let mut episodes = vec![Episode {
            states: vec![0, 1, 2],
            rewards: vec![0.0, 0.0],
            terminated: true,
        }];
        episodes.extend((0..6).map(|_| from_b(1.0)));
        episodes.push(from_b(0.0));

        let mut td = [0.5, 0.5, 0.0];
        assert!(batch_td(&episodes, &mut td, &BATCH) < BATCH.max_sweeps);
        assert_close(&td, &[0.75, 0.75, 0.0], 1e-8);
        assert_close(&certainty_equivalence(&episodes, 3, 1.0), &td, 1e-8);

        let mut mc = [0.5, 0.5, 0.0];
        assert!(batch_mc(&episodes, &mut mc, &BATCH) < BATCH.max_sweeps);
        assert_close(&mc, &[0.0, 0.75, 0.0], 1e-8);
    }

    #[test]
    fn batch_methods_reach_their_fixed_points_on_the_random_walk() {
        let mut env = RandomWalk::new(5, 0.0);
        let mut rng = StdRng::seed_from_u64(1);
        let mut episodes: Vec<Episode> = (0..20)
            .map(|_| Episode::record(&mut env, |_| 0, &mut rng))
            .collect();
        // Cut one episode short, so that bootstrapping at a truncation is covered.
        let long = episodes
            .iter_mut()
            .find(|e| e.rewards.len() > 5)
            .expect("some walk is long");
        long.states.truncate(4);
        long.rewards.truncate(3);
        long.terminated = false;

        let cfg = BatchConfig {
            gamma: 0.9,
            ..BATCH
        };
        let mut td = vec![0.0; 7];
        batch_td(&episodes, &mut td, &cfg);
        assert_close(&td, &certainty_equivalence(&episodes, 7, 0.9), 1e-8);

        // Monte Carlo on the finished episodes: the mean return of every visit.
        episodes.retain(|e| e.terminated);
        let (mut sums, mut visits) = ([0.0; 7], [0.0_f64; 7]);
        for e in &episodes {
            for (t, &s) in e.states[..e.rewards.len()].iter().enumerate() {
                let steps_left = e.rewards.len() - 1 - t;
                sums[s] += 0.9_f64.powf(steps_left as f64) * e.rewards[e.rewards.len() - 1];
                visits[s] += 1.0;
            }
        }
        let means: Vec<f64> = (0..7).map(|s| sums[s] / visits[s].max(1.0)).collect();
        let mut mc = vec![0.0; 7];
        batch_mc(&episodes, &mut mc, &cfg);
        assert_close(&mc, &means, 1e-8);
    }

    #[test]
    #[should_panic(expected = "no action 2 in state 0")]
    fn state_a_has_only_two_actions() {
        let mut env = MaximizationBias::new(10);
        env.reset(&mut StdRng::seed_from_u64(0));
        env.step(2);
    }
}
