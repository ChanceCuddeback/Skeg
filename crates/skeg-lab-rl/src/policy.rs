//! Stochastic policies on finite state and action sets.
//!
//! A [`TabularPolicy`] stores `π(a | s)` for every pair. Exact policy evaluation,
//! importance sampling, Expected SARSA and tree backups all need these
//! probabilities, not just a sampled action.

use rand::{Rng, RngExt};

use crate::policy_gradient::sample_index;
use crate::tabular::QTable;

/// Action probabilities `π(a | s)` for every state.
#[derive(Clone, Debug, PartialEq)]
pub struct TabularPolicy {
    n_actions: usize,
    /// Indexed by `s * n_actions + a`.
    probs: Vec<f64>,
}

impl TabularPolicy {
    /// Every action equally likely in every state.
    pub fn uniform(n_states: usize, n_actions: usize) -> Self {
        Self {
            n_actions,
            probs: vec![1.0 / n_actions as f64; n_states * n_actions],
        }
    }

    /// Always take `actions[s]` in state `s`.
    ///
    /// # Panics
    ///
    /// If an action is not below `n_actions`.
    pub fn deterministic(actions: &[usize], n_actions: usize) -> Self {
        let mut probs = vec![0.0; actions.len() * n_actions];
        for (row, &a) in probs.chunks_exact_mut(n_actions).zip(actions) {
            row[a] = 1.0;
        }
        Self { n_actions, probs }
    }

    /// Greedy for `q` with probability `1 − epsilon`, otherwise uniformly random.
    /// Tied greedy actions share the greedy probability, which matches
    /// [`epsilon_greedy`](crate::epsilon_greedy).
    pub fn epsilon_greedy(q: &QTable, epsilon: f64) -> Self {
        let mut policy = Self::uniform(q.num_states(), q.num_actions());
        for s in 0..q.num_states() {
            policy.set(s, &epsilon_greedy_probs(q.row(s), epsilon));
        }
        policy
    }

    /// Number of states.
    pub fn num_states(&self) -> usize {
        self.probs.len() / self.n_actions
    }

    /// Number of actions.
    pub fn num_actions(&self) -> usize {
        self.n_actions
    }

    /// `π(a | s)`.
    pub fn prob(&self, s: usize, a: usize) -> f64 {
        self.probs[s * self.n_actions + a]
    }

    /// `π(· | s)`.
    pub fn row(&self, s: usize) -> &[f64] {
        &self.probs[s * self.n_actions..(s + 1) * self.n_actions]
    }

    /// Replace `π(· | s)`.
    ///
    /// # Panics
    ///
    /// If `probs` has the wrong length, a negative entry, or does not sum to 1.
    pub fn set(&mut self, s: usize, probs: &[f64]) {
        assert_eq!(probs.len(), self.n_actions, "one probability per action");
        let total: f64 = probs.iter().sum();
        assert!(
            probs.iter().all(|&p| p >= 0.0) && (total - 1.0).abs() < 1e-9,
            "invalid probabilities for state {s}: {probs:?}"
        );
        self.probs[s * self.n_actions..(s + 1) * self.n_actions].copy_from_slice(probs);
    }

    /// Draw an action from `π(· | s)`.
    pub fn sample<R: Rng + ?Sized>(&self, s: usize, rng: &mut R) -> usize {
        sample_index(self.row(s), rng)
    }
}

/// The ε-greedy probabilities for one row of action values.
/// Tied greedy actions share the greedy probability.
#[expect(
    clippy::float_cmp,
    reason = "a tie means bit-identical values, e.g. all still at their initial value"
)]
pub fn epsilon_greedy_probs(values: &[f64], epsilon: f64) -> Vec<f64> {
    let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ties = values.iter().filter(|&&v| v == best).count() as f64;
    let explore = epsilon / values.len() as f64;
    values
        .iter()
        .map(|&v| {
            explore
                + if v == best {
                    (1.0 - epsilon) / ties
                } else {
                    0.0
                }
        })
        .collect()
}

/// The index of the largest value, ties broken at random.
///
/// # Panics
///
/// If `values` is empty.
#[expect(
    clippy::float_cmp,
    reason = "a tie means bit-identical values, e.g. all still at their initial value"
)]
pub fn argmax_random_tie<R: Rng + ?Sized>(values: &[f64], rng: &mut R) -> usize {
    assert!(!values.is_empty(), "argmax of nothing");
    let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut ties = values.iter().enumerate().filter(|&(_, &v)| v == best);
    let count = ties.clone().count();
    let pick = if count > 1 {
        rng.random_range(0..count)
    } else {
        0
    };
    ties.nth(pick).map_or(0, |(i, _)| i)
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn epsilon_greedy_splits_ties() {
        let p = epsilon_greedy_probs(&[1.0, 3.0, 3.0, 0.0], 0.2);
        for (a, b) in p.iter().zip([0.05, 0.45, 0.45, 0.05]) {
            assert!((a - b).abs() < 1e-12, "{p:?}");
        }
    }

    #[test]
    fn sampling_follows_the_probabilities() {
        let mut policy = TabularPolicy::uniform(2, 3);
        policy.set(1, &[0.2, 0.0, 0.8]);
        let mut rng = StdRng::seed_from_u64(0);
        let mut counts = [0u32; 3];
        for _ in 0..10_000 {
            counts[policy.sample(1, &mut rng)] += 1;
        }
        assert_eq!(counts[1], 0);
        assert!((f64::from(counts[2]) / 1e4 - 0.8).abs() < 0.02);
    }

    #[test]
    fn deterministic_policy_puts_all_mass_on_one_action() {
        let policy = TabularPolicy::deterministic(&[2, 0], 3);
        assert_eq!(policy.row(0), [0.0, 0.0, 1.0]);
        assert_eq!(policy.row(1), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn argmax_reaches_every_tie() {
        let mut rng = StdRng::seed_from_u64(0);
        let mut seen = [false; 4];
        for _ in 0..100 {
            seen[argmax_random_tie(&[1.0, 0.0, 1.0, 1.0], &mut rng)] = true;
        }
        assert_eq!(seen, [true, false, true, true]);
    }

    #[test]
    #[should_panic(expected = "invalid probabilities")]
    fn rejects_probabilities_that_do_not_sum_to_one() {
        TabularPolicy::uniform(1, 2).set(0, &[0.5, 0.4]);
    }
}
