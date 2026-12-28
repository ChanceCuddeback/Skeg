//! Access control to a set of servers (S&B Example 10.2), a continuing task, and its
//! exact solution under the average-reward criterion.
//!
//! Customers of different priorities wait in a queue that never empties. The agent
//! sees the first one and the number of free servers, and either gives the customer
//! a server, which pays the customer's priority, or turns the customer away. A server
//! given to a cheap customer now may be missing for a valuable one later.
//!
//! [`relative_value_iteration`] finds the best policy when the model is known. Without
//! a discount, the plain values grow by the average reward `g` in every sweep.
//! Subtracting that growth leaves the differential values `h`, which solve
//! `g + h(s) = maxₐ Σ P(s', r | s, a) [r + h(s')]`.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::mdp::{FiniteMdp, Outcome};
use crate::tabular::QTable;

/// The access-control queue. Action [`REJECT`](Self::REJECT) turns the customer away
/// and [`ACCEPT`](Self::ACCEPT) assigns a server.
///
/// The state is the number of free servers and the index of the first customer's
/// priority, packed as `free · priorities + index` (see [`index`](Self::index)). The
/// observation is `[state]`. Accepting with no free server does the same as rejecting.
///
/// In every step each busy server becomes free with probability `free_probability`.
/// This includes the server that was assigned in the same step; the book leaves that
/// detail open. Episodes never end.
#[derive(Clone, Debug)]
pub struct AccessControl {
    servers: usize,
    priorities: Vec<f64>,
    free_probability: f64,
    rng: Xoshiro256PlusPlus,
    free: usize,
    customer: usize,
}

impl AccessControl {
    /// Turn the customer away: no reward.
    pub const REJECT: usize = 0;
    /// Assign a free server: the reward is the customer's priority.
    pub const ACCEPT: usize = 1;

    /// A queue with customers of the given `priorities`, all equally likely.
    ///
    /// # Panics
    ///
    /// If there are no servers or no priorities, or `free_probability` is not in `(0, 1]`.
    pub fn new(servers: usize, priorities: &[f64], free_probability: f64) -> Self {
        assert!(
            servers > 0 && !priorities.is_empty(),
            "need servers and customers"
        );
        assert!(
            free_probability > 0.0 && free_probability <= 1.0,
            "servers must become free at some point"
        );
        Self {
            servers,
            priorities: priorities.to_vec(),
            free_probability,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            free: servers,
            customer: 0,
        }
    }

    /// Number of servers.
    pub fn servers(&self) -> usize {
        self.servers
    }

    /// What each kind of customer pays.
    pub fn priorities(&self) -> &[f64] {
        &self.priorities
    }

    /// The state index for `free` servers and a customer who pays `priorities()[customer]`.
    pub fn index(&self, free: usize, customer: usize) -> usize {
        free * self.priorities.len() + customer
    }

    /// Free servers after the assignment, and the reward.
    fn assign(&self, free: usize, customer: usize, action: usize) -> (usize, f64) {
        if action == Self::ACCEPT && free > 0 {
            (free - 1, self.priorities[customer])
        } else {
            (free, 0.0)
        }
    }

    /// The exact transition model.
    pub fn model(&self) -> FiniteMdp {
        let kinds = self.priorities.len();
        let mut mdp = FiniteMdp::new(self.num_states(), 2);
        for free in 0..=self.servers {
            for customer in 0..kinds {
                for action in [Self::REJECT, Self::ACCEPT] {
                    let (left, reward) = self.assign(free, customer, action);
                    let released = binomial(self.servers - left, self.free_probability);
                    let outcomes = released
                        .iter()
                        .enumerate()
                        .flat_map(|(k, &p)| {
                            (0..kinds).map(move |next| Outcome {
                                prob: p / kinds as f64,
                                next: (left + k) * kinds + next,
                                reward,
                            })
                        })
                        .collect();
                    mdp.set(self.index(free, customer), action, outcomes);
                }
            }
        }
        mdp
    }
}

/// The 10 servers of Example 10.2, customers who pay 1, 2, 4 or 8, and a probability
/// of 0.06 that a busy server becomes free.
impl Default for AccessControl {
    fn default() -> Self {
        Self::new(10, &[1.0, 2.0, 4.0, 8.0], 0.06)
    }
}

/// Probabilities of `0..=n` successes in `n` trials.
fn binomial(n: usize, p: f64) -> Vec<f64> {
    let mut probs = vec![1.0];
    for _ in 0..n {
        let mut next = vec![0.0; probs.len() + 1];
        for (k, q) in probs.iter().enumerate() {
            next[k] += q * (1.0 - p);
            next[k + 1] += q * p;
        }
        probs = next;
    }
    probs
}

impl Environment for AccessControl {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        1
    }

    /// All servers free and a random customer.
    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.free = self.servers;
        self.customer = self.rng.random_range(0..self.priorities.len());
        vec![self.state() as f64]
    }

    fn step(&mut self, action: usize) -> Step {
        assert!(action < 2, "access control has 2 actions, got {action}");
        let (left, reward) = self.assign(self.free, self.customer, action);
        let released = (left..self.servers)
            .filter(|_| self.rng.random_bool(self.free_probability))
            .count();
        self.free = left + released;
        self.customer = self.rng.random_range(0..self.priorities.len());
        Step {
            observation: vec![self.state() as f64],
            reward,
            terminated: false,
            truncated: false,
        }
    }
}

impl DiscreteActions for AccessControl {
    fn num_actions(&self) -> usize {
        2
    }
}

impl DiscreteStates for AccessControl {
    fn num_states(&self) -> usize {
        (self.servers + 1) * self.priorities.len()
    }

    fn state(&self) -> usize {
        self.index(self.free, self.customer)
    }
}

/// The solution of a continuing MDP under the average-reward criterion.
#[derive(Clone, Debug)]
pub struct DifferentialSolution {
    /// The average reward per step `g`.
    pub average_reward: f64,
    /// Differential action values `q(s, a) = Σ P(s', r | s, a) [r − g + h(s')]`. The
    /// constant they leave open is fixed by `h(0) = 0`.
    pub q: QTable,
    /// Number of sweeps.
    pub iterations: usize,
}

/// The best policy among those that explore with probability `epsilon`, by relative
/// value iteration: apply the Bellman operator, then subtract the value of state 0.
///
/// `epsilon = 0` gives the optimal policy. A positive `epsilon` gives what on-policy
/// learning with ε-greedy exploration can reach at best: the operator then uses
/// `(1 − ε) maxₐ q + ε meanₐ q`, over the legal actions.
///
/// Stops when all states grow by the same amount to within `tol`, or after `max_iter`
/// sweeps. Every policy must lead to one recurrent, aperiodic class of states.
///
/// # Panics
///
/// If the MDP has a terminal state, or `epsilon` is outside `[0, 1]`.
pub fn relative_value_iteration(
    mdp: &FiniteMdp,
    epsilon: f64,
    tol: f64,
    max_iter: usize,
) -> DifferentialSolution {
    let (n_states, n_actions) = (mdp.num_states(), mdp.num_actions());
    assert!(
        (0..n_states).all(|s| !mdp.is_terminal(s)),
        "a continuing task has no terminal states"
    );
    assert!((0.0..=1.0).contains(&epsilon), "epsilon must be in [0, 1]");
    let mut h = vec![0.0; n_states];
    let mut average_reward = 0.0;
    let mut iterations = 0;
    while iterations < max_iter {
        iterations += 1;
        let backed_up: Vec<f64> = (0..n_states)
            .map(|s| {
                let (_, best) = mdp.greedy(&h, 1.0, s);
                let legal = mdp.legal_actions(s);
                let (sum, count) = legal.fold((0.0, 0), |(sum, count), a| {
                    (sum + mdp.q_value(&h, 1.0, s, a), count + 1)
                });
                (1.0 - epsilon) * best + epsilon * sum / f64::from(count)
            })
            .collect();
        // The growth in one sweep brackets the average reward from both sides.
        let (lo, hi) = backed_up
            .iter()
            .zip(&h)
            .map(|(new, old)| new - old)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), d| {
                (lo.min(d), hi.max(d))
            });
        average_reward = f64::midpoint(lo, hi);
        h = backed_up.iter().map(|v| v - backed_up[0]).collect();
        if hi - lo < tol {
            break;
        }
    }
    let mut q = QTable::new(n_states, n_actions, 0.0);
    for s in 0..n_states {
        for a in 0..n_actions {
            *q.get_mut(s, a) = mdp.q_value(&h, 1.0, s, a) - average_reward;
        }
    }
    DifferentialSolution {
        average_reward,
        q,
        iterations,
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;

    /// Mean reward per step over a long run of `policy(state)`.
    fn simulate(env: &mut AccessControl, policy: impl Fn(usize) -> usize, steps: u32) -> f64 {
        env.reset(&mut StdRng::seed_from_u64(0));
        let total: f64 = (0..steps)
            .map(|_| env.step(policy(env.state())).reward)
            .sum();
        total / f64::from(steps)
    }

    #[test]
    fn one_server_has_a_closed_form() {
        // One server, customers who all pay 1: always accept. The server is taken with
        // certainty when free and freed with probability p, so in the long run a
        // fraction p of the steps finds it free.
        let p = 0.3;
        let env = AccessControl::new(1, &[1.0], p);
        let sol = relative_value_iteration(&env.model(), 0.0, 1e-12, 10_000);
        assert!((sol.average_reward - p).abs() < 1e-10);
        assert_eq!(sol.q.greedy(env.index(1, 0)), AccessControl::ACCEPT);
    }

    #[test]
    fn the_solution_satisfies_the_differential_bellman_equation() {
        let env = AccessControl::default();
        let mdp = env.model();
        for epsilon in [0.0, 0.1] {
            let sol = relative_value_iteration(&mdp, epsilon, 1e-11, 10_000);
            assert!(sol.iterations < 10_000);
            let h: Vec<f64> = (0..44)
                .map(|s| {
                    let mean = f64::midpoint(sol.q.get(s, 0), sol.q.get(s, 1));
                    (1.0 - epsilon) * sol.q.max(s) + epsilon * mean
                })
                .collect();
            for s in 0..44 {
                for a in 0..2 {
                    let want = mdp.q_value(&h, 1.0, s, a) - sol.average_reward;
                    assert!((sol.q.get(s, a) - want).abs() < 1e-8);
                }
            }
        }
    }

    #[test]
    fn simulating_the_optimal_policy_earns_the_computed_average() {
        let mut env = AccessControl::default();
        let sol = relative_value_iteration(&env.model(), 0.0, 1e-10, 10_000);
        let policy = sol.q.greedy_policy();
        let optimal = simulate(&mut env, |s| policy[s], 1_000_000);
        assert!((optimal - sol.average_reward).abs() < 0.02, "{optimal}");
        // Accepting everyone keeps the servers busy with cheap customers.
        let greedy = simulate(&mut env, |_| AccessControl::ACCEPT, 1_000_000);
        assert!(greedy < optimal - 0.2, "{greedy} vs {optimal}");
    }

    #[test]
    fn a_better_customer_is_never_harder_to_accept() {
        let env = AccessControl::default();
        let sol = relative_value_iteration(&env.model(), 0.0, 1e-10, 10_000);
        let gain = |free, customer| {
            let s = env.index(free, customer);
            sol.q.get(s, AccessControl::ACCEPT) - sol.q.get(s, AccessControl::REJECT)
        };
        for free in 1..=10 {
            for customer in 1..4 {
                assert!(gain(free, customer) > gain(free, customer - 1));
            }
            // Those who pay most are always accepted.
            assert!(gain(free, 3) > 0.0);
        }
        for customer in 0..4 {
            for free in 2..=10 {
                assert!(gain(free, customer) > gain(free - 1, customer));
            }
        }
    }
}
