//! Finite Markov decision processes and dynamic programming.
//!
//! When the model `P(s', r | s, a)` is known, the Bellman equations can be solved
//! directly. [`value_iteration`] applies the optimality operator
//! `V(s) ← maxₐ Σ P(s', r | s, a) [r + γ V(s')]` until it converges;
//! [`policy_iteration`] alternates exact [`policy_evaluation`] with greedy
//! improvement. Both return an optimal policy.
//!
//! The pieces are also available one by one (S&B Ch. 3 and 4):
//!
//! * **Prediction** for a stochastic [`TabularPolicy`]: [`evaluate_policy`] repeats
//!   the expectation backup `V(s) ← Σₐ π(a | s) Σ P(s', r | s, a) [r + γ V(s')]`
//!   (§4.1), and [`evaluate_policy_exact`] solves the same equations as one linear
//!   system (§3.5).
//! * **Improvement**: [`action_values`] turns `V` into `Q`, and [`improve_policy`]
//!   returns the policy that is greedy for it, sharing the probability among ties
//!   (§4.2).
//! * **Control**: [`policy_iteration_steps`] keeps every intermediate policy (§4.3),
//!   [`value_iteration_history`] every intermediate value function (§4.4),
//!   [`async_value_iteration`] backs up states in any order (§4.5), and
//!   [`modified_policy_iteration`] sits between value and policy iteration (§4.6).
//!
//! # States where some actions are not allowed
//!
//! Every state has the same number of actions, `0..num_actions()`. Mark a pair the
//! problem forbids with [`FiniteMdp::set_illegal`]. Its Q-value is then `−∞`, so
//! no maximization can pick it, and evaluating a policy that uses it panics. This
//! is different from a pair that was never set: that one has no outcomes and so a
//! Q-value of 0, which would look attractive wherever the true values are negative.

use skeg_lab_core::{Mat, linalg};

use crate::policy::TabularPolicy;
use crate::tabular::QTable;

/// One possible result of taking an action: next state `next` with reward
/// `reward`, with probability `prob`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    /// Probability of this outcome.
    pub prob: f64,
    /// Next state.
    pub next: usize,
    /// Reward for the transition.
    pub reward: f64,
}

/// A finite MDP given by its full transition model.
///
/// Terminal states have value 0 and no actions; their outcome lists are ignored.
#[derive(Clone, Debug)]
pub struct FiniteMdp {
    n_states: usize,
    n_actions: usize,
    /// Indexed by `s * n_actions + a`.
    outcomes: Vec<Vec<Outcome>>,
    terminal: Vec<bool>,
    /// Actions that must never be chosen, indexed like `outcomes`.
    illegal: Vec<bool>,
}

impl FiniteMdp {
    /// An MDP with no transitions defined yet; fill it with [`set`](Self::set).
    pub fn new(n_states: usize, n_actions: usize) -> Self {
        Self {
            n_states,
            n_actions,
            outcomes: vec![Vec::new(); n_states * n_actions],
            terminal: vec![false; n_states],
            illegal: vec![false; n_states * n_actions],
        }
    }

    /// Number of states.
    pub fn num_states(&self) -> usize {
        self.n_states
    }

    /// Number of actions.
    pub fn num_actions(&self) -> usize {
        self.n_actions
    }

    /// Define the outcomes of action `a` in state `s`.
    ///
    /// # Panics
    ///
    /// If an index is out of range, a probability is negative, or the
    /// probabilities do not sum to 1.
    pub fn set(&mut self, s: usize, a: usize, outcomes: Vec<Outcome>) {
        assert!(
            s < self.n_states && a < self.n_actions,
            "index out of range"
        );
        assert!(
            outcomes
                .iter()
                .all(|o| o.prob >= 0.0 && o.next < self.n_states),
            "invalid outcome for (s = {s}, a = {a})"
        );
        let total: f64 = outcomes.iter().map(|o| o.prob).sum();
        assert!(
            (total - 1.0).abs() < 1e-9,
            "probabilities for (s = {s}, a = {a}) sum to {total}"
        );
        self.outcomes[s * self.n_actions + a] = outcomes;
        self.illegal[s * self.n_actions + a] = false;
    }

    /// Forbid action `a` in state `s`: its outcomes are dropped, its Q-value becomes
    /// `−∞`, and no solver chooses it. A later [`set`](Self::set) allows it again.
    ///
    /// A state that is not terminal needs at least one legal action.
    ///
    /// # Panics
    ///
    /// If an index is out of range.
    pub fn set_illegal(&mut self, s: usize, a: usize) {
        assert!(
            s < self.n_states && a < self.n_actions,
            "index out of range"
        );
        self.outcomes[s * self.n_actions + a].clear();
        self.illegal[s * self.n_actions + a] = true;
    }

    /// Whether action `a` may be taken in state `s`, that is, whether it was not
    /// forbidden with [`set_illegal`](Self::set_illegal).
    pub fn is_legal(&self, s: usize, a: usize) -> bool {
        !self.illegal[s * self.n_actions + a]
    }

    /// The legal actions of state `s`, in increasing order.
    pub fn legal_actions(&self, s: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.n_actions).filter(move |&a| self.is_legal(s, a))
    }

    /// Mark `s` as terminal.
    pub fn set_terminal(&mut self, s: usize) {
        self.terminal[s] = true;
    }

    /// Whether `s` is terminal.
    pub fn is_terminal(&self, s: usize) -> bool {
        self.terminal[s]
    }

    /// Outcomes of action `a` in state `s`.
    pub fn outcomes(&self, s: usize, a: usize) -> &[Outcome] {
        &self.outcomes[s * self.n_actions + a]
    }

    /// One-step lookahead `Q(s, a) = Σ P(s', r | s, a) [r + γ V(s')]`, or `−∞` for an
    /// illegal action.
    pub fn q_value(&self, values: &[f64], gamma: f64, s: usize, a: usize) -> f64 {
        if !self.is_legal(s, a) {
            return f64::NEG_INFINITY;
        }
        self.outcomes(s, a)
            .iter()
            .map(|o| o.prob * (o.reward + gamma * values[o.next]))
            .sum()
    }

    /// The greedy action in `s` with respect to `values` and its Q-value.
    /// Ties go to the lowest action index. Returns `(0, 0.0)` for terminal states.
    pub fn greedy(&self, values: &[f64], gamma: f64, s: usize) -> (usize, f64) {
        if self.terminal[s] {
            return (0, 0.0);
        }
        (0..self.n_actions)
            .map(|a| (a, self.q_value(values, gamma, s, a)))
            .fold((0, f64::NEG_INFINITY), |best, cur| {
                if cur.1 > best.1 + 1e-12 { cur } else { best }
            })
    }
}

/// Result of a dynamic-programming solve.
#[derive(Clone, Debug)]
pub struct DpSolution {
    /// Optimal state values `V*(s)`.
    pub values: Vec<f64>,
    /// A greedy (optimal) action per state; arbitrary (0) for terminal states.
    pub policy: Vec<usize>,
    /// Sweeps (value iteration) or improvement steps (policy iteration).
    pub iterations: usize,
    /// Per iteration: largest value change (value iteration) or number of
    /// states whose action changed (policy iteration).
    pub history: Vec<f64>,
}

/// Value iteration: sweep the Bellman optimality backup until the largest change
/// in a sweep falls below `tol`, or `max_iter` sweeps.
///
/// Updates in place (Gauss–Seidel), which converges at least as fast as the
/// two-array (Jacobi) form.
///
/// # Panics
///
/// If `gamma` is outside `[0, 1]`.
pub fn value_iteration(mdp: &FiniteMdp, gamma: f64, tol: f64, max_iter: usize) -> DpSolution {
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
    let mut values = vec![0.0; mdp.num_states()];
    let mut history = Vec::new();
    for _ in 0..max_iter {
        let mut delta: f64 = 0.0;
        for s in 0..mdp.num_states() {
            if mdp.is_terminal(s) {
                continue;
            }
            let (_, best) = mdp.greedy(&values, gamma, s);
            delta = delta.max((best - values[s]).abs());
            values[s] = best;
        }
        history.push(delta);
        if delta < tol {
            break;
        }
    }
    let policy = (0..mdp.num_states())
        .map(|s| mdp.greedy(&values, gamma, s).0)
        .collect();
    DpSolution {
        values,
        policy,
        iterations: history.len(),
        history,
    }
}

/// Iterative policy evaluation: `V^π` for the deterministic `policy`, to within
/// `tol` (largest change in a sweep), or after `max_iter` sweeps.
///
/// # Panics
///
/// If `policy` has the wrong length or takes an illegal action, or `gamma` is
/// outside `[0, 1]`.
pub fn policy_evaluation(
    mdp: &FiniteMdp,
    policy: &[usize],
    gamma: f64,
    tol: f64,
    max_iter: usize,
) -> Vec<f64> {
    assert_eq!(policy.len(), mdp.num_states(), "one action per state");
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
    assert_deterministic_legal(mdp, policy);
    let mut values = vec![0.0; mdp.num_states()];
    for _ in 0..max_iter {
        let mut delta: f64 = 0.0;
        for s in 0..mdp.num_states() {
            if mdp.is_terminal(s) {
                continue;
            }
            let v = mdp.q_value(&values, gamma, s, policy[s]);
            delta = delta.max((v - values[s]).abs());
            values[s] = v;
        }
        if delta < tol {
            break;
        }
    }
    values
}

/// Policy iteration: evaluate the current policy, act greedily on its values,
/// and repeat until the policy stops changing (or `max_iter` improvements).
///
/// Starts from the first legal action of every state (action 0 unless forbidden). With `gamma = 1`, that policy must reach a
/// terminal state with probability 1, or its evaluation will not converge;
/// `max_iter` then caps each evaluation at `max_iter` sweeps.
pub fn policy_iteration(mdp: &FiniteMdp, gamma: f64, tol: f64, max_iter: usize) -> DpSolution {
    let mut policy = first_legal_policy(mdp);
    let mut values = vec![0.0; mdp.num_states()];
    let mut history = Vec::new();
    for _ in 0..max_iter {
        values = policy_evaluation(mdp, &policy, gamma, tol, max_iter);
        let mut changed = 0usize;
        for (s, action) in policy.iter_mut().enumerate() {
            let (best, best_q) = mdp.greedy(&values, gamma, s);
            // Only switch on a strict improvement, so ties cannot cycle.
            if best != *action && best_q > mdp.q_value(&values, gamma, s, *action) + tol {
                *action = best;
                changed += 1;
            }
        }
        history.push(changed as f64);
        if changed == 0 {
            break;
        }
    }
    DpSolution {
        values,
        policy,
        iterations: history.len(),
        history,
    }
}

/// The lowest-numbered legal action of every state (0 for terminal states).
fn first_legal_policy(mdp: &FiniteMdp) -> Vec<usize> {
    (0..mdp.num_states())
        .map(|s| {
            if mdp.is_terminal(s) {
                0
            } else {
                mdp.legal_actions(s).next().unwrap_or(0)
            }
        })
        .collect()
}

fn assert_deterministic_legal(mdp: &FiniteMdp, policy: &[usize]) {
    for (s, &a) in policy.iter().enumerate() {
        assert!(
            mdp.is_terminal(s) || mdp.is_legal(s, a),
            "policy takes illegal action {a} in state {s}"
        );
    }
}

/// Check that `policy` fits `mdp` and gives illegal actions no probability.
fn assert_policy(mdp: &FiniteMdp, policy: &TabularPolicy, gamma: f64) {
    assert_eq!(policy.num_states(), mdp.num_states(), "one row per state");
    assert_eq!(
        policy.num_actions(),
        mdp.num_actions(),
        "one column per action"
    );
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
    for s in (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s)) {
        for a in 0..mdp.num_actions() {
            assert!(
                mdp.is_legal(s, a) || policy.prob(s, a) <= 0.0,
                "policy takes illegal action {a} in state {s}"
            );
        }
    }
}

/// How a sweep over the states stores its results.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sweep {
    /// One array (Gauss–Seidel): each backup overwrites the old value at once, so
    /// later states of the same sweep already use it. Usually converges faster, and
    /// the intermediate values depend on the order of the states.
    #[default]
    InPlace,
    /// Two arrays (Jacobi): every backup of a sweep reads the values from before the
    /// sweep. After `k` sweeps from zero, `V(s)` is exactly the expected return of
    /// the next `k` steps.
    TwoArray,
}

/// Result of iterative [`evaluate_policy`].
#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    /// State values `V^π(s)`, 0 for terminal states.
    pub values: Vec<f64>,
    /// Largest value change in each sweep; its length is the number of sweeps.
    pub history: Vec<f64>,
}

/// Replace `values[s]` by `backup(values, s)` for every non-terminal state and
/// return the largest change.
fn sweep_states(
    mdp: &FiniteMdp,
    values: &mut [f64],
    sweep: Sweep,
    backup: impl Fn(&[f64], usize) -> f64,
) -> f64 {
    assert_eq!(values.len(), mdp.num_states(), "one value per state");
    let states = (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s));
    let mut delta: f64 = 0.0;
    match sweep {
        Sweep::InPlace => {
            for s in states {
                let v = backup(values, s);
                delta = delta.max((v - values[s]).abs());
                values[s] = v;
            }
        }
        Sweep::TwoArray => {
            let old = values.to_vec();
            for s in states {
                values[s] = backup(&old, s);
                delta = delta.max((values[s] - old[s]).abs());
            }
        }
    }
    delta
}

/// One sweep of iterative policy evaluation (S&B §4.1): replace every `V(s)` by its
/// expected one-step backup under `policy`. Returns the largest change.
///
/// Calling this in a loop shows how the values develop (S&B Fig. 4.1);
/// [`evaluate_policy`] is that loop with a stopping rule.
///
/// # Panics
///
/// If the sizes of `mdp`, `policy` and `values` differ, `policy` gives an illegal
/// action a positive probability, or `gamma` is outside `[0, 1]`.
pub fn policy_evaluation_sweep(
    mdp: &FiniteMdp,
    policy: &TabularPolicy,
    gamma: f64,
    values: &mut [f64],
    sweep: Sweep,
) -> f64 {
    assert_policy(mdp, policy, gamma);
    sweep_states(mdp, values, sweep, |v, s| {
        // Skip unused actions: an illegal one has Q = −∞, and 0 · ∞ is not a number.
        policy
            .row(s)
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 0.0)
            .map(|(a, &p)| p * mdp.q_value(v, gamma, s, a))
            .sum()
    })
}

/// Iterative policy evaluation for a stochastic policy (S&B §4.1): sweep from
/// `V = 0` until the largest change in a sweep falls below `tol`, or for
/// `max_sweeps` sweeps.
///
/// With `gamma = 1` the policy must reach a terminal state from everywhere;
/// otherwise the values may grow without bound and only `max_sweeps` stops the loop.
///
/// # Panics
///
/// As [`policy_evaluation_sweep`].
pub fn evaluate_policy(
    mdp: &FiniteMdp,
    policy: &TabularPolicy,
    gamma: f64,
    tol: f64,
    max_sweeps: usize,
    sweep: Sweep,
) -> Evaluation {
    let mut values = vec![0.0; mdp.num_states()];
    let mut history = Vec::new();
    for _ in 0..max_sweeps {
        let delta = policy_evaluation_sweep(mdp, policy, gamma, &mut values, sweep);
        history.push(delta);
        if delta < tol {
            break;
        }
    }
    Evaluation { values, history }
}

/// Exact `V^π`: the Bellman equations of a fixed policy are linear in the values, so
/// solve `(I − γ P^π) V = r^π` directly (S&B Eq. 3.14).
///
/// The dense solve costs `O(n³)` for `n` states, which is fine up to a few thousand.
///
/// Returns `None` if `gamma` is 1 and some state never reaches a terminal state
/// under `policy`: the matrix is then singular and the values are not defined by
/// these equations.
///
/// # Panics
///
/// If the sizes of `mdp` and `policy` differ, `policy` gives an illegal action a
/// positive probability, or `gamma` is outside `[0, 1]`.
pub fn evaluate_policy_exact(
    mdp: &FiniteMdp,
    policy: &TabularPolicy,
    gamma: f64,
) -> Option<Vec<f64>> {
    assert_policy(mdp, policy, gamma);
    if gamma >= 1.0 && !always_terminates(mdp, policy) {
        return None;
    }
    let n = mdp.num_states();
    // A terminal state keeps the row of the identity: V = 0.
    let mut a = Mat::identity(n, n);
    let mut b = Mat::zeros(n, 1);
    for s in (0..n).filter(|&s| !mdp.is_terminal(s)) {
        for (action, &p) in policy.row(s).iter().enumerate() {
            for o in mdp.outcomes(s, action) {
                b[(s, 0)] += p * o.prob * o.reward;
                a[(s, o.next)] -= gamma * p * o.prob;
            }
        }
    }
    let v = linalg::solve(a.as_ref(), b.as_ref());
    Some((0..n).map(|s| v[(s, 0)]).collect())
}

/// Whether `policy` reaches a terminal state with positive probability from every
/// state. In a finite MDP that means it does so with probability 1.
fn always_terminates(mdp: &FiniteMdp, policy: &TabularPolicy) -> bool {
    // Grow the set of states that can reach the end until it stops growing.
    let mut ends: Vec<bool> = (0..mdp.num_states()).map(|s| mdp.is_terminal(s)).collect();
    loop {
        let mut grew = false;
        for s in 0..mdp.num_states() {
            if !ends[s]
                && policy.row(s).iter().enumerate().any(|(a, &p)| {
                    p > 0.0
                        && mdp
                            .outcomes(s, a)
                            .iter()
                            .any(|o| o.prob > 0.0 && ends[o.next])
                })
            {
                ends[s] = true;
                grew = true;
            }
        }
        if !grew {
            return ends.iter().all(|&e| e);
        }
    }
}

/// The action values `Q(s, a) = Σ P(s', r | s, a) [r + γ V(s')]` for all pairs. With
/// `values = V^π` this is `Q^π` (S&B Eq. 4.6).
///
/// Terminal states get 0 and illegal actions `−∞`.
///
/// # Panics
///
/// If `values` has the wrong length.
pub fn action_values(mdp: &FiniteMdp, values: &[f64], gamma: f64) -> QTable {
    assert_eq!(values.len(), mdp.num_states(), "one value per state");
    let mut q = QTable::new(mdp.num_states(), mdp.num_actions(), 0.0);
    for s in (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s)) {
        for a in 0..mdp.num_actions() {
            *q.get_mut(s, a) = mdp.q_value(values, gamma, s, a);
        }
    }
    q
}

/// Every action of `s` whose Q-value is within `tie_tol` of the best, in increasing
/// order. Empty for terminal states.
///
/// Computed values carry rounding and convergence errors, so actions that are
/// equally good on paper rarely have identical Q-values; `tie_tol` says how close
/// counts as equal.
pub fn greedy_actions(
    mdp: &FiniteMdp,
    values: &[f64],
    gamma: f64,
    s: usize,
    tie_tol: f64,
) -> Vec<usize> {
    if mdp.is_terminal(s) {
        return Vec::new();
    }
    let q: Vec<f64> = (0..mdp.num_actions())
        .map(|a| mdp.q_value(values, gamma, s, a))
        .collect();
    let best = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    mdp.legal_actions(s)
        .filter(|&a| q[a] >= best - tie_tol)
        .collect()
}

/// Policy improvement (S&B §4.2): the policy that is greedy for `values`, with equal
/// probability on all actions within `tie_tol` of the best (see [`greedy_actions`]).
///
/// If `values` is `V^π`, the result is at least as good as `π` in every state, and
/// if it is no better anywhere, both are optimal. Rows of terminal states are
/// uniform; nothing reads them.
///
/// # Panics
///
/// If a non-terminal state has no legal action, or `values` has the wrong length.
pub fn improve_policy(mdp: &FiniteMdp, values: &[f64], gamma: f64, tie_tol: f64) -> TabularPolicy {
    assert_eq!(values.len(), mdp.num_states(), "one value per state");
    let mut policy = TabularPolicy::uniform(mdp.num_states(), mdp.num_actions());
    for s in (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s)) {
        let best = greedy_actions(mdp, values, gamma, s, tie_tol);
        policy.set(s, &equal_shares(&best, mdp.num_actions()));
    }
    policy
}

/// The policy that picks uniformly among the legal actions of every state. Equal to
/// [`TabularPolicy::uniform`] when no action is illegal.
///
/// # Panics
///
/// If a non-terminal state has no legal action.
pub fn random_policy(mdp: &FiniteMdp) -> TabularPolicy {
    let mut policy = TabularPolicy::uniform(mdp.num_states(), mdp.num_actions());
    for s in (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s)) {
        let legal: Vec<usize> = mdp.legal_actions(s).collect();
        policy.set(s, &equal_shares(&legal, mdp.num_actions()));
    }
    policy
}

/// Probability `1 / actions.len()` for each listed action, 0 for the others.
fn equal_shares(actions: &[usize], n_actions: usize) -> Vec<f64> {
    assert!(!actions.is_empty(), "state without a legal action");
    let mut probs = vec![0.0; n_actions];
    for &a in actions {
        probs[a] = 1.0 / actions.len() as f64;
    }
    probs
}

/// One round of [`policy_iteration_steps`].
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyStep {
    /// The policy, one action per state.
    pub policy: Vec<usize>,
    /// Its exact values.
    pub values: Vec<f64>,
}

/// Policy iteration that keeps every policy on the way (S&B §4.3, Fig. 4.2).
///
/// Each policy is evaluated exactly by [`evaluate_policy_exact`], then every state
/// switches to its greedy action if that gains more than `tol`. The first entry
/// is `initial`, the last one the optimal policy; at most `max_iter`
/// improvements are made. Use [`policy_iteration`] when only the result matters or
/// when there are too many states for a dense solve.
///
/// # Panics
///
/// If `initial` has the wrong length or takes an illegal action, `gamma` is outside
/// `[0, 1]`, or `gamma` is 1 and a policy does not terminate from every state.
pub fn policy_iteration_steps(
    mdp: &FiniteMdp,
    initial: &[usize],
    gamma: f64,
    tol: f64,
    max_iter: usize,
) -> Vec<PolicyStep> {
    assert_eq!(initial.len(), mdp.num_states(), "one action per state");
    let evaluate = |policy: Vec<usize>| {
        let table = TabularPolicy::deterministic(&policy, mdp.num_actions());
        let values = evaluate_policy_exact(mdp, &table, gamma)
            .expect("with gamma = 1, every policy must terminate");
        PolicyStep { policy, values }
    };
    let mut current = evaluate(initial.to_vec());
    let mut steps = Vec::new();
    for _ in 0..max_iter {
        let mut policy = current.policy.clone();
        for (s, action) in policy.iter_mut().enumerate() {
            if mdp.is_terminal(s) {
                continue;
            }
            let (best, best_q) = mdp.greedy(&current.values, gamma, s);
            // Only switch on a strict improvement, so ties cannot cycle.
            if best_q > mdp.q_value(&current.values, gamma, s, *action) + tol {
                *action = best;
            }
        }
        if policy == current.policy {
            break;
        }
        steps.push(std::mem::replace(&mut current, evaluate(policy)));
    }
    steps.push(current);
    steps
}

/// Value iteration that keeps the value function after every sweep (S&B §4.4,
/// Fig. 4.3). Entry 0 is the initial `V = 0`, entry `k` the result of sweep `k`.
/// Stops like [`value_iteration`], which with [`Sweep::InPlace`] has the same
/// iterates.
///
/// # Panics
///
/// If `gamma` is outside `[0, 1]`.
pub fn value_iteration_history(
    mdp: &FiniteMdp,
    gamma: f64,
    tol: f64,
    max_sweeps: usize,
    sweep: Sweep,
) -> Vec<Vec<f64>> {
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
    let mut values = vec![0.0; mdp.num_states()];
    let mut history = vec![values.clone()];
    for _ in 0..max_sweeps {
        let delta = sweep_states(mdp, &mut values, sweep, |v, s| mdp.greedy(v, gamma, s).1);
        history.push(values.clone());
        if delta < tol {
            break;
        }
    }
    history
}

/// Asynchronous value iteration (S&B §4.5): apply the optimality backup to one state
/// at a time, in whatever `order` the caller supplies, updating `values` in place.
/// Returns the largest change of any single backup.
///
/// There are no sweeps. States may repeat and may be skipped for a long time; the
/// values still converge to `V*` for `gamma < 1` as long as no state is ever given
/// up for good. That makes it possible to spend the backups where they matter,
/// for example on the states an agent visits. Terminal states are ignored.
///
/// # Panics
///
/// If `values` has the wrong length, a state is out of range, or `gamma` is outside
/// `[0, 1]`.
pub fn async_value_iteration(
    mdp: &FiniteMdp,
    gamma: f64,
    values: &mut [f64],
    order: impl IntoIterator<Item = usize>,
) -> f64 {
    assert_eq!(values.len(), mdp.num_states(), "one value per state");
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
    let mut delta: f64 = 0.0;
    for s in order {
        if !mdp.is_terminal(s) {
            let (_, best) = mdp.greedy(values, gamma, s);
            delta = delta.max((best - values[s]).abs());
            values[s] = best;
        }
    }
    delta
}

/// Modified policy iteration (S&B §4.6): policy iteration whose evaluation step is
/// cut off after `sweeps` two-array sweeps, starting from the previous values.
///
/// With `sweeps = 1` this is two-array value iteration; with many sweeps it
/// approaches policy iteration. An evaluation sweep looks at one action per state
/// where an improvement looks at all of them, so with many actions a few
/// evaluation sweeps per improvement can save time.
///
/// Stops when the first sweep after an improvement, which is a full optimality
/// backup, changes no value by `tol` or more. `iterations` counts improvements, and
/// `history` holds the largest change in the first sweep of each.
///
/// # Panics
///
/// If `sweeps` is zero or `gamma` is outside `[0, 1]`.
pub fn modified_policy_iteration(
    mdp: &FiniteMdp,
    gamma: f64,
    sweeps: usize,
    tol: f64,
    max_iter: usize,
) -> DpSolution {
    assert!(sweeps > 0, "need at least one evaluation sweep");
    assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
    let mut values = vec![0.0; mdp.num_states()];
    let mut history = Vec::new();
    let improve = |values: &[f64]| -> Vec<usize> {
        (0..mdp.num_states())
            .map(|s| mdp.greedy(values, gamma, s).0)
            .collect()
    };
    for _ in 0..max_iter {
        let policy = improve(&values);
        let mut evaluate = || {
            sweep_states(mdp, &mut values, Sweep::TwoArray, |v, s| {
                mdp.q_value(v, gamma, s, policy[s])
            })
        };
        let delta = evaluate();
        history.push(delta);
        if delta < tol {
            break;
        }
        for _ in 1..sweeps {
            evaluate();
        }
    }
    DpSolution {
        policy: improve(&values),
        values,
        iterations: history.len(),
        history,
    }
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;
    use crate::gridworld::GridWorld;

    /// Two states: from 0, action 0 stays (+0), action 1 goes to terminal 1 (+1).
    fn chain() -> FiniteMdp {
        let mut m = FiniteMdp::new(2, 2);
        m.set(
            0,
            0,
            vec![Outcome {
                prob: 1.0,
                next: 0,
                reward: 0.0,
            }],
        );
        m.set(
            0,
            1,
            vec![Outcome {
                prob: 1.0,
                next: 1,
                reward: 1.0,
            }],
        );
        m.set_terminal(1);
        m
    }

    #[test]
    fn chain_is_solved_exactly() {
        let sol = value_iteration(&chain(), 0.9, 1e-12, 1000);
        assert_eq!(sol.policy[0], 1);
        assert!((sol.values[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn evaluating_a_self_loop_with_reward() {
        // V = 2 + 0.5 V  ⇒  V = 4.
        let mut m = FiniteMdp::new(1, 1);
        m.set(
            0,
            0,
            vec![Outcome {
                prob: 1.0,
                next: 0,
                reward: 2.0,
            }],
        );
        let v = policy_evaluation(&m, &[0], 0.5, 1e-12, 10_000);
        assert!((v[0] - 4.0).abs() < 1e-9);
    }

    #[test]
    #[should_panic(expected = "sum to")]
    fn rejects_bad_probabilities() {
        let mut m = FiniteMdp::new(2, 1);
        m.set(
            0,
            0,
            vec![Outcome {
                prob: 0.5,
                next: 1,
                reward: 0.0,
            }],
        );
    }

    fn to(next: usize, reward: f64) -> Vec<Outcome> {
        vec![Outcome {
            prob: 1.0,
            next,
            reward,
        }]
    }

    fn max_gap(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// Every reward is negative and action 0 is forbidden in state 0, so an unset
    /// (Q = 0) or first-by-default action would be picked by mistake.
    fn forbidden() -> FiniteMdp {
        let mut m = FiniteMdp::new(2, 3);
        m.set_illegal(0, 0);
        m.set(0, 1, to(1, -5.0));
        m.set(0, 2, to(1, -3.0));
        m.set_terminal(1);
        m
    }

    #[test]
    fn no_solver_chooses_an_illegal_action() {
        let m = forbidden();
        assert_eq!(m.legal_actions(0).collect::<Vec<_>>(), [1, 2]);
        for sol in [
            value_iteration(&m, 1.0, 1e-12, 100),
            policy_iteration(&m, 1.0, 1e-12, 100),
            modified_policy_iteration(&m, 1.0, 3, 1e-12, 100),
        ] {
            assert_eq!(sol.policy[0], 2);
            assert!((sol.values[0] + 3.0).abs() < 1e-12);
        }
        assert_eq!(random_policy(&m).row(0), [0.0, 0.5, 0.5]);
        assert_eq!(
            improve_policy(&m, &[0.0; 2], 1.0, 1e-9).row(0),
            [0.0, 0.0, 1.0]
        );
        let v = evaluate_policy(&m, &random_policy(&m), 1.0, 1e-12, 10, Sweep::InPlace);
        assert!((v.values[0] + 4.0).abs() < 1e-12);
    }

    #[test]
    fn setting_an_action_makes_it_legal_again() {
        let mut m = forbidden();
        m.set(0, 0, to(1, -1.0));
        assert_eq!(value_iteration(&m, 1.0, 1e-12, 100).policy[0], 0);
    }

    #[test]
    #[should_panic(expected = "illegal action 0 in state 0")]
    fn evaluating_an_illegal_action_panics() {
        policy_evaluation(&forbidden(), &[0, 0], 1.0, 1e-9, 10);
    }

    #[test]
    #[should_panic(expected = "illegal action 0 in state 0")]
    fn evaluating_a_policy_with_an_illegal_action_panics() {
        evaluate_policy_exact(&forbidden(), &TabularPolicy::uniform(2, 3), 1.0);
    }

    #[test]
    fn iterative_and_exact_evaluation_agree() {
        let m = GridWorld::russell_norvig().to_mdp();
        let pi = random_policy(&m);
        for gamma in [0.9, 1.0] {
            let exact = evaluate_policy_exact(&m, &pi, gamma).expect("the random walk ends");
            let one = evaluate_policy(&m, &pi, gamma, 1e-13, 10_000, Sweep::InPlace);
            let two = evaluate_policy(&m, &pi, gamma, 1e-13, 10_000, Sweep::TwoArray);
            assert!(max_gap(&exact, &one.values) < 1e-10);
            assert!(max_gap(&exact, &two.values) < 1e-10);
            assert!(one.history.len() < two.history.len());
        }
    }

    #[test]
    fn a_deterministic_table_matches_the_plain_evaluation() {
        let m = GridWorld::russell_norvig().to_mdp();
        let policy = value_iteration(&m, 0.95, 1e-12, 1000).policy;
        let a = policy_evaluation(&m, &policy, 0.95, 1e-12, 1000);
        let table = TabularPolicy::deterministic(&policy, 4);
        let b = evaluate_policy(&m, &table, 0.95, 1e-12, 1000, Sweep::InPlace);
        assert!(max_gap(&a, &b.values) < 1e-14);
    }

    #[test]
    fn exact_evaluation_needs_termination_only_without_discounting() {
        let stay = TabularPolicy::deterministic(&[0, 0], 2);
        assert_eq!(evaluate_policy_exact(&chain(), &stay, 1.0), None);
        assert_eq!(
            evaluate_policy_exact(&chain(), &stay, 0.9),
            Some(vec![0.0, 0.0])
        );
    }

    #[test]
    fn improvement_never_hurts_and_shares_ties() {
        let m = GridWorld::russell_norvig().to_mdp();
        let pi = random_policy(&m);
        let v = evaluate_policy_exact(&m, &pi, 0.95).expect("discounted");
        let better = improve_policy(&m, &v, 0.95, 1e-9);
        let v2 = evaluate_policy_exact(&m, &better, 0.95).expect("discounted");
        assert!(v.iter().zip(&v2).all(|(a, b)| b >= &(a - 1e-12)));
        assert!(max_gap(&v, &v2) > 0.1);

        let mut tied = FiniteMdp::new(2, 3);
        tied.set(0, 0, to(1, 1.0));
        tied.set(0, 1, to(1, 0.0));
        tied.set(0, 2, to(1, 1.0 - 1e-13));
        tied.set_terminal(1);
        let p = improve_policy(&tied, &[0.0; 2], 1.0, 1e-9);
        assert_eq!(p.row(0), [0.5, 0.0, 0.5]);
    }

    #[test]
    fn action_values_average_to_the_state_values() {
        let m = GridWorld::russell_norvig().to_mdp();
        let pi = random_policy(&m);
        let v = evaluate_policy_exact(&m, &pi, 0.9).expect("discounted");
        let q = action_values(&m, &v, 0.9);
        for (s, &vs) in v.iter().enumerate() {
            let mean: f64 = pi.row(s).iter().zip(q.row(s)).map(|(p, q)| p * q).sum();
            assert!((mean - vs).abs() < 1e-12, "state {s}");
        }
    }

    #[test]
    fn all_control_methods_agree() {
        let m = GridWorld::russell_norvig().to_mdp();
        let sol = value_iteration(&m, 0.99, 1e-13, 10_000);

        let steps = policy_iteration_steps(&m, &[0; 12], 0.99, 1e-10, 100);
        let last = steps.last().expect("never empty");
        assert_eq!(last.policy, sol.policy);
        assert!(max_gap(&last.values, &sol.values) < 1e-10);
        for pair in steps.windows(2) {
            assert!(
                pair[0]
                    .values
                    .iter()
                    .zip(&pair[1].values)
                    .all(|(a, b)| b >= &(a - 1e-10))
            );
        }

        let modified = modified_policy_iteration(&m, 0.99, 5, 1e-13, 10_000);
        assert_eq!(modified.policy, sol.policy);
        assert!(max_gap(&modified.values, &sol.values) < 1e-10);

        // Random single-state backups, no sweeps at all.
        let mut rng = StdRng::seed_from_u64(0);
        let mut values = vec![0.0; 12];
        let order = (0..20_000).map(|_| rng.random_range(0..12));
        async_value_iteration(&m, 0.99, &mut values, order);
        assert!(max_gap(&values, &sol.values) < 1e-10);
    }

    #[test]
    fn histories_match_value_iteration() {
        let m = GridWorld::russell_norvig().to_mdp();
        let sol = value_iteration(&m, 0.9, 1e-9, 1000);
        let h = value_iteration_history(&m, 0.9, 1e-9, 1000, Sweep::InPlace);
        assert_eq!(h.len() - 1, sol.iterations);
        assert_eq!(h.last(), Some(&sol.values));

        // One evaluation sweep per improvement is two-array value iteration.
        let k = 7;
        let two = value_iteration_history(&m, 0.9, 0.0, k, Sweep::TwoArray);
        let modified = modified_policy_iteration(&m, 0.9, 1, 0.0, k);
        assert!(max_gap(&two[k], &modified.values) < 1e-14);
    }
}
