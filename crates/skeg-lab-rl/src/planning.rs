//! Planning and learning with tables (S&B Ch. 8).
//!
//! Learning improves values from real experience, planning improves them from a
//! model. Both can use the same update; only the source of the transition differs.
//! This module has the chapter's methods for deciding *which* updates to spend
//! computation on:
//!
//! * [`Dyna`] (§8.2, §8.3) learns a model from real steps and replays random
//!   remembered transitions after each one. With an exploration bonus it is Dyna-Q+,
//!   which notices when the world has changed.
//! * [`PrioritizedSweeping`] (§8.4) replays the transitions whose values are most out
//!   of date, and works backward from there through their predecessors.
//! * [`sample_update_error`] and [`simulate_sample_updates`] (§8.5) compare one
//!   expected update with many cheap sample updates.
//! * [`expected_updates`] (§8.6) spreads expected updates uniformly or along
//!   simulated trajectories, on the random tasks of [`random_mdp`].
//! * [`Rtdp`] (§8.7) is value iteration in the order in which states are visited.
//! * [`rollout_values`] (§8.10) estimates the actions of the current state by
//!   simulating a base policy, which is one step of policy improvement on demand.
//!
//! [`mcts`](crate::mcts) goes on from the last item to a full tree search. The
//! [`ChangingMaze`] environments are the ones that separate Dyna-Q from Dyna-Q+.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rand::{Rng, RngExt};
use rand_distr::StandardNormal;

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::gridworld::{Cell, GridWorld};
use crate::mcts::{ActionStats, GenerativeModel, simulate};
use crate::mdp::{FiniteMdp, Outcome};
use crate::policy::argmax_random_tie;
use crate::tabular::{QTable, Training, epsilon_greedy};

// ---------------------------------------------------------------------------
// Agents that plan while they act
// ---------------------------------------------------------------------------

/// The result of taking an action once, as a tabular agent sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Experience {
    /// Reward for the transition.
    pub reward: f64,
    /// Next state.
    pub next: usize,
    /// Whether `next` is terminal. A time limit does not count.
    pub terminated: bool,
}

/// A tabular agent that acts, learns and plans one real step at a time.
pub trait PlanningAgent {
    /// The current action values.
    fn q(&self) -> &QTable;

    /// Choose an action in `s` for the real environment.
    fn act<R: Rng + ?Sized>(&self, s: usize, rng: &mut R) -> usize;

    /// Take in one real transition from `s` under `a`, then plan.
    fn observe<R: Rng + ?Sized>(&mut self, s: usize, a: usize, seen: Experience, rng: &mut R);

    /// Number of value updates so far, from real and simulated experience together.
    fn updates(&self) -> usize;
}

/// One real step of `agent` in `env` from the current state.
pub fn step_agent<A, E, R>(agent: &mut A, env: &mut E, rng: &mut R) -> Step
where
    A: PlanningAgent,
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let s = env.state();
    let a = agent.act(s, rng);
    let step = env.step(a);
    let seen = Experience {
        reward: step.reward,
        next: env.state(),
        terminated: step.terminated,
    };
    agent.observe(s, a, seen, rng);
    step
}

/// Run `agent` for `episodes` episodes. Calling it again continues the training.
pub fn train_episodes<A, E, R>(agent: &mut A, env: &mut E, episodes: usize, rng: &mut R) -> Training
where
    A: PlanningAgent,
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let mut returns = Vec::with_capacity(episodes);
    let mut lengths = Vec::with_capacity(episodes);
    for _ in 0..episodes {
        env.reset(rng);
        let (mut total, mut steps) = (0.0, 0);
        loop {
            let step = step_agent(agent, env, rng);
            total += step.reward;
            steps += 1;
            if step.done() {
                break;
            }
        }
        returns.push(total);
        lengths.push(steps);
    }
    Training {
        q: agent.q().clone(),
        returns,
        lengths,
    }
}

/// Run `agent` for `steps` real steps, starting new episodes as needed, and return
/// the cumulative reward after each step. This is the measure of Figs. 8.4 and 8.5:
/// the slope is the reward rate, so a flat stretch means the agent is stuck.
pub fn cumulative_reward<A, E, R>(agent: &mut A, env: &mut E, steps: usize, rng: &mut R) -> Vec<f64>
where
    A: PlanningAgent,
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    let mut total = 0.0;
    env.reset(rng);
    (0..steps)
        .map(|_| {
            let step = step_agent(agent, env, rng);
            total += step.reward;
            if step.done() {
                env.reset(rng);
            }
            total
        })
        .collect()
}

/// Number of steps the greedy policy of `q` needs to finish an episode of `env`, or
/// `None` if it has not finished after `limit` steps. Ties go to the lowest action.
pub fn greedy_steps<E, R>(env: &mut E, q: &QTable, limit: usize, rng: &mut R) -> Option<usize>
where
    E: DiscreteStates + DiscreteActions,
    R: Rng + ?Sized,
{
    env.reset(rng);
    for k in 1..=limit {
        let step = env.step(q.greedy(env.state()));
        if step.terminated {
            return Some(k);
        }
        if step.truncated {
            break;
        }
    }
    None
}

/// Settings for [`Dyna`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynaConfig {
    /// Step size `α`, for real and simulated updates.
    pub alpha: f64,
    /// Discount `γ`.
    pub gamma: f64,
    /// Exploration rate of the ε-greedy behavior.
    pub epsilon: f64,
    /// Initial value of every `Q(s, a)`.
    pub q_init: f64,
    /// Simulated updates after each real step. Zero gives plain Q-learning.
    pub planning_steps: usize,
    /// `None` for Dyna-Q. `Some(κ)` for Dyna-Q+ with bonus `κ √τ`.
    pub bonus: Option<f64>,
}

impl Default for DynaConfig {
    fn default() -> Self {
        Self {
            alpha: 0.1,
            gamma: 0.95,
            epsilon: 0.1,
            q_init: 0.0,
            planning_steps: 5,
            bonus: None,
        }
    }
}

/// Dyna-Q (S&B §8.2) and Dyna-Q+ (§8.3).
///
/// Each real step does three things: a Q-learning update, an update of the model,
/// and `planning_steps` more Q-learning updates on transitions recalled from the
/// model. The model is a table of the last result of each state–action pair, so it is
/// right for a deterministic world that does not change. A simulated transition
/// starts from a random state visited before and a random action tried there.
///
/// **Dyna-Q+** plans as if a pair that was last tried `τ` real steps ago paid
/// `κ √τ` more than remembered. Neglected actions slowly become attractive, and
/// because the bonus enters the values, the agent will plan a long trip to test one.
/// Planning then also considers actions that were never tried in a visited state;
/// until they are, the model says that they lead back to the same state with reward 0.
/// Real updates never include the bonus.
#[derive(Clone, Debug)]
pub struct Dyna {
    config: DynaConfig,
    q: QTable,
    /// Last result per pair, indexed by `s * n_actions + a`.
    model: Vec<Option<Experience>>,
    /// States with at least one tried action.
    visited: Vec<usize>,
    /// Actions tried in each state.
    tried: Vec<Vec<usize>>,
    /// Real time step of the last try of each pair; 0 if never tried.
    last_try: Vec<usize>,
    /// Real time steps so far. It runs on across episodes.
    clock: usize,
    updates: usize,
}

impl Dyna {
    /// An agent that knows nothing yet.
    pub fn new(n_states: usize, n_actions: usize, config: DynaConfig) -> Self {
        Self {
            config,
            q: QTable::new(n_states, n_actions, config.q_init),
            model: vec![None; n_states * n_actions],
            visited: Vec::new(),
            tried: vec![Vec::new(); n_states],
            last_try: vec![0; n_states * n_actions],
            clock: 0,
            updates: 0,
        }
    }

    fn update(&mut self, s: usize, a: usize, target: Experience) {
        q_update(
            &mut self.q,
            s,
            a,
            target,
            self.config.alpha,
            self.config.gamma,
        );
        self.updates += 1;
    }

    /// A simulated transition: the pair and what the model (plus bonus) says.
    fn recall<R: Rng + ?Sized>(&self, rng: &mut R) -> (usize, usize, Experience) {
        let n_actions = self.q.num_actions();
        let s = self.visited[rng.random_range(0..self.visited.len())];
        let a = if self.config.bonus.is_some() {
            rng.random_range(0..n_actions)
        } else {
            self.tried[s][rng.random_range(0..self.tried[s].len())]
        };
        let pair = s * n_actions + a;
        let mut seen = self.model[pair].unwrap_or(Experience {
            reward: 0.0,
            next: s,
            terminated: false,
        });
        if let Some(kappa) = self.config.bonus {
            seen.reward += kappa * ((self.clock - self.last_try[pair]) as f64).sqrt();
        }
        (s, a, seen)
    }
}

/// `Q(s, a) += α [r + γ maxₐ' Q(s', a') − Q(s, a)]`.
fn q_update(q: &mut QTable, s: usize, a: usize, seen: Experience, alpha: f64, gamma: f64) {
    let error = q_error(q, s, a, seen, gamma);
    *q.get_mut(s, a) += alpha * error;
}

/// The Q-learning error `r + γ maxₐ' Q(s', a') − Q(s, a)`.
fn q_error(q: &QTable, s: usize, a: usize, seen: Experience, gamma: f64) -> f64 {
    let bootstrap = if seen.terminated {
        0.0
    } else {
        q.max(seen.next)
    };
    seen.reward + gamma * bootstrap - q.get(s, a)
}

impl PlanningAgent for Dyna {
    fn q(&self) -> &QTable {
        &self.q
    }

    fn act<R: Rng + ?Sized>(&self, s: usize, rng: &mut R) -> usize {
        epsilon_greedy(&self.q, s, self.config.epsilon, rng)
    }

    fn observe<R: Rng + ?Sized>(&mut self, s: usize, a: usize, seen: Experience, rng: &mut R) {
        self.clock += 1;
        self.update(s, a, seen);

        let pair = s * self.q.num_actions() + a;
        if self.model[pair].replace(seen).is_none() {
            if self.tried[s].is_empty() {
                self.visited.push(s);
            }
            self.tried[s].push(a);
        }
        self.last_try[pair] = self.clock;

        for _ in 0..self.config.planning_steps {
            let (s, a, seen) = self.recall(rng);
            self.update(s, a, seen);
        }
    }

    fn updates(&self) -> usize {
        self.updates
    }
}

/// Settings for [`PrioritizedSweeping`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepingConfig {
    /// Step size `α`. The world is assumed deterministic, so 1 is right: a smaller step
    /// leaves part of the error behind, and the pair returns to the queue only when it
    /// is tried again or the values after it change.
    pub alpha: f64,
    /// Discount `γ`.
    pub gamma: f64,
    /// Exploration rate of the ε-greedy behavior.
    pub epsilon: f64,
    /// Initial value of every `Q(s, a)`.
    pub q_init: f64,
    /// Most updates allowed after each real step. Fewer happen when the queue empties.
    pub planning_steps: usize,
    /// Pairs whose value would change by no more than `θ` are not queued.
    pub theta: f64,
}

impl Default for SweepingConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            gamma: 0.95,
            epsilon: 0.1,
            q_init: 0.0,
            planning_steps: 5,
            theta: 1e-4,
        }
    }
}

/// Prioritized sweeping for a deterministic world (S&B §8.4).
///
/// Most random planning updates change nothing, because the values around them have
/// not changed. This agent keeps a queue of the pairs whose update would change
/// something, ordered by the size of the error `|r + γ maxₐ Q(s', a) − Q(s, a)|`.
/// After each update of a state it looks up the pairs known to lead there, since
/// their targets have just moved, and queues those too. News such as "the goal is
/// here" then travels backward along the paths that lead to it.
///
/// Real transitions only change the model and the queue; every value update,
/// also the one for the pair just tried, goes through the queue.
#[derive(Clone, Debug)]
pub struct PrioritizedSweeping {
    config: SweepingConfig,
    q: QTable,
    /// Last result per pair, indexed by `s * n_actions + a`.
    model: Vec<Option<Experience>>,
    /// For each state, the pairs whose modeled next state it is.
    predecessors: Vec<Vec<usize>>,
    queue: PairQueue,
    updates: usize,
}

impl PrioritizedSweeping {
    /// An agent that knows nothing yet.
    pub fn new(n_states: usize, n_actions: usize, config: SweepingConfig) -> Self {
        Self {
            config,
            q: QTable::new(n_states, n_actions, config.q_init),
            model: vec![None; n_states * n_actions],
            predecessors: vec![Vec::new(); n_states],
            queue: PairQueue::new(n_states * n_actions),
            updates: 0,
        }
    }

    /// Put a modeled pair in the queue if its error is above the threshold.
    fn enqueue(&mut self, pair: usize) {
        let n = self.q.num_actions();
        if let Some(seen) = self.model[pair] {
            let error = q_error(&self.q, pair / n, pair % n, seen, self.config.gamma).abs();
            if error > self.config.theta {
                self.queue.raise(pair, error);
            }
        }
    }
}

impl PlanningAgent for PrioritizedSweeping {
    fn q(&self) -> &QTable {
        &self.q
    }

    fn act<R: Rng + ?Sized>(&self, s: usize, rng: &mut R) -> usize {
        epsilon_greedy(&self.q, s, self.config.epsilon, rng)
    }

    fn observe<R: Rng + ?Sized>(&mut self, s: usize, a: usize, seen: Experience, _rng: &mut R) {
        let n = self.q.num_actions();
        let pair = s * n + a;
        let before = self.model[pair].replace(seen);
        if before.map(|b| b.next) != Some(seen.next) {
            if let Some(b) = before {
                self.predecessors[b.next].retain(|&p| p != pair);
            }
            self.predecessors[seen.next].push(pair);
        }
        self.enqueue(pair);

        for _ in 0..self.config.planning_steps {
            let Some(pair) = self.queue.pop() else {
                break;
            };
            let s = pair / n;
            if let Some(seen) = self.model[pair] {
                let SweepingConfig { alpha, gamma, .. } = self.config;
                q_update(&mut self.q, s, pair % n, seen, alpha, gamma);
                self.updates += 1;
            }
            for i in 0..self.predecessors[s].len() {
                self.enqueue(self.predecessors[s][i]);
            }
        }
    }

    fn updates(&self) -> usize {
        self.updates
    }
}

/// A max-priority queue of pairs `0..n`, each queued at most once.
///
/// [`BinaryHeap`] cannot change the priority of an entry, so [`raise`](Self::raise)
/// adds a second one and `current` says which is valid. The outdated entry is skipped
/// when it comes to the top; without that check a pair would be updated once for every
/// time it was raised.
#[derive(Clone, Debug)]
struct PairQueue {
    heap: BinaryHeap<Entry>,
    /// Priority of each queued pair; 0 when it is not queued.
    current: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    priority: f64,
    pair: usize,
}

impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then(self.pair.cmp(&other.pair))
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Entry {}

impl PairQueue {
    fn new(n: usize) -> Self {
        Self {
            heap: BinaryHeap::new(),
            current: vec![0.0; n],
        }
    }

    /// Queue `pair` with a positive `priority`; if it is already queued, keep the
    /// higher of the two priorities.
    fn raise(&mut self, pair: usize, priority: f64) {
        if priority > self.current[pair] {
            self.current[pair] = priority;
            self.heap.push(Entry { priority, pair });
        }
    }

    /// Remove and return the pair with the highest priority.
    fn pop(&mut self) -> Option<usize> {
        while let Some(Entry { priority, pair }) = self.heap.pop() {
            // Only the entry with the current priority counts. Others were outdated by a
            // higher one, or belong to an earlier stay of the pair in the queue. Queued
            // priorities are positive, so a pair that has left (0) matches none.
            if priority.total_cmp(&self.current[pair]).is_eq() {
                self.current[pair] = 0.0;
                return Some(pair);
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Mazes that change
// ---------------------------------------------------------------------------

/// A maze whose walls move once, after a given number of time steps.
///
/// The clock counts every step of the environment's life and does not restart with an
/// episode, so the change comes in the middle of the agent's learning. The agent gets
/// no signal; it can only notice that remembered transitions no longer happen. If a
/// wall lands on the agent, it can still walk out.
#[derive(Clone, Debug)]
pub struct ChangingMaze {
    maze: GridWorld,
    change_at: usize,
    /// Cells to set at the change.
    changes: Vec<(usize, usize, Cell)>,
    clock: usize,
}

impl ChangingMaze {
    /// `maze` with `changes`, as `(row, col, new cell)`, applied after `change_at` steps.
    pub fn new(maze: GridWorld, change_at: usize, changes: Vec<(usize, usize, Cell)>) -> Self {
        let mut changing = Self {
            maze,
            change_at,
            changes,
            clock: 0,
        };
        changing.change_if_due();
        changing
    }

    fn change_if_due(&mut self) {
        if self.clock == self.change_at {
            for &(row, col, cell) in &self.changes {
                self.maze.set(row, col, cell);
            }
        }
    }

    /// The layout behind both mazes of §8.3: 6 × 9, start at the bottom (5, 3), goal
    /// at the top right (0, 8) with reward +1, and a wall along row 3 with a gap in
    /// column `gap`.
    fn walled(gap: usize) -> GridWorld {
        let mut maze = GridWorld::new(6, 9, (5, 3));
        maze.max_steps = usize::MAX;
        for col in (0..9).filter(|&c| c != gap) {
            maze.set(3, col, Cell::Wall);
        }
        maze.set(0, 8, Cell::Terminal(1.0));
        maze
    }

    /// The blocking maze (S&B Example 8.2, Fig. 8.4). The gap at the right end of the
    /// wall gives a path of 10 steps. After 1000 time steps it closes, and one opens at
    /// the left end, where the path takes 16. The old policy now fails, so an agent
    /// that keeps acting finds out by itself that its model is wrong.
    pub fn blocking() -> Self {
        let changes = vec![(3, 8, Cell::Wall), (3, 0, Cell::Free)];
        Self::new(Self::walled(8), 1000, changes)
    }

    /// The shortcut maze (S&B Example 8.3, Fig. 8.5). The only gap is at the left end
    /// (16 steps). After 3000 time steps a second one opens at the right end
    /// (10 steps). The old policy still works, so nothing tells the agent that there is
    /// now something better.
    pub fn shortcut() -> Self {
        Self::new(Self::walled(0), 3000, vec![(3, 8, Cell::Free)])
    }

    /// The maze as it is now.
    pub fn maze(&self) -> &GridWorld {
        &self.maze
    }

    /// Time steps since the environment was made.
    pub fn clock(&self) -> usize {
        self.clock
    }
}

impl Environment for ChangingMaze {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        self.maze.observation_dim()
    }

    /// Back to the start cell. The clock runs on.
    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.maze.reset(rng)
    }

    /// # Panics
    ///
    /// If `action` is not in `0..4` or the episode has ended.
    fn step(&mut self, action: usize) -> Step {
        let step = self.maze.step(action);
        self.clock += 1;
        self.change_if_due();
        step
    }
}

impl DiscreteActions for ChangingMaze {
    fn num_actions(&self) -> usize {
        self.maze.num_actions()
    }
}

impl DiscreteStates for ChangingMaze {
    fn num_states(&self) -> usize {
        self.maze.num_states()
    }

    fn state(&self) -> usize {
        self.maze.state()
    }
}

// ---------------------------------------------------------------------------
// Expected against sample updates
// ---------------------------------------------------------------------------

/// Error left after `t` sample updates of one action value whose `b` successors are
/// equally likely (S&B §8.5, Fig. 8.7), as a fraction of the initial error:
/// `√((b − 1) / (b t))`.
///
/// An expected update removes the whole error but needs all `b` successors. Sample
/// updates with step size `1/t` average `t` of them, drawn with replacement. If the
/// successor values have unit variance, the values of one particular set of `b` scatter
/// around their own mean with variance `(b − 1)/b`, and averaging `t` draws divides
/// that by `t`. For large `b`, most of the error is gone long before `t = b`.
///
/// # Panics
///
/// If `b` or `t` is zero.
pub fn sample_update_error(b: usize, t: usize) -> f64 {
    assert!(b > 0 && t > 0, "need a successor and an update");
    ((b - 1) as f64 / (b as f64 * t as f64)).sqrt()
}

/// The RMS error after `1..=t_max` sample updates, measured instead of derived: each
/// trial draws `b` successor values from a unit normal and averages samples of them.
///
/// # Panics
///
/// If `b` or `trials` is zero.
pub fn simulate_sample_updates<R: Rng + ?Sized>(
    b: usize,
    t_max: usize,
    trials: usize,
    rng: &mut R,
) -> Vec<f64> {
    assert!(b > 0 && trials > 0, "need a successor and a trial");
    let mut squared = vec![0.0; t_max];
    let mut values = vec![0.0; b];
    for _ in 0..trials {
        values.fill_with(|| rng.sample::<f64, _>(StandardNormal));
        let truth = values.iter().sum::<f64>() / b as f64;
        let mut estimate = 0.0;
        for (i, sq) in squared.iter_mut().enumerate() {
            let sample = values[rng.random_range(0..b)];
            estimate += (sample - estimate) / (i + 1) as f64;
            *sq += (estimate - truth).powi(2);
        }
    }
    squared
        .into_iter()
        .map(|sq| (sq / trials as f64).sqrt())
        .collect()
}

// ---------------------------------------------------------------------------
// Where to spend expected updates
// ---------------------------------------------------------------------------

/// A random episodic task (S&B §8.6): each pair leads to one of `branching` distinct
/// random states, equally likely, or with probability `termination` to the end.
///
/// Rewards are standard normal, one per pair and successor; the terminating
/// transition pays 0. States are `0..n_states`, and the extra state `n_states` is
/// terminal.
///
/// # Panics
///
/// If `branching` is not in `1..=n_states` or `termination` is outside `[0, 1]`.
pub fn random_mdp<R: Rng + ?Sized>(
    n_states: usize,
    n_actions: usize,
    branching: usize,
    termination: f64,
    rng: &mut R,
) -> FiniteMdp {
    assert!(
        (1..=n_states).contains(&branching),
        "branching must be in 1..=n_states"
    );
    assert!(
        (0.0..=1.0).contains(&termination),
        "termination is a probability"
    );
    let mut mdp = FiniteMdp::new(n_states + 1, n_actions);
    mdp.set_terminal(n_states);
    for s in 0..n_states {
        for a in 0..n_actions {
            let mut outcomes: Vec<Outcome> = rand::seq::index::sample(rng, n_states, branching)
                .into_iter()
                .map(|next| Outcome {
                    prob: (1.0 - termination) / branching as f64,
                    next,
                    reward: 0.0,
                })
                .collect();
            for o in &mut outcomes {
                o.reward = rng.sample(StandardNormal);
            }
            outcomes.push(Outcome {
                prob: termination,
                next: n_states,
                reward: 0.0,
            });
            mdp.set(s, a, outcomes);
        }
    }
    mdp
}

/// Expected Q-learning update from the model:
/// `Q(s, a) ← Σ P(s', r | s, a) [r + γ maxₐ' Q(s', a')]`.
///
/// Terminal states must keep the value 0. An illegal action gets `−∞`, so that no greedy
/// choice falls on it.
pub fn expected_update(mdp: &FiniteMdp, q: &mut QTable, gamma: f64, s: usize, a: usize) {
    if !mdp.is_legal(s, a) {
        *q.get_mut(s, a) = f64::NEG_INFINITY;
        return;
    }
    let value = mdp
        .outcomes(s, a)
        .iter()
        .map(|o| o.prob * (o.reward + gamma * q.max(o.next)))
        .sum();
    *q.get_mut(s, a) = value;
}

/// Which pair gets the next expected update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UpdateOrder {
    /// Every pair in turn, over and over.
    Uniform,
    /// The pairs met in simulated episodes from the start state under the ε-greedy
    /// policy of the current values (trajectory sampling).
    OnPolicy {
        /// Exploration rate.
        epsilon: f64,
    },
}

/// Do `updates` undiscounted expected updates on `mdp` in the given order, from
/// `Q = 0`, and call `after(k, q)` after the `k`-th. Illegal actions are never taken or
/// updated; their value is `−∞` from the start.
///
/// On-policy updates go where the current policy goes, which helps early and skips
/// states that do not matter from `start`. Later they repeat what is already right,
/// while uniform updates still reach the rest (S&B Fig. 8.8).
///
/// # Panics
///
/// If `start` is terminal.
pub fn expected_updates<R: Rng + ?Sized>(
    mdp: &FiniteMdp,
    start: usize,
    order: UpdateOrder,
    updates: usize,
    rng: &mut R,
    mut after: impl FnMut(usize, &QTable),
) -> QTable {
    assert!(!mdp.is_terminal(start), "the start state is terminal");
    let n_actions = mdp.num_actions();
    let mut q = QTable::new(mdp.num_states(), n_actions, 0.0);
    let pairs = (0..mdp.num_states()).flat_map(|s| (0..n_actions).map(move |a| (s, a)));
    for (s, a) in pairs.filter(|&(s, a)| !mdp.is_legal(s, a)) {
        *q.get_mut(s, a) = f64::NEG_INFINITY;
    }
    match order {
        UpdateOrder::Uniform => {
            let pairs = (0..mdp.num_states())
                .filter(|&s| !mdp.is_terminal(s))
                .flat_map(|s| (0..n_actions).map(move |a| (s, a)))
                .filter(|&(s, a)| mdp.is_legal(s, a));
            for (k, (s, a)) in (1..=updates).zip(pairs.cycle()) {
                expected_update(mdp, &mut q, 1.0, s, a);
                after(k, &q);
            }
        }
        UpdateOrder::OnPolicy { epsilon } => {
            let mut s = start;
            for k in 1..=updates {
                let a = if rng.random_bool(epsilon) {
                    let legal: Vec<usize> = mdp.legal_actions(s).collect();
                    legal[rng.random_range(0..legal.len())]
                } else {
                    argmax_random_tie(q.row(s), rng)
                };
                expected_update(mdp, &mut q, 1.0, s, a);
                after(k, &q);
                let t = mdp.sample(&s, a, rng);
                s = if t.terminated { start } else { t.next };
            }
        }
    }
    q
}

/// Real-time dynamic programming (S&B §8.7): value iteration that updates only the
/// states an agent visits, in the order in which it visits them.
///
/// In each state the agent computes the expected value of every action, stores the
/// best as `V(s)`, takes that action, and moves on. States that good policies never
/// reach are updated rarely or not at all, yet the values on the optimal paths
/// still converge to `V*`.
///
/// For undiscounted problems with a goal, convergence needs initial values that are
/// nowhere below the optimal ones (0 when every step costs something). Optimism then
/// does the exploring: a path that has not been tried looks better than it is. The
/// closer the first guess is, the fewer states look worth a visit, so an easy bound such
/// as the straight-line cost to the goal pays off ([`Rtdp::with_values`]).
#[derive(Clone, Debug)]
pub struct Rtdp<'a> {
    mdp: &'a FiniteMdp,
    gamma: f64,
    values: Vec<f64>,
    counts: Vec<usize>,
    /// Scratch space for the action values of one state.
    q: Vec<f64>,
}

impl<'a> Rtdp<'a> {
    /// Start with `V(s) = init` for every non-terminal state.
    ///
    /// # Panics
    ///
    /// If `gamma` is outside `[0, 1]`.
    pub fn new(mdp: &'a FiniteMdp, gamma: f64, init: f64) -> Self {
        Self::with_values(mdp, gamma, vec![init; mdp.num_states()])
    }

    /// Start from a guess of the value of each state. Terminal states are set to 0.
    ///
    /// # Panics
    ///
    /// If `gamma` is outside `[0, 1]` or there is not one value per state.
    pub fn with_values(mdp: &'a FiniteMdp, gamma: f64, mut values: Vec<f64>) -> Self {
        assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
        assert_eq!(values.len(), mdp.num_states(), "one value per state");
        for (s, v) in values.iter_mut().enumerate() {
            if mdp.is_terminal(s) {
                *v = 0.0;
            }
        }
        Self {
            mdp,
            gamma,
            values,
            counts: vec![0; mdp.num_states()],
            q: vec![0.0; mdp.num_actions()],
        }
    }

    /// The current values `V(s)`.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Number of updates each state has had.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// Total number of updates.
    pub fn updates(&self) -> usize {
        self.counts.iter().sum()
    }

    /// The greedy policy for the current values.
    pub fn policy(&self) -> Vec<usize> {
        (0..self.mdp.num_states())
            .map(|s| self.mdp.greedy(&self.values, self.gamma, s).0)
            .collect()
    }

    /// Simulate one episode from `start`, at most `max_steps` long, updating each state
    /// on the way. Tied actions are chosen at random. Returns the number of steps.
    #[expect(
        clippy::float_cmp,
        reason = "a tie means bit-identical values, e.g. all still at init"
    )]
    pub fn trial<R: Rng + ?Sized>(&mut self, start: usize, max_steps: usize, rng: &mut R) -> usize {
        let mut s = start;
        for k in 0..max_steps {
            if self.mdp.is_terminal(s) {
                return k;
            }
            for (a, q) in self.q.iter_mut().enumerate() {
                *q = self.mdp.q_value(&self.values, self.gamma, s, a);
            }
            let best = self.q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            self.values[s] = best;
            self.counts[s] += 1;
            let ties = self.q.iter().filter(|&&q| q == best).count();
            let pick = rng.random_range(0..ties);
            let a = (0..self.q.len())
                .filter(|&a| self.q[a] == best)
                .nth(pick)
                .unwrap_or(0);
            s = self.mdp.sample(&s, a, rng).next;
        }
        max_steps
    }
}

// ---------------------------------------------------------------------------
// Rollouts
// ---------------------------------------------------------------------------

/// Settings for [`rollout_values`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RolloutConfig {
    /// Simulated episodes per action.
    pub rollouts: usize,
    /// Discount `γ`.
    pub gamma: f64,
    /// Cap on the length of a simulated episode, first step included.
    pub max_steps: usize,
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            rollouts: 100,
            gamma: 1.0,
            max_steps: 1000,
        }
    }
}

/// Estimate `Q^π(state, a)` for every action by simulation (S&B §8.10): take `a`, then
/// follow the base policy `π` to the end, and average the returns.
///
/// Acting greedily on the result is one step of policy improvement, carried out only
/// for the state at hand. The policy it gives is at least as good as `π`, up to
/// sampling noise, but it does not approach the optimum with more rollouts: they make
/// the estimate of `Q^π` better, not `π`. [`Mcts`](crate::mcts::Mcts) lifts this limit.
///
/// # Panics
///
/// If `rollouts` or `max_steps` is zero.
pub fn rollout_values<M, R>(
    model: &M,
    state: &M::State,
    mut policy: impl FnMut(&M::State, &mut R) -> usize,
    config: &RolloutConfig,
    rng: &mut R,
) -> Vec<ActionStats>
where
    M: GenerativeModel,
    R: Rng + ?Sized,
{
    assert!(
        config.rollouts > 0 && config.max_steps > 0,
        "need a rollout and a step"
    );
    let mut estimate = |action| {
        let mut total = 0.0;
        for _ in 0..config.rollouts {
            let t = model.sample(state, action, rng);
            total += t.reward;
            if !t.terminated {
                let steps = config.max_steps - 1;
                total +=
                    config.gamma * simulate(model, &t.next, &mut policy, config.gamma, steps, rng);
            }
        }
        ActionStats {
            action,
            visits: config.rollouts,
            value: total / config.rollouts as f64,
        }
    };
    model
        .actions(state)
        .into_iter()
        .map(&mut estimate)
        .collect()
}

/// The action that is best for whoever moves in `state` according to
/// [`rollout_values`]. Ties go to the first action.
///
/// # Panics
///
/// As for [`rollout_values`], or if the model offers no action.
pub fn rollout_action<M, R>(
    model: &M,
    state: &M::State,
    policy: impl FnMut(&M::State, &mut R) -> usize,
    config: &RolloutConfig,
    rng: &mut R,
) -> usize
where
    M: GenerativeModel,
    R: Rng + ?Sized,
{
    let sign = if model.maximizing(state) { 1.0 } else { -1.0 };
    let values = rollout_values(model, state, policy, config, rng);
    assert!(!values.is_empty(), "no action in a non-terminal state");
    values
        .iter()
        .fold(values[0], |best, x| {
            if sign * x.value > sign * best.value {
                *x
            } else {
                best
            }
        })
        .action
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::mdp::{policy_evaluation, value_iteration};
    use crate::tabular::{TabularConfig, q_learning};

    fn dyna(env: &impl DiscreteStates<Action = usize>, config: DynaConfig) -> Dyna {
        Dyna::new(env.num_states(), 4, config)
    }

    #[test]
    fn dyna_without_planning_is_q_learning() {
        let cfg = TabularConfig {
            episodes: 40,
            alpha: 0.3,
            gamma: 0.95,
            ..TabularConfig::default()
        };
        let expected = q_learning(
            &mut GridWorld::dyna_maze(),
            &cfg,
            &mut StdRng::seed_from_u64(3),
        );

        // `q_learning` draws the next action before its update and draws one in the
        // terminal state too. In the same order, the agent uses the same random stream.
        let mut env = GridWorld::dyna_maze();
        let mut rng = StdRng::seed_from_u64(3);
        let mut agent = dyna(
            &env,
            DynaConfig {
                alpha: cfg.alpha,
                planning_steps: 0,
                ..DynaConfig::default()
            },
        );
        for &length in &expected.lengths {
            env.reset(&mut rng);
            let mut s = env.state();
            let mut a = agent.act(s, &mut rng);
            for k in 1..=length {
                let step = env.step(a);
                let next = env.state();
                let next_a = agent.act(next, &mut rng);
                let seen = Experience {
                    reward: step.reward,
                    next,
                    terminated: step.terminated,
                };
                agent.observe(s, a, seen, &mut rng);
                assert_eq!(step.done(), k == length);
                (s, a) = (next, next_a);
            }
        }
        assert_eq!(*agent.q(), expected.q);
        assert_eq!(agent.updates(), expected.lengths.iter().sum::<usize>());
    }

    #[test]
    fn more_planning_needs_fewer_real_steps() {
        // Real steps in episodes 2 to 10, summed over 10 seeds. The first episode is a
        // random walk for every agent, since there is no reward to plan with before its
        // end, and its length varies so much that it would hide the effect.
        let real_steps = |planning_steps| -> usize {
            (0..10)
                .map(|seed| {
                    let mut env = GridWorld::dyna_maze();
                    let mut rng = StdRng::seed_from_u64(seed);
                    let mut agent = dyna(
                        &env,
                        DynaConfig {
                            planning_steps,
                            ..DynaConfig::default()
                        },
                    );
                    train_episodes(&mut agent, &mut env, 10, &mut rng).lengths[1..]
                        .iter()
                        .sum::<usize>()
                })
                .sum()
        };
        let (none, five, fifty) = (real_steps(0), real_steps(5), real_steps(50));
        assert!(2 * five < none, "0 steps: {none}, 5 steps: {five}");
        assert!(fifty < five, "5 steps: {five}, 50 steps: {fifty}");
    }

    /// Updates until the greedy path from the start is optimal (14 steps).
    fn updates_until_optimal(agent: &mut impl PlanningAgent, seed: u64) -> usize {
        let mut env = GridWorld::dyna_maze();
        let mut check = env.clone();
        let mut rng = StdRng::seed_from_u64(seed);
        env.reset(&mut rng);
        for _ in 0..100_000 {
            if step_agent(agent, &mut env, &mut rng).done() {
                env.reset(&mut rng);
            }
            let mut quiet = StdRng::seed_from_u64(0);
            if greedy_steps(&mut check, agent.q(), 14, &mut quiet).is_some() {
                return agent.updates();
            }
        }
        panic!("no optimal path after 100 000 steps");
    }

    #[test]
    fn prioritized_sweeping_needs_far_fewer_updates() {
        let (mut sweeping, mut random) = (0, 0);
        for seed in 0..5 {
            // Enough exploration that finding the last shortcut does not depend on luck.
            let epsilon = 0.3;
            let cfg = SweepingConfig {
                epsilon,
                ..SweepingConfig::default()
            };
            let mut agent = PrioritizedSweeping::new(54, 4, cfg);
            sweeping += updates_until_optimal(&mut agent, seed);
            // The same step size for both.
            let cfg = DynaConfig {
                alpha: 1.0,
                epsilon,
                ..DynaConfig::default()
            };
            random += updates_until_optimal(&mut Dyna::new(54, 4, cfg), seed);
        }
        assert!(
            5 * sweeping < random,
            "prioritized {sweeping}, random {random}"
        );
    }

    #[test]
    fn prioritized_sweeping_follows_a_changed_model() {
        // 0 → 1 → end pays 1. Then the step from 0 leads to 2 instead, a dead end.
        let cfg = SweepingConfig {
            gamma: 0.5,
            ..SweepingConfig::default()
        };
        let mut agent = PrioritizedSweeping::new(4, 1, cfg);
        let mut rng = StdRng::seed_from_u64(0);
        let to = |next, reward, terminated| Experience {
            reward,
            next,
            terminated,
        };
        agent.observe(0, 0, to(1, 0.0, false), &mut rng);
        assert_eq!(agent.updates(), 0, "nothing to update yet");
        agent.observe(1, 0, to(3, 1.0, true), &mut rng);
        assert!((agent.q().get(1, 0) - 1.0).abs() < 1e-12);
        assert!((agent.q().get(0, 0) - 0.5).abs() < 1e-12);
        assert_eq!(agent.updates(), 2);

        agent.observe(0, 0, to(2, 0.0, false), &mut rng);
        assert!(agent.q().get(0, 0).abs() < 1e-12);
        assert!(agent.predecessors[1].is_empty());
        assert_eq!(agent.predecessors[2], [0]);
    }

    #[test]
    fn the_queue_skips_outdated_entries() {
        let mut q = PairQueue::new(4);
        q.raise(0, 1.0);
        q.raise(1, 2.0);
        q.raise(0, 3.0); // outdates (0, 1.0)
        q.raise(1, 0.5); // lower: ignored
        assert_eq!(q.pop(), Some(0));
        q.raise(2, 1.5);
        assert_eq!(q.pop(), Some(1));
        // A pair that comes back with a low priority must not be served by its old
        // entry (0, 1.0), which is still in the heap and would go first.
        q.pop();
        q.raise(0, 1.0);
        q.raise(0, 3.0);
        assert_eq!(q.pop(), Some(0));
        q.raise(2, 0.5);
        q.raise(0, 0.25);
        assert_eq!(q.pop(), Some(2));
        assert_eq!(q.pop(), Some(0));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn a_change_at_time_zero_is_there_from_the_start() {
        let env = ChangingMaze::new(GridWorld::new(1, 3, (0, 0)), 0, vec![(0, 1, Cell::Wall)]);
        assert_eq!(env.maze.cell(1), Cell::Wall);
    }

    #[test]
    fn expected_updates_never_take_an_illegal_action() {
        // The only legal action costs 1, so an illegal one worth 0 would look better.
        let mut mdp = FiniteMdp::new(2, 2);
        let next = 1;
        let (prob, reward) = (1.0, -1.0);
        mdp.set(0, 0, vec![Outcome { prob, next, reward }]);
        mdp.set_illegal(0, 1);
        mdp.set_terminal(1);
        for order in [UpdateOrder::Uniform, UpdateOrder::OnPolicy { epsilon: 0.5 }] {
            let mut rng = StdRng::seed_from_u64(0);
            let q = expected_updates(&mdp, 0, order, 50, &mut rng, |_, _| ());
            assert_eq!(q.row(0), [-1.0, f64::NEG_INFINITY], "{order:?}");
        }
    }

    #[test]
    fn mazes_have_the_stated_shortest_paths() {
        let shortest = |maze: &GridWorld| {
            let v = value_iteration(&maze.to_mdp(), 0.95, 1e-12, 1000).values[maze.start()];
            // V(start) = γ^(steps − 1).
            1.0 + v.ln() / 0.95_f64.ln()
        };
        for (mut env, change, before, after) in [
            (ChangingMaze::blocking(), 1000, 10.0, 16.0),
            (ChangingMaze::shortcut(), 3000, 16.0, 10.0),
        ] {
            let mut rng = StdRng::seed_from_u64(0);
            env.reset(&mut rng);
            for k in 0..change {
                assert_eq!(env.clock(), k);
                if k == 0 || k + 1 == change {
                    assert!((shortest(env.maze()) - before).abs() < 1e-6);
                }
                // Resets must not disturb the clock.
                if env.step(rng.random_range(0..4)).done() || k % 70 == 0 {
                    env.reset(&mut rng);
                }
            }
            assert!((shortest(env.maze()) - after).abs() < 1e-6);
        }
    }

    #[test]
    fn the_bonus_finds_the_shortcut() {
        let reward = |bonus| {
            let mut env = ChangingMaze::shortcut();
            let cfg = DynaConfig {
                alpha: 0.5,
                planning_steps: 20,
                bonus,
                ..DynaConfig::default()
            };
            let mut agent = dyna(&env, cfg);
            let mut rng = StdRng::seed_from_u64(0);
            cumulative_reward(&mut agent, &mut env, 6000, &mut rng);
            greedy_steps(&mut env, agent.q(), 30, &mut rng)
        };
        assert_eq!(reward(None), Some(16));
        assert_eq!(reward(Some(1e-3)), Some(10));
    }

    #[test]
    fn untried_actions_are_planned_only_with_a_bonus() {
        let seen = Experience {
            reward: 0.0,
            next: 1,
            terminated: false,
        };
        let q_after = |bonus| {
            let cfg = DynaConfig {
                alpha: 1.0,
                gamma: 0.0,
                planning_steps: 100,
                bonus,
                ..DynaConfig::default()
            };
            let mut agent = Dyna::new(2, 2, cfg);
            agent.observe(0, 0, seen, &mut StdRng::seed_from_u64(0));
            agent.q().clone()
        };
        assert_eq!(q_after(None).row(0), [0.0, 0.0]);
        // After one step, τ is 0 for the action just tried and 1 for the other.
        assert_eq!(q_after(Some(0.5)).row(0), [0.0, 0.5]);
    }

    #[test]
    fn sample_update_formula_matches_simulation() {
        let mut rng = StdRng::seed_from_u64(0);
        for b in [1, 2, 10, 100] {
            let rms = simulate_sample_updates(b, 2 * b, 20_000, &mut rng);
            for (i, e) in rms.iter().enumerate() {
                let theory = sample_update_error(b, i + 1);
                assert!(
                    (e - theory).abs() < 0.02 * theory + 1e-12,
                    "b = {b}, t = {}: {e} vs {theory}",
                    i + 1
                );
            }
        }
    }

    #[test]
    fn both_update_orders_solve_a_random_task() {
        let mut rng = StdRng::seed_from_u64(0);
        let mdp = random_mdp(50, 2, 3, 0.1, &mut rng);
        let exact = value_iteration(&mdp, 1.0, 1e-12, 10_000);

        // Uniform updates are value iteration on Q, one pair at a time.
        let mut calls = 0;
        let q = expected_updates(&mdp, 0, UpdateOrder::Uniform, 40_000, &mut rng, |k, _| {
            calls += 1;
            assert_eq!(k, calls);
        });
        assert_eq!(calls, 40_000);
        for (s, v) in exact.values.iter().enumerate() {
            assert!((q.max(s) - v).abs() < 1e-9, "state {s}");
        }
        // On-policy updates get at least the start state right.
        let order = UpdateOrder::OnPolicy { epsilon: 0.1 };
        let q = expected_updates(&mdp, 0, order, 40_000, &mut rng, |_, _| {});
        assert!((q.max(0) - exact.values[0]).abs() < 1e-3);
    }

    #[test]
    fn rtdp_converges_where_the_optimal_policy_goes() {
        let mut g = GridWorld::new(6, 6, (5, 0));
        g.slip = 0.2;
        g.step_reward = -1.0;
        for col in 1..5 {
            g.set(3, col, Cell::Wall);
        }
        g.set(5, 5, Cell::Terminal(0.0));
        let mdp = g.to_mdp();
        let exact = value_iteration(&mdp, 1.0, 1e-12, 10_000);

        let mut rtdp = Rtdp::new(&mdp, 1.0, 0.0);
        let mut rng = StdRng::seed_from_u64(0);
        for _ in 0..5000 {
            let steps = rtdp.trial(g.start(), 10_000, &mut rng);
            assert!(steps < 10_000);
        }

        // Every state that the optimal policy can reach from the start.
        let mut reachable = vec![g.start()];
        let mut i = 0;
        while i < reachable.len() {
            let s = reachable[i];
            i += 1;
            if mdp.is_terminal(s) {
                continue;
            }
            for o in mdp.outcomes(s, exact.policy[s]) {
                if !reachable.contains(&o.next) {
                    reachable.push(o.next);
                }
            }
        }
        assert!(reachable.len() > 10, "{}", reachable.len());
        for &s in &reachable {
            let (v, want) = (rtdp.values()[s], exact.values[s]);
            assert!((v - want).abs() < 1e-6, "state {s}: {v} vs {want}");
        }
        // Elsewhere it stays optimistic, having spent little effort there.
        for (v, want) in rtdp.values().iter().zip(&exact.values) {
            assert!(*v >= want - 1e-9);
        }

        // A closer optimistic guess, the distance without walls or slipping, gives the
        // same values for fewer updates.
        let guess = (0..mdp.num_states())
            .map(|s| {
                let (row, col) = g.coords(s);
                -((5 - row + 5 - col) as f64)
            })
            .collect();
        let mut informed = Rtdp::with_values(&mdp, 1.0, guess);
        for _ in 0..5000 {
            informed.trial(g.start(), 10_000, &mut rng);
        }
        for &s in &reachable {
            assert!((informed.values()[s] - exact.values[s]).abs() < 1e-6);
        }
        assert!(informed.updates() < rtdp.updates());
    }

    #[test]
    fn rollouts_estimate_the_base_policy_and_improve_it() {
        // Base policy: always go right in the slippery 4 × 3 world.
        let g = GridWorld::russell_norvig();
        let mdp = g.to_mdp();
        let base = vec![crate::gridworld::RIGHT; mdp.num_states()];
        let v = policy_evaluation(&mdp, &base, 1.0, 1e-12, 10_000);
        let mut rng = StdRng::seed_from_u64(0);
        let cfg = RolloutConfig {
            rollouts: 4000,
            ..RolloutConfig::default()
        };

        let mut improved = base.clone();
        for s in (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s)) {
            let estimates = rollout_values(&mdp, &s, |&s, _: &mut StdRng| base[s], &cfg, &mut rng);
            for e in &estimates {
                let exact = mdp.q_value(&v, 1.0, s, e.action);
                assert!(
                    (e.value - exact).abs() < 0.1,
                    "Q({s}, {}): {} vs {exact}",
                    e.action,
                    e.value
                );
            }
            improved[s] = rollout_action(&mdp, &s, |&s, _: &mut StdRng| base[s], &cfg, &mut rng);
        }
        let better = policy_evaluation(&mdp, &improved, 1.0, 1e-12, 10_000);
        assert!(better.iter().zip(&v).all(|(b, a)| *b > a - 0.05));
        assert!(better[g.start()] > v[g.start()] + 0.1);
    }
}
