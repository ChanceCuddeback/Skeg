//! Monte Carlo tree search (S&B §8.11): plan for the state you are in, by
//! simulating from it and remembering where the good outcomes were.
//!
//! A learner that stores a value for every state spends most of its memory on
//! states it will never meet. Search at decision time does the opposite. It starts
//! from the current state, runs many simulated episodes through a
//! [`GenerativeModel`], and keeps statistics only for the first few moves of them.
//! Each simulation has four phases:
//!
//! 1. **Selection.** Walk down the stored tree. In a state whose actions have all
//!    been tried, take the one with the best upper confidence bound (the UCT rule),
//!    `mean return + c √(ln N(s) / N(s, a))`. The first term exploits; the second
//!    grows for actions that have been neglected.
//! 2. **Expansion.** On reaching an action that was never tried, take it and add the
//!    state it leads to as a new node.
//! 3. **Simulation.** Finish the episode with a cheap *rollout policy*, by default
//!    uniformly random. Nothing from this part is stored.
//! 4. **Backup.** Add the return to the statistics of every edge on the path through
//!    the tree: `N += 1`, `Q += (G − Q) / N`.
//!
//! The tree therefore grows deepest where the returns are best, and the policy
//! inside it is better than the rollout policy that feeds it. When the real move has
//! been made, [`Mcts::advance`] keeps the part of the tree below it for the next
//! search.
//!
//! **Chance and opponents.** A random transition may lead from one edge to several
//! child nodes, one per sampled next state. In a two-player zero-sum game all
//! rewards are written from the first player's side, and states where
//! [`GenerativeModel::maximizing`] is false choose the *lowest* return instead.

use rand::{Rng, RngExt};

use crate::mdp::FiniteMdp;

/// One simulated transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition<S> {
    /// State after the action.
    pub next: S,
    /// Reward for the transition.
    pub reward: f64,
    /// Whether `next` is terminal.
    pub terminated: bool,
}

/// A model that can be asked for a sample of what happens next.
///
/// This is weaker than a [`FiniteMdp`], which lists every outcome with its
/// probability, and it is all that sample-based planning needs. Many systems are
/// easy to simulate although their probabilities are hard to write down.
pub trait GenerativeModel {
    /// A full description of the situation: everything that decides what can follow.
    type State: Clone + PartialEq;

    /// The actions allowed in the non-terminal state `state`. Must not be empty.
    fn actions(&self, state: &Self::State) -> Vec<usize>;

    /// Sample the result of `action` in `state`.
    fn sample<R: Rng + ?Sized>(
        &self,
        state: &Self::State,
        action: usize,
        rng: &mut R,
    ) -> Transition<Self::State>;

    /// Whether whoever moves in `state` wants high returns. The default, always
    /// true, is a single agent. A two-player zero-sum game returns false for the
    /// second player.
    fn maximizing(&self, _state: &Self::State) -> bool {
        true
    }
}

impl<M: GenerativeModel> GenerativeModel for &M {
    type State = M::State;

    fn actions(&self, state: &Self::State) -> Vec<usize> {
        (**self).actions(state)
    }

    fn sample<R: Rng + ?Sized>(
        &self,
        state: &Self::State,
        action: usize,
        rng: &mut R,
    ) -> Transition<Self::State> {
        (**self).sample(state, action, rng)
    }

    fn maximizing(&self, state: &Self::State) -> bool {
        (**self).maximizing(state)
    }
}

impl GenerativeModel for FiniteMdp {
    type State = usize;

    fn actions(&self, state: &usize) -> Vec<usize> {
        self.legal_actions(*state).collect()
    }

    /// # Panics
    ///
    /// If no outcomes are defined for `(state, action)`.
    fn sample<R: Rng + ?Sized>(
        &self,
        state: &usize,
        action: usize,
        rng: &mut R,
    ) -> Transition<usize> {
        let outcomes = self.outcomes(*state, action);
        assert!(
            !outcomes.is_empty(),
            "no outcomes for (s = {state}, a = {action})"
        );
        let u: f64 = rng.random();
        let mut acc = 0.0;
        let mut chosen = outcomes[outcomes.len() - 1];
        for &o in outcomes {
            acc += o.prob;
            if u < acc {
                chosen = o;
                break;
            }
        }
        Transition {
            next: chosen.next,
            reward: chosen.reward,
            terminated: self.is_terminal(chosen.next),
        }
    }
}

/// Discounted return of following `policy` from `state` until the episode ends or
/// `max_steps` transitions have passed. A cut-off episode counts only the rewards
/// that were seen.
pub fn simulate<M, R>(
    model: &M,
    state: &M::State,
    policy: &mut impl FnMut(&M::State, &mut R) -> usize,
    gamma: f64,
    max_steps: usize,
    rng: &mut R,
) -> f64
where
    M: GenerativeModel,
    R: Rng + ?Sized,
{
    let mut state = state.clone();
    let (mut total, mut discount) = (0.0, 1.0);
    for _ in 0..max_steps {
        let action = policy(&state, rng);
        let t = model.sample(&state, action, rng);
        total += discount * t.reward;
        discount *= gamma;
        if t.terminated {
            break;
        }
        state = t.next;
    }
    total
}

/// Settings for [`Mcts`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MctsConfig {
    /// Exploration constant `c` of the UCT rule, in units of the return. For returns
    /// in `[0, 1]` the usual choice is about `√2`. Scale it with the spread of the
    /// returns, rollouts included: if one unlucky rollout costs much more than `c`,
    /// its action may not be tried again for a very long time.
    pub exploration: f64,
    /// Discount `γ`.
    pub gamma: f64,
    /// Cap on the length of the rollout after the tree has been left.
    pub max_rollout: usize,
}

impl Default for MctsConfig {
    fn default() -> Self {
        Self {
            exploration: std::f64::consts::SQRT_2,
            gamma: 1.0,
            max_rollout: 1000,
        }
    }
}

/// What the search knows about one action in the root state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActionStats {
    /// The action.
    pub action: usize,
    /// Number of simulations that took it.
    pub visits: usize,
    /// Mean return of those simulations.
    pub value: f64,
}

/// An action below a node: its statistics and the states it has led to.
#[derive(Clone, Debug)]
struct Edge {
    stats: ActionStats,
    children: Vec<usize>,
}

#[derive(Clone, Debug)]
struct Node<S> {
    state: S,
    terminal: bool,
    maximizing: bool,
    edges: Vec<Edge>,
    /// Actions not tried yet, in random order.
    untried: Vec<usize>,
}

/// A search tree rooted at the current state.
#[derive(Clone, Debug)]
pub struct Mcts<M: GenerativeModel> {
    model: M,
    config: MctsConfig,
    /// `nodes[0]` is the root; children are referred to by index.
    nodes: Vec<Node<M::State>>,
}

impl<M: GenerativeModel> Mcts<M> {
    /// An empty tree for deciding in the non-terminal state `root`.
    pub fn new(model: M, root: M::State, config: MctsConfig) -> Self {
        let mut tree = Self {
            model,
            config,
            nodes: Vec::new(),
        };
        tree.add_node(root, false);
        tree
    }

    fn add_node(&mut self, state: M::State, terminal: bool) -> usize {
        let untried = if terminal {
            Vec::new()
        } else {
            self.model.actions(&state)
        };
        let maximizing = self.model.maximizing(&state);
        self.nodes.push(Node {
            state,
            terminal,
            maximizing,
            edges: Vec::with_capacity(untried.len()),
            untried,
        });
        self.nodes.len() - 1
    }

    /// The state the tree is rooted at.
    pub fn root(&self) -> &M::State {
        &self.nodes[0].state
    }

    /// Number of states stored in the tree.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether no simulation has been run (or kept) yet: the tree is just the root.
    pub fn is_empty(&self) -> bool {
        self.nodes.len() == 1
    }

    /// Run `simulations` more simulations with a uniformly random rollout policy.
    pub fn search<R: Rng + ?Sized>(&mut self, simulations: usize, rng: &mut R) {
        let uniform = |model: &M, s: &M::State, rng: &mut R| {
            let actions = model.actions(s);
            actions[rng.random_range(0..actions.len())]
        };
        self.search_with(simulations, uniform, rng);
    }

    /// Run `simulations` more simulations with a given rollout policy, which picks an
    /// action from the model, the state and the random stream. A policy that knows
    /// something about the problem makes each simulation worth more.
    pub fn search_with<R: Rng + ?Sized>(
        &mut self,
        simulations: usize,
        mut policy: impl FnMut(&M, &M::State, &mut R) -> usize,
        rng: &mut R,
    ) {
        for _ in 0..simulations {
            let (path, leaf) = self.descend(rng);
            let leaf = &self.nodes[leaf];
            let tail = if leaf.terminal {
                0.0
            } else {
                simulate(
                    &self.model,
                    &leaf.state,
                    &mut |s: &M::State, rng: &mut R| policy(&self.model, s, rng),
                    self.config.gamma,
                    self.config.max_rollout,
                    rng,
                )
            };
            self.backup(&path, tail);
        }
    }

    /// Selection and expansion: walk from the root to a new or terminal node.
    /// Returns the edges taken as `(node, edge, reward)`, and the last node.
    fn descend<R: Rng + ?Sized>(&mut self, rng: &mut R) -> (Vec<(usize, usize, f64)>, usize) {
        let mut path = Vec::new();
        let mut node = 0;
        while !self.nodes[node].terminal {
            let expanding = !self.nodes[node].untried.is_empty();
            let edge = if expanding {
                self.open_edge(node, rng)
            } else {
                self.select(node)
            };
            let action = self.nodes[node].edges[edge].stats.action;
            let t = self.model.sample(&self.nodes[node].state, action, rng);
            path.push((node, edge, t.reward));
            // A chance outcome that this edge has not produced before is also a new
            // leaf, even if the action itself is not new.
            let known = self.nodes[node].edges[edge]
                .children
                .iter()
                .copied()
                .find(|&c| self.nodes[c].terminal == t.terminated && self.nodes[c].state == t.next);
            if let Some(child) = known {
                node = child;
            } else {
                let child = self.add_node(t.next, t.terminated);
                self.nodes[node].edges[edge].children.push(child);
                return (path, child);
            }
        }
        (path, node)
    }

    /// Move a random untried action of `node` to its edges.
    fn open_edge<R: Rng + ?Sized>(&mut self, node: usize, rng: &mut R) -> usize {
        let n = &mut self.nodes[node];
        let pick = rng.random_range(0..n.untried.len());
        let action = n.untried.swap_remove(pick);
        n.edges.push(Edge {
            stats: ActionStats {
                action,
                visits: 0,
                value: 0.0,
            },
            children: Vec::new(),
        });
        n.edges.len() - 1
    }

    /// The UCT choice in a node whose actions have all been tried.
    fn select(&self, node: usize) -> usize {
        let n = &self.nodes[node];
        let total: usize = n.edges.iter().map(|e| e.stats.visits).sum();
        let log_total = (total as f64).ln();
        let sign = if n.maximizing { 1.0 } else { -1.0 };
        let bound = |e: &Edge| {
            sign * e.stats.value
                + self.config.exploration * (log_total / e.stats.visits as f64).sqrt()
        };
        let mut best = (0, f64::NEG_INFINITY);
        for (i, e) in n.edges.iter().enumerate() {
            let b = bound(e);
            if b > best.1 {
                best = (i, b);
            }
        }
        best.0
    }

    fn backup(&mut self, path: &[(usize, usize, f64)], tail: f64) {
        let mut g = tail;
        for &(node, edge, reward) in path.iter().rev() {
            g = reward + self.config.gamma * g;
            let stats = &mut self.nodes[node].edges[edge].stats;
            stats.visits += 1;
            stats.value += (g - stats.value) / stats.visits as f64;
        }
    }

    /// Statistics of the root's actions, ordered by action. Actions that were never
    /// tried are missing.
    pub fn stats(&self) -> Vec<ActionStats> {
        let mut out: Vec<_> = self.nodes[0].edges.iter().map(|e| e.stats).collect();
        out.sort_by_key(|s| s.action);
        out
    }

    /// The root action with the most visits, or `None` before the first simulation.
    ///
    /// The visit count is a safer choice than the mean, since a high mean can rest on
    /// a few lucky simulations. Equal counts are decided by the mean.
    pub fn best_action(&self) -> Option<usize> {
        let sign = if self.nodes[0].maximizing { 1.0 } else { -1.0 };
        self.stats()
            .into_iter()
            .max_by(|a, b| {
                a.visits
                    .cmp(&b.visits)
                    .then((sign * a.value).total_cmp(&(sign * b.value)))
            })
            .map(|s| s.action)
    }

    /// Make `action` and its actual result `next` the new root, keeping everything
    /// already learned below it. Returns the number of stored states kept. If the
    /// search never saw this result, the tree starts afresh from `next`.
    ///
    /// In a two-player game call it once for each player's move.
    pub fn advance(&mut self, action: usize, next: &M::State) -> usize {
        let child = self.nodes[0]
            .edges
            .iter()
            .find(|e| e.stats.action == action)
            .and_then(|e| {
                e.children
                    .iter()
                    .copied()
                    .find(|&c| self.nodes[c].state == *next && !self.nodes[c].terminal)
            });
        let Some(child) = child else {
            self.nodes.clear();
            self.add_node(next.clone(), false);
            return 0;
        };
        // Copy the subtree breadth-first, so parents get their new index first.
        let mut kept: Vec<Node<M::State>> = vec![self.nodes[child].clone()];
        let mut i = 0;
        while i < kept.len() {
            for e in 0..kept[i].edges.len() {
                for c in 0..kept[i].edges[e].children.len() {
                    let old = kept[i].edges[e].children[c];
                    kept[i].edges[e].children[c] = kept.len();
                    kept.push(self.nodes[old].clone());
                }
            }
            i += 1;
        }
        self.nodes = kept;
        self.nodes.len()
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::mdp::Outcome;

    /// Three-pile Nim: remove any number of stones from one pile; whoever takes the
    /// last stone wins. Bouton's theorem: the player to move wins exactly when the
    /// XOR of the pile sizes is not zero.
    #[derive(Clone, Copy, Debug)]
    struct Nim;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Piles {
        piles: [usize; 3],
        first_to_move: bool,
    }

    impl Piles {
        fn nim_sum(&self) -> usize {
            self.piles.iter().fold(0, |acc, p| acc ^ p)
        }

        /// Action `3 · (k − 1) + i` takes `k` stones from pile `i`.
        fn after(mut self, action: usize) -> Self {
            self.piles[action % 3] -= action / 3 + 1;
            self.first_to_move = !self.first_to_move;
            self
        }
    }

    impl GenerativeModel for Nim {
        type State = Piles;

        fn actions(&self, s: &Piles) -> Vec<usize> {
            (0..3)
                .flat_map(|i| (0..s.piles[i]).map(move |k| 3 * k + i))
                .collect()
        }

        fn sample<R: Rng + ?Sized>(
            &self,
            s: &Piles,
            action: usize,
            _rng: &mut R,
        ) -> Transition<Piles> {
            let next = s.after(action);
            let terminated = next.piles == [0; 3];
            let reward = match (terminated, s.first_to_move) {
                (false, _) => 0.0,
                (true, true) => 1.0,
                (true, false) => -1.0,
            };
            Transition {
                next,
                reward,
                terminated,
            }
        }

        fn maximizing(&self, s: &Piles) -> bool {
            s.first_to_move
        }
    }

    #[test]
    fn plays_nim_perfectly() {
        // Every winnable position with up to 3 stones per pile, for both players.
        let mut rng = StdRng::seed_from_u64(0);
        let mut checked = 0;
        for code in 1..64 {
            for first_to_move in [true, false] {
                let s = Piles {
                    piles: [code % 4, code / 4 % 4, code / 16],
                    first_to_move,
                };
                if s.nim_sum() == 0 {
                    continue;
                }
                let mut tree = Mcts::new(Nim, s, MctsConfig::default());
                tree.search(3000, &mut rng);
                let a = tree.best_action().expect("searched");
                assert_eq!(s.after(a).nim_sum(), 0, "{s:?} played {a}");
                checked += 1;
            }
        }
        assert_eq!(checked, 96);
    }

    #[test]
    fn values_approach_the_game_value() {
        // (1, 2, 3) is lost for the player to move, (1, 2, 2) is won.
        let mut rng = StdRng::seed_from_u64(1);
        for (piles, value) in [([1, 2, 3], -1.0), ([1, 2, 2], 1.0)] {
            let s = Piles {
                piles,
                first_to_move: true,
            };
            let mut tree = Mcts::new(Nim, s, MctsConfig::default());
            tree.search(20_000, &mut rng);
            let best = tree.best_action().expect("searched");
            let v = tree
                .stats()
                .iter()
                .find(|x| x.action == best)
                .expect("root action")
                .value;
            assert!((v - value).abs() < 0.1, "{piles:?}: {v}");
        }
    }

    #[test]
    fn discounts_delayed_rewards_and_skips_illegal_actions() {
        // 0.6 now against 1 after two more steps, worth γ² = 0.25: only a search and
        // rollouts that discount prefer the first. Action 2 is illegal everywhere.
        let sure = |next, reward| {
            vec![Outcome {
                prob: 1.0,
                next,
                reward,
            }]
        };
        let mut mdp = FiniteMdp::new(4, 3);
        mdp.set(0, 0, sure(3, 0.6));
        mdp.set(0, 1, sure(1, 0.0));
        for a in 0..2 {
            mdp.set(1, a, sure(2, 0.0));
            mdp.set(2, a, sure(3, 1.0));
        }
        for s in 0..3 {
            mdp.set_illegal(s, 2);
        }
        mdp.set_terminal(3);
        let config = MctsConfig {
            gamma: 0.5,
            ..MctsConfig::default()
        };
        // One simulation per action tests the rollouts, many test the tree.
        for simulations in [2, 2000] {
            let mut tree = Mcts::new(&mdp, 0, config);
            tree.search(simulations, &mut StdRng::seed_from_u64(0));
            let stats = tree.stats();
            assert_eq!(stats.len(), 2);
            assert!((stats[0].value - 0.6).abs() < 1e-12);
            assert!((stats[1].value - 0.25).abs() < 1e-12, "{stats:?}");
        }
    }

    #[test]
    fn handles_chance_nodes() {
        // State 0: action 0 pays 0.5 for sure; action 1 leads to state 1 or 2 with equal
        // chance. There, the right action pays 1.0 or 0.4, the wrong one nothing. So
        // Q*(0, 1) = 0.7, but a random rollout sees only 0.35: the search must learn what
        // to do after each chance outcome.
        let sure = |next, reward| {
            vec![Outcome {
                prob: 1.0,
                next,
                reward,
            }]
        };
        let mut mdp = FiniteMdp::new(4, 2);
        mdp.set(0, 0, sure(3, 0.5));
        let half = |next| Outcome {
            prob: 0.5,
            next,
            reward: 0.0,
        };
        mdp.set(0, 1, vec![half(1), half(2)]);
        mdp.set(1, 0, sure(3, 1.0));
        mdp.set(1, 1, sure(3, 0.0));
        mdp.set(2, 0, sure(3, 0.0));
        mdp.set(2, 1, sure(3, 0.4));
        mdp.set_terminal(3);

        let mut tree = Mcts::new(&mdp, 0, MctsConfig::default());
        tree.search(20_000, &mut StdRng::seed_from_u64(2));
        assert_eq!(tree.best_action(), Some(1));
        let v = tree.stats()[1].value;
        assert!((v - 0.7).abs() < 0.02, "Q(0, 1) = {v}");
    }

    #[test]
    fn advancing_keeps_the_subtree() {
        let s = Piles {
            piles: [1, 2, 3],
            first_to_move: true,
        };
        let mut rng = StdRng::seed_from_u64(3);
        let mut tree = Mcts::new(Nim, s, MctsConfig::default());
        tree.search(2000, &mut rng);
        let a = tree.best_action().expect("searched");
        let visits = tree
            .stats()
            .iter()
            .find(|x| x.action == a)
            .expect("root action")
            .visits;
        let kept = tree.advance(a, &s.after(a));
        assert!(kept > 1);
        assert_eq!(kept, tree.len());
        assert_eq!(*tree.root(), s.after(a));
        // Every visit but the first, which stopped at the new node, went on below it.
        let below: usize = tree.stats().iter().map(|x| x.visits).sum();
        assert_eq!(below, visits - 1);
        // The kept tree is usable, and an unseen result restarts it.
        tree.search(100, &mut rng);
        assert_eq!(tree.advance(usize::MAX, &s), 0);
        assert!(tree.is_empty());
    }

    #[test]
    fn a_known_winning_rollout_policy_can_replace_the_random_one() {
        // With perfect play in the rollouts, a single visit per action is enough.
        let s = Piles {
            piles: [3, 2, 2],
            first_to_move: true,
        };
        let mut rng = StdRng::seed_from_u64(4);
        let mut tree = Mcts::new(Nim, s, MctsConfig::default());
        let perfect = |m: &Nim, s: &Piles, _: &mut StdRng| {
            let actions = m.actions(s);
            *actions
                .iter()
                .find(|&&a| s.after(a).nim_sum() == 0)
                .unwrap_or(&actions[0])
        };
        tree.search_with(7, perfect, &mut rng);
        for x in tree.stats() {
            let won = s.after(x.action).nim_sum() == 0;
            assert!((x.value - if won { 1.0 } else { -1.0 }).abs() < 1e-12);
        }
    }
}
