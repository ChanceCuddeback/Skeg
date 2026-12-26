//! The windy grid world (S&B Example 6.5), with the king's moves of Exercise 6.9
//! and the random wind of Exercise 6.10.
//!
//! The agent crosses a 7 × 10 grid from the left side to a goal on the right.
//! A wind blows upward in the middle columns and shifts every move by the wind
//! strength of the column the move *starts* from. The agent therefore has to aim
//! below the goal, go past it and come back. Every step costs −1, with no discount,
//! so the value of a state is minus the number of steps to the goal.
//!
//! The task punishes methods that wait for the end of an episode: many policies
//! never reach the goal, and Monte Carlo learns nothing from an episode that does
//! not end. One-step methods notice during the episode that the policy is poor.
//!
//! The move and the wind are added first, and the sum is then clipped to the grid.
//! As in [`gridworld`](crate::gridworld), the same world is both an
//! [`Environment`] and an exact [`FiniteMdp`] ([`WindyGrid::to_mdp`]), so dynamic
//! programming can check what the learners find.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::mdp::{FiniteMdp, Outcome};

/// Which moves the agent has. The first four actions are always up, right, down
/// and left, numbered as in [`gridworld`](crate::gridworld).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moves {
    /// Up, right, down, left (Example 6.5).
    Four,
    /// The four moves and the four diagonals (Exercise 6.9).
    King,
    /// King's moves, and a ninth action that moves only with the wind
    /// (the second part of Exercise 6.9).
    KingAndStay,
}

/// `(row, col)` displacement of each action; row 0 is the top row.
const OFFSETS: [(isize, isize); 9] = [
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 1),
    (1, 1),
    (1, -1),
    (-1, -1),
    (0, 0),
];

impl Moves {
    /// Number of actions: 4, 8 or 9.
    pub fn count(self) -> usize {
        match self {
            Self::Four => 4,
            Self::King => 8,
            Self::KingAndStay => 9,
        }
    }
}

const ROWS: usize = 7;
const COLS: usize = 10;
/// Cells the wind pushes the agent up, per column.
const WIND: [isize; COLS] = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0];
const START: usize = 3 * COLS;
const GOAL: usize = 3 * COLS + 7;

/// The 7 × 10 windy grid. State `s = row · 10 + col`, with row 0 at the top.
#[derive(Clone, Debug)]
pub struct WindyGrid {
    moves: Moves,
    random_wind: bool,
    /// Episodes are truncated after this many steps (default 10 000).
    pub max_steps: usize,
    rng: Xoshiro256PlusPlus,
    state: usize,
    steps: usize,
    done: bool,
}

impl WindyGrid {
    /// The windy grid with a steady wind.
    pub fn new(moves: Moves) -> Self {
        Self {
            moves,
            random_wind: false,
            max_steps: 10_000,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            state: START,
            steps: 0,
            done: true,
        }
    }

    /// Exercise 6.10: in a column with wind, its strength on each step is one less
    /// than the mean, the mean, or one more, each with probability 1/3. Columns
    /// without wind stay calm.
    #[must_use]
    pub fn with_random_wind(mut self) -> Self {
        self.random_wind = true;
        self
    }

    /// Grid height.
    pub fn rows(&self) -> usize {
        ROWS
    }

    /// Grid width.
    pub fn cols(&self) -> usize {
        COLS
    }

    /// Mean wind strength of each column.
    pub fn wind(&self) -> [usize; COLS] {
        WIND.map(isize::unsigned_abs)
    }

    /// The start state.
    pub fn start(&self) -> usize {
        START
    }

    /// The goal state.
    pub fn goal(&self) -> usize {
        GOAL
    }

    /// `(row, col)` of state `s`.
    pub fn coords(&self, s: usize) -> (usize, usize) {
        (s / COLS, s % COLS)
    }

    /// Where `action` leads from `s` when the wind is `gust` stronger than its mean.
    fn land(&self, s: usize, action: usize, gust: isize) -> usize {
        assert!(action < self.moves.count(), "no such action: {action}");
        let (row, col) = (s / COLS, s % COLS);
        let (down, right) = OFFSETS[action];
        let row = shift(row, down - WIND[col] - gust, ROWS);
        let col = shift(col, right, COLS);
        row * COLS + col
    }

    /// The possible gusts in the column of `s`, all equally likely.
    fn gusts(&self, s: usize) -> &'static [isize] {
        if self.random_wind && WIND[s % COLS] > 0 {
            &[-1, 0, 1]
        } else {
            &[0]
        }
    }

    /// The exact transition model.
    pub fn to_mdp(&self) -> FiniteMdp {
        let mut mdp = FiniteMdp::new(ROWS * COLS, self.moves.count());
        mdp.set_terminal(GOAL);
        for s in (0..ROWS * COLS).filter(|&s| s != GOAL) {
            let gusts = self.gusts(s);
            for a in 0..self.moves.count() {
                let outcomes = gusts
                    .iter()
                    .map(|&gust| Outcome {
                        prob: 1.0 / gusts.len() as f64,
                        next: self.land(s, a, gust),
                        reward: -1.0,
                    })
                    .collect();
                mdp.set(s, a, outcomes);
            }
        }
        mdp
    }

    fn observation(&self) -> Vec<f64> {
        let (row, col) = self.coords(self.state);
        vec![row as f64, col as f64]
    }
}

/// `x + by`, clipped to `0..len`.
fn shift(x: usize, by: isize, len: usize) -> usize {
    x.saturating_add_signed(by).min(len - 1)
}

impl Environment for WindyGrid {
    type Action = usize;

    /// `[row, col]`.
    fn observation_dim(&self) -> usize {
        2
    }

    /// Starts at the start cell and reseeds the wind from `rng`.
    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.state = START;
        self.steps = 0;
        self.done = false;
        self.observation()
    }

    /// # Panics
    ///
    /// If `action` is out of range or the episode has ended.
    fn step(&mut self, action: usize) -> Step {
        assert!(!self.done, "step called on a finished episode; call reset");
        let gusts = self.gusts(self.state);
        let gust = gusts[self.rng.random_range(0..gusts.len())];
        self.state = self.land(self.state, action, gust);
        self.steps += 1;
        let terminated = self.state == GOAL;
        let truncated = !terminated && self.steps >= self.max_steps;
        self.done = terminated || truncated;
        Step {
            observation: self.observation(),
            reward: -1.0,
            terminated,
            truncated,
        }
    }
}

impl DiscreteActions for WindyGrid {
    fn num_actions(&self) -> usize {
        self.moves.count()
    }
}

impl DiscreteStates for WindyGrid {
    fn num_states(&self) -> usize {
        ROWS * COLS
    }

    fn state(&self) -> usize {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;
    use crate::gridworld::{DOWN, LEFT, RIGHT, UP};
    use crate::mdp::value_iteration;
    use crate::tabular::rollout;

    fn optimal(world: &WindyGrid) -> crate::mdp::DpSolution {
        value_iteration(&world.to_mdp(), 1.0, 1e-10, 10_000)
    }

    #[test]
    fn shortest_paths_are_15_steps_and_7_with_kings_moves() {
        for (moves, steps) in [(Moves::Four, 15), (Moves::King, 7), (Moves::KingAndStay, 7)] {
            let mut world = WindyGrid::new(moves);
            let sol = optimal(&world);
            assert!((sol.values[START] + f64::from(steps)).abs() < 1e-9);
            let (path, ret) = rollout(&mut world, &sol.policy, &mut StdRng::seed_from_u64(0));
            assert_eq!(path.len(), steps as usize + 1);
            assert!((ret + f64::from(steps)).abs() < 1e-9);
        }
    }

    #[test]
    fn wind_acts_from_the_column_that_is_left() {
        let w = WindyGrid::new(Moves::Four);
        let at = |r: usize, c: usize| r * COLS + c;
        assert_eq!(w.land(at(3, 2), RIGHT, 0), at(3, 3)); // calm column
        assert_eq!(w.land(at(3, 3), RIGHT, 0), at(2, 4)); // wind 1
        assert_eq!(w.land(at(3, 6), LEFT, 0), at(1, 5)); // wind 2
        assert_eq!(w.land(at(3, 3), DOWN, 0), at(3, 3)); // wind undoes the move
    }

    #[test]
    fn move_and_wind_are_summed_before_clipping() {
        let w = WindyGrid::new(Moves::Four).with_random_wind();
        let at = |r: usize, c: usize| r * COLS + c;
        // Down at the bottom edge against wind 1: +1 − 1 = 0.
        assert_eq!(w.land(at(6, 3), DOWN, 0), at(6, 3));
        // Up at the top edge, and wind 1 that drops to 0.
        assert_eq!(w.land(at(0, 3), UP, -1), at(0, 3));
        assert_eq!(w.land(at(0, 0), LEFT, 0), at(0, 0));
    }

    #[test]
    fn random_wind_costs_steps_and_sampling_matches_the_model() {
        let steady = optimal(&WindyGrid::new(Moves::King));
        let mut world = WindyGrid::new(Moves::King).with_random_wind();
        let random = optimal(&world);
        assert!(random.values[START] < steady.values[START] - 1.0);
        // The mean sampled return of the optimal policy is its exact value.
        let mut rng = StdRng::seed_from_u64(0);
        let runs = 20_000;
        let mean = (0..runs)
            .map(|_| rollout(&mut world, &random.policy, &mut rng).1)
            .sum::<f64>()
            / f64::from(runs);
        assert!(
            (mean - random.values[START]).abs() < 0.15,
            "sampled {mean:.3}, exact {:.3}",
            random.values[START]
        );
    }
}
