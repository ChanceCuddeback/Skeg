//! Shared pieces for the Sutton & Barto Chapter 8 examples: mazes of any size with
//! known shortest paths, checkpoints for learning curves, and the game of Nim.

use rand::Rng;
use skeg_lab_rl::mcts::{GenerativeModel, Transition};
use skeg_lab_rl::{Cell, GridWorld, value_iteration};

/// The Dyna maze (Fig. 8.2) with every cell replaced by a `k × k` block, which gives
/// `47 k²` states that are not walls and paths about `k` times as long. The agent
/// starts in the top left corner of the start block; the whole goal block ends the
/// episode with reward +1.
///
/// # Panics
///
/// If `k` is zero.
pub fn scaled_dyna_maze(k: usize) -> GridWorld {
    assert!(k > 0, "scale must be positive");
    let small = GridWorld::dyna_maze();
    let (rows, cols) = (small.rows(), small.cols());
    let (start_row, start_col) = small.coords(small.start());
    let mut maze = GridWorld::new(rows * k, cols * k, (start_row * k, start_col * k));
    maze.max_steps = usize::MAX;
    for row in 0..rows * k {
        for col in 0..cols * k {
            let cell = small.cell(row / k * cols + col / k);
            if cell != Cell::Free {
                maze.set(row, col, cell);
            }
        }
    }
    maze
}

/// Length of the shortest path of a deterministic maze whose only reward is +1 at the
/// goal, from its optimal value `V*(start) = γ^(steps − 1)`.
pub fn shortest_path(maze: &GridWorld) -> usize {
    let gamma: f64 = 0.95;
    let v = value_iteration(&maze.to_mdp(), gamma, 1e-9, 100_000).values[maze.start()];
    1 + (v.ln() / gamma.ln()).round() as usize
}

/// About `n` integers from 1 to `last`, spaced evenly on a log scale.
pub fn log_spaced(last: usize, n: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (0..n)
        .map(|i| {
            let x = i as f64 / (n - 1) as f64;
            (last as f64).powf(x).round() as usize
        })
        .collect();
    out.dedup();
    out
}

/// Mean of a sample.
pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Standard error of the mean of a sample.
pub fn standard_error(x: &[f64]) -> f64 {
    let m = mean(x);
    let n = x.len() as f64;
    (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt()
}

/// Three-pile Nim. A move takes any number of stones from one pile, and whoever takes
/// the last stone wins. The outcome is known exactly (Bouton, 1901): the player to
/// move can force a win unless the XOR of the pile sizes, the *Nim sum*, is zero, and
/// the winning moves are those that make it zero.
#[derive(Clone, Copy, Debug)]
pub struct Nim;

/// A Nim position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piles {
    /// Stones in each pile.
    pub stones: [usize; 3],
    /// Whether the first player is to move.
    pub first_to_move: bool,
}

impl Piles {
    /// A position with the first player to move.
    pub fn new(stones: [usize; 3]) -> Self {
        Self {
            stones,
            first_to_move: true,
        }
    }

    /// XOR of the pile sizes; the player to move wins exactly when it is not zero.
    pub fn nim_sum(&self) -> usize {
        self.stones.iter().fold(0, |acc, p| acc ^ p)
    }

    /// The position after `action = 3 (k − 1) + i`: take `k` stones from pile `i`.
    #[must_use]
    pub fn after(mut self, action: usize) -> Self {
        self.stones[action % 3] -= action / 3 + 1;
        self.first_to_move = !self.first_to_move;
        self
    }

    /// Whether the game is over. The player who just moved has won.
    pub fn is_over(&self) -> bool {
        self.stones == [0; 3]
    }
}

impl GenerativeModel for Nim {
    type State = Piles;

    fn actions(&self, s: &Piles) -> Vec<usize> {
        (0..3)
            .flat_map(|i| (0..s.stones[i]).map(move |k| 3 * k + i))
            .collect()
    }

    /// The last stone pays +1 if the first player takes it and −1 otherwise.
    fn sample<R: Rng + ?Sized>(&self, s: &Piles, action: usize, _rng: &mut R) -> Transition<Piles> {
        let next = s.after(action);
        let win = if s.first_to_move { 1.0 } else { -1.0 };
        Transition {
            next,
            reward: if next.is_over() { win } else { 0.0 },
            terminated: next.is_over(),
        }
    }

    fn maximizing(&self, s: &Piles) -> bool {
        s.first_to_move
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_mazes() {
        let one = scaled_dyna_maze(1);
        assert_eq!(shortest_path(&one), 14);
        let free = |g: &GridWorld| {
            (0..g.rows() * g.cols())
                .filter(|&s| g.cell(s) != Cell::Wall)
                .count()
        };
        assert_eq!(free(&one), 47);
        assert_eq!(free(&scaled_dyna_maze(3)), 47 * 9);
        assert!(shortest_path(&scaled_dyna_maze(3)) > 14 * 2);
    }

    #[test]
    fn log_spacing_covers_the_range() {
        let x = log_spaced(1000, 10);
        assert_eq!((x[0], x[x.len() - 1]), (1, 1000));
        assert!(x.windows(2).all(|w| w[0] < w[1]));
    }
}
