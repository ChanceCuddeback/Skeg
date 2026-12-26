//! Tic-tac-toe and the first temporal-difference learner (Sutton & Barto, §1.5).
//!
//! The learner keeps one number per position: its guess of how well the game will
//! end for it. It only stores positions *after its own move* (afterstates), because
//! two different moves that lead to the same position deserve the same value.
//! On its turn it looks one move ahead and picks the afterstate with the highest
//! value; now and then it plays a random move instead. After each greedy move it
//! pulls the value of its previous afterstate toward the value of the new one,
//!
//! ```text
//! V(previous) ← V(previous) + α [V(current) − V(previous)],
//! ```
//!
//! and when the game ends the last afterstate moves toward the actual result.
//! So the result spreads backward, one position per game at first. The learner
//! has no model of its opponent: the opponent's reply is part of the environment.
//!
//! Tic-tac-toe is small enough to solve exactly, so learning can be judged without
//! sampling. [`Minimax`] is a perfect player, and [`expected_result`] computes
//! the exact win, draw and loss probabilities of one [`Strategy`] against another.
//! A strategy that never loses to [`UniformRandom`] never loses to anybody,
//! because the random player makes every legal reply with positive probability.
//!
//! ```
//! use rand::{SeedableRng, rngs::StdRng};
//! use skeg_lab_rl::tictactoe::{Mark, Minimax, TdConfig, TdLearner, expected_result, self_play};
//!
//! let mut rng = StdRng::seed_from_u64(0);
//! let mut x = TdLearner::new(Mark::X, TdConfig::default());
//! let mut o = TdLearner::new(Mark::O, TdConfig::default());
//! self_play(&mut x, &mut o, 100, &mut rng);
//! let result = expected_result(&x.policy(0.0), &Minimax::new());
//! assert!(result.x_wins == 0.0); // nobody beats a perfect player
//! ```

use std::fmt;

use rand::{Rng, RngExt};

use crate::policy::{argmax_random_tie, epsilon_greedy_probs};
use crate::policy_gradient::sample_index;

/// Number of base-3 board codes, the size of a table indexed by [`Board::index`].
const CODES: usize = 19_683;

/// The eight winning lines, one bit per cell.
const LINES: [u16; 8] = [
    0b000_000_111,
    0b000_111_000,
    0b111_000_000,
    0b001_001_001,
    0b010_010_010,
    0b100_100_100,
    0b100_010_001,
    0b001_010_100,
];

const FULL: u16 = 0b111_111_111;

/// A player's mark. X moves first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mark {
    /// The first player.
    X,
    /// The second player.
    O,
}

impl Mark {
    /// The opponent's mark.
    #[must_use]
    pub fn other(self) -> Self {
        match self {
            Self::X => Self::O,
            Self::O => Self::X,
        }
    }
}

/// How a finished game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// This player has three in a row.
    Win(Mark),
    /// The board is full and nobody has three in a row.
    Draw,
}

/// A position: one bit set per player. Cells are `0..9`, row by row from the top left.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Board {
    x: u16,
    o: u16,
}

impl Board {
    /// The empty board, X to move.
    pub fn new() -> Self {
        Self::default()
    }

    fn bits(self, mark: Mark) -> u16 {
        match mark {
            Mark::X => self.x,
            Mark::O => self.o,
        }
    }

    /// Whose turn it is, from the number of marks (X starts).
    pub fn to_move(self) -> Mark {
        if self.x.count_ones() == self.o.count_ones() {
            Mark::X
        } else {
            Mark::O
        }
    }

    /// The mark in `cell`, if any.
    ///
    /// # Panics
    ///
    /// If `cell` is not below 9.
    pub fn get(self, cell: usize) -> Option<Mark> {
        assert!(cell < 9, "cell {cell} is off the board");
        [Mark::X, Mark::O]
            .into_iter()
            .find(|&m| self.bits(m) & (1 << cell) != 0)
    }

    /// The result if the game is over, `None` while it is still running.
    pub fn outcome(self) -> Option<Outcome> {
        // A line is won when none of its cells is missing from the player's bits.
        let won = |bits: u16| LINES.iter().any(|line| !bits & line == 0);
        if won(self.x) {
            Some(Outcome::Win(Mark::X))
        } else if won(self.o) {
            Some(Outcome::Win(Mark::O))
        } else if self.x | self.o == FULL {
            Some(Outcome::Draw)
        } else {
            None
        }
    }

    /// The empty cells in increasing order; none once the game is over.
    pub fn legal_moves(self) -> impl Iterator<Item = usize> + Clone {
        let taken = if self.outcome().is_some() {
            FULL
        } else {
            self.x | self.o
        };
        (0..9).filter(move |cell| taken & (1 << cell) == 0)
    }

    /// The position after the player to move marks `cell`.
    ///
    /// # Panics
    ///
    /// If the game is over or `cell` is not an empty cell.
    #[must_use]
    pub fn play(self, cell: usize) -> Self {
        assert!(
            self.legal_moves().any(|c| c == cell),
            "cell {cell} is not a legal move in\n{self}"
        );
        let mut next = self;
        match self.to_move() {
            Mark::X => next.x |= 1 << cell,
            Mark::O => next.o |= 1 << cell,
        }
        next
    }

    /// A distinct number below 3⁹ = 19 683: the cells read as base-3 digits.
    pub fn index(self) -> usize {
        (0..9).rev().fold(0, |code, cell| {
            let digit = usize::from(self.x >> cell & 1) + 2 * usize::from(self.o >> cell & 1);
            3 * code + digit
        })
    }
}

impl fmt::Display for Board {
    /// Three lines of `X`, `O` and `.`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for cell in 0..9 {
            let symbol = match self.get(cell) {
                Some(Mark::X) => 'X',
                Some(Mark::O) => 'O',
                None => '.',
            };
            write!(f, "{symbol}")?;
            if cell % 3 == 2 && cell < 8 {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

/// A fixed way of playing: a probability for every move.
pub trait Strategy {
    /// The probability of marking each cell. Illegal cells get 0, the rest sum to 1.
    /// Only called while the game is running.
    fn move_probs(&self, board: Board) -> [f64; 9];
}

/// Equal weight for every move that `keep` accepts.
fn uniform_over(board: Board, keep: impl Fn(usize) -> bool) -> [f64; 9] {
    let mut probs = [0.0; 9];
    let moves = board.legal_moves().filter(|&c| keep(c));
    let count = moves.clone().count() as f64;
    for cell in moves {
        probs[cell] = 1.0 / count;
    }
    probs
}

/// Picks any legal move with equal probability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UniformRandom;

impl Strategy for UniformRandom {
    fn move_probs(&self, board: Board) -> [f64; 9] {
        uniform_over(board, |_| true)
    }
}

/// The perfect player: every reachable position solved by backward induction.
///
/// It picks at random among the moves that keep the game-theoretic value, so it
/// never loses, but it does not try to set traps for a weak opponent.
#[derive(Clone, Debug)]
pub struct Minimax {
    /// By [`Board::index`]; `None` for positions that cannot occur.
    values: Vec<Option<i8>>,
}

impl Minimax {
    /// Solve the game.
    pub fn new() -> Self {
        let mut values = vec![None; CODES];
        Self::solve(Board::new(), &mut values);
        Self { values }
    }

    fn solve(board: Board, values: &mut [Option<i8>]) -> i8 {
        if let Some(v) = values[board.index()] {
            return v;
        }
        let value = match board.outcome() {
            Some(Outcome::Win(Mark::X)) => 1,
            Some(Outcome::Win(Mark::O)) => -1,
            Some(Outcome::Draw) => 0,
            None => {
                let replies = board
                    .legal_moves()
                    .map(|c| Self::solve(board.play(c), values));
                match board.to_move() {
                    Mark::X => replies.max(),
                    Mark::O => replies.min(),
                }
                .expect("a running game has a legal move")
            }
        };
        values[board.index()] = Some(value);
        value
    }

    /// The result under perfect play from both sides: `+1` if X wins, `−1` if O
    /// wins, `0` for a draw. `None` if the position cannot occur in a real game.
    pub fn value(&self, board: Board) -> Option<i8> {
        self.values[board.index()]
    }

    /// How many positions can occur, with the empty board and finished games.
    pub fn num_reachable(&self) -> usize {
        self.values.iter().flatten().count()
    }
}

impl Default for Minimax {
    fn default() -> Self {
        Self::new()
    }
}

impl Strategy for Minimax {
    fn move_probs(&self, board: Board) -> [f64; 9] {
        let target = self.value(board);
        uniform_over(board, |c| self.value(board.play(c)) == target)
    }
}

/// Exact probabilities of the three results.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResultProbs {
    /// Probability that X wins.
    pub x_wins: f64,
    /// Probability of a draw.
    pub draw: f64,
    /// Probability that O wins.
    pub o_wins: f64,
}

impl ResultProbs {
    /// Probability that `mark` wins.
    pub fn win(&self, mark: Mark) -> f64 {
        match mark {
            Mark::X => self.x_wins,
            Mark::O => self.o_wins,
        }
    }

    /// Probability that `mark` loses.
    pub fn loss(&self, mark: Mark) -> f64 {
        self.win(mark.other())
    }
}

/// The exact result of `x` playing first against `o`, by backward induction over
/// every position that the two can reach together.
///
/// A zero loss probability is exact, not rounded: every term of the sum is
/// non-negative, so it is zero only if no losing line exists.
pub fn expected_result(x: &impl Strategy, o: &impl Strategy) -> ResultProbs {
    fn visit(
        board: Board,
        x: &impl Strategy,
        o: &impl Strategy,
        seen: &mut [Option<ResultProbs>],
    ) -> ResultProbs {
        if let Some(known) = seen[board.index()] {
            return known;
        }
        let mut total = ResultProbs::default();
        match board.outcome() {
            Some(Outcome::Win(Mark::X)) => total.x_wins = 1.0,
            Some(Outcome::Win(Mark::O)) => total.o_wins = 1.0,
            Some(Outcome::Draw) => total.draw = 1.0,
            None => {
                let probs = match board.to_move() {
                    Mark::X => x.move_probs(board),
                    Mark::O => o.move_probs(board),
                };
                for cell in board.legal_moves().filter(|&c| probs[c] > 0.0) {
                    let next = visit(board.play(cell), x, o, seen);
                    total.x_wins += probs[cell] * next.x_wins;
                    total.draw += probs[cell] * next.draw;
                    total.o_wins += probs[cell] * next.o_wins;
                }
            }
        }
        seen[board.index()] = Some(total);
        total
    }
    visit(Board::new(), x, o, &mut vec![None; CODES])
}

/// Something that can sit at the board, and may learn while it plays.
///
/// Every [`Strategy`] is a player that samples its moves and learns nothing.
pub trait Player {
    /// Choose a cell. Only called on this player's turn in a running game.
    fn choose<R: Rng + ?Sized>(&mut self, board: Board, rng: &mut R) -> usize;

    /// The game is over with this final position.
    fn game_over(&mut self, _last: Board) {}
}

impl<S: Strategy> Player for S {
    fn choose<R: Rng + ?Sized>(&mut self, board: Board, rng: &mut R) -> usize {
        // Sample among the legal moves only, so that round-off in the
        // probabilities cannot select an occupied cell.
        let probs = self.move_probs(board);
        let (mut cells, mut weights, mut n) = ([0; 9], [0.0; 9], 0);
        for cell in board.legal_moves().filter(|&c| probs[c] > 0.0) {
            (cells[n], weights[n]) = (cell, probs[cell]);
            n += 1;
        }
        cells[sample_index(&weights[..n], rng)]
    }
}

/// Play one game and tell both players how it ended.
///
/// # Panics
///
/// If a player makes an illegal move.
pub fn play_game<R: Rng + ?Sized>(
    x: &mut impl Player,
    o: &mut impl Player,
    rng: &mut R,
) -> Outcome {
    let mut board = Board::new();
    let outcome = loop {
        if let Some(outcome) = board.outcome() {
            break outcome;
        }
        let cell = match board.to_move() {
            Mark::X => x.choose(board, rng),
            Mark::O => o.choose(board, rng),
        };
        board = board.play(cell);
    };
    x.game_over(board);
    o.game_over(board);
    outcome
}

/// Settings of a [`TdLearner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TdConfig {
    /// Step size `α`.
    pub alpha: f64,
    /// Probability of a uniformly random move.
    pub epsilon: f64,
    /// Value of a drawn game, between 0 (a loss) and 1 (a win).
    ///
    /// The book starts with 0: a draw is as bad as a loss, so the values are
    /// winning probabilities. That suits an opponent who makes mistakes. In a
    /// position it can no longer win, the learner then sees no reason to avoid a
    /// loss. The default 0.5 makes it prefer a draw.
    pub draw_value: f64,
    /// Initial value of every position that is not final.
    pub initial_value: f64,
    /// Also learn from exploratory moves (Exercise 1.4).
    ///
    /// Without it (the default, as in §1.5) the values describe the greedy
    /// policy. With it they describe what really happens, random moves included.
    pub learn_from_exploration: bool,
}

impl Default for TdConfig {
    fn default() -> Self {
        Self {
            alpha: 0.1,
            epsilon: 0.1,
            draw_value: 0.5,
            initial_value: 0.5,
            learn_from_exploration: false,
        }
    }
}

/// The learner of §1.5: a table of afterstate values, one-step lookahead, TD updates.
///
/// A random move counts as exploratory only when it is worth less than the best
/// one. If it happens to be a greedy move, the learner learns from it as usual.
#[derive(Clone, Debug)]
pub struct TdLearner {
    mark: Mark,
    config: TdConfig,
    values: Vec<f64>,
    /// The position after this player's latest move in the current game.
    previous: Option<Board>,
}

impl TdLearner {
    /// A learner that plays `mark` and knows nothing but the rules.
    ///
    /// # Panics
    ///
    /// If `epsilon` is not a probability.
    pub fn new(mark: Mark, config: TdConfig) -> Self {
        assert!(
            (0.0..=1.0).contains(&config.epsilon),
            "epsilon must be a probability"
        );
        Self {
            mark,
            config,
            values: vec![config.initial_value; CODES],
            previous: None,
        }
    }

    /// The mark this learner plays.
    pub fn mark(&self) -> Mark {
        self.mark
    }

    /// The settings. Change them between games to anneal `α` or `ε`.
    pub fn config_mut(&mut self) -> &mut TdConfig {
        &mut self.config
    }

    /// Value of a position after this player's move. Final positions have the
    /// value of their result: 1 for a win, 0 for a loss, `draw_value` for a draw.
    pub fn value(&self, afterstate: Board) -> f64 {
        match afterstate.outcome() {
            Some(Outcome::Win(winner)) => f64::from(u8::from(winner == self.mark)),
            Some(Outcome::Draw) => self.config.draw_value,
            None => self.values[afterstate.index()],
        }
    }

    /// The learned way of playing: greedy with probability `1 − epsilon`,
    /// otherwise uniformly random. Equally good moves share the greedy part.
    pub fn policy(&self, epsilon: f64) -> LearnedPolicy<'_> {
        LearnedPolicy {
            learner: self,
            epsilon,
        }
    }

    /// The legal moves and the values of the positions they lead to.
    fn lookahead(&self, board: Board) -> (Vec<usize>, Vec<f64>) {
        board
            .legal_moves()
            .map(|c| (c, self.value(board.play(c))))
            .unzip()
    }

    /// Move the value of the previous afterstate toward that of `current`.
    fn update_toward(&mut self, current: Board) {
        if let Some(previous) = self.previous {
            let target = self.value(current);
            let v = &mut self.values[previous.index()];
            *v += self.config.alpha * (target - *v);
        }
    }
}

impl Player for TdLearner {
    fn choose<R: Rng + ?Sized>(&mut self, board: Board, rng: &mut R) -> usize {
        debug_assert_eq!(board.to_move(), self.mark, "not this player's turn");
        if board.bits(self.mark) == 0 {
            // First move: forget a game that was abandoned halfway.
            self.previous = None;
        }
        let (cells, values) = self.lookahead(board);
        let greedy = argmax_random_tie(&values, rng);
        let pick = if rng.random_bool(self.config.epsilon) {
            rng.random_range(0..cells.len())
        } else {
            greedy
        };
        let next = board.play(cells[pick]);
        let exploratory = values[pick] < values[greedy];
        if !exploratory || self.config.learn_from_exploration {
            self.update_toward(next);
        }
        self.previous = Some(next);
        cells[pick]
    }

    fn game_over(&mut self, last: Board) {
        // If this player made the last move there is nothing left to learn:
        // `previous` is the final position itself, whose value is fixed.
        if self.previous != Some(last) {
            self.update_toward(last);
        }
        self.previous = None;
    }
}

/// The policy of a [`TdLearner`] with learning switched off. See [`TdLearner::policy`].
#[derive(Clone, Copy, Debug)]
pub struct LearnedPolicy<'a> {
    learner: &'a TdLearner,
    epsilon: f64,
}

impl Strategy for LearnedPolicy<'_> {
    fn move_probs(&self, board: Board) -> [f64; 9] {
        let (cells, values) = self.learner.lookahead(board);
        let mut probs = [0.0; 9];
        for (cell, p) in cells
            .into_iter()
            .zip(epsilon_greedy_probs(&values, self.epsilon))
        {
            probs[cell] = p;
        }
        probs
    }
}

/// Let two players meet `games` times; learners learn as they go.
///
/// With two [`TdLearner`]s this is self-play. Each side gets better opposition as
/// the other improves. Both must explore: a reply that the opponent never tries is
/// a reply this side never learns to answer.
pub fn self_play<R: Rng + ?Sized>(
    x: &mut impl Player,
    o: &mut impl Player,
    games: usize,
    rng: &mut R,
) {
    for _ in 0..games {
        play_game(x, o, rng);
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    fn board(moves: &[usize]) -> Board {
        moves.iter().fold(Board::new(), |b, &c| b.play(c))
    }

    #[test]
    fn perfect_play_is_a_draw_and_the_state_count_is_right() {
        let minimax = Minimax::new();
        assert_eq!(minimax.value(Board::new()), Some(0));
        assert_eq!(minimax.num_reachable(), 5478);
        let result = expected_result(&minimax, &minimax);
        assert!((result.draw - 1.0).abs() < 1e-12, "{result:?}");
    }

    #[test]
    fn detects_results_and_stops_the_game() {
        let diagonal = board(&[0, 1, 4, 2, 8]);
        assert_eq!(diagonal.outcome(), Some(Outcome::Win(Mark::X)));
        assert_eq!(diagonal.legal_moves().count(), 0);
        let drawn = board(&[0, 1, 2, 4, 3, 5, 7, 6, 8]);
        assert_eq!(drawn.outcome(), Some(Outcome::Draw));
        assert_eq!(drawn.to_string(), "XOX\nXOO\nOXX");
        assert_eq!(board(&[4, 0]).to_move(), Mark::X);
    }

    #[test]
    #[should_panic(expected = "not a legal move")]
    fn rejects_an_occupied_cell() {
        board(&[4, 4]);
    }

    #[test]
    fn random_play_has_the_known_result_probabilities() {
        // Count finished games weighted by 1/(9·8·…): of the 9! orders of filling
        // the board, 212 256 are X wins, 104 544 O wins and 46 080 draws.
        let r = expected_result(&UniformRandom, &UniformRandom);
        let orders = 362_880.0;
        assert!((r.x_wins - 212_256.0 / orders).abs() < 1e-12, "{r:?}");
        assert!((r.o_wins - 104_544.0 / orders).abs() < 1e-12, "{r:?}");
        assert!((r.draw - 46_080.0 / orders).abs() < 1e-12, "{r:?}");
    }

    #[test]
    fn sampled_games_agree_with_the_exact_probabilities() {
        let mut rng = StdRng::seed_from_u64(1);
        let games = 20_000;
        let wins = (0..games)
            .filter(|_| {
                play_game(&mut UniformRandom, &mut UniformRandom, &mut rng) == Outcome::Win(Mark::X)
            })
            .count();
        let exact = expected_result(&UniformRandom, &UniformRandom).x_wins;
        // Four standard errors.
        assert!((wins as f64 / f64::from(games) - exact).abs() < 0.014);
    }

    /// Feed a learner two of its own moves, the second one worse than the best,
    /// and return the value of its first afterstate.
    fn value_after_exploring(learn_from_exploration: bool) -> f64 {
        let config = TdConfig {
            epsilon: 1.0,
            alpha: 0.5,
            learn_from_exploration,
            ..TdConfig::default()
        };
        let mut learner = TdLearner::new(Mark::X, config);
        // X 0, O 8, X to move: every move but cell 4 is known to be worth 0.2.
        let first = board(&[0]);
        let position = first.play(8);
        for c in position.legal_moves().filter(|&c| c != 4) {
            learner.values[position.play(c).index()] = 0.2;
        }
        let mut rng = StdRng::seed_from_u64(0);
        loop {
            learner.values[first.index()] = 0.5;
            learner.previous = Some(first);
            if learner.choose(position, &mut rng) != 4 {
                return learner.value(first);
            }
        }
    }

    #[test]
    fn exploratory_moves_teach_only_when_asked_to() {
        assert!((value_after_exploring(false) - 0.5).abs() < 1e-12);
        assert!((value_after_exploring(true) - 0.35).abs() < 1e-12);
    }

    #[test]
    fn a_loss_is_charged_to_the_last_afterstate() {
        let config = TdConfig {
            alpha: 0.5,
            ..TdConfig::default()
        };
        let mut learner = TdLearner::new(Mark::X, config);
        // O completes the top row right after X's move to 8.
        let before = board(&[3, 0, 4, 1, 8]);
        learner.previous = Some(before);
        learner.game_over(before.play(2));
        assert!((learner.value(before) - 0.25).abs() < 1e-12);
        assert_eq!(learner.previous, None);
    }

    #[test]
    fn self_play_learns_to_never_lose() {
        // Zero loss probability against the uniform player means that no sequence
        // of replies beats the learned policy, whichever greedy tie it breaks.
        //
        // Two things can leave a hole. With little exploration some positions are
        // seen only a handful of times, hence ε = 0.3. And with a constant step
        // size the values never stop jittering, so a rare position may be wrong
        // at the moment training stops (this seed is such a case without the last
        // phase), hence the small step size at the end.
        let mut rng = StdRng::seed_from_u64(2);
        let config = TdConfig {
            epsilon: 0.3,
            ..TdConfig::default()
        };
        let mut x = TdLearner::new(Mark::X, config);
        let mut o = TdLearner::new(Mark::O, config);
        let before = expected_result(&x.policy(0.0), &UniformRandom);
        assert!(before.o_wins > 0.1, "untrained play should lose sometimes");
        self_play(&mut x, &mut o, 100_000, &mut rng);
        x.config_mut().alpha = 0.02;
        o.config_mut().alpha = 0.02;
        self_play(&mut x, &mut o, 50_000, &mut rng);
        let as_x = expected_result(&x.policy(0.0), &UniformRandom);
        let as_o = expected_result(&UniformRandom, &o.policy(0.0));
        assert!(as_x.o_wins == 0.0, "X can lose, {as_x:?}");
        assert!(as_o.x_wins == 0.0, "O can lose, {as_o:?}");
    }
}
