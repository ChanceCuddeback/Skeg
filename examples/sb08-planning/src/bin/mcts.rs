//! Decision-time planning on Nim (§8.10 and §8.11): how many simulations does a good
//! move take?
//!
//! Nim is solved, so every move can be marked right or wrong (see
//! [`Nim`]). Left: from random winnable positions, the share of moves
//! that keep the win.
//!
//! * **Rollouts** spread the simulations evenly over the moves and play on at random. More
//!   simulations measure the random player better, but against a random player a wrong
//!   move can really be the best one, so the curve levels off below 100 %.
//! * **MCTS** uses the same random games, but remembers the replies that worked. As the
//!   tree grows, both sides in it play better, and its moves keep improving.
//!
//! Right: whole games from piles of 2, 3 and 4, a win for the first player, against an
//! opponent who never misses a chance. One wrong move loses, so the
//! curve rises late and steeply. Keeping the tree between moves makes no visible
//! difference here: the opening is the hard decision, and it has no earlier tree to use.
//!
//! This is not a figure from the book, which has no numerical example for MCTS.
//!
//! Run: `cargo run --release -p sb08-planning --bin mcts`

use rand::{RngExt, SeedableRng, rngs::StdRng};
use sb08_planning::{Nim, Piles};
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::mcts::{GenerativeModel, Mcts, MctsConfig};
use skeg_lab_rl::planning::{RolloutConfig, rollout_action};

const POSITIONS: usize = 200;
/// Largest pile in a random position.
const MAX_PILE: usize = 5;
const GAMES: usize = 200;
const OPENING: [usize; 3] = [2, 3, 4];
const SIMULATIONS: [usize; 9] = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10_000];

fn random_move(s: &Piles, rng: &mut StdRng) -> usize {
    let actions = Nim.actions(s);
    actions[rng.random_range(0..actions.len())]
}

/// A winning move if there is one, otherwise a random move.
fn perfect_move(s: &Piles, rng: &mut StdRng) -> usize {
    Nim.actions(s)
        .into_iter()
        .find(|&a| s.after(a).nim_sum() == 0)
        .unwrap_or_else(|| random_move(s, rng))
}

fn rollout_move(s: &Piles, simulations: usize, rng: &mut StdRng) -> usize {
    let config = RolloutConfig {
        rollouts: (simulations / Nim.actions(s).len()).max(1),
        ..RolloutConfig::default()
    };
    rollout_action(&Nim, s, random_move, &config, rng)
}

fn mcts_move(s: &Piles, simulations: usize, rng: &mut StdRng) -> usize {
    let mut tree = Mcts::new(Nim, *s, MctsConfig::default());
    tree.search(simulations, rng);
    tree.best_action().expect("at least one simulation")
}

/// Share of `positions` in which `choose` finds a winning move.
fn winning_moves(positions: &[Piles], mut choose: impl FnMut(&Piles) -> usize) -> f64 {
    let good = positions
        .iter()
        .filter(|s| s.after(choose(s)).nim_sum() == 0)
        .count();
    good as f64 / positions.len() as f64
}

/// Does MCTS, moving first from `OPENING`, beat the perfect player?
fn wins_game(simulations: usize, keep_tree: bool, rng: &mut StdRng) -> bool {
    let mut s = Piles::new(OPENING);
    let mut tree = Mcts::new(Nim, s, MctsConfig::default());
    loop {
        tree.search(simulations, rng);
        let ours = tree.best_action().expect("at least one simulation");
        let reply_to = s.after(ours);
        if reply_to.is_over() {
            return true;
        }
        let theirs = perfect_move(&reply_to, rng);
        s = reply_to.after(theirs);
        if s.is_over() {
            return false;
        }
        if keep_tree {
            tree.advance(ours, &reply_to);
            tree.advance(theirs, &s);
        } else {
            tree = Mcts::new(Nim, s, MctsConfig::default());
        }
    }
}

fn main() -> anyhow::Result<()> {
    let mut rng = StdRng::seed_from_u64(0);
    // Won for the player to move.
    let positions: Vec<Piles> =
        std::iter::repeat_with(|| Piles::new([(); 3].map(|()| rng.random_range(0..=MAX_PILE))))
            .filter(|s| s.nim_sum() != 0)
            .take(POSITIONS)
            .collect();
    let chance = positions
        .iter()
        .map(|s| {
            let actions = Nim.actions(s);
            let good = actions.iter().filter(|&&a| s.after(a).nim_sum() == 0);
            good.count() as f64 / actions.len() as f64
        })
        .sum::<f64>()
        / POSITIONS as f64;

    println!(
        "{POSITIONS} winnable positions; a random move is right in {:.0} %",
        100.0 * chance
    );
    println!("{GAMES} games per entry from {OPENING:?} against a perfect player");
    println!("              winning moves found       games won by MCTS");
    println!("simulations     rollouts    MCTS       new tree   kept tree");
    let mut curves = [(); 4].map(|()| Vec::new());
    for n in SIMULATIONS {
        let moves_rollout = winning_moves(&positions, |s| rollout_move(s, n, &mut rng));
        let moves_mcts = winning_moves(&positions, |s| mcts_move(s, n, &mut rng));
        let [fresh, kept] = [false, true].map(|keep| {
            let won = (0..GAMES).filter(|_| wins_game(n, keep, &mut rng)).count();
            won as f64 / GAMES as f64
        });
        let row = [moves_rollout, moves_mcts, fresh, kept].map(|x| 100.0 * x);
        println!(
            "{n:>11} {:>10.1} % {:>6.1} % {:>10.0} % {:>9.0} %",
            row[0], row[1], row[2], row[3]
        );
        for (curve, x) in curves.iter_mut().zip(row) {
            curve.push(x);
        }
    }

    let x = SIMULATIONS.map(|n| n as f64);
    let axes = |title: &str, y: &str| {
        LinePlot::new()
            .title(title)
            .x_label("Simulations per move")
            .y_label(y)
            .log_x(true)
            .x_range(15.0, 15_000.0)
            .y_range(0.0, 135.0)
    };
    let level = [100.0 * chance; 2];
    let ends = [x[0], x[x.len() - 1]];
    let moves = axes("Random winnable positions", "Winning moves found (%)")
        .series(Series::line(&x, &curves[1]).label("MCTS (UCT)"))
        .series(Series::line(&x, &curves[0]).label("rollouts of a random player"))
        .series(Series::line(&ends, &level).label("random move").dashed());
    let games = axes("Games against a perfect player", "Games won by MCTS (%)")
        .series(Series::line(&x, &curves[3]).label("tree kept between moves"))
        .series(Series::line(&x, &curves[2]).label("new tree for each move"));
    let path = output_path("sb08", "mcts.png");
    Figure::new(1, 2)
        .panel_size(600, 440)
        .panel(moves)
        .panel(games)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
