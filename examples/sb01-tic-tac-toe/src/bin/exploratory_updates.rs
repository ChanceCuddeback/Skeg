//! Learning from exploratory moves in tic-tac-toe (Sutton & Barto, Exercise 1.4).
//!
//! The learner of §1.5 skips the update after a random move. What changes if it
//! learns from every move? Both versions play X against the random player, with a
//! small constant ε, and a draw counts as a loss so that a value is a probability
//! of winning. For the empty board that is the value of the best first move.
//!
//! What to look at: the two versions learn two different probabilities.
//!
//! * Without the exploratory updates the values describe the **greedy** policy,
//!   i.e. how often the learner would win if it stopped exploring.
//! * With them they describe the **ε-greedy** policy, i.e. how often it wins
//!   while it keeps exploring, slips included.
//!
//! The dashed lines are those winning probabilities, computed exactly from the
//! game tree for each learned policy. On the right the learned value comes up
//! from below and is still about 0.01 short after 40 000 games: positions behind
//! a random move are visited rarely, and their values start at 0.5.
//!
//! If the learner goes on exploring, the second set of values is the honest one,
//! and in general the better one to act on, since it steers away from positions
//! where a random slip is costly. In this small game it makes no visible
//! difference: both learners win equally often while exploring.
//!
//! Run: `cargo run --release -p sb01-tic-tac-toe --bin exploratory_updates`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::tictactoe::{
    Board, Mark, TdConfig, TdLearner, UniformRandom, expected_result, self_play,
};

const RUNS: u64 = 40;
const EPSILON: f64 = 0.2;
const CHECKPOINTS: usize = 40;
const GAMES_PER_CHECKPOINT: usize = 1000;

/// Mean over the runs of the value of the best first move, and of the exact
/// winning probability of the greedy and of the ε-greedy policy.
fn train(learn_from_exploration: bool) -> [Vec<f64>; 3] {
    let config = TdConfig {
        alpha: 0.05,
        epsilon: EPSILON,
        draw_value: 0.0,
        learn_from_exploration,
        ..TdConfig::default()
    };
    let mut curves = [(); 3].map(|()| vec![0.0; CHECKPOINTS]);
    for run in 0..RUNS {
        let mut rng = StdRng::seed_from_u64(run);
        let mut x = TdLearner::new(Mark::X, config);
        for k in 0..CHECKPOINTS {
            self_play(&mut x, &mut UniformRandom, GAMES_PER_CHECKPOINT, &mut rng);
            let best_first = Board::new()
                .legal_moves()
                .map(|c| x.value(Board::new().play(c)))
                .fold(f64::NEG_INFINITY, f64::max);
            let wins = |epsilon| expected_result(&x.policy(epsilon), &UniformRandom).x_wins;
            for (curve, y) in curves
                .iter_mut()
                .zip([best_first, wins(0.0), wins(EPSILON)])
            {
                curve[k] += y / RUNS as f64;
            }
        }
    }
    curves
}

fn main() -> anyhow::Result<()> {
    let games: Vec<f64> = (1..=CHECKPOINTS)
        .map(|k| (k * GAMES_PER_CHECKPOINT) as f64)
        .collect();
    println!(
        "X against the random player, ε = {EPSILON}, mean of {RUNS} runs, last 10 checkpoints:"
    );
    println!("learns from       | value of best | exact P(win) of the learned policy");
    println!("                  | first move    | greedy    ε-greedy");
    let mut figure = Figure::new(1, 2).panel_size(620, 440);
    for (learn, name) in [(false, "greedy moves only"), (true, "every move")] {
        let curves = train(learn);
        let tail = |c: &[f64]| c[CHECKPOINTS - 10..].iter().sum::<f64>() / 10.0;
        println!(
            "{name:<17} | {:.4}        | {:.4}    {:.4}",
            tail(&curves[0]),
            tail(&curves[1]),
            tail(&curves[2])
        );
        figure = figure.panel(
            LinePlot::new()
                .title(format!("Learning from {name}"))
                .x_label("Games")
                .y_label("Probability that X wins")
                .y_range(0.75, 1.06)
                .series(
                    Series::line(&games, &curves[0]).label("learned value of the best first move"),
                )
                .series(
                    Series::line(&games, &curves[1])
                        .label("exact, playing greedily")
                        .color(PALETTE[2])
                        .dashed(),
                )
                .series(
                    Series::line(&games, &curves[2])
                        .label("exact, still exploring")
                        .color(PALETTE[1])
                        .dashed(),
                ),
        );
    }
    let path = skeg_lab_examples::output_path("sb01", "exploratory_updates.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
