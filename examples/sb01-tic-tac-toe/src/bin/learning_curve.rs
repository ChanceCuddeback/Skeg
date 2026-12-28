//! Tic-tac-toe learned by self-play (Sutton & Barto, §1.5).
//!
//! Two temporal-difference learners, one per mark, play each other and learn
//! from every game. After a number of games the learning is frozen and each
//! greedy policy is scored against a random and against a perfect opponent. The
//! scores are exact probabilities from the game tree, not samples, so all
//! remaining roughness comes from the learning itself.
//!
//! What to look at:
//!
//! * **Against the random player** wins rise and losses vanish.
//! * **Against the perfect player** nobody can win. The best result is a draw.
//! * **Runs nobody can beat** (right): the fraction of runs whose greedy policy
//!   does not lose to *any* sequence of replies. The book's opening setup gives a
//!   draw the value of a loss (dashed). For X that is enough, and even faster: X
//!   has the first move, and playing to win also keeps it safe. O often has
//!   nothing left to win, then sees no difference between a draw and a loss, and
//!   stays beatable in every run. With a draw worth ½ (solid) O learns to hold on.
//! * O does not reach 100% and stay there. The holes are positions behind several
//!   bad moves in a row, which training with ε = 0.1 visits a handful of times in
//!   200 000 games. They cost almost nothing on average.
//!
//! The book describes the learner but prints no learning curve to compare with.
//!
//! Run: `cargo run --release -p sb01-tic-tac-toe --bin learning_curve`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::tictactoe::{
    Board, Mark, Minimax, ResultProbs, Strategy, TdConfig, TdLearner, UniformRandom,
    expected_result, self_play,
};

const RUNS: u64 = 20;
/// Numbers of training games at which the policies are scored.
const CHECKPOINTS: [usize; 11] = [
    100, 200, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000, 200_000,
];

/// Win, draw and loss probability from the learner's side.
type Score = [f64; 3];

/// Mean scores of one learner at every checkpoint.
#[derive(Default)]
struct Curves {
    random: Vec<Score>,
    perfect: Vec<Score>,
    unbeatable: Vec<f64>,
}

fn result(policy: &impl Strategy, mark: Mark, opponent: &impl Strategy) -> ResultProbs {
    match mark {
        Mark::X => expected_result(policy, opponent),
        Mark::O => expected_result(opponent, policy),
    }
}

/// Train `RUNS` pairs of learners and average the scores of the X and O player.
fn train(config: TdConfig, minimax: &Minimax) -> [Curves; 2] {
    let n = CHECKPOINTS.len();
    let mut curves = [Mark::X, Mark::O].map(|_| Curves {
        random: vec![[0.0; 3]; n],
        perfect: vec![[0.0; 3]; n],
        unbeatable: vec![0.0; n],
    });
    for run in 0..RUNS {
        let mut rng = StdRng::seed_from_u64(run);
        let mut x = TdLearner::new(Mark::X, config);
        let mut o = TdLearner::new(Mark::O, config);
        let mut played = 0;
        for (i, &games) in CHECKPOINTS.iter().enumerate() {
            self_play(&mut x, &mut o, games - played, &mut rng);
            played = games;
            for (learner, c) in [&x, &o].into_iter().zip(&mut curves) {
                let (mark, policy) = (learner.mark(), learner.policy(0.0));
                let random = result(&policy, mark, &UniformRandom);
                let perfect = result(&policy, mark, minimax);
                for (r, total) in [(random, &mut c.random[i]), (perfect, &mut c.perfect[i])] {
                    for (t, p) in total.iter_mut().zip([r.win(mark), r.draw, r.loss(mark)]) {
                        *t += p / RUNS as f64;
                    }
                }
                if random.loss(mark) <= 0.0 {
                    c.unbeatable[i] += 1.0 / RUNS as f64;
                }
            }
        }
    }
    curves
}

fn score_panel(title: String, games: &[f64], scores: &[Score]) -> LinePlot {
    let mut plot = LinePlot::new()
        .title(title)
        .x_label("Self-play games")
        .y_label("Probability")
        .log_x(true)
        .y_range(0.0, 1.3);
    for (k, name) in ["win", "draw", "loss"].into_iter().enumerate() {
        let ys: Vec<f64> = scores.iter().map(|s| s[k]).collect();
        plot = plot.series(Series::line(games, &ys).label(name));
    }
    plot
}

fn main() -> anyhow::Result<()> {
    let minimax = Minimax::new();
    println!(
        "{} reachable positions; perfect play gives {}",
        minimax.num_reachable(),
        match minimax.value(Board::new()) {
            Some(0) => "a draw",
            _ => "a win for one side",
        }
    );
    for mark in [Mark::X, Mark::O] {
        let r = result(&minimax, mark, &UniformRandom);
        println!(
            "Perfect player as {mark:?} against random: win {:.3}, draw {:.3}, loss {:.3}",
            r.win(mark),
            r.draw,
            r.loss(mark)
        );
    }

    let config = TdConfig::default();
    let ours = train(config, &minimax);
    let as_book = train(
        TdConfig {
            draw_value: 0.0,
            ..config
        },
        &minimax,
    );

    println!(
        "\nGreedy policy after self-play (mean of {RUNS} runs, α = {}, ε = {}):",
        config.alpha, config.epsilon
    );
    println!(
        "draw     games  as  | vs random: win  draw  loss | vs perfect: draw  loss | unbeatable"
    );
    for (value, curves) in [(0.5, &ours), (0.0, &as_book)] {
        for (mark, c) in [Mark::X, Mark::O].into_iter().zip(curves) {
            for (i, games) in CHECKPOINTS.into_iter().enumerate() {
                if [100, 1000, 10_000, 50_000, 200_000].contains(&games) {
                    let (r, p) = (c.random[i], c.perfect[i]);
                    println!(
                        "{value:<5} {games:>8}   {mark:?}  |      {:.4} {:.4} {:.4} |      {:.4} {:.4} | {:.2}",
                        r[0], r[1], r[2], p[1], p[2], c.unbeatable[i]
                    );
                }
            }
        }
    }

    let games: Vec<f64> = CHECKPOINTS.iter().map(|&g| g as f64).collect();
    let mut figure = Figure::new(2, 3).panel_size(520, 400);
    for (k, mark) in [Mark::X, Mark::O].into_iter().enumerate() {
        let (c, book) = (&ours[k], &as_book[k]);
        figure = figure
            .panel(score_panel(
                format!("Learner is {mark:?}, opponent random"),
                &games,
                &c.random,
            ))
            .panel(score_panel(
                format!("Learner is {mark:?}, opponent perfect"),
                &games,
                &c.perfect,
            ))
            .panel(
                LinePlot::new()
                    .title(format!("Learner is {mark:?}: runs nobody can beat"))
                    .x_label("Self-play games")
                    .y_label("Fraction of runs")
                    .log_x(true)
                    .y_range(0.0, 1.3)
                    .series(Series::line(&games, &c.unbeatable).label("draw is worth ½"))
                    .series(
                        Series::line(&games, &book.unbeatable)
                            .label("draw is worth 0")
                            .dashed(),
                    ),
            );
    }
    let path = skeg_lab_examples::output_path("sb01", "learning_curve.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
