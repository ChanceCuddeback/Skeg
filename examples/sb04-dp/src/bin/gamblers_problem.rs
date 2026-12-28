//! The gambler's problem solved by value iteration (Sutton & Barto, 2nd ed.,
//! Example 4.3, Fig. 4.3, and Exercise 4.9).
//!
//! A gambler bets on coin flips until the capital reaches 100 or 0. The value of a
//! state is the probability of reaching 100 from there. The coin comes up heads with
//! probability 0.4 in the example, and 0.25 and 0.55 in the exercise.
//!
//! The first figure shows the value function after some sweeps (in place, from capital
//! 1 to 99, as in the book), the final policy, and all optimal stakes. The second
//! figure repeats this for the exercise.
//!
//! # Why the policy looks so spiky
//!
//! When the coin is unfair to the gambler, every flip costs something on average, so it
//! pays to finish in few flips. *Bold play* does that: stake everything, or as much as
//! is needed to reach 100. Its values satisfy the Bellman optimality equation, so it is
//! optimal, and its policy is a plain triangle. But it is not the only one. With a
//! capital of 51, for example, it is just as good to stake 1: a win leads to 52, a loss
//! back to 50 with the bold bet still ahead. The right panels show every optimal
//! stake.
//!
//! The spiky figure comes from always taking the *smallest* optimal stake. The large
//! bets then remain only where nothing smaller is optimal: all 50 at 50, and 25 at 25
//! and 75. Between them smaller copies of the triangle appear.
//!
//! # Why ties need a tolerance
//!
//! On paper the tied stakes have equal values; in floating point they differ in the last
//! digits. A plain argmax then follows the rounding errors and jumps between the tied
//! stakes without a pattern. Here all stakes within 1e-9 of the best count as tied. The
//! program prints how many stakes change when the plain argmax is used instead.
//!
//! It also prints how the policy depends on the threshold `theta` that stops value
//! iteration, the question of Exercise 4.9. The policy settles as soon as the
//! remaining error is smaller than the tolerance for ties; before that, some of the
//! tied stakes lag behind and look worse than they are.
//!
//! With `p = 0.55` the game favors the gambler, and it is best to play for as long as
//! possible: stake 1 everywhere, without real ties. The extra stakes that the right
//! panel shows close to 100 are an artifact of the tolerance: winning is nearly
//! certain there, and the stakes differ by less than 1e-9.
//!
//! Run: `cargo run --release -p sb04-dp --bin gamblers_problem`

use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::mdp::{FiniteMdp, Sweep, greedy_actions, value_iteration_history};
use skeg_lab_rl::mdps::Gambler;

const GOAL: usize = 100;
/// Stakes whose values differ by less than this count as equally good.
const TIE: f64 = 1e-9;

/// The smallest stake within `tie` of the best, for capital `1..GOAL`.
fn smallest_stakes(mdp: &FiniteMdp, values: &[f64], tie: f64) -> Vec<usize> {
    (1..GOAL)
        .map(|s| greedy_actions(mdp, values, 1.0, s, tie)[0])
        .collect()
}

fn count_differences(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// Solve the game, print what happened, and return the three panels.
fn study(p_heads: f64) -> [LinePlot; 3] {
    let game = Gambler {
        goal: GOAL,
        p_heads,
    };
    let mdp = game.to_mdp();
    let history = value_iteration_history(&mdp, 1.0, 1e-15, 100_000, Sweep::InPlace);
    let sweeps = history.len() - 1;
    let values = &history[sweeps];
    let stakes = smallest_stakes(&mdp, values, TIE);
    let bold: Vec<usize> = (1..GOAL).map(|s| game.bold_stake(s)).collect();
    let optimal: Vec<Vec<usize>> = (1..GOAL)
        .map(|s| greedy_actions(&mdp, values, 1.0, s, TIE))
        .collect();

    println!("p = {p_heads}: converged after {sweeps} sweeps");
    println!(
        "  V*(25) = {:.4}, V*(50) = {:.4}, V*(75) = {:.4}",
        values[25], values[50], values[75]
    );
    println!("  smallest optimal stake for capital 1 to 99:");
    for row in stakes.chunks(25) {
        let row: Vec<String> = row.iter().map(|a| format!("{a:>2}")).collect();
        println!("    {}", row.join(" "));
    }
    println!(
        "  states with more than one stake within {TIE:.0e} of the best: {}",
        optimal.iter().filter(|a| a.len() > 1).count()
    );
    println!(
        "  bold play optimal in every state: {}",
        optimal.iter().zip(&bold).all(|(o, b)| o.contains(b))
    );
    println!(
        "  the plain argmax picks another stake in {} states",
        count_differences(&smallest_stakes(&mdp, values, 0.0), &stakes)
    );
    println!("  stopping early (theta: sweeps, stakes that differ from the final policy):");
    for theta in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12] {
        let early = value_iteration_history(&mdp, 1.0, theta, 100_000, Sweep::InPlace);
        let last = &early[early.len() - 1];
        println!(
            "    {theta:.0e}: {:>4}, {:>2}",
            early.len() - 1,
            count_differences(&smallest_stakes(&mdp, last, TIE), &stakes)
        );
    }

    // Include the end points of the value curves; winning is worth 1.
    let capital: Vec<f64> = (0..=GOAL).map(|s| s as f64).collect();
    let mut value_plot = LinePlot::new()
        .title(format!("p = {p_heads}: value function"))
        .x_label("Capital")
        .y_label("Probability of winning")
        .y_range(0.0, 1.6);
    let shown = [1, 2, 3, 32].into_iter().filter(|&k| k < sweeps);
    for k in shown.chain([sweeps]) {
        let mut v = history[k].clone();
        v[GOAL] = 1.0;
        let label = if k == sweeps {
            format!("sweep {k} (final)")
        } else {
            format!("sweep {k}")
        };
        value_plot = value_plot.series(Series::line(&capital, &v).label(label));
    }

    let to_f64 = |x: &[usize]| -> Vec<f64> { x.iter().map(|&v| v as f64).collect() };
    let inner = &capital[1..GOAL];
    let policy_plot = LinePlot::new()
        .title("Smallest optimal stake")
        .x_label("Capital")
        .y_label("Stake")
        .y_range(0.0, 52.0)
        .series(Series::bars(inner, &to_f64(&stakes)).width(100));

    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (s, actions) in inner.iter().zip(&optimal) {
        for &a in actions {
            x.push(*s);
            y.push(a as f64);
        }
    }
    let ties_plot = LinePlot::new()
        .title("All optimal stakes (within 1e-9)")
        .x_label("Capital")
        .y_label("Stake")
        .y_range(0.0, 65.0)
        .series(
            Series::line(inner, &to_f64(&bold))
                .color(PALETTE[4])
                .width(12) // stays visible under the points
                .label("largest legal stake (bold play)"),
        )
        .series(
            Series::points(&x, &y)
                .color(PALETTE[0])
                .label("optimal stake"),
        );
    [value_plot, policy_plot, ties_plot]
}

fn save(name: &str, probabilities: &[f64]) -> anyhow::Result<()> {
    let mut figure = Figure::new(probabilities.len(), 3).panel_size(520, 400);
    for &p in probabilities {
        for panel in study(p) {
            figure = figure.panel(panel);
        }
    }
    let path = skeg_lab_examples::output_path("sb04", name);
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}

fn main() -> anyhow::Result<()> {
    save("gamblers_problem.png", &[0.4])?;
    save("gamblers_problem_exercise_4_9.png", &[0.25, 0.55])
}
