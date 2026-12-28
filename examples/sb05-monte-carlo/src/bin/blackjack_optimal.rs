//! Solving blackjack by Monte Carlo with exploring starts (S&B Example 5.3,
//! Fig. 5.2).
//!
//! Every game starts in a random state with a random first action and then follows the
//! current policy, which is made greedy after each game. The first policy sticks only
//! on 20 and 21. The left panels show the learned policy (dots) with the exact optimal
//! boundary (line), the right panels the learned values.
//!
//! What to look at:
//!
//! * The exact optimum hits a soft 18 against an ace. The book mentions a notch
//!   at the left end of the usable-ace policy that Thorp's basic strategy lacks. The
//!   notch is real for this game: hitting is worth −0.338 and sticking −0.377.
//! * The learned policy is **not** fully converged, even after 5 million games. It
//!   still hits a 12 against a 4, which is wrong by only 0.002. Telling the
//!   two apart by averages of ±1 returns takes about a million games *per state*.
//!   The program lists what is wrong after 50 000, 500 000 and 5 million games.
//! * The values lag behind too: every average still contains the returns of the early,
//!   poor policies.
//!
//! Run: `cargo run --release -p sb05-monte-carlo --bin blackjack_optimal`

use rand::{SeedableRng, rngs::StdRng};
use sb05_monte_carlo::{differences, value_surface};
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::blackjack::{Blackjack, DECISION_STATES, HIT, Hand, STICK, stick_on_20_policy};
use skeg_lab_rl::monte_carlo::{McControlConfig, monte_carlo_es};
use skeg_lab_rl::{policy_evaluation, value_iteration};

const GAMES: [usize; 3] = [50_000, 500_000, 5_000_000];

/// The learned policy as dots and the exact boundary as a line, over dealer card and
/// player sum.
fn policy_panel(title: &str, learned: &[usize], exact: &[usize], usable_ace: bool) -> LinePlot {
    let hands = || Hand::all().filter(move |h| h.usable_ace == usable_ace);
    let dots = |action: usize| {
        let (x, y): (Vec<f64>, Vec<f64>) = hands()
            .filter(|h| learned[h.index()] == action)
            .map(|h| (h.dealer as f64, h.sum as f64))
            .unzip();
        Series::points(&x, &y).width(7)
    };
    // Per dealer card, the boundary lies half a point below the lowest sticking sum.
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for dealer in 1..=10 {
        let lowest = hands()
            .filter(|h| h.dealer == dealer && exact[h.index()] == STICK)
            .map(|h| h.sum)
            .min()
            .unwrap_or(22);
        x.extend([dealer as f64 - 0.5, dealer as f64 + 0.5]);
        y.extend([lowest as f64 - 0.5; 2]);
    }
    LinePlot::new()
        .title(title)
        .x_label("dealer shows (1 = ace)")
        .y_label("player sum")
        .x_range(0.4, 10.6)
        .y_range(11.0, 25.5)
        .series(dots(STICK).label("learned: stick").color(PALETTE[0]))
        .series(dots(HIT).label("learned: hit").color(PALETTE[1]))
        .series(
            Series::line(&x, &y)
                .label("exact boundary")
                .width(3)
                .color(PALETTE[2]),
        )
}

fn main() -> anyhow::Result<()> {
    let mut env = Blackjack::new();
    let mdp = env.to_mdp();
    let best = value_iteration(&mdp, 1.0, 1e-14, 1000);
    let start = env.start_distribution();
    let per_game = |v: &[f64]| start.iter().zip(v).map(|(p, v)| p * v).sum::<f64>();
    println!(
        "Exact value of a game: optimal play {:.5}, sticking only on 20 and 21 {:.5}",
        per_game(&best.values),
        per_game(&policy_evaluation(
            &mdp,
            &stick_on_20_policy(),
            1.0,
            1e-14,
            1000
        )),
    );

    let mut last = None;
    for games in GAMES {
        let cfg = McControlConfig {
            episodes: games,
            ..McControlConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(0);
        let run = monte_carlo_es(&mut env, &stick_on_20_policy(), &cfg, &mut rng);
        let true_value = policy_evaluation(&mdp, &run.policy, 1.0, 1e-14, 1000);
        let wrong: Vec<Hand> = Hand::all()
            .filter(|h| run.policy[h.index()] != best.policy[h.index()])
            .collect();
        let learned: Vec<f64> = run.training.q.state_values();
        let (rms, max) = differences(&learned, &best.values, 0..DECISION_STATES);
        println!(
            "After {games} games: {} of 200 actions differ from the optimum, the policy gives \
             away {:.6} per game; max Q is off by {rms:.4} RMS, {max:.4} at most",
            wrong.len(),
            per_game(&best.values) - per_game(&true_value),
        );
        last = Some((learned, run.policy, wrong));
    }
    let (values, policy, wrong) = last.expect("at least one run");
    println!("Wrong actions of the last run, with the exact Q(stick) and Q(hit):");
    for hand in wrong {
        let q = |a| mdp.q_value(&best.values, 1.0, hand.index(), a);
        println!(
            "  sum {}, dealer {}, usable ace {}: {:.4} and {:.4}",
            hand.sum,
            hand.dealer,
            hand.usable_ace,
            q(STICK),
            q(HIT)
        );
    }

    let mut figure = Figure::new(2, 2).panel_size(560, 440);
    for (usable_ace, name) in [(true, "usable ace"), (false, "no usable ace")] {
        figure = figure
            .panel(policy_panel(
                &format!("Policy, {name}"),
                &policy,
                &best.policy,
                usable_ace,
            ))
            .panel(value_surface(
                format!("Learned values, {name}"),
                &values,
                usable_ace,
            ));
    }
    let path = output_path("sb05", "blackjack_optimal.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
