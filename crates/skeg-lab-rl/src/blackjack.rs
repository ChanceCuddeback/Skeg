//! Blackjack (S&B Example 5.1), as an environment and as an exact model.
//!
//! The player wants a card sum above the dealer's without going over 21. Face
//! cards count 10; an ace counts 11 if that does not bust the hand (it is then
//! *usable*), otherwise 1. Cards come from an infinite deck, so counting them is no
//! use. The player sees one dealer card and either sticks or hits. After sticking,
//! the dealer hits until reaching 17 or more. A win pays +1, a draw 0, a loss −1.
//!
//! **State.** Below a sum of 12 hitting cannot bust, so those cards are dealt
//! automatically. That leaves sums 12–21, ten dealer cards, and whether an ace is
//! usable: 200 decision states, see [`Hand`].
//!
//! **Naturals.** An ace and a ten on the first two cards win at once, unless the
//! dealer has the same (then it is a draw). There is nothing to decide, and the
//! result differs from that of a 21 reached by hitting, which only draws against any
//! dealer 21. So naturals get ten states of their own, one per dealer card, in which
//! either action settles the game. This keeps the 200 decision states Markov.
//!
//! **Exact solution.** With an infinite deck the dealer's final sum has a
//! distribution that a short recursion computes, and [`Blackjack::to_mdp`] turns the
//! whole game into a [`FiniteMdp`]. Every Monte Carlo result can therefore be
//! compared with the truth. The solution is exact up to floating-point rounding.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::mdp::{FiniteMdp, Outcome};
use crate::monte_carlo::ChosenStarts;

/// Action index: take no more cards.
pub const STICK: usize = 0;
/// Action index: take another card.
pub const HIT: usize = 1;

/// Number of states in which the player has a real decision.
pub const DECISION_STATES: usize = 200;
/// The terminal state, after the 200 decision states and the 10 naturals.
const TERMINAL: usize = DECISION_STATES + 10;

/// Probability of drawing a card that counts `card` (1 is the ace; ten, jack,
/// queen and king all count 10).
fn card_prob(card: usize) -> f64 {
    if card == 10 { 4.0 / 13.0 } else { 1.0 / 13.0 }
}

/// A card sum, with whether one ace in it counts 11.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Total {
    sum: usize,
    usable: bool,
}

impl Total {
    const EMPTY: Self = Self {
        sum: 0,
        usable: false,
    };

    fn add(self, card: usize) -> Self {
        let mut t = Self {
            sum: self.sum + card,
            ..self
        };
        if card == 1 && t.sum + 10 <= 21 {
            // At most one ace can count 11, and only while `usable` is false: a
            // second one would push the sum past 21.
            t.sum += 10;
            t.usable = true;
        }
        if t.sum > 21 && t.usable {
            t.sum -= 10;
            t.usable = false;
        }
        t
    }
}

/// What the player knows in a decision state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hand {
    /// The player's sum, 12–21.
    pub sum: usize,
    /// The dealer's visible card, 1 (ace) to 10.
    pub dealer: usize,
    /// Whether the player holds an ace that counts 11.
    pub usable_ace: bool,
}

impl Hand {
    /// The state index, in `0..200`: all hands without a usable ace first, then by
    /// sum, then by dealer card.
    ///
    /// # Panics
    ///
    /// If the sum is not in 12–21 or the dealer card not in 1–10.
    pub fn index(self) -> usize {
        assert!(
            (12..=21).contains(&self.sum) && (1..=10).contains(&self.dealer),
            "not a decision state: {self:?}"
        );
        usize::from(self.usable_ace) * 100 + (self.sum - 12) * 10 + self.dealer - 1
    }

    /// The hand with state index `s`, or `None` for naturals and the terminal state.
    pub fn from_index(s: usize) -> Option<Self> {
        (s < DECISION_STATES).then(|| Self {
            sum: s / 10 % 10 + 12,
            dealer: s % 10 + 1,
            usable_ace: s >= 100,
        })
    }

    /// All 200 decision states in index order.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..DECISION_STATES).filter_map(Self::from_index)
    }
}

/// How the dealer's hand can end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DealerOutcome {
    /// Probability of finishing with 17, 18, 19, 20, 21.
    pub sums: [f64; 5],
    /// Probability of going over 21.
    pub bust: f64,
    /// Probability of a natural (also counted in `sums[4]`).
    pub natural: f64,
}

/// The exact distribution of the dealer's final hand given the visible card
/// `showing` (1 is the ace).
///
/// # Panics
///
/// If `showing` is not in 1–10.
pub fn dealer_outcome(showing: usize) -> DealerOutcome {
    fn play(total: Total, prob: f64, out: &mut DealerOutcome) {
        match total.sum {
            0..17 => {
                for card in 1..=10 {
                    play(total.add(card), prob * card_prob(card), out);
                }
            }
            17..=21 => out.sums[total.sum - 17] += prob,
            _ => out.bust += prob,
        }
    }
    assert!((1..=10).contains(&showing), "no such card: {showing}");
    let mut out = DealerOutcome {
        sums: [0.0; 5],
        bust: 0.0,
        natural: match showing {
            1 => card_prob(10),
            10 => card_prob(1),
            _ => 0.0,
        },
    };
    play(Total::EMPTY.add(showing), 1.0, &mut out);
    out
}

/// The policy that Example 5.1 evaluates: stick on 20 and 21, otherwise hit. One
/// action per state, including the naturals and the terminal state.
pub fn stick_on_20_policy() -> Vec<usize> {
    (0..=TERMINAL)
        .map(|s| match Hand::from_index(s) {
            Some(hand) if hand.sum < 20 => HIT,
            _ => STICK,
        })
        .collect()
}

/// The blackjack environment. Actions are [`STICK`] and [`HIT`].
///
/// States `0..200` are the decision states ([`Hand::index`]), `200..210` are player
/// naturals by dealer card, and 210 is terminal.
#[derive(Clone, Debug)]
pub struct Blackjack {
    rng: Xoshiro256PlusPlus,
    player: Total,
    dealer: usize,
    state: usize,
}

impl Default for Blackjack {
    fn default() -> Self {
        Self::new()
    }
}

impl Blackjack {
    /// A table waiting for the first deal.
    pub fn new() -> Self {
        Self {
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            player: Total::EMPTY,
            dealer: 1,
            state: TERMINAL,
        }
    }

    fn draw(&mut self) -> usize {
        self.rng.random_range(1..=13usize).min(10)
    }

    /// `[player sum, dealer card, usable ace]`.
    fn observation(&self) -> Vec<f64> {
        vec![
            self.player.sum as f64,
            self.dealer as f64,
            f64::from(u8::from(self.player.usable)),
        ]
    }

    fn hand_index(&self) -> usize {
        Hand {
            sum: self.player.sum,
            dealer: self.dealer,
            usable_ace: self.player.usable,
        }
        .index()
    }

    /// The reward for sticking on `sum`, by playing out the dealer's hand.
    fn showdown(&mut self, natural: bool) -> f64 {
        let hole = self.draw();
        let mut dealer = Total::EMPTY.add(self.dealer).add(hole);
        if natural {
            return if dealer.sum == 21 { 0.0 } else { 1.0 };
        }
        while dealer.sum < 17 {
            let card = self.draw();
            dealer = dealer.add(card);
        }
        match self.player.sum.cmp(&dealer.sum) {
            _ if dealer.sum > 21 => 1.0,
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Equal => 0.0,
            std::cmp::Ordering::Less => -1.0,
        }
    }

    /// The exact model of the game from any state on.
    pub fn to_mdp(&self) -> FiniteMdp {
        let mut mdp = FiniteMdp::new(TERMINAL + 1, 2);
        mdp.set_terminal(TERMINAL);
        let end = |prob, reward| Outcome {
            prob,
            next: TERMINAL,
            reward,
        };
        for dealer in 1..=10 {
            let d = dealer_outcome(dealer);
            for action in [STICK, HIT] {
                mdp.set(
                    DECISION_STATES + dealer - 1,
                    action,
                    vec![end(1.0 - d.natural, 1.0), end(d.natural, 0.0)],
                );
            }
            for hand in Hand::all().filter(|h| h.dealer == dealer) {
                let finals = || (17..=21).zip(d.sums);
                let win = d.bust
                    + finals()
                        .filter(|&(f, _)| f < hand.sum)
                        .map(|(_, p)| p)
                        .sum::<f64>();
                let draw: f64 = finals()
                    .filter(|&(f, _)| f == hand.sum)
                    .map(|(_, p)| p)
                    .sum();
                let loss: f64 = finals()
                    .filter(|&(f, _)| f > hand.sum)
                    .map(|(_, p)| p)
                    .sum();
                let s = hand.index();
                mdp.set(
                    s,
                    STICK,
                    vec![end(win, 1.0), end(draw, 0.0), end(loss, -1.0)],
                );
                let total = Total {
                    sum: hand.sum,
                    usable: hand.usable_ace,
                };
                let hits = (1..=10)
                    .map(|card| {
                        let t = total.add(card);
                        if t.sum > 21 {
                            return end(card_prob(card), -1.0);
                        }
                        let next = Hand {
                            sum: t.sum,
                            dealer,
                            usable_ace: t.usable,
                        };
                        Outcome {
                            prob: card_prob(card),
                            next: next.index(),
                            reward: 0.0,
                        }
                    })
                    .collect();
                mdp.set(s, HIT, hits);
            }
        }
        mdp
    }

    /// The probability of each state at the start of a real deal, i.e. after
    /// [`reset`](Environment::reset). It sums to 1.
    pub fn start_distribution(&self) -> Vec<f64> {
        fn deal(total: Total, prob: f64, by_total: &mut [[f64; 10]; 2]) {
            if total.sum >= 12 {
                by_total[usize::from(total.usable)][total.sum - 12] += prob;
                return;
            }
            for card in 1..=10 {
                deal(total.add(card), prob * card_prob(card), by_total);
            }
        }
        let mut by_total = [[0.0; 10]; 2];
        deal(Total::EMPTY, 1.0, &mut by_total);
        // Two cards, in either order. `deal` counted them as an ordinary soft 21.
        let natural = 2.0 * card_prob(1) * card_prob(10);
        let mut dist = vec![0.0; TERMINAL + 1];
        for hand in Hand::all() {
            let mut p = by_total[usize::from(hand.usable_ace)][hand.sum - 12];
            if hand.sum == 21 && hand.usable_ace {
                p -= natural;
            }
            dist[hand.index()] = p * card_prob(hand.dealer);
        }
        for dealer in 1..=10 {
            dist[DECISION_STATES + dealer - 1] = natural * card_prob(dealer);
        }
        dist
    }
}

impl Environment for Blackjack {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        3
    }

    /// Deals a new game and reseeds the deck from `rng`. The player gets two cards,
    /// then more while the sum is below 12.
    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.dealer = self.draw();
        self.player = Total::EMPTY;
        let mut cards = 0;
        while self.player.sum < 12 {
            let card = self.draw();
            self.player = self.player.add(card);
            cards += 1;
        }
        self.state = if self.player.sum == 21 && cards == 2 {
            DECISION_STATES + self.dealer - 1
        } else {
            self.hand_index()
        };
        self.observation()
    }

    /// # Panics
    ///
    /// If `action` is not [`STICK`] or [`HIT`], or the game is over.
    fn step(&mut self, action: usize) -> Step {
        assert!(action <= HIT, "blackjack has two actions, got {action}");
        assert!(
            self.state != TERMINAL,
            "step called on a finished episode; call reset"
        );
        let natural = self.state >= DECISION_STATES;
        let reward = if natural || action == STICK {
            self.state = TERMINAL;
            self.showdown(natural)
        } else {
            let card = self.draw();
            self.player = self.player.add(card);
            if self.player.sum > 21 {
                self.state = TERMINAL;
                -1.0
            } else {
                self.state = self.hand_index();
                0.0
            }
        };
        Step {
            observation: self.observation(),
            reward,
            terminated: self.state == TERMINAL,
            truncated: false,
        }
    }
}

impl DiscreteActions for Blackjack {
    fn num_actions(&self) -> usize {
        2
    }
}

impl DiscreteStates for Blackjack {
    /// 200 decision states, 10 naturals and the terminal state.
    fn num_states(&self) -> usize {
        TERMINAL + 1
    }

    fn state(&self) -> usize {
        self.state
    }
}

impl ChosenStarts for Blackjack {
    /// The 200 decision states. Naturals leave nothing to decide.
    fn start_states(&self) -> Vec<usize> {
        (0..DECISION_STATES).collect()
    }

    /// # Panics
    ///
    /// If `state` is not a decision state.
    fn reset_to<R: Rng + ?Sized>(&mut self, state: usize, rng: &mut R) -> Vec<f64> {
        let hand = Hand::from_index(state).expect("start in a decision state");
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.player = Total {
            sum: hand.sum,
            usable: hand.usable_ace,
        };
        self.dealer = hand.dealer;
        self.state = state;
        self.observation()
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;

    use super::*;
    use crate::mdp::{policy_evaluation, value_iteration};
    use crate::monte_carlo::{
        Behavior, Episode, Estimator, McControlConfig, McPrediction, OffPolicyPrediction, Visits,
        monte_carlo_es, off_policy_mc_control,
    };
    use crate::policy::TabularPolicy;

    fn index(sum: usize, dealer: usize, usable_ace: bool) -> usize {
        Hand {
            sum,
            dealer,
            usable_ace,
        }
        .index()
    }

    #[test]
    fn hand_indices_round_trip() {
        assert_eq!(Hand::all().count(), 200);
        for (s, hand) in Hand::all().enumerate() {
            assert_eq!(hand.index(), s);
        }
        assert_eq!(Hand::from_index(200), None);
    }

    #[test]
    fn aces_count_eleven_only_while_that_does_not_bust() {
        let total = |cards: &[usize]| {
            let t = cards.iter().fold(Total::EMPTY, |t, &c| t.add(c));
            (t.sum, t.usable)
        };
        assert_eq!(total(&[1, 1]), (12, true));
        assert_eq!(total(&[1, 10]), (21, true));
        assert_eq!(total(&[1, 5, 10]), (16, false));
        assert_eq!(total(&[10, 5, 1]), (16, false));
        assert_eq!(total(&[1, 5, 10, 1]), (17, false));
    }

    #[test]
    fn dealer_distribution_is_a_distribution_and_matches_play() {
        let mut env = Blackjack::new();
        let mut rng = StdRng::seed_from_u64(0);
        for showing in 1..=10 {
            let d = dealer_outcome(showing);
            assert!((d.sums.iter().sum::<f64>() + d.bust - 1.0).abs() < 1e-12);
            // Sticking on 12 wins exactly when the dealer busts.
            let n = 20_000;
            let wins = (0..n)
                .filter(|_| {
                    env.reset_to(index(12, showing, false), &mut rng);
                    env.step(STICK).reward > 0.0
                })
                .count();
            assert!((wins as f64 / f64::from(n) - d.bust).abs() < 0.015);
        }
    }

    #[test]
    fn start_distribution_matches_the_deal() {
        let mut env = Blackjack::new();
        let exact = env.start_distribution();
        assert!((exact.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let mut rng = StdRng::seed_from_u64(1);
        let mut counts = vec![0u32; env.num_states()];
        let n = 200_000;
        for _ in 0..n {
            env.reset(&mut rng);
            counts[env.state()] += 1;
        }
        for (s, (&c, p)) in counts.iter().zip(&exact).enumerate() {
            let sd = (p * (1.0 - p) / f64::from(n)).sqrt();
            let error = (f64::from(c) / f64::from(n) - p).abs();
            assert!(error <= 5.0 * sd + 1e-9, "state {s}: {error} > 5 × {sd}");
        }
    }

    #[test]
    fn optimal_policy_is_basic_strategy() {
        // S&B Fig. 5.2: the lowest sum on which to stick, per dealer card A, 2 … 10.
        // Hitting a soft 18 against an ace is the notch by which the book's policy
        // differs from Thorp's. The exact values confirm it: −0.338 against −0.377.
        let mdp = Blackjack::new().to_mdp();
        let best = value_iteration(&mdp, 1.0, 1e-14, 1000);
        let hard = [17, 13, 13, 12, 12, 12, 17, 17, 17, 17];
        let soft = [19, 18, 18, 18, 18, 18, 18, 18, 19, 19];
        for (usable_ace, thresholds) in [(false, hard), (true, soft)] {
            for (d, threshold) in thresholds.into_iter().enumerate() {
                for sum in 12..=21 {
                    let s = index(sum, d + 1, usable_ace);
                    let expected = if sum >= threshold { STICK } else { HIT };
                    // The choice must not hang on rounding.
                    let gap = (mdp.q_value(&best.values, 1.0, s, STICK)
                        - mdp.q_value(&best.values, 1.0, s, HIT))
                    .abs();
                    assert!(gap > 1e-6, "tie at {sum} against {}", d + 1);
                    assert_eq!(
                        best.policy[s],
                        expected,
                        "sum {sum}, dealer {}, usable ace {usable_ace}",
                        d + 1
                    );
                }
            }
        }
    }

    #[test]
    fn example_5_4_state_has_the_published_value() {
        // Dealer shows 2, player has a usable ace and 13, sticks on 20 and 21.
        let v = policy_evaluation(
            &Blackjack::new().to_mdp(),
            &stick_on_20_policy(),
            1.0,
            1e-14,
            1000,
        );
        let got = v[index(13, 2, true)];
        // The published number is itself a Monte Carlo estimate from 10⁸ episodes,
        // so its standard error is about 1e-4.
        assert!((got + 0.27726).abs() < 3e-4, "{got}");
    }

    #[test]
    fn monte_carlo_prediction_converges_to_the_exact_values() {
        let mut env = Blackjack::new();
        let actions = stick_on_20_policy();
        let exact = policy_evaluation(&env.to_mdp(), &actions, 1.0, 1e-14, 1000);
        let policy = TabularPolicy::deterministic(&actions, 2);
        let mut rng = StdRng::seed_from_u64(2);
        let mut mc = McPrediction::new(env.num_states(), Visits::First, 1.0);
        for _ in 0..300_000 {
            mc.update(&Episode::generate(&mut env, &policy, &mut rng));
        }
        // Returns lie in [−1, 1], so an average of n of them has a standard error of
        // at most 1/√n.
        for (s, (v, &n)) in mc.values().iter().zip(mc.counts()).enumerate().take(210) {
            assert!(n > 50, "state {s} seen only {n} times");
            let bound = 4.0 / (n as f64).sqrt();
            assert!((v - exact[s]).abs() < bound, "V({s}) = {v} vs {}", exact[s]);
        }
    }

    #[test]
    fn weighted_importance_sampling_beats_ordinary_early_on() {
        let mut env = Blackjack::new();
        let start = index(13, 2, true);
        let actions = stick_on_20_policy();
        let truth = policy_evaluation(&env.to_mdp(), &actions, 1.0, 1e-14, 1000)[start];
        let target = TabularPolicy::deterministic(&actions, 2);
        let behavior = TabularPolicy::uniform(env.num_states(), 2);
        let mut mse = [0.0; 2];
        // The gap is one of small samples. Later on both errors are about
        // Var(ρ G) / n, because the returns are ±1 and the true value is small.
        for seed in 0..2000 {
            let mut rng = StdRng::seed_from_u64(seed);
            let n = env.num_states();
            let mut both = [Estimator::Ordinary, Estimator::Weighted]
                .map(|e| OffPolicyPrediction::new(n, e, Visits::First, 1.0));
            for _ in 0..5 {
                let e = Episode::generate_from(&mut env, start, &behavior, &mut rng);
                for p in &mut both {
                    p.update(&e, &target, &behavior);
                }
            }
            for (m, p) in mse.iter_mut().zip(&both) {
                *m += (p.values()[start] - truth).powi(2) / 2000.0;
            }
        }
        assert!(mse[1] < mse[0] / 2.0, "{mse:?}");
    }

    /// What `policy` gives away against the optimal one, by exact values: the most in
    /// any decision state, and the mean per dealt game. Unlike a count of wrong
    /// actions, this does not mind the choice in a near-tie.
    fn losses(policy: &[usize]) -> (f64, f64) {
        let env = Blackjack::new();
        let mdp = env.to_mdp();
        let best = value_iteration(&mdp, 1.0, 1e-14, 1000).values;
        let v = policy_evaluation(&mdp, policy, 1.0, 1e-14, 1000);
        let loss = |s: usize| best[s] - v[s];
        let worst = (0..DECISION_STATES).map(loss).fold(0.0, f64::max);
        let start = env.start_distribution();
        let mean = start.iter().enumerate().map(|(s, p)| p * loss(s)).sum();
        (worst, mean)
    }

    #[test]
    fn exploring_starts_come_close_to_the_optimum() {
        let mut env = Blackjack::new();
        let cfg = McControlConfig {
            episodes: 500_000,
            ..McControlConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(3);
        let run = monte_carlo_es(&mut env, &stick_on_20_policy(), &cfg, &mut rng);
        let (worst, mean) = losses(&run.policy);
        assert!(
            worst < 0.05 && mean < 0.003,
            "loses {worst} at worst, {mean} per game"
        );
    }

    #[test]
    fn off_policy_control_comes_close_to_the_optimum() {
        let mut env = Blackjack::new();
        let n = env.num_states();
        let cfg = McControlConfig {
            episodes: 500_000,
            ..McControlConfig::default()
        };
        for behavior in [
            Behavior::Fixed(TabularPolicy::uniform(n, 2)),
            Behavior::EpsilonGreedy(0.3),
        ] {
            let mut rng = StdRng::seed_from_u64(4);
            let run = off_policy_mc_control(&mut env, &behavior, &cfg, &mut rng);
            let (_, mean) = losses(&run.policy);
            assert!(mean < 0.003, "{behavior:?}: loses {mean} per game");
        }
    }
}
