//! The example problems of S&B Ch. 3 and 4 as ready-made [`FiniteMdp`]s.
//!
//! | Problem | Book | What makes it interesting |
//! |---|---|---|
//! | [`RecyclingRobot`] | Example 3.3 | two states, small enough to solve by hand |
//! | [`special_grid`] | Examples 3.5, 3.8 | continuing task, two states that pay |
//! | [`small_grid`] | Example 4.1 | undiscounted, evaluated under the random policy |
//! | [`JackCarRental`] | Example 4.2, Exercise 4.7 | 441 states, random demand |
//! | [`Gambler`] | Example 4.3, Exercise 4.9 | the optimal policy is not unique |
//!
//! In three of them the available actions depend on the state. Those pairs are
//! marked with [`FiniteMdp::set_illegal`], so no solver picks them; the
//! [`mdp`](crate::mdp) module documentation explains how that works. Start from
//! [`random_policy`](crate::mdp::random_policy) rather than from
//! [`TabularPolicy::uniform`](crate::policy::TabularPolicy::uniform) there.

use crate::gridworld::{Cell, DOWN, GridWorld, LEFT, RIGHT, UP};
use crate::mdp::{FiniteMdp, Outcome};

/// The recycling robot (S&B Example 3.3): a robot collects cans while keeping an eye
/// on its battery.
///
/// The state is the battery level. Searching finds the most cans but drains the
/// battery; if it runs empty, someone has to carry the robot to its charger, which
/// costs [`rescue`](Self::rescue). Waiting for people to bring cans uses no energy.
/// Recharging is only allowed when the battery is low. The task never ends, so use
/// a discount below 1.
///
/// # Examples
///
/// ```
/// use skeg_lab_rl::mdp::value_iteration;
/// use skeg_lab_rl::mdps::RecyclingRobot;
///
/// let robot = RecyclingRobot { alpha: 0.8, beta: 0.3, r_search: 2.0, r_wait: 1.0, rescue: -3.0 };
/// let best = value_iteration(&robot.to_mdp(), 0.9, 1e-10, 10_000);
/// assert_eq!(best.policy[RecyclingRobot::HIGH], RecyclingRobot::SEARCH);
/// assert_eq!(best.policy[RecyclingRobot::LOW], RecyclingRobot::RECHARGE);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecyclingRobot {
    /// Probability that a high battery is still high after a search.
    pub alpha: f64,
    /// Probability that a low battery survives a search.
    pub beta: f64,
    /// Expected number of cans per step while searching.
    pub r_search: f64,
    /// Expected number of cans per step while waiting; smaller than `r_search`.
    pub r_wait: f64,
    /// Reward when the battery runs empty: −3 in the book.
    pub rescue: f64,
}

impl RecyclingRobot {
    /// State: the battery is charged.
    pub const HIGH: usize = 0;
    /// State: the battery is nearly empty.
    pub const LOW: usize = 1;
    /// Action: search for cans.
    pub const SEARCH: usize = 0;
    /// Action: stay and wait for cans.
    pub const WAIT: usize = 1;
    /// Action: return to the charger; illegal in state [`HIGH`](Self::HIGH).
    pub const RECHARGE: usize = 2;

    /// The transition model.
    ///
    /// # Panics
    ///
    /// If `alpha` or `beta` is not a probability.
    pub fn to_mdp(&self) -> FiniteMdp {
        assert!(
            (0.0..=1.0).contains(&self.alpha) && (0.0..=1.0).contains(&self.beta),
            "alpha and beta must be in [0, 1]"
        );
        let outcome = |prob, next, reward| Outcome { prob, next, reward };
        let mut m = FiniteMdp::new(2, 3);
        m.set(
            Self::HIGH,
            Self::SEARCH,
            vec![
                outcome(self.alpha, Self::HIGH, self.r_search),
                outcome(1.0 - self.alpha, Self::LOW, self.r_search),
            ],
        );
        m.set(
            Self::HIGH,
            Self::WAIT,
            vec![outcome(1.0, Self::HIGH, self.r_wait)],
        );
        m.set_illegal(Self::HIGH, Self::RECHARGE);
        m.set(
            Self::LOW,
            Self::SEARCH,
            vec![
                outcome(1.0 - self.beta, Self::HIGH, self.rescue),
                outcome(self.beta, Self::LOW, self.r_search),
            ],
        );
        m.set(
            Self::LOW,
            Self::WAIT,
            vec![outcome(1.0, Self::LOW, self.r_wait)],
        );
        m.set(
            Self::LOW,
            Self::RECHARGE,
            vec![outcome(1.0, Self::HIGH, 0.0)],
        );
        m
    }
}

/// The 5 × 5 grid with two special states (S&B Examples 3.5 and 3.8).
///
/// States are numbered row by row from the top left, and the actions are those of
/// [`gridworld`](crate::gridworld). A step off the grid leaves the agent in place and
/// costs 1. From A = (0, 1) every action pays 10 and jumps to (4, 1); from
/// B = (0, 3) every action pays 5 and jumps to (2, 3). All other rewards are 0. The
/// task never ends; the book uses `γ = 0.9`.
pub fn special_grid() -> FiniteMdp {
    const N: usize = 5;
    let index = |(row, col): (usize, usize)| row * N + col;
    let mut m = FiniteMdp::new(N * N, 4);
    for row in 0..N {
        for col in 0..N {
            let s = index((row, col));
            for a in [UP, RIGHT, DOWN, LEFT] {
                let target = match a {
                    UP => row.checked_sub(1).map(|r| (r, col)),
                    DOWN => (row + 1 < N).then_some((row + 1, col)),
                    LEFT => col.checked_sub(1).map(|c| (row, c)),
                    _ => (col + 1 < N).then_some((row, col + 1)),
                };
                let (next, reward) = match (row, col) {
                    (0, 1) => (index((4, 1)), 10.0),
                    (0, 3) => (index((2, 3)), 5.0),
                    _ => target.map_or((s, -1.0), |t| (index(t), 0.0)),
                };
                m.set(
                    s,
                    a,
                    vec![Outcome {
                        prob: 1.0,
                        next,
                        reward,
                    }],
                );
            }
        }
    }
    m
}

/// The 4 × 4 grid of S&B Example 4.1: every step costs 1 until the agent reaches the
/// top left or bottom right corner. Undiscounted.
///
/// States are numbered row by row from the top left (0 and 15 are terminal), and the
/// actions are those of [`gridworld`](crate::gridworld). The book counts the two
/// corners as one terminal state, which makes no difference to the values.
pub fn small_grid() -> FiniteMdp {
    let mut g = GridWorld::new(4, 4, (0, 1));
    g.set(0, 0, Cell::Terminal(0.0));
    g.set(3, 3, Cell::Terminal(0.0));
    g.step_reward = -1.0;
    g.to_mdp()
}

/// The parking rule of S&B Exercise 4.7: keeping more than `free_spaces` cars at a
/// location overnight costs `cost`, whatever the number of extra cars.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parking {
    /// Cars that can stay at each location for free.
    pub free_spaces: usize,
    /// Cost per location and night for a second parking lot.
    pub cost: f64,
}

/// Jack's car rental (S&B Example 4.2): move cars between two locations overnight so
/// that each has enough for the next day's customers.
///
/// The state is the number of cars at both locations at the end of a day, see
/// [`state`](Self::state). The action is the net number of cars moved overnight from
/// the first to the second, see [`action`](Self::action); moving more cars than a
/// location has is illegal. The next day, customers ask for and return cars, both
/// Poisson-distributed. A returned car can be rented from the following day on. Cars
/// beyond [`max_cars`](Self::max_cars) leave the problem.
///
/// Demand has no upper limit, but it needs no cut-off either: all requests beyond the
/// cars in stock have the same effect, and so do all returns beyond the free
/// spaces. [`to_mdp`](Self::to_mdp) gives those outcomes the entire remaining
/// probability, so the model is exact and its probabilities sum to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JackCarRental {
    /// Largest number of cars at one location.
    pub max_cars: usize,
    /// Largest number of cars moved in one night.
    pub max_move: usize,
    /// Income per rented car.
    pub rent: f64,
    /// Cost per moved car.
    pub move_cost: f64,
    /// Mean number of cars requested per day at each location.
    pub requests: [f64; 2],
    /// Mean number of cars returned per day at each location.
    pub returns: [f64; 2],
    /// Cars per night that travel from the first to the second location for free.
    pub free_shuttle: usize,
    /// Overnight parking cost, if any.
    pub parking: Option<Parking>,
}

impl Default for JackCarRental {
    /// The numbers of Example 4.2. The book discounts with `γ = 0.9`.
    fn default() -> Self {
        Self {
            max_cars: 20,
            max_move: 5,
            rent: 10.0,
            move_cost: 2.0,
            requests: [3.0, 4.0],
            returns: [3.0, 2.0],
            free_shuttle: 0,
            parking: None,
        }
    }
}

/// One day at one location that starts with a given number of cars.
struct Day {
    /// Probability of ending the day with each number of cars.
    prob: Vec<f64>,
    /// Expected number of rentals, given that final number.
    rentals: Vec<f64>,
}

impl JackCarRental {
    /// The variant of S&B Exercise 4.7: an employee takes one car per night from the
    /// first location to the second for free, and more than 10 cars at a location
    /// overnight cost 4. Both break the linear structure of the original problem.
    pub fn exercise_4_7() -> Self {
        Self {
            free_shuttle: 1,
            parking: Some(Parking {
                free_spaces: 10,
                cost: 4.0,
            }),
            ..Self::default()
        }
    }

    /// Index of the state with `first` and `second` cars at the two locations.
    pub fn state(&self, first: usize, second: usize) -> usize {
        first * (self.max_cars + 1) + second
    }

    /// The numbers of cars `(first, second)` in state `s`.
    pub fn cars(&self, s: usize) -> (usize, usize) {
        (s / (self.max_cars + 1), s % (self.max_cars + 1))
    }

    /// Index of the action that moves `net` cars from the first location to the
    /// second (negative: the other way).
    ///
    /// # Panics
    ///
    /// If `|net|` exceeds [`max_move`](Self::max_move).
    pub fn action(&self, net: isize) -> usize {
        self.max_move
            .checked_add_signed(net)
            .filter(|&a| a <= 2 * self.max_move)
            .expect("cannot move that many cars in one night")
    }

    /// Net number of cars that action `a` moves from the first location to the second.
    #[expect(
        clippy::cast_possible_wrap,
        reason = "the number of moved cars is far below isize::MAX"
    )]
    pub fn net_move(&self, a: usize) -> isize {
        a as isize - self.max_move as isize
    }

    /// The policy that never moves a car, where the book starts policy iteration.
    pub fn never_move(&self) -> Vec<usize> {
        vec![self.max_move; (self.max_cars + 1).pow(2)]
    }

    /// The transition model, with one outcome per next state. Its reward is the
    /// expected reward given that next state, S&B's `r(s, a, s')`; the Bellman
    /// equations need no more than that.
    ///
    /// The default problem has about 1.8 million outcomes (43 MB).
    pub fn to_mdp(&self) -> FiniteMdp {
        let side = self.max_cars + 1;
        // Rentals and returns at the two locations are independent.
        let days = [0, 1].map(|l| -> Vec<Day> {
            (0..side)
                .map(|cars| self.day(cars, self.requests[l], self.returns[l]))
                .collect()
        });
        let mut m = FiniteMdp::new(side * side, 2 * self.max_move + 1);
        for s in 0..side * side {
            for a in 0..=2 * self.max_move {
                let Some((first, second)) = self.after_move(s, a) else {
                    m.set_illegal(s, a);
                    continue;
                };
                let cost = self.night_cost(a, first, second);
                let (one, two) = (&days[0][first], &days[1][second]);
                let mut outcomes = Vec::with_capacity(side * side);
                for i in 0..side {
                    for j in 0..side {
                        outcomes.push(Outcome {
                            prob: one.prob[i] * two.prob[j],
                            next: self.state(i, j),
                            reward: self.rent * (one.rentals[i] + two.rentals[j]) - cost,
                        });
                    }
                }
                m.set(s, a, outcomes);
            }
        }
        m
    }

    /// Cars at both locations after taking action `a` in state `s`, or `None` if there
    /// are not enough cars to move.
    fn after_move(&self, s: usize, a: usize) -> Option<(usize, usize)> {
        let (first, second) = self.cars(s);
        // Adding first keeps the arithmetic in unsigned integers.
        let one = (first + self.max_move).checked_sub(a)?;
        let two = (second + a).checked_sub(self.max_move)?;
        Some((one.min(self.max_cars), two.min(self.max_cars)))
    }

    /// Cost of action `a` that leaves `first` and `second` cars overnight.
    fn night_cost(&self, a: usize, first: usize, second: usize) -> f64 {
        let moved = a.abs_diff(self.max_move);
        let free = if a > self.max_move {
            self.free_shuttle
        } else {
            0
        };
        let moving = self.move_cost * moved.saturating_sub(free) as f64;
        let parking = self.parking.map_or(0.0, |p| {
            let lots = [first, second].into_iter().filter(|&n| n > p.free_spaces);
            p.cost * lots.count() as f64
        });
        moving + parking
    }

    /// Distribution of the next day at a location that opens with `cars` cars.
    fn day(&self, cars: usize, requests: f64, returns: f64) -> Day {
        let mut prob = vec![0.0; self.max_cars + 1];
        let mut rentals = vec![0.0; self.max_cars + 1];
        for (rented, p) in capped_poisson(requests, cars).into_iter().enumerate() {
            let left = cars - rented;
            for (returned, q) in capped_poisson(returns, self.max_cars - left)
                .into_iter()
                .enumerate()
            {
                prob[left + returned] += p * q;
                rentals[left + returned] += p * q * rented as f64;
            }
        }
        for (r, &p) in rentals.iter_mut().zip(&prob) {
            if p > 0.0 {
                *r /= p;
            }
        }
        Day { prob, rentals }
    }
}

/// Distribution of `min(X, cap)` for a Poisson variable `X`: the last of the `cap + 1`
/// entries holds the whole tail `P(X ≥ cap)`.
fn capped_poisson(mean: f64, cap: usize) -> Vec<f64> {
    let mut probs = Vec::with_capacity(cap + 1);
    let mut p = (-mean).exp();
    let mut rest = 1.0;
    for k in 0..cap {
        probs.push(p);
        rest -= p;
        p *= mean / (k + 1) as f64;
    }
    // Rounding can push a vanishing tail below zero.
    probs.push(f64::max(rest, 0.0));
    probs
}

/// The gambler's problem (S&B Example 4.3): bet on coin flips until the capital
/// reaches the goal or nothing is left.
///
/// The state is the capital `0..=goal`, and both ends are terminal. Action `a` stakes
/// `a`: the capital goes up by the stake with probability [`p_heads`](Self::p_heads)
/// and down by it otherwise. The only reward is +1 for reaching the goal, so with
/// `γ = 1` the value of a state is the probability of winning from there.
///
/// Legal stakes run from 1 to `min(s, goal − s)`. The book also allows a stake of 0.
/// It is left out here because it changes nothing: the state stays the same, so with
/// `γ = 1` its Q-value always equals the current `V(s)`. Once the values have
/// converged it ties with every optimal stake, and a greedy policy that picks it
/// never finishes. Leaving it out does not change the optimal values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gambler {
    /// Capital at which the gambler wins: 100 in the book.
    pub goal: usize,
    /// Probability that the coin comes up heads: 0.4 in the book.
    pub p_heads: f64,
}

impl Gambler {
    /// The largest stake allowed in state `s`: no more than the gambler has, and no
    /// more than is needed to reach the goal. Always staking this much is called
    /// *bold play*. It is optimal for `p_heads ≤ 1/2`, though usually not the only
    /// optimal policy.
    pub fn bold_stake(&self, s: usize) -> usize {
        s.min(self.goal - s)
    }

    /// The transition model.
    ///
    /// # Panics
    ///
    /// If `goal` is below 2 or `p_heads` is not a probability.
    pub fn to_mdp(&self) -> FiniteMdp {
        assert!(self.goal >= 2, "the goal must be at least 2");
        assert!(
            (0.0..=1.0).contains(&self.p_heads),
            "p_heads must be in [0, 1]"
        );
        let mut m = FiniteMdp::new(self.goal + 1, self.goal / 2 + 1);
        m.set_terminal(0);
        m.set_terminal(self.goal);
        for s in 1..self.goal {
            m.set_illegal(s, 0);
            for stake in 1..m.num_actions() {
                if stake > self.bold_stake(s) {
                    m.set_illegal(s, stake);
                    continue;
                }
                let win = s + stake;
                m.set(
                    s,
                    stake,
                    vec![
                        Outcome {
                            prob: self.p_heads,
                            next: win,
                            reward: if win == self.goal { 1.0 } else { 0.0 },
                        },
                        Outcome {
                            prob: 1.0 - self.p_heads,
                            next: s - stake,
                            reward: 0.0,
                        },
                    ],
                );
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mdp::{
        evaluate_policy_exact, greedy_actions, policy_iteration_steps, random_policy,
        value_iteration,
    };
    use crate::policy::TabularPolicy;

    fn assert_rounds_to(values: &[f64], printed: &[f64], decimals: i32) {
        // A little slack for values that sit on the edge between two roundings.
        let half = 0.5 * 10f64.powi(-decimals) + 1e-9;
        for (s, (v, p)) in values.iter().zip(printed).enumerate() {
            assert!((v - p).abs() <= half, "state {s}: {v} should print as {p}");
        }
    }

    #[test]
    fn special_grid_matches_figure_3_2() {
        let m = special_grid();
        let v = evaluate_policy_exact(&m, &random_policy(&m), 0.9).expect("discounted");
        #[rustfmt::skip]
        let printed = [
             3.3,  8.8,  4.4,  5.3,  1.5,
             1.5,  3.0,  2.3,  1.9,  0.5,
             0.1,  0.7,  0.7,  0.4, -0.4,
            -1.0, -0.4, -0.4, -0.6, -1.2,
            -1.9, -1.3, -1.2, -1.4, -2.0,
        ];
        assert_rounds_to(&v, &printed, 1);
    }

    #[test]
    fn special_grid_matches_figure_3_5() {
        let m = special_grid();
        let v = value_iteration(&m, 0.9, 1e-12, 10_000).values;
        #[rustfmt::skip]
        let printed = [
            22.0, 24.4, 22.0, 19.4, 17.5,
            19.8, 22.0, 19.8, 17.8, 16.0,
            17.8, 19.8, 17.8, 16.0, 14.4,
            16.0, 17.8, 16.0, 14.4, 13.0,
            14.4, 16.0, 14.4, 13.0, 11.7,
        ];
        assert_rounds_to(&v, &printed, 1);
        // From A the loop pays 10 every five steps.
        assert!((v[1] - 10.0 / (1.0 - 0.9f64.powi(5))).abs() < 1e-9);
        // All four actions are alike in A; in the corner only right is best.
        assert_eq!(greedy_actions(&m, &v, 0.9, 1, 1e-9).len(), 4);
        assert_eq!(greedy_actions(&m, &v, 0.9, 0, 1e-9), [RIGHT]);
    }

    #[test]
    fn small_grid_random_policy_values_are_known() {
        let m = small_grid();
        let v = evaluate_policy_exact(&m, &random_policy(&m), 1.0).expect("the walk ends");
        #[rustfmt::skip]
        let exact = [
              0.0, -14.0, -20.0, -22.0,
            -14.0, -18.0, -20.0, -20.0,
            -20.0, -20.0, -18.0, -14.0,
            -22.0, -20.0, -14.0,   0.0,
        ];
        for (a, b) in v.iter().zip(&exact) {
            assert!((a - b).abs() < 1e-10, "{v:?}");
        }
    }

    /// Solve the robot by hand: `V = r + γ P V` for each of the six deterministic
    /// policies by Cramer's rule, then take the best.
    fn robot_by_hand(r: &RecyclingRobot, gamma: f64) -> [f64; 2] {
        let high = [(r.r_search, r.alpha), (r.r_wait, 1.0)];
        let low = [
            (
                r.beta * r.r_search + (1.0 - r.beta) * r.rescue,
                1.0 - r.beta,
            ),
            (r.r_wait, 0.0),
            (0.0, 1.0),
        ];
        let mut best = [f64::NEG_INFINITY; 2];
        for (rh, ph) in high {
            for (rl, pl) in low {
                // (reward, probability of a high battery next) per state.
                let (a, b) = (1.0 - gamma * ph, -gamma * (1.0 - ph));
                let (c, d) = (-gamma * pl, 1.0 - gamma * (1.0 - pl));
                let det = a * d - b * c;
                best[0] = best[0].max((rh * d - b * rl) / det);
                best[1] = best[1].max((a * rl - c * rh) / det);
            }
        }
        best
    }

    #[test]
    fn recycling_robot_matches_the_solution_by_hand() {
        for (alpha, beta, r_wait) in [
            (0.9, 0.1, 1.0),
            (0.5, 0.95, 1.0),
            (0.2, 0.5, 1.9),
            (0.0, 1.0, 0.5),
        ] {
            let robot = RecyclingRobot {
                alpha,
                beta,
                r_search: 2.0,
                r_wait,
                rescue: -3.0,
            };
            let v = value_iteration(&robot.to_mdp(), 0.9, 1e-13, 10_000).values;
            let hand = robot_by_hand(&robot, 0.9);
            assert!(
                (v[0] - hand[0]).abs() < 1e-10 && (v[1] - hand[1]).abs() < 1e-10,
                "{robot:?}: {v:?} vs {hand:?}"
            );
        }
    }

    #[test]
    fn capped_poisson_keeps_the_tail() {
        let p = capped_poisson(3.0, 2);
        let e = (-3.0f64).exp();
        assert!((p[0] - e).abs() < 1e-15 && (p[1] - 3.0 * e).abs() < 1e-15);
        assert!((p[2] - (1.0 - 4.0 * e)).abs() < 1e-15);
        for cap in [0, 1, 20, 200] {
            let total: f64 = capped_poisson(3.0, cap).iter().sum();
            assert!((total - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn a_rental_day_has_the_right_means() {
        // With plenty of cars and space the caps do not matter: on average 3 cars are
        // rented and 2 come back.
        let jack = JackCarRental {
            max_cars: 60,
            ..JackCarRental::default()
        };
        let day = jack.day(30, 3.0, 2.0);
        let rented: f64 = day.prob.iter().zip(&day.rentals).map(|(p, r)| p * r).sum();
        let left: f64 = day.prob.iter().enumerate().map(|(n, p)| p * n as f64).sum();
        assert!((rented - 3.0).abs() < 1e-10, "{rented}");
        assert!((left - 29.0).abs() < 1e-10, "{left}");
        // With one car, it is rented unless nobody asks: P(X ≥ 1).
        let day = jack.day(1, 3.0, 2.0);
        let rented: f64 = day.prob.iter().zip(&day.rentals).map(|(p, r)| p * r).sum();
        assert!((rented - (1.0 - (-3.0f64).exp())).abs() < 1e-12);
    }

    #[test]
    fn jack_moves_and_costs() {
        let jack = JackCarRental::exercise_4_7();
        let after = |i, j, net| jack.after_move(jack.state(i, j), jack.action(net));
        assert_eq!(after(4, 1, 3), Some((1, 4)));
        assert_eq!(after(4, 1, -1), Some((5, 0)));
        assert_eq!(after(2, 5, 3), None);
        assert_eq!(after(5, 1, -2), None);
        assert_eq!(after(20, 20, 2), Some((18, 20)));
        let cost = |net, i, j| jack.night_cost(jack.action(net), i, j);
        let expected = [
            (cost(3, 5, 5), 4.0),   // one of three rides for free
            (cost(-3, 5, 5), 6.0),  // the shuttle goes the other way
            (cost(0, 10, 11), 4.0), // one full lot
            (cost(1, 11, 11), 8.0), // two full lots, free ride
        ];
        for (got, want) in expected {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
    }

    #[test]
    fn jack_policy_iteration_agrees_with_value_iteration() {
        // A smaller copy keeps the test fast; the example runs the full problem.
        let full = JackCarRental::exercise_4_7();
        for jack in [
            JackCarRental {
                max_cars: 7,
                max_move: 3,
                ..JackCarRental::default()
            },
            JackCarRental {
                max_cars: 7,
                max_move: 3,
                parking: Some(Parking {
                    free_spaces: 4,
                    cost: 4.0,
                }),
                ..full
            },
        ] {
            let m = jack.to_mdp();
            let vi = value_iteration(&m, 0.9, 1e-11, 10_000);
            let steps = policy_iteration_steps(&m, &jack.never_move(), 0.9, 1e-9, 50);
            let last = steps.last().expect("never empty");
            for (s, (a, b)) in last.values.iter().zip(&vi.values).enumerate() {
                assert!((a - b).abs() < 1e-8, "state {s}");
            }
            assert_eq!(last.policy, vi.policy);
            assert!(steps.len() > 2, "the first policy should not be optimal");
        }
    }

    #[test]
    fn bold_play_solves_the_unfair_gambler() {
        for p_heads in [0.25, 0.4] {
            let game = Gambler { goal: 100, p_heads };
            let m = game.to_mdp();
            let bold: Vec<usize> = (0..=100).map(|s| game.bold_stake(s)).collect();
            let v = evaluate_policy_exact(&m, &TabularPolicy::deterministic(&bold, 51), 1.0)
                .expect("every bet moves the capital");
            // The values of bold play satisfy the optimality equation, so it is optimal.
            for s in 1..100 {
                assert!((m.greedy(&v, 1.0, s).1 - v[s]).abs() < 1e-12, "state {s}");
            }
            let vi = value_iteration(&m, 1.0, 1e-13, 10_000).values;
            assert!(v.iter().zip(&vi).all(|(a, b)| (a - b).abs() < 1e-10));
            // By hand: one win from 50, two in a row from 25.
            assert!((v[50] - p_heads).abs() < 1e-12);
            assert!((v[25] - p_heads * p_heads).abs() < 1e-12);
            assert!((v[75] - (p_heads + (1.0 - p_heads) * p_heads)).abs() < 1e-12);
        }
    }

    #[test]
    fn a_favourable_game_is_played_one_unit_at_a_time() {
        // With stakes of 1 this is gambler's ruin, whose winning probability is known:
        // (1 − rˢ) / (1 − r¹⁰⁰) with r = q / p.
        let m = Gambler {
            goal: 100,
            p_heads: 0.55,
        }
        .to_mdp();
        let sol = value_iteration(&m, 1.0, 1e-14, 100_000);
        let r: f64 = 0.45 / 0.55;
        for s in 1..100 {
            let ruin = (1.0 - r.powf(s as f64)) / (1.0 - r.powi(100));
            assert!((sol.values[s] - ruin).abs() < 1e-10, "state {s}");
            // Beyond this the differences between stakes drown in rounding.
            if s < 90 {
                assert_eq!(sol.policy[s], 1, "state {s}");
            }
        }
    }
}
