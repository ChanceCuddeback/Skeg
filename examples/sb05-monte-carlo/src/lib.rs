//! Shared pieces for the Sutton & Barto Chapter 5 examples.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};
use skeg_lab_plot::{Colormap, Plot3d, Series3d};
use skeg_lab_rl::blackjack::Hand;
use skeg_lab_rl::{DiscreteActions, DiscreteStates, Environment, Step};

/// A wireframe of blackjack state values over dealer card and player sum, for hands
/// with or without a usable ace.
pub fn value_surface(title: impl Into<String>, values: &[f64], usable_ace: bool) -> Plot3d {
    let height = |sum: usize, dealer: usize| {
        values[Hand {
            sum,
            dealer,
            usable_ace,
        }
        .index()]
    };
    let mut plot = Plot3d::new()
        .title(title)
        .axis_labels("dealer shows (1 = ace)", "player sum", "V")
        .range(0, 1.0, 10.0)
        .range(1, 12.0, 21.0)
        .range(2, -1.0, 1.0)
        .view(0.6, 0.35);
    let mut wire = |points: Vec<(usize, usize)>, rank: f64| {
        let x: Vec<f64> = points.iter().map(|&(_, d)| d as f64).collect();
        let y: Vec<f64> = points.iter().map(|&(s, _)| s as f64).collect();
        let z: Vec<f64> = points.iter().map(|&(s, d)| height(s, d)).collect();
        let color = Colormap::Viridis.color(0.85 * rank);
        plot.series
            .push(Series3d::line(&x, &y, &z).color(color).width(2));
    };
    for sum in 12..=21 {
        let along = (1..=10).map(|d| (sum, d)).collect();
        wire(along, (sum - 12) as f64 / 9.0);
    }
    for dealer in 1..=10 {
        // Color each short piece by its sum, so that the net matches the rows.
        for sum in 12..21 {
            let piece = vec![(sum, dealer), (sum + 1, dealer)];
            wire(piece, (sum - 12) as f64 / 9.0);
        }
    }
    plot
}

/// Root-mean-square and largest difference between `a` and `b` over `states`.
pub fn differences(a: &[f64], b: &[f64], states: impl Iterator<Item = usize>) -> (f64, f64) {
    let (mut sum, mut max, mut n) = (0.0, 0.0_f64, 0);
    for s in states {
        let d = a[s] - b[s];
        sum += d * d;
        max = max.max(d.abs());
        n += 1;
    }
    ((sum / f64::from(n.max(1))).sqrt(), max)
}

/// The problem of Example 5.5: one state and two actions. Action 1 ends the episode
/// with reward 0. Action 0 ends it with reward 1 with probability 0.1 and otherwise
/// stays, with reward 0. Always taking action 0 is therefore worth exactly 1.
#[derive(Clone, Debug)]
pub struct OneState {
    rng: Xoshiro256PlusPlus,
    over: bool,
}

impl OneState {
    /// The action that stays with probability 0.9.
    pub const LEFT: usize = 0;
    /// The action that ends the episode with nothing.
    pub const RIGHT: usize = 1;
}

impl Default for OneState {
    fn default() -> Self {
        Self {
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            over: true,
        }
    }
}

impl Environment for OneState {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        0
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.over = false;
        Vec::new()
    }

    fn step(&mut self, action: usize) -> Step {
        let won = action == Self::LEFT && self.rng.random_bool(0.1);
        self.over = won || action == Self::RIGHT;
        Step {
            observation: Vec::new(),
            reward: f64::from(u8::from(won)),
            terminated: self.over,
            truncated: false,
        }
    }
}

impl DiscreteActions for OneState {
    fn num_actions(&self) -> usize {
        2
    }
}

impl DiscreteStates for OneState {
    fn num_states(&self) -> usize {
        2
    }

    fn state(&self) -> usize {
        usize::from(self.over)
    }
}
