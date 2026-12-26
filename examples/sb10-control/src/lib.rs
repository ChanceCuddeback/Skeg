//! Shared pieces for the Sutton & Barto Chapter 10 examples.

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_rl::control::{LinearQ, SarsaConfig, semi_gradient_sarsa};
use skeg_lab_rl::features::TileCoding;
use skeg_lab_rl::mountain_car::MountainCar;

/// Number of tilings. Step sizes are given as a fraction of `1 / TILINGS`.
pub const TILINGS: usize = 8;

/// Zero action values for the mountain car, over 8 tilings of 8 × 8 tiles.
///
/// Every step costs 1, so zero is optimistic: whatever has been tried looks worse than
/// what has not. That alone makes the car explore, and all examples use `ε = 0`.
pub fn new_values() -> LinearQ<TileCoding> {
    LinearQ::new(TileCoding::new(&MountainCar::bounds(), &[8, 8], TILINGS), 3)
}

/// Greedy SARSA without a discount, with step size `alpha / TILINGS`.
pub fn settings(n: usize, alpha: f64) -> SarsaConfig {
    SarsaConfig {
        n,
        alpha: alpha / TILINGS as f64,
        gamma: 1.0,
        epsilon: 0.0,
    }
}

/// Steps per episode for the first `episodes` episodes, averaged over `runs` runs.
pub fn learning_curve(n: usize, alpha: f64, episodes: usize, runs: u64) -> Vec<f64> {
    let cfg = settings(n, alpha);
    let mut mean = vec![0.0; episodes];
    for run in 0..runs {
        let mut env = MountainCar::default();
        let mut q = new_values();
        let mut rng = StdRng::seed_from_u64(run);
        for m in &mut mean {
            let summary = semi_gradient_sarsa(&mut env, &mut q, &cfg, &mut rng);
            *m += summary.length as f64 / runs as f64;
        }
    }
    mean
}

/// The mean of a slice.
pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}
