//! Shared pieces for the robust, stochastic and output-feedback control, and identification examples.

use rand::{Rng, RngExt};
use skeg::nalgebra::{Complex, DMatrix, SMatrix};
use skeg_lab_optimal::robust::{Cost, Disturbed};

/// A number from the standard normal distribution (Box and Muller).
pub fn normal(rng: &mut impl Rng) -> f64 {
    let (u, v): (f64, f64) = (rng.random(), rng.random());
    // 1 − u is never 0.
    (-2.0 * (1.0 - u).ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// The gain from a disturbance to the root of the cost at each frequency, for a system in continuous time with `u = −K x`: the largest
/// singular value of the transfer function.
///
/// # Panics
///
/// If the closed loop has a pole at one of the frequencies.
pub fn amplification<const N: usize, const M: usize, const W: usize>(
    system: &Disturbed<N, M, W>,
    cost: &Cost<N, M>,
    gain: &SMatrix<f64, M, N>,
    omega: &[f64],
) -> Vec<f64> {
    let complex = |x: f64| Complex::new(x, 0.0);
    let closed = system.closed(gain);
    let paid = cost.with_gain(gain);
    omega
        .iter()
        .map(|&w| {
            let left = DMatrix::from_fn(N, N, |i, j| {
                Complex::new(-closed[(i, j)], if i == j { w } else { 0.0 })
            });
            let push = DMatrix::from_fn(N, W, |i, j| complex(system.g[(i, j)]));
            let x = left.lu().solve(&push).expect("no pole at this frequency");
            let paid = DMatrix::from_fn(N, N, |i, j| complex(paid[(i, j)]));
            let square = x.adjoint() * paid * &x;
            square.symmetric_eigenvalues().max().sqrt()
        })
        .collect()
}
