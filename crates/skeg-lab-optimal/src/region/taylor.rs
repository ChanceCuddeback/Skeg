//! Polynomials that agree with a model near a point.

use std::f64::consts::PI;

use nalgebra::{DMatrix, DVector};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use skeg::nalgebra::SVector;

use crate::{
    System,
    sos::{Polynomial, monomials},
};

/// The highest degree of an expansion.
const HIGHEST: usize = 7;

/// The polynomials in `(x − x₀, u − u₀)` that agree with the rates of `system` at `(x₀, u₀)` up to terms of this
/// degree (the Taylor expansion). There are `N + M` variables, first the states and then the inputs.
///
/// Away from the point, the model and the polynomials differ, and a region that is proven for the polynomials is
/// not proven for the model. Compare with [`sampled_level`](super::sampled_level), or write the model
/// exactly, with sine and cosine as variables.
///
/// The coefficients come from values of the model up to 0.7 away from the point, where it has to be smooth. They are
/// right to about 9 digits. Terms below 1e-8 times the largest one are left out.
///
/// # Panics
///
/// If the degree is above 7.
pub fn taylor<const N: usize, const M: usize>(
    system: &impl System<N, M>,
    x0: &SVector<f64, N>,
    u0: &SVector<f64, M>,
    degree: usize,
) -> Vec<Polynomial> {
    assert!(degree <= HIGHEST, "the degree must be {HIGHEST} at most");
    let n = N + M;
    let mut rng = StdRng::seed_from_u64(0);
    let mut sums = vec![Polynomial::zero(n); N];
    for k in 0..=degree {
        // Along v, the coefficient of tᵏ is the sum of c_α v^α over the monomials of degree k. Many
        // directions give the c_α by least squares.
        let powers = monomials(n, k..=k);
        let count = powers.len();
        let directions: Vec<Vec<f64>> = (0..4 * count)
            .map(|_| {
                let v = DVector::<f64>::from_fn(n, |_, _| rng.sample(StandardNormal));
                v.normalize().iter().copied().collect()
            })
            .collect();
        let matrix = DMatrix::from_fn(directions.len(), count, |row, column| {
            powers[column].at(&directions[row])
        });
        let mut values = DMatrix::zeros(directions.len(), N);
        for (row, v) in directions.iter().enumerate() {
            let rates = |t: f64| {
                let x = SVector::from_fn(|i, _| x0[i] + t * v[i]);
                let u = SVector::from_fn(|i, _| u0[i] + t * v[N + i]);
                system.f(&x, &u)
            };
            values.set_row(row, &coefficient(rates, k).transpose());
        }
        let solved = matrix
            .svd(true, true)
            .solve(&values, 1e-12)
            .expect("both sides of the decomposition were asked for");
        for (i, sum) in sums.iter_mut().enumerate() {
            let column: DVector<f64> = solved.column(i).into_owned();
            let terms = powers.iter().cloned().zip(column.iter().copied());
            *sum = &*sum + Polynomial::from_terms(n, terms);
        }
    }
    sums.into_iter().map(|p| p.without_tiny(1e-8)).collect()
}

/// The coefficient of `tᵏ` in the expansion of `f` at 0, from the polynomial of degree 15 through 16 Chebyshev points.
fn coefficient<const N: usize>(f: impl Fn(f64) -> SVector<f64, N>, k: usize) -> SVector<f64, N> {
    const POINTS: usize = 16;
    const REACH: f64 = 0.7;
    let angle = |j: usize| PI * (j as f64 + 0.5) / POINTS as f64;
    let values: [_; POINTS] = std::array::from_fn(|j| f(REACH * angle(j).cos()));
    // f = Σ aᵢ Tᵢ(t / reach), and each Tᵢ₊₁ = 2 t Tᵢ − Tᵢ₋₁ has a part with tᵏ.
    let mut sum = SVector::zeros();
    let (mut before, mut now) = ([0.0; HIGHEST + 1], [0.0; HIGHEST + 1]);
    now[0] = 1.0;
    for i in 0..POINTS {
        let mut a = SVector::zeros();
        for (j, value) in values.iter().enumerate() {
            a += value * (i as f64 * angle(j)).cos();
        }
        let share = if i == 0 { 1.0 } else { 2.0 } / POINTS as f64;
        sum += a * (share * now[k]);
        let twice = if i == 0 { 1.0 } else { 2.0 };
        let next = std::array::from_fn(|p| {
            let raised = if p > 0 { twice * now[p - 1] } else { 0.0 };
            raised - before[p]
        });
        (before, now) = (now, next);
    }
    sum / REACH.powf(k as f64)
}

#[cfg(test)]
mod tests {
    use skeg::{
        nalgebra::{Vector1, Vector2, Vector4},
        optimize::Number,
        real::Real,
    };

    use super::*;
    use crate::systems::{CartPole, VanDerPol};

    /// Every function that a model can use, in one that is smooth at the point below.
    struct Everything;

    impl System<2, 1> for Everything {
        fn rates<S: Real, T: Number<S>>(
            &self,
            x: &SVector<T, 2>,
            u: &SVector<T, 1>,
        ) -> SVector<T, 2> {
            let positive = x[0].squared() + T::constant(1.0);
            Vector2::new(
                x[1].tanh() * positive.sqrt() + (x[0] * u[0]).exp(),
                positive.ln() / positive + x[1].atan2(positive) * u[0].sin(),
            )
        }
    }

    fn check<const N: usize, const M: usize>(
        system: &impl System<N, M>,
        x0: SVector<f64, N>,
        u0: SVector<f64, M>,
    ) {
        for degree in [1, 3, 5] {
            let p = taylor(system, &x0, &u0, degree);
            let error = |step: f64| {
                let dx = SVector::<f64, N>::from_fn(|i, _| step * [0.7, -1.0, 0.4, 0.9][i]);
                let du = SVector::<f64, M>::repeat(step * 0.8);
                let at: Vec<_> = dx.iter().chain(&du).copied().collect();
                let exact = system.f(&(x0 + dx), &(u0 + du));
                (0..N).fold(0.0_f64, |e, i| e.max((p[i].at(&at) - exact[i]).abs()))
            };
            // Half the step divides the error by 2^(degree + 1).
            let order = (error(0.1) / error(0.05)).log2();
            assert!(
                (order - (degree as f64 + 1.0)).abs() < 1.1,
                "{degree}: {order}"
            );
            assert!(error(0.05) < 0.1_f64.powf(degree as f64));
        }
    }

    #[test]
    fn the_error_shrinks_with_the_power_after_the_last() {
        check(&Everything, Vector2::new(0.6, -0.4), Vector1::new(0.7));
        let upright = Vector4::new(0.0, 3.1, 0.2, 0.5);
        check(&CartPole::default(), upright, Vector1::new(1.0));
    }

    #[test]
    fn a_polynomial_is_its_own_expansion() {
        let p = taylor(
            &VanDerPol::default(),
            &Vector2::zeros(),
            &Vector1::zeros(),
            5,
        );
        let [x, y, u] = Polynomial::variables();
        let exact = u + &y - &(&x * &x) * &y - x;
        assert!((&p[1] - exact).size() < 1e-9);
        assert!((&p[0] - y).size() < 1e-9);
    }
}
