//! Hands designs over to [`skeg`], which runs on small chips.
//!
//! Here, matrices have any size and live on the heap. There, the size is part of the type, and numbers
//! are usually `f32`.
//!
//! ```
//! use skeg_lab::{Mat, chip, control::{StateSpace, c2d}};
//!
//! let a = Mat::from_fn(2, 2, |i, j| if (i, j) == (0, 1) { 1.0 } else { 0.0 });
//! let b = Mat::from_fn(2, 1, |i, _| i as f64);
//! let sampled = c2d(&StateSpace::full_state(a, b)?, 0.01);
//!
//! let transition: skeg::nalgebra::Matrix2<f32> = chip::matrix(sampled.a.as_ref())?;
//! assert_eq!(transition[(0, 1)], 0.01);
//! # Ok::<(), skeg_lab::Error>(())
//! ```

pub use skeg;

use skeg::{
    nalgebra::{SMatrix, convert},
    polynomial::PolynomialModel,
    real::Real,
};

use crate::{Error, MatRef, Result, dynamics::Dynamics, sysid::Sindy};

/// The same matrix with a fixed size, rounded to `T`.
///
/// # Errors
///
/// [`Error::Dimension`] if `m` is not `R` by `C`.
pub fn matrix<T: Real, const R: usize, const C: usize>(m: MatRef<'_>) -> Result<SMatrix<T, R, C>> {
    if (m.nrows(), m.ncols()) != (R, C) {
        return Err(Error::Dimension(format!(
            "chip::matrix: got {}x{}, expected {R}x{C}",
            m.nrows(),
            m.ncols()
        )));
    }
    Ok(SMatrix::from_fn(|i, j| convert(m[(i, j)])))
}

/// A model that was found in data, with only the terms that have a coefficient.
///
/// `N` is the number of states and `P` that of the terms. [`terms`] says how large `P` has to be.
///
/// # Errors
///
/// [`Error::Dimension`] if `N` or `P` do not fit the model, or if it has inputs: a [`PolynomialModel`] has none.
pub fn polynomial<T: Real, const N: usize, const P: usize>(
    model: &Sindy,
) -> Result<PolynomialModel<T, N, P>> {
    if model.input_dim() > 0 {
        return Err(Error::Dimension(format!(
            "chip::polynomial: the model has {} inputs, expected none",
            model.input_dim()
        )));
    }
    let rows: Vec<usize> = used(model).collect();
    if (rows.len(), model.xi.ncols()) != (P, N) {
        return Err(Error::Dimension(format!(
            "chip::polynomial: the model has {} terms and {} states, expected {P} and {N}",
            rows.len(),
            model.xi.ncols()
        )));
    }
    let powers = std::array::from_fn(|k| {
        // Not more than the degree of the library, which is small.
        std::array::from_fn(|j| model.exponents()[rows[k]][j] as u8)
    });
    let coefficients = SMatrix::from_fn(|k, j| convert(model.xi[(rows[k], j)]));
    Ok(PolynomialModel::new(powers, coefficients))
}

/// How many terms of a model have a coefficient.
#[must_use]
pub fn terms(model: &Sindy) -> usize {
    used(model).count()
}

fn used(model: &Sindy) -> impl Iterator<Item = usize> {
    (0..model.xi.nrows()).filter(|&i| model.xi.row(i).iter().any(|&c| c != 0.0))
}
