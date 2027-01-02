//! `SINDy-PI`: equations that are a ratio, `ẋ = N(x, u) / D(x, u)` (Kaheman, Kutz & Brunton, *SINDy-PI: a robust
//! algorithm for parallel implicit sparse identification of nonlinear dynamics*, 2020, doi:10.1098/rspa.2020.0279).
//!
//! [`Sindy`] only finds sums of terms. But `D ẋ - N = 0` is a sum as well, if the library also has terms
//! with the rate, such as `ẋ` and `x² ẋ`. It has the useless answer that all coefficients are 0, though. So
//! [`sindy_pi`] guesses that one of the terms with the rate is there, puts it alone on the left side, and finds the
//! others with [`stlsq`](crate::stlsq). It does that for each of them. A right guess gives few terms and a small error, and all right
//! guesses give the same equation. With a wrong one, the fit has many terms and is bad.
//!
//! The library is up to the caller, with one for `N` and one for `D`. So angles can have sines and cosines. Terms that
//! are the same as others, such as `sin² + cos²` and `1`, must not be in it. Nor does it make sense for a state whose
//! rate is another state, like a position, because then the terms with the rate are there twice.

use skeg_lab_core::linalg::{backslash, hstack};
use skeg_lab_core::{Error, Mat, Result};
use skeg_lab_dynamics::Dynamics;

use crate::{
    Sindy, monomial_exponents,
    sindy::{monomial, stlsq_with, sum, term_name},
};

/// Errors within this factor are about the same.
const ABOUT: f64 = 1.1;
/// Smaller errors only come from rounding.
const ROUNDING: f64 = 1e-8;

/// What was measured of one rate, with one row per sample.
#[derive(Clone, Debug)]
pub struct Ratios {
    /// The terms that may be in `N` (`m × p`).
    pub top: Mat,
    /// The terms that may be in `D` (`m × q`).
    pub bottom: Mat,
    /// The rate `ẋ`, `m` numbers.
    pub rate: Vec<f64>,
}

impl Ratios {
    /// `N`, and then `D` times the rate.
    fn library(&self) -> Result<Mat> {
        let m = self.rate.len();
        if self.top.nrows() != m || self.bottom.nrows() != m {
            return Err(Error::Dimension(format!(
                "sindy_pi: {m} rates, but {} rows for the top and {} for the bottom",
                self.top.nrows(),
                self.bottom.nrows()
            )));
        }
        let moving = Mat::from_fn(m, self.bottom.ncols(), |k, j| {
            self.bottom[(k, j)] * self.rate[k]
        });
        Ok(hstack(&[self.top.as_ref(), moving.as_ref()]))
    }
}

/// A rate as a ratio of two sums of library terms.
#[derive(Clone, Debug, PartialEq)]
pub struct Ratio {
    /// The coefficients of `N`.
    pub top: Vec<f64>,
    /// The coefficients of `D`. The first one that is not 0 is 1.
    pub bottom: Vec<f64>,
}

impl Ratio {
    /// Just a sum, where `D` is 1 in a library with `bottom` terms, of which the first one is 1.
    pub fn plain(top: Vec<f64>, bottom: usize) -> Self {
        let bottom = (0..bottom)
            .map(|i| if i == 0 { 1.0 } else { 0.0 })
            .collect();
        Self { top, bottom }
    }

    /// Whether `D` is only the first term.
    fn is_plain(&self) -> bool {
        self.bottom.iter().skip(1).all(|c| *c == 0.0)
    }

    /// The value for these values of the terms.
    fn at(&self, top: impl Fn(usize) -> f64, bottom: impl Fn(usize) -> f64) -> f64 {
        value(&self.top, top) / value(&self.bottom, bottom)
    }

    /// How many terms there are. A `D` that is only the first term does not count.
    pub fn nnz(&self) -> usize {
        let count = |all: &[f64]| all.iter().filter(|c| **c != 0.0).count();
        let bottom = if self.is_plain() {
            0
        } else {
            count(&self.bottom)
        };
        count(&self.top) + bottom
    }
}

/// A sum of terms with these coefficients. It does not ask for terms that are not there.
fn value(coefficients: &[f64], term: impl Fn(usize) -> f64) -> f64 {
    let used = coefficients.iter().enumerate().filter(|(_, c)| **c != 0.0);
    used.map(|(i, c)| c * term(i)).sum()
}

/// What became of one guess.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// The term of `D` that was on the left side, together with the rate.
    pub left: usize,
    /// The equation.
    pub ratio: Ratio,
    /// How far its rates are from those of the test, `‖Ẋ - Ẋ_model‖ / ‖Ẋ‖` (Eq. 3.4).
    pub error: f64,
}

/// Tries each term of `D` on the left side, fits the others to `training` with the threshold `lambda`, and checks the
/// equation with the data in `test`. There is one answer for each term of `D`, in the same order.
///
/// The one with the smallest error is the best ([`best`]). To choose `lambda` as well, call this for several of them
/// and take the best of all.
///
/// # Errors
///
/// [`Error::Dimension`] if the parts of `training` or `test` do not fit together, or if there are fewer samples than
/// terms.
pub fn sindy_pi(training: &Ratios, test: &Ratios, lambda: f64) -> Result<Vec<Candidate>> {
    let library = training.library()?;
    test.library()?;
    let (p, all) = (training.top.ncols(), library.ncols());
    if (test.top.ncols(), test.bottom.ncols()) != (p, all - p) {
        return Err(Error::Dimension(
            "sindy_pi: the test has another library than the training".into(),
        ));
    }
    if library.nrows() < all {
        return Err(Error::Dimension(format!(
            "sindy_pi: {} samples for {all} terms",
            library.nrows()
        )));
    }
    // Every fit uses columns of this library, so its small triangle R has all that the fits need.
    let small = library.qr().thin_R().to_owned();
    (p..all)
        .map(|left| {
            let others: Vec<usize> = (0..all).filter(|&j| j != left).collect();
            let theta = Mat::from_fn(all, all - 1, |i, j| small[(i, others[j])]);
            let xi = stlsq_with(
                backslash,
                theta.as_ref(),
                small.as_ref().subcols(left, 1),
                lambda,
                10,
            )?;
            let mut whole = vec![0.0; all];
            for (i, &j) in others.iter().enumerate() {
                whole[j] = xi[(i, 0)];
            }
            // left = N + D' ẋ, so N + (D' - left) ẋ = 0.
            whole[left] = -1.0;
            let (top, bottom) = whole.split_at(p);
            let first = bottom.iter().find(|c| **c != 0.0).copied().unwrap_or(-1.0);
            let ratio = Ratio {
                top: top.iter().map(|c| -c / first + 0.0).collect(),
                bottom: bottom.iter().map(|c| c / first + 0.0).collect(),
            };
            let error = error(&ratio, test);
            Ok(Candidate {
                left: left - p,
                ratio,
                error,
            })
        })
        .collect()
}

fn error(ratio: &Ratio, test: &Ratios) -> f64 {
    let (mut off, mut all) = (0.0, 0.0);
    for (k, rate) in test.rate.iter().enumerate() {
        let model = ratio.at(|i| test.top[(k, i)], |i| test.bottom[(k, i)]);
        off += (rate - model).powi(2);
        all += rate * rate;
    }
    let error = (off / all).sqrt();
    if error.is_nan() { f64::INFINITY } else { error }
}

/// The best candidate: the one with the fewest terms among those that are about as good as the one with the smallest
/// error.
///
/// The paper takes the smallest error alone. But `N` and `D` can have a common factor, such as `1 + x`, which changes
/// nothing except that there are more terms. So several equations can be equally right, and the short one is easier to
/// read.
pub fn best<'a>(
    candidates: impl IntoIterator<Item = &'a Candidate> + Clone,
) -> Option<&'a Candidate> {
    let all = candidates.clone().into_iter();
    let smallest = all.map(|c| c.error).fold(f64::INFINITY, f64::min);
    let good = (smallest * ABOUT).max(ROUNDING);
    candidates
        .into_iter()
        .filter(|c| c.error <= good)
        .min_by(|a, b| (a.ratio.nnz().cmp(&b.ratio.nnz())).then(a.error.total_cmp(&b.error)))
}

/// A model `ẋᵢ = Nᵢ(x, u) / Dᵢ(x)` of polynomials. `N` has the terms of
/// [`polynomial_library`](crate::polynomial_library) for the states and the inputs, and `D` those for the states alone,
/// as in the paper.
#[derive(Clone, Debug)]
pub struct RationalModel {
    /// One equation for each state.
    pub equations: Vec<Ratio>,
    /// The polynomial order of both libraries.
    pub order: usize,
    top: Vec<Vec<usize>>,
    bottom: Vec<Vec<usize>>,
}

impl RationalModel {
    /// A model with one equation for each state, and with `inputs` inputs, which come after the states in each
    /// monomial.
    ///
    /// # Panics
    ///
    /// If an equation does not have one coefficient for each monomial of `N` and of `D`.
    pub fn new(equations: Vec<Ratio>, inputs: usize, order: usize) -> Self {
        let n = equations.len();
        let top = monomial_exponents(n + inputs, order);
        let bottom = monomial_exponents(n, order);
        let fits = |r: &Ratio| r.top.len() == top.len() && r.bottom.len() == bottom.len();
        assert!(
            equations.iter().all(fits),
            "each equation needs one coefficient per library term"
        );
        Self {
            equations,
            order,
            top,
            bottom,
        }
    }

    /// The powers of the states, and then of the inputs, in each term of `N`.
    pub fn top_exponents(&self) -> &[Vec<usize>] {
        &self.top
    }

    /// The powers of the states in each term of `D`.
    pub fn bottom_exponents(&self) -> &[Vec<usize>] {
        &self.bottom
    }

    /// The number of terms in all equations.
    pub fn nnz(&self) -> usize {
        self.equations.iter().map(Ratio::nnz).sum()
    }

    /// The equations, one string per state, such as `x' = (0.600 - 3.000 x) / (1.000 + 3.333 x)`. `vars` are the names
    /// of the states, and then those of the inputs.
    pub fn equations(&self, vars: &[&str]) -> Vec<String> {
        let names = |all: &[Vec<usize>]| all.iter().map(|e| term_name(e, vars)).collect::<Vec<_>>();
        let (top, bottom) = (names(&self.top), names(&self.bottom));
        (self.equations.iter().enumerate())
            .map(|(j, ratio)| {
                let name = vars.get(j).copied().unwrap_or("?");
                let n = sum(ratio.top.iter().copied(), &top);
                if ratio.is_plain() {
                    format!("{name}' = {n}")
                } else {
                    let d = sum(ratio.bottom.iter().copied(), &bottom);
                    format!("{name}' = ({n}) / ({d})")
                }
            })
            .collect()
    }
}

impl From<&Sindy> for RationalModel {
    /// The same model, with 1 as each `D`.
    fn from(model: &Sindy) -> Self {
        let bottom = monomial_exponents(model.state_dim(), model.order).len();
        let equations = (0..model.state_dim())
            .map(|j| Ratio::plain(model.xi.col(j).iter().copied().collect(), bottom))
            .collect();
        Self::new(equations, model.input_dim(), model.order)
    }
}

impl Dynamics for RationalModel {
    fn state_dim(&self) -> usize {
        self.equations.len()
    }

    fn input_dim(&self) -> usize {
        self.top[0].len() - self.equations.len()
    }

    fn rhs(&self, _t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
        let n = self.state_dim();
        let value = |k: usize| if k < n { x[k] } else { u[k - n] };
        for (d, ratio) in dx.iter_mut().zip(&self.equations) {
            *d = ratio.at(
                |i| monomial(&self.top[i], value),
                |i| monomial(&self.bottom[i], value),
            );
        }
    }
}
