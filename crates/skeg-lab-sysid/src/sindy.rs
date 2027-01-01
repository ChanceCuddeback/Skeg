//! Sparse identification of nonlinear dynamics, `SINDy` (Sec. 7.3).
//!
//! Given samples of a state `x(t) ∈ ℝⁿ` and its time derivative, `SINDy` writes
//! `Ẋ = Θ(X) Ξ`, where each column of the library `Θ(X)` is a candidate term (here,
//! monomials up to a given degree) evaluated at every sample, and finds a sparse
//! coefficient matrix `Ξ` by sequentially thresholded least squares (Code 7.1).
//!
//! Following the crate's convention, the state and derivative data are passed as
//! **snapshot matrices** (`n × m`, one column per sample); the library `Θ` itself has
//! one row per sample (`m × p`), as in the book.
//!
//! # With inputs (`SINDYc`)
//!
//! [`Sindy::fit_with_inputs`] is `SINDy` with control (Brunton, Proctor & Kutz, *Sparse
//! Identification of Nonlinear Dynamics with Control*, 2016, arXiv:1605.06682). The
//! inputs `u` go into the library next to the states, so that it also has terms such as
//! `u`, `u²` and `x u`: `Ẋ = Θ(X, U) Ξ`. The rest is the same. Without the inputs, the fit
//! would blame the states for what the inputs did.
//!
//! **An input that only depends on the state cannot be told apart from the system.** With
//! `u = k(x)`, the library has the same column twice, and the coefficients mean nothing
//! ([`cond`](skeg_lab_core::linalg::cond) of the library shows it). So while the data are
//! recorded, add something else to the input, such as noise or a kick now and then. The
//! feedback itself can be found with [`stlsq`] on a library of the states alone, with the
//! inputs in place of the derivatives.

use skeg_lab_core::linalg::{solve_lstsq, vstack};
use skeg_lab_core::{Error, Mat, MatRef, Result};
use skeg_lab_dynamics::Dynamics;

/// Exponent tuples of every monomial in `n` variables of total degree `0..=order`, in
/// the order of the book's `poolData`: the constant, then degree 1 (`x₁ … xₙ`),
/// degree 2 (`xᵢ xⱼ`, `i ≤ j`), and so on, each degree in lexicographic order.
pub fn monomial_exponents(n: usize, order: usize) -> Vec<Vec<usize>> {
    fn rec(n: usize, start: usize, left: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if left == 0 {
            let mut e = vec![0; n];
            for &i in cur.iter() {
                e[i] += 1;
            }
            out.push(e);
            return;
        }
        for i in start..n {
            cur.push(i);
            rec(n, i, left - 1, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    for degree in 0..=order {
        rec(n, 0, degree, &mut Vec::new(), &mut out);
    }
    out
}

/// Readable names of the library terms, such as `1`, `x`, `x y`, `z^2`, given one name
/// per state variable.
pub fn term_names(vars: &[&str], order: usize) -> Vec<String> {
    monomial_exponents(vars.len(), order)
        .iter()
        .map(|e| term_name(e, vars))
        .collect()
}

/// The name of the monomial with these powers. A variable without a name is a `?`.
pub(crate) fn term_name(exponents: &[usize], vars: &[&str]) -> String {
    let parts: Vec<String> = exponents
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p > 0)
        .map(|(i, &p)| {
            let v = vars.get(i).copied().unwrap_or("?");
            if p == 1 {
                v.to_string()
            } else {
                format!("{v}^{p}")
            }
        })
        .collect();
    if parts.is_empty() {
        "1".into()
    } else {
        parts.join(" ")
    }
}

/// A sum of terms with these coefficients, without those that are 0.
pub(crate) fn sum(coefficients: impl Iterator<Item = f64>, names: &[String]) -> String {
    let terms: Vec<String> = coefficients
        .zip(names)
        .filter(|(c, _)| *c != 0.0)
        .map(|(c, name)| {
            if name == "1" {
                format!("{c:.3}")
            } else {
                format!("{c:.3} {name}")
            }
        })
        .collect();
    if terms.is_empty() {
        "0".into()
    } else {
        terms.join(" + ").replace("+ -", "- ")
    }
}

/// Polynomial library `Θ(X)` (`m × p`) for snapshots `x` (`n × m`), with every
/// monomial up to degree `order` (columns in [`monomial_exponents`] order).
pub fn polynomial_library(x: MatRef<'_>, order: usize) -> Mat {
    let exps = monomial_exponents(x.nrows(), order);
    Mat::from_fn(x.ncols(), exps.len(), |k, j| {
        monomial(&exps[j], |i| x[(i, k)])
    })
}

pub(crate) fn monomial(exponents: &[usize], x: impl Fn(usize) -> f64) -> f64 {
    exponents
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p > 0)
        .map(|(i, &p)| x(i).powi(i32::try_from(p).unwrap_or(i32::MAX)))
        .product()
}

/// Sequentially thresholded least squares (Code 7.1): starting from the least-squares
/// fit of `Θ Ξ = Ẋ`, repeatedly zero every coefficient with `|Ξᵢⱼ| < λ` and refit each
/// column on its remaining terms, `iterations` times (the book uses 10).
///
/// `theta` is `m × p` and `dxdt` is `m × n` (one row per sample); returns `Ξ`
/// (`p × n`).
///
/// # Errors
///
/// [`Error::Dimension`] if `theta` and `dxdt` have different numbers of rows, or
/// fewer rows than `theta` has columns.
pub fn stlsq(theta: MatRef<'_>, dxdt: MatRef<'_>, lambda: f64, iterations: usize) -> Result<Mat> {
    stlsq_with(solve_lstsq, theta, dxdt, lambda, iterations)
}

/// [`stlsq`] with another way to solve the least-squares problems.
pub(crate) fn stlsq_with(
    solve: impl Fn(MatRef<'_>, MatRef<'_>) -> Mat,
    theta: MatRef<'_>,
    dxdt: MatRef<'_>,
    lambda: f64,
    iterations: usize,
) -> Result<Mat> {
    let (m, p) = (theta.nrows(), theta.ncols());
    if dxdt.nrows() != m || m < p {
        return Err(Error::Dimension(format!(
            "stlsq: Θ is {m}x{p} and Ẋ has {} rows (need equal rows, at least {p})",
            dxdt.nrows()
        )));
    }
    let n = dxdt.ncols();
    let mut xi = solve(theta, dxdt);
    for _ in 0..iterations {
        for j in 0..n {
            let big: Vec<usize> = (0..p).filter(|&i| xi[(i, j)].abs() >= lambda).collect();
            for i in 0..p {
                if xi[(i, j)].abs() < lambda {
                    xi[(i, j)] = 0.0;
                }
            }
            if big.is_empty() {
                continue;
            }
            let sub = Mat::from_fn(m, big.len(), |k, c| theta[(k, big[c])]);
            let coef = solve(sub.as_ref(), dxdt.subcols(j, 1));
            for (c, &i) in big.iter().enumerate() {
                xi[(i, j)] = coef[(c, 0)];
            }
        }
    }
    Ok(xi)
}

/// An identified polynomial model `ẋ = Ξᵀ θ(x)`, or `ẋ = Ξᵀ θ(x, u)` with inputs.
#[derive(Clone, Debug)]
pub struct Sindy {
    /// Coefficients `Ξ` (`p × n`): row `i` belongs to library term `i`, column `j` to
    /// `ẋⱼ`.
    pub xi: Mat,
    /// Polynomial degree of the library.
    pub order: usize,
    /// For each term, the powers of the states and then those of the inputs.
    exponents: Vec<Vec<usize>>,
}

impl Sindy {
    /// Fit a model to snapshots `x` and derivatives `dxdt` (both `n × m`) with a
    /// polynomial library up to degree `order` and threshold `lambda` (10 iterations,
    /// as in Code 7.1).
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] if `x` and `dxdt` differ in shape or there are fewer
    /// samples than library terms.
    pub fn fit(x: MatRef<'_>, dxdt: MatRef<'_>, order: usize, lambda: f64) -> Result<Self> {
        let none = Mat::zeros(0, x.ncols());
        Self::fit_with_inputs(x, none.as_ref(), dxdt, order, lambda)
    }

    /// Fit a model with inputs (`SINDYc`) to snapshots `x` (`n × m`), the inputs `u`
    /// (`q × m`) at the same times, and derivatives `dxdt` (`n × m`). The library has every
    /// monomial of the states and the inputs up to degree `order`.
    ///
    /// The inputs must not be a function of the states alone: see the
    /// [module](self#with-inputs-sindyc).
    ///
    /// ```
    /// use skeg_lab_core::Mat;
    /// use skeg_lab_sysid::Sindy;
    ///
    /// // x' = -2 x + 3 u
    /// let x = Mat::from_fn(1, 50, |_, k| (0.3 * k as f64).sin());
    /// let u = Mat::from_fn(1, 50, |_, k| (0.7 * k as f64).cos());
    /// let dx = Mat::from_fn(1, 50, |_, k| -2.0 * x[(0, k)] + 3.0 * u[(0, k)]);
    /// let model = Sindy::fit_with_inputs(x.as_ref(), u.as_ref(), dx.as_ref(), 2, 0.1)?;
    /// assert_eq!(model.equations(&["x", "u"]), ["x' = -2.000 x + 3.000 u"]);
    /// # Ok::<(), skeg_lab_core::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Dimension`] if `x` and `dxdt` differ in shape, `u` has another number of
    /// samples, or there are fewer samples than library terms.
    pub fn fit_with_inputs(
        x: MatRef<'_>,
        u: MatRef<'_>,
        dxdt: MatRef<'_>,
        order: usize,
        lambda: f64,
    ) -> Result<Self> {
        if x.nrows() != dxdt.nrows() || x.ncols() != dxdt.ncols() {
            return Err(Error::Dimension(
                "sindy: x and dxdt must have the same shape".into(),
            ));
        }
        if u.ncols() != x.ncols() {
            return Err(Error::Dimension(format!(
                "sindy: {} samples of x, but {} of u",
                x.ncols(),
                u.ncols()
            )));
        }
        let theta = polynomial_library(vstack(&[x, u]).as_ref(), order);
        let xi = stlsq(theta.as_ref(), dxdt.transpose(), lambda, 10)?;
        Ok(Self::from_coefficients_with_inputs(xi, u.nrows(), order))
    }

    /// A model from known coefficients `Ξ` (`p × n`, rows in [`monomial_exponents`]
    /// order).
    ///
    /// # Panics
    ///
    /// If `xi` does not have one row per monomial of `xi.ncols()` variables up to
    /// degree `order`.
    pub fn from_coefficients(xi: Mat, order: usize) -> Self {
        Self::from_coefficients_with_inputs(xi, 0, order)
    }

    /// The same for a model with `inputs` inputs, which come after the states in each
    /// monomial.
    ///
    /// # Panics
    ///
    /// If `xi` does not have one row per monomial of `xi.ncols() + inputs` variables up to
    /// degree `order`.
    pub fn from_coefficients_with_inputs(xi: Mat, inputs: usize, order: usize) -> Self {
        let exponents = monomial_exponents(xi.ncols() + inputs, order);
        assert_eq!(
            xi.nrows(),
            exponents.len(),
            "Ξ needs one row per library term"
        );
        Self {
            xi,
            order,
            exponents,
        }
    }

    /// The powers of the states, and then of the inputs, in each library term, in the order
    /// of the rows of `xi`.
    pub fn exponents(&self) -> &[Vec<usize>] {
        &self.exponents
    }

    /// Number of nonzero coefficients.
    pub fn nnz(&self) -> usize {
        (0..self.xi.ncols())
            .flat_map(|j| self.xi.col(j).iter().copied().collect::<Vec<_>>())
            .filter(|&v| v != 0.0)
            .count()
    }

    /// The identified equations, one string per state, such as
    /// `x' = -10.000 x + 10.000 y`. `vars` are the names of the states, and then those of
    /// the inputs.
    pub fn equations(&self, vars: &[&str]) -> Vec<String> {
        let names: Vec<String> = self.exponents.iter().map(|e| term_name(e, vars)).collect();
        (0..self.xi.ncols())
            .map(|j| {
                let name = vars.get(j).copied().unwrap_or("?");
                format!("{name}' = {}", sum(self.xi.col(j).iter().copied(), &names))
            })
            .collect()
    }
}

impl Dynamics for Sindy {
    fn state_dim(&self) -> usize {
        self.xi.ncols()
    }

    fn input_dim(&self) -> usize {
        self.exponents[0].len() - self.xi.ncols()
    }

    fn rhs(&self, _t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
        let n = self.state_dim();
        dx.fill(0.0);
        for (i, e) in self.exponents.iter().enumerate() {
            let term = monomial(e, |k| if k < n { x[k] } else { u[k - n] });
            for (j, d) in dx.iter_mut().enumerate() {
                *d += self.xi[(i, j)] * term;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skeg_lab_dynamics::{rk4, systems::Lorenz};

    #[test]
    fn library_matches_pool_data_order() {
        let names = term_names(&["x", "y", "z"], 3);
        assert_eq!(names.len(), 20);
        assert_eq!(&names[..5], &["1", "x", "y", "z", "x^2"]);
        assert_eq!(names[5], "x y");
        assert_eq!(names[9], "z^2");
        assert_eq!(names[10], "x^3");
        assert_eq!(names[19], "z^3");
        let x = Mat::from_fn(2, 1, |i, _| [2.0, 3.0][i]);
        let theta = polynomial_library(x.as_ref(), 2);
        let want = [1.0, 2.0, 3.0, 4.0, 6.0, 9.0];
        for (j, w) in want.iter().enumerate() {
            assert!((theta[(0, j)] - w).abs() < 1e-15);
        }
    }

    /// With exact derivatives, `SINDy` recovers the Lorenz equations exactly and its
    /// model reproduces the vector field.
    #[test]
    fn identifies_lorenz() {
        let sys = Lorenz::default();
        let traj = rk4(&sys, &[-8.0, 8.0, 27.0], 0.01, 1000);
        let x = traj.snapshots();
        let mut dx = Mat::zeros(3, x.ncols());
        let mut buf = [0.0; 3];
        for k in 0..x.ncols() {
            let xk: Vec<f64> = x.col(k).iter().copied().collect();
            sys.rhs(0.0, &xk, &[], &mut buf);
            for i in 0..3 {
                dx[(i, k)] = buf[i];
            }
        }
        let model = Sindy::fit(x.as_ref(), dx.as_ref(), 3, 0.025).unwrap();
        assert_eq!(model.nnz(), 7);
        let eq = model.equations(&["x", "y", "z"]);
        assert_eq!(eq[0], "x' = -10.000 x + 10.000 y");
        assert_eq!(eq[2], "z' = -2.667 z + 1.000 x y");
        let mut got = [0.0; 3];
        let p = [1.0, -2.0, 30.0];
        model.rhs(0.0, &p, &[], &mut got);
        sys.rhs(0.0, &p, &[], &mut buf);
        for i in 0..3 {
            assert!((got[i] - buf[i]).abs() < 1e-9, "{got:?} vs {buf:?}");
        }
    }

    #[test]
    fn names_stay_with_their_terms_if_there_are_too_many_or_too_few() {
        // x' = 2 y^2 and y' = 0 in the library 1, x, y, x^2, x y, y^2.
        let mut xi = Mat::zeros(6, 2);
        xi[(5, 0)] = 2.0;
        let model = Sindy::from_coefficients(xi, 2);
        assert_eq!(model.equations(&["x", "y", "u"])[0], "x' = 2.000 y^2");
        assert_eq!(model.equations(&["x"])[0], "x' = 2.000 ?^2");
    }

    #[test]
    fn threshold_zeroes_everything_when_large() {
        let theta = Mat::from_fn(10, 2, |i, j| ((i + 1) as f64).powf(j as f64));
        let y = Mat::from_fn(10, 1, |i, _| 0.01 * (i as f64));
        let xi = stlsq(theta.as_ref(), y.as_ref(), 1.0, 10).unwrap();
        assert!(xi.col(0).iter().all(|&v| v == 0.0));
        assert!(stlsq(theta.as_ref(), Mat::zeros(9, 1).as_ref(), 0.1, 1).is_err());
    }
}
