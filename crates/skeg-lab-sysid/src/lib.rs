//! System identification (Brunton & Kutz, Ch. 7 and 9).
//!
//! * [`hankel`]: block-Hankel matrices for delay embedding, HAVOK and ERA.
//! * [`shift_pair`]: split snapshots into `X = [x₀ … x_{m−1}]` and `X' = [x₁ … x_m]`.
//! * [`dmd`](mod@dmd): exact dynamic mode decomposition ([`dmd()`]) (Sec. 7.2).
//! * [`sindy`]: sparse identification of nonlinear dynamics: polynomial libraries,
//!   sequentially thresholded least squares ([`stlsq`]) and the identified model
//!   ([`Sindy`]), which can be integrated like any other system (Sec. 7.3).
//! * [`sindy_pi`](mod@sindy_pi): the same for equations that are a ratio of two sums.
//! * [`koopman`]: extended DMD ([`edmd`]), a finite-dimensional Koopman fit on a
//!   dictionary of observables (Secs 7.4–7.5).
//! * [`havok`](mod@havok): the Hankel alternative view of Koopman ([`havok()`]), a
//!   linear model on delay coordinates forced by the last one (Sec. 7.5).
//! * [`era`](mod@era): the eigensystem realization algorithm ([`era()`]) and
//!   observer/Kalman filter identification ([`okid`]) (Sec. 9.3).
//!
//! Planned: DMD with control.

pub mod dmd;
pub mod era;
pub mod havok;
pub mod koopman;
pub mod sindy;
pub mod sindy_pi;

pub use dmd::{CMat, Dmd, dmd};
pub use era::{Era, era, okid};
pub use havok::{Havok, central_difference4, havok};
pub use koopman::{Edmd, edmd};
pub use sindy::{Sindy, monomial_exponents, polynomial_library, stlsq, term_names};
pub use sindy_pi::{RationalModel, sindy_pi};

use skeg_lab_core::{Mat, MatRef};

/// Hankel matrix of a scalar series with `rows` delays:
/// `H[(i, j)] = y[i + j]`, shape `rows × (len − rows + 1)`.
///
/// # Panics
///
/// If `rows` is zero or longer than `y`.
pub fn hankel(y: &[f64], rows: usize) -> Mat {
    assert!(rows >= 1 && rows <= y.len(), "rows must be in 1..=len");
    let cols = y.len() - rows + 1;
    Mat::from_fn(rows, cols, |i, j| y[i + j])
}

/// Split a snapshot matrix (states as columns) into the shifted pair `(X, X')`.
///
/// # Panics
///
/// If there are fewer than two snapshots.
pub fn shift_pair(snapshots: MatRef<'_>) -> (Mat, Mat) {
    let m = snapshots.ncols();
    assert!(m >= 2, "need at least two snapshots");
    let n = snapshots.nrows();
    (
        snapshots.submatrix(0, 0, n, m - 1).to_owned(),
        snapshots.submatrix(0, 1, n, m - 1).to_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(clippy::float_cmp, reason = "small integers are exact in f64")]
    fn hankel_layout() {
        let h = hankel(&[1.0, 2.0, 3.0, 4.0, 5.0], 3);
        assert_eq!((h.nrows(), h.ncols()), (3, 3));
        assert_eq!(h[(0, 0)], 1.0);
        assert_eq!(h[(2, 0)], 3.0);
        assert_eq!(h[(2, 2)], 5.0);
    }

    #[test]
    #[expect(clippy::float_cmp, reason = "small integers are exact in f64")]
    fn shift_pair_offsets_by_one() {
        let s = Mat::from_fn(2, 4, |i, j| (10 * i + j) as f64);
        let (x, xp) = shift_pair(s.as_ref());
        assert_eq!(x.ncols(), 3);
        assert_eq!(x[(1, 1)], 11.0);
        assert_eq!(xp[(1, 1)], 12.0);
    }
}
