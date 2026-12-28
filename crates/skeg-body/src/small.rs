//! Products of small matrices and vectors, for plain numbers and for those that carry slopes.

use core::ops::{Div, Mul, Sub};

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{Matrix3, SMatrix, SVector, Scalar, Vector3},
    optimize::Number,
    real::{Real, real},
};

pub(crate) fn cross<S: Real, T: Number<S>>(a: &Vector3<T>, b: &Vector3<T>) -> Vector3<T> {
    Vector3::new(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
}

/// `matrix * x`.
pub(crate) fn out<S: Real, T: Number<S>>(matrix: &Matrix3<T>, x: &Vector3<T>) -> Vector3<T> {
    Vector3::from_fn(|i, _| matrix[(i, 0)] * x[0] + matrix[(i, 1)] * x[1] + matrix[(i, 2)] * x[2])
}

/// `matrix' * x`.
pub(crate) fn back<S: Real, T: Number<S>>(matrix: &Matrix3<T>, x: &Vector3<T>) -> Vector3<T> {
    Vector3::from_fn(|i, _| matrix[(0, i)] * x[0] + matrix[(1, i)] * x[1] + matrix[(2, i)] * x[2])
}

/// `matrix * x`, for a matrix that never changes.
pub(crate) fn fixed<S: Real, T: Number<S>>(matrix: &Matrix3<S>, x: &Vector3<T>) -> Vector3<T> {
    Vector3::from_fn(|i, _| x[0] * matrix[(i, 0)] + x[1] * matrix[(i, 1)] + x[2] * matrix[(i, 2)])
}

/// `a * b`.
pub(crate) fn product<S: Real, T: Number<S>>(a: &Matrix3<T>, b: &Matrix3<T>) -> Matrix3<T> {
    Matrix3::from_columns(&[0, 1, 2].map(|j| out(a, &b.column(j).into_owned())))
}

/// `turn * matrix * turn'`, for a symmetric matrix.
pub(crate) fn turned<S: Real, T: Number<S>>(turn: &Matrix3<T>, matrix: &Matrix3<T>) -> Matrix3<T> {
    let half = product(turn, matrix);
    Matrix3::from_fn(|i, j| {
        half[(i, 0)] * turn[(j, 0)] + half[(i, 1)] * turn[(j, 1)] + half[(i, 2)] * turn[(j, 2)]
    })
}

/// A symmetric matrix as `lower * diagonal(pivots) * lower'`, to solve with. (A Cholesky factorization without roots.)
#[derive(Clone, Copy, Debug)]
pub(crate) struct Factors<T, const N: usize> {
    /// Only what is below the diagonal counts.
    lower: SMatrix<T, N, N>,
    pivots: SVector<T, N>,
}

impl<T: Scalar + Copy, const N: usize> Factors<T, N> {
    /// If the matrix is not positive definite, or only because of rounding, solving gives numbers that are not finite.
    pub(crate) fn of<S: Real>(matrix: &SMatrix<T, N, N>) -> Self
    where
        T: Number<S>,
    {
        let (mut lower, mut pivots) = (*matrix, SVector::<T, N>::zeros());
        let noise = <S as FloatCore>::epsilon() * real(100.0);
        for j in 0..N {
            for i in j..N {
                let mut left = lower[(i, j)];
                for k in 0..j {
                    left -= lower[(i, k)] * lower[(j, k)] * pivots[k];
                }
                if i > j {
                    lower[(i, j)] = left / pivots[j];
                } else if left.value() > matrix[(j, j)].value() * noise {
                    pivots[j] = left;
                }
            }
        }
        Self { lower, pivots }
    }

    /// The `x` for which `matrix * x = right`. That can carry slopes even if the matrix does not.
    pub(crate) fn solve<U>(&self, right: &SVector<U, N>) -> SVector<U, N>
    where
        U: Scalar + Copy + Sub<Output = U> + Mul<T, Output = U> + Div<T, Output = U>,
    {
        let mut x = *right;
        for j in 0..N {
            for i in j + 1..N {
                x[i] = x[i] - x[j] * self.lower[(i, j)];
            }
        }
        for j in (0..N).rev() {
            x[j] = x[j] / self.pivots[j];
            for i in j + 1..N {
                x[j] = x[j] - x[i] * self.lower[(i, j)];
            }
        }
        x
    }
}
