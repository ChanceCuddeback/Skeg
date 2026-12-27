//! Products of small matrices and vectors, for plain numbers and for those that carry slopes.

use skeg::{
    nalgebra::{Matrix3, SMatrix, SVector, Vector3},
    optimize::Number,
    real::Real,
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

/// Solves `matrix * x = right` for a matrix that is symmetric and positive definite. Otherwise, the answer is not finite. (By a Cholesky
/// factorization without roots, `L D L'`.)
pub(crate) fn solve<S: Real, T: Number<S>, const N: usize>(
    matrix: &SMatrix<T, N, N>,
    right: &SVector<T, N>,
) -> SVector<T, N> {
    let (mut lower, mut pivots, mut x) = (*matrix, SVector::<T, N>::zeros(), *right);
    for j in 0..N {
        let mut pivot = lower[(j, j)];
        for k in 0..j {
            pivot -= lower[(j, k)] * lower[(j, k)] * pivots[k];
        }
        pivots[j] = pivot;
        for i in j + 1..N {
            let mut left = lower[(i, j)];
            for k in 0..j {
                left -= lower[(i, k)] * lower[(j, k)] * pivots[k];
            }
            lower[(i, j)] = left / pivot;
            let below = lower[(i, j)] * x[j];
            x[i] -= below;
        }
    }
    for j in (0..N).rev() {
        x[j] /= pivots[j];
        for i in j + 1..N {
            let above = lower[(i, j)] * x[i];
            x[j] -= above;
        }
    }
    x
}
