//! Products of small matrices and vectors, for plain numbers and for those that carry slopes.

use skeg::{
    nalgebra::{Matrix3, Vector3},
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
