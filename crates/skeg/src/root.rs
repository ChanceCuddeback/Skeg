//! Square roots of covariances.
//!
//! A covariance is `root * root'`. Its root has half of the digits between the largest and the smallest
//! number, so that `f32` is enough where the covariance itself would need `f64`.

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::float::FloatCore;

use crate::real::{Real, real};

/// A lower triangular root of a covariance. Unlike a plain Cholesky decomposition, it takes one that is 0 in some
/// directions.
///
/// What rounding makes slightly negative counts as 0. NaN stays NaN.
pub(crate) fn root<T: Real, const N: usize>(covariance: &SMatrix<T, N, N>) -> SMatrix<T, N, N> {
    let rounding = T::epsilon() * real::<T>(N as f64);
    let mut root = SMatrix::<T, N, N>::zeros();
    for j in 0..N {
        let mut left = covariance[(j, j)];
        for k in 0..j {
            left -= root[(j, k)] * root[(j, k)];
        }
        if left <= covariance[(j, j)] * rounding {
            continue;
        }
        let pivot = ComplexField::sqrt(left);
        root[(j, j)] = pivot;
        for i in j + 1..N {
            let mut sum = covariance[(i, j)];
            for k in 0..j {
                sum -= root[(i, k)] * root[(j, k)];
            }
            root[(i, j)] = sum / pivot;
        }
    }
    root
}

/// `a * b`, without the zeros of `b`, like those above the diagonal of a root.
pub(crate) fn product<T: Real, const N: usize, const M: usize, const K: usize>(
    a: &SMatrix<T, N, M>,
    b: &SMatrix<T, M, K>,
) -> SMatrix<T, N, K> {
    let mut product = SMatrix::<T, N, K>::zeros();
    add(&mut product, a, b);
    product
}

/// `sum += a * b`, without the zeros of `b`.
pub(crate) fn add<T: Real, const N: usize, const M: usize, const K: usize>(
    sum: &mut SMatrix<T, N, K>,
    a: &SMatrix<T, N, M>,
    b: &SMatrix<T, M, K>,
) {
    for (sum, times) in sum.data.0.iter_mut().zip(&b.data.0) {
        for (column, &times) in a.data.0.iter().zip(times) {
            if times != T::zero() {
                for i in 0..N {
                    sum[i] += column[i] * times;
                }
            }
        }
    }
}

/// `root * root'`, for a lower triangular root.
pub(crate) fn square<T: Real, const N: usize>(root: &SMatrix<T, N, N>) -> SMatrix<T, N, N> {
    let mut square = SMatrix::<T, N, N>::zeros();
    for k in 0..N {
        for j in k..N {
            let times = root[(j, k)];
            for i in j..N {
                square[(i, j)] += root[(i, k)] * times;
            }
        }
    }
    square.fill_upper_triangle_with_lower_triangle();
    square
}

/// The lower triangular root of `a * a' + b * b'`, without ever computing these squares.
///
/// It reflects the space of the columns, one row after the other, until the numbers above the diagonal are 0.
/// (These are Householder reflections.) That changes the root, but not what it is the root of.
pub(crate) fn sum<T: Real, const N: usize, const K: usize>(
    mut a: SMatrix<T, N, N>,
    mut b: SMatrix<T, N, K>,
) -> SMatrix<T, N, N> {
    for i in 0..N {
        let mut rest = T::zero();
        for k in i + 1..N {
            rest += a[(i, k)] * a[(i, k)];
        }
        for k in 0..K {
            rest += b[(i, k)] * b[(i, k)];
        }
        let first = a[(i, i)];
        // So little changes nothing but the last digit. And its square may be too small for the numbers, so that dividing by
        // it would give infinity.
        let rounding = T::epsilon() * T::epsilon();
        let smallest = <T as FloatCore>::min_positive_value() / T::epsilon();
        if rest <= first * first * rounding || rest <= smallest {
            for k in i + 1..N {
                a[(i, k)] = T::zero();
            }
            // A column can change its sign. A positive diagonal makes the root unique.
            if first < T::zero() {
                for r in i..N {
                    a[(r, i)] = -a[(r, i)];
                }
            }
            continue;
        }
        let length = ComplexField::sqrt(first * first + rest);
        // Reflects row `i` to `length` in the first place and 0 elsewhere. `first - length`, without cancellation.
        let pivot = if first > T::zero() {
            -rest / (first + length)
        } else {
            first - length
        };
        let scale = -T::one() / (length * pivot);
        for r in i + 1..N {
            let mut dot = a[(r, i)] * pivot;
            for k in i + 1..N {
                dot += a[(r, k)] * a[(i, k)];
            }
            for k in 0..K {
                dot += b[(r, k)] * b[(i, k)];
            }
            let dot = dot * scale;
            a[(r, i)] -= dot * pivot;
            for k in i + 1..N {
                let change = dot * a[(i, k)];
                a[(r, k)] -= change;
            }
            for k in 0..K {
                let change = dot * b[(i, k)];
                b[(r, k)] -= change;
            }
        }
        a[(i, i)] = length;
        for k in i + 1..N {
            a[(i, k)] = T::zero();
        }
    }
    a
}

/// What times the lower triangular `root` gives `v`. In directions in which the root is 0, so is the result.
pub(crate) fn solve<T: Real, const N: usize>(
    root: &SMatrix<T, N, N>,
    mut v: SVector<T, N>,
) -> SVector<T, N> {
    for i in 0..N {
        for k in 0..i {
            let known = root[(i, k)] * v[k];
            v[i] -= known;
        }
        v[i] = if root[(i, i)] == T::zero() {
            T::zero()
        } else {
            v[i] / root[(i, i)]
        };
    }
    v
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix3, Matrix3x2, Vector3};

    use super::*;

    const A: Matrix3<f64> = Matrix3::new(1.0, -2.0, 0.5, 0.3, 4.0, -1.0, 2.0, 0.1, -3.0);

    #[test]
    fn a_root_times_itself_is_the_covariance() {
        let covariance = A * A.transpose();
        let l = root(&covariance);
        assert!((l * l.transpose() - covariance).norm() < 1e-13);
        assert!(l.upper_triangle().map_diagonal(|x| x).norm() > 0.0);
        assert_eq!(l, l.lower_triangle());
    }

    #[test]
    fn products_are_the_same_without_the_zeros() {
        let l = root(&(A * A.transpose()));
        assert!((square(&l) - l * l.transpose()).norm() < 1e-14);
        let mut b = Matrix3x2::new(0.4, 0.0, -1.0, 2.0, 0.0, 3.0);
        for a in [A, l, l.transpose(), Matrix3::zeros(), Matrix3::identity()] {
            assert!((product(&a, &b) - a * b).norm() < 1e-14);
        }
        b[(1, 0)] = f64::NAN;
        assert!(product(&A, &b).column(0).iter().all(|x| x.is_nan()));
    }

    #[test]
    fn it_can_be_zero_in_some_directions() {
        // Only one direction, only the last number, and nothing at all.
        let one = Vector3::new(1.0, 2.0, -3.0);
        let last = Vector3::new(0.0, 0.0, 2.0);
        for v in [one, last, Vector3::zeros()] {
            let covariance = v * v.transpose();
            let l = root(&covariance);
            assert!((l * l.transpose() - covariance).norm() < 1e-13, "{l}");
        }
        assert!(
            root(&(Matrix3::identity() * f64::NAN))
                .iter()
                .any(|x| x.is_nan())
        );
    }

    #[test]
    fn a_sum_is_the_root_of_both() {
        let b = Matrix3x2::new(0.4, 0.0, -1.0, 2.0, 0.0, 3.0);
        for a in [
            A,
            -A,
            Matrix3::zeros(),
            Matrix3::identity(),
            -Matrix3::identity(),
        ] {
            for b in [b, Matrix3x2::zeros()] {
                let l = sum(a, b);
                let expected = a * a.transpose() + b * b.transpose();
                assert!((l * l.transpose() - expected).norm() < 1e-12, "{l}");
                assert_eq!(l, l.lower_triangle());
                assert!(l.diagonal().iter().all(|x| *x >= 0.0));
            }
        }
    }

    #[test]
    fn numbers_of_any_size_are_fine() {
        // In `f32`, the squares of the small ones are 0 or almost.
        for small in [1e-3, 1e-7, 1e-12, 1e-18, 1e-20, 1e-22, 1e-30, 1e-40] {
            for start in [0.0, small, 1e-3, 2.0] {
                let a = Matrix3::from_diagonal_element(start) + A.cast::<f32>() * small;
                let b = Matrix3x2::new(1.0, 2.0, -1.0, 0.5, 3.0, 1.0) * small;
                let l = sum(a, b);
                let (a, b, l) = (a.cast::<f64>(), b.cast::<f64>(), l.cast::<f64>());
                let expected = a * a.transpose() + b * b.transpose();
                let off = (l * l.transpose() - expected).norm();
                // What is below 1e-15 may be lost.
                assert!(off <= 1e-6 * expected.norm() + 1e-29, "{small} {start} {l}");
            }
        }
    }

    #[test]
    fn it_solves_what_can_be_solved() {
        let l = root(&(A * A.transpose()));
        let v = Vector3::new(1.0, -2.0, 0.5);
        assert!((solve(&l, l * v) - v).norm() < 1e-13);
        let one = Vector3::new(1.0, 2.0, -3.0);
        let l = root(&(one * one.transpose()));
        assert!((l * solve(&l, one * 0.3) - one * 0.3).norm() < 1e-13);
    }
}
