//! Linear systems: the Lyapunov equation, and one quadratic function for many systems at once.

use nalgebra::DMatrix;
use skeg::nalgebra::SMatrix;
use skeg_lab_control::lyap;
use skeg_lab_core::Mat;

use crate::sdp::{Sdp, Solution, Sum, Unknown};

/// The `P` for which `V = xᵀ P x` falls by `xᵀ Q x` along `ẋ = A x`: the solution of `Aᵀ P + P A + Q = 0`.
/// `None` if `A` has an eigenvalue whose real part is not negative.
pub fn lyapunov_matrix<const N: usize>(
    a: &SMatrix<f64, N, N>,
    q: &SMatrix<f64, N, N>,
) -> Option<SMatrix<f64, N, N>> {
    let transposed = Mat::from_fn(N, N, |i, j| a[(j, i)]);
    let q = Mat::from_fn(N, N, |i, j| q[(i, j)]);
    let p = lyap(transposed.as_ref(), q.as_ref()).ok()?;
    Some(SMatrix::from_fn(|i, j| p[(i, j)]))
}

/// One `P` for which `xᵀ P x` falls along `ẋ = A x` for each of these `A`, or `None` if the solver finds none.
///
/// It then also falls for every mixture `Σ βᵢ Aᵢ` with weights that are not negative, even if the weights change while the
/// system moves. So the corners are all that has to be checked for a model with uncertain numbers in it.
/// The answer is the `P ⪰ 1` with `Aᵀ P + P A ⪯ −1` that has the smallest trace, and it is checked with a margin for
/// rounding.
///
/// "None" does not mean that a system is unstable: some stable families have no common quadratic function.
pub fn common_lyapunov<const N: usize>(
    systems: &[SMatrix<f64, N, N>],
) -> Option<SMatrix<f64, N, N>> {
    let mut sdp = Sdp::new();
    // P = X + 1
    let x = sdp.block(N);
    for a in systems {
        let slack = sdp.block(N);
        for i in 0..N {
            for j in i..N {
                // −(Aᵀ P + P A)ᵢⱼ − 1ᵢⱼ = slackᵢⱼ
                let mut sum: Sum = vec![(Unknown::Entry(slack, i, j), 1.0)];
                for k in 0..N {
                    sum.push((Unknown::Entry(x, k, j), a[(k, i)]));
                    sum.push((Unknown::Entry(x, i, k), a[(k, j)]));
                }
                sdp.equal(sum, -a[(j, i)] - a[(i, j)] - f64::from(u8::from(i == j)));
            }
        }
    }
    sdp.minimize((0..N).map(|i| (Unknown::Entry(x, i, i), 1.0)).collect());
    let solution = sdp.solve().ok()?;
    let p = symmetric_block(&solution, x) + SMatrix::identity();
    let falls = |a: &SMatrix<f64, N, N>| is_positive(&-(a.transpose() * p + p * a));
    (is_positive(&p) && systems.iter().all(falls)).then_some(p)
}

/// A gain `K` and a `P` such that `u = −K x` makes `xᵀ P x` fall for each of these `(A, B)`, or `None` if the solver finds
/// none.
///
/// The product of `K` and `P` in the condition is not convex. With `Q = P⁻¹` and `Y = K Q` as unknowns
/// it is: `A Q + Q Aᵀ − B Y − Yᵀ Bᵀ ⪯ −1`, `Q ⪰ 1`. Among these it takes the one with the smallest `tr Q + tr K Q Kᵀ`, so that the
/// gain does not grow without end, and checks the result with a margin for rounding.
pub fn common_feedback<const N: usize, const M: usize>(
    systems: &[(SMatrix<f64, N, N>, SMatrix<f64, N, M>)],
) -> Option<(SMatrix<f64, M, N>, SMatrix<f64, N, N>)> {
    let mut sdp = Sdp::new();
    // X = Q − 1, and Z = [W, Y; Yᵀ, Q] ⪰ 0, which says W ⪰ Y Q⁻¹ Yᵀ = K Q Kᵀ.
    let x = sdp.block(N);
    let z = sdp.block(M + N);
    for i in 0..N {
        for j in i..N {
            let sum = vec![
                (Unknown::Entry(z, M + i, M + j), 1.0),
                (Unknown::Entry(x, i, j), -1.0),
            ];
            sdp.equal(sum, f64::from(u8::from(i == j)));
        }
    }
    for (a, b) in systems {
        let slack = sdp.block(N);
        for i in 0..N {
            for j in i..N {
                let mut sum: Sum = vec![(Unknown::Entry(slack, i, j), 1.0)];
                for k in 0..N {
                    sum.push((Unknown::Entry(z, M + k, M + j), a[(i, k)]));
                    sum.push((Unknown::Entry(z, M + i, M + k), a[(j, k)]));
                }
                for k in 0..M {
                    sum.push((Unknown::Entry(z, k, M + j), -b[(i, k)]));
                    sum.push((Unknown::Entry(z, k, M + i), -b[(j, k)]));
                }
                sdp.equal(sum, -f64::from(u8::from(i == j)));
            }
        }
    }
    let trace = (0..M + N).map(|i| (Unknown::Entry(z, i, i), 1.0));
    sdp.minimize(trace.collect());
    let solution = sdp.solve().ok()?;
    let q = symmetric_block::<N>(&solution, x) + SMatrix::identity();
    let y = SMatrix::<f64, M, N>::from_fn(|i, j| solution.blocks[z][(i, M + j)]);
    let p = q.cholesky()?.inverse();
    let p = (p + p.transpose()) * 0.5;
    let gain = y * p;
    let falls = |(a, b): &(SMatrix<f64, N, N>, SMatrix<f64, N, M>)| {
        let closed = a - b * gain;
        is_positive(&-(closed.transpose() * p + p * closed))
    };
    (is_positive(&p) && systems.iter().all(falls)).then_some((gain, p))
}

fn symmetric_block<const N: usize>(solution: &Solution, block: usize) -> SMatrix<f64, N, N> {
    let x: &DMatrix<f64> = &solution.blocks[block];
    SMatrix::from_fn(|i, j| 0.5 * (x[(i, j)] + x[(j, i)]))
}

/// Whether a symmetric matrix has positive eigenvalues only, with a margin for rounding.
fn is_positive<const N: usize>(m: &SMatrix<f64, N, N>) -> bool {
    let margin = 100.0 * N as f64 * f64::EPSILON * m.norm();
    (m - SMatrix::identity() * margin).cholesky().is_some()
}

#[cfg(test)]
mod tests {
    use skeg::nalgebra::matrix;

    use super::*;

    #[test]
    fn the_lyapunov_equation_has_the_right_side_transposed() {
        let a = matrix![-1.0, 3.0; 0.0, -2.0];
        let q = matrix![1.0, 0.2; 0.2, 2.0];
        let p = lyapunov_matrix(&a, &q).unwrap();
        assert!((a.transpose() * p + p * a + q).amax() < 1e-12);
        assert!(lyapunov_matrix(&-a, &q).is_none());
    }

    #[test]
    fn a_family_can_be_stable_one_by_one_and_not_together() {
        // Both have the eigenvalues −1 ± i√10, but switching between them at the right moments diverges.
        let one = matrix![-1.0, 10.0; -1.0, -1.0];
        let other = matrix![-1.0, 1.0; -10.0, -1.0];
        assert!(common_lyapunov(&[one]).is_some() && common_lyapunov(&[other]).is_some());
        assert_eq!(common_lyapunov(&[one, other]), None);
    }

    #[test]
    fn one_gain_for_two_motors() {
        // A pendulum that falls over, with a motor that has between half and all of its strength.
        let a = matrix![0.0, 1.0; 9.81, 0.0];
        let systems = [(a, matrix![0.0; 1.0]), (a, matrix![0.0; 0.5])];
        let (gain, p) = common_feedback(&systems).unwrap();
        assert!(p.cholesky().is_some());
        for (a, b) in systems {
            let eigenvalues = (a - b * gain).complex_eigenvalues();
            assert!(eigenvalues.iter().all(|l| l.re < 0.0), "{eigenvalues}");
        }
        // Without any input there is no way.
        assert!(common_feedback(&[(a, matrix![0.0; 0.0])]).is_none());
    }
}
