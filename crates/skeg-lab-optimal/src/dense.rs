//! The innermost loops of all solvers, and a factorization for full symmetric matrices.

use nalgebra::{DMatrix, DVector};

/// The dot product, eight numbers at a time.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    let mut sums = [0.0; 8];
    for (a, b) in a8.iter().zip(b8) {
        for k in 0..8 {
            sums[k] += a[k] * b[k];
        }
    }
    let rest: f64 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f64>() + rest
}

/// Subtracts `L (L D)ᵀ` from `target`, which is column `j` from its diagonal down.
pub(crate) fn subtract(l: &[f64], scaled: &[f64], size: usize, j: usize, target: &mut [f64]) {
    let part = |k: usize| (scaled[k * size + j], &l[k * size + j..(k + 1) * size]);
    let count = l.len() / size;
    // Four columns at a time, so that each number of the target is read and written less often.
    let fours = count - count % 4;
    for k in (0..fours).step_by(4) {
        let [(a, x), (b, y), (c, z), (d, w)] = [part(k), part(k + 1), part(k + 2), part(k + 3)];
        let all = target.iter_mut().zip(x).zip(y).zip(z).zip(w);
        for ((((t, x), y), z), w) in all {
            *t -= a * x + b * y + c * z + d * w;
        }
    }
    for k in fours..count {
        let (a, x) = part(k);
        for (t, x) in target.iter_mut().zip(x) {
            *t -= a * x;
        }
    }
}

/// `L D Lᵀ` of a symmetric matrix, without a choice of pivots.
///
/// It takes half of the work of an LU factorization. It works for matrices like `[M, B; Bᵀ, −ε]` with positive
/// definite `M`, in any order.
#[derive(Clone, Debug)]
pub(crate) struct Ldl {
    size: usize,
    /// The columns of `L` below its diagonal, and `D` on it.
    values: Vec<f64>,
}

impl Ldl {
    /// Uses the lower triangle of `matrix`.
    pub(crate) fn new(matrix: DMatrix<f64>) -> Self {
        /// Columns that are done before the rest learns about them. They have to fit into the cache.
        const PANEL: usize = 32;
        let size = matrix.nrows();
        let mut values: Vec<f64> = matrix.data.into();
        let mut scaled = vec![0.0; PANEL * size];
        for from in (0..size).step_by(PANEL) {
            let to = (from + PANEL).min(size);
            for p in from..to {
                let (done, rest) = values.split_at_mut(p * size);
                let column = &mut rest[p..size];
                subtract(&done[from * size..], &scaled, size, p, column);
                scaled[(p - from) * size + p..(p - from + 1) * size].copy_from_slice(column);
                let mut pivot = column[0];
                if pivot == 0.0 {
                    pivot = f64::MIN_POSITIVE.sqrt();
                    column[0] = pivot;
                }
                for l in &mut column[1..] {
                    *l /= pivot;
                }
            }
            let (done, rest) = values.split_at_mut(to * size);
            for (j, column) in (to..size).zip(rest.chunks_exact_mut(size)) {
                subtract(&done[from * size..], &scaled, size, j, &mut column[j..]);
            }
        }
        Self { size, values }
    }

    /// Solves for the right side `b`.
    pub(crate) fn solve(&self, b: &DVector<f64>) -> DVector<f64> {
        let mut x = b.clone();
        let x_slice = x.as_mut_slice();
        let columns = || self.values.chunks_exact(self.size.max(1)).enumerate();
        for (p, column) in columns() {
            let (done, rest) = x_slice.split_at_mut(p + 1);
            for (x, l) in rest.iter_mut().zip(&column[p + 1..]) {
                *x -= l * done[p];
            }
        }
        for (p, column) in columns().rev() {
            x_slice[p] = x_slice[p] / column[p] - dot(&column[p + 1..], &x_slice[p + 1..]);
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn it_solves_what_lu_solves() {
        assert_eq!(
            Ldl::new(DMatrix::zeros(0, 0))
                .solve(&DVector::zeros(0))
                .len(),
            0
        );
        let mut rng = StdRng::seed_from_u64(2);
        for (size, free) in [(1, 0), (5, 2), (32, 0), (33, 7), (100, 30)] {
            let mut random = |r, c| DMatrix::from_fn(r, c, |_, _| rng.random_range(-1.0..1.0_f64));
            let root = random(size, size);
            let mut matrix = DMatrix::identity(size + free, size + free) * 0.1;
            let mut corner = matrix.view_mut((0, 0), (size, size));
            corner += root.tr_mul(&root);
            for i in size..size + free {
                matrix[(i, i)] = -1e-3;
            }
            if free > 0 {
                let mut side = matrix.view_mut((size, 0), (free, size));
                side.copy_from(&random(free, size));
            }
            let b = random(size + free, 1).column(0).into_owned();
            let x = Ldl::new(matrix.clone()).solve(&b);
            matrix.fill_upper_triangle_with_lower_triangle();
            let known = matrix.lu().solve(&b).unwrap();
            assert!((x - &known).norm() <= 1e-10 * known.norm(), "{size} {free}");
        }
    }
}
