//! A solver for convex quadratic programs, for problems that are planned on a computer.
//!
//! ```text
//! minimize  ½ xᵀ P x + qᵀ x    subject to    A x = b,    G x ≤ h
//! ```
//!
//! It is a primal–dual interior-point method (Mehrotra's predictor–corrector) on dense matrices: about 10 to 20
//! Newton steps whatever the problem, each of which costs the cube of its size. With `P = 0` it solves
//! linear programs. For something that has to be solved in a loop, see `skeg::optimize`.

use nalgebra::{DMatrix, DVector};

/// A convex quadratic program. Start from [`Qp::new`] and add constraints.
#[derive(Clone, Debug, PartialEq)]
pub struct Qp {
    /// `P`, symmetric and without negative eigenvalues.
    pub p: DMatrix<f64>,
    /// `q`.
    pub q: DVector<f64>,
    /// `A` of `A x = b`.
    pub a: DMatrix<f64>,
    /// `b` of `A x = b`.
    pub b: DVector<f64>,
    /// `G` of `G x ≤ h`.
    pub g: DMatrix<f64>,
    /// `h` of `G x ≤ h`.
    pub h: DVector<f64>,
}

/// The answer to a [`Qp`].
#[derive(Clone, Debug, PartialEq)]
pub struct QpSolution {
    /// The best `x`.
    pub x: DVector<f64>,
    /// `½ xᵀ P x + qᵀ x`.
    pub cost: f64,
    /// The multipliers of `A x = b`, with `P x + q + Aᵀ y + Gᵀ z = 0`.
    pub y: DVector<f64>,
    /// The multipliers of `G x ≤ h`, not negative.
    pub z: DVector<f64>,
    /// Number of Newton steps.
    pub iterations: usize,
}

/// Why a [`Qp`] has no answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "no solution: the constraints contradict each other, the cost has no lowest value, or the numbers are badly scaled"
)]
pub struct NoSolution;

impl Qp {
    /// A problem without constraints.
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    pub fn new(p: DMatrix<f64>, q: DVector<f64>) -> Self {
        let n = q.len();
        assert_eq!(p.shape(), (n, n), "P must match q");
        Self {
            p,
            q,
            a: DMatrix::zeros(0, n),
            b: DVector::zeros(0),
            g: DMatrix::zeros(0, n),
            h: DVector::zeros(0),
        }
    }

    /// A linear program: minimize `qᵀ x`.
    pub fn linear(q: DVector<f64>) -> Self {
        Self::new(DMatrix::zeros(q.len(), q.len()), q)
    }

    /// With the constraints `A x = b`, instead of earlier ones.
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    #[must_use]
    pub fn equal(mut self, a: DMatrix<f64>, b: DVector<f64>) -> Self {
        assert_eq!(a.shape(), (b.len(), self.q.len()), "A must match b and q");
        (self.a, self.b) = (a, b);
        self
    }

    /// With the constraints `G x ≤ h`, instead of earlier ones.
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    #[must_use]
    pub fn at_most(mut self, g: DMatrix<f64>, h: DVector<f64>) -> Self {
        assert_eq!(g.shape(), (h.len(), self.q.len()), "G must match h and q");
        (self.g, self.h) = (g, h);
        self
    }

    /// Solves it to about 9 digits.
    ///
    /// The rows of `A` may depend on each other as long as they do not contradict each other.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] if it does not get there.
    pub fn solve(&self) -> Result<QpSolution, NoSolution> {
        const TOLERANCE: f64 = 1e-9;
        let (n, m, k) = (self.q.len(), self.b.len(), self.h.len());
        let size = |v: &DVector<f64>| if v.is_empty() { 0.0 } else { v.amax() };
        let scale = 1.0 + size(&self.q).max(size(&self.b)).max(size(&self.h));

        let mut x = DVector::zeros(n);
        let mut y = DVector::zeros(m);
        let mut z = DVector::repeat(k, 1.0);
        let mut s = DVector::repeat(k, 1.0);
        // Start from the point that ignores the signs of s and z (all weights 1), then shift.
        if k > 0 {
            let factor = self.factor(&DVector::repeat(k, 1.0));
            let (dx, dy, dz) = self
                .newton(
                    &factor,
                    &DVector::repeat(k, 1.0),
                    &-&self.q,
                    &self.b,
                    &self.h,
                )
                .ok_or(NoSolution)?;
            let lowest = |v: &DVector<f64>| v.iter().copied().fold(f64::INFINITY, f64::min);
            s = -&dz;
            let shift = -lowest(&s);
            if shift >= -1e-8 * scale {
                s.add_scalar_mut(1.0 + shift);
            }
            z = dz;
            let shift = -lowest(&z);
            if shift >= -1e-8 * scale {
                z.add_scalar_mut(1.0 + shift);
            }
            (x, y) = (dx, dy);
        }

        for iterations in 0..100 {
            let dual = &self.p * &x + &self.q + self.a.tr_mul(&y) + self.g.tr_mul(&z);
            let primal = &self.a * &x - &self.b;
            let slack = &self.g * &x + &s - &self.h;
            let gap = if k > 0 { s.dot(&z) / k as f64 } else { 0.0 };
            let cost = 0.5 * x.dot(&(&self.p * &x)) + self.q.dot(&x);
            let error = size(&dual).max(size(&primal)).max(size(&slack));
            if !error.is_finite() {
                return Err(NoSolution);
            }
            if error < TOLERANCE * scale && gap < TOLERANCE * (1.0 + cost.abs()) {
                return Ok(QpSolution {
                    x,
                    cost,
                    y,
                    z,
                    iterations,
                });
            }

            let weights = z.component_div(&s);
            let factor = self.factor(&weights);
            // `complementarity` is what s ∘ z has to change by.
            let step = |complementarity: &DVector<f64>| {
                let shifted = -&slack - complementarity.component_div(&z);
                let (dx, dy, dz) = self.newton(&factor, &weights, &-&dual, &-&primal, &shifted)?;
                let ds = (complementarity - s.component_mul(&dz)).component_div(&z);
                Some((dx, dy, dz, ds))
            };
            let products = s.component_mul(&z);
            let (_, _, dz, ds) = step(&-&products).ok_or(NoSolution)?;
            let affine = longest(&s, &ds).min(longest(&z, &dz)).min(1.0);
            let ahead = (&s + &ds * affine).dot(&(&z + &dz * affine)) / (k.max(1)) as f64;
            let center = if gap > 0.0 {
                (ahead / gap).powi(3) * gap
            } else {
                0.0
            };
            let target = (-products - ds.component_mul(&dz)).add_scalar(center);
            let (dx, dy, dz, ds) = step(&target).ok_or(NoSolution)?;
            let length = (0.99 * longest(&s, &ds).min(longest(&z, &dz))).min(1.0);
            x += dx * length;
            y += dy * length;
            z += dz * length;
            s += ds * length;
        }
        Err(NoSolution)
    }

    /// Factors `[P + Gᵀ W G, Aᵀ; A, 0]`, with a trace of regularization on the diagonal.
    fn factor(&self, weights: &DVector<f64>) -> Factor {
        let (n, m) = (self.q.len(), self.b.len());
        let mut weighted = self.g.clone();
        for (mut row, w) in weighted.row_iter_mut().zip(weights.iter()) {
            row *= *w;
        }
        let mut matrix = DMatrix::zeros(n + m, n + m);
        matrix
            .view_mut((0, 0), (n, n))
            .copy_from(&(&self.p + self.g.tr_mul(&weighted)));
        matrix.view_mut((n, 0), (m, n)).copy_from(&self.a);
        matrix
            .view_mut((0, n), (n, m))
            .copy_from(&self.a.transpose());
        let exact = matrix.clone();
        let trace = 1e-12 * (1.0 + matrix.amax());
        for i in 0..n + m {
            matrix[(i, i)] += if i < n { trace } else { -1e-12 };
        }
        Factor {
            exact,
            lu: matrix.lu(),
        }
    }

    /// Solves for `(dx, dy, dz)` with `P dx + Aᵀ dy + Gᵀ dz = r₁`, `A dx = r₂`, `G dx − W⁻¹ dz = r₃`.
    fn newton(
        &self,
        factor: &Factor,
        weights: &DVector<f64>,
        r1: &DVector<f64>,
        r2: &DVector<f64>,
        r3: &DVector<f64>,
    ) -> Option<(DVector<f64>, DVector<f64>, DVector<f64>)> {
        let n = self.q.len();
        let mut right = DVector::zeros(n + self.b.len());
        right
            .rows_mut(0, n)
            .copy_from(&(r1 + self.g.tr_mul(&weights.component_mul(r3))));
        right.rows_mut(n, self.b.len()).copy_from(r2);
        let mut v = factor.lu.solve(&right)?;
        // Two rounds of refinement undo the regularization.
        for _ in 0..2 {
            v += factor.lu.solve(&(&right - &factor.exact * &v))?;
        }
        let dx = v.rows(0, n).into_owned();
        let dz = weights.component_mul(&(&self.g * &dx - r3));
        Some((dx, v.rows(n, self.b.len()).into_owned(), dz))
    }
}

struct Factor {
    exact: DMatrix<f64>,
    lu: nalgebra::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
}

/// How far `v` can go along `d` before an entry turns negative.
fn longest(v: &DVector<f64>, d: &DVector<f64>) -> f64 {
    v.iter()
        .zip(d.iter())
        .filter(|&(_, d)| *d < 0.0)
        .map(|(v, d)| -v / d)
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use nalgebra::{dmatrix, dvector};
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;

    #[test]
    fn a_small_problem_with_a_known_answer() {
        // The nearest point to (2, 2) with x + y = 1 and x ≤ 0.2.
        let qp = Qp::new(DMatrix::identity(2, 2) * 2.0, dvector![-4.0, -4.0])
            .equal(dmatrix![1.0, 1.0], dvector![1.0])
            .at_most(dmatrix![1.0, 0.0], dvector![0.2]);
        let best = qp.solve().unwrap();
        assert!((&best.x - dvector![0.2, 0.8]).amax() < 1e-8, "{best:?}");
        // 2x − 4 + y + z = 0 and 2·0.8 − 4 + y = 0.
        assert!((best.y[0] - 2.4).abs() < 1e-6 && (best.z[0] - 1.2).abs() < 1e-6);
    }

    #[test]
    fn a_linear_program_ends_in_a_corner() {
        // Maximize 3x + 2y with x + y ≤ 4, x + 3y ≤ 6, x ≤ 3, x, y ≥ 0.
        let g = dmatrix![1.0, 1.0; 1.0, 3.0; 1.0, 0.0; -1.0, 0.0; 0.0, -1.0];
        let lp = Qp::linear(dvector![-3.0, -2.0]).at_most(g, dvector![4.0, 6.0, 3.0, 0.0, 0.0]);
        let best = lp.solve().unwrap();
        assert!((best.x - dvector![3.0, 1.0]).amax() < 1e-7);
        assert!((best.cost + 11.0).abs() < 1e-7);
    }

    #[test]
    fn random_problems_meet_the_optimality_conditions() {
        let mut rng = StdRng::seed_from_u64(1);
        for round in 0..30 {
            let mut random = |r, c| DMatrix::from_fn(r, c, |_, _| rng.random_range(-1.0..1.0_f64));
            let root = random(6, 12);
            let (a, g, x0) = (random(4, 12), random(20, 12), random(12, 1));
            let x0 = x0.column(0).into_owned();
            let (b, h) = (&a * &x0, (&g * &x0).add_scalar(0.1));
            // P is singular, and the box keeps the cost from falling forever.
            let mut all = DMatrix::zeros(44, 12);
            all.view_mut((0, 0), (20, 12)).copy_from(&g);
            all.view_mut((20, 0), (12, 12)).fill_with_identity();
            all.view_mut((32, 0), (12, 12))
                .copy_from(&-DMatrix::<f64>::identity(12, 12));
            let mut limits = DVector::repeat(44, 5.0);
            limits.rows_mut(0, 20).copy_from(&h);
            let q = random(12, 1).column(0).into_owned();
            let qp = Qp::new(root.tr_mul(&root), q)
                .equal(a, b)
                .at_most(all, limits);
            let best = qp.solve().unwrap_or_else(|e| panic!("{round}: {e}"));
            let slope = &qp.p * &best.x + &qp.q + qp.a.tr_mul(&best.y) + qp.g.tr_mul(&best.z);
            let room = &qp.h - &qp.g * &best.x;
            assert!(slope.amax() < 1e-7, "{round}: {}", slope.amax());
            assert!((&qp.a * &best.x - &qp.b).amax() < 1e-7);
            assert!(room.min() > -1e-7 && best.z.min() > -1e-9);
            assert!(room.component_mul(&best.z).amax() < 1e-6, "{round}");
        }
    }

    #[test]
    fn contradictions_and_endless_costs_are_errors() {
        let impossible =
            Qp::linear(dvector![1.0]).at_most(dmatrix![1.0; -1.0], dvector![0.0, -1.0]);
        assert_eq!(impossible.solve(), Err(NoSolution));
        let endless = Qp::linear(dvector![1.0]).at_most(dmatrix![1.0], dvector![0.0]);
        assert_eq!(endless.solve(), Err(NoSolution));
    }

    #[test]
    fn without_inequalities_it_is_one_linear_solve() {
        let qp = Qp::new(DMatrix::identity(3, 3), DVector::zeros(3))
            .equal(dmatrix![1.0, 1.0, 1.0], dvector![3.0]);
        let best = qp.solve().unwrap();
        assert!((best.x - dvector![1.0, 1.0, 1.0]).amax() < 1e-9);
    }
}
