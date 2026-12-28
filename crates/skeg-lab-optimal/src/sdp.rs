//! A solver for small semidefinite programs.
//!
//! ```text
//! minimize    Σₖ ⟨Cₖ, Xₖ⟩ + cᵀ f
//! subject to  Σₖ ⟨Aᵢₖ, Xₖ⟩ + Bᵢ f = bᵢ   for each i,    Xₖ ⪰ 0
//! ```
//!
//! The unknowns are symmetric matrices `Xₖ` without negative eigenvalues (the *blocks*) and free numbers `f`.
//! It is a primal–dual interior-point method on dense matrices, with the Newton direction of Helmberg,
//! Kojima and Monteiro (HKM) and Mehrotra's predictor–corrector: 10 to 40 Newton steps.
//!
//! # What it can handle
//!
//! Each step factors a full matrix with one row per constraint and per free number. A thousand of them take
//! about a second on a desktop computer, 2500 take ten. Blocks can have up to about 100 rows. Problems with a strict
//! interior, on both sides, are solved to 8 or 9 digits. Without one, as in many sums-of-squares programs
//! that are written down carelessly, 4 to 6 digits are normal for any solver of this kind.
//!
//! # What an answer means
//!
//! The constraints hold up to rounding and the tolerance, not exactly. [`Solution`] says how well:
//! [`primal_residual`](Solution::primal_residual), [`dual_residual`](Solution::dual_residual),
//! [`gap`](Solution::gap) and the smallest eigenvalues. A proof needs more than "solved"; see
//! [`Certificate`](crate::sos::Certificate).
//!
//! ```
//! use skeg_lab_optimal::sdp::{Sdp, Unknown};
//!
//! // The smallest a with [a, 1; 1, 2] ⪰ 0 is 1/2.
//! let mut sdp = Sdp::new();
//! let x = sdp.block(2);
//! sdp.equal(vec![(Unknown::Entry(x, 0, 1), 1.0)], 1.0);
//! sdp.equal(vec![(Unknown::Entry(x, 1, 1), 1.0)], 2.0);
//! sdp.minimize(vec![(Unknown::Entry(x, 0, 0), 1.0)]);
//! let best = sdp.solve()?;
//! assert!((best.cost - 0.5).abs() < 1e-7);
//! # Ok::<(), skeg_lab_optimal::sdp::NoSolution>(())
//! ```

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};

use crate::dense::Ldl;

/// One unknown number of an [`Sdp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Unknown {
    /// A number of any sign, from [`Sdp::free`].
    Free(usize),
    /// Block, row and column of an entry. `(k, i, j)` and `(k, j, i)` are the same number.
    Entry(usize, usize, usize),
}

/// A sum of unknowns, each times a factor.
pub type Sum = Vec<(Unknown, f64)>;

/// A semidefinite program.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sdp {
    blocks: Vec<usize>,
    free: usize,
    rows: Vec<(Sum, f64)>,
    cost: Sum,
}

/// The answer to an [`Sdp`], and how good it is.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    /// The matrices, one per block.
    pub blocks: Vec<DMatrix<f64>>,
    /// The free numbers.
    pub free: DVector<f64>,
    /// The multipliers `y` of the equalities (the dual solution).
    pub multipliers: DVector<f64>,
    /// `Sₖ = Cₖ − Σᵢ yᵢ Aᵢₖ`, one per block. No negative eigenvalues either.
    pub slacks: Vec<DMatrix<f64>>,
    /// The lowest cost.
    pub cost: f64,
    /// `bᵀ y`, which is below the true lowest cost if the dual constraints hold.
    pub dual_cost: f64,
    /// Largest error of an equality, relative to `1 + |b|`.
    pub primal_residual: f64,
    /// Largest error in `Cₖ − Σᵢ yᵢ Aᵢₖ = Sₖ` and `Bᵀ y = c`, relative to `1 + |C|`.
    pub dual_residual: f64,
    /// `Σ ⟨Xₖ, Sₖ⟩`, relative to `1 + |cost|`.
    pub gap: f64,
    /// The smallest eigenvalue of all blocks.
    pub smallest: f64,
    /// The smallest eigenvalue of all slacks.
    pub smallest_slack: f64,
    /// Number of Newton steps.
    pub iterations: usize,
}

impl Solution {
    /// The largest of the residuals and the gap.
    pub fn error(&self) -> f64 {
        self.primal_residual.max(self.dual_residual).max(self.gap)
    }

    /// The value of a sum of unknowns.
    pub fn value(&self, sum: &[(Unknown, f64)]) -> f64 {
        value(sum, &self.blocks, &self.free)
    }
}

/// Why an [`Sdp`] has no answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NoSolution {
    /// The multipliers prove, up to rounding, that no matrices meet the constraints.
    #[error("the constraints contradict each other")]
    Infeasible,
    /// There is a direction along which the cost falls forever.
    #[error("the cost has no lowest value")]
    Unbounded,
    /// It stopped before it had 5 digits. The problem may have no strict interior, or bad scaling.
    #[error("the solver got stuck, which says nothing about whether there is a solution")]
    Stuck,
}

fn value(sum: &[(Unknown, f64)], blocks: &[DMatrix<f64>], free: &DVector<f64>) -> f64 {
    let term = |(unknown, factor): &(Unknown, f64)| {
        factor
            * match *unknown {
                Unknown::Free(i) => free[i],
                Unknown::Entry(k, i, j) => blocks[k][(i, j)],
            }
    };
    sum.iter().map(term).sum()
}

impl Sdp {
    /// A problem without unknowns.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an unknown symmetric matrix with `size` rows and no negative eigenvalues. Returns its number.
    pub fn block(&mut self, size: usize) -> usize {
        self.blocks.push(size);
        self.blocks.len() - 1
    }

    /// Adds an unknown number of any sign.
    pub fn free(&mut self) -> Unknown {
        self.free += 1;
        Unknown::Free(self.free - 1)
    }

    /// Adds the constraint `sum = right`.
    ///
    /// # Panics
    ///
    /// If an unknown does not exist.
    pub fn equal(&mut self, sum: Sum, right: f64) {
        self.check(&sum);
        self.rows.push((sum, right));
    }

    /// Sets the cost, instead of an earlier one. Without a cost, the answer is some point inside the constraints.
    ///
    /// # Panics
    ///
    /// If an unknown does not exist.
    pub fn minimize(&mut self, cost: Sum) {
        self.check(&cost);
        self.cost = cost;
    }

    fn check(&self, sum: &Sum) {
        for (unknown, _) in sum {
            assert!(
                match *unknown {
                    Unknown::Free(i) => i < self.free,
                    Unknown::Entry(k, i, j) => k < self.blocks.len() && i.max(j) < self.blocks[k],
                },
                "{unknown:?} does not exist"
            );
        }
    }

    /// Number of equalities.
    pub fn constraints(&self) -> usize {
        self.rows.len()
    }

    /// Solves it to about 9 digits, or as many as the numbers allow, but at least 5. See
    /// [`Solution::error`].
    ///
    /// The equalities may depend on each other as long as they do not contradict each other.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] says which kind of failure it is.
    pub fn solve(&self) -> Result<Solution, NoSolution> {
        Solver::new(self).run()
    }
}

/// Entries `(row, column, value)` with `row ≤ column` of a symmetric matrix that is mostly zero.
type Sparse = Vec<(usize, usize, f64)>;

/// `⟨A, M⟩` for any `M`, also one that is not symmetric.
fn inner(a: &Sparse, m: &DMatrix<f64>) -> f64 {
    a.iter()
        .map(|&(i, j, v)| {
            if i == j {
                v * m[(i, i)]
            } else {
                v * (m[(i, j)] + m[(j, i)])
            }
        })
        .sum()
}

fn add_scaled(m: &mut DMatrix<f64>, a: &Sparse, factor: f64) {
    for &(i, j, v) in a {
        m[(i, j)] += factor * v;
        if i != j {
            m[(j, i)] += factor * v;
        }
    }
}

fn symmetric(m: &DMatrix<f64>) -> DMatrix<f64> {
    (m + m.transpose()) * 0.5
}

/// The smallest eigenvalue of a symmetric matrix, or infinity if it has no rows.
pub(crate) fn smallest_eigenvalue(m: &DMatrix<f64>) -> f64 {
    if m.is_empty() {
        return f64::INFINITY;
    }
    m.symmetric_eigenvalues()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
}

/// The problem in matrices, with every equality scaled to size 1.
struct Solver {
    sizes: Vec<usize>,
    /// For each block, the constraints that it is part of, with their matrices.
    rows: Vec<Vec<(usize, Sparse)>>,
    cost: Vec<Sparse>,
    /// `B`.
    free: DMatrix<f64>,
    free_cost: DVector<f64>,
    right: DVector<f64>,
    /// What each equality was divided by.
    scales: Vec<f64>,
}

#[derive(Clone)]
struct Point {
    x: Vec<DMatrix<f64>>,
    s: Vec<DMatrix<f64>>,
    f: DVector<f64>,
    y: DVector<f64>,
}

/// What is left to correct.
struct Residuals {
    primal: DVector<f64>,
    dual: Vec<DMatrix<f64>>,
    free: DVector<f64>,
}

/// A symmetric system, and its factors with a little added to the diagonal.
struct Kkt {
    exact: DMatrix<f64>,
    factors: Ldl,
}

impl Kkt {
    fn solve(&self, right: &DVector<f64>) -> Option<DVector<f64>> {
        let mut v = self.factors.solve(right);
        // Refinement undoes the regularization. Keep a round only if it helps.
        let mut gap = right - &self.exact * &v;
        for _ in 0..4 {
            let better = &v + self.factors.solve(&gap);
            let left = right - &self.exact * &better;
            if left.norm().is_nan() || left.norm() >= gap.norm() {
                break;
            }
            (v, gap) = (better, left);
        }
        gap.norm().is_finite().then_some(v)
    }
}

impl Solver {
    fn new(sdp: &Sdp) -> Self {
        let collect = |sum: &Sum| {
            let mut free = DVector::<f64>::zeros(sdp.free);
            let mut blocks: Vec<Sparse> = vec![Vec::new(); sdp.blocks.len()];
            for &(unknown, factor) in sum {
                match unknown {
                    Unknown::Free(i) => free[i] += factor,
                    Unknown::Entry(k, i, j) => {
                        let (i, j) = (i.min(j), i.max(j));
                        let half = if i == j { factor } else { 0.5 * factor };
                        if let Some(entry) = blocks[k].iter_mut().find(|e| (e.0, e.1) == (i, j)) {
                            entry.2 += half;
                        } else {
                            blocks[k].push((i, j, half));
                        }
                    }
                }
            }
            (blocks, free)
        };
        let m = sdp.rows.len();
        let mut rows = vec![Vec::new(); sdp.blocks.len()];
        let mut free = DMatrix::zeros(m, sdp.free);
        let mut right = DVector::zeros(m);
        let mut scales = Vec::with_capacity(m);
        for (i, (sum, b)) in sdp.rows.iter().enumerate() {
            let (blocks, f) = collect(sum);
            let square = |&(i, j, v): &(usize, usize, f64)| v * v * if i == j { 1.0 } else { 2.0 };
            let squares: f64 = blocks.iter().flatten().map(square).sum();
            let norm: f64 = (squares + f.norm_squared()).sqrt();
            let scale = if norm > 0.0 { norm } else { 1.0 };
            scales.push(scale);
            right[i] = b / scale;
            free.set_row(i, &(f.transpose() / scale));
            for (k, mut entries) in blocks.into_iter().enumerate() {
                if !entries.is_empty() {
                    for entry in &mut entries {
                        entry.2 /= scale;
                    }
                    rows[k].push((i, entries));
                }
            }
        }
        let (cost, free_cost) = collect(&sdp.cost);
        Self {
            sizes: sdp.blocks.clone(),
            rows,
            cost,
            free,
            free_cost,
            right,
            scales,
        }
    }

    /// `Σₖ ⟨Aᵢₖ, Mₖ⟩` for each `i`.
    fn apply(&self, m: &[DMatrix<f64>]) -> DVector<f64> {
        let mut out = DVector::zeros(self.right.len());
        for (rows, m) in self.rows.iter().zip(m) {
            for (i, a) in rows {
                out[*i] += inner(a, m);
            }
        }
        out
    }

    /// `M − Σᵢ yᵢ Aᵢₖ` in place, for one block.
    fn subtract(&self, block: usize, m: &mut DMatrix<f64>, y: &DVector<f64>) {
        for (i, a) in &self.rows[block] {
            add_scaled(m, a, -y[*i]);
        }
    }

    fn residuals(&self, at: &Point) -> Residuals {
        let primal = &self.right - self.apply(&at.x) - &self.free * &at.f;
        let dual = at.s.iter().enumerate().map(|(k, s)| {
            let mut r = -s;
            add_scaled(&mut r, &self.cost[k], 1.0);
            self.subtract(k, &mut r, &at.y);
            r
        });
        Residuals {
            primal,
            dual: dual.collect(),
            free: &self.free_cost - self.free.tr_mul(&at.y),
        }
    }

    /// Factors `[M, B; Bᵀ, 0]` with `Mᵢⱼ = Σₖ ⟨Aᵢₖ, Xₖ Aⱼₖ Sₖ⁻¹⟩`.
    fn factor(&self, x: &[DMatrix<f64>], inverses: &[DMatrix<f64>]) -> Kkt {
        let (m, f) = self.free.shape();
        let mut exact = DMatrix::zeros(m + f, m + f);
        for (rows, (x, inverse)) in self.rows.iter().zip(x.iter().zip(inverses)) {
            let n = x.nrows();
            let mut product = DMatrix::zeros(n, n);
            for (a, (i, first)) in rows.iter().enumerate() {
                product.fill(0.0);
                for &(r, c, v) in first {
                    product.ger(v, &x.column(r), &inverse.column(c), 1.0);
                    if r != c {
                        product.ger(v, &x.column(c), &inverse.column(r), 1.0);
                    }
                }
                for (j, second) in &rows[a..] {
                    let value = inner(second, &product);
                    exact[(*i, *j)] += value;
                    if i != j {
                        exact[(*j, *i)] += value;
                    }
                }
            }
        }
        exact.view_mut((0, m), (m, f)).copy_from(&self.free);
        exact
            .view_mut((m, 0), (f, m))
            .copy_from(&self.free.transpose());
        let mut matrix = exact.clone();
        let trace = 1e-14 * (0..m).map(|i| exact[(i, i)]).fold(1e-3, f64::max);
        for i in 0..m + f {
            matrix[(i, i)] += if i < m { trace } else { -trace };
        }
        Kkt {
            exact,
            factors: Ldl::new(matrix),
        }
    }

    /// The Newton step towards `X S = center · 1`, with Mehrotra's `correction` `ΔX ΔS` of a step before.
    fn step(
        &self,
        at: &Point,
        residuals: &Residuals,
        kkt: &Kkt,
        inverses: &[DMatrix<f64>],
        center: f64,
        correction: Option<&Point>,
    ) -> Option<Point> {
        // ΔX without the part that depends on Δy.
        let fixed: Vec<_> = (0..self.sizes.len())
            .map(|k| {
                let mut pull = &at.x[k] * &residuals.dual[k];
                if let Some(before) = correction {
                    pull += &before.x[k] * &before.s[k];
                }
                symmetric(&(&inverses[k] * center - &at.x[k] - pull * &inverses[k]))
            })
            .collect();
        let (m, f) = self.free.shape();
        let mut right = DVector::zeros(m + f);
        right
            .rows_mut(0, m)
            .copy_from(&(&residuals.primal - self.apply(&fixed)));
        right.rows_mut(m, f).copy_from(&residuals.free);
        let solved = kkt.solve(&right)?;
        let dy = solved.rows(0, m).into_owned();
        let mut ds = residuals.dual.clone();
        let mut dx = Vec::with_capacity(ds.len());
        for (k, ds) in ds.iter_mut().enumerate() {
            self.subtract(k, ds, &dy);
            // X (Σ Δyᵢ Aᵢ) S⁻¹ = X (R − ΔS) S⁻¹
            let moved = &at.x[k] * (&residuals.dual[k] - &*ds) * &inverses[k];
            dx.push(&fixed[k] + symmetric(&moved));
        }
        Some(Point {
            x: dx,
            s: ds,
            f: solved.rows(m, f).into_owned(),
            y: dy,
        })
    }

    fn run(&self) -> Result<Solution, NoSolution> {
        const TOLERANCE: f64 = 1e-9;
        const GOOD_ENOUGH: f64 = 1e-5;
        const STEPS: usize = 100;
        let total: usize = self.sizes.iter().sum();
        let size = |v: &DVector<f64>| if v.is_empty() { 0.0 } else { v.amax() };
        let cost_size = self
            .cost
            .iter()
            .flatten()
            .map(|e| e.2.abs())
            .fold(size(&self.free_cost), f64::max);

        let mut at = self.start(cost_size);
        let mut best: Option<Solution> = None;
        let mut since_best = 0;
        for iterations in 0..STEPS {
            let residuals = self.residuals(&at);
            let products: f64 = at.x.iter().zip(&at.s).map(|(x, s)| x.dot(s)).sum();
            let cost = self
                .cost
                .iter()
                .zip(&at.x)
                .map(|(c, x)| inner(c, x))
                .sum::<f64>()
                + self.free_cost.dot(&at.f);
            let dual_cost = self.right.dot(&at.y);
            let dual_error = residuals
                .dual
                .iter()
                .map(|r| if r.is_empty() { 0.0 } else { r.amax() })
                .fold(size(&residuals.free), f64::max);
            let now = (
                size(&residuals.primal) / (1.0 + size(&self.right)),
                dual_error / (1.0 + cost_size),
                products.abs().max((cost - dual_cost).abs()) / (1.0 + cost.abs()),
            );
            let error = now.0.max(now.1).max(now.2);
            if !error.is_finite() {
                break;
            }
            if let Some(why) = self.no_solution(&at, cost, dual_cost, error) {
                return Err(why);
            }
            if best.as_ref().is_none_or(|b| error < 0.9 * b.error()) {
                since_best = 0;
                best = Some(Self::solution(&at, (cost, dual_cost), now, iterations));
            } else {
                since_best += 1;
            }
            let best_error = best.as_ref().map_or(f64::INFINITY, Solution::error);
            // Close to the end, rounding takes over at some point.
            if error < TOLERANCE || (best_error < 1e-6 && since_best >= 5) {
                break;
            }

            let Some(next) = self.advance(&at, &residuals, products / total.max(1) as f64) else {
                break;
            };
            at = next;
        }
        best.filter(|b| b.error() < GOOD_ENOUGH)
            .map(|mut b| {
                for (y, scale) in b.multipliers.iter_mut().zip(&self.scales) {
                    *y /= scale;
                }
                b
            })
            .ok_or(NoSolution::Stuck)
    }

    /// Multiples of the identity that are large for this problem.
    fn start(&self, cost_size: f64) -> Point {
        let identity = |scale: f64| -> Vec<_> {
            let scaled = |&n: &usize| DMatrix::identity(n, n) * scale.max((n as f64).sqrt());
            self.sizes.iter().map(scaled).collect()
        };
        let right = if self.right.is_empty() {
            0.0
        } else {
            self.right.amax()
        };
        Point {
            x: identity(10.0 * (1.0 + right)),
            s: identity(10.0 * (1.0 + cost_size)),
            f: DVector::zeros(self.free_cost.len()),
            y: DVector::zeros(self.right.len()),
        }
    }

    /// Checks whether the multipliers or the matrices, which then grow without end, prove that there is no solution.
    fn no_solution(&self, at: &Point, cost: f64, dual_cost: f64, error: f64) -> Option<NoSolution> {
        const TINY: f64 = 1e-8;
        if error < 1e-6 {
            return None;
        }
        // bᵀ y > 0 with −Σ yᵢ Aᵢ ⪰ 0 and Bᵀ y = 0 contradicts the equalities.
        if dual_cost > 0.0 {
            let mut worst = (self.free.tr_mul(&at.y)).norm();
            for (k, s) in at.s.iter().enumerate() {
                let mut sum = -s;
                self.subtract(k, &mut sum, &at.y);
                worst = worst.max(sum.norm());
            }
            if worst < TINY * dual_cost {
                return Some(NoSolution::Infeasible);
            }
        }
        // A direction with ⟨A, X⟩ + B f = 0 along which the cost falls.
        if cost < 0.0 && (self.apply(&at.x) + &self.free * &at.f).norm() < TINY * -cost {
            return Some(NoSolution::Unbounded);
        }
        None
    }

    /// One predictor–corrector step.
    fn advance(&self, at: &Point, residuals: &Residuals, mean: f64) -> Option<Point> {
        let factors: Vec<_> = at.s.iter().map(|s| s.clone().cholesky()).collect();
        let factors_s: Vec<_> = factors.into_iter().collect::<Option<_>>()?;
        let factors_x: Vec<_> =
            at.x.iter()
                .map(|x| x.clone().cholesky())
                .collect::<Option<_>>()?;
        let inverses: Vec<_> = factors_s.iter().map(|c| symmetric(&c.inverse())).collect();
        let kkt = self.factor(&at.x, &inverses);

        let guess = self.step(at, residuals, &kkt, &inverses, 0.0, None)?;
        let (ax, as_) = (
            longest(&factors_x, &guess.x).min(1.0),
            longest(&factors_s, &guess.s).min(1.0),
        );
        let ahead: f64 = (0..at.x.len())
            .map(|k| (&at.x[k] + &guess.x[k] * ax).dot(&(&at.s[k] + &guess.s[k] * as_)))
            .sum::<f64>()
            / at.x.iter().map(DMatrix::nrows).sum::<usize>().max(1) as f64;
        // The better the guess, the less centering.
        let shorter = ax.min(as_);
        let power = if mean > 1e-6 {
            (3.0 * shorter * shorter).max(1.0)
        } else {
            1.0
        };
        let center = mean * (ahead / mean).clamp(0.0, 1.0).powf(power);
        let step = self.step(at, residuals, &kkt, &inverses, center, Some(&guess))?;
        let part = 0.9 + 0.09 * shorter;
        let ax = (part * longest(&factors_x, &step.x)).min(1.0);
        let as_ = (part * longest(&factors_s, &step.s)).min(1.0);
        if ax.max(as_) < 1e-10 {
            return None;
        }
        let along = |from: &[DMatrix<f64>], step: &[DMatrix<f64>], length: f64| {
            from.iter()
                .zip(step)
                .map(|(m, d)| m + d * length)
                .collect::<Vec<_>>()
        };
        Some(Point {
            x: along(&at.x, &step.x, ax),
            s: along(&at.s, &step.s, as_),
            f: &at.f + &step.f * ax,
            y: &at.y + &step.y * as_,
        })
    }

    fn solution(
        at: &Point,
        (cost, dual_cost): (f64, f64),
        (primal_residual, dual_residual, gap): (f64, f64, f64),
        iterations: usize,
    ) -> Solution {
        let smallest = |m: &[DMatrix<f64>]| {
            m.iter()
                .map(smallest_eigenvalue)
                .fold(f64::INFINITY, f64::min)
        };
        Solution {
            smallest: smallest(&at.x),
            smallest_slack: smallest(&at.s),
            blocks: at.x.clone(),
            free: at.f.clone(),
            multipliers: at.y.clone(),
            slacks: at.s.clone(),
            cost,
            dual_cost,
            primal_residual,
            dual_residual,
            gap,
            iterations,
        }
    }
}

/// How far all matrices can go along `steps` before one gets a negative eigenvalue, from their Cholesky factors.
fn longest(factors: &[Cholesky<f64, Dyn>], steps: &[DMatrix<f64>]) -> f64 {
    factors
        .iter()
        .zip(steps)
        .map(|(factor, step)| {
            let l = factor.l_dirty();
            // L⁻¹ ΔX L⁻ᵀ
            let mut m = step.clone();
            l.solve_lower_triangular_mut(&mut m);
            m.transpose_mut();
            l.solve_lower_triangular_mut(&mut m);
            let lowest = smallest_eigenvalue(&symmetric(&m));
            if lowest < 0.0 {
                -1.0 / lowest
            } else {
                f64::INFINITY
            }
        })
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use nalgebra::dmatrix;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;

    /// All entries of the upper triangle of `C` as a cost.
    fn all(block: usize, c: &DMatrix<f64>) -> Sum {
        let n = c.nrows();
        let pairs = (0..n).flat_map(|i| (i..n).map(move |j| (i, j)));
        pairs
            .map(|(i, j)| {
                let twice = if i == j { 1.0 } else { 2.0 };
                (Unknown::Entry(block, i, j), twice * c[(i, j)])
            })
            .collect()
    }

    #[test]
    fn the_smallest_eigenvalue_is_an_sdp() {
        // Minimize ⟨C, X⟩ with trace 1.
        let c = dmatrix![2.0, 1.0, 0.0; 1.0, -1.0, 0.5; 0.0, 0.5, 3.0];
        let mut sdp = Sdp::new();
        let x = sdp.block(3);
        sdp.equal(
            (0..3).map(|i| (Unknown::Entry(x, i, i), 1.0)).collect(),
            1.0,
        );
        sdp.minimize(all(x, &c));
        let best = sdp.solve().unwrap();
        assert!(
            (best.cost - smallest_eigenvalue(&c)).abs() < 1e-8,
            "{best:?}"
        );
        assert!((best.cost - best.dual_cost).abs() < 1e-8);
        assert!((best.multipliers[0] - best.cost).abs() < 1e-8);
    }

    #[test]
    fn random_problems_with_free_numbers_meet_the_optimality_conditions() {
        let mut rng = StdRng::seed_from_u64(3);
        for round in 0..15 {
            let mut random = |r, c| DMatrix::from_fn(r, c, |_, _| rng.random_range(-1.0..1.0_f64));
            // Strictly feasible on both sides by construction.
            let sizes = [4, 6, 1];
            let mut sdp = Sdp::new();
            let blocks = sizes.map(|n| sdp.block(n));
            let free = [sdp.free(), sdp.free()];
            let (m, y0) = (9, random(9, 1));
            let mut costs = sizes.map(|n| {
                let root = random(n, n);
                &root * root.transpose() + DMatrix::identity(n, n) * 0.1
            });
            let inside = sizes.map(|n| {
                let root = random(n, n);
                &root * root.transpose() + DMatrix::identity(n, n) * 0.1
            });
            let mut free_cost = [0.0; 2];
            for i in 0..m {
                let (mut sum, mut right) = (Sum::new(), 0.0);
                for (k, n) in sizes.into_iter().enumerate() {
                    let a = symmetric(&random(n, n));
                    right += a.dot(&inside[k]);
                    costs[k] += &a * y0[i];
                    sum.extend(all(blocks[k], &a));
                }
                for (j, unknown) in free.into_iter().enumerate() {
                    let factor = random(1, 1)[0];
                    free_cost[j] += factor * y0[i];
                    sum.push((unknown, factor));
                }
                sdp.equal(sum, right);
            }
            let mut cost: Sum = free.into_iter().zip(free_cost).collect();
            for k in 0..3 {
                cost.extend(all(blocks[k], &costs[k]));
            }
            sdp.minimize(cost.clone());
            let best = sdp.solve().unwrap_or_else(|e| panic!("{round}: {e}"));
            assert!(best.error() < 1e-8, "{round}: {}", best.error());
            assert!(best.smallest > 0.0 && best.smallest_slack > 0.0);
            // From the original data, not from what the solver says.
            let sum: f64 = sdp
                .rows
                .iter()
                .zip(&best.multipliers)
                .map(|(r, y)| r.1 * y)
                .sum();
            assert!((best.value(&cost) - sum).abs() < 1e-6, "{round}");
            for (sum, right) in &sdp.rows {
                assert!((best.value(sum) - right).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn it_tells_contradictions_from_endless_costs() {
        let mut sdp = Sdp::new();
        let x = sdp.block(2);
        // X₁₁ = 1, X₂₂ = 1, X₁₂ = 2 cannot be.
        for (i, j, right) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, 2.0)] {
            sdp.equal(vec![(Unknown::Entry(x, i, j), 1.0)], right);
        }
        assert_eq!(sdp.solve(), Err(NoSolution::Infeasible));

        let mut sdp = Sdp::new();
        let x = sdp.block(2);
        sdp.equal(vec![(Unknown::Entry(x, 0, 0), 1.0)], 1.0);
        sdp.minimize(vec![(Unknown::Entry(x, 1, 1), -1.0)]);
        assert_eq!(sdp.solve(), Err(NoSolution::Unbounded));
    }

    #[test]
    fn a_free_number_can_be_tied_to_no_matrix() {
        // Minimize t with X = [t, 1; 1, s] and s = 4 written with free numbers only.
        let mut sdp = Sdp::new();
        let x = sdp.block(2);
        let (t, s) = (sdp.free(), sdp.free());
        sdp.equal(vec![(Unknown::Entry(x, 0, 0), 1.0), (t, -1.0)], 0.0);
        sdp.equal(vec![(Unknown::Entry(x, 1, 1), 1.0), (s, -1.0)], 0.0);
        sdp.equal(vec![(Unknown::Entry(x, 1, 0), 1.0)], 1.0);
        sdp.equal(vec![(s, 1.0)], 4.0);
        sdp.minimize(vec![(t, 1.0)]);
        assert!((sdp.solve().unwrap().cost - 0.25).abs() < 1e-7);
    }
}
