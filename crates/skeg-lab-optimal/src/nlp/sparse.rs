//! Quadratic programs in which most coefficients are 0.

use nalgebra::DVector;

use super::{
    Entry, Range,
    factor::{Factors, Fronts},
};
use crate::qp::NoSolution;

/// A convex quadratic program, of which only the numbers that are not 0 are stored.
///
/// ```text
/// minimize  ½ xᵀ P x + qᵀ x    subject to    lᵣ ≤ A x ≤ uᵣ,    l ≤ x ≤ u
/// ```
///
/// It is the same interior-point method as in [`Qp`](crate::qp::Qp), but its time grows in proportion to the length of a
/// trajectory instead of its cube. That holds if unknowns next to each other in time are the only
/// ones that share an entry, also for plans that branch, with a different future for each case. A few unknowns that
/// share an entry with everything, such as a duration, do no harm.
///
/// With `P = 0` it solves linear programs.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseQp {
    /// The entries `(i, j, value)` of `P` on and below its diagonal, `i ≥ j`. Those with the same place add up.
    pub p: Vec<Entry>,
    /// `q`.
    pub q: DVector<f64>,
    /// The entries `(row, column, value)` of `A`. Those with the same place add up.
    pub a: Vec<Entry>,
    /// The limits of each row of `A x`: equal for an equation, infinite where there is none.
    pub targets: Vec<Range>,
    /// The limits of each `x`: equal for one that is given, infinite where there is none.
    pub limits: Vec<Range>,
}

/// The answer to a [`SparseQp`].
#[derive(Clone, Debug, PartialEq)]
pub struct SparseSolution {
    /// The best `x`.
    pub x: DVector<f64>,
    /// `½ xᵀ P x + qᵀ x`.
    pub cost: f64,
    /// The multipliers `y` of the rows: `P x + q + Aᵀ y` is 0 for each `x` that is not at a limit.
    /// They are positive at an upper limit and negative at a lower one.
    pub y: DVector<f64>,
    /// Number of Newton steps.
    pub iterations: usize,
}

/// `(M x)ᵢ` for all rows `i`.
pub(super) fn times(entries: &[Entry], x: &DVector<f64>, rows: usize) -> DVector<f64> {
    let mut product = DVector::zeros(rows);
    for &(i, j, value) in entries {
        product[i] += value * x[j];
    }
    product
}

/// Adds `Mᵀ y` to `sum`.
pub(super) fn add_transposed(sum: &mut DVector<f64>, entries: &[Entry], y: &DVector<f64>) {
    for &(i, j, value) in entries {
        sum[j] += value * y[i];
    }
}

/// `P x`, where `entries` holds the lower triangle.
pub(super) fn symmetric_times(entries: &[Entry], x: &DVector<f64>) -> DVector<f64> {
    let mut product = DVector::zeros(x.len());
    for &(i, j, value) in entries {
        product[i] += value * x[j];
        if i != j {
            product[j] += value * x[i];
        }
    }
    product
}

/// The largest size of an entry, 0 if there is none.
pub(super) fn size(v: &DVector<f64>) -> f64 {
    if v.is_empty() { 0.0 } else { v.amax() }
}

/// Whether both limits are the same, so that nothing is left to choose.
pub(super) fn is_given((low, high): Range) -> bool {
    low >= high
}

/// Added to the diagonal, so that no pivot is 0. Refinement takes its effect out again.
pub(super) const TRACE: f64 = 1e-10;

/// The matrix `[P + D, Aᵀ; A, 0]` without the unknowns that are given.
pub(super) struct Kkt {
    /// Everything but the diagonal `D`.
    entries: Vec<Entry>,
    factors: Factors,
    pub(super) is_free: Vec<bool>,
    /// The largest entry of `P`, or 1. Rounding is relative to it.
    size: f64,
    unknowns: usize,
    rows: usize,
    /// What the last factorization added to the diagonal.
    trace: f64,
}

/// The largest size of an entry, or 1.
fn largest(entries: &[Entry]) -> f64 {
    entries
        .iter()
        .map(|entry| entry.2.abs())
        .fold(1.0, f64::max)
}

impl Kkt {
    pub(super) fn new(p: &[Entry], a: &[Entry], limits: &[Range], rows: usize) -> Self {
        let unknowns = limits.len();
        let is_free: Vec<bool> = limits.iter().map(|&range| !is_given(range)).collect();
        let entries = Self::entries(p, a, unknowns, &is_free);
        Self {
            factors: Factors::new(unknowns + rows, &entries),
            entries,
            is_free,
            size: largest(p),
            unknowns,
            rows,
            trace: TRACE,
        }
    }

    fn entries(p: &[Entry], a: &[Entry], unknowns: usize, is_free: &[bool]) -> Vec<Entry> {
        let of_p = p.iter().filter(|&&(i, j, _)| is_free[i] && is_free[j]);
        let of_a = a.iter().filter(|&&(_, j, _)| is_free[j]);
        of_p.copied()
            .chain(of_a.map(|&(row, j, value)| (unknowns + row, j, value)))
            .collect()
    }

    /// Takes other numbers. If they are in the same places as before, there is no need to look for an order again.
    pub(super) fn refresh(&mut self, p: &[Entry], a: &[Entry], limits: &[Range]) {
        let next = Self::entries(p, a, limits.len(), &self.is_free);
        let same = |(old, new): (&Entry, &Entry)| (old.0, old.1) == (new.0, new.1);
        if next.len() != self.entries.len() || !self.entries.iter().zip(&next).all(same) {
            *self = Self::new(p, a, limits, self.rows);
            return;
        }
        self.entries = next;
        self.size = largest(p);
    }

    /// Changes to the method that is slower for a trajectory, but can choose its pivots.
    fn be_careful(&mut self) {
        let fronts = Fronts::new(self.unknowns + self.rows, &self.entries);
        self.factors = Factors::Fronts(fronts);
    }

    /// Factors it with `diagonal` as `D`. Returns whether the cost curves upward along all rows.
    pub(super) fn factor(&mut self, diagonal: &DVector<f64>, trace: f64) -> bool {
        self.trace = trace;
        let all = DVector::from_fn(self.unknowns + self.rows, |i, _| {
            if i >= self.unknowns {
                -trace
            } else if self.is_free[i] {
                diagonal[i] + trace * self.size
            } else {
                1.0
            }
        });
        let is_convex = self.factors.factor(&self.entries, &all) == self.rows;
        if is_convex || self.factors.has_pivoting() {
            return is_convex;
        }
        // Rounding can look like a downward curve.
        self.be_careful();
        self.factor(diagonal, self.trace)
    }

    /// Solves for `(dx, dy)` with the last factorization. Where `x` is given, `right` has to be 0.
    ///
    /// If the answer is poor, it factors again, with a choice of pivots, and stays with that.
    pub(super) fn solve(&mut self, diagonal: &DVector<f64>, right: &DVector<f64>) -> DVector<f64> {
        let (v, error) = self.refine(diagonal, right);
        if self.factors.has_pivoting() || error <= 1e-10 * (1.0 + size(right)) {
            return v;
        }
        self.be_careful();
        self.factor(diagonal, self.trace);
        self.refine(diagonal, right).0
    }

    /// The solution, and the largest error of an equation.
    fn refine(&self, diagonal: &DVector<f64>, right: &DVector<f64>) -> (DVector<f64>, f64) {
        let mut v = DVector::zeros(right.len());
        let (mut gap, mut error) = (right.clone(), size(right));
        for _ in 0..12 {
            let next = &v + self.factors.solve(&gap);
            let mut left = right - symmetric_times(&self.entries, &next);
            for i in 0..self.unknowns {
                let own = if self.is_free[i] { diagonal[i] } else { 1.0 };
                left[i] -= own * next[i];
            }
            let now = size(&left);
            // Keep a round only if it helps.
            if now.is_nan() || now >= error {
                break;
            }
            let is_slow = now > 0.5 * error;
            (v, gap, error) = (next, left, now);
            if is_slow || error < 1e-14 * (1.0 + size(right)) {
                break;
            }
        }
        (v, error)
    }
}

/// Finds the smallest weight to add to the diagonal of `P` that makes the problem convex along the
/// rows, with those unknowns fixed that `limits` gives. Starts with 0 and then with `first`.
pub(super) fn convexity(
    p: &[Entry],
    a: &[Entry],
    limits: &[Range],
    rows: usize,
    first: f64,
) -> f64 {
    let mut kkt = Kkt::new(p, a, limits, rows);
    let mut weight = 0.0;
    while !kkt.factor(&DVector::repeat(limits.len(), weight), TRACE) && weight < 1e12 {
        weight = if weight == 0.0 { first } else { 4.0 * weight };
    }
    weight
}

impl SparseQp {
    /// Solves it to about 9 digits.
    ///
    /// Rows may depend on each other as long as they do not contradict each other.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] if it does not get there: the limits contradict each other, the cost has no lowest value or
    /// curves downward, or the numbers are badly scaled.
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    pub fn solve(&self) -> Result<SparseSolution, NoSolution> {
        let (n, m) = (self.q.len(), self.targets.len());
        assert_eq!(self.limits.len(), n, "one range for each unknown");
        // Rows with a choice get a slack: A x − s = 0 with s within the limits.
        let mut limits = self.limits.clone();
        let mut a = self.a.clone();
        let mut b = DVector::zeros(m);
        for (row, &range) in self.targets.iter().enumerate() {
            if is_given(range) {
                b[row] = range.0;
            } else {
                a.push((row, limits.len(), -1.0));
                limits.push(range);
            }
        }
        let q = self.q.clone().resize_vertically(limits.len(), 0.0);
        let (x, y, iterations) = interior_point(&self.p, &q, &a, &b, &limits)?;
        let x = x.rows(0, n).into_owned();
        Ok(SparseSolution {
            cost: 0.5 * x.dot(&symmetric_times(&self.p, &x)) + self.q.dot(&x),
            x,
            y,
            iterations,
        })
    }
}

/// Minimizes `½ xᵀ P x + qᵀ x` with `A x = b` and `x` within `limits`. Returns `x`, `y` and the number of steps.
fn interior_point(
    p: &[Entry],
    q: &DVector<f64>,
    a: &[Entry],
    b: &DVector<f64>,
    limits: &[Range],
) -> Result<(DVector<f64>, DVector<f64>, usize), NoSolution> {
    const TOLERANCE: f64 = 1e-10;
    let (n, m) = (q.len(), b.len());
    let scale = 1.0 + size(q).max(size(b));
    // The limits that count, with the side they are on: x − l ≥ 0 or u − x ≥ 0.
    let mut walls = Vec::new();
    for (i, &(low, high)) in limits.iter().enumerate() {
        if !is_given((low, high)) {
            walls.extend((low > f64::NEG_INFINITY).then_some((i, low, 1.0)));
            walls.extend((high < f64::INFINITY).then_some((i, high, -1.0)));
        }
    }
    let k = walls.len();
    let mut kkt = Kkt::new(p, a, limits, m);

    // Start from the point that treats all limits as springs, and move it inside.
    let mut x = DVector::from_fn(n, |i, _| {
        let (low, high) = limits[i];
        if is_given((low, high)) { low } else { 0.0 }
    });
    let mut y: DVector<f64>;
    {
        let mut springs = DVector::zeros(n);
        for &(i, _, _) in &walls {
            springs[i] = 1.0;
        }
        kkt.factor(&springs, TRACE);
        let mut right = DVector::zeros(n + m);
        for i in (0..n).filter(|&i| kkt.is_free[i]) {
            right[i] = -q[i];
        }
        right.rows_mut(n, m).copy_from(&(b - times(a, &x, m)));
        let v = kkt.solve(&springs, &right);
        x += v.rows(0, n);
        y = v.rows(n, m).into_owned();
        for (i, &(low, high)) in limits.iter().enumerate() {
            if !is_given((low, high)) {
                let margin = (0.1 * (high - low)).min(1.0);
                x[i] = x[i].max(low + margin).min(high - margin);
            }
        }
    }
    let mut z = DVector::repeat(k, 1.0 + 0.1 * size(q));

    let mut before = f64::INFINITY;
    // Full steps in a row that left the equations as wrong as they were.
    let (mut idle, mut missed) = (0, f64::INFINITY);
    for iterations in 0..150 {
        let room = DVector::from_fn(k, |w, _| {
            let (i, limit, side) = walls[w];
            // Rounding may put it on the wall.
            (side * (x[i] - limit)).max(1e-14 * (1.0 + limit.abs()))
        });
        let px = symmetric_times(p, &x);
        let mut dual = &px + q;
        add_transposed(&mut dual, a, &y);
        for (&(i, _, side), z) in walls.iter().zip(z.iter()) {
            dual[i] -= side * z;
        }
        for i in (0..n).filter(|&i| !kkt.is_free[i]) {
            dual[i] = 0.0;
        }
        let primal = times(a, &x, m) - b;
        let gap = if k > 0 { room.dot(&z) / k as f64 } else { 0.0 };
        let cost = 0.5 * x.dot(&px) + q.dot(&x);
        // How far the cost can be from the lowest one: the gaps of all limits, and what is left of the slope times
        // the way, which counts if x is large.
        let slip: f64 = dual.component_mul(&x).iter().map(|v| v.abs()).sum();
        let above = (gap * k as f64 + slip) / (1.0 + cost.abs());
        let error = (size(&dual).max(size(&primal)) / scale).max(above);
        if !error.is_finite() || error > 1e12 {
            return Err(NoSolution);
        }
        // Good enough, or as good as rounding allows.
        if error < TOLERANCE || (error < 1e-8 && error > 0.5 * before) {
            return Ok((x, y, iterations));
        }
        before = error;

        let mut weights = DVector::zeros(n);
        for (w, &(i, _, _)) in walls.iter().enumerate() {
            weights[i] += z[w] / room[w];
        }
        if !kkt.factor(&weights, TRACE) && !kkt.factor(&weights, 100.0 * TRACE) {
            return Err(NoSolution);
        }
        // `change` is what each product of room and multiplier has to change by.
        let mut step = |change: &DVector<f64>| {
            let mut right = DVector::zeros(n + m);
            right.rows_mut(0, n).copy_from(&-&dual);
            right.rows_mut(n, m).copy_from(&-&primal);
            for (w, &(i, _, side)) in walls.iter().enumerate() {
                right[i] += side * change[w] / room[w];
            }
            let v = kkt.solve(&weights, &right);
            let dx = v.rows(0, n).into_owned();
            let moved = DVector::from_fn(k, |w, _| walls[w].2 * dx[walls[w].0]);
            let dz = DVector::from_fn(k, |w, _| (change[w] - z[w] * moved[w]) / room[w]);
            (dx, v.rows(n, m).into_owned(), moved, dz)
        };
        let products = room.component_mul(&z);
        let (_, _, moved, dz) = step(&-&products);
        let ahead = longest(&room, &moved).min(longest(&z, &dz)).min(1.0);
        let left = (&room + &moved * ahead).dot(&(&z + &dz * ahead)) / k.max(1) as f64;
        let center = if gap > 0.0 {
            (left / gap).powi(3) * gap
        } else {
            0.0
        };
        // Without a cap, the correction of a step that has to be cut short makes the next one worse.
        let cap = 10.0 * gap;
        let correction = moved.component_mul(&dz).map(|v| v.clamp(-cap, cap));
        let (dx, dy, moved, dz) = step(&(-products - correction).add_scalar(center));
        let length = (0.995 * longest(&room, &moved).min(longest(&z, &dz))).min(1.0);
        // A full Newton step solves the equations, unless they contradict each other.
        idle = if length > 0.9 && size(&primal) > (0.5 * missed).max(1e-7 * scale) {
            idle + 1
        } else {
            0
        };
        if idle > 3 {
            return Err(NoSolution);
        }
        missed = size(&primal);
        x += dx * length;
        y += dy * length;
        z += dz * length;
    }
    Err(NoSolution)
}

/// How far `v` can go along `d` before an entry turns negative.
pub(super) fn longest(v: &DVector<f64>, d: &DVector<f64>) -> f64 {
    v.iter()
        .zip(d.iter())
        .filter(|&(_, d)| *d < 0.0)
        .map(|(v, d)| -v / d)
        .fold(f64::INFINITY, f64::min)
}

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, dvector};
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;
    use crate::qp::Qp;

    fn entries(matrix: &DMatrix<f64>, lower: bool) -> Vec<Entry> {
        let (rows, columns) = matrix.shape();
        (0..rows)
            .flat_map(|i| (0..if lower { i + 1 } else { columns }).map(move |j| (i, j)))
            .map(|(i, j)| (i, j, matrix[(i, j)]))
            .collect()
    }

    #[test]
    fn it_agrees_with_the_dense_solver() {
        let mut rng = StdRng::seed_from_u64(5);
        for round in 0..40 {
            let mut random = |r, c| DMatrix::from_fn(r, c, |_, _| rng.random_range(-1.0..1.0_f64));
            let (n, equal, rows) = (12, 3, 8);
            // Every other problem is a linear program.
            let root = random(5, n) * f64::from(round % 2);
            let p = root.tr_mul(&root);
            let q = random(n, 1).column(0).into_owned();
            let a = random(equal + rows, n);
            let center = &a * random(n, 1).column(0);

            let mut limits = vec![(-2.0, 2.0); n];
            limits[4] = (0.3, 0.3);
            let mut targets = Vec::new();
            for (row, &value) in center.iter().enumerate() {
                targets.push(if row < equal {
                    (value, value)
                } else {
                    (value - 0.1, value + 0.2)
                });
            }
            let sparse = SparseQp {
                p: entries(&p, true),
                q: q.clone(),
                a: entries(&a, false),
                targets,
                limits,
            };

            let mut fixed = DMatrix::zeros(equal + 1, n);
            fixed
                .view_mut((0, 0), (equal, n))
                .copy_from(&a.rows(0, equal));
            fixed[(equal, 4)] = 1.0;
            let mut to = center.rows(0, equal).into_owned().push(0.3);
            to[equal] = 0.3;
            let mut g = DMatrix::zeros(2 * (rows + n), n);
            let mut h = DVector::repeat(2 * (rows + n), 2.0);
            for i in 0..rows {
                g.row_mut(2 * i).copy_from(&a.row(equal + i));
                g.row_mut(2 * i + 1).copy_from(&-a.row(equal + i));
                h[2 * i] = center[equal + i] + 0.2;
                h[2 * i + 1] = 0.1 - center[equal + i];
            }
            for i in 0..n {
                g[(2 * (rows + i), i)] = 1.0;
                g[(2 * (rows + i) + 1, i)] = -1.0;
            }
            match (
                sparse.solve(),
                Qp::new(p, q).equal(fixed, to).at_most(g, h).solve(),
            ) {
                (Ok(ours), Ok(dense)) => {
                    // `Qp` stops at a mean gap of 1e-9 (1 + cost) for each of the 40 limits.
                    assert!((ours.cost - dense.cost).abs() < 1e-6, "{round}");
                    assert!((&ours.x - &dense.x).amax() < 1e-5, "{round}");
                    let mut slope = symmetric_times(&sparse.p, &ours.x) + &sparse.q;
                    add_transposed(&mut slope, &sparse.a, &ours.y);
                    for (i, slope) in slope.iter().enumerate() {
                        let is_inside = ours.x[i].abs() < 2.0 - 1e-6 && i != 4;
                        assert!(!is_inside || slope.abs() < 1e-7, "{round}: {slope}");
                    }
                    // Multipliers feel an error more, by the inverse of the smallest angle between limits.
                    for i in 0..rows {
                        let both = dense.z[2 * i] - dense.z[2 * i + 1];
                        let gap = (ours.y[equal + i] - both).abs();
                        assert!(gap < 1e-4 * (1.0 + both.abs()), "{round}: {gap}");
                    }
                }
                (ours, dense) => assert_eq!(ours.is_err(), dense.is_err(), "{round}"),
            }
        }
    }

    /// A number `x` that can change by 1 per step, on each branch of a tree. It has no limit and no cost of its own.
    #[test]
    fn unknowns_without_a_cost_do_not_spoil_the_pivots() {
        let nodes = 511;
        let free = (f64::NEG_INFINITY, f64::INFINITY);
        // x = x of the parent + up − down, −t ≤ x ≤ t. The cost is t + 0.1 (up + down), for the average branch.
        let share = |k: usize| 0.5_f64.powi((k + 1).ilog2().cast_signed());
        let mut qp = SparseQp {
            p: Vec::new(),
            q: DVector::from_fn(4 * nodes, |i, _| [0.0, 1.0, 0.1, 0.1][i % 4] * share(i / 4)),
            a: Vec::new(),
            targets: Vec::new(),
            limits: [free, free, (0.0, 1.0), (0.0, 1.0)].repeat(nodes),
        };
        for k in 0..nodes {
            let (row, x, t, up, down) = (3 * k, 4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3);
            qp.a.extend([(row, x, 1.0), (row, up, -1.0), (row, down, 1.0)]);
            if k > 0 {
                qp.a.push((row, (k - 1) / 2 * 4, -1.0));
            }
            let from = if k == 0 { 5.5 } else { 0.0 };
            qp.targets.push((from, from));
            qp.a.extend([(row + 1, x, 1.0), (row + 1, t, -1.0)]);
            qp.targets.push((f64::NEG_INFINITY, 0.0));
            qp.a.extend([(row + 2, x, 1.0), (row + 2, t, 1.0)]);
            qp.targets.push((0.0, f64::INFINITY));
        }
        // As fast as possible: 4.5 + 3.5 + 2.5 + 1.5 + 0.5, and 0.1 for each unit of the way.
        let best = qp.solve().unwrap();
        assert!((best.cost - 13.05).abs() < 1e-8, "{}", best.cost);
    }

    #[test]
    fn contradictions_and_endless_costs_are_errors() {
        let mut qp = SparseQp {
            p: Vec::new(),
            q: dvector![1.0, 1.0],
            a: vec![(0, 0, 1.0), (0, 1, 1.0)],
            targets: vec![(5.0, 5.0)],
            limits: vec![(0.0, 1.0); 2],
        };
        assert_eq!(qp.solve(), Err(NoSolution));
        qp.targets = vec![(f64::NEG_INFINITY, 1.0)];
        qp.limits = vec![(f64::NEG_INFINITY, f64::INFINITY); 2];
        assert_eq!(qp.solve(), Err(NoSolution));
    }
}
