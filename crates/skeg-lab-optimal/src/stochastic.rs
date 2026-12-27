//! Systems with noise: how a distribution moves, and where it settles.
//!
//! With noise, a state never comes to rest. What can come to rest is its distribution. A distribution
//! moves by a rule that is linear, however nonlinear the system is (the master equation). [`Chain`]
//! writes that rule down as a table: it cuts the state space into [`Cells`], and notes how likely one step
//! of `x[n+1] = f(x[n]) + noise` leads from each cell to each other one. Then questions about the far
//! future become linear algebra:
//!
//! - [`Chain::step`]: the distribution after one more step.
//! - [`Chain::stationary`]: where it settles, if nothing gets lost.
//! - [`Chain::metastable`]: for a system that fails sooner or later, how often it does, and what it looks
//!   like until then. A walking robot on rough ground is one.
//! - [`Chain::time_to_leave`]: how long it takes on average, from each cell.
//!
//! ```
//! use skeg::nalgebra::Vector1;
//! use skeg_lab_optimal::stochastic::{Cells, Chain, Edge};
//!
//! // A valley with walls of limited height: x' = −x + x³ and noise. Past ±1, it runs away.
//! let (h, sigma) = (0.1, 0.5);
//! let cells = Cells::new(Vector1::new(-1.5), Vector1::new(1.5), [400]);
//! let step = |x: &Vector1<f64>| x + (x.map(|x| x.powi(3)) - x) * h;
//! let chain = Chain::new(cells, step, Vector1::new(h * sigma), Edge::Lose);
//!
//! let seconds = h / chain.metastable().expect("it can leave").rate;
//!
//! // For small noise there is a formula (Kramers). The walls are 1/4 higher than the bottom.
//! let variance = h * sigma * sigma; // per second
//! let kramers = std::f64::consts::PI / 2_f64.sqrt() * (2.0 * 0.25 / variance).exp();
//! assert!(kramers > 1e9, "it stays for more than 30 years");
//! assert!((seconds / kramers - 1.0).abs() < 0.05);
//! ```
//!
//! # Rare events
//!
//! The interesting rates are often tiny, such as one failure in 10²⁵ steps. An ordinary eigenvalue solver
//! returns 1 minus that, which is 1. Here, no step subtracts one probability from another
//! (an elimination by Grassmann, Taksar and Heyman), so even such rates have about 10 correct digits
//! as an answer about the *table*.
//!
//! # How good the table is
//!
//! All states in a cell are treated alike, so the error falls with the square of the size of a cell. Cells should
//! be smaller than the noise of one step, by a factor of 2 or more. Without noise, choose
//! [many starting points](Chain::with_starts) per cell. (That is Ulam's method.)
//!
//! For a differential equation with noise, `dx = f dt + σ dW`, step with `x + f(x) dt` or something better, and a noise
//! of `σ √dt`. That adds an error in proportion to `dt`.
//!
//! # What it cannot do
//!
//! The number of cells grows with the power of the dimension, so one or two are practical. And the
//! elimination works on a full table: up to about 2000 cells. For more, use
//! [`settle`](Chain::settle), which only needs the entries that are not 0.

use nalgebra::{DMatrix, DVector, SVector};

/// A box of the state space, cut into equal cells.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cells<const D: usize> {
    low: SVector<f64, D>,
    size: SVector<f64, D>,
    counts: [usize; D],
}

impl<const D: usize> Cells<D> {
    /// The box from `low` to `high`, with so many cells along each axis.
    ///
    /// # Panics
    ///
    /// If the box is empty, or there are no cells.
    pub fn new(low: SVector<f64, D>, high: SVector<f64, D>, counts: [usize; D]) -> Self {
        assert!(
            (0..D).all(|i| low[i] < high[i] && counts[i] > 0),
            "the box must have a size and cells"
        );
        let size = SVector::from_fn(|i, _| (high[i] - low[i]) / counts[i] as f64);
        Self { low, size, counts }
    }

    /// The number of cells.
    #[expect(clippy::len_without_is_empty, reason = "it is never empty")]
    pub fn len(&self) -> usize {
        self.counts.iter().product()
    }

    /// How many there are along each axis.
    pub const fn counts(&self) -> [usize; D] {
        self.counts
    }

    /// Length, area or volume of one cell. A probability divided by it is a density.
    pub fn volume(&self) -> f64 {
        self.size.product()
    }

    /// The middle of a cell. The first axis changes fastest.
    pub fn center(&self, index: usize) -> SVector<f64, D> {
        let along = self.along(index);
        SVector::from_fn(|i, _| self.low[i] + (along[i] as f64 + 0.5) * self.size[i])
    }

    /// The cell that a state is in, or `None` outside of the box.
    pub fn find(&self, x: &SVector<f64, D>) -> Option<usize> {
        let mut index = 0;
        for i in (0..D).rev() {
            let k = ((x[i] - self.low[i]) / self.size[i]).floor();
            if !(k >= 0.0 && k < self.counts[i] as f64) {
                return None;
            }
            index = index * self.counts[i] + k as usize;
        }
        Some(index)
    }

    fn along(&self, mut index: usize) -> [usize; D] {
        self.counts.map(|count| {
            let k = index % count;
            index /= count;
            k
        })
    }
}

/// What happens to a state that leaves the box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// It is gone for good. For systems that can fail.
    Lose,
    /// It ends up in the nearest cell. For systems that would come back by themselves.
    Keep,
}

/// A table of how likely one step leads from each cell to each other one (a Markov chain).
#[derive(Clone, Debug, PartialEq)]
pub struct Chain<const D: usize> {
    cells: Cells<D>,
    /// For each cell, where it leads, and how likely. (The columns of the transition matrix.)
    next: Vec<Vec<(usize, f64)>>,
    /// For each cell, how likely it leads out.
    lost: Vec<f64>,
}

/// How a system behaves that fails at some point, before it does. From [`Chain::metastable`].
#[derive(Clone, Debug, PartialEq)]
pub struct Metastable {
    /// The probability to fail in the next step, for a system that has run for a while and not failed yet. `1 / rate` is
    /// the mean number of steps to failure from there.
    pub rate: f64,
    /// The distribution among those that have not failed yet. It hardly depends on the start.
    pub distribution: DVector<f64>,
}

impl<const D: usize> Chain<D> {
    /// The chain of `x[n+1] = f(x[n]) + w[n]` with independent Gaussian noise that has the standard deviation
    /// `noise` along each axis. It can be 0.
    pub fn new(
        cells: Cells<D>,
        step: impl FnMut(&SVector<f64, D>) -> SVector<f64, D>,
        noise: SVector<f64, D>,
        edge: Edge,
    ) -> Self {
        Self::with_starts(cells, step, noise, edge, 1)
    }

    /// Like [`new`](Self::new), but looks at a grid of `starts` states along each axis in each cell, and not
    /// only at the one in the middle. More of them pay off if the noise is smaller than a cell.
    ///
    /// # Panics
    ///
    /// If `starts` is 0, or `noise` is negative.
    pub fn with_starts(
        cells: Cells<D>,
        mut step: impl FnMut(&SVector<f64, D>) -> SVector<f64, D>,
        noise: SVector<f64, D>,
        edge: Edge,
        starts: usize,
    ) -> Self {
        assert!(starts > 0, "needs a state to start from");
        assert!(noise.iter().all(|s| *s >= 0.0), "noise cannot be negative");
        let total = cells.len();
        let inside = Cells {
            counts: [starts; D],
            size: cells.size / starts as f64,
            low: SVector::zeros(),
        };
        let share = 1.0 / inside.len() as f64;
        let mut row = vec![0.0; total];
        let (mut next, mut lost) = (Vec::with_capacity(total), Vec::with_capacity(total));
        for from in 0..total {
            let corner = cells.center(from) - cells.size * 0.5;
            let mut out = 0.0;
            for start in 0..inside.len() {
                let mean = step(&(corner + inside.center(start)));
                let axes: [Axis; D] = std::array::from_fn(|i| {
                    Axis::new(
                        mean[i],
                        noise[i],
                        cells.low[i],
                        cells.size[i],
                        cells.counts[i],
                        edge,
                    )
                });
                // Outside along any axis, without a difference of large numbers.
                out += share
                    * axes
                        .iter()
                        .fold(0.0, |o, axis| o + axis.outside * (1.0 - o));
                spread(&axes, &cells.counts, share, &mut row);
            }
            next.push(
                row.iter()
                    .enumerate()
                    .filter(|&(_, p)| *p > 0.0)
                    .map(|(to, p)| (to, *p))
                    .collect(),
            );
            row.fill(0.0);
            lost.push(out);
        }
        Self { cells, next, lost }
    }

    /// The same chain, except that it also ends as soon as it enters a cell whose center `is_end` accepts.
    ///
    /// Use it to ask how long something takes to happen (a first passage).
    #[must_use]
    pub fn ending(&self, is_end: impl Fn(&SVector<f64, D>) -> bool) -> Self {
        let ends: Vec<bool> = (0..self.cells.len())
            .map(|i| is_end(&self.cells.center(i)))
            .collect();
        let mut chain = self.clone();
        for (from, (next, lost)) in chain.next.iter_mut().zip(&mut chain.lost).enumerate() {
            if ends[from] {
                next.clear();
                *lost = 1.0;
            } else {
                *lost += next
                    .iter()
                    .filter(|(to, _)| ends[*to])
                    .map(|(_, p)| p)
                    .sum::<f64>();
                next.retain(|(to, _)| !ends[*to]);
            }
        }
        chain
    }

    /// The cells.
    pub const fn cells(&self) -> &Cells<D> {
        &self.cells
    }

    /// The transition matrix. Entry `(to, from)` is the probability of that step, and each column adds up to 1 if
    /// nothing gets lost.
    pub fn matrix(&self) -> DMatrix<f64> {
        let n = self.cells.len();
        let mut matrix = DMatrix::zeros(n, n);
        for (from, next) in self.next.iter().enumerate() {
            for &(to, p) in next {
                matrix[(to, from)] = p;
            }
        }
        matrix
    }

    /// The probability of each cell after one more step.
    ///
    /// # Panics
    ///
    /// If there is not one probability for each cell.
    pub fn step(&self, distribution: &DVector<f64>) -> DVector<f64> {
        assert_eq!(distribution.len(), self.cells.len(), "one for each cell");
        let mut after = DVector::zeros(distribution.len());
        for (next, before) in self.next.iter().zip(distribution.iter()) {
            for &(to, p) in next {
                after[to] += p * before;
            }
        }
        after
    }

    /// The distribution that `start` settles at, by taking steps until it changes by less than `tolerance` in
    /// total per step, or `None` if `limit` steps are not enough.
    ///
    /// What gets lost is made up for, so for a system that can fail it is the
    /// [metastable](Self::metastable) one. Slow if the system seldom changes between two valleys: then use
    /// [`stationary`](Self::stationary).
    ///
    /// # Panics
    ///
    /// If there is not one probability for each cell.
    pub fn settle(
        &self,
        start: &DVector<f64>,
        tolerance: f64,
        limit: usize,
    ) -> Option<DVector<f64>> {
        let mut now = start / start.sum();
        for _ in 0..limit {
            let mut after = self.step(&now);
            after /= after.sum();
            let change = (&after - &now).abs().sum();
            now = after;
            if change < tolerance {
                return Some(now);
            }
        }
        None
    }

    /// The distribution that no longer changes. `None` if something gets lost, or if some cells never lead to the first
    /// one, because then there can be several such distributions.
    pub fn stationary(&self) -> Option<DVector<f64>> {
        if self.lost.iter().any(|p| *p > 0.0) {
            return None;
        }
        let n = self.cells.len();
        let table = self.eliminated();
        // Cell by cell, from what flows in from those before it.
        let mut p = DVector::zeros(n);
        p[0] = 1.0;
        for k in 1..n {
            let inflow: f64 = (0..k).map(|i| p[i] * table.rows[(k, i)]).sum();
            if table.pivots[k] <= 0.0 {
                return None;
            }
            p[k] = inflow / table.pivots[k];
        }
        let sum = p.sum();
        Some(p / sum)
    }

    /// The mean number of steps until the system fails, from each cell. `None` if it never does from some of them.
    ///
    /// (The mean first-passage time.)
    pub fn time_to_leave(&self) -> Option<DVector<f64>> {
        let table = self.eliminated();
        table
            .solve_back(&DVector::repeat(self.cells.len(), 1.0))
            .filter(|t| t.iter().all(|t| t.is_finite()))
    }

    /// The failure rate, and the distribution before the failure. `None` if it never fails from some cells, or if the
    /// distribution keeps depending on the start.
    ///
    /// (The largest eigenvalue of the transition matrix, `1 − rate`, and its eigenvector.)
    pub fn metastable(&self) -> Option<Metastable> {
        let n = self.cells.len();
        let table = self.eliminated();
        let mut distribution = DVector::repeat(n, 1.0 / n as f64);
        let mut rate = f64::INFINITY;
        // Power iteration with (I − T)⁻¹. Its values are the expected numbers of visits, and there is
        // nothing to subtract. The first one dwarfs the others if failures are rare.
        for _ in 0..10_000 {
            let visits = table.solve_forward(&distribution)?;
            let sum = visits.sum();
            if !sum.is_finite() {
                return None;
            }
            let next = visits / sum;
            let change = (&next - &distribution).abs().sum();
            distribution = next;
            let before = rate;
            rate = 1.0 / sum;
            if change < 1e-13 && (rate - before).abs() <= 1e-13 * rate {
                return Some(Metastable { rate, distribution });
            }
        }
        None
    }

    /// Eliminates cells from the last to the first. The rest is the chain that only counts visits to those that are left.
    fn eliminated(&self) -> Eliminated {
        let n = self.cells.len();
        // Entry (to, from).
        let mut rows = self.matrix();
        let mut lost = self.lost.clone();
        let mut pivots = vec![0.0; n];
        for k in (0..n).rev() {
            // The probability to leave k at all. The diagonal is not needed.
            let away: f64 = (0..k).map(|to| rows[(to, k)]).sum::<f64>() + lost[k];
            pivots[k] = away;
            if away <= 0.0 {
                continue;
            }
            let into: Vec<(usize, f64)> = (0..k)
                .filter_map(|from| {
                    let p = rows[(k, from)];
                    (p > 0.0).then_some((from, p / away))
                })
                .collect();
            let gone = lost[k];
            for (from, factor) in into {
                let (mut to, out) = rows.columns_range_pair_mut(from, k);
                for (to, out) in to.iter_mut().zip(out.iter()).take(k) {
                    *to += factor * out;
                }
                lost[from] += factor * gone;
            }
        }
        Eliminated { rows, pivots }
    }
}

/// `I − T` as a product of two triangles, without a single subtraction.
struct Eliminated {
    /// Entry `(to, from)`: when `max(to, from)` was eliminated, the probability of that step.
    rows: DMatrix<f64>,
    /// The probability to leave each cell for one before it, or for good.
    pivots: Vec<f64>,
}

impl Eliminated {
    /// Solves `(I − T) x = b`: the expected visits to each cell for a start from `b`.
    fn solve_forward(&self, b: &DVector<f64>) -> Option<DVector<f64>> {
        let n = b.len();
        let mut x = b.clone();
        // Starts in a cell that was eliminated turn into starts in the ones before it.
        for k in (0..n).rev() {
            if self.pivots[k] <= 0.0 {
                return None;
            }
            x[k] /= self.pivots[k];
            for to in 0..k {
                x[to] += self.rows[(to, k)] * x[k];
            }
        }
        // Visits to a later cell come from the ones before it.
        for k in 0..n {
            let inflow: f64 = (0..k).map(|from| self.rows[(k, from)] * x[from]).sum();
            x[k] += inflow / self.pivots[k];
        }
        Some(x)
    }

    /// Solves `(I − Tᵀ) x = b`: what is collected on the way out, if each visit to a cell is worth `b`.
    fn solve_back(&self, b: &DVector<f64>) -> Option<DVector<f64>> {
        let n = b.len();
        let mut x = b.clone();
        for k in (0..n).rev() {
            if self.pivots[k] <= 0.0 {
                return None;
            }
            x[k] /= self.pivots[k];
            for from in 0..k {
                x[from] += self.rows[(k, from)] * x[k];
            }
        }
        for k in 0..n {
            let onward: f64 = (0..k).map(|to| self.rows[(to, k)] * x[to]).sum();
            x[k] += onward / self.pivots[k];
        }
        Some(x)
    }
}

/// How likely a normal distribution hits each cell along one axis.
struct Axis {
    first: usize,
    inside: Vec<f64>,
    outside: f64,
}

impl Axis {
    fn new(mean: f64, sigma: f64, low: f64, size: f64, count: usize, edge: Edge) -> Self {
        let high = low + size * count as f64;
        if sigma == 0.0 || !mean.is_finite() {
            let k = ((mean - low) / size).floor();
            let is_inside = k >= 0.0 && k < count as f64;
            if !is_inside && (edge == Edge::Lose || mean.is_nan()) {
                return Self {
                    first: 0,
                    inside: Vec::new(),
                    outside: 1.0,
                };
            }
            return Self {
                first: k.clamp(0.0, (count - 1) as f64) as usize,
                inside: vec![1.0],
                outside: 0.0,
            };
        }
        // Beyond 38 sigma, not even the smallest number is left.
        let reach = |x: f64| ((x - low) / size).floor().clamp(0.0, (count - 1) as f64) as usize;
        let (first, last) = (reach(mean - 38.0 * sigma), reach(mean + 38.0 * sigma));
        let z = |k: usize| (low + size * k as f64 - mean) / sigma;
        let mut inside: Vec<f64> = (first..=last).map(|k| between(z(k), z(k + 1))).collect();
        let below = normal_tail(-(low - mean) / sigma);
        let above = normal_tail((high - mean) / sigma);
        let outside = match edge {
            Edge::Lose => below + above,
            Edge::Keep => {
                // If the box is out of reach, the nearest cell gets everything.
                if first == 0 {
                    inside[0] += below;
                }
                if last == count - 1 {
                    inside[last - first] += above;
                }
                0.0
            }
        };
        Self {
            first,
            inside,
            outside,
        }
    }
}

/// Adds the products of the probabilities along each axis to `row`.
fn spread<const D: usize>(axes: &[Axis; D], counts: &[usize; D], share: f64, row: &mut [f64]) {
    let mut places = vec![(0, share)];
    let mut stride = 1;
    for (axis, count) in axes.iter().zip(counts) {
        places = places
            .iter()
            .flat_map(|&(index, p)| {
                axis.inside
                    .iter()
                    .enumerate()
                    .map(move |(k, q)| (index + (axis.first + k) * stride, p * q))
            })
            .filter(|(_, p)| *p > 0.0)
            .collect();
        stride *= count;
    }
    for (index, p) in places {
        row[index] += p;
    }
}

/// The probability that a standard normal number is above `z`, to about 14 digits however small it is.
///
/// ```
/// use skeg_lab_optimal::stochastic::normal_tail;
///
/// assert_eq!(normal_tail(0.0), 0.5);
/// assert!((normal_tail(1.0) - 0.158_655_253_931_457).abs() < 1e-14);
/// assert!((normal_tail(10.0) / 7.619_853_024_160_53e-24 - 1.0).abs() < 1e-13);
/// ```
pub fn normal_tail(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z < 0.0 {
        return 1.0 - normal_tail(-z);
    }
    let density = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    if z < 3.0 {
        // Φ(z) − ½ = φ(z) (z + z³/3 + z⁵/15 + …)
        let (mut term, mut sum, mut k) = (z, z, 1.0);
        while term > 1e-17 * sum {
            k += 2.0;
            term *= z * z / k;
            sum += term;
        }
        0.5 - density * sum
    } else {
        // Laplace's continued fraction, from the inside out.
        let inner = (1..=100).rev().fold(z, |inner, k| z + f64::from(k) / inner);
        density / inner
    }
}

/// The probability of a standard normal number between `a` and `b`, on the side where it is small.
fn between(a: f64, b: f64) -> f64 {
    if a >= 0.0 {
        normal_tail(a) - normal_tail(b)
    } else if b <= 0.0 {
        normal_tail(-b) - normal_tail(-a)
    } else {
        1.0 - normal_tail(-a) - normal_tail(b)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix2, Vector1, Vector2};

    use super::*;

    /// Two cells with fixed probabilities to change, or to be lost.
    fn two(there: f64, back: f64, lost: [f64; 2]) -> Chain<1> {
        Chain {
            cells: Cells::new(Vector1::new(0.0), Vector1::new(2.0), [2]),
            next: vec![
                vec![(0, 1.0 - there - lost[0]), (1, there)],
                vec![(0, back), (1, 1.0 - back - lost[1])],
            ],
            lost: lost.to_vec(),
        }
    }

    #[test]
    fn two_cells_have_formulas() {
        let settled = two(1e-20, 3e-20, [0.0; 2]).stationary().unwrap();
        assert!((settled[0] - 0.75).abs() < 1e-15 && (settled[1] - 0.25).abs() < 1e-15);
        // Only the second one leaks. From it, t₂ = 1 + back t₁ + stay t₂ and t₁ = 1/there + t₂.
        let (there, back, leak) = (0.1, 0.2, 1e-18);
        let chain = two(there, back, [0.0, leak]);
        let times = chain.time_to_leave().unwrap();
        let t2 = (1.0 + back / there) / leak;
        assert!((times[1] / t2 - 1.0).abs() < 1e-14);
        // A third of the time in the second, which leaks.
        let slow = chain.metastable().unwrap();
        assert!((slow.rate / (leak / 3.0) - 1.0).abs() < 1e-12, "{slow:?}");
        assert!(chain.stationary().is_none());
        assert!(two(0.1, 0.1, [0.0; 2]).time_to_leave().is_none());
        assert!(two(0.0, 0.0, [0.0; 2]).stationary().is_none());
    }

    #[test]
    fn cells_know_their_place() {
        let cells = Cells::new(Vector2::new(-1.0, 0.0), Vector2::new(1.0, 3.0), [4, 3]);
        assert_eq!(cells.len(), 12);
        for i in 0..12 {
            assert_eq!(cells.find(&cells.center(i)), Some(i));
        }
        assert_eq!(cells.center(1), Vector2::new(-0.25, 0.5));
        assert_eq!(cells.find(&Vector2::new(1.01, 1.0)), None);
        assert_eq!(cells.find(&Vector2::new(f64::NAN, 1.0)), None);
    }

    #[test]
    fn nothing_gets_lost_unnoticed() {
        let cells = Cells::new(Vector2::new(-1.0, -1.0), Vector2::new(1.0, 1.0), [10, 8]);
        let turn = Matrix2::new(0.9, 0.5, -0.5, 0.9);
        for edge in [Edge::Lose, Edge::Keep] {
            let chain = Chain::with_starts(cells, |x| turn * x, Vector2::new(0.2, 0.3), edge, 2);
            for (next, lost) in chain.next.iter().zip(&chain.lost) {
                let sum: f64 = next.iter().map(|(_, p)| p).sum();
                assert!((sum + lost - 1.0).abs() < 1e-14, "{edge:?}: {sum} {lost}");
            }
            assert_eq!(edge == Edge::Keep, chain.lost.iter().all(|p| *p == 0.0));
        }
    }

    #[test]
    fn both_ways_to_settle_agree() {
        let cells = Cells::new(Vector2::new(-2.0, -2.0), Vector2::new(2.0, 2.0), [20, 20]);
        let turn = Matrix2::new(0.7, 0.5, -0.5, 0.7);
        let noise = Vector2::new(0.3, 0.3);
        let start = DVector::repeat(400, 1.0);
        let kept = Chain::new(cells, |x| turn * x, noise, Edge::Keep);
        let gap = kept.stationary().unwrap() - kept.settle(&start, 1e-15, 1000).unwrap();
        assert!(gap.amax() < 1e-13, "{}", gap.amax());
        let leaky = Chain::new(cells, |x| turn * x, noise, Edge::Lose);
        let slow = leaky.metastable().unwrap();
        let gap = &slow.distribution - leaky.settle(&start, 1e-15, 1000).unwrap();
        assert!(gap.amax() < 1e-13, "{}", gap.amax());
        // What is lost in a step is the rate.
        let kept = leaky.step(&slow.distribution).sum();
        assert!((1.0 - kept - slow.rate).abs() < 1e-14);
    }
}
