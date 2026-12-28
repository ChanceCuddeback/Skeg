//! Polytopes and invariant sets for linear systems.
//!
//! A [`Polytope`] is a set with flat sides, `{x : G x ≤ h}`. With a linear system and limits like that, two
//! questions have an exact answer, and the answer is a polytope again:
//!
//! - From which states does a gain never run into a limit, however long it runs?
//!   [`largest_invariant`] (the maximal positively invariant set, or maximal output admissible set).
//! - From which states is there any input at all that keeps the limits forever?
//!   [`largest_controllable`] (the maximal control invariant set).
//!
//! The first one is what makes model predictive control safe to repeat: a plan that has to end in
//! there can always be continued. [`Terminal`] bundles it with the gain and the cost that go with it.
//! See [`explicit_mpc`](crate::explicit_mpc).
//!
//! ```
//! use skeg_lab_optimal::{invariant::Polytope, nalgebra::dvector};
//!
//! let room = Polytope::boxed(&dvector![-1.0, -1.0], &dvector![1.0, 1.0]);
//! let robot = Polytope::boxed(&dvector![-0.2, -0.1], &dvector![0.2, 0.1]);
//! // Where the center of the robot may be so that all of it is in the room.
//! let free = room.pontryagin_difference(&robot).expect("the robot has a size");
//! assert!(free.contains(&dvector![0.79, 0.89], 0.0));
//! assert!(!free.contains(&dvector![0.81, 0.0], 0.0));
//! ```

use nalgebra::{DMatrix, DVector, SMatrix, Vector2};
use skeg::design::{Sampled, lqr};

use crate::qp::Qp;

/// Distances below this count as 0 when sides are compared. The linear programs are good to about 1e-9.
const TINY: f64 = 1e-7;

/// All points `x` with `G x ≤ h`.
///
/// It may be unbounded or empty. Each row of `G` has a length of 1, so that `h - G x` are distances.
#[derive(Clone, Debug, PartialEq)]
pub struct Polytope {
    g: DMatrix<f64>,
    h: DVector<f64>,
}

impl Polytope {
    /// `{x : G x ≤ h}`. It scales the rows, and drops those without a direction that say nothing.
    ///
    /// # Panics
    ///
    /// If `G` and `h` have different numbers of rows, or if a number is NaN.
    pub fn new(g: DMatrix<f64>, h: DVector<f64>) -> Self {
        assert_eq!(g.nrows(), h.len(), "one limit for each row");
        assert!(!g.iter().chain(h.iter()).any(|x| x.is_nan()), "NaN");
        let (mut g, mut h) = (g, h);
        let mut keep = Vec::new();
        for i in 0..h.len() {
            let length = g.row(i).norm();
            if length > 1e-13 {
                g.row_mut(i).unscale_mut(length);
                h[i] /= length;
                if h[i] < f64::INFINITY {
                    keep.push(i);
                }
            } else if h[i] < 0.0 {
                // 0 ≤ h is wrong everywhere, so the set is empty. Keep a row that says so.
                g.row_mut(i).fill(0.0);
                h[i] = -1.0;
                keep.push(i);
            }
        }
        Self {
            g: g.select_rows(&keep),
            h: h.select_rows(&keep),
        }
    }

    /// Each number between a lowest and a highest value. Infinity means that there is no limit.
    ///
    /// # Panics
    ///
    /// If the sizes differ or a number is NaN.
    pub fn boxed(low: &DVector<f64>, high: &DVector<f64>) -> Self {
        let n = low.len();
        assert_eq!(n, high.len(), "as many lower as upper limits");
        let mut g = DMatrix::zeros(2 * n, n);
        let mut h = DVector::zeros(2 * n);
        for i in 0..n {
            g[(i, i)] = 1.0;
            h[i] = high[i];
            g[(n + i, i)] = -1.0;
            h[n + i] = -low[i];
        }
        Self::new(g, h)
    }

    /// The number of coordinates.
    pub fn dim(&self) -> usize {
        self.g.ncols()
    }

    /// `G`, one row of length 1 for each side. They point outward.
    pub const fn g(&self) -> &DMatrix<f64> {
        &self.g
    }

    /// `h`, how far away each side is from 0.
    pub const fn h(&self) -> &DVector<f64> {
        &self.h
    }

    /// Whether a point is in it, or outside of a side by no more than `tolerance`.
    pub fn contains(&self, x: &DVector<f64>, tolerance: f64) -> bool {
        (&self.g * x - &self.h).iter().all(|&out| out <= tolerance)
    }

    /// How far it reaches in a direction: the largest `direction · x` in it. (Support function.)
    ///
    /// `None` if it reaches infinitely far, or if it is empty.
    pub fn support(&self, direction: &DVector<f64>) -> Option<f64> {
        let length = direction.norm();
        if length == 0.0 {
            return Some(0.0);
        }
        let best = Qp::linear(-direction / length)
            .at_most(self.g.clone(), self.h.clone())
            .solve()
            .ok()?;
        Some(-best.cost * length)
    }

    /// The center and the radius of a largest ball that fits in. (Chebyshev center.)
    ///
    /// The radius is negative if the set is empty: it says by how much the sides miss each other. It is
    /// never above `1e3`, also if there is room for more. `None` if there is no ball because a row
    /// without a direction is wrong everywhere, or if the numbers are badly scaled.
    pub fn center(&self) -> Option<(DVector<f64>, f64)> {
        const MOST: f64 = 1e3;
        let (k, n) = self.g.shape();
        // Unknown: the center and the radius. The box around the center keeps unbounded sets in reach.
        let far = 1e4 + 2.0 * self.h.iter().fold(0.0, |m: f64, h| m.max(h.abs()));
        let mut g = DMatrix::zeros(k + 1 + 2 * n, n + 1);
        let mut h = DVector::repeat(k + 1 + 2 * n, far);
        g.view_mut((0, 0), (k, n)).copy_from(&self.g);
        h.rows_mut(0, k).copy_from(&self.h);
        for i in 0..k {
            g[(i, n)] = self.g.row(i).norm();
        }
        g[(k, n)] = 1.0;
        h[k] = MOST;
        for i in 0..n {
            g[(k + 1 + i, i)] = 1.0;
            g[(k + 1 + n + i, i)] = -1.0;
        }
        let mut q = DVector::zeros(n + 1);
        q[n] = -1.0;
        let best = Qp::linear(q).at_most(g, h).solve().ok()?;
        Some((best.x.rows(0, n).into_owned(), best.x[n]))
    }

    /// Whether nothing is in it. A set without an inside, such as a single point, may count as empty.
    pub fn is_empty(&self) -> bool {
        self.center().is_none_or(|(_, radius)| radius < 1e-9)
    }

    /// Whether all of another set is in this one, give or take `tolerance`.
    ///
    /// The other one must not be empty.
    pub fn contains_set(&self, other: &Self, tolerance: f64) -> bool {
        (0..self.h.len()).all(|i| {
            let reach = other.support(&self.g.row(i).transpose());
            reach.is_some_and(|reach| reach <= self.h[i] + tolerance)
        })
    }

    /// What is in both.
    ///
    /// # Panics
    ///
    /// If they have different numbers of coordinates.
    #[must_use]
    pub fn intersection(&self, other: &Self) -> Self {
        assert_eq!(self.dim(), other.dim(), "sets in the same space");
        let k = self.h.len();
        let mut g = self.g.clone().resize_vertically(k + other.h.len(), 0.0);
        g.rows_mut(k, other.h.len()).copy_from(&other.g);
        let mut h = self.h.clone().resize_vertically(g.nrows(), 0.0);
        h.rows_mut(k, other.h.len()).copy_from(&other.h);
        Self { g, h }
    }

    /// All `x` for which `M x + c` is in this set.
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    #[must_use]
    pub fn preimage(&self, m: &DMatrix<f64>, c: &DVector<f64>) -> Self {
        Self::new(&self.g * m, &self.h - &self.g * c)
    }

    /// All points that stay in this set whatever is added from `other`. (Pontryagin or Minkowski
    /// difference, or erosion.)
    ///
    /// The result can be empty. `None` if `other` is empty, or reaches infinitely far towards a side.
    pub fn pontryagin_difference(&self, other: &Self) -> Option<Self> {
        let mut h = self.h.clone();
        for i in 0..h.len() {
            h[i] -= other.support(&self.g.row(i).transpose())?;
        }
        Some(Self {
            g: self.g.clone(),
            h,
        })
    }

    /// The same set, without the sides that do not matter. (Minimal or irredundant representation.)
    ///
    /// Do not use it for an empty set.
    #[must_use]
    pub fn minimal(&self) -> Self {
        let mut keep: Vec<usize> = (0..self.h.len()).collect();
        for i in 0..self.h.len() {
            // Without the others, how far would it reach? The side itself, moved out, keeps that finite.
            let rows: Vec<usize> = keep
                .iter()
                .copied()
                .filter(|&j| j != i)
                .chain([i])
                .collect();
            let (g, mut h) = (self.g.select_rows(&rows), self.h.select_rows(&rows));
            h[rows.len() - 1] += 1.0;
            let moved = Self { g, h };
            let reach = moved.support(&self.g.row(i).transpose());
            if reach.is_some_and(|reach| reach <= self.h[i] + TINY) {
                keep.retain(|&j| j != i);
            }
        }
        Self {
            g: self.g.select_rows(&keep),
            h: self.h.select_rows(&keep),
        }
    }

    /// The lowest and the highest value of each coordinate. `None` if it is empty or unbounded.
    pub fn bounding_box(&self) -> Option<(DVector<f64>, DVector<f64>)> {
        let n = self.dim();
        let mut low = DVector::zeros(n);
        let mut high = DVector::zeros(n);
        for i in 0..n {
            let axis = DVector::from_fn(n, |j, _| f64::from(u8::from(i == j)));
            high[i] = self.support(&axis)?;
            low[i] = -self.support(&-axis)?;
        }
        Some((low, high))
    }

    /// The corners of a set in the plane, counterclockwise. Of an unbounded set, those that exist.
    ///
    /// # Panics
    ///
    /// If it is not in the plane.
    pub fn vertices(&self) -> Vec<Vector2<f64>> {
        assert_eq!(self.dim(), 2, "corners are only for sets in the plane");
        let row = |i: usize| (self.g[(i, 0)], self.g[(i, 1)], self.h[i]);
        let mut corners: Vec<Vector2<f64>> = Vec::new();
        for i in 0..self.h.len() {
            for j in 0..i {
                let ((a, b, e), (c, d, f)) = (row(i), row(j));
                let det = a * d - b * c;
                if det.abs() < 1e-10 {
                    continue;
                }
                let corner = Vector2::new(e * d - b * f, a * f - e * c) / det;
                let tolerance = TINY * (1.0 + corner.amax());
                if self.contains(&DVector::from_column_slice(corner.as_slice()), tolerance)
                    && corners
                        .iter()
                        .all(|c| (c - corner).amax() > 10.0 * tolerance)
                {
                    corners.push(corner);
                }
            }
        }
        let middle = corners.iter().sum::<Vector2<f64>>() / corners.len().max(1) as f64;
        let angle = |c: &Vector2<f64>| (c.y - middle.y).atan2(c.x - middle.x);
        corners.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
        corners
    }

    /// What remains if the last coordinate may be anything: all `x` for which there is a `y` so that
    /// `(x, y)` is in this set. (Projection, by Fourier–Motzkin elimination.)
    ///
    /// Do not use it for an empty set.
    ///
    /// # Panics
    ///
    /// If there is only one coordinate.
    #[must_use]
    pub fn without_last(&self) -> Self {
        let n = self.dim() - 1;
        assert!(n > 0, "nothing would remain");
        let mut rows: Vec<(DVector<f64>, f64)> = Vec::new();
        let slope = |i: usize| self.g[(i, n)];
        let part = |i: usize| self.g.row(i).columns(0, n).transpose();
        for i in 0..self.h.len() {
            if slope(i).abs() < 1e-12 {
                rows.push((part(i), self.h[i]));
            } else if slope(i) > 0.0 {
                // It limits `y` from above. There is room if that is not below any limit from below.
                for j in (0..self.h.len()).filter(|&j| slope(j) <= -1e-12) {
                    let (up, down) = (slope(i), -slope(j));
                    rows.push((
                        part(i) * down + part(j) * up,
                        self.h[i] * down + self.h[j] * up,
                    ));
                }
            }
        }
        let g = DMatrix::from_fn(rows.len(), n, |i, j| rows[i].0[j]);
        let h = DVector::from_iterator(rows.len(), rows.iter().map(|row| row.1));
        Self::new(g, h).minimal()
    }
}

/// All states from which `next = a * state` never leaves `allowed`. (Maximal positively invariant set;
/// Gilbert and Tan, 1991.)
///
/// It asks where the state is allowed to be after 1, 2, 3 … steps, until a step adds nothing new. That
/// happens after a finite number of steps if `a` is stable, and if `allowed` is bounded and has 0 inside.
///
/// `None` if it is not done after `most` steps.
///
/// # Panics
///
/// If the sizes do not match.
pub fn largest_invariant(a: &DMatrix<f64>, allowed: &Polytope, most: usize) -> Option<Polytope> {
    assert_eq!(a.shape(), (allowed.dim(), allowed.dim()), "A must match");
    let mut set = allowed.minimal();
    let first = set.clone();
    let mut power = a.clone();
    for _ in 0..most {
        let later = first.preimage(&power, &DVector::zeros(allowed.dim()));
        let news: Vec<usize> = (0..later.h.len())
            .filter(|&i| {
                let reach = set.support(&later.g.row(i).transpose());
                reach.is_none_or(|reach| reach > later.h[i] + TINY)
            })
            .collect();
        if news.is_empty() {
            return Some(set.minimal());
        }
        set = set.intersection(&Polytope {
            g: later.g.select_rows(&news),
            h: later.h.select_rows(&news),
        });
        power *= a;
    }
    None
}

/// All `states` from which some allowed input leads into `target` in one step. (Predecessor or one-step
/// controllable set.)
///
/// # Panics
///
/// If the sizes do not match.
pub fn one_step_back<const N: usize, const M: usize>(
    model: &Sampled<f64, N, M>,
    states: &Polytope,
    inputs: &Polytope,
    target: &Polytope,
) -> Polytope {
    // In the space of states and inputs, all of it is a polytope. Then forget about the input.
    let mut both = dynamic(&model.transition).resize_horizontally(N + M, 0.0);
    both.columns_mut(N, M).copy_from(&model.input);
    let state = DMatrix::<f64>::identity(N, N + M);
    let input = DMatrix::from_fn(M, N + M, |i, j| f64::from(u8::from(j == N + i)));
    let mut set = target
        .preimage(&both, &DVector::zeros(N))
        .intersection(&states.preimage(&state, &DVector::zeros(N)))
        .intersection(&inputs.preimage(&input, &DVector::zeros(M)));
    for _ in 0..M {
        set = set.without_last();
    }
    set
}

/// All states from which there is a way to keep the limits forever. (Maximal control invariant set.)
///
/// Outside of it, every controller runs into a limit sooner or later.
///
/// It starts with all `states` and removes those that cannot stay for 1, 2, 3 … steps. That need not
/// end, so `None` if a step still changes more than about `tolerance` after `most` of them, or if nothing
/// remains. What is still in the result can be up to that much too large.
///
/// # Panics
///
/// If the sizes do not match.
pub fn largest_controllable<const N: usize, const M: usize>(
    model: &Sampled<f64, N, M>,
    states: &Polytope,
    inputs: &Polytope,
    tolerance: f64,
    most: usize,
) -> Option<Polytope> {
    let mut set = states.minimal();
    for _ in 0..most {
        let back = one_step_back(model, states, inputs, &set);
        if back.is_empty() {
            return None;
        }
        let done = back.contains_set(&set, tolerance.max(TINY));
        set = back;
        if done {
            return Some(set);
        }
    }
    None
}

/// How a plan has to end so that it can always be continued: a gain, what it costs from there on, and
/// where it never runs into a limit.
///
/// Demand that a plan ends in [`set`](Self::set), and count its last state with [`cost`](Self::cost).
/// Then the gain is always one way to go on. So there is a plan again in the next step (recursive
/// feasibility), and the cost of the best plan goes down from step to step (a Lyapunov function). See
/// Mayne, Rawlings, Rao and Scokaert, "Constrained model predictive control: Stability and optimality", 2000.
#[derive(Clone, Debug, PartialEq)]
pub struct Terminal<const N: usize, const M: usize> {
    /// The LQR gain. The input is `-gain * state`.
    pub gain: SMatrix<f64, M, N>,
    /// `x' * cost * x` is what the LQR pays from `x` to the end of time.
    pub cost: SMatrix<f64, N, N>,
    /// Where that gain keeps all limits forever.
    pub set: Polytope,
}

impl<const N: usize, const M: usize> Terminal<N, M> {
    /// For a cost of `x' * error * x + u' * effort * u` in each step.
    ///
    /// `None` if there is no stable LQR, or if its largest invariant set is not found within 1000 steps.
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    pub fn new(
        model: &Sampled<f64, N, M>,
        error: &SMatrix<f64, N, N>,
        effort: &SMatrix<f64, M, M>,
        states: &Polytope,
        inputs: &Polytope,
    ) -> Option<Self> {
        let gain = lqr(model, error, effort).ok()?;
        let closed = model.transition - model.input * gain;
        // What it costs for ever: add up twice as many steps in each round.
        let mut cost = error + gain.transpose() * effort * gain;
        let mut power = closed;
        while power.norm() > 1e-12 {
            cost += power.transpose() * cost * power;
            power *= power;
        }
        let cost = (cost + cost.transpose()) * 0.5;
        let allowed = states.intersection(&inputs.preimage(&-dynamic(&gain), &DVector::zeros(M)));
        let set = largest_invariant(&dynamic(&closed), &allowed, 1000)?;
        Some(Self { gain, cost, set })
    }
}

/// The same matrix, but its size is only known at run time.
pub(crate) fn dynamic<const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> DMatrix<f64> {
    DMatrix::from_column_slice(R, C, m.as_slice())
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix2, dmatrix, dvector};

    use super::*;

    fn square() -> Polytope {
        Polytope::boxed(&dvector![-1.0, -1.0], &dvector![1.0, 1.0])
    }

    /// `|x| + |y| ≤ 1`.
    fn diamond() -> Polytope {
        Polytope::new(
            dmatrix![1.0, 1.0; 1.0, -1.0; -1.0, 1.0; -1.0, -1.0],
            DVector::repeat(4, 1.0),
        )
    }

    #[test]
    fn a_square_is_a_square() {
        let set = square();
        assert!((set.support(&dvector![3.0, -4.0]).unwrap() - 7.0).abs() < 1e-7);
        let (center, radius) = set.center().unwrap();
        assert!(center.amax() < 1e-6 && (radius - 1.0).abs() < 1e-7);
        let (low, high) = set.bounding_box().unwrap();
        assert!((low - dvector![-1.0, -1.0]).amax() < 1e-7);
        assert!((high - dvector![1.0, 1.0]).amax() < 1e-7);
        let corners = set.vertices();
        let expected = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        assert_eq!(corners.len(), 4);
        for (corner, (x, y)) in corners.iter().zip(expected) {
            assert!((corner - Vector2::new(x, y)).amax() < 1e-12, "{corner}");
        }
    }

    #[test]
    fn sides_that_do_not_matter_go() {
        // The square is in the way of nothing, one corner is cut off, and one side is there twice.
        let extra = Polytope::new(
            dmatrix![1.0, 1.0; 1.0, 1.0; 2.0, 0.0; 0.3, 0.1; 0.0, 0.0],
            dvector![1.5, 2.0, 2.0, 9.0, 1.0],
        );
        assert_eq!(extra.h().len(), 4, "a row without a direction says nothing");
        let set = square().intersection(&extra);
        let small = set.minimal();
        assert_eq!(small.h().len(), 5, "{small:?}");
        assert_eq!(small.vertices().len(), 5);
        assert!(small.contains_set(&set, 1e-6) && set.contains_set(&small, 1e-6));
    }

    #[test]
    fn a_square_without_a_diamond() {
        // The diamond reaches 1 along the axes, so a square of 1.5 shrinks to 0.5.
        let big = Polytope::boxed(&dvector![-1.5, -1.5], &dvector![1.5, 1.5]);
        let rest = big.pontryagin_difference(&diamond()).unwrap();
        assert!((rest.h() - DVector::repeat(4, 0.5)).amax() < 1e-7);
        // The other way round, only the corners of the square count: |x| + |y| ≤ 3 - 2.
        let mut big = diamond();
        big.h *= 3.0;
        let rest = big.pontryagin_difference(&square()).unwrap();
        assert!(
            rest.contains(&dvector![0.99, 0.0], 0.0) && !rest.contains(&dvector![1.01, 0.0], 0.0)
        );
        // Something larger does not fit in at all.
        assert!(
            diamond()
                .pontryagin_difference(&square())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn unbounded_and_empty_sets() {
        let half = Polytope::new(dmatrix![1.0, 0.0], dvector![1.0]);
        assert!(!half.is_empty());
        assert_eq!(half.support(&dvector![0.0, 1.0]), None);
        assert_eq!(half.bounding_box(), None);
        assert!((half.support(&dvector![2.0, 0.0]).unwrap() - 2.0).abs() < 1e-7);
        assert_eq!(square().pontryagin_difference(&half), None);
        let nothing = half.intersection(&Polytope::new(dmatrix![-1.0, 0.0], dvector![-2.0]));
        assert!(nothing.is_empty());
        assert!((nothing.center().unwrap().1 + 0.5).abs() < 1e-7);
        assert!(Polytope::new(dmatrix![0.0, 0.0], dvector![-3.0]).is_empty());
    }

    #[test]
    fn a_shadow_and_a_preimage() {
        // The shadow of the octahedron |x| + |y| + |z| ≤ 1 on the plane is the diamond.
        let g = DMatrix::from_fn(8, 3, |i, j| if i >> j & 1 == 0 { 1.0 } else { -1.0 });
        let shadow = Polytope::new(g, DVector::repeat(8, 1.0)).without_last();
        assert_eq!(shadow.h().len(), 4, "{shadow:?}");
        assert!(shadow.contains_set(&diamond(), 1e-6) && diamond().contains_set(&shadow, 1e-6));
        // 2 x + 1 in [-1, 1] means x in [-1, 0].
        let set = Polytope::boxed(&dvector![-1.0], &dvector![1.0]);
        let set = set.preimage(&dmatrix![2.0], &dvector![1.0]);
        let (low, high) = set.bounding_box().unwrap();
        assert!((low[0] + 1.0).abs() < 1e-7 && high[0].abs() < 1e-7);
    }

    #[test]
    fn a_number_that_grows_has_to_start_close_to_zero() {
        // x⁺ = 2 x + u with |u| ≤ 1: beyond 1, nothing helps.
        let model = Sampled {
            transition: Matrix1::new(2.0),
            input: Matrix1::new(1.0),
        };
        let states = Polytope::boxed(&dvector![-10.0], &dvector![10.0]);
        let inputs = Polytope::boxed(&dvector![-1.0], &dvector![1.0]);
        // Each step back halves what is too much.
        let set = largest_controllable(&model, &states, &inputs, 1e-6, 100).unwrap();
        assert!((set.support(&dvector![1.0]).unwrap() - 1.0).abs() < 1e-5);
        let back = one_step_back(&model, &states, &inputs, &states);
        assert!((back.support(&dvector![1.0]).unwrap() - 5.5).abs() < 1e-7);
    }

    #[test]
    fn a_rotation_that_shrinks() {
        // Turns by 45° and shrinks by 0.9: the corners of the square have to be cut off after one
        // step at |x| + |y| ≤ √2 / 0.9, and nothing else happens because 0.9² < 1.
        let turn = 0.9 / 2.0_f64.sqrt() * dmatrix![1.0, -1.0; 1.0, 1.0];
        let set = largest_invariant(&turn, &square(), 100).unwrap();
        assert_eq!(set.h().len(), 8);
        let reach = set.support(&dvector![1.0, 1.0]).unwrap();
        assert!((reach - 2.0_f64.sqrt() / 0.9).abs() < 1e-7, "{reach}");
        // Something that turns without shrinking is never sure of the last digit; something that
        // grows never gets done.
        assert_eq!(largest_invariant(&(turn * 1.2), &square(), 50), None);
    }

    #[test]
    fn the_terminal_cost_is_what_the_lqr_pays() {
        let model = Sampled {
            transition: Matrix2::new(1.0, 0.1, 0.0, 1.0),
            input: Vector2::new(0.005, 0.1),
        };
        let (q, r) = (Matrix2::identity(), Matrix1::new(0.5));
        let inputs = Polytope::boxed(&dvector![-1.0], &dvector![1.0]);
        let states = Polytope::boxed(&dvector![-5.0, -1.0], &dvector![5.0, 1.0]);
        let end = Terminal::new(&model, &q, &r, &states, &inputs).unwrap();
        for corner in end.set.vertices() {
            // From the corners, simulate: always allowed, and the cost adds up.
            let (mut x, mut paid) = (corner, 0.0);
            let expected = (x.transpose() * end.cost * x)[0];
            for _ in 0..1000 {
                let u = -end.gain * x;
                assert!(u.amax() < 1.0 + 1e-6 && x.y.abs() < 1.0 + 1e-6);
                paid += (x.transpose() * q * x)[0] + (u.transpose() * r * u)[0];
                x = model.transition * x + model.input * u;
            }
            assert!((paid / expected - 1.0).abs() < 1e-9, "{paid} {expected}");
            // A bit further out, a limit breaks at some point.
            let (mut x, mut breaks) = (corner * 1.001, false);
            for _ in 0..1000 {
                let u = -end.gain * x;
                breaks |= u.amax() > 1.0 || x.y.abs() > 1.0;
                x = model.transition * x + model.input * u;
            }
            assert!(breaks, "{corner}");
        }
    }
}
