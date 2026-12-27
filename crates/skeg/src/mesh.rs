//! A policy or a cost that is stored on a grid, for a state between its points.
//!
//! Some controllers are too expensive to work out in the loop, but not on a computer before: what is best in
//! each state, for a thousand states or a million (dynamic programming). What is left for the chip is to look
//! it up, which takes the same short time in every state.
//!
//! ```
//! use skeg::{Policy, mesh::{Axis, Grid, Mesh}, nalgebra::{Vector1, Vector2}};
//!
//! // An angle, which starts over after a turn, and a speed. Each needs few points here, because the policy is simple.
//! const GRID: Grid<f32, 2> = Grid::new([Axis::around(0.0, 360.0, 4), Axis::range(-10.0, 10.0, 3)]);
//!
//! // What to do at 0°, 90°, 180° and 270°, each at -10, 0 and 10. It can stay in flash.
//! static TABLE: [[f32; 1]; GRID.nodes()] = [
//!     [1.0], [0.0], [-1.0], //
//!     [3.0], [2.0], [1.0], //
//!     [1.0], [0.0], [-1.0], //
//!     [-1.0], [-2.0], [-3.0],
//! ];
//! static POLICY: Mesh<f32, &[[f32; 1]], 2, 1> = Mesh::borrowed(GRID, &TABLE);
//!
//! assert_eq!(POLICY.command(&Vector2::new(90.0, 0.0), 0.0), Some(Vector1::new(2.0)));
//! // Between two points, and a turn further.
//! assert_eq!(POLICY.command(&Vector2::new(45.0, 0.0), 0.0), Some(Vector1::new(1.0)));
//! assert_eq!(POLICY.command(&Vector2::new(405.0, 0.0), 0.0), Some(Vector1::new(1.0)));
//! // Faster than anything in the table counts as the fastest.
//! assert_eq!(POLICY.command(&Vector2::new(90.0, 99.0), 0.0), Some(Vector1::new(1.0)));
//! assert_eq!(POLICY.command(&Vector2::new(f32::NAN, 0.0), 0.0), None);
//! ```
//!
//! `skeg-lab-optimal` computes such tables, in its module `dp`. It looks things up with this same code, so that
//! what you simulate there is what the chip does.
//!
//! # How it works
//!
//! A cell of the grid has 2ᴺ corners, 64 for six states. But a cell can be cut into simplices, which are
//! triangles in a plane and tetrahedra in space, and these have only N + 1. [`Mesh::value`] finds the one that
//! the state is in by sorting how far the state is into the cell along each axis, and blends its corners.
//! (Barycentric interpolation on the Kuhn triangulation, as in R. Munos and A. Moore's work on
//! reinforcement learning.) The result is continuous, exact for linear functions, and never beyond the values
//! at the corners. So if each command in the table is allowed, then so is each one in between, for any limits
//! without dents (a convex set).
//!
//! [`Mesh::multilinear`] blends all 2ᴺ corners. It has no creases within a cell, and in one or two dimensions it
//! costs about the same.
//!
//! # What it cannot do
//!
//! - **Many states.** The size of the table is the product of the points of all axes: 50 points each make 2500 numbers for two states, and
//!   6 million for four. Expect to use it for up to three or four states.
//! - **Jumps.** Between a point that says "full power" and one that says "full brake", it says "nothing much". A policy that only knows
//!   both extremes gets a soft edge that is one cell wide.
//! - **States outside the box.** It takes the nearest state on the edge. That is an answer, but nobody has checked that it is
//!   a good one. Ask [`Grid::contains`], and hand over to something else.
//! - **Many turns.** An axis that goes [around](Axis::around) may get any angle, but an `f32` with a value of a million has only an accuracy of about 0.1.
//!   Wrap an angle that keeps growing yourself.

use nalgebra::{SMatrix, SVector};
use num_traits::{NumCast, float::FloatCore};

use crate::{
    Policy,
    real::{Real, all_finite},
};

/// The points of a [`Grid`] in one direction, all at the same distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Axis<T> {
    low: T,
    high: T,
    points: usize,
    around: bool,
}

impl<T: Real> Axis<T> {
    /// From `low` to `high`, with a point at both.
    ///
    /// Both have to be finite, and different. Otherwise every lookup gives `None`.
    ///
    /// # Panics
    ///
    /// If there are fewer than two points. In a constant, that is an error of the compiler.
    #[must_use]
    pub const fn range(low: T, high: T, points: usize) -> Self {
        assert!(points >= 2, "a range needs a point at both ends");
        Self {
            low,
            high,
            points,
            around: false,
        }
    }

    /// For something that starts over, such as an angle: `high` is the same as `low`, and there is only a point at `low`.
    ///
    /// Both have to be finite, and different. Otherwise every lookup gives `None`.
    ///
    /// # Panics
    ///
    /// If there is no point. In a constant, that is an error of the compiler.
    #[must_use]
    pub const fn around(low: T, high: T, points: usize) -> Self {
        assert!(points >= 1, "an axis needs a point");
        Self {
            low,
            high,
            points,
            around: true,
        }
    }

    /// Where it begins.
    pub const fn low(&self) -> T {
        self.low
    }

    /// Where it ends, or starts over.
    pub const fn high(&self) -> T {
        self.high
    }

    /// Number of points.
    pub const fn points(&self) -> usize {
        self.points
    }

    /// Whether it starts over.
    pub const fn is_around(&self) -> bool {
        self.around
    }

    /// The distance between two points.
    pub fn step(&self) -> T {
        (self.high - self.low) / count(self.cells())
    }

    /// Where point `index` is.
    pub fn point(&self, index: usize) -> T {
        let share = count::<T>(index) / count(self.cells());
        self.low * (T::one() - share) + self.high * share
    }

    const fn cells(&self) -> usize {
        if self.around {
            self.points
        } else {
            self.points - 1
        }
    }

    /// The points before and after `x`, and how far it is from one to the other, from 0 to 1.
    fn locate(&self, x: T) -> Option<(usize, usize, T)> {
        let share = (x - self.low) / (self.high - self.low);
        // The limits below would turn NaN into a number.
        if !FloatCore::is_finite(share) {
            return None;
        }
        let share = if self.around {
            share - FloatCore::floor(share)
        } else {
            FloatCore::max(FloatCore::min(share, T::one()), T::zero())
        };
        let along = share * count(self.cells());
        // The end belongs to the last cell. Rounding can get there even on an axis that starts over.
        let before = along.to_usize()?.min(self.cells() - 1);
        let after = if before + 1 == self.points {
            0
        } else {
            before + 1
        };
        Some((before, after, along - count(before)))
    }
}

/// A whole number that is small enough to be exact. Without `f64`, which small chips compute in software.
fn count<T: Real>(value: usize) -> T {
    <T as NumCast>::from(value).unwrap_or_else(T::zero)
}

/// The points in a box of `N` dimensions that a [`Mesh`] has values for. Known as its nodes.
///
/// The number of a node counts along the last axis first: with 3 points on the last axis, node 4 is the second point of the first
/// axis and the second point of the last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct Grid<T, const N: usize> {
    axes: [Axis<T>; N],
}

impl<T: Real, const N: usize> Grid<T, N> {
    /// One axis for each state.
    ///
    /// # Panics
    ///
    /// If there is no axis, or if there are more nodes than a `usize` can count.
    #[must_use]
    pub const fn new(axes: [Axis<T>; N]) -> Self {
        assert!(N > 0, "a grid needs an axis");
        let grid = Self { axes };
        // Panics if there are too many.
        let _ = grid.nodes();
        grid
    }

    /// The axes, in the order of the states.
    pub const fn axes(&self) -> &[Axis<T>; N] {
        &self.axes
    }

    /// Number of nodes, and so of entries in a table.
    ///
    /// # Panics
    ///
    /// Never, because [`new`](Self::new) has checked it.
    pub const fn nodes(&self) -> usize {
        let mut nodes = 1_usize;
        let mut axis = 0;
        while axis < N {
            nodes = match nodes.checked_mul(self.axes[axis].points) {
                Some(product) => product,
                None => panic!("too many nodes"),
            };
            axis += 1;
        }
        nodes
    }

    /// The state at a node.
    pub fn point(&self, node: usize) -> SVector<T, N> {
        let mut rest = node;
        let mut point = SVector::zeros();
        for (index, axis) in self.axes.iter().enumerate().rev() {
            point[index] = axis.point(rest % axis.points);
            rest /= axis.points;
        }
        point
    }

    /// Whether the state is in the box, so that there are nodes all around it. On an axis that starts over, every number is.
    pub fn contains(&self, state: &SVector<T, N>) -> bool {
        self.axes.iter().zip(state.iter()).all(|(axis, &x)| {
            FloatCore::is_finite(x) && (axis.around || (axis.low <= x && x <= axis.high))
        })
    }

    /// Calls `visit` with each of the N + 1 nodes around a state, and with how much it counts.
    ///
    /// The weights are not negative and add up to 1, and the state is the average of the nodes with these weights. If it is outside, that is so for
    /// the nearest state in the box. Always the same number of calls, some of them perhaps with a weight of 0.
    ///
    /// You could also see the weights as probabilities: a state between nodes then is a random one of them. That is what dynamic programming on a mesh
    /// really solves.
    ///
    /// `None`, without a call, if the state makes no sense.
    pub fn corners(&self, state: &SVector<T, N>, mut visit: impl FnMut(usize, T)) -> Option<()> {
        let cell = self.cell(state)?;
        let mut node = cell.node;
        let mut part = T::one();
        // From the corner where all axes are before the state to the one where all are after it, with the axis first that is furthest.
        for &axis in &cell.order {
            let next = cell.parts[axis];
            visit(node, part - next);
            node = cell.cross(node, axis);
            part = next;
        }
        visit(node, part);
        Some(())
    }

    /// The same with all 2ᴺ nodes of the cell.
    fn all_corners(&self, state: &SVector<T, N>, mut visit: impl FnMut(usize, T)) -> Option<()> {
        let cell = self.cell(state)?;
        for corner in 0..1_usize << N {
            let mut node = cell.node;
            let mut weight = T::one();
            for (axis, &part) in cell.parts.iter().enumerate() {
                if corner >> axis & 1 == 1 {
                    node = cell.cross(node, axis);
                    weight *= part;
                } else {
                    weight *= T::one() - part;
                }
            }
            visit(node, weight);
        }
        Some(())
    }

    fn cell(&self, state: &SVector<T, N>) -> Option<Cell<T, N>> {
        let mut cell = Cell {
            node: 0,
            steps: [(0, 0); N],
            parts: [T::zero(); N],
            order: [0; N],
        };
        let mut stride = 1;
        for (index, axis) in self.axes.iter().enumerate().rev() {
            let (before, after, part) = axis.locate(state[index])?;
            cell.node += before * stride;
            cell.steps[index] = (after * stride, before * stride);
            cell.parts[index] = part;
            stride *= axis.points;
        }
        // Largest part first. There are too few for anything but this simple way (insertion sort).
        for index in 0..N {
            let mut place = index;
            while place > 0 && cell.parts[cell.order[place - 1]] < cell.parts[index] {
                cell.order[place] = cell.order[place - 1];
                place -= 1;
            }
            cell.order[place] = index;
        }
        Some(cell)
    }
}

/// The cell that a state is in.
struct Cell<T, const N: usize> {
    /// The corner before the state on every axis.
    node: usize,
    /// What to add and what to subtract to get to the other side.
    steps: [(usize, usize); N],
    /// How far into the cell the state is.
    parts: [T; N],
    /// The axes, with the largest part first.
    order: [usize; N],
}

impl<T, const N: usize> Cell<T, N> {
    /// From a node before the state on this axis to the one after it.
    const fn cross(&self, node: usize, axis: usize) -> usize {
        let (add, subtract) = self.steps[axis];
        node + add - subtract
    }
}

/// `M` values at each node of a [`Grid`], and in between. See the [module docs](self).
///
/// `D` is where they are: an array `[[T; M]; NODES]`, a slice `&[[T; M]]` such as in flash, or a `Vec` on a computer.
///
/// As a [`Policy`], it never gets too old.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(alias = "lookup table")]
#[doc(alias = "barycentric interpolation")]
pub struct Mesh<T, D, const N: usize, const M: usize> {
    grid: Grid<T, N>,
    table: D,
}

impl<'a, T: Real, const N: usize, const M: usize> Mesh<T, &'a [[T; M]], N, M> {
    /// The same as [`new`](Mesh::new), for a constant.
    ///
    /// # Panics
    ///
    /// If the table does not have one entry for each node.
    #[must_use]
    pub const fn borrowed(grid: Grid<T, N>, table: &'a [[T; M]]) -> Self {
        assert!(table.len() == grid.nodes(), "one entry for each node");
        Self { grid, table }
    }
}

impl<T: Real, D: AsRef<[[T; M]]>, const N: usize, const M: usize> Mesh<T, D, N, M> {
    /// Entry `k` of the table is for the state [`grid.point(k)`](Grid::point).
    ///
    /// # Panics
    ///
    /// If the table does not have one entry for each node.
    #[must_use]
    pub fn new(grid: Grid<T, N>, table: D) -> Self {
        assert_eq!(
            table.as_ref().len(),
            grid.nodes(),
            "one entry for each node"
        );
        Self { grid, table }
    }

    /// Where the nodes are.
    pub const fn grid(&self) -> &Grid<T, N> {
        &self.grid
    }

    /// The values at the nodes.
    pub fn table(&self) -> &[[T; M]] {
        self.table.as_ref()
    }

    /// The values in a state, from the N + 1 nodes around it. Outside the box, those of the nearest state in it.
    ///
    /// `None` if the state makes no sense, or if there is a NaN or an infinity in the table there.
    pub fn value(&self, state: &SVector<T, N>) -> Option<SVector<T, M>> {
        let mut sum = SVector::zeros();
        self.grid
            .corners(state, |node, weight| self.add(node, weight, &mut sum))?;
        all_finite(&sum).then_some(sum)
    }

    /// The same from all 2ᴺ nodes of the cell, which has fewer creases.
    pub fn multilinear(&self, state: &SVector<T, N>) -> Option<SVector<T, M>> {
        let mut sum = SVector::zeros();
        self.grid
            .all_corners(state, |node, weight| self.add(node, weight, &mut sum))?;
        all_finite(&sum).then_some(sum)
    }

    fn add(&self, node: usize, weight: T, sum: &mut SVector<T, M>) {
        // The node exists. But if not, this has to become `None` and not a crash.
        let values = self
            .table()
            .get(node)
            .copied()
            .unwrap_or_else(|| [T::nan(); M]);
        for (total, value) in sum.iter_mut().zip(values) {
            *total += value * weight;
        }
    }

    /// How fast each value changes with each state, one row for each value.
    ///
    /// Within one simplex it is the same everywhere, and it jumps to the next. At a node, it is the slope toward the
    /// larger states. Outside the box, it is that of the nearest state in it.
    ///
    /// For a cost, this is what the best input follows from, if the system is linear in its input.
    ///
    /// `None` as for [`value`](Self::value).
    pub fn slopes(&self, state: &SVector<T, N>) -> Option<SMatrix<T, M, N>> {
        let cell = self.grid.cell(state)?;
        let table = self.table.as_ref();
        let mut slopes = SMatrix::zeros();
        let mut node = cell.node;
        // Each step from corner to corner is along one axis only.
        for &axis in &cell.order {
            let next = cell.cross(node, axis);
            let (from, to) = (table.get(node)?, table.get(next)?);
            let step = self.grid.axes[axis].step();
            for index in 0..M {
                slopes[(index, axis)] = (to[index] - from[index]) / step;
            }
            node = next;
        }
        all_finite(&slopes).then_some(slopes)
    }
}

impl<T: Real, D: AsRef<[[T; M]]>, const N: usize, const M: usize> Policy for Mesh<T, D, N, M> {
    type Scalar = T;
    type State = SVector<T, N>;
    type Command = SVector<T, M>;

    fn command(&self, state: &SVector<T, N>, _: T) -> Option<SVector<T, M>> {
        self.value(state)
    }
}
