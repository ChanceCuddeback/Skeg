//! Least squares with limits, for small problems that change every time.
//!
//! [`Squares`] finds the numbers `x` for which this is smallest:
//!
//! ```text
//! |effect · x - demand|²  +  |pull · (x - preferred)|²      with   low ≤ limited · x ≤ high
//! ```
//!
//! It is exact, and there is only one best answer. It needs nothing in advance, so everything may be different in the next step, as for the motors
//! of a robot that moves. If only the demand and the limits change, and each limit is for a single number, [`allocate`](crate::allocate) is
//! simpler. For a plan with a model that stays the same, there is [`ExactMpc`](super::exact::ExactMpc).
//!
//! ```
//! use skeg::nalgebra::{RowVector2, Vector1, Vector2, Matrix1x2};
//! use skeg::optimize::{Status, squares::Squares};
//!
//! // Two pumps should deliver 10 l/s together. The second one is more expensive, and the first one can only do 6.
//! let best = Squares {
//!     effect: RowVector2::new(100.0_f32, 100.0),
//!     demand: Vector1::new(1000.0),
//!     pull: Vector2::new(1.0, 2.0),
//!     preferred: Vector2::zeros(),
//!     limited: Matrix1x2::new(1.0, 0.0),
//!     low: Vector1::zeros(),
//!     high: Vector1::new(6.0),
//! }
//! .solve()
//! .ok_or("numbers that make no sense")?;
//! assert_eq!(best.status, Status::Solved);
//! assert!((best.x - Vector2::new(6.0, 4.0)).amax() < 0.01);
//! // The first one is held back by its limit.
//! assert!(best.pushes[0] > 0.0);
//! # Ok::<(), &str>(())
//! ```
//!
//! # How it works
//!
//! It starts with the best answer without limits. Then it pushes back what is furthest beyond a limit, exactly up to it, and lets go of
//! a limit if it would have to pull there instead of push. When nothing is beyond a limit any more, that is the best answer. (A dual active-set
//! method: Goldfarb and Idnani, 1983.)
//!
//! So it is fast if only a few limits matter. And if you stop it early, some limits are not kept yet.

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::float::FloatCore;

use super::Status;
use crate::{
    allocate::{solve_triangle, triangle},
    real::{Real, all_finite, real},
};

/// A small least-squares problem with limits. See the [module docs](self).
///
/// `M` is the number of unknowns, `K` that of demands, and `C` that of limits.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(alias = "QP")]
#[doc(alias = "quadratic program")]
pub struct Squares<S, const M: usize, const K: usize, const C: usize> {
    /// What each unknown (the columns) does to each demand (the rows). If a demand is more important, multiply its row and the demand.
    pub effect: SMatrix<S, K, M>,
    /// What all of them should do together.
    pub demand: SVector<S, K>,
    /// How strongly each unknown is pulled towards what you prefer. More than 0, or there may be several best answers. In `f32`, at least about 1e-5 of
    /// its largest effect.
    pub pull: SVector<S, M>,
    /// What each unknown should be if nothing else mattered.
    pub preferred: SVector<S, M>,
    /// What has limits: each row times the unknowns.
    pub limited: SMatrix<S, C, M>,
    /// The least that each may be. Can be `-∞`.
    pub low: SVector<S, C>,
    /// The most that each may be. Can be `∞`.
    pub high: SVector<S, C>,
}

/// The answer of [`Squares::solve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Best<S, const M: usize, const C: usize> {
    /// The best numbers.
    pub x: SVector<S, M>,
    /// How hard each limit holds them back: above 0 at an upper limit, below 0 at a lower one, and otherwise 0. If a limit gave way by a bit, the sum of
    /// squares would fall by twice as much as this times that bit. (The Lagrange multipliers.)
    pub pushes: SVector<S, C>,
    /// If this is not [`Solved`](Status::Solved), some limits are not kept. For [`Stuck`](Status::Stuck), nobody can keep all of them.
    pub status: Status,
    /// How many times it met or left a limit.
    pub rounds: u32,
}

impl<S: Real, const M: usize, const K: usize, const C: usize> Squares<S, M, K, C> {
    /// The best answer. `None` if there is none because a number makes no sense, or because nothing says what one of the unknowns should be.
    #[must_use]
    pub fn solve(&self) -> Option<Best<S, M, C>> {
        let away = self.preferred.component_mul(&self.pull);
        let (above, right) = triangle(&self.effect, &self.demand, &away, &self.pull);
        let x = solve_triangle(&above, &right);
        let limits_make_sense = self
            .low
            .iter()
            .zip(&self.high)
            .all(|(low, high)| low <= high);
        if !all_finite(&x) || !all_finite(&self.limited) || !limits_make_sense {
            return None;
        }
        let mut search = Search {
            problem: self,
            above: &above,
            sizes: SVector::from_fn(|i, _| self.limited.row(i).norm()),
            x,
            axes: SMatrix::zeros(),
            corner: SMatrix::zeros(),
            active: [(0, S::zero()); M],
            pushes: SVector::zeros(),
            follows: [Follows::Unknown; C],
            count: 0,
            rounds: 0,
        };
        let status = search.run();
        let mut pushes = SVector::zeros();
        for ((i, sign), push) in search.active[..search.count].iter().zip(&search.pushes) {
            pushes[*i] = *push * *sign;
        }
        all_finite(&search.x).then_some(Best {
            x: search.x,
            pushes,
            status,
            rounds: search.rounds,
        })
    }
}

/// Whether a limit is kept if the active ones are, so that only rounding can bring it beyond.
#[derive(Clone, Copy, PartialEq)]
enum Follows {
    Unknown,
    Maybe,
    Surely,
}

/// The present answer, and the limits that it is held at.
struct Search<'a, S, const M: usize, const K: usize, const C: usize> {
    problem: &'a Squares<S, M, K, C>,
    /// `above' · above` is how the sum of squares bends. With `above · x` instead of `x`, it bends the same in all directions.
    above: &'a SMatrix<S, M, M>,
    /// Of each row of what has limits.
    sizes: SVector<S, C>,
    x: SVector<S, M>,
    /// The directions of the active limits in terms of `above · x` are `axes · corner`. The axes are at right angles, and the corner is
    /// a triangle.
    axes: SMatrix<S, M, M>,
    corner: SMatrix<S, M, M>,
    /// Which limits hold it, and whether from above (1) or from below (-1).
    active: [(usize, S); M],
    pushes: SVector<S, M>,
    follows: [Follows; C],
    count: usize,
    rounds: u32,
}

impl<S: Real, const M: usize, const K: usize, const C: usize> Search<'_, S, M, K, C> {
    fn run(&mut self) -> Status {
        // Each limit usually comes and goes at most once.
        let most = 4 * C as u32 + 4;
        while let Some((i, sign, beyond)) = self.furthest() {
            if !self.meet(i, sign, beyond, most) {
                return if self.rounds < most {
                    Status::Stuck
                } else {
                    Status::OutOfTime
                };
            }
        }
        Status::Solved
    }

    /// The limit that is furthest away on the wrong side, on which side, and how far.
    fn furthest(&self) -> Option<(usize, S, S)> {
        let Squares {
            limited, low, high, ..
        } = self.problem;
        let now = limited * self.x;
        // Less than that is only rounding.
        let small = self.x.norm() * <S as FloatCore>::epsilon() * real(50.0);
        let mut most = S::zero();
        let mut found = None;
        for i in 0..C {
            let (over, under) = (now[i] - high[i], low[i] - now[i]);
            let (beyond, sign) = if over > under {
                (over, S::one())
            } else {
                (under, -S::one())
            };
            let bound = if sign > S::zero() { high[i] } else { low[i] };
            let mut rounding = small * self.sizes[i]
                + FloatCore::abs(bound) * <S as FloatCore>::epsilon() * real(8.0);
            // The rounding of all the others adds up in one that follows from them.
            rounding *= match self.follows[i] {
                Follows::Unknown => S::one(),
                Follows::Maybe => real(20.0),
                Follows::Surely => S::one() / ComplexField::sqrt(<S as FloatCore>::epsilon()),
            };
            if beyond > rounding && beyond > most * self.sizes[i] && !self.holds(i) {
                most = beyond / self.sizes[i];
                found = Some((i, sign, beyond));
            }
        }
        found
    }

    fn holds(&self, i: usize) -> bool {
        self.active[..self.count].iter().any(|(at, _)| *at == i)
    }

    /// Moves back to a limit while all others are kept that hold it already. Returns whether that is possible.
    fn meet(&mut self, i: usize, sign: S, mut beyond: S, most: u32) -> bool {
        // The way out, in terms of `above · x`.
        let mut way = self.problem.limited.row(i).transpose() * sign;
        for j in 0..M {
            let known = self.above.column(j).rows(0, j).dot(&way.rows(0, j));
            way[j] = (way[j] - known) / self.above[(j, j)];
        }
        let size = way.norm_squared();
        // If less than this part of the way is left, that is only rounding.
        let least = <S as FloatCore>::epsilon() * real(300.0);
        let mut push = S::zero();
        while self.rounds < most {
            self.rounds += 1;
            // What of that is along the axes that are taken, and what is left. Twice, because rounding would tilt it.
            let (mut along, mut left) = (SVector::<S, M>::zeros(), way);
            for _ in 0..2 {
                for (k, axis) in self.axes.column_iter().take(self.count).enumerate() {
                    let part = axis.dot(&left);
                    along[k] += part;
                    left.axpy(-part, &axis, S::one());
                }
            }
            let square = left.norm_squared();
            let is_free = square > size * least * least;
            if !is_free && self.follows[i] == Follows::Unknown {
                // The active ones already keep it, up to rounding. See whether it is really beyond.
                self.follows[i] = Follows::Maybe;
                return true;
            }
            // How the other pushes change if this one grows.
            let mut change = along;
            for k in (0..self.count).rev() {
                let known = (k + 1..self.count)
                    .fold(S::zero(), |sum, l| sum + self.corner[(k, l)] * change[l]);
                change[k] = (change[k] - known) / self.corner[(k, k)];
            }
            let mut far = if is_free {
                beyond / square
            } else {
                <S as FloatCore>::infinity()
            };
            let mut gone = None;
            for k in 0..self.count {
                if change[k] * far > self.pushes[k] {
                    far = FloatCore::max(self.pushes[k] / change[k], S::zero());
                    gone = Some(k);
                }
            }
            if !FloatCore::is_finite(far) {
                // Nothing can bring it back. If it is far beyond, too, that is the end.
                let is_first = self.follows[i] != Follows::Surely && push == S::zero();
                self.follows[i] = Follows::Surely;
                return is_first;
            }
            for k in 0..self.count {
                self.pushes[k] -= change[k] * far;
            }
            push += far;
            if is_free {
                self.x -= solve_triangle(self.above, &left) * far;
                beyond -= square * far;
            }
            if let Some(k) = gone {
                self.let_go(k);
                continue;
            }
            // A free direction is left, so there is room for one more.
            let (k, length) = (self.count, ComplexField::sqrt(square));
            self.axes.set_column(k, &(left / length));
            along[k] = length;
            self.corner.set_column(k, &along);
            self.active[k] = (i, sign);
            self.pushes[k] = push;
            self.count += 1;
            self.follows[i] = Follows::Unknown;
            return true;
        }
        false
    }

    fn let_go(&mut self, gone: usize) {
        self.count -= 1;
        for k in gone..self.count {
            self.active[k] = self.active[k + 1];
            self.pushes[k] = self.pushes[k + 1];
            let next = self.corner.column(k + 1).into_owned();
            self.corner.set_column(k, &next);
        }
        // Each of these columns has one number too many below the diagonal now. Turn two axes at a time so that it goes away.
        for k in gone..self.count {
            let (a, b) = (self.corner[(k, k)], self.corner[(k + 1, k)]);
            let length = ComplexField::sqrt(a * a + b * b);
            let (cos, sin) = (a / length, b / length);
            for l in k..self.count {
                let (a, b) = (self.corner[(k, l)], self.corner[(k + 1, l)]);
                self.corner[(k, l)] = cos * a + sin * b;
                self.corner[(k + 1, l)] = cos * b - sin * a;
            }
            for l in 0..M {
                let (a, b) = (self.axes[(l, k)], self.axes[(l, k + 1)]);
                self.axes[(l, k)] = cos * a + sin * b;
                self.axes[(l, k + 1)] = cos * b - sin * a;
            }
        }
    }
}
