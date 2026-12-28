//! Least squares with limits, for small problems that change every time.
//!
//! [`Squares`] finds the numbers `x` for which this is smallest:
//!
//! ```text
//! |effect · x - demand|²  +  |pull · (x - preferred)|²      with   low ≤ limited' · x ≤ high
//! ```
//!
//! It is exact, and there is only one best answer. It needs nothing in advance, so everything may be different in the next step, as for the motors
//! of a robot that moves. If only the demand and the limits change, and each limit is for a single number, [`allocate`](crate::allocate) is
//! simpler. For a plan with a model that stays the same, there is [`ExactMpc`](super::exact::ExactMpc).
//!
//! ```
//! use skeg::nalgebra::{RowVector2, Vector1, Vector2};
//! use skeg::optimize::{Status, squares::Squares};
//!
//! // Two pumps should deliver 10 l/s together. The second one is more expensive, and the first one can only do 6.
//! let best = Squares {
//!     effect: RowVector2::new(100.0_f32, 100.0),
//!     demand: Vector1::new(1000.0),
//!     pull: Vector2::new(1.0, 2.0),
//!     preferred: Vector2::zeros(),
//!     limited: Vector2::new(1.0, 0.0),
//!     low: Vector1::zeros(),
//!     high: Vector1::new(6.0),
//!     prices: Vector1::repeat(f32::INFINITY),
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
//! So it is fast if only a few limits matter. If some of them are only about the last unknowns, it settles those first, and that takes much less time. So
//! put the unknowns last that meet the most limits.
//!
//! # Limits that may give way
//!
//! If two limits exclude each other, nobody can keep both. So say how much a limit is [worth](Squares::prices): it never pushes harder than that, and gives way if that is not
//! enough. A limit with an infinite price never does. (An exact penalty.) So with prices, there is always an answer as long as the limits without one can be kept, and if a price
//! is high enough, the limit holds exactly whenever that is possible.
//!
//! # What does not work
//!
//! - **More limits than unknowns that all meet in one point, in `f32`.** About one in 1000 of these is [`Stuck`](Status::Stuck) because of rounding, although there is
//!   an answer. In `f64`, that did not happen in 60 000 of them.
//! - **Large problems.** Everything is on the stack, and the work grows with the cube of the number of unknowns.

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::float::FloatCore;

use super::Status;
use crate::{
    allocate::{add, dot, solve_triangle, triangle},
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
    /// What has limits: each column times the unknowns. If it starts or ends with zeros, that saves time.
    pub limited: SMatrix<S, M, C>,
    /// The least that each may be. Can be `-∞`.
    pub low: SVector<S, C>,
    /// The most that each may be. Can be `∞`.
    pub high: SVector<S, C>,
    /// How hard each limit pushes at most, or `∞` if it must hold. It is worth it to be beyond a limit by a bit if the sum of squares falls by more than twice this times
    /// that bit.
    pub prices: SVector<S, C>,
}

/// The answer of [`Squares::solve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Best<S, const M: usize, const C: usize> {
    /// The best numbers.
    pub x: SVector<S, M>,
    /// How hard each limit holds them back: above 0 at an upper limit, below 0 at a lower one, and otherwise 0. If a limit gave way by a bit, the sum of
    /// squares would fall by twice as much as this times that bit. (The Lagrange multipliers.) If it is as hard as its [price](Squares::prices), the limit may have given way.
    pub pushes: SVector<S, C>,
    /// If this is not [`Solved`](Status::Solved), some limits are not kept. For [`Stuck`](Status::Stuck), nobody can keep all of them.
    pub status: Status,
    /// How many times it met or left a limit.
    pub rounds: u32,
}

impl<S: Real, const M: usize, const K: usize, const C: usize> Squares<S, M, K, C> {
    /// The best answer. `None` if there is none because a number makes no sense, or because nothing says what one of the unknowns should be.
    #[must_use]
    pub fn solve(mut self) -> Option<Best<S, M, C>> {
        self.solve_in_place()
    }

    /// The same without a copy of the problem. Afterwards, the effect and the demand make no sense any more.
    pub fn solve_in_place(&mut self) -> Option<Best<S, M, C>> {
        let mut above = SMatrix::<S, M, M>::from_diagonal(&self.pull);
        let mut x = self.preferred.component_mul(&self.pull);
        triangle(&mut self.effect, &mut self.demand, &mut above, &mut x);
        let turned = x;
        solve_triangle(&above, &mut x, 0);
        let mut spans = [(0, 0, S::zero()); C];
        for (span, column) in spans.iter_mut().zip(self.limited.column_iter()) {
            let column = column.as_slice();
            let first = column.iter().position(|x| *x != S::zero()).unwrap_or(M);
            let last = column
                .iter()
                .rposition(|x| *x != S::zero())
                .map_or(first, |last| last + 1);
            let column = &column[first..last];
            *span = (first, last, ComplexField::sqrt(dot(column, column)));
        }
        let limits_make_sense = self
            .low
            .iter()
            .zip(&self.high)
            .all(|(low, high)| low <= high)
            && spans.iter().all(|(_, _, size)| FloatCore::is_finite(*size))
            && self.prices.iter().all(|price| *price >= S::zero());
        if !all_finite(&x) || !all_finite(&self.demand) || !limits_make_sense {
            return None;
        }
        let limits = Limits {
            limited: &self.limited,
            low: &self.low,
            high: &self.high,
            spans,
            prices: &self.prices,
            given: [S::zero(); C],
            follows: [Follows::Unknown; C],
        };
        let Some(furthest) = limits.furthest(&x, &[], 0) else {
            // Usually, that is all.
            return Some(Best {
                x,
                pushes: SVector::zeros(),
                status: Status::Solved,
                rounds: 0,
            });
        };
        let mut search = Search {
            limits,
            above: &above,
            turned,
            x,
            axes: SMatrix::zeros(),
            corner: SMatrix::zeros(),
            active: [(0, S::zero()); M],
            pushes: SVector::zeros(),
            start: M,
            count: 0,
            rounds: 0,
        };
        let status = search.run(furthest);
        let given = &search.limits.given;
        let mut pushes = SVector::from_fn(|i, _| {
            if given[i] == S::zero() {
                S::zero()
            } else {
                given[i] * self.prices[i]
            }
        });
        for ((i, sign), push) in search.active[..search.count].iter().zip(&search.pushes) {
            pushes[*i] += *push * *sign;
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

struct Limits<'a, S, const M: usize, const C: usize> {
    limited: &'a SMatrix<S, M, C>,
    low: &'a SVector<S, C>,
    high: &'a SVector<S, C>,
    /// Of each column of what has limits: where the numbers begin and end that are not 0, and its length.
    spans: [(usize, usize, S); C],
    prices: &'a SVector<S, C>,
    /// 1 for an upper limit that gave way, -1 for a lower one, and 0 for all others. One that gave way pushes with its full price wherever it is.
    given: [S; C],
    follows: [Follows; C],
}

/// The present answer, and the limits that it is held at.
struct Search<'a, S, const M: usize, const C: usize> {
    limits: Limits<'a, S, M, C>,
    /// `above' · above` is how the sum of squares bends. With `above · x` instead of `x`, it bends the same in all directions.
    above: &'a SMatrix<S, M, M>,
    /// `above · x`. From this, it works out as much of `x` as it needs.
    turned: SVector<S, M>,
    x: SVector<S, M>,
    /// The directions of the active limits in terms of `above · x` are `axes · corner`. The axes are at right angles, and the corner is
    /// a triangle.
    axes: SMatrix<S, M, M>,
    corner: SMatrix<S, M, M>,
    /// Which limits hold it, and whether from above (1) or from below (-1).
    active: [(usize, S); M],
    pushes: SVector<S, M>,
    /// All axes have only zeros before this.
    start: usize,
    count: usize,
    rounds: u32,
}

impl<S: Real, const M: usize, const C: usize> Limits<'_, S, M, C> {
    /// The limit that is furthest away on the wrong side, on which side, and how far. Only of those that are about the numbers from `from` on.
    fn furthest(
        &self,
        x: &SVector<S, M>,
        active: &[(usize, S)],
        from: usize,
    ) -> Option<(usize, S, S)> {
        // Less than that is only rounding.
        let known = &x.as_slice()[from..];
        let small =
            ComplexField::sqrt(dot(known, known)) * <S as FloatCore>::epsilon() * real(50.0);
        let mut most = S::zero();
        let mut found = None;
        for i in 0..C {
            let (first, last, size) = self.spans[i];
            if first < from {
                continue;
            }
            let column = &self.limited.as_slice()[i * M + first..i * M + last];
            let now = dot(column, &x.as_slice()[first..last]);
            let (over, under) = (now - self.high[i], self.low[i] - now);
            // One that gave way pushes too hard if everything is within it again. Then it has to be met from the other side.
            let (beyond, sign, is_high) = match self.given[i] {
                given if given > S::zero() => (-over, -S::one(), true),
                given if given < S::zero() => (-under, S::one(), false),
                _ if over > under => (over, S::one(), true),
                _ => (under, -S::one(), false),
            };
            let bound = if is_high { self.high[i] } else { self.low[i] };
            let mut rounding =
                small * size + FloatCore::abs(bound) * <S as FloatCore>::epsilon() * real(8.0);
            // The rounding of all the others adds up in one that follows from them.
            rounding *= match self.follows[i] {
                Follows::Unknown => S::one(),
                Follows::Maybe => real(20.0),
                Follows::Surely => S::one() / ComplexField::sqrt(<S as FloatCore>::epsilon()),
            };
            if beyond > rounding && beyond > most * size && active.iter().all(|(at, _)| *at != i) {
                most = beyond / size;
                found = Some((i, sign, beyond));
            }
        }
        found
    }
}

impl<S: Real, const M: usize, const C: usize> Search<'_, S, M, C> {
    fn run(&mut self, furthest: (usize, S, S)) -> Status {
        // Each limit usually comes and goes at most once. It never goes in circles, but rounding could make it.
        let most = 8 * C as u32 + 8;
        let mut next = Some(furthest);
        while let Some((i, sign, beyond)) = next {
            if !self.meet(i, sign, beyond, most) {
                self.x = self.turned;
                solve_triangle(self.above, &mut self.x, 0);
                return if self.rounds < most {
                    Status::Stuck
                } else {
                    Status::OutOfTime
                };
            }
            next = self.look();
        }
        Status::Solved
    }

    /// The next limit that is not kept. First those that are only about the last numbers, because that is less work.
    fn look(&mut self) -> Option<(usize, S, S)> {
        let starts = self.limits.spans.iter().map(|(first, ..)| *first);
        let last_ones = starts.filter(|first| *first > 0).min().unwrap_or(0);
        for first in [last_ones, 0] {
            self.x = self.turned;
            solve_triangle(self.above, &mut self.x, first);
            let active = &self.active[..self.count];
            let next = self.limits.furthest(&self.x, active, first);
            if next.is_some() || first == 0 {
                return next;
            }
        }
        None
    }

    /// Moves back to a limit while all others are kept that hold it already. Returns whether that is possible.
    fn meet(&mut self, i: usize, sign: S, mut beyond: S, most: u32) -> bool {
        // The way out, in terms of `above · x`.
        let mut way = self.limits.limited.column(i) * sign;
        // Where it starts with zeros, it stays 0.
        let start = self.limits.spans[i].0;
        for j in start..M {
            let known = dot(
                &self.above.as_slice()[j * M + start..j * M + j],
                &way.as_slice()[start..j],
            );
            way[j] = (way[j] - known) / self.above[(j, j)];
        }
        self.start = self.start.min(start);
        let start = self.start;
        let size = way.norm_squared();
        // If less than this part of the way is left, that is only rounding.
        let least = <S as FloatCore>::epsilon() * real(300.0);
        let mut push = S::zero();
        while self.rounds < most {
            self.rounds += 1;
            // What of that is along the axes that are taken, and what is left. If that is little, rounding has tilted it, so do it again.
            let (mut along, mut left) = (SVector::<S, M>::zeros(), way);
            for _ in 0..2 {
                let left = &mut left.as_mut_slice()[start..];
                for k in 0..self.count {
                    let axis = &self.axes.as_slice()[k * M + start..(k + 1) * M];
                    let part = dot(axis, left);
                    along[k] += part;
                    add(left, -part, axis);
                }
                if dot(left, left) > size * real(0.1) {
                    break;
                }
            }
            let square = left.norm_squared();
            let is_free = square > size * least * least;
            if !is_free && self.limits.follows[i] == Follows::Unknown {
                // The active ones already keep it, up to rounding. See whether it is really beyond.
                self.limits.follows[i] = Follows::Maybe;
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
            // Not harder than it is worth.
            let price = self.limits.prices[i];
            let mut gives_way = false;
            if price - push < far {
                (far, gives_way) = (FloatCore::max(price - push, S::zero()), true);
            }
            let mut gone = None;
            for k in 0..self.count {
                // The first one that would have to pull, or to push harder than it is worth.
                let most = self.limits.prices[self.active[k].0] - self.pushes[k];
                let (room, by) = if change[k] > S::zero() {
                    (self.pushes[k], change[k])
                } else {
                    (most, -change[k])
                };
                if by * far > room {
                    far = FloatCore::max(room / by, S::zero());
                    gone = Some((k, change[k] < S::zero()));
                }
            }
            if !FloatCore::is_finite(far) {
                // Nothing can bring it back. If it is far beyond, too, that is the end.
                let is_first = self.limits.follows[i] != Follows::Surely && push == S::zero();
                self.limits.follows[i] = Follows::Surely;
                return is_first;
            }
            for k in 0..self.count {
                self.pushes[k] -= change[k] * far;
            }
            push += far;
            if is_free {
                add(
                    &mut self.turned.as_mut_slice()[start..],
                    -far,
                    &left.as_slice()[start..],
                );
                beyond -= square * far;
            }
            if let Some((k, gives_way)) = gone {
                if gives_way {
                    self.give_way(self.active[k]);
                }
                self.let_go(k);
                continue;
            }
            if gives_way {
                self.give_way((i, sign));
                return true;
            }
            // A free direction is left, so there is room for one more.
            let (k, length) = (self.count, ComplexField::sqrt(square));
            self.axes.set_column(k, &(left / length));
            along[k] = length;
            self.corner.set_column(k, &along);
            self.active[k] = (i, sign);
            self.pushes[k] = push;
            self.count += 1;
            self.limits.follows[i] = Follows::Unknown;
            return true;
        }
        false
    }

    /// It pushes with its full price from now on. Or if it did that already and something pushed against it as hard, not at all any more.
    fn give_way(&mut self, (i, sign): (usize, S)) {
        self.limits.given[i] += sign;
        self.limits.follows[i] = Follows::Unknown;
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
            for l in self.start..M {
                let (a, b) = (self.axes[(l, k)], self.axes[(l, k + 1)]);
                self.axes[(l, k)] = cos * a + sin * b;
                self.axes[(l, k + 1)] = cos * b - sin * a;
            }
        }
    }
}
