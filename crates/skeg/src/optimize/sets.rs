//! What a solver may choose from.
//!
//! A solver needs only one thing from a set: the nearest point in it. That is why any shape works for
//! which you can say that. Write [`Set`] for your own.

use nalgebra::{ComplexField, SVector};
use num_traits::float::FloatCore;

use crate::real::{Real, real};

/// The allowed values of `M` numbers.
///
/// It must be closed and convex: without holes, and without dents. Otherwise there can be two nearest
/// points, and a solver jumps between them.
pub trait Set<S, const M: usize> {
    /// Moves a point to the nearest one that is allowed. One that is allowed stays where it is.
    fn project(&self, point: &mut SVector<S, M>);
}

/// Everything is allowed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Everything;

impl<S, const M: usize> Set<S, M> for Everything {
    fn project(&self, _: &mut SVector<S, M>) {}
}

/// Each number has a lowest and a highest value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range<S, const M: usize> {
    low: SVector<S, M>,
    high: SVector<S, M>,
}

impl<S: Real, const M: usize> Range<S, M> {
    /// Infinity means that there is no limit.
    ///
    /// # Panics
    ///
    /// If a lower limit is above the upper one, or NaN.
    pub fn new(low: SVector<S, M>, high: SVector<S, M>) -> Self {
        assert!(
            low.iter().zip(high.iter()).all(|(low, high)| low <= high),
            "a lower limit must not be above the upper one"
        );
        Self { low, high }
    }

    /// From `-limit` to `limit`, for all of them.
    ///
    /// # Panics
    ///
    /// If `limit` is negative or NaN.
    pub fn within(limit: S) -> Self {
        Self::new(SVector::repeat(-limit), SVector::repeat(limit))
    }

    /// The lowest and the highest value of one number.
    pub(super) fn ends(&self, i: usize) -> (S, S) {
        (self.low[i], self.high[i])
    }
}

impl<S: Real, const M: usize> Set<S, M> for Range<S, M> {
    fn project(&self, point: &mut SVector<S, M>) {
        for ((x, low), high) in point.iter_mut().zip(&self.low).zip(&self.high) {
            *x = FloatCore::max(FloatCore::min(*x, *high), *low);
        }
    }
}

/// Everything that is not further than `radius` from `center`, such as a thrust in any direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ball<S, const M: usize> {
    /// The middle.
    pub center: SVector<S, M>,
    /// How far everything may be from there. Not negative.
    pub radius: S,
}

impl<S: Real, const M: usize> Set<S, M> for Ball<S, M> {
    fn project(&self, point: &mut SVector<S, M>) {
        let away = *point - self.center;
        let square = away.norm_squared();
        if square > self.radius * self.radius {
            *point = self.center + away * (self.radius / ComplexField::sqrt(square));
        }
    }
}

/// Numbers that are not negative and add up to `total`, such as shares of a budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shares<S> {
    /// Above 0.
    pub total: S,
}

impl<S: Real, const M: usize> Set<S, M> for Shares<S> {
    fn project(&self, point: &mut SVector<S, M>) {
        // Lower all numbers alike and cut off at 0. The right amount is between these two. Halving the
        // distance needs no sorting, and as many rounds as a number has digits.
        let average = point.sum() / real::<S>(M as f64);
        let most = self.total / real::<S>(M as f64);
        let mut low = FloatCore::min(point.min(), average) - most;
        let mut high = point.max();
        for _ in 0..60 {
            let middle = (low + high) * real::<S>(0.5);
            let sum = point.map(|x| FloatCore::max(x - middle, S::zero())).sum();
            if sum > self.total {
                low = middle;
            } else {
                high = middle;
            }
        }
        let by = (low + high) * real::<S>(0.5);
        point.apply(|x| *x = FloatCore::max(*x - by, S::zero()));
    }
}

/// Everything up to a plane: `direction · x` must not be above `most`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HalfSpace<S, const M: usize> {
    /// Where the forbidden side is. Not 0. It need not have a length of 1.
    pub direction: SVector<S, M>,
    /// How far everything may be in this direction.
    pub most: S,
}

impl<S: Real, const M: usize> Set<S, M> for HalfSpace<S, M> {
    fn project(&self, point: &mut SVector<S, M>) {
        let over = self.direction.dot(point) - self.most;
        if over > S::zero() {
            *point -= self.direction * (over / self.direction.norm_squared());
        }
    }
}

/// A plane: `direction · x` must be `value`. For instance, forces that must add up to something.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane<S, const M: usize> {
    /// What stands upright on the plane. Not 0.
    pub direction: SVector<S, M>,
    /// What the product has to be.
    pub value: S,
}

impl<S: Real, const M: usize> Set<S, M> for Plane<S, M> {
    fn project(&self, point: &mut SVector<S, M>) {
        let off = self.direction.dot(point) - self.value;
        *point -= self.direction * (off / self.direction.norm_squared());
    }
}

/// A round cone around the last axis: the others together must not be longer than `slope` times the
/// last number.
///
/// That is what a foot or a wheel can do: `slope` is the friction, the last number is how hard it presses
/// on the ground, and the others are the forces along the ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cone<S> {
    /// How wide it opens. Above 0.
    pub slope: S,
}

impl<S: Real, const M: usize> Set<S, M> for Cone<S> {
    fn project(&self, point: &mut SVector<S, M>) {
        const { assert!(M > 0, "a cone needs an axis") }
        let up = point[M - 1];
        point[M - 1] = S::zero();
        let side = point.norm();
        if side <= self.slope * up {
            point[M - 1] = up;
        } else if self.slope * side <= -up {
            // The tip is the closest.
            point.fill(S::zero());
        } else {
            let height = (self.slope * side + up) / (self.slope * self.slope + S::one());
            *point *= self.slope * height / side;
            point[M - 1] = height;
        }
    }
}

/// The sizes of all numbers, without their signs, must not add up to more than `most`.
///
/// Such as currents that share one supply. A cost with this limit tends to leave many numbers at 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget<S> {
    /// Above 0.
    pub most: S,
}

impl<S: Real, const M: usize> Set<S, M> for Budget<S> {
    fn project(&self, point: &mut SVector<S, M>) {
        let mut sizes = point.map(FloatCore::abs);
        if sizes.sum() > self.most {
            Shares { total: self.most }.project(&mut sizes);
            point.zip_apply(&sizes, |x, size| {
                *x = if *x < S::zero() { -size } else { size };
            });
        }
    }
}

/// One of `P` points, such as a valve that is open or closed.
///
/// **This has holes,** so there is no promise that a solver finds the best point. It works best as one of
/// several inputs, and with a good first guess. If two points are equally close, it takes the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice<S, const M: usize, const P: usize> {
    /// All that is possible.
    pub points: [SVector<S, M>; P],
}

impl<S: Real, const M: usize, const P: usize> Set<S, M> for Choice<S, M, P> {
    fn project(&self, point: &mut SVector<S, M>) {
        const { assert!(P > 0, "there has to be a choice") }
        let mut nearest = self.points[0];
        let mut least = (nearest - *point).norm_squared();
        for other in &self.points[1..] {
            let square = (other - *point).norm_squared();
            if square < least {
                (nearest, least) = (*other, square);
            }
        }
        *point = nearest;
    }
}

/// One set for the first `A` numbers, and another for the `B` after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Both<F, R, const A: usize, const B: usize> {
    /// For the first `A` numbers.
    pub first: F,
    /// For the rest.
    pub rest: R,
}

impl<S, F, R, const A: usize, const B: usize, const M: usize> Set<S, M> for Both<F, R, A, B>
where
    S: Real,
    F: Set<S, A>,
    R: Set<S, B>,
{
    fn project(&self, point: &mut SVector<S, M>) {
        const { assert!(A + B == M, "every number has to be in one of the sets") }
        let mut first = SVector::<S, A>::from_fn(|i, _| point[i]);
        let mut rest = SVector::<S, B>::from_fn(|i, _| point[A + i]);
        self.first.project(&mut first);
        self.rest.project(&mut rest);
        for (x, new) in point.iter_mut().zip(first.iter().chain(rest.iter())) {
            *x = *new;
        }
    }
}
