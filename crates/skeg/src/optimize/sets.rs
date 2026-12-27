//! What a solver may choose from.
//!
//! A solver needs only one thing from a set: the nearest point in it. That is why any shape works for
//! which you can say that. Write [`Set`] for your own.

use core::array;

use nalgebra::{ComplexField, SVector};
use num_traits::float::FloatCore;

use super::linear::number;
use crate::real::{Real, all_finite, real};

/// The allowed values of `M` numbers.
///
/// It must be closed and convex: without holes, and without dents. Otherwise there can be two nearest
/// points, and a solver jumps between them.
pub trait Set<S, const M: usize> {
    /// Moves a point to the nearest one that is allowed. One that is allowed stays where it is.
    fn project(&self, point: &mut SVector<S, M>);

    /// Which numbers depend on each other: those with the same index. A [`LinearMpc`](super::linear::LinearMpc)
    /// treats these alike.
    ///
    /// All have the same one unless you say otherwise, which is always right. If a number has limits of its own,
    /// whatever the others are, an index of its own may save time.
    fn groups(&self) -> [usize; M] {
        [0; M]
    }
}

/// A set in another precision, such as `f32` after a design in `f64`.
pub trait Cast<T> {
    /// The same set for the other numbers.
    type Output;

    /// Rounds everything to the nearest number.
    fn cast(&self) -> Self::Output;
}

/// A set that can leave some room at its edge, for a [`Tube`](super::tube::Tube).
pub trait Shrink<S, const M: usize>: Set<S, M> {
    /// The same kind of set.
    type Output;

    /// All points that stay in the set whatever pushes them, or somewhat fewer. `None` if there are none.
    ///
    /// `reach` says how far something can push in a direction: the most of `direction · push`. It is as far in the
    /// opposite direction.
    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Self::Output>;
}

/// How far something can push each number.
fn reaches<S: Real, const M: usize>(reach: &impl Fn(&SVector<S, M>) -> S) -> SVector<S, M> {
    SVector::from_fn(|i, _| {
        reach(&SVector::from_fn(
            |j, _| {
                if i == j { S::one() } else { S::zero() }
            },
        ))
    })
}

fn rounded<S: Real, T: Real, const M: usize>(vector: &SVector<S, M>) -> SVector<T, M> {
    vector.map(number)
}

/// Everything is allowed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Everything;

impl<S, const M: usize> Set<S, M> for Everything {
    fn project(&self, _: &mut SVector<S, M>) {}

    fn groups(&self) -> [usize; M] {
        array::from_fn(|i| i)
    }
}

impl<T> Cast<T> for Everything {
    type Output = Self;

    fn cast(&self) -> Self {
        *self
    }
}

impl<S, const M: usize> Shrink<S, M> for Everything {
    type Output = Self;

    fn shrink(&self, _: &impl Fn(&SVector<S, M>) -> S) -> Option<Self> {
        Some(*self)
    }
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

    fn groups(&self) -> [usize; M] {
        array::from_fn(|i| i)
    }
}

impl<S: Real, T: Real, const M: usize> Cast<T> for Range<S, M> {
    type Output = Range<T, M>;

    fn cast(&self) -> Range<T, M> {
        Range::new(rounded(&self.low), rounded(&self.high))
    }
}

impl<S: Real, const M: usize> Shrink<S, M> for Range<S, M> {
    type Output = Self;

    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Self> {
        let room = reaches(reach);
        let (low, high) = (self.low + room, self.high - room);
        let is_left = low.iter().zip(high.iter()).all(|(low, high)| low <= high);
        is_left.then_some(Self { low, high })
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

impl<S: Real, T: Real, const M: usize> Cast<T> for Ball<S, M> {
    type Output = Ball<T, M>;

    fn cast(&self) -> Ball<T, M> {
        Ball {
            center: rounded(&self.center),
            radius: number(self.radius),
        }
    }
}

impl<S: Real, const M: usize> Shrink<S, M> for Ball<S, M> {
    type Output = Self;

    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Self> {
        // No push is longer than the diagonal of the box around all of them.
        let radius = self.radius - reaches(reach).norm();
        let center = self.center;
        (radius >= S::zero()).then_some(Self { center, radius })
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

impl<S: Real, T: Real> Cast<T> for Shares<S> {
    type Output = Shares<T>;

    fn cast(&self) -> Shares<T> {
        Shares {
            total: number(self.total),
        }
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

impl<S: Real, T: Real, const M: usize> Cast<T> for HalfSpace<S, M> {
    type Output = HalfSpace<T, M>;

    fn cast(&self) -> HalfSpace<T, M> {
        HalfSpace {
            direction: rounded(&self.direction),
            most: number(self.most),
        }
    }
}

impl<S: Real, const M: usize> Shrink<S, M> for HalfSpace<S, M> {
    type Output = Self;

    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Self> {
        let most = self.most - reach(&self.direction);
        let direction = self.direction;
        FloatCore::is_finite(most).then_some(Self { direction, most })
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

impl<S: Real, T: Real, const M: usize> Cast<T> for Plane<S, M> {
    type Output = Plane<T, M>;

    fn cast(&self) -> Plane<T, M> {
        Plane {
            direction: rounded(&self.direction),
            value: number(self.value),
        }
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

impl<S: Real, T: Real> Cast<T> for Cone<S> {
    type Output = Cone<T>;

    fn cast(&self) -> Cone<T> {
        Cone {
            slope: number(self.slope),
        }
    }
}

/// How much higher the tip of a cone has to be, so that something above it stays above the old one.
fn raise<S: Real, const M: usize>(slope: S, room: &SVector<S, M>) -> SVector<S, M> {
    let mut side = *room;
    side[M - 1] = S::zero();
    let up = side.norm() / slope + room[M - 1];
    SVector::from_fn(|i, _| if i + 1 == M { up } else { S::zero() })
}

/// The tip is higher. This leaves the least room that is enough if the pushes to the sides are independent.
impl<S: Real, const M: usize> Shrink<S, M> for Cone<S> {
    type Output = Moved<Self, S, M>;

    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Moved<Self, S, M>> {
        let (set, by) = (*self, raise(self.slope, &reaches(reach)));
        all_finite(&by).then_some(Moved { set, by })
    }
}

/// A [`Cone`] that ends at a distance from its tip.
///
/// That is what a rocket engine can do: it tilts by an angle whose tangent is `slope`, and the thrust has a
/// highest value in whichever direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundCone<S> {
    /// How wide it opens. Above 0.
    pub slope: S,
    /// How far everything may be from the tip. Not negative.
    pub radius: S,
}

impl<S: Real, const M: usize> Set<S, M> for RoundCone<S> {
    fn project(&self, point: &mut SVector<S, M>) {
        // One after the other gives the nearest point in both, because the ball has its center at the tip.
        Cone { slope: self.slope }.project(point);
        let center = SVector::zeros();
        let radius = self.radius;
        Ball { center, radius }.project(point);
    }
}

impl<S: Real, T: Real> Cast<T> for RoundCone<S> {
    type Output = RoundCone<T>;

    fn cast(&self) -> RoundCone<T> {
        RoundCone {
            slope: number(self.slope),
            radius: number(self.radius),
        }
    }
}

/// The tip is higher, and the end closer. That leaves out a bit more than necessary at the round end.
impl<S: Real, const M: usize> Shrink<S, M> for RoundCone<S> {
    type Output = Moved<Self, S, M>;

    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Moved<Self, S, M>> {
        let room = reaches(reach);
        let by = raise(self.slope, &room);
        let set = Self {
            slope: self.slope,
            radius: self.radius - room.norm() - by[M - 1],
        };
        (set.radius >= S::zero()).then_some(Moved { set, by })
    }
}

/// A [`Cone`] that ends at a height.
///
/// That is a foot that must not press on the ground harder than `height`, because its motors are not stronger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatCone<S> {
    /// How wide it opens. Above 0.
    pub slope: S,
    /// The most that the last number may be. Not negative.
    pub height: S,
}

impl<S: Real, const M: usize> Set<S, M> for FlatCone<S> {
    fn project(&self, point: &mut SVector<S, M>) {
        let mut near = *point;
        Cone { slope: self.slope }.project(&mut near);
        if near[M - 1] <= self.height {
            *point = near;
            return;
        }
        // The nearest point is on the lid, which is a ball of all numbers but the last.
        point[M - 1] = S::zero();
        let (side, most) = (point.norm(), self.slope * self.height);
        if side > most {
            *point *= most / side;
        }
        point[M - 1] = self.height;
    }
}

impl<S: Real, T: Real> Cast<T> for FlatCone<S> {
    type Output = FlatCone<T>;

    fn cast(&self) -> FlatCone<T> {
        FlatCone {
            slope: number(self.slope),
            height: number(self.height),
        }
    }
}

/// The tip is higher, and the lid lower.
impl<S: Real, const M: usize> Shrink<S, M> for FlatCone<S> {
    type Output = Moved<Self, S, M>;

    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Moved<Self, S, M>> {
        let room = reaches(reach);
        let by = raise(self.slope, &room);
        let set = Self {
            slope: self.slope,
            height: self.height - room[M - 1] - by[M - 1],
        };
        (set.height >= S::zero()).then_some(Moved { set, by })
    }
}

/// Another set, somewhere else. Such as a [`Cone`] over a landing pad that is not at 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moved<F, S, const M: usize> {
    /// The set.
    pub set: F,
    /// How far each point of it moves.
    pub by: SVector<S, M>,
}

impl<S: Real, F: Set<S, M>, const M: usize> Set<S, M> for Moved<F, S, M> {
    fn project(&self, point: &mut SVector<S, M>) {
        *point -= self.by;
        self.set.project(point);
        *point += self.by;
    }

    fn groups(&self) -> [usize; M] {
        self.set.groups()
    }
}

impl<S: Real, F: Shrink<S, M>, const M: usize> Shrink<S, M> for Moved<F, S, M> {
    type Output = Moved<F::Output, S, M>;

    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Self::Output> {
        let (set, by) = (self.set.shrink(reach)?, self.by);
        Some(Moved { set, by })
    }
}

impl<S: Real, T: Real, F: Cast<T>, const M: usize> Cast<T> for Moved<F, S, M> {
    type Output = Moved<F::Output, T, M>;

    fn cast(&self) -> Self::Output {
        Moved {
            set: self.set.cast(),
            by: rounded(&self.by),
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

impl<S: Real, T: Real> Cast<T> for Budget<S> {
    type Output = Budget<T>;

    fn cast(&self) -> Budget<T> {
        Budget {
            most: number(self.most),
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

    fn groups(&self) -> [usize; M] {
        let (first, rest) = (self.first.groups(), self.rest.groups());
        // An index is always below the size of its set.
        array::from_fn(|i| if i < A { first[i] } else { A + rest[i - A] })
    }
}

impl<T, F: Cast<T>, R: Cast<T>, const A: usize, const B: usize> Cast<T> for Both<F, R, A, B> {
    type Output = Both<F::Output, R::Output, A, B>;

    fn cast(&self) -> Self::Output {
        Both {
            first: self.first.cast(),
            rest: self.rest.cast(),
        }
    }
}

impl<S, F, R, const A: usize, const B: usize, const M: usize> Shrink<S, M> for Both<F, R, A, B>
where
    S: Real,
    F: Shrink<S, A>,
    R: Shrink<S, B>,
{
    type Output = Both<F::Output, R::Output, A, B>;

    fn shrink(&self, reach: &impl Fn(&SVector<S, M>) -> S) -> Option<Self::Output> {
        let first = |along: &SVector<S, A>| {
            reach(&SVector::from_fn(|i, _| {
                along.get(i).copied().unwrap_or_else(S::zero)
            }))
        };
        let rest = |along: &SVector<S, B>| {
            reach(&SVector::from_fn(|i, _| {
                if i < A { S::zero() } else { along[i - A] }
            }))
        };
        Some(Both {
            first: self.first.shrink(&first)?,
            rest: self.rest.shrink(&rest)?,
        })
    }
}
