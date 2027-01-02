//! States that are not lists of numbers, such as an orientation.
//!
//! Two orientations cannot be added, and their average is not the average of their numbers. But all that
//! a filter or a controller needs is to move a state by a small step, and to find the step between two
//! states. The steps are plain vectors, so uncertainties and gains can stay matrices: they are about steps.
//!
//! [`Manifold`] is that interface. A vector has it already. Implement it for your own type, and
//! [`Kalman`](crate::kalman::Kalman), [`Ukf`](crate::ukf::Ukf) and
//! [`StateFeedback`](crate::feedback::StateFeedback) can work with it.
//!
//! ```
//! use core::f32::consts::{PI, TAU};
//! use skeg::{feedback::StateFeedback, manifold::Manifold};
//! use skeg::nalgebra::{Matrix1, Vector1};
//!
//! /// A direction on a map, in rad. After a full turn it starts again.
//! #[derive(Clone, Copy)]
//! struct Heading(f32);
//!
//! impl Manifold<f32, 1> for Heading {
//!     fn plus(&self, step: &Vector1<f32>) -> Self {
//!         Self((self.0 + step[0]).rem_euclid(TAU))
//!     }
//!     fn minus(&self, from: &Self) -> Vector1<f32> {
//!         // The short way.
//!         Vector1::new((self.0 - from.0 + PI).rem_euclid(TAU) - PI)
//!     }
//! }
//!
//! // From 350° to 10°, it turns by 20° to the left, and not by 340° to the right.
//! let degrees = |angle: f32| Heading(angle.to_radians());
//! let steer = StateFeedback::towards(degrees(10.0), Matrix1::new(1.0));
//! let command = steer.command(&degrees(350.0)).expect("a valid heading");
//! assert!((command[0].to_degrees() - 20.0).abs() < 1e-3);
//! ```
//!
//! # Several things in one state
//!
//! An orientation often comes with a vector, such as how fast it turns or how far off the gyroscope is.
//! [`Pair`] puts two states into one. Nest it for more.
//!
//! # Orientations in space
//!
//! They need the third method as well, [`transport`](Manifold::transport), or a filter becomes sure of what
//! it cannot know. `tests/common/rotation.rs` has an example, a unit quaternion.
//!
//! # Models
//!
//! Everything small is a step: errors, uncertainties, and what enters a Jacobian. So for a state `x`, a
//! motion or a sensor `f` and a small step `e`, its Jacobian `F` says that
//!
//! - `f(x.plus(e))` is about `f(x).plus(F * e)` for a motion, whose result is a state, and
//! - `f(x.plus(e))` is about `f(x) + F * e` for a sensor, whose result is a vector.
//!
//! What the elements of a step mean is up to the type. For an orientation that turns what a sensor sees
//! into the room, it matters whether a step is about the axes of the sensor or those of the room. Models
//! have to follow the type. [`kalman`](crate::kalman) and [`ukf`](crate::ukf) say what else they need.
//!
//! # Plans
//!
//! A planner has to know how the next state changes with this one, and gets that from numbers that carry
//! [slopes](crate::optimize::Number). So it needs the same state with other numbers in it. [`Space`] says how to get
//! there and back, and [`AnyTask`](crate::optimize::AnyTask) is a task for such a state.
//!
//! # What does not work
//!
//! **Large uncertainties.** An orientation that is uncertain by more than about 1 rad cannot be told from
//! one that is turned the other way. No filter in here can handle that, because they all have only one
//! guess. Start with a rough measurement instead.

use nalgebra::{SMatrix, SVector, Scalar};

use crate::{optimize::Number, real::Real};

/// Something that can be moved by a step of `N` numbers. See the [module docs](self).
///
/// These have to hold, up to rounding, for all states `x` and `y` and all steps that are not too long. For
/// orientations, that is less than half a turn.
///
/// - `x.plus(0)` is `x`.
/// - `x.plus(y.minus(x))` is `y`.
/// - `x.plus(step).minus(x)` is `step`.
/// - If there is a NaN or an infinity in one of two states, there is one in the step between them. This is
///   how nonsense gets noticed.
///
/// (Papers write ⊞ and ⊟ for the first two methods, "boxplus" and "boxminus". For a Lie group, they are the
/// product with an exponential, and the logarithm of a quotient. See Solà et al., "A micro Lie theory for
/// state estimation in robotics", 2018.)
#[doc(alias = "boxplus")]
#[doc(alias = "boxminus")]
#[doc(alias = "lie")]
pub trait Manifold<T: Real, const N: usize>: Copy {
    /// Whether steps simply add up, as for a vector. This only saves work, so leave it out if in doubt.
    ///
    /// If it is `true`, two steps after another must be the same as their sum, and
    /// [`transport`](Self::transport) is not used.
    const FLAT: bool = false;

    /// Where a step leads to from here.
    #[must_use]
    fn plus(&self, step: &SVector<T, N>) -> Self;

    /// The step that leads from `from` to here. If there are several, the shortest one.
    #[must_use]
    fn minus(&self, from: &Self) -> SVector<T, N>;

    /// How a small error of this state is seen from `self.plus(step)`.
    ///
    /// An error stays the same in the room when the state moves, such as "1° too far about the vertical".
    /// But if steps are about the axes of a body, the vertical is another axis of the body then. With this
    /// matrix `M`, `x.plus(error).plus(step)` is about `x.plus(step).plus(M * error)`.
    ///
    /// So for an orientation it is the inverse of the turn `step`, and for a pose the inverse adjoint of
    /// the step. Leave it out for vectors, for turns about one axis, and if steps are about the axes of the
    /// room. It is the identity then.
    ///
    /// A Kalman filter needs it after each correction, to see its uncertainty from the new state.
    /// (Error-state filters call that the reset.) **Do not use the derivative of [`plus`](Self::plus)
    /// here,** which is the right Jacobian for an orientation. It turns only about half as far. What no
    /// sensor sees, such as the heading if all they see is what is up, then slowly mixes with what they do
    /// see, and the filter becomes sure of something that it cannot know.
    ///
    /// This assumes that what no sensor sees is fixed in the room. If it is fixed in the body, such as how
    /// far it is turned about its own mast when only the direction of the mast is seen, use the identity
    /// instead.
    #[doc(alias = "adjoint")]
    #[doc(alias = "reset")]
    #[must_use]
    fn transport(&self, _step: &SVector<T, N>) -> SMatrix<T, N, N> {
        SMatrix::identity()
    }

    /// Multiplies `errors` with [`transport`](Self::transport). Each column is an error, or a part of one.
    ///
    /// This only saves work, so leave it out if in doubt. It helps for a large state of which only a few
    /// numbers belong to an orientation, because a filter does this three times for each reading.
    fn carry<const K: usize>(&self, step: &SVector<T, N>, errors: &mut SMatrix<T, N, K>) {
        *errors = self.transport(step) * *errors;
    }
}

impl<T: Real, const N: usize> Manifold<T, N> for SVector<T, N> {
    const FLAT: bool = true;

    fn plus(&self, step: &Self) -> Self {
        self + step
    }

    fn minus(&self, from: &Self) -> Self {
        self - from
    }
}

/// A [`Manifold`] whose states can also be made of numbers that carry slopes, so that
/// [`Ilqr`](crate::optimize::ilqr::Ilqr) and [`Mpc`](crate::optimize::Mpc) can plan with it.
///
/// A vector is one, and a [`Pair`] of two of them. For your own type `State<S>`, let it hold any
/// [`Number`]. Then [`With<T>`](Self::With) is `State<T>`.
///
/// Solvers only call [`moved`](Self::moved) and [`step_to`](Self::step_to) with numbers that carry slopes for steps that
/// are 0, or nearly. But the slopes have to be right there, and that is where many formulas divide 0 by 0. Look at the
/// [value](Number::value) and take the first terms of a series if it is small. `tests/space.rs` has an orientation as an
/// example.
///
/// These have to hold as well:
///
/// - `x.moved(step)` and [`x.plus(step)`](Manifold::plus) are the same for plain numbers.
/// - `x.step_to(y)` and [`y.minus(x)`](Manifold::minus) are, too.
pub trait Space<S: Real, const N: usize>: Manifold<S, N> {
    /// Whether [`coordinates`](Self::coordinates) tell everything about a state.
    ///
    /// A state can also have notes about the step that led to it, such as the forces that a model worked out on the
    /// way. Then say `false`, or use [`Noted`]. [`AnyTask::excess`](crate::optimize::AnyTask::excess) can read them, and nothing else, because a
    /// solver does not keep them.
    const COMPLETE: bool = true;

    /// The same state, made of other numbers.
    type With<T: Number<S>>: Copy;

    /// Some state that never changes, such as one that is not turned.
    fn origin() -> Self;

    /// Where a step leads to from here.
    fn moved<T: Number<S>>(&self, step: &SVector<T, N>) -> Self::With<T>;

    /// The step that leads from here to another state.
    fn step_to<T: Number<S>>(&self, to: &Self::With<T>) -> SVector<T, N>;

    /// The state as a vector: the step from the [`origin`](Self::origin) to here.
    ///
    /// Good for writing it down, and not for computing with it. For an orientation, it jumps after half a turn.
    #[must_use]
    fn coordinates(&self) -> SVector<S, N> {
        self.minus(&Self::origin())
    }

    /// The state with these [`coordinates`](Self::coordinates).
    #[must_use]
    fn at(coordinates: &SVector<S, N>) -> Self {
        Self::origin().plus(coordinates)
    }
}

impl<S: Real, const N: usize> Space<S, N> for SVector<S, N> {
    type With<T: Number<S>> = SVector<T, N>;

    fn origin() -> Self {
        Self::zeros()
    }

    fn moved<T: Number<S>>(&self, step: &SVector<T, N>) -> SVector<T, N> {
        SVector::from_fn(|i, _| step[i] + self[i])
    }

    fn step_to<T: Number<S>>(&self, to: &SVector<T, N>) -> SVector<T, N> {
        SVector::from_fn(|i, _| to[i] - self[i])
    }

    fn coordinates(&self) -> Self {
        *self
    }

    fn at(coordinates: &Self) -> Self {
        *coordinates
    }
}

/// Two states as one, such as an orientation and a vector.
///
/// `NA` and `NB` are the sizes of their steps. A step of the pair has the numbers of the first one and then
/// those of the second one.
///
/// ```
/// use skeg::{manifold::{Manifold, Pair}, nalgebra::{Vector1, Vector2, Vector3}};
///
/// // Two vectors, only to show how it works. With an orientation it would be
/// // `Pair<Orientation, 3, Vector3<f32>, 3>`, and a step would have 6 numbers.
/// type Cart = Pair<Vector2<f32>, 2, Vector1<f32>, 1>;
///
/// let start: Cart = Pair(Vector2::new(1.0, 2.0), Vector1::new(3.0));
/// let end = start.plus(&Vector3::new(0.1, 0.2, 0.3));
/// assert_eq!(end.1, Vector1::new(3.3));
/// ```
///
/// It is a [`Manifold`] for `N = NA + NB`. Any other `N` does not compile. (Rust cannot work out the sum by
/// itself yet.)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pair<A, const NA: usize, B, const NB: usize>(
    /// The first one.
    pub A,
    /// The second one.
    pub B,
);

impl<T, const N: usize, A, const NA: usize, B, const NB: usize> Manifold<T, N>
    for Pair<A, NA, B, NB>
where
    T: Real,
    A: Manifold<T, NA>,
    B: Manifold<T, NB>,
{
    const FLAT: bool = A::FLAT && B::FLAT;

    fn plus(&self, step: &SVector<T, N>) -> Self {
        let (a, b) = split(step);
        Self(self.0.plus(&a), self.1.plus(&b))
    }

    fn minus(&self, from: &Self) -> SVector<T, N> {
        const { assert!(NA + NB == N, "the sizes of a pair must add up") }
        let mut step = SVector::<T, N>::zeros();
        step.fixed_rows_mut::<NA>(0)
            .copy_from(&self.0.minus(&from.0));
        step.fixed_rows_mut::<NB>(NA)
            .copy_from(&self.1.minus(&from.1));
        step
    }

    fn transport(&self, step: &SVector<T, N>) -> SMatrix<T, N, N> {
        let (a, b) = split(step);
        let mut matrix = SMatrix::<T, N, N>::zeros();
        matrix
            .fixed_view_mut::<NA, NA>(0, 0)
            .copy_from(&self.0.transport(&a));
        matrix
            .fixed_view_mut::<NB, NB>(NA, NA)
            .copy_from(&self.1.transport(&b));
        matrix
    }

    fn carry<const K: usize>(&self, step: &SVector<T, N>, errors: &mut SMatrix<T, N, K>) {
        let (a, b) = split(step);
        if !A::FLAT {
            let mut part = errors.fixed_rows::<NA>(0).into_owned();
            self.0.carry(&a, &mut part);
            errors.fixed_rows_mut::<NA>(0).copy_from(&part);
        }
        if !B::FLAT {
            let mut part = errors.fixed_rows::<NB>(NA).into_owned();
            self.1.carry(&b, &mut part);
            errors.fixed_rows_mut::<NB>(NA).copy_from(&part);
        }
    }
}

impl<S, const N: usize, A, const NA: usize, B, const NB: usize> Space<S, N> for Pair<A, NA, B, NB>
where
    S: Real,
    A: Space<S, NA>,
    B: Space<S, NB>,
{
    const COMPLETE: bool = A::COMPLETE && B::COMPLETE;

    type With<T: Number<S>> = Pair<A::With<T>, NA, B::With<T>, NB>;

    fn origin() -> Self {
        Self(A::origin(), B::origin())
    }

    fn moved<T: Number<S>>(&self, step: &SVector<T, N>) -> Self::With<T> {
        let (a, b) = split(step);
        Pair(self.0.moved(&a), self.1.moved(&b))
    }

    fn step_to<T: Number<S>>(&self, to: &Self::With<T>) -> SVector<T, N> {
        const { assert!(NA + NB == N, "the sizes of a pair must add up") }
        let (a, b) = (self.0.step_to(&to.0), self.1.step_to(&to.1));
        SVector::from_fn(|i, _| if i < NA { a[i] } else { b[i - NA] })
    }
}

/// A state, and notes about the step that led to it, for [`AnyTask::excess`](crate::optimize::AnyTask::excess).
///
/// Some limits are about what happens during a step, and not about where it leads, such as how hard the ground pushes the foot of
/// a robot. If the model works that out anyway, it can put it here. The notes are no part of the state: they change
/// no step between two states, and a state from anywhere else has zeros there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Noted<X, V>(
    /// The state.
    pub X,
    /// The notes, a vector.
    pub V,
);

impl<S: Real, X: Manifold<S, N>, const N: usize, const K: usize> Manifold<S, N>
    for Noted<X, SVector<S, K>>
{
    const FLAT: bool = X::FLAT;

    fn plus(&self, step: &SVector<S, N>) -> Self {
        Self(self.0.plus(step), SVector::zeros())
    }

    fn minus(&self, from: &Self) -> SVector<S, N> {
        self.0.minus(&from.0)
    }

    fn transport(&self, step: &SVector<S, N>) -> SMatrix<S, N, N> {
        self.0.transport(step)
    }

    fn carry<const L: usize>(&self, step: &SVector<S, N>, errors: &mut SMatrix<S, N, L>) {
        self.0.carry(step, errors);
    }
}

impl<S: Real, X: Space<S, N>, const N: usize, const K: usize> Space<S, N>
    for Noted<X, SVector<S, K>>
{
    const COMPLETE: bool = false;

    type With<T: Number<S>> = Noted<X::With<T>, SVector<T, K>>;

    fn origin() -> Self {
        Self(X::origin(), SVector::zeros())
    }

    fn moved<T: Number<S>>(&self, step: &SVector<T, N>) -> Self::With<T> {
        Noted(self.0.moved(step), SVector::zeros())
    }

    fn step_to<T: Number<S>>(&self, to: &Self::With<T>) -> SVector<T, N> {
        self.0.step_to(&to.0)
    }
}

/// The part of a step for each of a pair.
fn split<T: Scalar, const N: usize, const NA: usize, const NB: usize>(
    step: &SVector<T, N>,
) -> (SVector<T, NA>, SVector<T, NB>) {
    const { assert!(NA + NB == N, "the sizes of a pair must add up") }
    (
        step.fixed_rows::<NA>(0).into_owned(),
        step.fixed_rows::<NB>(NA).into_owned(),
    )
}
