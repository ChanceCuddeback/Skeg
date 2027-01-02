//! Where a controller is good for, and when to hand over to the next one.
//!
//! Most controllers only work in some states. An [LQR](crate::design::lqr) holds a pendulum upright if it is nearly
//! there already, and something else has to get it there. A [`Region`] is such a set of states, and a
//! [`Switch`] picks from a list of controllers the first one whose region the state is in.
//!
//! # The rule
//!
//! Funnels lead into funnels. Picture each controller as a funnel: whatever falls in at the wide top comes out at
//! the narrow bottom. If each bottom fits into the top of another funnel, they work together as
//! well as each does alone. (This is known as sequential composition.)
//!
//! So make a list of [`Stage`]s, with the goal first, and see to it that **each stage ends inside a
//! region of an earlier one**. As the [`Switch`] only moves towards the front of the list, unless something pushes the
//! system out, it gets to the goal after at most one turn of each stage. There are two kinds:
//!
//! - [`Stage::Hold`] is good for as long as the state is in a region that does not move. For example an LQR, or, for the
//!   last stage, something that works [everywhere](Region::everywhere) and is slow or rough.
//! - [`Stage::Follow`] is a [`Funnel`]: a plan with its feedback, and a region around it that moves along.
//!   As long as the system does not care what time it is, it may enter a funnel at any point.
//!
//! ```
//! use skeg::{Constant, Controller, Elapsed, feedback::StateFeedback};
//! use skeg::nalgebra::{RowVector2, Vector1, Vector2};
//! use skeg::region::{Region, Stage, Switch};
//! # use skeg::nalgebra::Matrix2;
//! use core::f32::consts::PI;
//!
//! // An angle and its rate. Upright is half a turn from hanging down.
//! let top = Vector2::new(PI, 0.0);
//! let near = Region::new(top, Matrix2::new(40.0, 8.0, 8.0, 2.0), 2.0).with_angles([true, false]);
//!
//! // `StateFeedback` alone would take 3 turns for something else than 0 turns. The region takes care of that.
//! let hold = StateFeedback::towards(top, RowVector2::new(20.0, 4.0)).with_limit(3.0);
//! let stages: [Stage<f32, 2, 1, _>; 1] = [Stage::Hold { region: near, policy: hold }];
//! let mut control = Switch::new(&stages);
//!
//! let choice = control.step(&Vector2::new(7.0 * PI + 0.1, 0.0), Elapsed::START).expect("close to the top");
//! assert_eq!(choice.stage, 0);
//! assert!((choice.command[0] + 2.0).abs() < 1e-4);
//!
//! // Nothing knows what to do down here.
//! assert_eq!(control.step(&Vector2::zeros(), Elapsed::seconds(0.01)), None);
//! ```
//!
//! # Where regions come from
//!
//! From a computer, before. `skeg-lab-optimal` estimates how large a region or a funnel may be by simulating many
//! starts, and grows whole trees of funnels. For the shape, take the cost-to-go of the LQR, which is the
//! solution of its Riccati equation.
//!
//! # What it cannot do
//!
//! - **It believes your regions.** If one is too large, the stage fails inside it, and nothing here
//!   notices before the state is outside.
//! - **It knows nothing of the regions' overlap.** Whether each stage ends in another one is yours to check, and
//!   with a margin: the hand-over to an earlier stage waits until the state is
//!   [well inside](Switch::with_entry).
//! - **Close to the edge of two regions, it can go back and forth,** if noise pushes the state out of both in turn. Let them
//!   overlap, or put one that contains everything last.
//! - **Long and thin regions** need digits. In `f32`, a shape whose largest and smallest eigenvalue differ by a factor of
//!   10⁵ leaves about two correct digits. Choose units in which all numbers of the state are of a similar size.

use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use crate::{
    Controller, Elapsed, Policy,
    format::Format,
    real::{Real, all_finite, real},
};

/// All states with `(x - center)' * shape * (x - center) <= level`. (An ellipsoid.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Region<T, const N: usize> {
    /// The middle.
    pub center: SVector<T, N>,
    /// How fast the value grows in each direction. Symmetric and without negative eigenvalues. `S` in textbooks.
    pub shape: SMatrix<T, N, N>,
    /// The value at the edge. `ρ` in textbooks.
    pub level: T,
    /// Which numbers of the state are angles in rad, so that a whole turn makes no difference.
    pub angles: SVector<bool, N>,
}

impl<T: Real, const N: usize> Region<T, N> {
    /// A region without angles.
    ///
    /// `shape` has to be symmetric, and must not be negative in any direction. Nothing checks that: with a shape that is
    /// negative somewhere, states that are far away count as inside.
    pub fn new(center: SVector<T, N>, shape: SMatrix<T, N, N>, level: T) -> Self {
        Self {
            center,
            shape,
            level,
            angles: SVector::repeat(false),
        }
    }

    /// Contains every state, as long as it is finite.
    pub fn everywhere() -> Self {
        Self::new(SVector::zeros(), SMatrix::zeros(), T::one())
    }

    /// Says which numbers of the state are angles in rad.
    #[must_use]
    pub fn with_angles(mut self, angles: [bool; N]) -> Self {
        self.angles = SVector::from(angles);
        self
    }

    /// From the center to the state. For angles, that is the short way, so at most half a turn.
    pub fn offset(&self, state: &SVector<T, N>) -> SVector<T, N> {
        let turn = T::two_pi();
        let far = state - self.center;
        far.zip_map(&self.angles, |far, is_angle| {
            if is_angle {
                far - FloatCore::round(far / turn) * turn
            } else {
                far
            }
        })
    }

    /// The same state, but with angles that are at most half a turn from the center.
    ///
    /// Whatever does not know about angles can work with that.
    pub fn unwound(&self, state: &SVector<T, N>) -> SVector<T, N> {
        let near = self.center + self.offset(state);
        // Do not round what is not an angle.
        SVector::from_fn(|i, _| if self.angles[i] { near[i] } else { state[i] })
    }

    /// `(x - center)' * shape * (x - center)`: 0 in the center and [`level`](Self::level) at the edge. `V(x)` in textbooks.
    pub fn value(&self, state: &SVector<T, N>) -> T {
        let offset = self.offset(state);
        offset.dot(&(self.shape * offset))
    }

    /// Whether the state is inside or on the edge. `false` if it is not finite.
    pub fn contains(&self, state: &SVector<T, N>) -> bool {
        self.value(state) <= self.level
    }

    /// Part of the way to another region: 0 is this one, and 1 the other. It is a straight line for each number.
    #[must_use]
    fn towards(&self, other: &Self, part: T) -> Self {
        Self {
            center: self.center + (other.center - self.center) * part,
            shape: self.shape + (other.shape - self.shape) * part,
            level: self.level + (other.level - self.level) * part,
            angles: self.angles,
        }
    }
}

impl<const N: usize> Region<f64, N> {
    /// The same with other numbers, such as `f32` for a chip. Regions are best worked out in `f64`.
    #[must_use]
    pub fn cast<U: Real>(&self) -> Region<U, N> {
        Region {
            center: self.center.cast(),
            shape: self.shape.cast(),
            level: real(self.level),
            angles: self.angles,
        }
    }
}

/// One moment of a [`Funnel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Knot<T, const N: usize, const M: usize> {
    /// Around the planned state. If that is an angle, do not jump by a turn from one knot to the next.
    pub region: Region<T, N>,
    /// The planned input from here to the next knot. The one of the last knot is never used.
    pub input: SVector<T, M>,
    /// How much to add to the input for each unit that the state is off, from here to the next knot. For an LQR, that is
    /// minus its gain.
    pub gain: SMatrix<T, M, N>,
}

impl<const N: usize, const M: usize> Knot<f64, N, M> {
    /// The same with other numbers, such as `f32` for a chip.
    #[must_use]
    pub fn cast<U: Real>(&self) -> Knot<U, N, M> {
        Knot {
            region: self.region.cast(),
            input: self.input.cast(),
            gain: self.gain.cast(),
        }
    }
}

/// A plan with its feedback and with the states from which that works. (A time-varying region of attraction, or tube.)
///
/// The knots are only borrowed, so they can stay in flash. The input and the gain stay the same from one knot to the
/// next, as in a [`Plan`](crate::optimize::Plan), and everything else moves in a straight line.
///
/// As a [`Policy`], it is `None` outside of the region and after the last knot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Funnel<'a, T, const N: usize, const M: usize> {
    knots: &'a [Knot<T, N, M>],
    /// From one knot to the next, in seconds.
    step: T,
    limit: T,
}

impl<'a, T: Real, const N: usize, const M: usize> Funnel<'a, T, N, M> {
    /// Knots that are `step` seconds apart, without a limit for the inputs.
    ///
    /// # Panics
    ///
    /// If there are fewer than two knots, or `step` is not above 0.
    pub fn new(knots: &'a [Knot<T, N, M>], step: T) -> Self {
        assert!(knots.len() >= 2, "a funnel needs a start and an end");
        assert!(
            step > T::zero() && FloatCore::is_finite(step),
            "a step must take some time"
        );
        Self {
            knots,
            step,
            limit: <T as FloatCore>::max_value(),
        }
    }

    /// Keeps each input between `-limit` and `limit`.
    ///
    /// # Panics
    ///
    /// If `limit` is not above 0.
    #[must_use]
    pub fn with_limit(mut self, limit: T) -> Self {
        assert!(limit > T::zero(), "a limit must be above 0");
        self.limit = limit;
        self
    }

    /// Its knots.
    pub const fn knots(&self) -> &'a [Knot<T, N, M>] {
        self.knots
    }

    /// How long it takes from the first knot to the last, in seconds.
    pub fn seconds(&self) -> T {
        self.step * real((self.knots.len() - 1) as f64)
    }

    /// The knot at or before a time, and the region then. `None` before the start, and from the last knot on.
    fn at(&self, age: T) -> Option<(&'a Knot<T, N, M>, Region<T, N>)> {
        if age < T::zero() {
            return None;
        }
        let steps = age / self.step;
        // A trace more, so that rounding does not lead to the knot before. NaN is `None`.
        let k = (steps + real(1e-3)).to_usize()?;
        let next = self.knots.get(k.checked_add(1)?)?;
        let knot = &self.knots[k];
        let part = FloatCore::max(steps - real(k as f64), T::zero());
        Some((knot, knot.region.towards(&next.region, part)))
    }

    /// The region `age` seconds after the first knot. `None` before that, and from the last knot on.
    pub fn region(&self, age: T) -> Option<Region<T, N>> {
        self.at(age).map(|(_, region)| region)
    }

    /// The last moment at which one could enter in this state, in seconds after the first knot. It only looks at
    /// the knots, and only at the innermost `part` of the value of each.
    ///
    /// It looks at every knot if there is none.
    pub fn entrance(&self, state: &SVector<T, N>, part: T) -> Option<T> {
        let (_, starts) = self.knots.split_last()?;
        let k = starts
            .iter()
            .rposition(|knot| knot.region.value(state) <= knot.region.level * part)?;
        Some(self.step * real(k as f64))
    }

    /// The input, and how far out the state is.
    fn act(&self, state: &SVector<T, N>, age: T) -> Option<(SVector<T, M>, T)> {
        let (knot, region) = self.at(age)?;
        let fraction = inside(&region, state)?;
        let input = knot.input + knot.gain * region.offset(state);
        // A limit would turn NaN into some number.
        all_finite(&input).then(|| {
            let limited = |u| FloatCore::max(FloatCore::min(u, self.limit), -self.limit);
            (input.map(limited), fraction)
        })
    }
}

/// How far out a state is, from 0 in the center to 1 at the edge. `None` if it is outside.
fn inside<T: Real, const N: usize>(region: &Region<T, N>, state: &SVector<T, N>) -> Option<T> {
    let value = region.value(state);
    // A level of 0 has only its center inside.
    (value <= region.level).then(|| {
        if value > T::zero() {
            value / region.level
        } else {
            T::zero()
        }
    })
}

impl<T: Real, const N: usize, const M: usize> Policy for Funnel<'_, T, N, M> {
    type Scalar = T;
    type State = SVector<T, N>;
    type Command = SVector<T, M>;

    fn command(&self, state: &SVector<T, N>, age: T) -> Option<SVector<T, M>> {
        self.act(state, age).map(|(input, _)| input)
    }
}

/// A controller and the states that it is good for: one entry in the list of a [`Switch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stage<'a, T, const N: usize, const M: usize, P> {
    /// For as long as the state is in a region.
    Hold {
        /// Where it works.
        region: Region<T, N>,
        /// What to do there. It gets the state with [angles close to the center](Region::unwound), and as its age
        /// the time since this stage took over. If it says `None`, that counts as if the state were outside.
        policy: P,
    },
    /// Along a plan, until that ends.
    Follow(Funnel<'a, T, N, M>),
}

impl<T: Real, const N: usize, const M: usize, P> Stage<'_, T, N, M, P>
where
    P: Policy<Scalar = T, State = SVector<T, N>, Command = SVector<T, M>>,
{
    /// The age at which one can enter, if at all.
    fn entrance(&self, state: &SVector<T, N>, part: T) -> Option<T> {
        match self {
            Self::Hold { region, .. } => (region.value(state) <= region.level * part).then(T::zero),
            Self::Follow(funnel) => funnel.entrance(state, part),
        }
    }

    fn act(&self, state: &SVector<T, N>, age: T) -> Option<(SVector<T, M>, T)> {
        match self {
            Self::Hold { region, policy } => {
                let fraction = inside(region, state)?;
                let command = policy.command(&region.unwound(state), age)?;
                all_finite(&command).then_some((command, fraction))
            }
            Self::Follow(funnel) => funnel.act(state, age),
        }
    }
}

/// What a [`Switch`] says after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "T: nalgebra::Scalar + serde::Serialize",
        deserialize = "T: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Choice<T, const M: usize> {
    /// What to do now.
    pub command: SVector<T, M>,
    /// Which stage says so, counted from 0, the goal.
    pub stage: usize,
    /// How long that stage has been at it, in seconds. In a funnel, from its first knot.
    pub age: T,
    /// How far out in its region the state is: 0 in the center, and 1 at the edge. If it often gets close to 1, the
    /// model is wrong or something pushes harder than expected.
    pub fraction: T,
}

/// What a [`Switch`] remembers: which stage is at work, and for how long.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SwitchState<T> {
    /// It starts at 101, because this began with a 0 or a 1 when there was no number.
    format: Format<101>,
    active: Option<(usize, T)>,
}

/// Hands over from one controller to the next, on the way to the first of them. See the [module docs](self).
///
/// In each step it does this:
///
/// 1. If the state is well inside an earlier stage than the present one, that takes over. If there are several, it is
///    the first one in the list.
/// 2. Otherwise the present stage goes on, as long as the state is in its region and its time is not over.
/// 3. Otherwise the first stage of the whole list takes over that has the state in its region.
/// 4. If there is none, the answer is `None`, and it starts afresh with the next state. Switch the actuator off, or
///    do whatever is safe.
///
/// "Well inside" is [stricter](Self::with_entry) than being in the region, so that noise at the edge does not make it go
/// back and forth. (Hysteresis.)
///
/// # Time
///
/// A step looks at each region of the list at most twice, and at each knot of its funnels. So the longest time grows with
/// the number of knots. A table of 358 knots for two numbers of the state takes 0.5 µs on a desktop computer, and 2 µs at
/// most.
#[derive(Clone, Copy, Debug)]
pub struct Switch<'a, T, const N: usize, const M: usize, P> {
    stages: &'a [Stage<'a, T, N, M, P>],
    entry: T,
    active: Option<(usize, T)>,
}

impl<'a, T: Real, const N: usize, const M: usize, P> Switch<'a, T, N, M, P> {
    /// Stages in the order in which they are preferred, so the goal is first.
    pub fn new(stages: &'a [Stage<'a, T, N, M, P>]) -> Self {
        Self {
            stages,
            entry: real(0.8),
            active: None,
        }
    }

    /// How far inside an earlier stage the state has to be for that to take over, as part of its
    /// [level](Region::level). It is 0.8 unless you change it. With 1, it can chatter.
    ///
    /// # Panics
    ///
    /// If it is not above 0 and at most 1.
    #[must_use]
    pub fn with_entry(mut self, part: T) -> Self {
        assert!(
            part > T::zero() && part <= T::one(),
            "the entry must be above 0 and at most 1"
        );
        self.entry = part;
        self
    }

    /// The list.
    pub const fn stages(&self) -> &'a [Stage<'a, T, N, M, P>] {
        self.stages
    }
}

impl<T, const N: usize, const M: usize, P> Controller for Switch<'_, T, N, M, P>
where
    T: Real,
    P: Policy<Scalar = T, State = SVector<T, N>, Command = SVector<T, M>>,
{
    type Scalar = T;
    type Input = SVector<T, N>;
    type Output = Choice<T, M>;
    type State = SwitchState<T>;

    /// `None` if the state is not finite or the time makes no sense. Then it remembers what it did before. `None` also if no
    /// stage has the state in its region. Then it starts afresh.
    fn step(&mut self, state: &SVector<T, N>, time: Elapsed<T>) -> Option<Choice<T, M>> {
        if !(all_finite(state) && time.is_valid()) {
            return None;
        }
        let present = self.active.and_then(|(stage, age)| {
            let age = age + time.since_last;
            let (command, fraction) = self.stages.get(stage)?.act(state, age)?;
            Some(Choice {
                command,
                stage,
                age,
                fraction,
            })
        });
        let (candidates, part) = match &present {
            Some(choice) => (&self.stages[..choice.stage], self.entry),
            None => (self.stages, T::one()),
        };
        let choice = candidates
            .iter()
            .enumerate()
            .find_map(|(stage, candidate)| {
                let age = candidate.entrance(state, part)?;
                let (command, fraction) = candidate.act(state, age)?;
                Some(Choice {
                    command,
                    stage,
                    age,
                    fraction,
                })
            })
            .or(present);
        self.active = choice.map(|choice| (choice.stage, choice.age));
        choice
    }

    fn state(&self) -> SwitchState<T> {
        SwitchState {
            format: Format,
            active: self.active,
        }
    }

    fn restore(&mut self, state: SwitchState<T>) {
        self.active = state.active;
    }
}
