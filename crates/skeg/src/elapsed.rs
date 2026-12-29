use core::{marker::PhantomData, task::Poll};

use num_traits::float::FloatCore;

/// How much time has passed since the last reading.
///
/// Nothing in this crate looks at a clock, so you have to say. That way, a recording gives the same
/// result every time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct Elapsed<T> {
    /// In seconds. 0 for the first reading.
    pub since_last: T,
    /// How far off the timestamp of this reading may be in either direction, in seconds. 0 if nothing
    /// is known about that.
    pub give_or_take: T,
}

impl<T: FloatCore> Elapsed<T> {
    /// So many seconds, with an exact timestamp.
    #[must_use]
    pub fn seconds(since_last: T) -> Self {
        Self {
            since_last,
            give_or_take: T::zero(),
        }
    }

    /// Whether these are times that can be: finite and not negative.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let valid = |time: T| time.is_finite() && time >= T::zero();
        valid(self.since_last) && valid(self.give_or_take)
    }
}

impl Elapsed<f32> {
    /// For the first reading, in single precision.
    pub const START: Self = Self {
        since_last: 0.0,
        give_or_take: 0.0,
    };
}

/// Turns a measurement into a command, or into a better estimate, again and again.
///
/// This is what [`Pid`](crate::pid::Pid), [`Kalman`](crate::kalman::Kalman) and the others have in common, so
/// that a middleware can run any of them. `surf::control::Timed` does.
pub trait Controller {
    /// Whether the output already allows for [`Elapsed::give_or_take`].
    ///
    /// An estimate with an honest uncertainty does. Whoever uses it must not count the same error again.
    const COUNTS_TIMING: bool = false;

    /// What it computes with, such as `f32`.
    type Scalar;
    /// What it needs to know each time.
    type Input;
    /// What to do about it.
    type Output;
    /// Everything it remembers from one step to the next. Settings are not part of it.
    ///
    /// Those of this crate can be saved with the feature `serde`. They begin with the number of their format, and bytes from
    /// a version with another format are an error. They do not say which sizes and which kind of number they are for,
    /// such as the steps of a plan, or `f32`. So read them into the same type, and check that no bytes are left.
    type State;

    /// Handles one input.
    ///
    /// `None` if the input makes no sense, such as NaN. Then nothing is remembered, and it is up to you
    /// what the actuator does. If it goes on for long, switch the actuator off.
    fn step(&mut self, input: &Self::Input, time: Elapsed<Self::Scalar>) -> Option<Self::Output>;

    /// A copy of what it remembers, for a recording.
    fn state(&self) -> Self::State;

    /// Goes back to what it remembered earlier.
    fn restore(&mut self, state: Self::State);
}

/// A [`Controller`] that takes its time, in small portions.
///
/// Such as a solver that plans ahead. Something that must never be late runs next to it, either because it
/// can interrupt this, or because this lets it have a turn between two portions.
///
/// [`step`](Controller::step) does all portions at once.
///
/// # What an implementation has to promise
///
/// - Each call of [`advance`](Self::advance) does a limited amount of work, whatever the input is. So
///   you can measure how long one takes at most.
/// - After [`wrap_up`](Self::wrap_up), only a few more calls are needed, and they still give an answer that
///   can be used, although it may not be the best one.
pub trait Anytime: Controller {
    /// Begins to work on an input. It forgets another one that is not finished.
    ///
    /// `false` if the input or the time makes no sense. Nothing is remembered then.
    fn begin(&mut self, input: &Self::Input, time: Elapsed<Self::Scalar>) -> bool;

    /// Does a bit more. Ready with `None` if the input turns out to make no sense, or if nothing has
    /// [begun](Self::begin). Then nothing is remembered.
    fn advance(&mut self) -> Poll<Option<Self::Output>>;

    /// Stops looking for something better, because time is up. Go on with [`advance`](Self::advance)
    /// until it is ready.
    fn wrap_up(&mut self);

    /// Does all the rest at once.
    fn finish(&mut self) -> Option<Self::Output> {
        loop {
            // It ends, because every implementation limits its work.
            if let Poll::Ready(output) = self.advance() {
                return output;
            }
        }
    }
}

/// Tells what to do at any moment, and takes next to no time for that.
///
/// It is what a slow computation hands over to a fast loop: not one command, but a rule for the coming
/// moments. A [plan](crate::optimize::Plan) is one, and so is a
/// [state feedback](crate::feedback::StateFeedback). It never changes, so that both sides can have a copy.
pub trait Policy {
    /// What it computes with, such as `f32`.
    type Scalar;
    /// What it has to know.
    type State;
    /// What to do.
    type Command;

    /// What to do in this state, `age` seconds after the moment that the policy was made for.
    ///
    /// `None` if it is too old to say, or if the state makes no sense. This always takes about the same
    /// time.
    fn command(&self, state: &Self::State, age: Self::Scalar) -> Option<Self::Command>;
}

/// Does the same all the time, such as nothing.
///
/// As the last resort when everything else has expired, make sure that it is safe in every state. For
/// many machines, no force is not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Constant<T, X, C> {
    command: C,
    state: PhantomData<fn(&X) -> T>,
}

impl<T, X, C> Constant<T, X, C> {
    /// Always this command.
    pub const fn new(command: C) -> Self {
        Self {
            command,
            state: PhantomData,
        }
    }
}

impl<T, X, C: Clone> Policy for Constant<T, X, C> {
    type Scalar = T;
    type State = X;
    type Command = C;

    fn command(&self, _: &X, _: T) -> Option<C> {
        Some(self.command.clone())
    }
}
