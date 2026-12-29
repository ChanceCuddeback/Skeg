//! Lets any controller do what it wants, as long as that is safe.
//!
//! A pilot, a learned policy or an LQR may want something that ends in a wall. A [`SafetyFilter`] sits behind it. If the command is
//! fine, it goes through unchanged. If not, the filter takes the closest one that is.
//!
//! You say two things, as [`Barriers`]: where the system is after a step, and how much *room* is left to each limit. That is a
//! number that is 0 at the limit, and negative beyond it. (Textbooks call it a control barrier function, `h`.) The room may
//! shrink, but only by a certain share of what is left in each step:
//!
//! ```text
//! closest to what you want    min |weights · (u - wanted)|²
//! enough room after the step  room(next(x, u)) ≥ (1 - share) · room(x)
//! what the actuators can do   low ≤ u ≤ high
//! ```
//!
//! So if there is room now, there is room after the step, and after the next one, and forever.
//!
//! ```
//! use skeg::{nalgebra::{Vector1, Vector2}, optimize::{Number, sets::Range}, real::Real};
//! use skeg::safety::{Barriers, SafetyFilter, Verdict, braking};
//!
//! /// A cart, with its place and its speed. There is a wall at 1 m.
//! struct Cart;
//!
//! impl<S: Real> Barriers<S, 2, 1, 1> for Cart {
//!     fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
//!         let c = T::constant;
//!         Vector2::new(x[0] + x[1] * c(0.01) + u[0] * c(0.000_05), x[1] + u[0] * c(0.01))
//!     }
//!     fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
//!         // It has to be able to stop in time. Its brakes can do 2 m/s².
//!         Vector1::new(braking(T::one() - x[0], -x[1], T::constant(2.0)))
//!     }
//! }
//!
//! let filter = SafetyFilter::new(Cart, Range::within(2.0_f32));
//! let mut state = Vector2::zeros();
//! for _ in 0..1000 {
//!     // Somebody presses the pedal all the time.
//!     let safe = filter.check(&state, &Vector1::new(2.0)).ok_or("numbers that make no sense")?;
//!     assert_ne!(safe.verdict, Verdict::Impossible);
//!     state = Barriers::<f32, 2, 1, 1>::next(&Cart, &state, &safe.input);
//!     assert!(state[0] < 1.0001);
//! }
//! assert!(state[0] > 0.99);
//! # Ok::<(), &str>(())
//! ```
//!
//! # The room has to be one that you can keep
//!
//! This is the hard part, and the filter cannot do it for you. `1 m - x` is not enough for a cart: at 3 m/s and 1 cm before the
//! wall, there is room, but no brake can help. The room has to say how far it is to the point where it is too late.
//!
//! - For something that you push, that is what [`braking`] works out.
//! - If the input changes the room at once, the distance itself is fine, such as for a robot that you give a speed.
//! - To find out whether a room is one that you can keep, try many states with some room on a computer. If
//!   [`check`](SafetyFilter::check) says [`Impossible`](Verdict::Impossible) for one, it is not.
//!
//! # Getting somewhere as well
//!
//! A row can also be a wish. With a [price](SafetyFilter::with_price), the filter only gives in to it as much as it is worth. If `V` is
//! what is left to do, such as the cost-to-go of an LQR, then the room `-V` with a price makes the filter drive it down, but
//! never through a wall. (A control Lyapunov function. With barriers, textbooks call this a CLF-CBF-QP, by Ames, Xu, Grizzle and
//! Tabuada, 2017.)
//!
//! # What it cannot do
//!
//! - **It believes your model.** If gusts or a wrong mass can cost some room in a step, say how much with
//!   [`with_margin`](SafetyFilter::with_margin).
//! - **It counts with the step of your model.** If a command lasts longer, because a step came late, more room is gone than it counted
//!   with. A cart whose commands lasted twice as long got 1 mm beyond its wall, and 17 mm with ten times. A margin covers that as well.
//! - **It only looks one step ahead.** It gets you past a wall, but not out of a dead end. Several limits that can each be kept may be
//!   impossible together, such as two walls that are too close. For a plan, see [`optimize`](crate::optimize), and for one that
//!   also works in gusts, [`optimize::tube`](crate::optimize::tube).
//! - **It only knows the moments between two steps.** In between, the system can get a bit beyond a limit: about as far as it accelerates in
//!   half a step.

use nalgebra::{SMatrix, SVector};
use num_traits::float::FloatCore;

use crate::{
    Controller, Elapsed,
    allocate::solve,
    optimize::{Number, jacobian, sets::Range, varying},
    real::{Real, all_finite, real},
};

/// How much more a limit counts than the wanted command. In a round, it is missed by about a part in 10 000 of the change, and the next
/// one makes up for that. With more, `f32` would run out of digits.
const HARD: f64 = 1e2;

/// What a system does in a step, and how much room it has to its limits.
///
/// `N` is the size of the state, `M` the number of inputs, and `C` the number of limits.
pub trait Barriers<S: Real, const N: usize, const M: usize, const C: usize> {
    /// Where the system is after one step with this input. [`rk4`](crate::sim::rk4) helps if you know how fast it changes.
    ///
    /// A [`SafetyFilter`] only asks for slopes along the input, so the state is a plain number here in disguise. If that saves a lot, work with its
    /// [`value`](Number::value).
    fn next<T: Number<S>>(&self, state: &SVector<T, N>, input: &SVector<T, M>) -> SVector<T, N>;

    /// How much room is left to each limit: 0 right at it, and negative beyond it. It has to be smooth.
    ///
    /// It must be possible to [keep](self#the-room-has-to-be-one-that-you-can-keep).
    fn room<T: Number<S>>(&self, state: &SVector<T, N>) -> SVector<T, C>;
}

/// The room that is left if something has to stop before a limit.
///
/// `distance` is how far away the limit is, `rate` how fast that grows (so it is negative on the way there), and `brake` how fast it can
/// slow down, for sure and in every state. It is the distance that would be left after full braking.
///
/// If it moves away from the limit, only the distance counts.
#[must_use]
pub fn braking<S: Real, T: Number<S>>(distance: T, rate: T, brake: T) -> T {
    // Both sides meet at a rate of 0, and so do their slopes.
    if rate.value() < S::zero() {
        distance - rate.squared() / (brake + brake)
    } else {
        distance
    }
}

/// What a [`SafetyFilter`] says about a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum Verdict {
    /// It is fine as it is.
    Fine,
    /// Another one is safe, or closer to a [wish](SafetyFilter::with_price).
    Changed,
    /// Nothing that the actuators can do keeps all limits. This is the best that there is. Somebody should know.
    Impossible,
}

/// The answer of a [`SafetyFilter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Checked<S, const M: usize, const C: usize> {
    /// What to do. The actuators can always do it.
    pub input: SVector<S, M>,
    /// How much room there will be after this step.
    pub room: SVector<S, C>,
    /// What had to be done about the wanted command.
    pub verdict: Verdict,
}

/// Finds the closest command that is safe. See the [module docs](self) for an example and for how it works.
///
/// It remembers nothing, so every step stands for itself. If you want it around a controller, there is [`Guarded`].
///
/// # Time and memory
///
/// If the command is fine, a step costs one [`next`](Barriers::next) and two [`room`](Barriers::room). If not, up to 6 rounds of about
/// three times that come on top: the model with slopes for each input, a small problem with `M` unknowns, and a look at what comes of it.
///
/// On a Cortex-M4F at 168 MHz, a drone with drag, 6 states, 3 inputs and 4 obstacles takes 0.14 ms if nothing is in the way, and 0.27 ms at
/// most.
#[derive(Clone, Copy, Debug)]
#[doc(alias = "control barrier function")]
#[doc(alias = "CBF")]
#[doc(alias = "CLF")]
pub struct SafetyFilter<B, S, const M: usize, const C: usize> {
    barriers: B,
    low: SVector<S, M>,
    high: SVector<S, M>,
    weights: SVector<S, M>,
    /// The share of its room that may go in a step.
    shares: SVector<S, C>,
    margins: SVector<S, C>,
    /// Infinite if it is a must.
    prices: SVector<S, C>,
    tolerance: S,
    rounds: u32,
}

impl<B, S: Real, const M: usize, const C: usize> SafetyFilter<B, S, M, C> {
    /// `allowed` is what the actuators can do.
    ///
    /// All limits are a must, and at most a tenth of the room may go in a step. To change an input over its whole range costs the
    /// same for each.
    ///
    /// # Panics
    ///
    /// If a limit of an input is not finite.
    #[must_use]
    pub fn new(barriers: B, allowed: Range<S, M>) -> Self {
        let low = SVector::from_fn(|j, _| allowed.ends(j).0);
        let high = SVector::from_fn(|j, _| allowed.ends(j).1);
        assert!(
            all_finite(&low) && all_finite(&high),
            "limits of inputs must be finite"
        );
        Self {
            barriers,
            low,
            high,
            weights: low.zip_map(&high, |low, high| {
                if high > low {
                    real::<S>(2.0) / (high - low)
                } else {
                    S::one()
                }
            }),
            shares: SVector::repeat(real(0.1)),
            margins: SVector::zeros(),
            prices: SVector::repeat(<S as FloatCore>::infinity()),
            tolerance: real(1e-4),
            rounds: 5,
        }
    }

    /// How much it matters to change each input. Twice the weight for one makes it change the others first.
    ///
    /// # Panics
    ///
    /// If a weight is not finite and above 0.
    #[must_use]
    pub fn with_weights(mut self, weights: SVector<S, M>) -> Self {
        assert!(
            weights.iter().all(|weight| is_above_zero(*weight)),
            "a weight must be finite and above 0"
        );
        self.weights = weights;
        self
    }

    /// How large a share of its room may go in one step, from almost 0 to 1, for each limit.
    ///
    /// With 1, it does nothing until the very last moment, and then all it can. With less, it starts earlier and is gentler, which also
    /// helps if the model is not quite right. If the step takes `dt` seconds, a share of `α dt` is the `α` of textbooks.
    ///
    /// # Panics
    ///
    /// If one is not above 0 and at most 1.
    #[must_use]
    pub fn with_shares(mut self, shares: SVector<S, C>) -> Self {
        assert!(
            shares
                .iter()
                .all(|share| *share > S::zero() && *share <= S::one()),
            "a share must be above 0 and at most 1"
        );
        self.shares = shares;
        self
    }

    /// How much room everything that the model does not know can cost in a step, for each limit. (Robust or input-to-state safe barriers.)
    ///
    /// # Panics
    ///
    /// If one is negative or not finite.
    #[must_use]
    pub fn with_margin(mut self, margins: SVector<S, C>) -> Self {
        assert!(
            margins
                .iter()
                .all(|margin| FloatCore::is_finite(*margin) && *margin >= S::zero()),
            "a margin must be finite and not negative"
        );
        self.margins = margins;
        self
    }

    /// Makes a limit a wish. The filter weighs how much an input would have to change to grant it against how much it does change: with a
    /// price of 1, it goes half of the way, and with 3, nine tenths.
    ///
    /// # Panics
    ///
    /// If there is no such limit, or if the price is not finite and above 0.
    #[must_use]
    pub fn with_price(mut self, limit: usize, price: S) -> Self {
        assert!(is_above_zero(price), "a price must be finite and above 0");
        self.prices[limit] = price;
        self
    }

    /// How much room may be missing before it says that something is [`Impossible`](Verdict::Impossible). 0.0001 at first.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// How often it may work out the slopes again. 5 at first, but it stops as soon as nothing changes. If the room hardly bends with the
    /// input, 2 are enough.
    ///
    /// # Panics
    ///
    /// If it is 0.
    #[must_use]
    pub const fn with_rounds(mut self, rounds: u32) -> Self {
        assert!(rounds > 0, "it needs at least one round");
        self.rounds = rounds;
        self
    }

    /// The model and the limits.
    pub const fn barriers(&self) -> &B {
        &self.barriers
    }

    /// The same, to change something such as the place of an obstacle.
    pub const fn barriers_mut(&mut self) -> &mut B {
        &mut self.barriers
    }

    /// The command that is closest to `wanted` and safe in this state. `None` if a number is not finite, also one from your model.
    #[must_use]
    pub fn check<const N: usize>(
        &self,
        state: &SVector<S, N>,
        wanted: &SVector<S, M>,
    ) -> Option<Checked<S, M, C>>
    where
        B: Barriers<S, N, M, C>,
    {
        if !(all_finite(state) && all_finite(wanted)) {
            return None;
        }
        let room = self.barriers.room::<S>(state);
        // Without the room that there is now, nobody knows how much of it may go.
        if !all_finite(&room) {
            return None;
        }
        let needed = room - room.component_mul(&self.shares) + self.margins;
        let clamped = self.clamped(wanted);
        let room = self.room_after(state, &clamped)?;
        if clamped == *wanted
            && room
                .iter()
                .zip(&needed)
                .all(|(room, needed)| room >= needed)
        {
            return Some(Checked {
                input: clamped,
                room,
                verdict: Verdict::Fine,
            });
        }

        // By how much the price was too low for each limit. Asking for that much more makes up for it. (An augmented Lagrangian.)
        let mut extra = SVector::<S, C>::zeros();
        let mut input = clamped;
        let mut best = (self.missing(&room, &needed), input, room);
        for _ in 0..self.rounds {
            let (new, room, short) = self.improved(state, wanted, &input, &(needed + extra))?;
            for i in (0..C).filter(|i| self.is_must(*i)) {
                extra[i] = FloatCore::max(short[i], S::zero());
            }
            let missing = self.missing(&room, &needed);
            let moved = (new - input).component_mul(&self.weights).amax();
            input = new;
            // Later rounds know the slopes better, so they win if both are fine.
            if missing <= FloatCore::max(best.0, self.tolerance) {
                best = (missing, input, room);
            }
            if missing <= self.tolerance && moved < real(1e-4) {
                break;
            }
        }
        if best.0 > self.tolerance {
            // The limits contradict each other, or the actuators are too weak. To ask for more than necessary makes a compromise worse.
            let (input, room, _) = self.improved(state, wanted, &input, &needed)?;
            best = (self.missing(&room, &needed), input, room);
        }
        let (missing, input, room) = best;
        Some(Checked {
            input,
            room,
            verdict: if missing > self.tolerance {
                Verdict::Impossible
            } else {
                Verdict::Changed
            },
        })
    }

    fn room_after<const N: usize>(
        &self,
        state: &SVector<S, N>,
        input: &SVector<S, M>,
    ) -> Option<SVector<S, C>>
    where
        B: Barriers<S, N, M, C>,
    {
        let room = self
            .barriers
            .room::<S>(&self.barriers.next::<S>(state, input));
        all_finite(&room).then_some(room)
    }

    /// The closest command to `wanted` if everything were as straight as it is around `input`, and the room after it. Also how much of what
    /// is `needed` would then still be missing.
    fn improved<const N: usize>(
        &self,
        state: &SVector<S, N>,
        wanted: &SVector<S, M>,
        input: &SVector<S, M>,
        needed: &SVector<S, C>,
    ) -> Option<(SVector<S, M>, SVector<S, C>, SVector<S, C>)>
    where
        B: Barriers<S, N, M, C>,
    {
        let next = self.barriers.next(&state.map(Into::into), &varying(input));
        let room = self.barriers.room(&next);
        let slopes: SMatrix<S, C, M> = jacobian(&room);
        if !all_finite(&slopes) {
            return None;
        }
        let lack = needed - room.map(|room| room.value) + slopes * (input - wanted);
        let new = self.clamped(&(wanted + self.closest(wanted, &slopes, &lack)));
        let short = lack - slopes * (new - wanted);
        self.room_after(state, &new).map(|room| (new, room, short))
    }

    fn is_must(&self, limit: usize) -> bool {
        !FloatCore::is_finite(self.prices[limit])
    }

    fn clamped(&self, input: &SVector<S, M>) -> SVector<S, M> {
        input.zip_zip_map(&self.low, &self.high, |x, low, high| {
            FloatCore::max(FloatCore::min(x, high), low)
        })
    }

    /// The most that is missing for a limit that is a must.
    fn missing(&self, room: &SVector<S, C>, needed: &SVector<S, C>) -> S {
        (0..C)
            .filter(|i| self.is_must(*i))
            .fold(S::zero(), |most, i| {
                FloatCore::max(most, needed[i] - room[i])
            })
    }

    /// The smallest step away from `wanted` for which `slopes * step >= lack`, or the best compromise.
    fn closest(
        &self,
        wanted: &SVector<S, M>,
        slopes: &SMatrix<S, C, M>,
        lack: &SVector<S, C>,
    ) -> SVector<S, M> {
        // In units in which all inputs count the same, and each limit is as far away as the input would have to change for it.
        let mut rows = SMatrix::<S, C, M>::from_fn(|i, j| slopes[(i, j)] / self.weights[j]);
        let mut far = SVector::<S, C>::zeros();
        let mut prices = SVector::<S, C>::zeros();
        for i in 0..C {
            let size = rows.row(i).norm();
            // Nothing that an input does matters here.
            if size <= <S as FloatCore>::min_positive_value() {
                rows.row_mut(i).fill(S::zero());
                continue;
            }
            rows.row_mut(i).unscale_mut(size);
            far[i] = lack[i] / size;
            prices[i] = FloatCore::min(self.prices[i], real(HARD));
        }
        let low = (self.low - wanted).component_mul(&self.weights);
        let high = (self.high - wanted).component_mul(&self.weights);
        // Beyond everything that the inputs can do, a limit is hopeless. If it were further away still, it would only drown the others.
        let reach = low.abs().sup(&high.abs()).norm() * real(2.0);
        far.apply(|far| *far = FloatCore::min(*far, reach));
        shortest(&rows, &far, &prices, &low, &high).component_div(&self.weights)
    }
}

fn is_above_zero<S: Real>(x: S) -> bool {
    FloatCore::is_finite(x) && x > S::zero()
}

/// The `x` between `low` and `high` for which this is smallest, where only what is above 0 counts in the first part:
///
/// ```text
/// Σ (price · (far - row · x))²  +  |x|²
/// ```
///
/// It guesses which rows count and which numbers are at a limit, solves for the others, and goes there, but not further than it gets
/// better. That takes a few turns. (An active-set method, as in [`allocate`](crate::allocate).)
fn shortest<S: Real, const M: usize, const C: usize>(
    rows: &SMatrix<S, C, M>,
    far: &SVector<S, C>,
    prices: &SVector<S, C>,
    low: &SVector<S, M>,
    high: &SVector<S, M>,
) -> SVector<S, M> {
    let mut x = low.zip_map(high, |low, high| {
        FloatCore::max(FloatCore::min(S::zero(), high), low)
    });
    let mut held = [false; M];
    let size = FloatCore::max(low.amax(), high.amax());
    let tiny = size * <S as FloatCore>::epsilon() * real(4.0);
    for _ in 0..4 * (M + C) + 4 {
        let left = far - rows * x;
        let counts = left.map(|left| left > S::zero());
        let weighted = SMatrix::<S, C, M>::from_fn(|i, j| {
            if counts[i] {
                rows[(i, j)] * prices[i]
            } else {
                S::zero()
            }
        });
        let missing = SVector::<S, C>::from_fn(|i, _| {
            if counts[i] {
                left[i] * prices[i]
            } else {
                S::zero()
            }
        });
        let step = solve(&weighted, &missing, &-x, S::one(), &held);

        // How far it can go until the first number meets a limit.
        let (mut most, mut first) = (S::one(), None);
        for j in (0..M).filter(|j| !held[*j]) {
            let limit = if step[j] > S::zero() { high[j] } else { low[j] };
            let room = limit - x[j];
            if FloatCore::abs(step[j]) * most > FloatCore::abs(room) {
                most = room / step[j];
                first = Some((j, limit));
            }
        }
        let (part, is_whole) = best_part(&x, &step, &left, &(rows * step), prices, (most, tiny));
        x += step * part;
        if is_whole && let Some((j, limit)) = first {
            held[j] = true;
            x[j] = limit;
            continue;
        }
        let left = far - rows * x;
        let is_same = left.map(|left| left > S::zero()) == counts;
        if !(is_same && is_whole) && step.amax() * part > tiny {
            continue;
        }

        // The best with these at their limits. Would it get better if one of them moved away from there?
        let push = SVector::<S, C>::from_fn(|i, _| {
            FloatCore::max(left[i], S::zero()) * prices[i] * prices[i]
        });
        let pull = rows.transpose() * push - x;
        let (mut most, mut free) = (tiny * real(HARD * HARD), None);
        for j in (0..M).filter(|j| held[*j] && low[*j] < high[*j]) {
            let gain = if x[j] <= low[j] { pull[j] } else { -pull[j] };
            if gain > most {
                (most, free) = (gain, Some(j));
            }
        }
        let Some(j) = free else { break };
        held[j] = false;
    }
    x
}

/// How much of a step to do, at most `most`, so that the sum in [`shortest`] is smallest. Also whether that is all of it.
///
/// Its slope along the step is a line with a bend wherever a row starts or stops to count.
fn best_part<S: Real, const M: usize, const C: usize>(
    x: &SVector<S, M>,
    step: &SVector<S, M>,
    left: &SVector<S, C>,
    gone: &SVector<S, C>,
    prices: &SVector<S, C>,
    (most, tiny): (S, S),
) -> (S, bool) {
    let (start, bend) = (x.dot(step), step.norm_squared());
    let slope = |part: S| {
        (0..C).fold(start + bend * part, |sum, i| {
            let left = FloatCore::max(left[i] - gone[i] * part, S::zero());
            sum - left * gone[i] * prices[i] * prices[i]
        })
    };
    let end = slope(most);
    // At the very end of a step that is right, the slope is 0 up to rounding.
    let noise = (0..C).fold(bend * real(1e-3), |sum, i| {
        sum + FloatCore::abs(gone[i]) * prices[i] * prices[i] * tiny
    });
    if end <= noise {
        return (most, true);
    }
    // Between the last bend where it still falls and the first where it rises, it is straight.
    let (mut falls, mut rises) = ((S::zero(), slope(S::zero())), (most, end));
    for i in 0..C {
        let part = left[i] / gone[i];
        if part > falls.0 && part < rises.0 {
            let slope = slope(part);
            if slope <= S::zero() {
                falls = (part, slope);
            } else {
                rises = (part, slope);
            }
        }
    }
    let part = falls.0 + (rises.0 - falls.0) * (-falls.1 / (rises.1 - falls.1));
    (FloatCore::max(part, S::zero()), false)
}

/// A controller with a [`SafetyFilter`] behind it.
///
/// It says nothing if the controller says nothing. If the state still makes sense then, you can give the
/// [filter](Self::filter) another command, such as to do nothing.
#[derive(Clone, Copy, Debug)]
pub struct Guarded<K, B, S, const M: usize, const C: usize> {
    controller: K,
    filter: SafetyFilter<B, S, M, C>,
}

impl<K, B, S, const M: usize, const C: usize> Guarded<K, B, S, M, C> {
    /// Everything that `controller` wants goes through the `filter`.
    pub const fn new(controller: K, filter: SafetyFilter<B, S, M, C>) -> Self {
        Self { controller, filter }
    }

    /// The controller in front.
    pub const fn controller(&self) -> &K {
        &self.controller
    }

    /// The same, to change something.
    pub const fn controller_mut(&mut self) -> &mut K {
        &mut self.controller
    }

    /// The filter.
    pub const fn filter(&self) -> &SafetyFilter<B, S, M, C> {
        &self.filter
    }

    /// The same, to change something.
    pub const fn filter_mut(&mut self) -> &mut SafetyFilter<B, S, M, C> {
        &mut self.filter
    }
}

/// The filter remembers nothing, so the state is that of the controller.
impl<K, B, S, const N: usize, const M: usize, const C: usize> Controller for Guarded<K, B, S, M, C>
where
    S: Real,
    K: Controller<Scalar = S, Input = SVector<S, N>, Output = SVector<S, M>>,
    B: Barriers<S, N, M, C>,
{
    type Scalar = S;
    type Input = SVector<S, N>;
    type Output = Checked<S, M, C>;
    type State = K::State;

    fn step(&mut self, state: &SVector<S, N>, time: Elapsed<S>) -> Option<Checked<S, M, C>> {
        let wanted = self.controller.step(state, time)?;
        self.filter.check(state, &wanted)
    }

    fn state(&self) -> K::State {
        self.controller.state()
    }

    fn restore(&mut self, state: K::State) {
        self.controller.restore(state);
    }
}
