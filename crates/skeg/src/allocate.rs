//! Share out what you want among actuators that have limits.
//!
//! A drone should push and turn by certain amounts. Each of its motors does a bit of both, and none can do more than its most, or
//! less than nothing. Which command for each motor comes closest? The same question comes up for thrusters, several brakes, flaps, or the legs
//! that carry a robot.
//!
//! ```
//! use skeg::allocate::Allocator;
//! use skeg::nalgebra::{Matrix2x3, Vector2, Vector3};
//!
//! // Three thrusters side by side. All push forward, and the outer ones also turn the boat, 0.5 m from its middle.
//! let effect = Matrix2x3::new(
//!     1.0_f32, 1.0, 1.0, // force
//!     -0.5, 0.0, 0.5, // torque
//! );
//! let (off, full) = (Vector3::zeros(), Vector3::repeat(10.0));
//! let thrusters = Allocator::new(effect, off, full);
//!
//! // Enough for both.
//! let shared = thrusters.share(&Vector2::new(12.0, 1.0)).ok_or("numbers that make no sense")?;
//! assert!((shared.reached - Vector2::new(12.0, 1.0)).norm() < 0.01);
//!
//! // Too much. Turning is more important, so there is less force, but all of the torque.
//! let careful = thrusters.with_weights(Vector2::new(1.0, 30.0));
//! let shared = careful.share(&Vector2::new(29.0, 4.0)).ok_or("numbers that make no sense")?;
//! assert!((shared.reached[1] - 4.0).abs() < 0.05 && (shared.reached[0] - 22.0).abs() < 0.1);
//! # Ok::<(), &str>(())
//! ```
//!
//! # Why not just cut off?
//!
//! The usual way is to invert the effect of the actuators, and to cut off each command at its limit. That changes everything at once: a drone that
//! climbs with full power and should turn then turns less, or about another axis. Here, a command at its limit is made up for by the others, and if
//! that is not enough, what is least important suffers first.
//!
//! # How it works
//!
//! It finds the commands `u` between `low` and `high` for which this is smallest:
//!
//! ```text
//! Σ (weight · (effect · u - demand))²  +  tiny · Σ (u - preferred)²
//! ```
//!
//! The second part decides if several commands do the same, such as with more actuators than demands. This is a least-squares problem with limits, and there is only one best answer.
//! It guesses which commands are at a limit, solves for the others, and corrects the guess, until nothing gets better. (That is known as an active-set method, and the
//! problem as control allocation, as in O. Härkegård's work on aircraft.)
//!
//! # What does not work
//!
//! - **Actuators whose effect is not in proportion to the command.** Choose something for the command that is, such as the thrust of a propeller and not its speed.
//! - **Actuators that do nearly the same.** A demand that only their difference can meet is met in part: 96 % of it if two of them differ by 1 %,
//!   and 56 % if by 0.1 %. The preference for commands in the middle counts as much as so small a difference. [`Shared::reached`] says what came of it.
//! - **Strict priorities.** A weight that is 10 times larger makes an error 100 times as expensive, but not infinitely so.
//! - **Many actuators.** Its work grows with about the cube of their number. It is made for up to about 12. For more, or for limits of several of them together, take [`Squares`](crate::optimize::squares::Squares).

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::float::FloatCore;

use crate::real::{Real, all_finite, real};

/// How much a deviation from the preferred command counts, compared to the least important demand. Small enough not to matter, and large enough for `f32`.
const TINY: f64 = 1e-3;

/// What each actuator should do, and what comes of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shared<T, const K: usize, const M: usize> {
    /// The commands. They are always within the limits.
    pub commands: SVector<T, M>,
    /// What they do together. It is the demand, unless that is too much. Tell it to whatever remembers its commands, such as a filter or an integrator.
    pub reached: SVector<T, K>,
    /// Whether these are the best ones. If not, it ran out of rounds. That is very rare, and the commands are still good.
    pub is_best: bool,
}

/// Shares out `K` demands among `M` actuators. See the [module docs](self).
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(alias = "mixer")]
#[doc(alias = "control allocation")]
pub struct Allocator<T, const K: usize, const M: usize> {
    effect: SMatrix<T, K, M>,
    low: SVector<T, M>,
    high: SVector<T, M>,
    weights: SVector<T, K>,
    preferred: SVector<T, M>,
}

impl<T: Real, const K: usize, const M: usize> Allocator<T, K, M> {
    /// `effect` has a column for each actuator: what a command of 1 does to each demand. `low` and `high` are the limits of the commands.
    ///
    /// All demands are equally important, and it prefers commands in the middle between the limits.
    ///
    /// # Panics
    ///
    /// If something is not finite, or if a lower limit is above the upper one.
    #[must_use]
    pub fn new(effect: SMatrix<T, K, M>, low: SVector<T, M>, high: SVector<T, M>) -> Self {
        assert!(all_finite(&effect), "effects must be finite");
        let half = real::<T>(0.5);
        Self {
            effect,
            low,
            high,
            weights: SVector::repeat(T::one()),
            preferred: SVector::zeros(),
        }
        .with_limits(low, high)
        .with_preferred(low * half + high * half)
    }

    /// Says how important each demand is. An error of 1 with a weight of 2 counts like one of 2 with a weight of 1. So if the demands have
    /// different units, divide the importance by how large each one usually is.
    ///
    /// # Panics
    ///
    /// If a weight is not finite and above 0.
    #[must_use]
    pub fn with_weights(mut self, weights: SVector<T, K>) -> Self {
        assert!(
            weights
                .iter()
                .all(|weight| FloatCore::is_finite(*weight) && *weight > T::zero()),
            "a weight must be finite and above 0"
        );
        self.weights = weights;
        self
    }

    /// Among commands that do the same, it takes those that are closest to these.
    ///
    /// # Panics
    ///
    /// If one is not finite.
    #[must_use]
    pub fn with_preferred(mut self, commands: SVector<T, M>) -> Self {
        assert!(all_finite(&commands), "commands must be finite");
        self.preferred = commands;
        self
    }

    /// Other limits, such as for an actuator that broke (both the same), or for what a slow one can reach until the next command.
    ///
    /// # Panics
    ///
    /// If one is not finite, or if a lower one is above the upper one.
    #[must_use]
    pub fn with_limits(mut self, low: SVector<T, M>, high: SVector<T, M>) -> Self {
        assert!(
            all_finite(&low) && all_finite(&high) && low.iter().zip(&high).all(|(l, h)| l <= h),
            "limits must be finite, and the lower one must not be above the upper one"
        );
        self.low = low;
        self.high = high;
        self
    }

    /// What a command of 1 does, one column for each actuator.
    #[must_use]
    pub const fn effect(&self) -> &SMatrix<T, K, M> {
        &self.effect
    }

    /// The commands that come closest to `demand`. `None` if that is not finite.
    #[must_use]
    pub fn share(&self, demand: &SVector<T, K>) -> Option<Shared<T, K, M>> {
        if !all_finite(demand) {
            return None;
        }
        let mut commands = self
            .preferred
            .zip_zip_map(&self.low, &self.high, |x, low, high| {
                FloatCore::max(FloatCore::min(x, high), low)
            });
        let weighted = SMatrix::<T, K, M>::from_fn(|i, j| self.effect[(i, j)] * self.weights[i]);
        let tiny = tiny(&weighted);
        // Which ones are at a limit and stay there.
        let mut held = [false; M];
        let mut is_best = false;
        // Usually, one round is enough, and one more for each command at a limit.
        for _ in 0..4 * M + 4 {
            let missing = (demand - self.effect * commands).component_mul(&self.weights);
            let away = (self.preferred - commands) * tiny;
            let step = solve(&weighted, &missing, &away, tiny, &held);
            // How far it can go until the first one meets a limit.
            let (mut far, mut first) = (T::one(), None);
            for j in (0..M).filter(|j| !held[*j]) {
                let limit = if step[j] > T::zero() {
                    self.high[j]
                } else {
                    self.low[j]
                };
                let room = limit - commands[j];
                if ComplexField::abs(step[j]) * far > ComplexField::abs(room) {
                    far = room / step[j];
                    first = Some((j, limit));
                }
            }
            commands += step * far;
            if let Some((j, limit)) = first {
                held[j] = true;
                commands[j] = limit;
                continue;
            }
            // The best with these at their limits. Would it get better if one of them moved away from there?
            let missing = (demand - self.effect * commands).component_mul(&self.weights);
            let away = (self.preferred - commands) * tiny;
            let pull = weighted.transpose() * missing + away * tiny;
            let mut most = self.rounding(&weighted, demand);
            let mut free = None;
            for j in (0..M).filter(|j| held[*j]) {
                // Upwards at the lower limit, and downwards at the upper one. One without any room never moves.
                let gain = if self.low[j] == self.high[j] {
                    T::zero()
                } else if commands[j] == self.low[j] {
                    pull[j]
                } else {
                    -pull[j]
                };
                if gain > most {
                    most = gain;
                    free = Some(j);
                }
            }
            let Some(j) = free else {
                is_best = true;
                break;
            };
            held[j] = false;
        }
        let commands = commands.zip_zip_map(&self.low, &self.high, |x, low, high| {
            FloatCore::max(FloatCore::min(x, high), low)
        });
        let reached = self.effect * commands;
        all_finite(&reached).then_some(Shared {
            commands,
            reached,
            is_best,
        })
    }

    /// Slopes below this are only rounding.
    fn rounding(&self, weighted: &SMatrix<T, K, M>, demand: &SVector<T, K>) -> T {
        let reach = self.effect.abs() * self.low.abs().sup(&self.high.abs());
        let size = (reach + demand.abs()).component_mul(&self.weights).amax();
        weighted.amax() * size * <T as FloatCore>::epsilon() * real(4.0)
    }
}

/// The weight of a deviation from the preferred command, compared to the least of what all commands together do to a demand.
fn tiny<T: Real, const K: usize, const M: usize>(weighted: &SMatrix<T, K, M>) -> T {
    let least = weighted
        .row_iter()
        .map(|row| row.norm())
        .filter(|size| *size > T::zero())
        .fold(<T as FloatCore>::max_value(), FloatCore::min);
    let is_some = least < <T as FloatCore>::max_value();
    (if is_some { least } else { T::one() }) * real(TINY)
}

/// The step for which `|effect * step - missing|² + |tiny * step - away|²` is smallest, without those that are `held`.
///
/// (Householder reflections turn the effect into a triangle, one column after the other. That needs no squares of the effect, which would cost half of the digits.)
pub(crate) fn solve<T: Real, const K: usize, const M: usize>(
    effect: &SMatrix<T, K, M>,
    missing: &SVector<T, K>,
    away: &SVector<T, M>,
    tiny: T,
    held: &[bool; M],
) -> SVector<T, M> {
    let (mut effect, mut away) = (*effect, *away);
    for j in 0..M {
        if held[j] {
            effect.column_mut(j).fill(T::zero());
            away[j] = T::zero();
        }
    }
    let (mut above, mut rest) = (SMatrix::from_diagonal_element(tiny), *missing);
    triangle(&mut effect, &mut rest, &mut above, &mut away);
    solve_triangle(&above, &mut away, 0);
    away
}

/// Turns the squares `|effect * x - demand|² + |above * x - right|²` into `|above * x - right|²`, for a triangle `above`. (What is left in the demand does
/// not depend on `x`.) Everything stays where it is, because copies of matrices take time.
pub(crate) fn triangle<T: Real, const K: usize, const M: usize>(
    effect: &mut SMatrix<T, K, M>,
    demand: &mut SVector<T, K>,
    above: &mut SMatrix<T, M, M>,
    right: &mut SVector<T, M>,
) {
    for j in 0..M {
        let (before, after) = effect.as_mut_slice().split_at_mut((j + 1) * K);
        let mirror = &before[j * K..];
        let square = dot(mirror, mirror);
        if square <= T::zero() {
            continue;
        }
        // The new diagonal has the other sign, so that nothing cancels.
        let size = -ComplexField::sqrt(above[(j, j)] * above[(j, j)] + square);
        let first = above[(j, j)] - size;
        let scale = T::one() / (size * first);
        above[(j, j)] = size;
        for (k, other) in after.chunks_exact_mut(K).enumerate() {
            let k = j + 1 + k;
            let along = (first * above[(j, k)] + dot(mirror, other)) * scale;
            above[(j, k)] += first * along;
            add(other, along, mirror);
        }
        let demand = demand.as_mut_slice();
        let along = (first * right[j] + dot(mirror, demand)) * scale;
        right[j] += first * along;
        add(demand, along, mirror);
    }
}

/// Turns `right` into the `x` with `above * x = right`, but only its numbers from `first` on.
pub(crate) fn solve_triangle<T: Real, const M: usize>(
    above: &SMatrix<T, M, M>,
    right: &mut SVector<T, M>,
    first: usize,
) {
    for j in (first..M).rev() {
        let now = right[j] / above[(j, j)];
        right[j] = now;
        add(
            &mut right.as_mut_slice()[first..j],
            -now,
            &above.as_slice()[j * M + first..j * M + j],
        );
    }
}

/// The sum of all `a * b`. Four at a time, because compilers for small chips do not do that by themselves.
pub(crate) fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let sum = a.iter().zip(b).fold(T::zero(), |sum, (a, b)| {
        sum + a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    });
    a_rest
        .iter()
        .zip(b_rest)
        .fold(sum, |sum, (a, b)| sum + *a * *b)
}

/// Adds `part * b` to `a`, also four at a time.
pub(crate) fn add<T: Real>(a: &mut [T], part: T, b: &[T]) {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks_mut::<4>(), b.as_chunks::<4>());
    for (a, b) in a.iter_mut().zip(b) {
        a[0] += part * b[0];
        a[1] += part * b[1];
        a[2] += part * b[2];
        a[3] += part * b[3];
    }
    for (a, b) in a_rest.iter_mut().zip(b_rest) {
        *a += part * *b;
    }
}
