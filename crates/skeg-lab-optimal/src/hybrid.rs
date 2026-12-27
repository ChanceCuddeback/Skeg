//! Systems that move smoothly between impacts, and their linearization across one.
//!
//! A foot that strikes the ground stops within an instant. A [`Hybrid`] system describes that with
//! *modes*, in each of which the state changes smoothly, *guards*, which are positive inside a mode
//! and fall to 0 when it ends, and *resets*, which say what the state is just after.
//!
//! * [`simulate`] runs such a system and finds the time of each event.
//! * [`saltation`] is the linearization across an event. The derivative of the reset is not enough: a
//!   small change of the state also changes *when* the event happens, and until then the state
//!   moves at the speed of the old mode instead of the new one.
//! * [`return_map`] follows the state until it comes back to a section (the Poincaré map), with
//!   exact derivatives. [`find_cycle`] looks for a state that comes back to itself (a limit cycle), and
//!   [`Cycle::multipliers`] say whether its neighbors come closer (Floquet multipliers below 1).
//! * [`periodic_lqr`] and [`lqr_through_jumps`] are the linear–quadratic regulator for linear systems
//!   with jumps (the hybrid or jump Riccati equation).
//!
//! # What it cannot do
//!
//! * The order of the modes near a cycle has to stay the same. Two impacts at once have no
//!   linearization.
//! * An event is found when its guard is not positive at the end of a step. A guard that dips below 0 and
//!   comes back within [`Precision::max_step`] is missed.
//! * Endless events in a finite time, such as those of a ball that comes to rest, end a simulation with
//!   [`Ending::TooManyEvents`].

use core::ops::{Add, Mul};

use skeg::{
    nalgebra::{SMatrix, SVector},
    optimize::{Number, Slope},
    real::Real,
};
use skeg_lab_core::{C64, Mat, linalg};

use crate::{
    System, Trajectory,
    systems::{jacobian, varying},
};

/// A way out of a mode: when the guard with the same number falls to 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    /// The mode that ends.
    pub from: usize,
    /// The mode that begins.
    pub to: usize,
    /// Whether the guard is a wall, which the state must not pass. Then there is also an event if the guard is
    /// not positive to begin with and is falling, as for a wheel that starts at rest on two legs.
    pub wall: bool,
}

impl Edge {
    /// An impact, or another limit that the state must not pass.
    pub const fn wall(from: usize, to: usize) -> Self {
        Self {
            from,
            to,
            wall: true,
        }
    }

    /// A place that the state only passes through, such as a section or the highest point of a flight.
    pub const fn mark(from: usize, to: usize) -> Self {
        Self {
            from,
            to,
            wall: false,
        }
    }
}

/// A system with modes, guards and resets, with `N` states and `M` inputs.
///
/// Modes and edges are numbered from 0. All functions are generic, so that derivatives are exact.
pub trait Hybrid<const N: usize, const M: usize> {
    /// How fast the state changes in this mode.
    fn rates<S: Real, T: Number<S>>(
        &self,
        mode: usize,
        x: &SVector<T, N>,
        u: &SVector<T, M>,
    ) -> SVector<T, N>;

    /// All ways out of all modes.
    fn edges(&self) -> &[Edge];

    /// Positive inside the mode that the edge leaves, and 0 when it is time to leave.
    fn guard<S: Real, T: Number<S>>(&self, edge: usize, x: &SVector<T, N>, u: &SVector<T, M>) -> T;

    /// The state just after the event, from that just before.
    fn reset<S: Real, T: Number<S>>(
        &self,
        edge: usize,
        x: &SVector<T, N>,
        u: &SVector<T, M>,
    ) -> SVector<T, N>;
}

impl<const N: usize, const M: usize, H: Hybrid<N, M>> Hybrid<N, M> for &H {
    fn rates<S: Real, T: Number<S>>(
        &self,
        mode: usize,
        x: &SVector<T, N>,
        u: &SVector<T, M>,
    ) -> SVector<T, N> {
        (**self).rates(mode, x, u)
    }

    fn edges(&self) -> &[Edge] {
        (**self).edges()
    }

    fn guard<S: Real, T: Number<S>>(&self, edge: usize, x: &SVector<T, N>, u: &SVector<T, M>) -> T {
        (**self).guard(edge, x, u)
    }

    fn reset<S: Real, T: Number<S>>(
        &self,
        edge: usize,
        x: &SVector<T, N>,
        u: &SVector<T, M>,
    ) -> SVector<T, N> {
        (**self).reset(edge, x, u)
    }
}

/// One mode of a [`Hybrid`] system, without its guards, as a [`System`].
#[derive(Clone, Copy, Debug)]
pub struct InMode<'a, H> {
    /// The whole system.
    pub system: &'a H,
    /// The mode it stays in.
    pub mode: usize,
}

impl<const N: usize, const M: usize, H: Hybrid<N, M>> System<N, M> for InMode<'_, H> {
    fn rates<S: Real, T: Number<S>>(&self, x: &SVector<T, N>, u: &SVector<T, M>) -> SVector<T, N> {
        self.system.rates(self.mode, x, u)
    }
}

/// A smooth system with a plane that its cycle passes through (a surface of section).
///
/// There is one mode and one edge. The edge counts when `normal · x` falls from above `offset` to it, and
/// changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Section<P, const N: usize> {
    /// The smooth system.
    pub system: P,
    /// Points to the side that the state comes from.
    pub normal: SVector<f64, N>,
    /// Where the plane is along `normal`.
    pub offset: f64,
}

impl<const N: usize, const M: usize, P: System<N, M>> Hybrid<N, M> for Section<P, N> {
    fn rates<S: Real, T: Number<S>>(
        &self,
        _mode: usize,
        x: &SVector<T, N>,
        u: &SVector<T, M>,
    ) -> SVector<T, N> {
        self.system.rates(x, u)
    }

    fn edges(&self) -> &[Edge] {
        const { &[Edge::mark(0, 0)] }
    }

    fn guard<S: Real, T: Number<S>>(
        &self,
        _edge: usize,
        x: &SVector<T, N>,
        _u: &SVector<T, M>,
    ) -> T {
        let along = x
            .iter()
            .zip(&self.normal)
            .fold(T::zero(), |sum, (&x, &n)| sum + x * T::constant(n));
        along - T::constant(self.offset)
    }

    fn reset<S: Real, T: Number<S>>(
        &self,
        _edge: usize,
        x: &SVector<T, N>,
        _u: &SVector<T, M>,
    ) -> SVector<T, N> {
        *x
    }
}

/// How precisely to simulate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Precision {
    /// Error allowed in each step, relative to `1 + |x|`.
    pub tolerance: f64,
    /// The longest step in seconds. An event has to last longer than this to be seen, and the paths between
    /// two steps are cubics.
    pub max_step: f64,
    /// Error allowed in the time of an event in seconds, given the path that was computed.
    pub event: f64,
    /// Stop after this many events.
    pub max_events: usize,
}

impl Default for Precision {
    /// Errors of `1e-11` per step, steps of at most 10 ms, events to `1e-13` s, 1000 events.
    fn default() -> Self {
        Self {
            tolerance: 1e-11,
            max_step: 0.01,
            event: 1e-13,
            max_events: 1000,
        }
    }
}

/// Where and when the input is asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment<'a, const N: usize> {
    /// The mode it is in.
    pub mode: usize,
    /// Seconds since the start.
    pub time: f64,
    /// Seconds since the last event, or since the start.
    pub since: f64,
    /// The state.
    pub state: &'a SVector<f64, N>,
}

/// An event during a simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event<const N: usize> {
    /// Seconds since the start.
    pub time: f64,
    /// Which edge.
    pub edge: usize,
    /// The state just before.
    pub before: SVector<f64, N>,
    /// The state just after.
    pub after: SVector<f64, N>,
}

/// The path between two events.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece<const N: usize, const M: usize> {
    /// The mode it is in.
    pub mode: usize,
    /// States and inputs. Times count from the start of the simulation.
    pub path: Trajectory<N, M>,
    /// The edge at its end, unless the simulation ended first.
    pub edge: Option<usize>,
}

/// Why a simulation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ending {
    /// The time was over.
    Time,
    /// There were [`Precision::max_events`] events, which hints at infinitely many in a finite time (Zeno).
    TooManyEvents,
    /// The state grew without limit or became NaN.
    Diverged,
}

/// A simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct Run<const N: usize, const M: usize> {
    /// The paths between events. Pieces that last no time are left out.
    pub pieces: Vec<Piece<N, M>>,
    /// All events in order.
    pub events: Vec<Event<N>>,
    /// The mode at the end.
    pub mode: usize,
    /// The state at the end.
    pub state: SVector<f64, N>,
    /// When it ended.
    pub time: f64,
    /// Why it ended.
    pub ending: Ending,
}

impl<const N: usize, const M: usize> Run<N, M> {
    /// The mode and state at time `t`. At the time of an event, those just after.
    pub fn at(&self, t: f64) -> Option<(usize, SVector<f64, N>)> {
        let after = self.pieces.partition_point(|p| p.path.start() <= t);
        let piece = self.pieces.get(after.max(1) - 1)?;
        Some((piece.mode, piece.path.state(t)))
    }
}

/// The coefficients of Dormand and Prince's method of order 5 with an error estimate of order 4.
mod tableau {
    pub(super) const C: [f64; 7] = [0.0, 0.2, 0.3, 0.8, 8.0 / 9.0, 1.0, 1.0];
    pub(super) const A: [[f64; 6]; 6] = [
        [0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
        [
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
            0.0,
            0.0,
        ],
        [
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
            0.0,
        ],
        [
            35.0 / 384.0,
            0.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
        ],
    ];
    /// Weights of the difference between the two answers.
    pub(super) const E: [f64; 7] = [
        71.0 / 57600.0,
        0.0,
        -71.0 / 16695.0,
        71.0 / 1920.0,
        -17253.0 / 339_200.0,
        22.0 / 525.0,
        -1.0 / 40.0,
    ];
}

/// What can be integrated over time.
trait Quantity: Copy + Add<Output = Self> + Mul<f64, Output = Self> {
    /// The largest entry relative to the size of `like`.
    fn relative_to(&self, like: &Self) -> f64;
}

impl<const N: usize> Quantity for SVector<f64, N> {
    fn relative_to(&self, like: &Self) -> f64 {
        self.iter()
            .zip(like)
            // Not `max` alone, which would drop NaN.
            .map(|(e, x)| e.abs() / (1.0 + x.abs()))
            .fold(0.0, |worst, e| if e <= worst { worst } else { e })
    }
}

/// A state and its derivatives by the state at the start and by a constant input.
#[derive(Clone, Copy)]
struct Sensitive<const N: usize, const M: usize> {
    x: SVector<f64, N>,
    by_state: SMatrix<f64, N, N>,
    by_input: SMatrix<f64, N, M>,
}

impl<const N: usize, const M: usize> Add for Sensitive<N, M> {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            x: self.x + other.x,
            by_state: self.by_state + other.by_state,
            by_input: self.by_input + other.by_input,
        }
    }
}

impl<const N: usize, const M: usize> Mul<f64> for Sensitive<N, M> {
    type Output = Self;
    fn mul(self, factor: f64) -> Self {
        Self {
            x: self.x * factor,
            by_state: self.by_state * factor,
            by_input: self.by_input * factor,
        }
    }
}

impl<const N: usize, const M: usize> Quantity for Sensitive<N, M> {
    fn relative_to(&self, like: &Self) -> f64 {
        // An unstable cycle has large derivatives, so they count relative to the largest.
        let slopes = self.by_state.amax() / (1.0 + like.by_state.amax());
        let inputs = self.by_input.amax() / (1.0 + like.by_input.amax());
        self.x.relative_to(&like.x).max(slopes).max(inputs)
    }
}

/// One step of `h` seconds, and how wrong it may be.
fn step<V: Quantity>(f: &impl Fn(f64, &V) -> V, t: f64, x: &V, h: f64) -> (V, V) {
    let mut slopes = [f(t, x); 7];
    let mut next = *x;
    for (i, weights) in tableau::A.iter().enumerate() {
        next = slopes[..=i]
            .iter()
            .zip(weights)
            .fold(*x, |sum, (&slope, &w)| sum + slope * (w * h));
        slopes[i + 1] = f(t + tableau::C[i + 1] * h, &next);
    }
    let error = slopes[1..]
        .iter()
        .zip(&tableau::E[1..])
        .fold(slopes[0] * (tableau::E[0] * h), |sum, (&slope, &w)| {
            sum + slope * (w * h)
        });
    (next, error)
}

/// A step that ended at an event: the edge, the length of the step and the state then.
type Hit<V> = (usize, f64, V);

/// A step of a hybrid system.
struct Move<V> {
    /// How long it was.
    seconds: f64,
    /// The state after it, before any reset.
    next: V,
    /// A good length for the next step.
    suggested: f64,
    /// The event at its end.
    edge: Option<usize>,
}

/// One mode as seen by the integrator: rates, guards, and whether a guard is falling.
struct Flow<'a, F, G, W> {
    edges: &'a [Edge],
    mode: usize,
    rates: F,
    guard: G,
    falling: W,
}

impl Precision {
    /// Takes one step of at most `h` seconds, or up to the next event. `None` if the state diverges.
    fn go<V: Quantity>(
        &self,
        flow: &Flow<
            '_,
            impl Fn(f64, &V) -> V,
            impl Fn(usize, f64, &V) -> f64,
            impl Fn(usize, f64, &V) -> bool,
        >,
        t: f64,
        x: &V,
        mut h: f64,
    ) -> Option<Move<V>> {
        // Walls that the state is at or behind.
        let mut touched = Vec::new();
        for (e, edge) in flow.edges.iter().enumerate() {
            if edge.wall && edge.from == flow.mode && (flow.guard)(e, t, x) <= 0.0 {
                if (flow.falling)(e, t, x) {
                    return Some(Move {
                        seconds: 0.0,
                        next: *x,
                        suggested: h,
                        edge: Some(e),
                    });
                }
                touched.push(e);
            }
        }
        loop {
            let (taken, next, suggested) = self.advance(&flow.rates, t, x, h)?;
            // It leaves a wall but is behind it again after the step: the step has skipped a small bounce.
            let back = touched
                .iter()
                .find(|&&e| (flow.guard)(e, t + taken, &next) <= 0.0);
            if let Some(&edge) = back {
                if taken <= self.event {
                    return Some(Move {
                        seconds: taken,
                        next,
                        suggested: self.max_step,
                        edge: Some(edge),
                    });
                }
                h = 0.25 * taken;
                continue;
            }
            let hit = self.first_event(flow, (t, x), (taken, &next));
            return Some(match hit {
                None => Move {
                    seconds: taken,
                    next,
                    suggested,
                    edge: None,
                },
                Some((edge, seconds, next)) => Move {
                    seconds,
                    next,
                    suggested,
                    edge: Some(edge),
                },
            });
        }
    }

    /// Takes one step of at most `h` seconds that is precise enough. Returns the length of the step, the state
    /// after it, and a good length for the next. `None` if the state diverges.
    fn advance<V: Quantity>(
        &self,
        f: &impl Fn(f64, &V) -> V,
        t: f64,
        x: &V,
        h: f64,
    ) -> Option<(f64, V, f64)> {
        let mut h = h.min(self.max_step);
        loop {
            let (next, error) = step(f, t, x, h);
            let size = error.relative_to(&next) / self.tolerance;
            // The error grows with the fifth power of the step.
            let factor = (0.9 * size.powf(-0.2)).clamp(0.2, 5.0);
            if size <= 1.0 {
                return Some((h, next, h * factor));
            }
            h *= if factor.is_nan() {
                0.2
            } else {
                factor.min(0.9)
            };
            if h < 1e-14 {
                return None;
            }
        }
    }

    /// The first edge whose guard fell to 0 or below in this step.
    fn first_event<V: Quantity>(
        &self,
        flow: &Flow<
            '_,
            impl Fn(f64, &V) -> V,
            impl Fn(usize, f64, &V) -> f64,
            impl Fn(usize, f64, &V) -> bool,
        >,
        (t, x): (f64, &V),
        (h, next): (f64, &V),
    ) -> Option<Hit<V>> {
        let mut first: Option<Hit<V>> = None;
        for (e, edge) in flow.edges.iter().enumerate() {
            if edge.from != flow.mode {
                continue;
            }
            let end = first.map_or((h, *next), |(_, h, x)| (h, x));
            let guard = |t, x: &V| (flow.guard)(e, t, x);
            let (low, high) = (guard(t, x), guard(t + end.0, &end.1));
            if low > 0.0 && high <= 0.0 {
                let (h, x) = self.locate(&flow.rates, guard, (t, x), low, (end, high));
                first = Some((e, h, x));
            }
        }
        first
    }

    /// The length of the step at which `guard` falls to 0: false position with halving (the Illinois method).
    fn locate<V: Quantity>(
        &self,
        f: &impl Fn(f64, &V) -> V,
        guard: impl Fn(f64, &V) -> f64,
        (t, x): (f64, &V),
        mut above: f64,
        (mut end, mut below): ((f64, V), f64),
    ) -> (f64, V) {
        let mut start = 0.0;
        // Every second step at least halves the interval.
        for i in 0..200 {
            if below == 0.0 || end.0 - start <= self.event {
                break;
            }
            let part = if i % 3 == 2 {
                0.5
            } else {
                above / (above - below)
            };
            // Stay inside, by at least the precision that is asked for.
            let margin = (0.5 * self.event / (end.0 - start)).min(0.5);
            let h = start + (end.0 - start) * part.clamp(margin, 1.0 - margin);
            let (state, _) = step(f, t, x, h);
            let value = guard(t + h, &state);
            if value > 0.0 {
                (start, above) = (h, value);
                below *= 0.5;
            } else {
                (end, below) = ((h, state), value);
                above *= 0.5;
            }
        }
        end
    }
}

/// The slopes of guard `edge` by state and input.
fn guard_slopes<const N: usize, const M: usize>(
    system: &impl Hybrid<N, M>,
    edge: usize,
    x: &SVector<f64, N>,
    u: &SVector<f64, M>,
) -> (SVector<f64, N>, SVector<f64, M>) {
    let by_state = system.guard::<f64, Slope<f64, N>>(edge, &varying(x), &u.map(Into::into));
    let by_input = system.guard::<f64, Slope<f64, M>>(edge, &x.map(Into::into), &varying(u));
    (by_state.slopes.into(), by_input.slopes.into())
}

/// Simulates `seconds` seconds from `state` in `mode`.
///
/// The input is `policy` of the current [`Moment`], evaluated all the time and not only at the start of a step,
/// so it should be smooth within a mode. Guards and resets see it as well. If it jumps, the steps get so small that this takes for
/// ever. For a controller that acts at a fixed rate, call this once per sample with a constant input.
pub fn simulate<const N: usize, const M: usize>(
    system: &impl Hybrid<N, M>,
    precision: &Precision,
    mut mode: usize,
    mut state: SVector<f64, N>,
    seconds: f64,
    policy: impl Fn(&Moment<'_, N>) -> SVector<f64, M>,
) -> Run<N, M> {
    let edges = system.edges();
    let (mut pieces, mut events) = (Vec::new(), Vec::<Event<N>>::new());
    let mut time = 0.0;
    let mut suggested = precision.max_step;
    let ending = loop {
        if events.len() >= precision.max_events {
            break Ending::TooManyEvents;
        }
        let begin = time;
        let input = |time: f64, state: &SVector<f64, N>| {
            policy(&Moment {
                mode,
                time,
                since: time - begin,
                state,
            })
        };
        let rates = |t: f64, x: &SVector<f64, N>| system.rates::<f64, f64>(mode, x, &input(t, x));
        let flow = Flow {
            edges,
            mode,
            guard: |e: usize, t: f64, x: &SVector<f64, N>| {
                system.guard::<f64, f64>(e, x, &input(t, x))
            },
            falling: |e: usize, t: f64, x: &SVector<f64, N>| {
                let slope = guard_slopes(system, e, x, &input(t, x)).0;
                slope.dot(&rates(t, x)) < 0.0
            },
            rates,
        };

        let (mut times, mut states) = (vec![time], vec![state]);
        let ended = loop {
            let left = seconds - time;
            // Also at the end, there may be an event right now.
            let step = suggested.min(left).max(1e-14);
            let Some(taken) = precision.go(&flow, time, &state, step) else {
                break Err(Ending::Diverged);
            };
            if left <= 0.0 && taken.seconds > 0.0 {
                break Err(Ending::Time);
            }
            // The last step lands on the end exactly.
            let next = time + taken.seconds;
            time = if taken.seconds >= left { seconds } else { next };
            (state, suggested) = (taken.next, taken.suggested);
            if time > times[times.len() - 1] {
                times.push(time);
                states.push(state);
            }
            if let Some(edge) = taken.edge {
                break Ok(edge);
            }
        };
        let last = input(time, &state);
        if times.len() > 1 {
            let inputs = times.iter().zip(&states).map(|(&t, x)| input(t, x));
            let inputs = inputs.collect();
            pieces.push(Piece {
                mode,
                path: Trajectory::new(&InMode { system, mode }, times, states, inputs),
                edge: ended.ok(),
            });
        }
        match ended {
            Err(ending) => break ending,
            Ok(edge) => {
                let before = state;
                state = system.reset::<f64, f64>(edge, &before, &last);
                mode = edges[edge].to;
                events.push(Event {
                    time,
                    edge,
                    before,
                    after: state,
                });
            }
        }
    };
    Run {
        pieces,
        events,
        mode,
        state,
        time,
        ending,
    }
}

/// How a small change just before an event shows just after it, at the same time (the saltation matrix).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Saltation<const N: usize, const M: usize> {
    /// By the state before.
    pub by_state: SMatrix<f64, N, N>,
    /// By the input, if guard or reset depend on it.
    pub by_input: SMatrix<f64, N, M>,
}

/// The linearization across an event at state `x`, with the inputs just before and just after.
///
/// With the reset `R`, the guard `φ` and the rates `f⁻` before and `f⁺` after, it is
/// `R′ + (f⁺ − R′ f⁻) φ′ / (φ′ f⁻)`. It takes `f⁻` to `f⁺`.
///
/// The result is not finite if the state only grazes the guard, `φ′ f⁻ = 0`.
pub fn saltation<const N: usize, const M: usize>(
    system: &impl Hybrid<N, M>,
    edge: usize,
    x: &SVector<f64, N>,
    before: &SVector<f64, M>,
    after: &SVector<f64, M>,
) -> Saltation<N, M> {
    let (at_section, wait, wait_by_input) = to_section(system, edge, x, before);
    let modes = system.edges()[edge];
    let landed = system.reset::<f64, f64>(edge, x, before);
    let out = system.rates::<f64, f64>(modes.to, &landed, after);
    // An event that comes `wait` later leaves less time for the new mode.
    Saltation {
        by_state: at_section.by_state - out * wait.transpose(),
        by_input: at_section.by_input - out * wait_by_input.transpose(),
    }
}

/// How the state just after an event, whenever that is, depends on the state before, and how the time of the
/// event does.
fn to_section<const N: usize, const M: usize>(
    system: &impl Hybrid<N, M>,
    edge: usize,
    x: &SVector<f64, N>,
    u: &SVector<f64, M>,
) -> (Saltation<N, M>, SVector<f64, N>, SVector<f64, M>) {
    let into = system.rates::<f64, f64>(system.edges()[edge].from, x, u);
    let reset =
        jacobian(&system.reset::<f64, Slope<f64, N>>(edge, &varying(x), &u.map(Into::into)));
    let reset_by_input =
        jacobian(&system.reset::<f64, Slope<f64, M>>(edge, &x.map(Into::into), &varying(u)));
    let (slope, slope_by_input) = guard_slopes(system, edge, x, u);
    let speed = slope.dot(&into);
    let (wait, wait_by_input) = (slope / -speed, slope_by_input / -speed);
    let drift = reset * into;
    let map = Saltation {
        by_state: reset + drift * wait.transpose(),
        by_input: reset_by_input + drift * wait_by_input.transpose(),
    };
    (map, wait, wait_by_input)
}

/// Where a state comes back to a section, and how that depends on the start.
#[derive(Clone, Debug, PartialEq)]
pub struct Return<const N: usize, const M: usize> {
    /// The state just after the event of the section.
    pub state: SVector<f64, N>,
    /// How long it took.
    pub seconds: f64,
    /// All edges on the way. The last is the section.
    pub edges: Vec<usize>,
    /// The derivative of `state` by the state at the start. In `N` numbers the map has one direction too many: a
    /// start a bit further along the path comes back to the same point, so one eigenvalue is 0.
    pub by_state: SMatrix<f64, N, N>,
    /// The derivative of `state` by the constant input.
    pub by_input: SMatrix<f64, N, M>,
}

/// Follows a state that has just left the event `section` until that event happens again (the Poincaré map).
///
/// The input `u` stays the same all the way, so it can be a decision that is made once per step.
/// `None` if the state is not back within `limit` seconds or [`Precision::max_events`] events.
///
/// The derivatives solve the linearized system along the path, with a jump at each event, and are as precise as
/// the state.
pub fn return_map<const N: usize, const M: usize>(
    system: &impl Hybrid<N, M>,
    precision: &Precision,
    section: usize,
    start: &SVector<f64, N>,
    u: &SVector<f64, M>,
    limit: f64,
) -> Option<Return<N, M>> {
    let edges = system.edges();
    let mut mode = edges[section].to;
    let mut now = Sensitive {
        x: *start,
        by_state: SMatrix::identity(),
        by_input: SMatrix::zeros(),
    };
    let (mut time, mut suggested) = (0.0, precision.max_step);
    let mut passed = Vec::new();
    while passed.len() < precision.max_events {
        let within = InMode { system, mode };
        let flow = Flow {
            edges,
            mode,
            rates: |_: f64, v: &Sensitive<N, M>| {
                let (a, b) = within.jacobians(&v.x, u);
                Sensitive {
                    x: within.f(&v.x, u),
                    by_state: a * v.by_state,
                    by_input: a * v.by_input + b,
                }
            },
            guard: |e: usize, _: f64, v: &Sensitive<N, M>| system.guard::<f64, f64>(e, &v.x, u),
            falling: |e: usize, _: f64, v: &Sensitive<N, M>| {
                let slope = guard_slopes(system, e, &v.x, u).0;
                slope.dot(&within.f(&v.x, u)) < 0.0
            },
        };
        if time > limit {
            return None;
        }
        let taken = precision.go(&flow, time, &now, suggested)?;
        time += taken.seconds;
        (now, suggested) = (taken.next, taken.suggested);
        let edge = taken.edge;
        let Some(edge) = edge else { continue };
        passed.push(edge);
        let landed = system.reset::<f64, f64>(edge, &now.x, u);
        let jump = if edge == section {
            to_section(system, edge, &now.x, u).0
        } else {
            saltation(system, edge, &now.x, u, u)
        };
        now = Sensitive {
            x: landed,
            by_state: jump.by_state * now.by_state,
            by_input: jump.by_state * now.by_input + jump.by_input,
        };
        mode = edges[edge].to;
        if edge == section {
            return Some(Return {
                state: now.x,
                seconds: time,
                edges: passed,
                by_state: now.by_state,
                by_input: now.by_input,
            });
        }
    }
    None
}

/// Why there is no cycle or no gain.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum HybridError {
    /// The state does not come back to the section.
    #[error("the state does not come back to the section in time")]
    NoReturn,
    /// Newton's method got stuck.
    #[error("no cycle found from this guess: the state still comes back {gap} off")]
    NoCycle {
        /// How far the best state is from where it comes back.
        gap: f64,
    },
    /// The Riccati equation has no periodic solution, or needs too many periods.
    #[error("no gain found: the input cannot stabilize the cycle, or the weights are no good")]
    NoGain,
}

/// A path that repeats (a limit cycle, if its neighbors do not).
#[derive(Clone, Debug, PartialEq)]
pub struct Cycle<const N: usize, const M: usize> {
    /// The event it starts and ends with.
    pub section: usize,
    /// The constant input.
    pub input: SVector<f64, M>,
    /// Once around, with its derivatives.
    pub map: Return<N, M>,
    /// The paths between the events.
    pub pieces: Vec<Piece<N, M>>,
}

impl<const N: usize, const M: usize> Cycle<N, M> {
    /// The state just after the section.
    pub fn start(&self) -> SVector<f64, N> {
        self.map.state
    }

    /// How long once around takes (the period).
    pub fn seconds(&self) -> f64 {
        self.map.seconds
    }

    /// By how much a small distance from the cycle changes once around (Floquet multipliers), largest first. The
    /// cycle is stable if all are below 1 in magnitude. The direction along the cycle counts as 0.
    pub fn multipliers(&self) -> Vec<C64> {
        multipliers(&self.map.by_state)
    }

    /// The system linearized along the cycle, sampled at `2 steps + 1` even times in each piece, with the
    /// [`saltation`] at the end of each. The weight is the same everywhere.
    pub fn linearize(
        &self,
        system: &impl Hybrid<N, M>,
        steps: usize,
        weight: &SMatrix<f64, N, N>,
    ) -> Vec<LinearPiece<N, M>> {
        self.pieces
            .iter()
            .map(|piece| {
                let within = InMode {
                    system,
                    mode: piece.mode,
                };
                let samples = sample_times(&piece.path, steps)
                    .map(|t| {
                        let (a, b) = within.jacobians(&piece.path.state(t), &self.input);
                        LinearSample { a, b, q: *weight }
                    })
                    .collect();
                LinearPiece {
                    seconds: piece.path.end() - piece.path.start(),
                    samples,
                    jump: self.jump(system, piece),
                }
            })
            .collect()
    }

    /// The saltation matrix at the end of one of its pieces.
    pub(crate) fn jump(
        &self,
        system: &impl Hybrid<N, M>,
        piece: &Piece<N, M>,
    ) -> SMatrix<f64, N, N> {
        piece.edge.map_or_else(SMatrix::identity, |edge| {
            let last = piece.path.states[piece.path.states.len() - 1];
            saltation(system, edge, &last, &self.input, &self.input).by_state
        })
    }
}

/// The start, middle and end of each of `steps` equal steps along a path.
pub(crate) fn sample_times<const N: usize, const M: usize>(
    path: &Trajectory<N, M>,
    steps: usize,
) -> impl Iterator<Item = f64> {
    let (start, length) = (path.start(), path.end() - path.start());
    (0..=2 * steps).map(move |i| start + length * i as f64 / (2 * steps) as f64)
}

/// The eigenvalues of a square matrix, largest first.
///
/// # Panics
///
/// If the matrix has NaN in it.
pub fn multipliers<const N: usize>(matrix: &SMatrix<f64, N, N>) -> Vec<C64> {
    let copy = Mat::from_fn(N, N, |row, column| matrix[(row, column)]);
    let mut values = linalg::eigenvalues(copy.as_ref()).expect("a finite matrix");
    values.sort_by(|a, b| b.norm().total_cmp(&a.norm()));
    values
}

/// Looks for a state just after `section` that comes back to itself, with Newton's method from `guess`.
///
/// Newton's method also finds unstable cycles. The guess does not have to be on the section.
///
/// # Errors
///
/// [`HybridError::NoReturn`] if the guess does not come back within `limit` seconds, and [`HybridError::NoCycle`] if
/// Newton's method does not get to a gap below `1e-10`. That is also what happens if a whole family of states come
/// back, as with a spring-mass runner that keeps its energy.
pub fn find_cycle<const N: usize, const M: usize>(
    system: &impl Hybrid<N, M>,
    precision: &Precision,
    section: usize,
    guess: &SVector<f64, N>,
    u: &SVector<f64, M>,
    limit: f64,
) -> Result<Cycle<N, M>, HybridError> {
    let go = |x: &SVector<f64, N>| return_map(system, precision, section, x, u, limit);
    let mut x = *guess;
    let mut map = go(&x).ok_or(HybridError::NoReturn)?;
    let mut gap = (map.state - x).norm();
    for _ in 0..50 {
        if gap < 1e-10 {
            break;
        }
        let stuck = HybridError::NoCycle { gap };
        let inverse = (SMatrix::identity() - map.by_state)
            .try_inverse()
            .ok_or(stuck)?;
        let newton = inverse * (map.state - x);
        // The full step if it helps, otherwise less.
        let (better, next) = (0..20)
            .find_map(|halvings| {
                let trial = x + newton * 0.5_f64.powi(halvings);
                let next = go(&trial)?;
                ((next.state - trial).norm() < gap).then_some((trial, next))
            })
            .ok_or(stuck)?;
        (x, map) = (better, next);
        gap = (map.state - x).norm();
    }
    if gap >= 1e-10 || gap.is_nan() {
        return Err(HybridError::NoCycle { gap });
    }
    // A bit further, so that the simulation passes the section although its steps end elsewhere.
    let events = Precision {
        max_events: map.edges.len(),
        ..*precision
    };
    let mode = system.edges()[section].to;
    let run = simulate(system, &events, mode, x, map.seconds + 1.0, |_| *u);
    Ok(Cycle {
        section,
        input: *u,
        map,
        pieces: run.pieces,
    })
}

/// A linear system at one moment, with the weight of its state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearSample<const N: usize, const M: usize> {
    /// `A` of `ẋ = A x + B u`.
    pub a: SMatrix<f64, N, N>,
    /// `B` of `ẋ = A x + B u`.
    pub b: SMatrix<f64, N, M>,
    /// `Q` of the cost `∫ xᵀ Q x + uᵀ R u`.
    pub q: SMatrix<f64, N, N>,
}

/// A linear system that changes over time, up to a jump.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearPiece<const N: usize, const M: usize> {
    /// How long it lasts.
    pub seconds: f64,
    /// Start, middle and end of each step: an odd number of samples at even times.
    pub samples: Vec<LinearSample<N, M>>,
    /// The state just after it ends is this times the state just before.
    pub jump: SMatrix<f64, N, N>,
}

/// The best gains for one [`LinearPiece`].
#[derive(Clone, Debug, PartialEq)]
pub struct GainPiece<const N: usize, const M: usize> {
    /// How long it lasts.
    pub seconds: f64,
    /// `S` at the start and after each step: from there on, the state costs `xᵀ S x`.
    pub cost: Vec<SMatrix<f64, N, N>>,
    /// `K` of `u = −K x` at the same times.
    pub gains: Vec<SMatrix<f64, M, N>>,
}

impl<const N: usize, const M: usize> GainPiece<N, M> {
    /// The gain `t` seconds after the start of the piece, on a straight line between two samples. Before the start
    /// and after the end, it is the nearest.
    pub fn gain(&self, t: f64) -> SMatrix<f64, M, N> {
        between(&self.gains, t / self.seconds)
    }

    /// The cost matrix `t` seconds after the start of the piece, as for [`gain`](Self::gain).
    pub fn cost(&self, t: f64) -> SMatrix<f64, N, N> {
        between(&self.cost, t / self.seconds)
    }
}

/// A value on straight lines between even samples, at `part` from 0 to 1 of the whole.
pub(crate) fn between<const R: usize, const C: usize>(
    samples: &[SMatrix<f64, R, C>],
    part: f64,
) -> SMatrix<f64, R, C> {
    let last = samples.len() - 1;
    let place = part.clamp(0.0, 1.0) * last as f64;
    let k = (place as usize).min(last - 1);
    samples[k] + (samples[k + 1] - samples[k]) * (place - k as f64)
}

/// The gain at a sample, and minus the slope of `S` over time.
fn riccati<const N: usize, const M: usize>(
    s: &SMatrix<f64, N, N>,
    at: &LinearSample<N, M>,
    cheap: &SMatrix<f64, M, M>,
) -> (SMatrix<f64, M, N>, SMatrix<f64, N, N>) {
    let gain = cheap * at.b.transpose() * s;
    let sa = s * at.a;
    (gain, sa + sa.transpose() + at.q - s * at.b * gain)
}

/// The best gains over a finite time, with a cost `xᵀ S x` with `S = last` just after the last jump.
///
/// `r` is the weight `R` of the input. Backward in time, `S` follows the Riccati equation within a piece, in steps of
/// fourth-order Runge–Kutta, and becomes `Jᵀ S J` at a jump.
///
/// # Errors
///
/// [`HybridError::NoGain`] if `r` cannot be inverted or `S` diverges.
///
/// # Panics
///
/// If a piece has fewer than 3 samples, or an even number.
pub fn lqr_through_jumps<const N: usize, const M: usize>(
    pieces: &[LinearPiece<N, M>],
    r: &SMatrix<f64, M, M>,
    last: &SMatrix<f64, N, N>,
) -> Result<Vec<GainPiece<N, M>>, HybridError> {
    let cheap = r.try_inverse().ok_or(HybridError::NoGain)?;
    let mut s = *last;
    let mut answer = Vec::with_capacity(pieces.len());
    for piece in pieces.iter().rev() {
        let samples = &piece.samples;
        assert!(
            samples.len() >= 3 && samples.len() % 2 == 1,
            "needs start, middle and end of each step"
        );
        s = piece.jump.transpose() * s * piece.jump;
        let steps = samples.len() / 2;
        let h = piece.seconds / steps as f64;
        let (mut cost, mut gains) = (vec![s], vec![riccati(&s, &samples[2 * steps], &cheap).0]);
        for k in (0..steps).rev() {
            let [early, middle, late] = [&samples[2 * k], &samples[2 * k + 1], &samples[2 * k + 2]];
            let k1 = riccati(&s, late, &cheap).1;
            let k2 = riccati(&(s + k1 * (0.5 * h)), middle, &cheap).1;
            let k3 = riccati(&(s + k2 * (0.5 * h)), middle, &cheap).1;
            let k4 = riccati(&(s + k3 * h), early, &cheap).1;
            s += (k1 + (k2 + k3) * 2.0 + k4) * (h / 6.0);
            s = (s + s.transpose()) * 0.5;
            cost.push(s);
            gains.push(riccati(&s, early, &cheap).0);
        }
        cost.reverse();
        gains.reverse();
        answer.push(GainPiece {
            seconds: piece.seconds,
            cost,
            gains,
        });
    }
    if !s.iter().all(|v| v.is_finite()) {
        return Err(HybridError::NoGain);
    }
    answer.reverse();
    Ok(answer)
}

/// The best gains for a system that repeats itself for ever.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodicLqr<const N: usize, const M: usize> {
    /// Costs and gains of each piece.
    pub pieces: Vec<GainPiece<N, M>>,
    /// What a small state becomes once around with this feedback, from the start of the first piece.
    pub closed_loop: SMatrix<f64, N, N>,
}

/// The best gains for a linear system that goes through `pieces` again and again (the periodic Riccati equation).
///
/// It goes backward, period after period, until the cost at the start no longer changes. Each period shrinks
/// what is left by the square of the largest multiplier of the closed loop. `r` is the weight `R` of the input. With
/// `B = 0` this is the periodic Lyapunov equation, and `S` proves that the system is stable.
///
/// # Errors
///
/// [`HybridError::NoGain`] if this does not settle within 1000 periods: some direction neither dies out by itself nor
/// can be reached by the input.
///
/// # Panics
///
/// If there are no pieces, or a piece has fewer than 3 samples, or an even number.
pub fn periodic_lqr<const N: usize, const M: usize>(
    pieces: &[LinearPiece<N, M>],
    r: &SMatrix<f64, M, M>,
) -> Result<PeriodicLqr<N, M>, HybridError> {
    let mut start = SMatrix::identity();
    for _ in 0..1000 {
        let gains = lqr_through_jumps(pieces, r, &start)?;
        let next = gains[0].cost[0];
        let change = (next - start).amax();
        start = next;
        if change <= 1e-11 * next.amax() {
            // A cost is never negative. If it grows without limit in one direction, the steps get too coarse
            // for it at some point, and it can settle at something that makes no sense.
            let least = multipliers(&next).iter().map(|v| v.re).fold(0.0, f64::min);
            if least < -1e-9 * next.amax() {
                break;
            }
            return Ok(PeriodicLqr {
                closed_loop: once_around(pieces, &gains, r)?,
                pieces: gains,
            });
        }
    }
    Err(HybridError::NoGain)
}

/// What a small state becomes under `u = −K x` after all pieces and their jumps.
fn once_around<const N: usize, const M: usize>(
    pieces: &[LinearPiece<N, M>],
    gains: &[GainPiece<N, M>],
    r: &SMatrix<f64, M, M>,
) -> Result<SMatrix<f64, N, N>, HybridError> {
    let cheap = r.try_inverse().ok_or(HybridError::NoGain)?;
    let mut total = SMatrix::identity();
    for (piece, gain) in pieces.iter().zip(gains) {
        let h = piece.seconds / (gain.cost.len() - 1) as f64;
        for (three, s) in piece
            .samples
            .windows(3)
            .step_by(2)
            .zip(gain.cost.windows(2))
        {
            let closed = |s, at: &LinearSample<N, M>| at.a - at.b * riccati(s, at, &cheap).0;
            // `S` in the middle, from its values and slopes at both ends.
            let falling = [
                riccati(&s[0], &three[0], &cheap).1,
                riccati(&s[1], &three[2], &cheap).1,
            ];
            let half = (s[0] + s[1]) * 0.5 + (falling[1] - falling[0]) * (h / 8.0);
            let (a0, a1, a2) = (
                closed(&s[0], &three[0]),
                closed(&half, &three[1]),
                closed(&s[1], &three[2]),
            );
            let k1 = a0 * total;
            let k2 = a1 * (total + k1 * (0.5 * h));
            let k3 = a1 * (total + k2 * (0.5 * h));
            let k4 = a2 * (total + k3 * h);
            total += (k1 + (k2 + k3) * 2.0 + k4) * (h / 6.0);
        }
        total = piece.jump * total;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use skeg::nalgebra::{Matrix1, Vector1, Vector2};

    use super::*;
    use crate::systems::{DoubleIntegrator, VanDerPol};

    type Vector0<T> = SVector<T, 0>;

    /// A ball that bounces on the floor, with state `(height, speed)`.
    struct Ball {
        gravity: f64,
        bounce: f64,
    }

    impl Hybrid<2, 0> for Ball {
        fn rates<S: Real, T: Number<S>>(
            &self,
            _: usize,
            x: &Vector2<T>,
            _: &Vector0<T>,
        ) -> Vector2<T> {
            Vector2::new(x[1], T::constant(-self.gravity))
        }

        fn edges(&self) -> &[Edge] {
            const { &[Edge::wall(0, 0)] }
        }

        fn guard<S: Real, T: Number<S>>(&self, _: usize, x: &Vector2<T>, _: &Vector0<T>) -> T {
            x[0]
        }

        fn reset<S: Real, T: Number<S>>(
            &self,
            _: usize,
            x: &Vector2<T>,
            _: &Vector0<T>,
        ) -> Vector2<T> {
            Vector2::new(x[0], -(x[1] * T::constant(self.bounce)))
        }
    }

    const BALL: Ball = Ball {
        gravity: 10.0,
        bounce: 0.8,
    };

    #[test]
    fn a_ball_bounces_when_the_formula_says() {
        let start = Vector2::new(1.25, 0.0);
        let run = simulate(&BALL, &Precision::default(), 0, start, 1.2, |_| {
            Vector0::zeros()
        });
        assert_eq!(run.ending, Ending::Time);
        // It falls for 0.5 s, arrives at 5 m/s, leaves at 4 m/s and is back 0.8 s later.
        assert_eq!(run.events.len(), 1);
        assert!((run.events[0].time - 0.5).abs() < 1e-12);
        assert!((run.events[0].after[1] - 4.0).abs() < 1e-11);
        let left = 0.7;
        let end = Vector2::new(4.0 * left - 5.0 * left * left, 4.0 - 10.0 * left);
        assert!((run.state - end).amax() < 1e-11);
        let (mode, middle) = run.at(0.8).expect("inside");
        assert_eq!(mode, 0);
        assert!((middle - Vector2::new(0.75, 1.0)).amax() < 1e-10);
    }

    #[test]
    fn endless_bounces_end_the_simulation() {
        // All bounces happen within 0.5 + 0.8 / (1 − 0.8) = 4.5 s.
        let start = Vector2::new(1.25, 0.0);
        let run = simulate(&BALL, &Precision::default(), 0, start, 9.0, |_| {
            Vector0::zeros()
        });
        assert_eq!(run.ending, Ending::TooManyEvents);
        assert!((run.time - 4.5).abs() < 1e-6, "{}", run.time);
        assert!(run.state.amax() < 1e-6);
    }

    #[test]
    fn a_state_that_runs_away_is_reported() {
        let fast = Section {
            system: VanDerPol {
                mu: 5.0,
                reversed: true,
            },
            normal: Vector2::new(1.0, 0.0),
            offset: 1e300,
        };
        let start = Vector2::new(3.0, 3.0);
        let run = simulate(&fast, &Precision::default(), 0, start, 99.0, |_| {
            Vector1::zeros()
        });
        assert_eq!(run.ending, Ending::Diverged);
        let map = return_map(
            &fast,
            &Precision::default(),
            0,
            &start,
            &Vector1::zeros(),
            99.0,
        );
        assert_eq!(map, None);
    }

    #[test]
    fn a_saltation_takes_the_old_direction_to_the_new_one() {
        let x = Vector2::new(0.0, -5.0);
        let none = Vector0::zeros();
        let jump = saltation(&BALL, 0, &x, &none, &none).by_state;
        // By hand. The derivative of the reset alone would be ((1, 0), (0, −0.8)).
        let by_hand = SMatrix::<f64, 2, 2>::new(-0.8, 0.0, 3.6, -0.8);
        assert!((jump - by_hand).amax() < 1e-13, "{jump}");
        let (before, after) = (Vector2::new(-5.0, -10.0), Vector2::new(4.0, -10.0));
        assert!((jump * before - after).amax() < 1e-13);
    }

    #[test]
    fn a_return_map_has_the_slopes_of_small_differences() {
        let system = Section {
            system: VanDerPol::default(),
            normal: Vector2::new(1.0, 0.0),
            offset: 0.0,
        };
        let precision = Precision::default();
        let (x, u) = (Vector2::new(0.2, -1.5), Vector1::new(0.1));
        let go = |x: &Vector2<f64>, u: &Vector1<f64>| {
            return_map(&system, &precision, 0, x, u, 20.0).expect("it comes back")
        };
        let map = go(&x, &u);
        assert!(map.state[0].abs() < 1e-12, "on the section");
        let d = 1e-5;
        for i in 0..2 {
            let e = Vector2::ith(i, d);
            let slope = (go(&(x + e), &u).state - go(&(x - e), &u).state) / (2.0 * d);
            assert!((slope - map.by_state.column(i)).amax() < 1e-7);
        }
        let e = Vector1::new(d);
        let slope = (go(&x, &(u + e)).state - go(&x, &(u - e)).state) / (2.0 * d);
        assert!((slope - map.by_input.column(0)).amax() < 1e-7);
        // A start further along the path comes back to the same point.
        let along = VanDerPol::default().f(&x, &u);
        assert!((map.by_state * along).amax() < 1e-9);
    }

    #[test]
    fn without_a_cycle_there_is_an_error() {
        let precision = Precision::default();
        let none = Vector0::zeros();
        // Each bounce is lower than the last.
        let found = find_cycle(&BALL, &precision, 0, &Vector2::new(0.0, 4.0), &none, 5.0);
        assert!(found.is_err() || found.is_ok_and(|c| c.start().amax() < 1e-9));
        let short = find_cycle(&BALL, &precision, 0, &Vector2::new(0.0, 4.0), &none, 0.1);
        assert_eq!(short.err(), Some(HybridError::NoReturn));
    }

    /// A double integrator that is the same all the time, in two pieces that do not jump.
    fn constant() -> Vec<LinearPiece<2, 1>> {
        let (a, b) = DoubleIntegrator.jacobians(&Vector2::zeros(), &Vector1::zeros());
        let q = SMatrix::identity();
        [0.7, 0.4]
            .map(|seconds| LinearPiece {
                seconds,
                samples: vec![LinearSample { a, b, q }; 101],
                jump: SMatrix::identity(),
            })
            .to_vec()
    }

    #[test]
    fn a_constant_system_gets_the_ordinary_regulator() {
        let lqr = periodic_lqr(&constant(), &Matrix1::new(1.0)).expect("controllable");
        // S = ((√3, 1), (1, √3)) and K = (1, √3).
        let root = 3.0_f64.sqrt();
        for piece in &lqr.pieces {
            for t in [0.0, 0.13, piece.seconds] {
                let s = SMatrix::<f64, 2, 2>::new(root, 1.0, 1.0, root);
                assert!((piece.cost(t) - s).amax() < 1e-9);
                assert!((piece.gain(t) - SMatrix::<f64, 1, 2>::new(1.0, root)).amax() < 1e-9);
            }
        }
        // The closed loop has the poles (−√3 ± i) / 2.
        let size = (-0.5 * root * 1.1).exp();
        for value in multipliers(&lqr.closed_loop) {
            assert!((value.norm() - size).abs() < 1e-8);
        }
    }

    #[test]
    fn what_no_input_reaches_has_no_gain() {
        let mut pieces = constant();
        for sample in pieces.iter_mut().flat_map(|p| &mut p.samples) {
            sample.b.fill(0.0);
        }
        let gain = periodic_lqr(&pieces, &Matrix1::new(1.0));
        assert_eq!(gain, Err(HybridError::NoGain));
    }
}
