use core::task::Poll;

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::float::FloatCore;

use super::{
    Limit, Number, Slope, Status,
    curved::{Curved, slopes, weighted},
    limits::{Limited, Limits, Outcome, Search},
    number::{add, jacobian, varying},
};
use crate::{
    Anytime, Controller, Elapsed,
    format::Format,
    kalman::{Estimate, Offset, Prediction, RootEstimate},
    real::{Real, all_finite, real},
    root,
};

/// Something that moves and is seen by sensors, for an [`Mhe`].
///
/// `N` is the size of the state, `U` the number of known inputs, `M` that of the numbers in a reading,
/// and `C` that of the limits.
///
/// The functions should be smooth: no `if`, no jumps and no corners.
pub trait Observed<S: Real, const N: usize, const U: usize, const M: usize, const C: usize = 0> {
    /// The state after some `seconds`, during which the input stayed the same.
    ///
    /// `push` is what you do not know: `N` independent random numbers that are mostly between -1 and 1
    /// (with a standard deviation of 1). Multiply them by how large the disturbances are, and add them
    /// where they act, such as to a force. You need not use all of them. What builds up from many small
    /// pushes grows with the square root of `seconds`.
    fn next<T: Number<S>>(
        &self,
        state: &SVector<T, N>,
        input: &SVector<S, U>,
        push: &SVector<T, N>,
        seconds: S,
    ) -> SVector<T, N>;

    /// What the sensors should read in a state.
    ///
    /// For an angle that starts again after a full turn, use its sine and its cosine as two numbers.
    fn reading<T: Number<S>>(&self, state: &SVector<T, N>) -> SVector<T, M>;

    /// How noisy each number of a reading is: its standard deviation. Above 0.
    fn noise(&self) -> SVector<S, M>;

    /// What you know for sure about the state, such as that a tank is not less than empty. Each number
    /// must not be above 0, unless [`limit`](Self::limit) says something else.
    ///
    /// The estimate may break these a bit, and says so in [`Belief::excess`].
    fn excess<T: Number<S>>(&self, _state: &SVector<T, N>) -> SVector<T, C> {
        SVector::from_element(T::zero())
    }

    /// What number `row` of [`excess`](Self::excess) has to do.
    fn limit(&self, _row: usize) -> Limit {
        Limit::NotAbove
    }
}

/// What an [`Mhe`] gets to know each time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Seen<S, const U: usize, const M: usize> {
    /// The input that acted since the last time.
    pub input: SVector<S, U>,
    /// What the sensors read now. `None` if they said nothing.
    pub reading: Option<SVector<S, M>>,
}

/// What an [`Mhe`] thinks after a reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct Belief<S, const N: usize> {
    /// The most likely state now.
    pub state: SVector<S, N>,
    /// How good it is.
    pub status: Status,
    /// The most that a state in the window breaks one of the [limits](Observed::excess).
    pub excess: S,
    /// How many times it went through the window. A gradient is about as much work as three of them.
    pub passes: u32,
}

/// What an [`Mhe`] remembers: its last readings, and how it explains them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(
        serialize = "S: nalgebra::Scalar + serde::Serialize",
        deserialize = "S: nalgebra::Scalar + serde::Deserialize<'de>"
    ))
)]
pub struct MheState<
    S,
    const N: usize,
    const U: usize,
    const M: usize,
    const H: usize,
    const C: usize,
> {
    format: Format<1>,
    /// What it knew about the oldest state in the window before the reading that belongs to it.
    before: RootEstimate<S, N>,
    /// How many of the following are in use, from the oldest on.
    count: usize,
    inputs: SMatrix<S, U, H>,
    readings: SMatrix<S, M, H>,
    /// Which of the readings there are.
    is_read: SVector<bool, H>,
    /// How long each came after the one before, in seconds.
    gaps: SVector<S, H>,
    /// The first column says how far the oldest state is from `before`, and the others are the pushes that
    /// came before each reading. All of them count in standard deviations.
    unknown: SMatrix<S, N, H>,
    limits: Limits<S, C, H>,
}

impl<S: Real, const N: usize, const U: usize, const M: usize, const H: usize, const C: usize>
    MheState<S, N, U, M, H, C>
{
    /// What the sensors said at reading `k`.
    fn reading(&self, k: usize) -> Option<SVector<S, M>> {
        self.is_read[k].then(|| self.readings.column(k).into_owned())
    }
}

/// Finds the state that explains the last `H` readings best. (Moving horizon estimation.)
///
/// A [`Kalman`](crate::kalman::Kalman) filter or a [`Ukf`](crate::ukf::Ukf) looks at each reading once
/// and never again. This one goes over the last ones again each time. That needs much more computing, and
/// is worth it if
///
/// - you know limits, such as that something is never negative,
/// - the first guess can be far off, and the model has strong curves,
/// - you want to know what most likely happened a moment ago, now that you have seen
///   [what came later](Self::states).
///
/// With a linear model and no limits, it gives the same as a Kalman filter. Also for a pendulum on a cart, a
/// [`Ukf`](crate::ukf::Ukf) turned out just as good, with a twentieth of the instructions. Try that first.
///
/// What is older than the window is not lost. It is summed up in an estimate with its uncertainty, as in
/// a Kalman filter.
///
/// ```
/// use skeg::{Controller, Elapsed, kalman::Estimate, real::{Real, real}};
/// use skeg::nalgebra::{Matrix2, SVector, Vector1, Vector2};
/// use skeg::optimize::{Mhe, Number, Observed, Seen};
///
/// /// A cart. A sensor sees its position, and now and then something pushes it.
/// struct Cart;
///
/// impl<S: Real> Observed<S, 2, 0, 1> for Cart {
///     fn next<T: Number<S>>(
///         &self,
///         x: &Vector2<T>,
///         _: &SVector<S, 0>,
///         push: &Vector2<T>,
///         seconds: S,
///     ) -> Vector2<T> {
///         // The speed changes by about 0.03 m/s from one reading to the next.
///         Vector2::new(x[0] + x[1] * seconds, x[1] + push[0] * T::constant(0.03))
///     }
///     fn reading<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
///         Vector1::new(x[0])
///     }
///     fn noise(&self) -> Vector1<S> {
///         Vector1::new(real(0.01)) // 1 cm
///     }
/// }
///
/// // Somewhere within about 1 m, and not faster than about 1 m/s. It looks at 8 readings.
/// let start = Estimate::new(Vector2::zeros(), Matrix2::identity());
/// let mut filter = Mhe::<f32, Cart, 2, 0, 1, 8>::new(Cart, start).with_outliers(3.0);
/// let mut time = Elapsed::START;
/// for i in 0..20 {
///     // It moves at 0.5 m/s, and reading 15 is wrong.
///     let position = if i == 15 { 7.0 } else { 0.05 * i as f32 };
///     let seen = Seen { input: SVector::zeros(), reading: Some(Vector1::new(position)) };
///     let belief = filter.step(&seen, time).expect("a valid reading");
///     time = Elapsed::seconds(0.1);
///     if i > 5 {
///         assert!((belief.state - Vector2::new(0.05 * i as f32, 0.5)).norm() < 0.2);
///     }
/// }
/// ```
///
/// # What it cannot do
///
/// - **It finds the best explanation close to the last one.** If two are equally good, such as a pendulum
///   that leans to either side, it can settle on the wrong one.
/// - **Limits only count inside the window.** What is older is summed up without them.
/// - **It takes a while, and that varies.** Limit it [`with_passes`](Self::with_passes). It is
///   [`Anytime`], so that others can have a turn in between.
#[derive(Clone, Copy, Debug)]
pub struct Mhe<
    S,
    P,
    const N: usize,
    const U: usize,
    const M: usize,
    const H: usize,
    const C: usize = 0,
    const K: usize = 8,
> {
    system: P,
    search: Search<S, N, H, K>,
    outliers: Option<S>,
    memory: MheState<S, N, U, M, H, C>,
    /// While it is searching: the root of the covariance in `before`.
    root: Option<SMatrix<S, N, N>>,
}

impl<
    S,
    P,
    const N: usize,
    const U: usize,
    const M: usize,
    const H: usize,
    const C: usize,
    const K: usize,
> Mhe<S, P, N, U, M, H, C, K>
where
    S: Real,
    P: Observed<S, N, U, M, C>,
{
    /// `start` is what you know before the first reading. Its uncertainty must not be 0 in any direction.
    pub fn new(system: P, start: Estimate<S, N>) -> Self {
        const { assert!(H > 1, "a window needs at least two readings") }
        let mut search = Search::new();
        search.set_tolerance(real(0.1));
        Self {
            system,
            outliers: None,
            memory: MheState {
                format: Format,
                before: RootEstimate::new(start),
                count: 0,
                inputs: SMatrix::zeros(),
                readings: SMatrix::zeros(),
                is_read: SVector::repeat(false),
                gaps: SVector::zeros(),
                unknown: SMatrix::zeros(),
                limits: Limits::new(search.weight),
            },
            search,
            root: None,
        }
    }

    /// How much it may compute for one reading, in passes through the window. A gradient counts as three. It
    /// is 500 unless you change it.
    ///
    /// 20 to 50 are often as good, because it starts from its last answer. Only the first few readings need
    /// more.
    #[must_use]
    pub const fn with_passes(mut self, most: u32) -> Self {
        self.search.passes = most;
        self
    }

    /// When an explanation is good enough: if it is within about `tolerance` standard deviations of the
    /// best one. It is 0.1 unless you change it. `f32` cannot always reach much less.
    #[must_use]
    pub const fn with_tolerance(mut self, tolerance: S) -> Self {
        self.search.set_tolerance(tolerance);
        self
    }

    /// About the [limits](Observed::excess): by how much they may be broken, and how strict it is about
    /// them at first. It gets stricter by itself if that does not do. They are 0.01 and 1000 unless you
    /// change them.
    #[must_use]
    pub fn with_limits(mut self, excess: S, weight: S) -> Self {
        self.search.excess = excess;
        self.search.weight = weight;
        self.memory.limits = Limits::new(weight);
        self
    }

    /// Expects that some readings are plain wrong. One that is off by much more than `sigmas` standard
    /// deviations pulls no harder than one that is off by that much. 2 to 3 is good.
    ///
    /// It still pulls a bit. (This is known as a pseudo-Huber loss.) A
    /// [gate](crate::kalman::Kalman::with_gate) ignores it altogether, but it can also lock out good
    /// readings after a wrong guess, which this cannot.
    #[must_use]
    pub const fn with_outliers(mut self, sigmas: S) -> Self {
        self.outliers = Some(sigmas);
        self
    }

    /// What is observed.
    pub const fn system(&self) -> &P {
        &self.system
    }

    /// What is observed, to change a parameter from the next reading on.
    pub const fn system_mut(&mut self) -> &mut P {
        &mut self.system
    }

    /// The most likely state at each of the last readings, from the oldest to the newest. These are
    /// better than what it said at the time, because it now knows what came later.
    pub fn states(&self) -> impl Iterator<Item = SVector<S, N>> {
        let window = self.window(self.root().unwrap_or_else(SMatrix::zeros));
        let mut state = window.first(&self.memory.unknown);
        (0..self.memory.count).map(move |k| {
            if k > 0 {
                let push = self.memory.unknown.column(k).into_owned();
                state = window.next(k, &state, &push);
            }
            state
        })
    }

    /// The most likely state now, with its uncertainty. Without a reading so far, that is the start.
    ///
    /// The uncertainty is what a Kalman filter would say that uses these states to draw its straight
    /// lines. It does not know the limits, so it can be too large close to one. This takes about as long
    /// as an iteration.
    pub fn estimate(&self) -> Estimate<S, N> {
        let mut estimate = self.memory.before;
        let mut before = None;
        for (k, state) in self.states().enumerate() {
            if let Some(before) = before {
                estimate = self.predicted(k, &estimate, [&before, &state]);
            }
            estimate = self.corrected(k, &estimate, &state);
            before = Some(state);
        }
        // The straight lines are only good enough for the uncertainty.
        let Estimate { mean, covariance } = *estimate.estimate();
        Estimate::new(before.unwrap_or(mean), covariance)
    }

    /// Adds a reading to the window. There has to be room for it.
    fn add(&mut self, seen: &Seen<S, U, M>, gap: S) {
        let memory = &mut self.memory;
        let newest = memory.count;
        memory.inputs.set_column(newest, &seen.input);
        memory.is_read[newest] = seen.reading.is_some();
        let reading = seen.reading.unwrap_or_else(SVector::zeros);
        memory.readings.set_column(newest, &reading);
        memory.gaps[newest] = gap;
        memory.count += 1;
    }

    /// Whether the model gives numbers for the newest reading, with slopes. All before had a turn already.
    fn makes_sense(&self) -> bool {
        let newest = self.memory.count - 1;
        let window = self.window(SMatrix::zeros());
        let mut states = self.states();
        let state = if newest == 0 {
            states.next().map(|state| varying(&state))
        } else {
            let before = states.nth(newest - 1);
            before.map(|state| window.next(newest, &varying(&state), &SVector::zeros()))
        };
        state.is_some_and(|state| {
            let limits = Some(&self.memory.limits);
            let value = state.map(|x: Slope<S, N>| x.value);
            all_finite(&jacobian(&state))
                && FloatCore::is_finite(window.cost_of(newest, &value, limits))
                && all_finite(&window.slopes_of(newest, &value, limits))
        })
    }

    const fn window(&self, root: SMatrix<S, N, N>) -> Window<'_, S, P, N, U, M, H, C> {
        Window {
            system: &self.system,
            memory: &self.memory,
            outliers: self.outliers,
            root,
        }
    }

    /// The root of the uncertainty about the oldest state, to count in standard deviations.
    fn root(&self) -> Option<SMatrix<S, N, N>> {
        let root = *self.memory.before.root();
        let largest = root.diagonal().max();
        // It can be 0 in a direction in which almost all is known. But this divides by it.
        [0.0, 3e-4, 3e-3].into_iter().find_map(|extra| {
            let root = root::sum(
                root,
                SMatrix::<S, N, N>::identity() * (largest * real(extra)),
            );
            let is_valid = root.diagonal().iter().all(|x| *x > S::zero()) && all_finite(&root);
            is_valid.then_some(root)
        })
    }

    /// Sums up the oldest reading, to make room for a new one.
    fn forget_oldest(&mut self) {
        let mut states = self.states();
        let (Some(oldest), Some(second)) = (states.next(), states.next()) else {
            return;
        };
        drop(states);
        let known = self.corrected(0, &self.memory.before, &oldest);
        self.memory.before = self.predicted(1, &known, [&oldest, &second]);

        let memory = &mut self.memory;
        for k in 1..H {
            memory.inputs.swap_columns(k - 1, k);
            memory.readings.swap_columns(k - 1, k);
            memory.is_read.swap_rows(k - 1, k);
            memory.gaps.swap_rows(k - 1, k);
            memory.unknown.swap_columns(k - 1, k);
        }
        memory.unknown.column_mut(H - 1).fill(S::zero());
        memory.limits.move_on();
        memory.count = H - 1;
        // The same state as before, seen from the new summary.
        let off = second - self.memory.before.estimate().mean;
        let off = self
            .root()
            .and_then(|root| root.solve_lower_triangular(&off))
            .unwrap_or_else(SVector::zeros);
        self.memory.unknown.set_column(0, &off);
    }

    /// Uses reading `k`, with a straight line through the most likely `state`.
    fn corrected(
        &self,
        k: usize,
        known: &RootEstimate<S, N>,
        state: &SVector<S, N>,
    ) -> RootEstimate<S, N> {
        let Some(reading) = self.memory.reading(k) else {
            return *known;
        };
        let expected = self.system.reading(&varying(state));
        let slope = jacobian(&expected);
        let noise = self.system.noise();
        let residual = reading - expected.map(|value| value.value);
        // One that is far off counts less, as if it was noisier.
        let variance = noise.zip_map(&residual, |sigma, off| {
            sigma * sigma / Loss(self.outliers).weight(off / sigma)
        });
        Prediction::from_root(known)
            .correct(
                residual - slope * (known.estimate().mean - state),
                slope,
                SMatrix::from_diagonal(&variance),
                &mut Offset::default(),
            )
            .known()
    }

    /// Moves on to reading `k`, with a straight line through the most likely way from one state to the
    /// other.
    fn predicted(
        &self,
        k: usize,
        known: &RootEstimate<S, N>,
        [from, to]: [&SVector<S, N>; 2],
    ) -> RootEstimate<S, N> {
        let window = self.window(SMatrix::zeros());
        let push = self.memory.unknown.column(k).into_owned();
        let next = window.next(k, &Curved::states(from), &Curved::inputs(&push));
        let (_, motion, spread) = slopes(&next);
        RootEstimate::from_root(
            to + motion * (known.estimate().mean - from) - spread * push,
            root::sum(motion * known.root(), spread),
        )
    }
}

impl<
    S,
    P,
    const N: usize,
    const U: usize,
    const M: usize,
    const H: usize,
    const C: usize,
    const K: usize,
> Controller for Mhe<S, P, N, U, M, H, C, K>
where
    S: Real,
    P: Observed<S, N, U, M, C>,
{
    type Scalar = S;
    type Input = Seen<S, U, M>;
    type Output = Belief<S, N>;
    type State = MheState<S, N, U, M, H, C>;

    /// `None` also if the model gives NaN or infinity for it.
    fn step(&mut self, seen: &Self::Input, time: Elapsed<S>) -> Option<Belief<S, N>> {
        if !self.begin(seen, time) {
            return None;
        }
        self.finish()
    }

    fn state(&self) -> Self::State {
        self.memory
    }

    fn restore(&mut self, state: Self::State) {
        self.root = None;
        self.memory = state;
    }
}

/// Each portion is at most one gradient. To begin takes about as long, because it also sums up the oldest
/// reading.
impl<
    S,
    P,
    const N: usize,
    const U: usize,
    const M: usize,
    const H: usize,
    const C: usize,
    const K: usize,
> Anytime for Mhe<S, P, N, U, M, H, C, K>
where
    S: Real,
    P: Observed<S, N, U, M, C>,
{
    /// `false` also if the model gives NaN or infinity for it. If the last reading is not finished, it
    /// keeps what it found so far.
    fn begin(&mut self, seen: &Seen<S, U, M>, time: Elapsed<S>) -> bool {
        let is_valid = all_finite(&seen.input)
            && seen.reading.as_ref().is_none_or(all_finite)
            && time.is_valid();
        if self.root.take().is_some() {
            self.memory.unknown = *self.search.best();
        }
        if !is_valid {
            return false;
        }
        let before = self.memory;
        if self.memory.count == H {
            self.forget_oldest();
        }
        self.add(seen, time.since_last);
        let Some(root) = self.root().filter(|_| self.makes_sense()) else {
            self.memory = before;
            return false;
        };
        let window = Window {
            system: &self.system,
            memory: &self.memory,
            outliers: self.outliers,
            root,
        };
        let mut limits = self.memory.limits;
        self.search.begin(&window, &mut limits, self.memory.unknown);
        self.memory.limits = limits;
        self.root = Some(root);
        true
    }

    fn advance(&mut self) -> Poll<Option<Belief<S, N>>> {
        let Some(root) = self.root else {
            return Poll::Ready(None);
        };
        let window = Window {
            system: &self.system,
            memory: &self.memory,
            outliers: self.outliers,
            root,
        };
        let mut limits = self.memory.limits;
        let outcome = self.search.advance(&window, &mut limits);
        self.memory.limits = limits;
        let Poll::Ready(outcome) = outcome else {
            return Poll::Pending;
        };
        self.root = None;
        // The start was checked before, so only a model on the edge of what the numbers can hold gets here.
        let outcome = outcome.unwrap_or_else(|start| Outcome {
            status: Status::Stuck,
            excess: S::zero(),
            passes: start.passes,
        });
        self.memory.unknown = *self.search.best();
        Poll::Ready(self.states().last().map(|state| Belief {
            state,
            status: outcome.status,
            excess: outcome.excess,
            passes: outcome.passes,
        }))
    }

    fn wrap_up(&mut self) {
        self.search.wrap_up();
    }
}

/// What a reading costs that is off by some standard deviations.
#[derive(Clone, Copy, Debug)]
struct Loss<S>(Option<S>);

impl<S: Real> Loss<S> {
    /// Half the square, but less steep beyond the limit.
    fn cost(self, off: S) -> S {
        let half: S = real(0.5);
        match self.0 {
            None => off * off * half,
            // This is `limit² (1 / weight - 1)`, without the difference of two similar numbers.
            Some(_) => off * off * self.weight(off) / (S::one() + self.weight(off)),
        }
    }

    /// How the cost changes, divided by `off`. 1 close to 0.
    fn weight(self, off: S) -> S {
        self.0.map_or_else(S::one, |limit| {
            let far = off / limit;
            S::one() / ComplexField::sqrt(S::one() + far * far)
        })
    }
}

/// How unlikely an explanation of the window is, as a function of its unknowns.
struct Window<
    'a,
    S,
    P,
    const N: usize,
    const U: usize,
    const M: usize,
    const H: usize,
    const C: usize,
> {
    system: &'a P,
    memory: &'a MheState<S, N, U, M, H, C>,
    outliers: Option<S>,
    root: SMatrix<S, N, N>,
}

impl<S, P, const N: usize, const U: usize, const M: usize, const H: usize, const C: usize>
    Window<'_, S, P, N, U, M, H, C>
where
    S: Real,
    P: Observed<S, N, U, M, C>,
{
    /// The oldest state.
    fn first(&self, unknown: &SMatrix<S, N, H>) -> SVector<S, N> {
        self.memory.before.estimate().mean + self.root * unknown.column(0)
    }

    /// The state at reading `k`, from the one before.
    fn next<T: Number<S>>(
        &self,
        k: usize,
        state: &SVector<T, N>,
        push: &SVector<T, N>,
    ) -> SVector<T, N> {
        let input = self.memory.inputs.column(k).into_owned();
        self.system.next(state, &input, push, self.memory.gaps[k])
    }

    /// What reading `k` and the limits cost in a state.
    fn cost_of(&self, k: usize, state: &SVector<S, N>, limits: Option<&Limits<S, C, H>>) -> S {
        let mut cost = S::zero();
        if let Some(reading) = self.memory.reading(k) {
            let off = (self.system.reading(state) - reading).component_div(&self.system.noise());
            cost += off.map(|off| Loss(self.outliers).cost(off)).sum();
        }
        if let Some(limits) = limits.filter(|_| C > 0) {
            let excess = self.system.excess(state);
            cost += limits.cost(k, &excess, |row| self.system.limit(row));
        }
        cost
    }

    /// How that changes with the state.
    fn slopes_of(
        &self,
        k: usize,
        state: &SVector<S, N>,
        limits: Option<&Limits<S, C, H>>,
    ) -> SVector<S, N> {
        let state = varying(state);
        let mut slopes = SVector::zeros();
        if let Some(reading) = self.memory.reading(k) {
            let expected = self.system.reading(&state);
            let noise = self.system.noise();
            let off = (expected.map(|value| value.value) - reading).component_div(&noise);
            let pulls = off.map(|off| off * Loss(self.outliers).weight(off));
            add(&mut slopes, &expected, &pulls.component_div(&noise));
        }
        if let Some(limits) = limits.filter(|_| C > 0) {
            let excess = self.system.excess(&state);
            let values = excess.map(|over| over.value);
            let pushes = limits.pushes(k, &values, |row| self.system.limit(row));
            add(&mut slopes, &excess, &pushes);
        }
        slopes
    }

    /// Goes through the window. Calls `f` with each state.
    fn simulate(&self, unknown: &SMatrix<S, N, H>, mut f: impl FnMut(usize, &SVector<S, N>)) {
        let mut state = self.first(unknown);
        for k in 0..self.memory.count {
            if k > 0 {
                state = self.next(k, &state, &unknown.column(k).into_owned());
            }
            f(k, &state);
        }
    }
}

impl<S, P, const N: usize, const U: usize, const M: usize, const H: usize, const C: usize>
    Limited<S, N, H, C> for Window<'_, S, P, N, U, M, H, C>
where
    S: Real,
    P: Observed<S, N, U, M, C>,
{
    fn cost(&self, unknown: &SMatrix<S, N, H>, limits: Option<&Limits<S, C, H>>) -> S {
        let mut cost = unknown.norm_squared() * real(0.5);
        self.simulate(unknown, |k, state| cost += self.cost_of(k, state, limits));
        cost
    }

    fn gradient(
        &self,
        unknown: &SMatrix<S, N, H>,
        limits: Option<&Limits<S, C, H>>,
    ) -> (S, SMatrix<S, N, H>) {
        let mut states = [SVector::<S, N>::zeros(); H];
        let mut cost = unknown.norm_squared() * real(0.5);
        self.simulate(unknown, |k, state| {
            states[k] = *state;
            cost += self.cost_of(k, state, limits);
        });

        // Backward, to know what each state does to the cost of all later readings.
        let mut slopes = *unknown;
        let mut later = SVector::<S, N>::zeros();
        for k in (0..self.memory.count).rev() {
            later += self.slopes_of(k, &states[k], limits);
            if k == 0 {
                let mut column = slopes.column_mut(0);
                column += self.root.transpose() * later;
                break;
            }
            let before = &states[k - 1];
            let push = unknown.column(k).into_owned();
            let next = self.next(k, &Curved::states(before), &Curved::inputs(&push));
            let (before, push) = weighted(&next, &later);
            let mut column = slopes.column_mut(k);
            column += push;
            later = before;
        }
        (cost, slopes)
    }

    fn project(&self, _: &mut SMatrix<S, N, H>) {}

    fn each_excess(&self, unknown: &SMatrix<S, N, H>, mut f: impl FnMut(usize, &SVector<S, C>)) {
        if C > 0 {
            self.simulate(unknown, |k, state| f(k, &self.system.excess(state)));
        }
    }

    fn limit(&self, row: usize) -> Limit {
        self.system.limit(row)
    }
}
