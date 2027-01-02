//! Learn how noisy each sensor is while the filter runs, and trust each one accordingly.
//!
//! A Kalman filter has to know its noise: how much each sensor scatters, and how much the state is pushed around. Datasheets
//! are often wrong by a factor of ten, because vibration, clocks and other filters add to it. Finding better figures by hand
//! takes long, and they only fit until something changes.
//!
//! [`NoiseLearner`] finds them from the readings. You give each source of noise a number, a first guess, and how far off that
//! may be. After each reading, it asks: would another amount of noise have explained this better? And it changes the figures a
//! little in that direction, all at once and each as far as the readings say something about it.
//!
//! ```
//! use skeg::health::{Condition, Health};
//! use skeg::kalman::{Estimate, LinearMotion, Motion, RootEstimate, Verdict};
//! use skeg::learn::NoiseLearner;
//! use skeg::nalgebra::{Matrix1, Vector1};
//!
//! // A temperature that wanders, and two thermometers. All that is known: they are off by about 1 degree, give or take a factor of 10.
//! const WANDER: usize = 0;
//! const SENSORS: [usize; 2] = [1, 2];
//! let mut learner = NoiseLearner::<f32, 1, 3>::new([10.0; 3]);
//! let start = Estimate::new(Vector1::new(20.0), Matrix1::new(100.0));
//! let mut known = RootEstimate::new(start);
//! // Notices a sensor that froze. The learner alone would trust it more and more.
//! let mut health = Health::<f32, 2>::new(50, 4.0);
//! let mut is_used = [true; 2];
//!
//! # let mut seed = 1_u32;
//! # let mut random = || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; (seed as f32 / u32::MAX as f32 - 0.5) * 3.46 };
//! for i in 0..4000 {
//!     // Time passes. The noise is the first guess times what was learned.
//!     let density = 0.01 * learner.scale(WANDER).powi(2);
//!     let step = LinearMotion::random_walk(density).step(&known.estimate().mean, 0.1);
//!     known = known.moved(&step);
//!     learner.moved(&step.transition, &[(WANDER, step.noise)]);
//!
//!     // A reading of one of them. In truth, they are off by 0.2 and by 5 degrees.
//!     let which = i % 2;
//!     let mut reading = 20.0 + [0.2, 5.0][which] * random();
//!     if i == 2000 {
//!         assert!((learner.scale(SENSORS[0]) - 0.2).abs() < 0.05);
//!         assert!((learner.scale(SENSORS[1]) - 5.0).abs() < 0.8);
//!     }
//!     if which == 0 && i >= 2000 {
//!         // From now on, the better one always says the same.
//!         reading = 20.3;
//!     }
//!     if !is_used[which] {
//!         continue;
//!     }
//!     let source = SENSORS[which];
//!     let noise = Matrix1::new(1.0) * learner.scale(source).powi(2);
//!     let off = Vector1::new(reading) - known.estimate().mean;
//!     // Rejects what is off by more than 4 sigmas, such as a glitch.
//!     let learned = learner.correct(&known, Some(4.0), off, Matrix1::new(1.0), &[(source, noise)]);
//!     known = learned.known;
//!
//!     // Only once the noise is known well. Before that, a good sensor can look quiet, too.
//!     if learner.doubt(source) < 1.2 {
//!         let verdict = Verdict { sensor: which, ..learned.verdict };
//!         if health.judge(&verdict).is_some_and(|report| report.status == Condition::Quiet) {
//!             is_used[which] = false;
//!         }
//!     }
//! }
//! // The filter goes on with the other one, and is as good as it claims.
//! assert_eq!(is_used, [false, true]);
//! let claimed = known.estimate().covariance[0].sqrt();
//! assert!((known.estimate().mean[0] - 20.0).abs() < 2.0 * claimed);
//! ```
//!
//! # How it works
//!
//! It climbs the likelihood of the readings. For the slope, it follows how the estimate and its covariance would differ if
//! one source had a bit more noise. Then it takes Newton steps, with Fisher's information in place of the curvature. That
//! information also tells how much is known about each figure, see [`doubt`](NoiseLearner::doubt). (This is recursive maximum
//! likelihood, also called the recursive prediction error method.) Older readings are forgotten slowly, so it follows a noise that changes.
//!
//! Two things are on top of that:
//!
//! - **A reading that is far off counts less,** so a glitch does not make a sensor look bad for long. That is for the noise. The estimate still follows the
//!   glitch, unless you set a gate.
//! - **If a source turns out to be noisier than thought, the filter also gets less sure of what it believes already.** Otherwise a first guess that
//!   is too low would leave it sure of something wrong. The other way round it does not get surer, because that would rest on figures that may still change.
//!
//! # What it needs
//!
//! - **Something to compare with.** From a single sensor, it tells its noise from that of the motion only by how readings follow each other. What no reading says
//!   anything about stays as you stated it.
//! - **Readings.** Their number for a scale that is right to about 20 % is 20 for one source, and several times that for many.
//! - **A first guess that is rather too high than too low.** Both work. But with too little noise, the filter is sure of wrong things before it learns better, and a
//!   source that is far too small hides behind the others for a while.
//!
//! - **A gate,** such as 4. Without one, a few glitches spoil what it learns. In the example with one reading in 200 off by 50 degrees and without the `Health`,
//!   the squared error was more than 70 times what the filter claimed, in each of 20 runs. With a gate of 4, it was as claimed. A gate does not lock out a sensor that is
//!   worse than stated, because the learner learns from the readings that it rejects as well.
//!
//! # What it does not do
//!
//! - **Errors that last are not noise.** For something whose errors last for a few readings, use [`correct_about`](NoiseLearner::correct_about), so that nothing else gets the blame. For a rough model, use [`correct_only`](NoiseLearner::correct_only), so that it learns nothing from it. If a sensor is off in the same way for minutes, its readings agree with each other. The learner takes it for a good one, and the filter
//!   follows it. Only a model of that error or another sensor can help.
//! - **It does not notice a sensor that froze.** A value that never changes looks like a sensor without noise. So the learner trusts it more and more, and the
//!   filter ends up sure of a value that is wrong. Put a [`Health`](crate::health::Health) behind it as in the example, with the number of the sensor in each
//!   [`Verdict`], and stop using a sensor that it calls [`Quiet`](crate::health::Condition::Quiet). That takes two of its windows at most. Begin with that only once the
//!   [`doubt`](NoiseLearner::doubt) about the sensor is small: while the learner still believes in too much noise, a good sensor looks quiet as well. With a
//!   [memory](NoiseLearner::with_memory) of 20 readings or fewer, the doubt never gets below 1.2 in the example.
//! - It learns how large the noise is, and not its shape: which axes are related, or how it depends on time.
//! - It takes no part in the timing errors of [`Kalman`](crate::kalman::Kalman), which has fixed noise. This is a part for filters of your own.
//!
//! # What it costs
//!
//! For each source, about as much memory as the covariance, and about as much time as a step of the filter each time that you call [`moved`](NoiseLearner::moved).
//! If you have many steps between two readings, join them first: multiply their transitions, and carry the noise along.

use nalgebra::{ComplexField, SMatrix, SVector};
use num_traits::float::FloatCore;

use crate::{
    kalman::{Offset, Prediction, RootEstimate, Verdict, limit},
    manifold::Manifold,
    real::{Real, all_finite, real, symmetric},
    root,
};

/// How far off a reading may be before it counts less, in standard deviations.
const FAR: f64 = 3.5;

/// How many readings it averages over at first. Later on, it is a third of those that it had, until its memory is full. So what
/// it learned from a bad first guess is soon forgotten.
const FIRST: f64 = 4.0;

/// A source is easy to see if a reading says this much about it. That is so if it makes about a third of the noise.
const SEEN: f64 = 0.05;

/// The filter gets less sure of what it believes in steps of at least so much, as a part of the variance. Each step costs time.
const WORTH: f64 = 0.02;

/// What one source of noise did to the filter so far.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Trace<T, const N: usize> {
    /// Its part of the covariance. That is also how the covariance changes with the logarithm of its variance.
    covariance: SMatrix<T, N, N>,
    /// How the estimate changes with that.
    state: SVector<T, N>,
    /// The logarithm of the variance that is in this part. More than the learned one for a while, if that fell.
    level: T,
}

/// What came out of a reading. See [`NoiseLearner::correct`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Learned<T, const N: usize, X = SVector<T, N>> {
    /// What the filter knows now.
    pub known: RootEstimate<T, N, X>,
    /// How the reading was judged. The sensor is always 0.
    pub verdict: Verdict<T>,
}

/// Learns the noise of `S` sources, in a filter with `N` errors. See the [module docs](self).
///
/// Sources count from 0. A sensor can have several, such as one for each axis, and several sensors can share one.
#[derive(Clone, Debug, PartialEq)]
#[doc(alias = "adaptive")]
#[doc(alias = "maximum likelihood")]
pub struct NoiseLearner<T, const N: usize, const S: usize> {
    /// How much the first guess says about the logarithm of each variance.
    start: SVector<T, S>,
    /// In readings.
    memory: T,
    /// How many readings it had.
    count: T,
    /// The logarithm of each variance, compared to the first guess.
    logs: SVector<T, S>,
    /// How much is known about them.
    information: SMatrix<T, S, S>,
    traces: [Trace<T, N>; S],
}

impl<T: Real, const N: usize, const S: usize> NoiseLearner<T, N, S> {
    /// Starts with the noise that you state. `doubts` says by which factor its standard deviation may be off, such as 10 for something
    /// between a tenth and ten times as much. That is no limit: if the readings say so, it goes further. 1 means that it is certain, and stays as it is.
    ///
    /// # Panics
    ///
    /// If a doubt is below 1.
    #[must_use]
    pub fn new(doubts: [T; S]) -> Self {
        assert!(
            doubts.iter().all(|doubt| *doubt >= T::one()),
            "a doubt is a factor of at least 1"
        );
        let start = SVector::from(doubts).map(|doubt| {
            let log = FloatCore::max(ComplexField::ln(doubt) * real(2.0), real(1e-4));
            T::one() / (log * log)
        });
        Self {
            start,
            memory: real(300.0),
            count: T::zero(),
            logs: SVector::zeros(),
            information: SMatrix::from_diagonal(&start),
            traces: [Trace {
                covariance: SMatrix::zeros(),
                state: SVector::zeros(),
                level: T::zero(),
            }; S],
        }
    }

    /// Averages over about so many readings. It is 300 unless you change it. A long memory is more precise, and a short one follows sooner if the noise changes.
    ///
    /// # Panics
    ///
    /// If it is below 10. That is too few to learn from.
    #[must_use]
    pub fn with_memory(mut self, readings: T) -> Self {
        assert!(readings >= real(10.0), "it needs a memory of 10 readings");
        self.memory = readings;
        self
    }

    /// How many times larger the standard deviation of a source is than your first guess. Multiply the guess by this whenever you use it, or a variance by its square.
    ///
    /// # Panics
    ///
    /// If `source` is not below `S`.
    #[must_use]
    pub fn scale(&self, source: usize) -> T {
        ComplexField::exp(self.logs[source] * real(0.5))
    }

    /// By which factor the [`scale`](Self::scale) may still be off, as one standard deviation: 1.1 means 10 %.
    ///
    /// This assumes that the noise is what the filter takes it for: Gaussian and independent.
    ///
    /// # Panics
    ///
    /// If `source` is not below `S`.
    #[must_use]
    pub fn doubt(&self, source: usize) -> T {
        let unit = SVector::<T, S>::from_fn(|i, _| if i == source { T::one() } else { T::zero() });
        let variance = self
            .information
            .cholesky()
            .map_or_else(T::infinity, |known| known.solve(&unit)[source]);
        ComplexField::exp(ComplexField::sqrt(variance) * real(0.5))
    }

    /// Follows a step of the filter. Call this each time that you call [`RootEstimate::moved`].
    ///
    /// `noises` has the covariance that each source added, as the filter used it, so with its [`scale`](Self::scale). Leave out noise that is not to be learned.
    ///
    /// # Panics
    ///
    /// If a source is not below `S`.
    pub fn moved(&mut self, transition: &SMatrix<T, N, N>, noises: &[(usize, SMatrix<T, N, N>)]) {
        for trace in &mut self.traces {
            trace.change(transition);
        }
        for (source, noise) in noises {
            self.traces[*source].covariance += noise;
        }
    }

    /// Corrects what the filter knows with a reading of `M` numbers, and learns from it.
    ///
    /// - `gate`: rejects readings that are further off than this many sigmas, if there is a limit. It learns from those as well.
    /// - `residual`: the reading minus what the state predicts.
    /// - `jacobian`: how the reading responds to small changes in the state.
    /// - `noises`: the covariance of the reading, one part for each source, as they are now, so with their [`scale`](Self::scale). Together they must be a valid one.
    ///
    /// What makes no sense, such as NaN, changes nothing.
    ///
    /// # Panics
    ///
    /// If a source is not below `S`.
    pub fn correct<const M: usize, X: Manifold<T, N>>(
        &mut self,
        known: &RootEstimate<T, N, X>,
        gate: Option<T>,
        residual: SVector<T, M>,
        jacobian: SMatrix<T, M, N>,
        noises: &[(usize, SMatrix<T, M, M>)],
    ) -> Learned<T, N, X> {
        assert!(
            noises.iter().all(|(source, _)| *source < S),
            "there are only {S} sources"
        );
        self.correct_and_learn(known, gate, residual, jacobian, noises, [true; S])
    }

    /// Like [`correct`](Self::correct), but learns only about the sources in `about`, and takes the figures of all others for right.
    ///
    /// For a sensor whose errors last for a few readings, such as a barometer in gusts. With [`correct`](Self::correct), the learner takes them for motion, and
    /// then it no longer believes in the motion that it knows. Usually, `about` has the source of this very reading, and that of the drift of its offset, if that is a part of the state.
    ///
    /// How noisy the sensor itself is, it still judges only by how much its readings scatter. So it does not see errors that last, and if no other sensor is there for long, the figures of the others get worse as well.
    ///
    /// # Panics
    ///
    /// If a source is not below `S`.
    pub fn correct_about<const M: usize, X: Manifold<T, N>>(
        &mut self,
        known: &RootEstimate<T, N, X>,
        gate: Option<T>,
        residual: SVector<T, M>,
        jacobian: SMatrix<T, M, N>,
        noises: &[(usize, SMatrix<T, M, M>)],
        about: &[usize],
    ) -> Learned<T, N, X> {
        assert!(
            noises
                .iter()
                .map(|(source, _)| source)
                .chain(about)
                .all(|source| *source < S),
            "there are only {S} sources"
        );
        let about = core::array::from_fn(|source| about.contains(&source));
        self.correct_and_learn(known, gate, residual, jacobian, noises, about)
    }

    fn correct_and_learn<const M: usize, X: Manifold<T, N>>(
        &mut self,
        known: &RootEstimate<T, N, X>,
        gate: Option<T>,
        residual: SVector<T, M>,
        jacobian: SMatrix<T, M, N>,
        noises: &[(usize, SMatrix<T, M, M>)],
        about: [bool; S],
    ) -> Learned<T, N, X> {
        let reading = Reading {
            residual,
            jacobian,
            noises,
            other: SMatrix::zeros(),
        };
        let (mut next, verdict, judged) = self.follow(known, gate, &reading);
        if let Some((slope, information)) = judged {
            self.learn(slope, information, about);
            next = self.doubted(&next);
        }
        Learned {
            known: next,
            verdict,
        }
    }

    /// Corrects what the filter knows with a reading, but learns nothing from it.
    ///
    /// For what is off in a way that is no noise: a rough model, or a sensor whose errors last. The learner would blame others for that. `noise` is the covariance of the reading. As nothing finds out
    /// whether it is right, choose it rather too large. The rest is as for [`correct`](Self::correct).
    pub fn correct_only<const M: usize, X: Manifold<T, N>>(
        &mut self,
        known: &RootEstimate<T, N, X>,
        gate: Option<T>,
        residual: SVector<T, M>,
        jacobian: SMatrix<T, M, N>,
        noise: SMatrix<T, M, M>,
    ) -> Learned<T, N, X> {
        let reading = Reading {
            residual,
            jacobian,
            noises: &[],
            other: noise,
        };
        let (known, verdict, _) = self.follow(known, gate, &reading);
        Learned { known, verdict }
    }

    /// Corrects, and takes the traces along. What the reading says about each source, if it makes sense.
    fn follow<const M: usize, X: Manifold<T, N>>(
        &mut self,
        known: &RootEstimate<T, N, X>,
        gate: Option<T>,
        reading: &Reading<'_, T, M, N>,
    ) -> (RootEstimate<T, N, X>, Verdict<T>, Option<Judged<T, S>>) {
        let correction = Prediction::from_root(known).with_gate(gate).correct(
            reading.residual,
            reading.jacobian,
            reading.noise(),
            &mut Offset::default(),
        );
        let verdict = correction.fused().verdict;
        let next = correction.known();
        let judged = reading.judge(known, verdict.accepted, &mut self.traces);
        if judged.is_some() && verdict.accepted && !X::FLAT {
            let mean = known.estimate().mean;
            let transport = mean.transport(&next.estimate().mean.minus(&mean));
            for trace in &mut self.traces {
                trace.change(&transport);
            }
        }
        (next, verdict, judged)
    }

    /// Which part of what it knows makes room for a new reading.
    fn forgotten(&self) -> T {
        let recent = self.count * real(1.0 / 3.0) + real(FIRST);
        T::one() / FloatCore::min(recent, self.memory)
    }

    /// Takes a step towards the figures that explain the readings best. What it is not `about` stays as it is.
    fn learn(&mut self, slope: SVector<T, S>, information: SMatrix<T, S, S>, about: [bool; S]) {
        self.count += T::one();
        let forgotten = self.forgotten();
        // What it forgets, the first guess takes over. So what nothing says anything about returns to that.
        let mut all = self.information * (T::one() - forgotten) + information;
        for i in 0..S {
            all[(i, i)] += self.start[i] * forgotten;
        }
        let (mut curvature, mut pull) = (all, slope);
        for i in 0..S {
            // Noise that is far too small hides behind the others. Then readings say little about it, and the first guess would hold it there for good.
            let shown = (all[(i, i)] - self.start[i]) * forgotten;
            let doubt = ComplexField::exp(real::<T>(4.0) / ComplexField::sqrt(self.start[i]));
            let most = FloatCore::min(doubt, real(1e12));
            let hidden = if slope[i] <= T::zero() {
                // Nothing hides there.
                T::one()
            } else if shown * most > real(SEEN) {
                FloatCore::max(real::<T>(SEEN) / shown, T::one())
            } else {
                most
            };
            let held = self.start[i] / hidden;
            curvature[(i, i)] += held - self.start[i];
            pull[i] -= self.logs[i] * held * forgotten;
        }
        for i in (0..S).filter(|i| !about[*i]) {
            // Without a pull of its own and without the others, it does not move.
            curvature.row_mut(i).fill(T::zero());
            curvature.column_mut(i).fill(T::zero());
            curvature[(i, i)] = T::one();
            pull[i] = T::zero();
            all.set_row(i, &self.information.row(i));
            all.set_column(i, &self.information.column(i));
        }
        let Some(solver) = curvature.cholesky() else {
            return;
        };
        // A step of x means that the variance should be 1 + x times as large. It can be far too small, but never too large by more than all of it.
        let change = solver.solve(&pull).map(|x| {
            if x > T::zero() {
                ComplexField::ln(T::one() + x)
            } else {
                FloatCore::max(x, -T::one())
            }
        });
        if all_finite(&change) {
            self.information = all;
            self.logs += change;
        }
    }

    /// Makes the filter less sure if there was more noise than it thought.
    fn doubted<X: Manifold<T, N>>(
        &mut self,
        known: &RootEstimate<T, N, X>,
    ) -> RootEstimate<T, N, X> {
        let mut missing = SMatrix::<T, N, N>::zeros();
        let mut is_some = false;
        let forgotten = self.forgotten();
        for (trace, log) in self.traces.iter_mut().zip(self.logs.iter()) {
            let more = *log - trace.level;
            if more > real(WORTH) {
                let grown = ComplexField::exp(more);
                missing += trace.covariance * (grown - T::one());
                trace.covariance *= grown;
                trace.level = *log;
                is_some = true;
            } else if more < T::zero() {
                // The old noise fades, and what comes now has the new level.
                trace.level += more * forgotten;
            }
        }
        if !is_some {
            return *known;
        }
        let root = root::sum(*known.root(), root::root(&missing));
        RootEstimate::from_root(known.estimate().mean, root)
    }
}

impl<T: Real, const N: usize> Trace<T, N> {
    /// Applies a linear change of the state's error. Often, most rows of it change nothing, and they cost nothing.
    fn change(&mut self, by: &SMatrix<T, N, N>) {
        let is_plain = |row: usize| {
            (0..N).all(|k| by[(row, k)] == if k == row { T::one() } else { T::zero() })
        };
        let state = by * self.state;
        let mut half = self.covariance;
        for row in (0..N).filter(|row| !is_plain(*row)) {
            let new = by.row(row) * self.covariance;
            half.set_row(row, &new);
        }
        let mut covariance = half;
        for row in (0..N).filter(|row| !is_plain(*row)) {
            let new = half * by.row(row).transpose();
            covariance.set_column(row, &new);
        }
        self.covariance = covariance;
        self.state = state;
    }
}

/// A reading, as the filter gets it.
struct Reading<'a, T, const M: usize, const N: usize> {
    residual: SVector<T, M>,
    jacobian: SMatrix<T, M, N>,
    noises: &'a [(usize, SMatrix<T, M, M>)],
    /// Noise that belongs to none of the sources.
    other: SMatrix<T, M, M>,
}

/// How the logarithm of the likelihood changes with that of each variance, and how much is known about them.
type Judged<T, const S: usize> = (SVector<T, S>, SMatrix<T, S, S>);

impl<T: Real, const M: usize, const N: usize> Reading<'_, T, M, N> {
    /// All of its noise.
    fn noise(&self) -> SMatrix<T, M, M> {
        let noises = self.noises.iter();
        noises.fold(self.other, |sum, (_, noise)| sum + noise)
    }

    /// How the logarithm of its likelihood changes with the logarithm of each variance, and how much it says about them. Takes the traces through the correction as well.
    /// `None` if it makes no sense.
    fn judge<X: Manifold<T, N>, const S: usize>(
        &self,
        known: &RootEstimate<T, N, X>,
        accepted: bool,
        traces: &mut [Trace<T, N>; S],
    ) -> Option<Judged<T, S>> {
        let Self {
            residual,
            jacobian,
            noises,
            ..
        } = self;
        let part = |source: usize| {
            let own = noises.iter().filter(|(i, _)| *i == source);
            own.fold(SMatrix::<T, M, M>::zeros(), |sum, (_, noise)| sum + noise)
        };
        let noise = self.noise();
        let seen = jacobian * known.root();
        let shared = seen * known.root().transpose();
        let expected = symmetric(seen * seen.transpose() + noise).cholesky()?;
        let fit = expected.solve(residual);
        let surprise = fit.dot(residual);
        if !FloatCore::is_finite(surprise) {
            return None;
        }
        let most = limit(real::<T>(FAR), M);
        let weight = if surprise > most {
            ComplexField::sqrt(most / surprise)
        } else {
            T::one()
        };
        let fit = fit * weight;
        let gain = expected.solve(&shared).transpose();
        let half = real::<T>(0.5);

        let mut slope = SVector::<T, S>::zeros();
        // How the expected size of the residual and the residual itself change.
        let mut spreads = [SMatrix::<T, M, M>::zeros(); S];
        let mut leans = SMatrix::<T, M, S>::zeros();
        for (i, trace) in traces.iter_mut().enumerate() {
            let own = part(i);
            let across = trace.covariance * jacobian.transpose();
            let spread = symmetric(jacobian * across + own);
            let lean = -(jacobian * trace.state);
            spreads[i] = expected.solve(&spread);
            leans.set_column(i, &lean);
            slope[i] = (fit.dot(&(spread * fit)) - spreads[i].trace()) * half - lean.dot(&fit);
            if accepted {
                // The gain changes as well.
                let more = expected.solve(&(across - gain * spread).transpose());
                trace.state += more.transpose() * residual + gain * lean;
                // The Joseph form. The change of the gain has no part in it, because it is the best one.
                let kept = trace.covariance - gain * across.transpose();
                let seen = kept * jacobian.transpose() - gain * own;
                trace.covariance = symmetric(kept - seen * gain.transpose());
            }
        }
        let mut information = leans.transpose() * expected.solve(&leans);
        for i in 0..S {
            for j in 0..S {
                information[(i, j)] += (spreads[i] * spreads[j]).trace() * half;
            }
        }
        Some((slope, information))
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2};

    use super::*;
    use crate::kalman::{Estimate, Step};

    /// How much water the Nile had in each year from 1871 to 1970, in 10⁸ m³. An example in many textbooks.
    const NILE: [f64; 100] = [
        1120.0, 1160.0, 963.0, 1210.0, 1160.0, 1160.0, 813.0, 1230.0, 1370.0, 1140.0, 995.0, 935.0,
        1110.0, 994.0, 1020.0, 960.0, 1180.0, 799.0, 958.0, 1140.0, 1100.0, 1210.0, 1150.0, 1250.0,
        1260.0, 1220.0, 1030.0, 1100.0, 774.0, 840.0, 874.0, 694.0, 940.0, 833.0, 701.0, 916.0,
        692.0, 1020.0, 1050.0, 969.0, 831.0, 726.0, 456.0, 824.0, 702.0, 1120.0, 1100.0, 832.0,
        764.0, 821.0, 768.0, 845.0, 864.0, 862.0, 698.0, 845.0, 744.0, 796.0, 1040.0, 759.0, 781.0,
        865.0, 845.0, 944.0, 984.0, 897.0, 822.0, 1010.0, 771.0, 676.0, 649.0, 846.0, 812.0, 742.0,
        801.0, 1040.0, 860.0, 874.0, 848.0, 890.0, 744.0, 749.0, 838.0, 1050.0, 918.0, 986.0,
        797.0, 923.0, 975.0, 815.0, 1020.0, 906.0, 901.0, 1170.0, 912.0, 746.0, 919.0, 718.0,
        714.0, 740.0,
    ];

    /// Runs a filter with fixed noise. The logarithm of the likelihood of all readings after the first ones, which only show where it begins, and what the
    /// learner says about its slope.
    fn slope<const N: usize>(
        transition: SMatrix<f64, N, N>,
        jacobian: impl Fn(usize) -> SMatrix<f64, 1, N>,
        motion: SMatrix<f64, N, N>,
        variances: [f64; 2],
        readings: &[f64],
    ) -> (f64, SVector<f64, 3>) {
        let start = Estimate::new(SVector::zeros(), SMatrix::identity() * 1e7);
        let mut known = RootEstimate::new(start);
        let mut traces = NoiseLearner::<f64, N, 3>::new([10.0; 3]).traces;
        let (mut likelihood, mut slope) = (0.0, SVector::zeros());
        for (i, reading) in readings.iter().enumerate() {
            let jacobian = jacobian(i);
            let noise = Matrix1::new(variances[i % 2]);
            let residual = Vector1::new(*reading) - jacobian * known.estimate().mean;
            let reading = Reading {
                residual,
                jacobian,
                noises: &[(1 + i % 2, noise)],
                other: SMatrix::zeros(),
            };
            let (part, _) = reading.judge(&known, true, &mut traces).unwrap();
            if i >= N {
                let size =
                    (jacobian * known.estimate().covariance * jacobian.transpose() + noise)[0];
                likelihood -= 0.5 * (size.ln() + residual[0] * residual[0] / size);
                slope += part;
            }
            let correction = Prediction::from_root(&known);
            known = correction
                .correct(residual, jacobian, noise, &mut Offset::default())
                .known();
            known = known.moved(&Step {
                state: transition * known.estimate().mean,
                transition,
                noise: motion,
            });
            for trace in &mut traces {
                trace.change(&transition);
            }
            traces[0].covariance += motion;
        }
        (likelihood, slope)
    }

    #[test]
    fn the_slope_is_that_of_the_likelihood() {
        // A position and a velocity, and two sensors that see different mixtures of both. Any readings will do, but none may be so far off that it counts less.
        let readings = NILE.map(|reading| (reading - 900.0) / 10.0);
        let transition = Matrix2::new(1.0, 0.7, 0.0, 0.95);
        let seen = |i: usize| [RowVector2::new(1.0, 0.0), RowVector2::new(0.3, 2.0)][i % 2];
        let motion = Matrix2::new(3.0, 1.0, 1.0, 2.0) * 100.0;
        for sizes in [[1.0, 1.0, 1.0], [0.01, 3.0, 0.5], [20.0, 0.1, 5.0]] {
            let run = |sizes: [f64; 3]| {
                let noise = [sizes[1] * 5000.0, sizes[2] * 9000.0];
                slope(transition, seen, motion * sizes[0], noise, &readings)
            };
            let (_, claimed) = run(sizes);
            for i in 0..3 {
                let changed = |by: f64| {
                    let mut sizes = sizes;
                    sizes[i] *= by.exp();
                    run(sizes).0
                };
                let truth = (changed(1e-4) - changed(-1e-4)) / 2e-4;
                let off = (claimed[i] - truth).abs();
                assert!(
                    off < 1e-4 * (1.0 + truth.abs()),
                    "{sizes:?} {i}: {claimed} {truth}"
                );
            }
        }
    }

    #[test]
    fn it_agrees_with_the_textbook_about_the_nile() {
        // J. Durbin and S. J. Koopman, "Time Series Analysis by State Space Methods": the most likely variances are
        // 1469.1 for how much the level changes in a year, and 15 099 for a single year.
        let (level, year) = (1469.1, 15_099.0);
        let slope = |level: f64, year: f64| {
            let one = Matrix1::new(1.0);
            let (_, slope) = slope(one, |_| one, one * level, [year; 2], &NILE);
            // Both sources of noise for the readings are the same here.
            Vector2::new(slope[0], slope[1] + slope[2])
        };
        assert!(slope(level, year).norm() < 1e-3, "{}", slope(level, year));
        // And on both sides, it points there.
        let (low, high) = (slope(level * 0.95, year), slope(level * 1.05, year));
        assert!(low[0] > 0.01 && high[0] < -0.01);
        let (low, high) = (slope(level, year * 0.95), slope(level, year * 1.05));
        assert!(low[1] > 0.1 && high[1] < -0.1);
    }

    #[test]
    fn more_noise_than_thought_makes_the_past_less_certain() {
        let mut learner = NoiseLearner::<f64, 1, 1>::new([10.0]).with_memory(10.0);
        learner.count = 1e6;
        learner.traces[0].covariance = Matrix1::new(2.0);
        let start = RootEstimate::new(Estimate::new(Vector1::new(0.0), Matrix1::new(5.0)));
        // Less noise changes nothing about what is already known.
        learner.logs[0] = -1.0;
        for _ in 0..100 {
            assert_eq!(learner.doubted(&start), start);
        }
        // By now, all of it came with that level. If it was twice as much after all, so was that part.
        learner.logs[0] += 2.0_f64.ln();
        let known = learner.doubted(&start);
        assert!((known.estimate().covariance[0] - 7.0).abs() < 1e-3);
        assert!((learner.traces[0].covariance[0] - 4.0).abs() < 1e-3);
        // Only once.
        assert_eq!(learner.doubted(&known), known);
    }

    #[test]
    fn a_change_of_few_numbers_is_the_same_as_the_whole_product() {
        let mut change = SMatrix::<f64, 4, 4>::identity();
        change
            .fixed_view_mut::<2, 4>(1, 0)
            .copy_from_slice(&[0.3, 2.0, 1.0, -1.0, 0.0, 0.5, 4.0, 0.1]);
        let root = SMatrix::<f64, 4, 4>::from_fn(|i, j| (i * 3 + j * 7 % 5) as f64 - 2.0);
        let mut trace = Trace {
            covariance: root * root.transpose(),
            state: SVector::from([1.0, 2.0, 3.0, 4.0]),
            level: 0.0,
        };
        let expected = change * trace.covariance * change.transpose();
        let state = change * trace.state;
        trace.change(&change);
        assert!((trace.covariance - expected).norm() < 1e-10);
        assert_eq!(trace.state, state);
    }
}
