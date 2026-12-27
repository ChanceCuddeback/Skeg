//! Funnels: tubes around a trajectory that the closed loop does not leave.
//!
//! A plan with feedback works for all starts that are close enough. How close is that? Here, the answer is an ellipsoid
//! `V(x, t) ≤ ρ(t)` around each moment of the plan, whose shape is the cost-to-go of a time-varying LQR. From inside, the
//! system stays inside until the plan ends, and it ends in a region of your choice, such as the start of the next
//! funnel. (This is finite-time invariance.) It runs on a chip as a [`skeg::region::Funnel`].
//!
//! 1. [`stabilize`] finds the feedback along the plan and the shapes `S(t)`.
//! 2. [`level_that_fits`] sets how large the end may be, so that it lies within the next region.
//! 3. [`shrink`] starts with levels that are far too large and simulates random starts. For each one that leaves the funnel, it
//!    shrinks the funnel until this start is no longer inside. It stops when nothing has failed for long. It does
//!    that for one knot after the other, from the last to the first.
//! 4. [`check`] tries the result with fresh random starts, and [`Check::failures_at_most`] turns that into a statement.
//!
//! For something that is held in place there is no plan, and [`shrink_region`] does all of this for a single region.
//!
//! The idea of shrinking by counterexamples comes from the simulation-based LQR-trees of Reist, Preiswerk and Tedrake. They simulate each
//! start until the end and shrink all knots that it came by. With the many knots that a chip wants, that hardly
//! ever settled here: a smaller region is harder to hit, so each shrinking made others necessary before it.
//!
//! # What it cannot do
//!
//! - **It is no proof.** A thousand good simulations say that with a confidence of 99 %, at most 0.5 % of the starts fail. They do
//!   not say that none does. For a proof, there are sums of squares.
//! - **It is about the model that you simulate,** with its limits and the time between two commands. It uses the code of the
//!   chip, but knows nothing of noise, delays or a wrong mass. Simulate those as well if they matter, by putting them into
//!   the [`System`].
//! - **It only gets smaller.** The result depends on the shapes and on luck. Another start of the
//!   random numbers gives another funnel, and neither is the largest.

use core::f64::consts::PI;

use nalgebra::{DMatrix, DVector, SMatrix, SVector};
use rand::{Rng, RngExt};
use rand_distr::StandardNormal;
use skeg::{
    Policy,
    region::{Funnel, Knot, Region},
    sim::rk4,
};
use skeg_lab_core::Mat;

use crate::{
    System,
    systems::{jacobian, varying},
};

/// How bad errors and inputs are, per second. `Q` and `R` in textbooks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weights<const N: usize, const M: usize> {
    /// Of the state. Symmetric, no negative eigenvalues.
    pub state: SMatrix<f64, N, N>,
    /// Of the input. Symmetric, positive eigenvalues.
    pub input: SMatrix<f64, M, M>,
}

/// The gain that holds a system at a point where it can rest, and the cost-to-go as a region with level 1. (An LQR for
/// continuous time.)
///
/// `input` is what it takes to stay there. Then `u = input − gain · (x − point)`. With [`shrink_region`] you find out up to
/// which level that works.
///
/// `None` if the system cannot be held there, or the weights do not make sense.
pub fn hold<const N: usize, const M: usize>(
    system: &impl System<N, M>,
    point: &SVector<f64, N>,
    input: &SVector<f64, M>,
    weights: &Weights<N, M>,
    angles: [bool; N],
) -> Option<(SMatrix<f64, M, N>, Region<f64, N>)> {
    let (a, b) = system.jacobians(point, input);
    let (q, r) = (&weights.state, &weights.input);
    let lqr = skeg_lab_control::lqr(
        Mat::from_fn(N, N, |i, j| a[(i, j)]).as_ref(),
        Mat::from_fn(N, M, |i, j| b[(i, j)]).as_ref(),
        Mat::from_fn(N, N, |i, j| q[(i, j)]).as_ref(),
        Mat::from_fn(M, M, |i, j| r[(i, j)]).as_ref(),
    )
    .ok()?;
    let gain = SMatrix::from_fn(|i, j| lqr.k[(i, j)]);
    let shape: SMatrix<f64, N, N> = SMatrix::from_fn(|i, j| 0.5 * (lqr.s[(i, j)] + lqr.s[(j, i)]));
    shape.cholesky()?;
    Some((gain, Region::new(*point, shape, 1.0).with_angles(angles)))
}

/// The gains along a plan and the shapes of its funnel, with all levels 1. (A time-varying LQR.)
///
/// The plan holds `inputs[k]` for `step` seconds, which leads from `states[k]` to `states[k + 1]`. `end` is the shape after
/// the last step, usually that of the region where it should arrive.
///
/// `None` if the weights do not make sense or the plan is not finite.
///
/// # Panics
///
/// If there is not one state more than inputs, or there are no inputs.
pub fn stabilize<const N: usize, const M: usize>(
    system: &impl System<N, M>,
    states: &[SVector<f64, N>],
    inputs: &[SVector<f64, M>],
    step: f64,
    weights: &Weights<N, M>,
    end: &SMatrix<f64, N, N>,
    angles: [bool; N],
) -> Option<Vec<Knot<f64, N, M>>> {
    assert!(
        !inputs.is_empty() && states.len() == inputs.len() + 1,
        "one state before each input, and one after the last"
    );
    let knot = |k: usize, shape| Knot {
        region: Region::new(states[k], shape, 1.0).with_angles(angles),
        input: SVector::zeros(),
        gain: SMatrix::zeros(),
    };
    let mut knots = vec![knot(inputs.len(), *end)];
    let mut later = *end;
    for (k, input) in inputs.iter().enumerate().rev() {
        let x = &states[k];
        // How the end of the step changes with its start and with the input.
        let u = input.map(Into::into);
        let a = jacobian(&rk4(|x| system.rates(x, &u), &varying(x), step));
        let u = varying(input);
        let b = jacobian(&rk4(|x| system.rates(x, &u), &x.map(Into::into), step));

        let push = b.transpose() * later;
        let gain = -(weights.input * step + push * b)
            .cholesky()?
            .solve(&(push * a));
        let closed = a + b * gain;
        later = weights.state * step
            + gain.transpose() * weights.input * gain * step
            + closed.transpose() * later * closed;
        later = (later + later.transpose()) * 0.5;
        if !later.iter().all(|s| s.is_finite()) {
            return None;
        }
        knots.push(Knot {
            input: *input,
            gain,
            ..knot(k, later)
        });
    }
    knots.reverse();
    Some(knots)
}

/// The largest value of `outer` that a state inside `inner` can have. The one fits into the other if this is at most the
/// level of `outer`.
///
/// It is never too low, up to rounding. It assumes that neither region goes around half a turn or more.
///
/// `None` if the shape of `inner` is not positive definite, or something is not finite.
pub fn largest_value<const N: usize>(
    inner: &Region<f64, N>,
    outer: &Region<f64, N>,
) -> Option<f64> {
    // In coordinates in which `inner` is the ball |y| ≤ 1, the value is yᵀ M y + 2 gᵀ y + c. For any λ above the largest
    // eigenvalue of M, it is at most λ + gᵀ (λ − M)⁻¹ g + c, and the best λ makes that exact.
    let root = inner.shape.cholesky()?.inverse().cholesky()?.l() * inner.level.sqrt();
    let offset = outer.offset(&inner.center);
    let shape = root.transpose() * outer.shape * root;
    let slope = root.transpose() * (outer.shape * offset);
    // `nalgebra` only has this for sizes that it knows or that are open.
    let eigen = DMatrix::from_column_slice(N, N, shape.as_slice()).symmetric_eigen();
    let g = eigen
        .eigenvectors
        .tr_mul(&DVector::from_column_slice(slope.as_slice()));
    let c = offset.dot(&(outer.shape * offset));
    let top = eigen.eigenvalues.max();
    if !(top.is_finite() && c.is_finite() && g.norm().is_finite()) {
        return None;
    }
    // The best λ is where |y| = 1, and |y| falls with λ. The top is a limit for the case where g has nothing in that direction.
    let length = |lambda: f64| {
        let y = g.zip_map(&eigen.eigenvalues, |g, m| g / (lambda - m));
        y.norm()
    };
    let (mut low, mut high) = (top, top + g.norm() + f64::MIN_POSITIVE);
    for _ in 0..100 {
        let middle = 0.5 * (low + high);
        // NaN is 0 / 0, right at the top.
        if length(middle) > 1.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    let rest: f64 = g
        .zip_map(&eigen.eigenvalues, |g, m| {
            if g == 0.0 { 0.0 } else { g * g / (high - m) }
        })
        .sum();
    Some(high + rest + c)
}

/// The highest level at which `inner` fits into `part` of `outer`, whatever its present level is.
///
/// `None` if not even its center does.
pub fn level_that_fits<const N: usize>(
    inner: &Region<f64, N>,
    outer: &Region<f64, N>,
    part: f64,
) -> Option<f64> {
    let fits = |level: f64| {
        let region = Region { level, ..*inner };
        largest_value(&region, outer).is_some_and(|value| value <= outer.level * part)
    };
    let mut low = 0.0;
    let mut high = 1.0;
    while fits(high) {
        low = high;
        high *= 2.0;
        if high > 1e300 {
            return None;
        }
    }
    for _ in 0..60 {
        let middle = 0.5 * (low + high);
        if fits(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low > 0.0).then_some(low)
}

/// The level at which a region reaches half a turn in one of its angles. Beyond that, it would overlap itself.
///
/// Infinite if it has no angles. `None` if its shape is not positive definite.
pub fn level_of_half_a_turn<const N: usize>(region: &Region<f64, N>) -> Option<f64> {
    let spread = region.shape.cholesky()?.inverse();
    Some(
        (0..N)
            .filter(|&i| region.angles[i])
            .map(|i| PI * PI / spread[(i, i)])
            .fold(f64::INFINITY, f64::min),
    )
}

/// A state in the region, for `part` of its value: spread evenly over the inside if that is `None`, and otherwise on the
/// surface where the value is `part` of the level.
///
/// `None` if the shape is not positive definite.
pub fn sample<const N: usize>(
    region: &Region<f64, N>,
    part: Option<f64>,
    rng: &mut impl Rng,
) -> Option<SVector<f64, N>> {
    let direction = SVector::<f64, N>::from_fn(|_, _| rng.sample(StandardNormal)).normalize();
    let radius = match part {
        Some(part) => part.sqrt(),
        None => rng.random_range(0.0..1.0_f64).powf(1.0 / N as f64),
    };
    let ball = direction * (radius * region.level.sqrt());
    // S = L Lᵀ, so Lᵀ dx has the length of `ball`.
    let offset = region
        .shape
        .cholesky()?
        .l()
        .transpose()
        .solve_upper_triangular(&ball)?;
    Some(region.center + offset)
}

/// How long and how closely to look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Search {
    /// The time between two commands in seconds, as it will be on the chip. The model moves by one Runge–Kutta step in it.
    pub period: f64,
    /// It ends when so many starts in a row did not fail.
    pub streak: usize,
    /// It ends after so many simulations in any case.
    pub most: usize,
}

/// What a search did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Searched {
    /// How many simulations it made.
    pub simulations: usize,
    /// How many of those failed, each of which made the funnel smaller.
    pub failures: usize,
    /// Whether it ended because nothing failed any more. If not, it ran out of simulations.
    pub settled: bool,
}

fn search(settings: &Search, mut fails: impl FnMut(usize) -> bool) -> Searched {
    let (mut failures, mut streak) = (0, 0);
    let mut simulations = 0;
    while simulations < settings.most && streak < settings.streak {
        if fails(simulations) {
            failures += 1;
            streak = 0;
        } else {
            streak += 1;
        }
        simulations += 1;
    }
    Searched {
        simulations,
        failures,
        settled: streak >= settings.streak,
    }
}

/// How far below the value of a failed start the level gets, so that this start is outside for sure.
const BELOW: f64 = 0.99;

/// Simulates the closed loop from knot `first` on up to knot `last`, and says whether it stayed inside.
fn stays<const N: usize, const M: usize>(
    system: &impl System<N, M>,
    funnel: &Funnel<'_, f64, N, M>,
    ticks: usize,
    (first, last): (usize, usize),
    start: &SVector<f64, N>,
) -> bool {
    let knots = funnel.knots();
    let step = funnel.seconds() / (knots.len() - 1) as f64;
    let dt = step / ticks as f64;
    let mut x = *start;
    for k in first..last {
        for tick in 0..ticks {
            let age = step * k as f64 + dt * tick as f64;
            let Some(u) = funnel.command(&x, age) else {
                return false;
            };
            x = system.step(&x, &u, dt);
        }
    }
    knots[last].region.contains(&x)
}

fn ticks(step: f64, period: f64) -> usize {
    assert!(period > 0.0, "a period must take some time");
    (step / period).round().max(1.0) as usize
}

/// Shrinks the levels of a funnel until random starts inside it stay inside and end in the region of the last knot.
///
/// It goes backward, from the last step to the first. A state that gets into the region of the next knot stays
/// inside from there on, as that has been settled already. So one step is enough to simulate for each start, and each
/// level has to be found only once. Half of the starts are at the edge, where failures come first. The numbers in `settings` are
/// for each knot.
///
/// Set the level of the last knot before. It stays as it is. The other levels are where the search begins, so
/// they have to be too large. [`level_of_half_a_turn`] is a good choice for a pendulum.
///
/// `limit` is that of [`Funnel::with_limit`]. [`check`] the result afterwards. A level close to 0 means that the plan does not
/// work. That happens if the plan already uses all that the limit allows, so that nothing is left for the feedback. Plan with
/// a lower limit then.
///
/// # Panics
///
/// If there are fewer than two knots, a shape is not positive definite, or the times or the limit are not above 0.
pub fn shrink<const N: usize, const M: usize>(
    system: &impl System<N, M>,
    knots: &mut [Knot<f64, N, M>],
    step: f64,
    limit: f64,
    settings: &Search,
    rng: &mut impl Rng,
) -> Searched {
    let ticks = ticks(step, settings.period);
    let mut all = Searched {
        simulations: 0,
        failures: 0,
        settled: true,
    };
    for k in (0..knots.len() - 1).rev() {
        let searched = search(settings, |simulation| {
            let part = simulation.is_multiple_of(2).then_some(0.999_999);
            let start = sample(&knots[k].region, part, rng).expect("a positive definite shape");
            let funnel = Funnel::new(knots, step).with_limit(limit);
            let fails = !stays(system, &funnel, ticks, (k, k + 1), &start);
            if fails {
                let region = &mut knots[k].region;
                region.level = region.value(&start) * BELOW;
            }
            fails
        });
        all.simulations += searched.simulations;
        all.failures += searched.failures;
        all.settled &= searched.settled;
    }
    all
}

/// What fresh random starts did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Check {
    /// How many starts there were.
    pub samples: usize,
    /// How many of them left the funnel or did not arrive.
    pub failures: usize,
}

impl Check {
    /// What share of all starts fails at most, with this confidence, such as 0.99. (The exact bound of Clopper and
    /// Pearson.)
    ///
    /// This is a statement about random starts from the same distribution, and with the same model. It only holds if the
    /// funnel did not change because of these samples.
    ///
    /// # Panics
    ///
    /// If there are no samples, or `confidence` is not between 0 and 1.
    pub fn failures_at_most(&self, confidence: f64) -> f64 {
        assert!(self.samples > 0, "no samples, no statement");
        assert!(
            confidence > 0.0 && confidence < 1.0,
            "a confidence is between 0 and 1"
        );
        let n = self.samples as f64;
        // The chance of at most so many failures, if a share `p` fails.
        let chance = |p: f64| -> f64 {
            let mut log = n * (-p).ln_1p();
            let mut sum = log.exp();
            for i in 1..=self.failures {
                let i = i as f64;
                log += ((n - i + 1.0) / i).ln() + p.ln() - (-p).ln_1p();
                sum += log.exp();
            }
            sum
        };
        if self.failures >= self.samples {
            return 1.0;
        }
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if chance(middle) > 1.0 - confidence {
                low = middle;
            } else {
                high = middle;
            }
        }
        high
    }
}

/// Tries a funnel with fresh random starts, spread evenly over its knots and over the inside of each region.
///
/// `period` is the time between two commands. For an honest answer, use other random numbers than for [`shrink`].
///
/// # Panics
///
/// If a shape is not positive definite or `period` is not above 0.
pub fn check<const N: usize, const M: usize>(
    system: &impl System<N, M>,
    funnel: &Funnel<'_, f64, N, M>,
    period: f64,
    samples: usize,
    rng: &mut impl Rng,
) -> Check {
    let steps = funnel.knots().len() - 1;
    let ticks = ticks(funnel.seconds() / steps as f64, period);
    let failures = (0..samples)
        .filter(|_| {
            let k = rng.random_range(0..steps);
            let start =
                sample(&funnel.knots()[k].region, None, rng).expect("a positive definite shape");
            !stays(system, funnel, ticks, (k, steps), &start)
        })
        .count();
    Check { samples, failures }
}

/// Whether a controller keeps the state in a region from this start, and has brought it to 1 % of the level at the end.
fn holds<const N: usize, const M: usize, P>(
    system: &impl System<N, M>,
    policy: &P,
    region: &Region<f64, N>,
    period: f64,
    seconds: f64,
    start: &SVector<f64, N>,
) -> bool
where
    P: Policy<Scalar = f64, State = SVector<f64, N>, Command = SVector<f64, M>>,
{
    let steps = (seconds / period).round() as usize;
    let mut x = *start;
    for k in 0..steps {
        if !region.contains(&x) {
            return false;
        }
        let Some(u) = policy.command(&region.unwound(&x), k as f64 * period) else {
            return false;
        };
        x = system.step(&x, &u, period);
    }
    region.value(&x) <= 0.01 * region.level
}

/// Shrinks a region until a controller keeps random starts inside it and brings them to its center, to 1 % of the level, within
/// `seconds`. Half of the starts are at the edge.
///
/// So this is a region of attraction that is also invariant: nothing goes out and comes back, which a
/// [`Switch`](skeg::region::Switch) would not allow. Start with a level that is too large.
///
/// # Panics
///
/// If the shape is not positive definite, or the period is not above 0.
pub fn shrink_region<const N: usize, const M: usize, P>(
    system: &impl System<N, M>,
    policy: &P,
    region: &mut Region<f64, N>,
    seconds: f64,
    settings: &Search,
    rng: &mut impl Rng,
) -> Searched
where
    P: Policy<Scalar = f64, State = SVector<f64, N>, Command = SVector<f64, M>>,
{
    assert!(settings.period > 0.0, "a period must take some time");
    search(settings, |simulation| {
        let part = simulation.is_multiple_of(2).then_some(0.999_999);
        let start = sample(region, part, rng).expect("a positive definite shape");
        let fails = !holds(system, policy, region, settings.period, seconds, &start);
        if fails {
            region.level = region.value(&start) * BELOW;
        }
        fails
    })
}

/// Tries a region with fresh random starts, spread evenly over its inside. The counterpart of [`check`] for
/// [`shrink_region`].
///
/// # Panics
///
/// If the shape is not positive definite.
pub fn check_region<const N: usize, const M: usize, P>(
    system: &impl System<N, M>,
    policy: &P,
    region: &Region<f64, N>,
    period: f64,
    seconds: f64,
    samples: usize,
    rng: &mut impl Rng,
) -> Check
where
    P: Policy<Scalar = f64, State = SVector<f64, N>, Command = SVector<f64, M>>,
{
    let failures = (0..samples)
        .filter(|_| {
            let start = sample(region, None, rng).expect("a positive definite shape");
            !holds(system, policy, region, period, seconds, &start)
        })
        .count();
    Check { samples, failures }
}
