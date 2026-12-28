//! Time-varying LQR: keeps a nonlinear system on a trajectory, or brings it somewhere in a given time.
//!
//! Close to a trajectory, a system is linear, only that its matrices change along the way. So do the best gain
//! `K(t)` and the cost-to-go. They follow from the end of the trajectory backward in time, at a moderate effort
//! that only grows in a straight line with the length of the trajectory. (The equation is the differential Riccati
//! equation.)
//!
//! | Task | Use |
//! |---|---|
//! | stabilize a trajectory, input changes all the time | [`Tracking::solve`] → [`TimeVaryingFeedback`] |
//! | the same for a controller that acts every few milliseconds | [`Tracking::solve_sampled`] → [`Schedule`] |
//! | one's own time-varying linear system and cost | [`riccati_backward`], [`riccati_steps`] |
//! | a linear system for a limited time | [`finite_horizon`] |
//! | be in one state at one time, exactly | [`Arrival`] |
//!
//! ```
//! use skeg_lab_optimal::{System, Trajectory, systems::Pendulum, tracking::Tracking};
//! use skeg_lab_optimal::nalgebra::{Matrix1, Matrix2, Vector1, Vector2};
//!
//! // Let a pendulum fall from almost upright, with a little push.
//! let pendulum = Pendulum::default();
//! let push = Vector1::new(0.5);
//! let states = pendulum.simulate(&Vector2::new(3.0, 0.0), 0.02, 100, |_, _| push);
//! let times = (0..=100).map(|k| 0.02 * f64::from(k)).collect();
//! let plan = Trajectory::new(&pendulum, times, states, vec![push; 101]);
//!
//! let q = Matrix2::identity() * 10.0;
//! let follow = Tracking::new(&plan, q, Matrix1::new(0.1), q).solve(&pendulum, 0.02)?;
//!
//! // A start that is a bit off matters less and less. Without feedback, it matters more and more.
//! let miss = |follow: &dyn Fn(f64, &Vector2<f64>) -> Vector1<f64>| {
//!     let states = pendulum.simulate(&Vector2::new(2.8, 0.3), 0.02, 100, follow);
//!     (states[100] - plan.states[100]).norm()
//! };
//! assert!(miss(&|t, x| follow.command(t, x)) < 0.03);
//! assert!(miss(&|_, _| push) > 1.0);
//! # Ok::<(), skeg_lab_optimal::lqr::LqrError>(())
//! ```
//!
//! # What it cannot do
//!
//! The feedback is only the best one close to the trajectory. It knows no limits of the inputs, and it does not say
//! how far off the system may be ([`funnel`](crate::funnel) does). It follows the clock: a system that is late is pulled
//! ahead, even if to follow the path later would be better ([`transverse`](crate::transverse) does that).

use nalgebra::{Cholesky, Const, DMatrix, SMatrix, SVector};
use skeg::{optimize::Slope, sim::rk4};

use crate::{
    System, Trajectory,
    lqr::{LqrError, Solution, stabilize},
    systems::{jacobian, varying},
};

/// A quadratic function `xᵀSx + 2 sᵀx + c`, such as a cost-to-go.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quadratic<const N: usize> {
    /// `S`.
    pub square: SMatrix<f64, N, N>,
    /// `s`, which is *half* the slope at 0.
    pub linear: SVector<f64, N>,
    /// `c`.
    pub constant: f64,
}

impl<const N: usize> Quadratic<N> {
    /// `(x − lowest)ᵀ S (x − lowest)`.
    pub fn around(square: SMatrix<f64, N, N>, lowest: &SVector<f64, N>) -> Self {
        let pull = square * lowest;
        Self {
            square,
            linear: -pull,
            constant: lowest.dot(&pull),
        }
    }

    /// Its value at `x`.
    pub fn value(&self, x: &SVector<f64, N>) -> f64 {
        x.dot(&(self.square * x + self.linear * 2.0)) + self.constant
    }

    fn plus(&self, other: &Self, times: f64) -> Self {
        Self {
            square: self.square + other.square * times,
            linear: self.linear + other.linear * times,
            constant: self.constant + other.constant * times,
        }
    }

    fn is_finite(&self) -> bool {
        self.square
            .iter()
            .chain(&self.linear)
            .all(|v| v.is_finite())
            && self.constant.is_finite()
    }
}

/// A linear system and its cost at one moment.
///
/// In continuous time `ẋ = A x + B u + c`, with a cost per second. In discrete time `x[k+1] = A x[k] + B u[k] + c`, with a
/// cost per step. The cost is `xᵀQx + uᵀRu + 2 xᵀNu + 2 qᵀx + 2 rᵀu + constant`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stage<const N: usize, const M: usize> {
    /// `A`.
    pub a: SMatrix<f64, N, N>,
    /// `B`.
    pub b: SMatrix<f64, N, M>,
    /// `c`, what happens anyway.
    pub c: SVector<f64, N>,
    /// `Q`, symmetric.
    pub q: SMatrix<f64, N, N>,
    /// `R`, symmetric and positive.
    pub r: SMatrix<f64, M, M>,
    /// `N`.
    pub n: SMatrix<f64, N, M>,
    /// `q`.
    pub q_linear: SVector<f64, N>,
    /// `r`.
    pub r_linear: SVector<f64, M>,
    /// The cost of doing nothing at `x = 0`.
    pub constant: f64,
}

impl<const N: usize, const M: usize> Stage<N, M> {
    /// The usual four matrices, and zero for the rest.
    pub fn new(
        a: SMatrix<f64, N, N>,
        b: SMatrix<f64, N, M>,
        q: SMatrix<f64, N, N>,
        r: SMatrix<f64, M, M>,
    ) -> Self {
        Self {
            a,
            b,
            c: SVector::zeros(),
            q,
            r,
            n: SMatrix::zeros(),
            q_linear: SVector::zeros(),
            r_linear: SVector::zeros(),
            constant: 0.0,
        }
    }

    /// With the same `Q`, `R` and `N`, but for the distance to `x` and `u` instead of to 0.
    #[must_use]
    pub fn toward(mut self, x: &SVector<f64, N>, u: &SVector<f64, M>) -> Self {
        self.q_linear = -(self.q * x + self.n * u);
        self.r_linear = -(self.r * u + self.n.transpose() * x);
        self.constant = -(self.q_linear.dot(x) + self.r_linear.dot(u));
        self
    }

    /// The best input `u = −K x − k` in continuous time, if the cost-to-go is `later`.
    fn feedback(&self, later: &Quadratic<N>) -> Option<Affine<N, M>> {
        let factor = Cholesky::new(self.r)?;
        Some((
            factor.solve(&(self.b.transpose() * later.square + self.n.transpose())),
            factor.solve(&(self.b.transpose() * later.linear + self.r_linear)),
        ))
    }

    /// How fast the cost-to-go grows backward in time.
    fn growth(&self, later: &Quadratic<N>) -> Option<Quadratic<N>> {
        let (gain, push) = self.feedback(later)?;
        let half = later.square * self.a;
        let saved = gain.transpose() * self.r * gain;
        Some(Quadratic {
            square: symmetric(&(half + half.transpose() + self.q - saved)),
            linear: self.linear_growth(later, &gain, &push),
            constant: self.constant + 2.0 * later.linear.dot(&self.c) - push.dot(&(self.r * push)),
        })
    }

    fn linear_growth(
        &self,
        later: &Quadratic<N>,
        gain: &SMatrix<f64, M, N>,
        push: &SVector<f64, M>,
    ) -> SVector<f64, N> {
        self.q_linear + self.a.transpose() * later.linear + later.square * self.c
            - gain.transpose() * (self.r * push)
    }

    /// The best input `u = −K x − k` for this step in discrete time, and the cost-to-go before it, if `later` is
    /// that after it.
    ///
    /// # Errors
    ///
    /// [`LqrError::Cost`] if some input would have an infinitely low cost.
    pub fn step_back(
        &self,
        later: &Quadratic<N>,
    ) -> Result<(Affine<N, M>, Quadratic<N>), LqrError> {
        let Self { a, b, c, r, .. } = self;
        let onto = later.square * b;
        let factor = Cholesky::new(symmetric(&(r + b.transpose() * onto))).ok_or(LqrError::Cost)?;
        let ahead = later.square * c + later.linear;
        let gain = factor.solve(&(onto.transpose() * a + self.n.transpose()));
        let push = factor.solve(&(b.transpose() * ahead + self.r_linear));
        // As a sum of squares rather than a difference (Joseph's form), so that rounding cannot make it negative.
        let closed = a - b * gain;
        let mixed = self.n * gain;
        let square =
            closed.transpose() * later.square * closed + self.q + gain.transpose() * r * gain
                - (mixed + mixed.transpose());
        let earlier = Quadratic {
            square: symmetric(&square),
            linear: self.q_linear + a.transpose() * ahead
                - gain.transpose() * (b.transpose() * ahead + self.r_linear),
            constant: self.constant + later.constant + c.dot(&(ahead + later.linear))
                - push.dot(&(b.transpose() * ahead + self.r_linear)),
        };
        if earlier.is_finite() {
            Ok(((gain, push), earlier))
        } else {
            Err(LqrError::NoSolution)
        }
    }
}

/// `K` and `k` of `u = −K x − k`.
pub type Affine<const N: usize, const M: usize> = (SMatrix<f64, M, N>, SVector<f64, M>);

/// How exact each step of the integration is, relative to the result.
const TOLERANCE: f64 = 1e-10;

/// The cost-to-go of a time-varying linear system at each of the `times`, from `last` at the last of them backward.
///
/// `stage(t)` is the system and its cost. It has to be smooth between two of the times; put one wherever it is not.
/// Steps in between adapt themselves, so that each is right to about 10 digits.
///
/// If `last` is positive in all directions, it integrates a square root of `S`, so that `S` stays symmetric and positive
/// whatever the errors are. Otherwise that has no inverse, which it needs, and it integrates `S` itself.
///
/// # Errors
///
/// [`LqrError::Cost`] if `R` is not positive somewhere, and [`LqrError::NoSolution`] if the cost-to-go becomes infinite.
/// That happens only with a cost that can be negative.
///
/// # Panics
///
/// If there are no times, or they do not increase.
#[doc(alias = "tvlqr")]
pub fn riccati_backward<const N: usize, const M: usize>(
    stage: impl Fn(f64) -> Stage<N, M>,
    times: &[f64],
    last: &Quadratic<N>,
) -> Result<Vec<Quadratic<N>>, LqrError> {
    assert!(
        !times.is_empty() && times.windows(2).all(|t| t[0] < t[1]),
        "needs increasing times"
    );
    if times.iter().any(|&t| Cholesky::new(stage(t).r).is_none()) {
        return Err(LqrError::Cost);
    }
    match square_root(&last.square) {
        Some(root) => {
            let start = Quadratic {
                square: root,
                ..*last
            };
            let growth = |t: f64, y: &Quadratic<N>| root_growth(&stage(t), y);
            let roots = integrate_backward(growth, times, &start)?;
            Ok(roots.iter().map(squared).collect())
        }
        None => integrate_backward(|t, y| stage(t).growth(y), times, last),
    }
}

/// `P` of `S = P Pᵀ`, if `S` is clearly positive.
fn square_root<const N: usize>(square: &SMatrix<f64, N, N>) -> Option<SMatrix<f64, N, N>> {
    let root = Cholesky::new(*square)?.l();
    // Close to singular, the inverse of the root would need tiny steps.
    let diagonal = root.diagonal();
    (diagonal.min() > 1e-5 * diagonal.max()).then_some(root)
}

fn squared<const N: usize>(root: &Quadratic<N>) -> Quadratic<N> {
    Quadratic {
        square: symmetric(&(root.square * root.square.transpose())),
        ..*root
    }
}

/// [`Stage::growth`] for a root of `S`, which is in the place of `S`.
///
/// `P Ṗᵀ + Ṗ Pᵀ` is the rate of `S`, so half of each symmetric term, times `P⁻ᵀ`, is a rate of `P`.
fn root_growth<const N: usize, const M: usize>(
    stage: &Stage<N, M>,
    y: &Quadratic<N>,
) -> Option<Quadratic<N>> {
    let root = y.square;
    let later = squared(y);
    let (gain, push) = stage.feedback(&later)?;
    // The cost without the cross term: `Q − N R⁻¹ Nᵀ`, and `A − B R⁻¹ Nᵀ`.
    let factor = Cholesky::new(stage.r)?;
    let shift = factor.solve(&stage.n.transpose());
    let a = stage.a - stage.b * shift;
    let q = symmetric(&(stage.q - stage.n * shift));
    let onto = stage.b.transpose() * root;
    // `Q P⁻ᵀ`, from `(P⁻¹ Q)ᵀ`.
    let mut inverse = DMatrix::from_column_slice(N, N, q.as_slice());
    let lu = DMatrix::from_column_slice(N, N, root.as_slice()).lu();
    if !lu.solve_mut(&mut inverse) {
        return None;
    }
    let spread = SMatrix::<f64, N, N>::from_column_slice(inverse.as_slice()).transpose();
    Some(Quadratic {
        square: a.transpose() * root - root * (onto.transpose() * factor.solve(&onto)) * 0.5
            + spread * 0.5,
        linear: stage.linear_growth(&later, &gain, &push),
        constant: stage.constant + 2.0 * later.linear.dot(&stage.c) - push.dot(&(stage.r * push)),
    })
}

/// Integrates `−ẏ = growth(t, y)` from the last of the `times` backward.
///
/// (The fifth-order Runge–Kutta method of Dormand and Prince, with steps from its error estimate.)
fn integrate_backward<const N: usize>(
    growth: impl Fn(f64, &Quadratic<N>) -> Option<Quadratic<N>>,
    times: &[f64],
    last: &Quadratic<N>,
) -> Result<Vec<Quadratic<N>>, LqrError> {
    const NODES: [f64; 7] = [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0];
    const WEIGHTS: [&[f64]; 6] = [
        &[1.0 / 5.0],
        &[3.0 / 40.0, 9.0 / 40.0],
        &[44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
        &[
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
        ],
        &[
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
        ],
        &[
            35.0 / 384.0,
            0.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
        ],
    ];
    // The difference to the fourth-order result.
    const ERROR: [f64; 7] = [
        71.0 / 57600.0,
        0.0,
        -71.0 / 16695.0,
        71.0 / 1920.0,
        -17253.0 / 339_200.0,
        22.0 / 525.0,
        -1.0 / 40.0,
    ];

    let mut values = vec![*last; times.len()];
    let mut y = *last;
    let mut wanted = f64::INFINITY;
    for k in (0..times.len() - 1).rev() {
        let (from, to) = (times[k + 1], times[k]);
        let mut t = from;
        while t > to {
            let left = t - to;
            // Reach the next time exactly.
            let is_last = wanted >= left * (1.0 - 1e-9);
            let h = if is_last { left } else { wanted };
            let mut slopes = [*last; 7];
            let mut next = Some(y);
            for i in 0..7 {
                if i > 0 {
                    let moved = WEIGHTS[i - 1]
                        .iter()
                        .zip(&slopes)
                        .fold(y, |sum, (weight, slope)| sum.plus(slope, weight * h));
                    next = Some(moved);
                }
                let at = if i >= 5 && is_last {
                    to
                } else {
                    t - NODES[i] * h
                };
                let slope = next
                    .and_then(|y| growth(at, &y))
                    .filter(Quadratic::is_finite);
                let Some(slope) = slope else {
                    next = None;
                    break;
                };
                slopes[i] = slope;
            }
            let error = next.map_or(f64::INFINITY, |next| {
                let zero = y.plus(&y, -1.0);
                let gap = ERROR
                    .iter()
                    .zip(&slopes)
                    .fold(zero, |sum, (weight, slope)| sum.plus(slope, weight * h));
                error_of(&gap, &y, &next)
            });
            let factor = (0.9 * (1.0 / error).powf(0.2)).clamp(0.2, 5.0);
            if let Some(next) = next.filter(|_| error <= 1.0) {
                y = next;
                t = if is_last { to } else { t - h };
                // A step that was cut short says little about how long the next may be.
                wanted = if is_last {
                    wanted.max(h * factor)
                } else {
                    h * factor
                };
            } else {
                wanted = h * factor;
                if wanted < 1e-13 * (from - to).max(from.abs()) {
                    return Err(LqrError::NoSolution);
                }
            }
        }
        values[k] = y;
    }
    Ok(values)
}

/// An error in multiples of the one that is allowed.
fn error_of<const N: usize>(gap: &Quadratic<N>, a: &Quadratic<N>, b: &Quadratic<N>) -> f64 {
    let size = |pick: fn(&Quadratic<N>) -> f64| pick(a).max(pick(b));
    let square = size(|y| y.square.amax());
    let linear = size(|y| y.linear.amax());
    let constant = size(|y| y.constant.abs());
    // Linear terms that are nothing but rounding are not worth small steps.
    let linear = linear + 1e-4 * square;
    let constant = constant + 1e-4 * linear;
    let part = |gap: f64, size: f64| {
        if gap == 0.0 {
            0.0
        } else {
            gap / (TOLERANCE * size)
        }
    };
    part(gap.square.amax(), square)
        .max(part(gap.linear.amax(), linear))
        .max(part(gap.constant.abs(), constant))
}

/// The best inputs and the costs-to-go of a time-varying linear system in discrete time: one input and one value per
/// stage, then `last`.
///
/// # Errors
///
/// [`LqrError::Cost`] if some input would have an infinitely low cost, and [`LqrError::NoSolution`] if the numbers overflow.
pub fn riccati_steps<const N: usize, const M: usize>(
    stages: &[Stage<N, M>],
    last: &Quadratic<N>,
) -> Result<(Vec<Affine<N, M>>, Vec<Quadratic<N>>), LqrError> {
    let mut inputs = Vec::with_capacity(stages.len());
    let mut values = Vec::with_capacity(stages.len() + 1);
    let mut value = *last;
    values.push(value);
    for stage in stages.iter().rev() {
        let (input, earlier) = stage.step_back(&value)?;
        value = earlier;
        inputs.push(input);
        values.push(value);
    }
    inputs.reverse();
    values.reverse();
    Ok((inputs, values))
}

/// A trajectory, and how much it costs to be off it.
///
/// The cost is `∫ x̄ᵀQx̄ + ūᵀRū + 2 x̄ᵀNū dt`, plus `x̄ᵀQ_f x̄` at the end. There, `x̄` and `ū` are the distances of state and
/// input to the [goal](Self::with_goal), which normally is the trajectory itself.
#[derive(Clone, Copy, Debug)]
pub struct Tracking<'a, const N: usize, const M: usize> {
    nominal: &'a Trajectory<N, M>,
    goal: &'a Trajectory<N, M>,
    q: SMatrix<f64, N, N>,
    r: SMatrix<f64, M, M>,
    n: SMatrix<f64, N, M>,
    last: SMatrix<f64, N, N>,
}

impl<'a, const N: usize, const M: usize> Tracking<'a, N, M> {
    /// Stay on `nominal` with the costs `q`, `r` and, for the last state, `last`.
    pub fn new(
        nominal: &'a Trajectory<N, M>,
        q: SMatrix<f64, N, N>,
        r: SMatrix<f64, M, M>,
        last: SMatrix<f64, N, N>,
    ) -> Self {
        Self {
            nominal,
            goal: nominal,
            q,
            r,
            n: SMatrix::zeros(),
            last,
        }
    }

    /// Stay on `nominal`, and then forever at its last state.
    ///
    /// The cost of the last state is what [`stabilize`] says that it still takes from there. The feedback at the end is
    /// that of [`stabilize`], too, and [`TimeVaryingFeedback`] keeps it after the end. So a system that is still close at the
    /// end stays there.
    ///
    /// # Errors
    ///
    /// Those of [`stabilize`]. The last state must be a place of rest.
    pub fn to_rest(
        system: &impl System<N, M>,
        nominal: &'a Trajectory<N, M>,
        q: SMatrix<f64, N, N>,
        r: SMatrix<f64, M, M>,
    ) -> Result<Self, LqrError> {
        let end = nominal.end();
        let hold = stabilize(system, &nominal.state(end), &nominal.input(end), &q, &r)?;
        Ok(Self::new(nominal, q, r, hold.cost))
    }

    /// With a cost for state and input together.
    #[must_use]
    pub const fn with_cross(mut self, n: SMatrix<f64, N, M>) -> Self {
        self.n = n;
        self
    }

    /// Get close to `goal`, but treat the system as linear around the nominal trajectory.
    ///
    /// The nominal trajectory then is only a place where the system is known, not the best way to the goal. The feedback
    /// gets an additional input that leads away from it. To use the result as the next nominal trajectory, and so on, is
    /// (iterative LQR).
    #[must_use]
    pub const fn with_goal(mut self, goal: &'a Trajectory<N, M>) -> Self {
        self.goal = goal;
        self
    }

    /// The cost-to-go at the end, for the distance to the nominal state.
    fn last(&self) -> Quadratic<N> {
        let end = self.nominal.end();
        Quadratic::around(self.last, &(self.goal.state(end) - self.nominal.state(end)))
    }

    /// The best feedback in continuous time.
    ///
    /// It holds gains and costs-to-go at the times of the nominal trajectory, and so many in between that no two are more
    /// than `spacing` seconds apart. Between them, gains are straight lines, so they are off by about the square of `spacing`.
    /// The spacing does not change how exact the values at those times are.
    ///
    /// The nominal trajectory does not need to obey the equations of motion. What it misses becomes a part of the
    /// additional input.
    ///
    /// # Errors
    ///
    /// Those of [`riccati_backward`].
    ///
    /// # Panics
    ///
    /// If `spacing` is not above 0.
    pub fn solve(
        &self,
        system: &impl System<N, M>,
        spacing: f64,
    ) -> Result<TimeVaryingFeedback<N, M>, LqrError> {
        assert!(spacing > 0.0, "the spacing must be above 0");
        let stage = |t: f64| self.stage(system, t);
        let mut times = vec![self.nominal.start()];
        // The goal may have its corners elsewhere.
        for pair in corners(self.nominal, self.goal).windows(2) {
            let parts = ((pair[1] - pair[0]) / spacing - 1e-9).ceil().max(1.0);
            for part in 1..parts as usize {
                times.push(pair[0] + (pair[1] - pair[0]) * part as f64 / parts);
            }
            times.push(pair[1]);
        }
        let values = riccati_backward(stage, &times, &self.last())?;
        let mut feedback = TimeVaryingFeedback {
            nominal: self.nominal.clone(),
            slopes: Vec::with_capacity(times.len()),
            gains: Vec::with_capacity(times.len()),
            pushes: Vec::with_capacity(times.len()),
            times,
            values,
        };
        for (&t, value) in feedback.times.iter().zip(&feedback.values) {
            let stage = stage(t);
            let (gain, push) = stage.feedback(value).ok_or(LqrError::Cost)?;
            let growth = stage.growth(value).ok_or(LqrError::Cost)?;
            feedback.slopes.push(growth.plus(&growth, -2.0));
            feedback.gains.push(gain);
            feedback.pushes.push(push);
        }
        Ok(feedback)
    }

    /// The system around the nominal trajectory at time `t`.
    fn stage(&self, system: &impl System<N, M>, t: f64) -> Stage<N, M> {
        let (x, u) = (self.nominal.state(t), self.nominal.input(t));
        let (a, b) = system.jacobians(&x, &u);
        let mut stage = Stage::new(a, b, self.q, self.r);
        stage.n = self.n;
        stage.c = system.f(&x, &u) - rate(self.nominal, t);
        stage.toward(&(self.goal.state(t) - x), &(self.goal.input(t) - u))
    }

    /// The best feedback for a controller that sets the input every `step` seconds and then holds it, and the cost-to-go at
    /// each of those times, for the distance to the nominal state.
    ///
    /// It counts what happens between those times, too. For short steps, it is nearly the same as [`solve`](Self::solve); for
    /// longer ones, that one reacts too strongly. The nominal input of a step is the one in its middle. The step is changed a bit, if
    /// needed, so that a whole number of them fits.
    ///
    /// A step has to be short enough for two steps of fourth-order Runge–Kutta.
    ///
    /// # Errors
    ///
    /// Those of [`riccati_steps`].
    ///
    /// # Panics
    ///
    /// If `step` is not above 0.
    pub fn solve_sampled(
        &self,
        system: &impl System<N, M>,
        step: f64,
    ) -> Result<(Schedule<N, M>, Vec<Quadratic<N>>), LqrError> {
        assert!(step > 0.0, "the step must be above 0");
        let (start, end) = (self.nominal.start(), self.nominal.end());
        let steps = ((end - start) / step).round().max(1.0) as usize;
        let step = (end - start) / steps as f64;
        let time = |k: usize| {
            if k == steps {
                end
            } else {
                start + step * k as f64
            }
        };
        let stages: Vec<_> = (0..steps)
            .map(|k| self.sampled_stage(system, time(k), time(k + 1)))
            .collect();
        let (feedback, values) = riccati_steps(&stages, &self.last())?;
        let schedule = Schedule {
            step,
            states: (0..=steps).map(|k| self.nominal.state(time(k))).collect(),
            inputs: (0..steps)
                .map(|k| self.held_input(time(k), time(k + 1)) - feedback[k].1)
                .collect(),
            gains: feedback.iter().map(|(gain, _)| *gain).collect(),
        };
        Ok((schedule, values))
    }

    fn held_input(&self, from: f64, to: f64) -> SVector<f64, M> {
        self.nominal.input(0.5 * (from + to))
    }

    /// What a step does to the distance from the nominal trajectory, and what it costs.
    fn sampled_stage(&self, system: &impl System<N, M>, from: f64, to: f64) -> Stage<N, M> {
        let u = self.held_input(from, to);
        let h = 0.5 * (to - from);
        // The state in the middle and at the end, as `A x + B u + c`.
        let start = self.nominal.state(from);
        let half = |x: &SVector<f64, N>| {
            let end = rk4(|x| system.f(x, &u), x, h);
            let a = rk4::<f64, Slope<f64, N>, N>(
                |x| system.rates::<f64, _>(x, &u.map(Into::into)),
                &varying(x),
                h,
            );
            let b = rk4::<f64, Slope<f64, M>, N>(
                |x| system.rates::<f64, _>(x, &varying(&u)),
                &x.map(Into::into),
                h,
            );
            (end, jacobian(&a), jacobian(&b))
        };
        let (middle, a1, b1) = half(&start);
        let (end, a2, b2) = half(&middle);
        let states = [
            (SMatrix::identity(), SMatrix::zeros(), start, from),
            (a1, b1, middle, from + h),
            (a2 * a1, a2 * b1 + b2, end, to),
        ];

        let mut stage = Stage::new(states[2].0, states[2].1, SMatrix::zeros(), SMatrix::zeros());
        stage.c = end - self.nominal.state(to);
        // Simpson's rule for the cost.
        for ((a, b, x, t), weight) in states.into_iter().zip([1.0, 4.0, 1.0]) {
            let w = weight * h / 3.0;
            let off = x - self.goal.state(t);
            let push = self.goal.input(t) - u;
            let (qa, qb) = (self.q * a, self.q * b);
            let force = self.q * off - self.n * push;
            let mixed = b.transpose() * self.n;
            stage.q += symmetric(&(a.transpose() * qa)) * w;
            stage.n += (a.transpose() * (qb + self.n)) * w;
            stage.r += symmetric(&(b.transpose() * qb + self.r + mixed + mixed.transpose())) * w;
            stage.q_linear += a.transpose() * force * w;
            stage.r_linear +=
                (b.transpose() * force + self.n.transpose() * off - self.r * push) * w;
            stage.constant += (off.dot(&(force - self.n * push)) + push.dot(&(self.r * push))) * w;
        }
        stage
    }
}

/// The times of both trajectories, within the first one.
fn corners<const N: usize, const M: usize>(
    nominal: &Trajectory<N, M>,
    goal: &Trajectory<N, M>,
) -> Vec<f64> {
    let (start, end) = (nominal.start(), nominal.end());
    let mut all = nominal.times.clone();
    all.extend(goal.times.iter().filter(|&&t| t > start && t < end));
    all.sort_by(f64::total_cmp);
    // Not two that only differ by rounding.
    let tiny = 1e-9 * (end - start);
    all.dedup_by(|later, earlier| *later - *earlier < tiny);
    // The end stays, even if it was the later one of two.
    if let Some(last) = all.last_mut() {
        *last = end;
    }
    all
}

/// How fast the state of a trajectory changes at time `t`.
fn rate<const N: usize, const M: usize>(path: &Trajectory<N, M>, t: f64) -> SVector<f64, N> {
    if t <= path.start() {
        return path.rates[0];
    }
    if t >= path.end() {
        return path.rates[path.rates.len() - 1];
    }
    let k = path.times.partition_point(|&other| other <= t) - 1;
    let h = path.times[k + 1] - path.times[k];
    let s = (t - path.times[k]) / h;
    (path.states[k + 1] - path.states[k]) * (6.0 * s * (1.0 - s) / h)
        + path.rates[k] * ((3.0 * s - 4.0) * s + 1.0)
        + path.rates[k + 1] * ((3.0 * s - 2.0) * s)
}

/// Feedback that keeps a system on a trajectory: `u = u₀(t) − k(t) − K(t) (x − x₀(t))`.
///
/// Before the start it does what it does at the start, and after the end what it does at the end.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeVaryingFeedback<const N: usize, const M: usize> {
    /// `x₀` and `u₀`.
    pub nominal: Trajectory<N, M>,
    /// The times of the other fields, increasing.
    pub times: Vec<f64>,
    /// The cost-to-go for `x − x₀(t)`.
    pub values: Vec<Quadratic<N>>,
    /// How fast `values` change with time.
    pub slopes: Vec<Quadratic<N>>,
    /// `K`.
    pub gains: Vec<SMatrix<f64, M, N>>,
    /// `k`. It is almost 0 if the nominal trajectory obeys the equations of motion and is itself the goal.
    pub pushes: Vec<SVector<f64, M>>,
}

impl<const N: usize, const M: usize> TimeVaryingFeedback<N, M> {
    /// The interval that `t` is in, and how far into it, from 0 to 1.
    fn locate(&self, t: f64) -> (usize, f64) {
        let after = self.times.partition_point(|&other| other <= t);
        let k = after.clamp(1, self.times.len() - 1) - 1;
        let part = (t - self.times[k]) / (self.times[k + 1] - self.times[k]);
        (k, part.clamp(0.0, 1.0))
    }

    /// `K` at time `t`.
    pub fn gain(&self, t: f64) -> SMatrix<f64, M, N> {
        let (k, s) = self.locate(t);
        self.gains[k] * (1.0 - s) + self.gains[k + 1] * s
    }

    /// `u₀ − k` at time `t`: the input for a system that is on the trajectory.
    pub fn input(&self, t: f64) -> SVector<f64, M> {
        let (k, s) = self.locate(t);
        self.nominal.input(t) - self.pushes[k] * (1.0 - s) - self.pushes[k + 1] * s
    }

    /// The input at time `t`. Nothing limits it, and angles are not wrapped.
    pub fn command(&self, t: f64, x: &SVector<f64, N>) -> SVector<f64, M> {
        self.input(t) - self.gain(t) * (x - self.nominal.state(t))
    }

    /// The cost-to-go at time `t`, as a function of `x − x₀(t)`: a cubic between two times.
    pub fn value(&self, t: f64) -> Quadratic<N> {
        let (k, s) = self.locate(t);
        let h = self.times[k + 1] - self.times[k];
        let (s2, s3) = (s * s, s * s * s);
        let zero = self.values[k].plus(&self.values[k], -1.0);
        zero.plus(&self.values[k], 2.0 * s3 - 3.0 * s2 + 1.0)
            .plus(&self.slopes[k], h * (s3 - 2.0 * s2 + s))
            .plus(&self.values[k + 1], 3.0 * s2 - 2.0 * s3)
            .plus(&self.slopes[k + 1], h * (s3 - s2))
    }

    /// The cost that is still to come from state `x` at time `t`, if the system were linear.
    pub fn cost_to_go(&self, t: f64, x: &SVector<f64, N>) -> f64 {
        self.value(t).value(&(x - self.nominal.state(t)))
    }

    /// Reads off gains at a fixed rate, for a controller on a chip.
    ///
    /// Each step gets the average of what this does at its start and its end. For a long step, that still reacts too strongly;
    /// [`Tracking::solve_sampled`] knows that the input will be held. The step is changed a bit, if needed, so that a whole
    /// number of them fits.
    ///
    /// # Panics
    ///
    /// If `step` is not above 0.
    pub fn sample(&self, step: f64) -> Schedule<N, M> {
        assert!(step > 0.0, "the step must be above 0");
        let (start, end) = (self.nominal.start(), self.nominal.end());
        let steps = ((end - start) / step).round().max(1.0) as usize;
        let step = (end - start) / steps as f64;
        let time = |k: usize| start + step * k as f64;
        Schedule {
            step,
            states: (0..=steps).map(|k| self.nominal.state(time(k))).collect(),
            inputs: (0..steps)
                .map(|k| (self.input(time(k)) + self.input(time(k + 1))) * 0.5)
                .collect(),
            gains: (0..steps)
                .map(|k| (self.gain(time(k)) + self.gain(time(k + 1))) * 0.5)
                .collect(),
        }
    }
}

/// States, inputs and gains at a fixed rate: all that a chip needs to follow a trajectory.
///
/// In step `k`, the input is `inputs[k] − gains[k] (x − states[k])`. Mind the minus: the gains inside
/// [`skeg::optimize::Plan`] have the other sign.
#[derive(Clone, Debug, PartialEq)]
pub struct Schedule<const N: usize, const M: usize> {
    /// Seconds per step.
    pub step: f64,
    /// Where the system should be at the start of each step, and at the end of the last one: one more than there are steps.
    pub states: Vec<SVector<f64, N>>,
    /// The input of each step, for a system that is where it should be.
    pub inputs: Vec<SVector<f64, M>>,
    /// `K` of each step.
    pub gains: Vec<SMatrix<f64, M, N>>,
}

impl<const N: usize, const M: usize> Schedule<N, M> {
    /// The input for state `x` at the start of step `k`. After the last step, `None`.
    pub fn command(&self, k: usize, x: &SVector<f64, N>) -> Option<SVector<f64, M>> {
        Some(self.inputs.get(k)? - self.gains.get(k)? * (x - self.states.get(k)?))
    }
}

/// The best gain and the cost-to-go for `ẋ = A x + B u`, when `duration` seconds are left.
///
/// The cost is `∫ xᵀQx + uᵀRu dt` for that time and `xᵀQ_f x` for the state at its end (`last`). For a system that does not change
/// over time, this needs no integration, and any duration costs about the same. The longer it is, the closer the result is to
/// that of [`lqr`](crate::lqr::lqr).
///
/// # Errors
///
/// [`LqrError::Cost`] if `r` is not positive or `q` or `last` is negative, and [`LqrError::NoSolution`] if the numbers overflow.
///
/// # Panics
///
/// If `duration` is negative.
pub fn finite_horizon<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    last: &SMatrix<f64, N, N>,
    duration: f64,
) -> Result<Solution<N, M>, LqrError> {
    let factor = Cholesky::new(*r).ok_or(LqrError::Cost)?;
    let input = symmetric(&(b * factor.solve(&b.transpose())));
    let span = Span::new(a, &input, q, duration).ok_or(LqrError::NoSolution)?;
    let mixed = SMatrix::<f64, N, N>::identity() + span.reach * last;
    let ahead = solve(&mixed, &span.moved).ok_or(LqrError::Cost)?;
    let cost = symmetric(&(span.cost + span.moved.transpose() * last * ahead));
    if cost.iter().all(|v| v.is_finite()) {
        Ok((factor.solve(&(b.transpose() * cost)), cost))
    } else {
        Err(LqrError::NoSolution)
    }
}

/// Brings `ẋ = A x + B u` to one state at one time, exactly, and as cheaply as possible.
///
/// The cost is `∫ xᵀQx + uᵀRu dt` until then. With `Q = 0`, it is the energy that the inputs need. (Tedrake's notes call this a final
/// boundary value problem. It is an LQR with an infinite cost of the last state.)
///
/// It is feedback: ask it again and again with the time that is left. The gains grow without limit toward the end, so stop a moment before.
///
/// ```
/// use skeg_lab_optimal::{nalgebra::{Matrix1, Matrix2, Vector2}, tracking::Arrival};
///
/// // A brick on ice: from rest to rest over 3 m in 2 s.
/// let arrival = Arrival::new(
///     &Matrix2::new(0.0, 1.0, 0.0, 0.0),
///     &Vector2::new(0.0, 1.0),
///     &Matrix2::zeros(),
///     &Matrix1::new(1.0),
/// )?;
/// let (from, to) = (Vector2::zeros(), Vector2::new(3.0, 0.0));
/// // The position is a cubic, which starts with an acceleration of 6 · 3 / 2².
/// let u = arrival.command(&from, &to, 2.0).ok_or("no time left")?;
/// assert!((u[0] - 4.5).abs() < 1e-12);
/// assert!(arrival.command(&from, &to, 0.0).is_none());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arrival<const N: usize, const M: usize> {
    a: SMatrix<f64, N, N>,
    /// `B R⁻¹ Bᵀ`.
    input: SMatrix<f64, N, N>,
    q: SMatrix<f64, N, N>,
    /// `R⁻¹ Bᵀ`.
    effect: SMatrix<f64, M, N>,
}

impl<const N: usize, const M: usize> Arrival<N, M> {
    /// For this system and cost.
    ///
    /// # Errors
    ///
    /// [`LqrError::Cost`] if `r` is not positive.
    pub fn new(
        a: &SMatrix<f64, N, N>,
        b: &SMatrix<f64, N, M>,
        q: &SMatrix<f64, N, N>,
        r: &SMatrix<f64, M, M>,
    ) -> Result<Self, LqrError> {
        let factor = Cholesky::new(*r).ok_or(LqrError::Cost)?;
        let effect = factor.solve(&b.transpose());
        Ok(Self {
            a: *a,
            input: symmetric(&(b * effect)),
            q: *q,
            effect,
        })
    }

    /// The input now, to be in `target` after `left` seconds.
    ///
    /// `None` if too little time is left, or if the inputs cannot move the system in all directions.
    pub fn command(
        &self,
        x: &SVector<f64, N>,
        target: &SVector<f64, N>,
        left: f64,
    ) -> Option<SVector<f64, M>> {
        let (span, pull) = self.pull(x, target, left)?;
        Some(-self.effect * (span.cost * x + span.moved.transpose() * pull))
    }

    /// The cost from now on. `None` as for [`command`](Self::command).
    pub fn cost(&self, x: &SVector<f64, N>, target: &SVector<f64, N>, left: f64) -> Option<f64> {
        let (span, pull) = self.pull(x, target, left)?;
        Some(x.dot(&(span.cost * x)) + (span.moved * x - target).dot(&pull))
    }

    /// How much the last state costs, if it is off: half the slope of the cost.
    fn pull(
        &self,
        x: &SVector<f64, N>,
        target: &SVector<f64, N>,
        left: f64,
    ) -> Option<(Span<N>, SVector<f64, N>)> {
        if !(left > 0.0 && left.is_finite()) {
            return None;
        }
        let span = Span::new(&self.a, &self.input, &self.q, left)?;
        // The directions differ by many powers of `left` in what they cost. Bring them to the same scale first.
        let scale = span.reach.diagonal().map(|v| 1.0 / v.sqrt());
        let scaled = SMatrix::from_fn(|i, j| scale[i] * span.reach[(i, j)] * scale[j]);
        let factor: Cholesky<f64, Const<N>> = Cholesky::new(scaled)?;
        // Otherwise it is only rounding that makes it positive.
        if factor.l().diagonal().min() < 1e-7 {
            return None;
        }
        let gap = (span.moved * x - target).component_mul(&scale);
        let pull = factor.solve(&gap).component_mul(&scale);
        pull.iter().all(|v| v.is_finite()).then_some((span, pull))
    }
}

/// What the best input does over some time, whatever comes after it.
///
/// If the slope of the cost after it is `2 y`, then `x' = F x − G y`, and the slope of the cost before it is `2 (H x + Fᵀ y)`.
#[derive(Clone, Copy)]
struct Span<const N: usize> {
    /// `F`.
    moved: SMatrix<f64, N, N>,
    /// `G`, how far the inputs can push the state for their cost.
    reach: SMatrix<f64, N, N>,
    /// `H`, the cost if what comes after it is free.
    cost: SMatrix<f64, N, N>,
}

impl<const N: usize> Span<N> {
    fn new(
        a: &SMatrix<f64, N, N>,
        input: &SMatrix<f64, N, N>,
        q: &SMatrix<f64, N, N>,
        duration: f64,
    ) -> Option<Self> {
        assert!(duration >= 0.0, "a duration cannot be negative");
        // A short time first, then twice as long until it is all.
        let size = a.norm() + (input.norm() * q.norm()).sqrt();
        let mut doublings = 0;
        let mut h = duration;
        while size * h > 0.25 {
            if doublings == 200 {
                return None;
            }
            h *= 0.5;
            doublings += 1;
        }
        // The exponential of `[A, −G; −Q, −Aᵀ] h`, block by block. The scale between state and slope does not matter for it.
        let one = SMatrix::<f64, N, N>::identity();
        let mut term = [one, SMatrix::zeros(), SMatrix::zeros(), one];
        let mut sum = term;
        for k in 1..=18 {
            let [f, g, p, s] = term;
            let part = h / f64::from(k);
            term = [
                (a * f - input * p) * part,
                (a * g - input * s) * part,
                -(q * f + a.transpose() * p) * part,
                -(q * g + a.transpose() * s) * part,
            ];
            for (sum, term) in sum.iter_mut().zip(&term) {
                *sum += term;
            }
        }
        let [_, g, p, s] = sum;
        let mut span = Self {
            moved: solve(&s, &one)?.transpose(),
            reach: symmetric(&-solve(&s.transpose(), &g.transpose())?.transpose()),
            cost: symmetric(&-solve(&s, &p)?),
        };
        for _ in 0..doublings {
            span = span.twice()?;
        }
        Some(span)
    }

    /// The same for twice the time.
    fn twice(&self) -> Option<Self> {
        let Self { moved, reach, cost } = self;
        let mixed = SMatrix::<f64, N, N>::identity() + reach * cost;
        let first = solve(&mixed, moved)?;
        let second = solve(&mixed, reach)?;
        Some(Self {
            moved: moved * first,
            reach: symmetric(&(reach + moved * second * moved.transpose())),
            cost: symmetric(&(cost + moved.transpose() * cost * first)),
        })
    }
}

/// `X` of `A X = B`.
fn solve<const N: usize, const C: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, C>,
) -> Option<SMatrix<f64, N, C>> {
    // `SMatrix::lu` needs bounds on `N` that callers would have to repeat.
    let solved = DMatrix::from_column_slice(N, N, a.as_slice())
        .lu()
        .solve(&DMatrix::from_column_slice(N, C, b.as_slice()))?;
    Some(SMatrix::from_column_slice(solved.as_slice()))
}

fn symmetric<const D: usize>(m: &SMatrix<f64, D, D>) -> SMatrix<f64, D, D> {
    (m + m.transpose()) * 0.5
}
