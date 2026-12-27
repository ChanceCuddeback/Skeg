//! Plans the motion of a system by turning it into an ordinary optimization problem.
//!
//! A trajectory has infinitely many values. These methods keep a few of them, at the *knots*, and turn "the motion
//! follows the model" into equations between neighbors:
//!
//! * [`LinearPlan`]: a linear system in discrete time. The problem is convex, so the answer is the best there
//!   is. With [`transcribe`](LinearPlan::transcribe) states and inputs are unknown (direct transcription); with
//!   [`shoot`](LinearPlan::shoot) only the inputs.
//! * [`Problem`]: any [`System`].
//!   [`collocate`](Problem::collocate) sees the state as a cubic spline and the input as straight lines, and
//!   asks that the model holds in the middle of each segment (direct collocation after Hargraves and Paris).
//!   [`transcribe`](Problem::transcribe) asks that each knot is where a simulation from the last one ends.
//!   [`shoot`](Problem::shoot) simulates everything from the start and only searches for inputs.
//!
//! ```
//! use skeg_lab_optimal::{
//!     nalgebra::{Vector1, Vector2},
//!     systems::DoubleIntegrator,
//!     transcription::{Guess, Limits, Problem},
//! };
//!
//! // Move a brick by 1 m in 1 s, from rest to rest, with the least ∫u² dt. The best force is 6 − 12 t.
//! let (from, to) = (Vector2::zeros(), Vector2::new(1.0, 0.0));
//! let mut problem = Problem::new(DoubleIntegrator, 11, (1.0, 1.0));
//! problem.start = Limits::at(from);
//! problem.end = Limits::at(to);
//! problem.cost.input = nalgebra::matrix![1.0];
//! let plan = problem.collocate(&Guess::line(from, to, 1.0))?;
//! assert!((plan.trajectory.input(0.25) - Vector1::new(3.0)).amax() < 0.1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What they cannot do
//!
//! * The cost is a quadratic function of state and input. There are limits on each state and input,
//!   but no other constraints, such as obstacles. For those, write a [`Program`] around [`Direct`].
//! * The limits hold at the knots. Between them, a state can go a little beyond.
//! * For a nonlinear system, the answer is the best one nearby. Another guess can lead to a better one.
//! * A plan is open loop. Something has to correct the errors when it is executed.

mod linear;
pub(crate) mod twice;

use nalgebra::{DMatrix, DVector, SMatrix, SVector};
use skeg::optimize::{Number, Slope};

pub use linear::{LinearAnswer, LinearPlan, Norm};

use crate::{
    System, Trajectory,
    nlp::{Entry, Optimum, Program, Range, Solver, Stuck},
    systems::{jacobian, varying},
};
use twice::{Twice, bend, seeds};

/// The lowest and the highest value of each element of a vector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits<const D: usize> {
    /// The lowest values.
    pub low: SVector<f64, D>,
    /// The highest values.
    pub high: SVector<f64, D>,
}

impl<const D: usize> Limits<D> {
    /// No limits.
    pub fn free() -> Self {
        Self::within(SVector::repeat(f64::INFINITY))
    }

    /// Exactly this value.
    pub fn at(value: SVector<f64, D>) -> Self {
        Self {
            low: value,
            high: value,
        }
    }

    /// From `-size` to `size`.
    pub fn within(size: SVector<f64, D>) -> Self {
        Self {
            low: -size,
            high: size,
        }
    }

    /// The limits of element `i`.
    fn range(&self, i: usize) -> Range {
        (self.low[i], self.high[i])
    }

    /// Both limits at once: the narrower one on each side.
    fn and(&self, other: &Self) -> Self {
        Self {
            low: self.low.sup(&other.low),
            high: self.high.inf(&other.high),
        }
    }
}

/// What a plan costs:
/// `∫ (x − goal)ᵀ Q (x − goal) + uᵀ R u dt + w T + (x(T) − goal)ᵀ F (x(T) − goal)`, without halves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost<const N: usize, const M: usize> {
    /// `goal`, the state that costs nothing.
    pub goal: SVector<f64, N>,
    /// `Q`, symmetric.
    pub state: SMatrix<f64, N, N>,
    /// `R`, symmetric.
    pub input: SMatrix<f64, M, M>,
    /// `w`, the price of a second.
    pub time: f64,
    /// `F`, symmetric.
    pub end: SMatrix<f64, N, N>,
}

impl<const N: usize, const M: usize> Default for Cost<N, M> {
    /// Everything is free.
    fn default() -> Self {
        Self {
            goal: SVector::zeros(),
            state: SMatrix::zeros(),
            input: SMatrix::zeros(),
            time: 0.0,
            end: SMatrix::zeros(),
        }
    }
}

impl<const N: usize, const M: usize> Cost<N, M> {
    /// The cost per second.
    fn rate(&self, x: &SVector<f64, N>, u: &SVector<f64, M>) -> f64 {
        let off = x - self.goal;
        off.dot(&(self.state * off)) + u.dot(&(self.input * u))
    }

    /// How the cost per second changes with state and input.
    fn rate_slopes(
        &self,
        x: &SVector<f64, N>,
        u: &SVector<f64, M>,
    ) -> (SVector<f64, N>, SVector<f64, M>) {
        (self.state * (x - self.goal) * 2.0, self.input * u * 2.0)
    }
}

/// Where the search starts: states and inputs at some times, with straight lines in between.
#[derive(Clone, Debug, PartialEq)]
pub struct Guess<const N: usize, const M: usize> {
    /// Increasing times, at least two.
    pub times: Vec<f64>,
    /// The state at each time.
    pub states: Vec<SVector<f64, N>>,
    /// The input at each time.
    pub inputs: Vec<SVector<f64, M>>,
}

impl<const N: usize, const M: usize> Guess<N, M> {
    /// Straight from one state to another, without input.
    pub fn line(from: SVector<f64, N>, to: SVector<f64, N>, duration: f64) -> Self {
        Self {
            times: vec![0.0, duration],
            states: vec![from, to],
            inputs: vec![SVector::zeros(); 2],
        }
    }

    /// How long it takes.
    fn duration(&self) -> f64 {
        self.times[self.times.len() - 1] - self.times[0]
    }

    /// State and input after this part of the duration, from 0 to 1.
    fn at(&self, part: f64) -> (SVector<f64, N>, SVector<f64, M>) {
        let t = self.times[0] + part * self.duration();
        let after = self.times.partition_point(|&other| other <= t);
        let k = after.clamp(1, self.times.len() - 1) - 1;
        let s = (t - self.times[k]) / (self.times[k + 1] - self.times[k]);
        let s = s.clamp(0.0, 1.0);
        (
            self.states[k] * (1.0 - s) + self.states[k + 1] * s,
            self.inputs[k] * (1.0 - s) + self.inputs[k + 1] * s,
        )
    }
}

impl<const N: usize, const M: usize> From<&Trajectory<N, M>> for Guess<N, M> {
    /// Its knots. Use a mesh that contains them, or enough of them, to keep the curves between them.
    fn from(trajectory: &Trajectory<N, M>) -> Self {
        Self {
            times: trajectory.times.clone(),
            states: trajectory.states.clone(),
            inputs: trajectory.inputs.clone(),
        }
    }
}

/// How two neighboring knots depend on each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// The state is a cubic whose slope at both ends and in the middle is what the model says, while the
    /// input is a straight line (Hermite–Simpson). The error of a segment falls with the fifth power of its length.
    Collocation,
    /// The next state is one step of the classic Runge–Kutta method away, with a constant input.
    Simulation,
}

/// A motion to find: the system, what it may do, and what that costs.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem<S, const N: usize, const M: usize> {
    /// The model.
    pub system: S,
    /// When each knot is, as a part of the duration: increasing from 0 to 1.
    pub mesh: Vec<f64>,
    /// The shortest and the longest duration in seconds. Equal if it is given.
    pub duration: Range,
    /// Limits of the first state.
    pub start: Limits<N>,
    /// Limits of the last state.
    pub end: Limits<N>,
    /// Limits of the state at each knot.
    pub state: Limits<N>,
    /// Limits of the input at each knot.
    pub input: Limits<M>,
    /// What to keep small.
    pub cost: Cost<N, M>,
    /// The solver.
    pub solver: Solver,
}

/// A motion that no small change improves.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan<const N: usize, const M: usize> {
    /// The motion. After [`Problem::transcribe`] and [`Problem::shoot`], each input holds until the
    /// next knot, and the last one means nothing.
    pub trajectory: Trajectory<N, M>,
    /// What it costs.
    pub cost: f64,
    /// How much the cost would rise with each state, for each segment (the costate or adjoint of Pontryagin's
    /// principle). After collocation, that is at the middle of the segment, otherwise at its end.
    pub costates: Vec<SVector<f64, N>>,
    /// What the solver says about it, in the order of [`Direct`].
    pub optimum: Optimum,
}

impl<S: System<N, M>, const N: usize, const M: usize> Problem<S, N, M> {
    /// A problem with evenly spaced knots, no other limits, and no cost.
    ///
    /// # Panics
    ///
    /// If there are fewer than two knots, or the duration is not positive.
    pub fn new(system: S, knots: usize, duration: Range) -> Self {
        assert!(knots >= 2, "needs a start and an end");
        assert!(
            0.0 < duration.0 && duration.0 <= duration.1,
            "the duration must be positive"
        );
        let segments = (knots - 1) as f64;
        Self {
            system,
            mesh: (0..knots).map(|k| k as f64 / segments).collect(),
            duration,
            start: Limits::free(),
            end: Limits::free(),
            state: Limits::free(),
            input: Limits::free(),
            cost: Cost::default(),
            solver: Solver::default(),
        }
    }

    /// The optimization problem behind [`collocate`](Self::collocate) and [`transcribe`](Self::transcribe), for other solvers.
    ///
    /// # Panics
    ///
    /// If the mesh does not increase from 0 to 1.
    pub fn direct(&self, rule: Rule) -> Direct<'_, S, N, M> {
        assert!(
            self.mesh.len() >= 2
                && self.mesh.windows(2).all(|m| m[0] < m[1])
                && self.mesh[0].abs() < 1e-12
                && (self.mesh[self.mesh.len() - 1] - 1.0).abs() < 1e-12,
            "the mesh must increase from 0 to 1"
        );
        Direct {
            problem: self,
            rule,
        }
    }

    /// Direct collocation, with states and inputs at all knots and the duration as unknowns.
    ///
    /// The running cost is summed by the trapezoidal rule, as in Drake.
    ///
    /// # Errors
    ///
    /// [`Stuck`] if the solver finds no minimum.
    ///
    /// # Panics
    ///
    /// If the mesh does not increase from 0 to 1.
    pub fn collocate(&self, guess: &Guess<N, M>) -> Result<Plan<N, M>, Stuck> {
        self.direct(Rule::Collocation).solve(guess)
    }

    /// Direct transcription, with the same unknowns, but inputs that hold until the next knot.
    ///
    /// # Errors
    ///
    /// [`Stuck`] if the solver finds no minimum.
    ///
    /// # Panics
    ///
    /// If the mesh does not increase from 0 to 1.
    pub fn transcribe(&self, guess: &Guess<N, M>) -> Result<Plan<N, M>, Stuck> {
        self.direct(Rule::Simulation).solve(guess)
    }

    /// Direct shooting, with only the inputs as unknowns. Its answer is that of [`transcribe`](Self::transcribe), if
    /// both find the same minimum.
    ///
    /// The curvature is not known here, so the solver learns it. For an unstable system or a long
    /// plan, small changes of the first inputs have huge effects, and this fails where the others work.
    ///
    /// # Errors
    ///
    /// [`Stuck`] if the solver finds no minimum.
    ///
    /// # Panics
    ///
    /// As [`Shooting::new`].
    pub fn shoot(&self, guess: &Guess<N, M>) -> Result<Plan<N, M>, Stuck> {
        Shooting::new(self).solve(guess)
    }

    /// Collocates, adds knots where the error between them is above `tolerance`, and starts over from the last
    /// answer, until there are none or `rounds` are over.
    ///
    /// The plan then has more knots than the mesh of `self`. See [`segment_errors`] for the error.
    ///
    /// # Errors
    ///
    /// [`Stuck`] if the solver finds no minimum on one of the meshes.
    ///
    /// # Panics
    ///
    /// If the mesh does not increase from 0 to 1.
    pub fn refine(
        mut self,
        guess: &Guess<N, M>,
        tolerance: f64,
        rounds: usize,
    ) -> Result<Plan<N, M>, Stuck> {
        let mut plan = self.collocate(guess)?;
        for _ in 0..rounds {
            let errors = segment_errors(&self.system, &plan.trajectory);
            if errors.iter().all(|&error| error <= tolerance) {
                break;
            }
            let mut mesh = vec![0.0];
            for (ends, error) in self.mesh.windows(2).zip(errors) {
                // It falls with the fourth power of the length or faster.
                let parts = (error / tolerance).powf(0.25).ceil().clamp(1.0, 4.0) as usize;
                mesh.extend(
                    (1..parts)
                        .map(|part| ends[0] + (ends[1] - ends[0]) * part as f64 / parts as f64),
                );
                mesh.push(ends[1]);
            }
            let times = mesh.iter().map(|part| part * plan.trajectory.end());
            let guess = Guess {
                states: times.clone().map(|t| plan.trajectory.state(t)).collect(),
                inputs: times.clone().map(|t| plan.trajectory.input(t)).collect(),
                times: times.collect(),
            };
            self.mesh = mesh;
            plan = self.collocate(&guess)?;
        }
        Ok(plan)
    }
}

/// How far the state would drift in each segment if its slope were wrong by what the cubic says it is:
/// `∫ |ẋ(t) − f(x(t), u(t))| dt`, for the worst element. (After Betts.)
///
/// At the knots and in the middle of each segment, collocation makes this difference 0. Here it is looked at in between.
pub fn segment_errors<const N: usize, const M: usize>(
    system: &impl System<N, M>,
    trajectory: &Trajectory<N, M>,
) -> Vec<f64> {
    const PARTS: usize = 12;
    (0..trajectory.times.len() - 1)
        .map(|k| {
            let h = trajectory.times[k + 1] - trajectory.times[k];
            let mean = (trajectory.states[k + 1] - trajectory.states[k]) / h;
            let mut sum = SVector::<f64, N>::zeros();
            for i in 0..=PARTS {
                let s = i as f64 / PARTS as f64;
                let t = trajectory.times[k] + s * h;
                let slope = mean * (6.0 * s * (1.0 - s))
                    + trajectory.rates[k] * ((1.0 - s) * (1.0 - 3.0 * s))
                    + trajectory.rates[k + 1] * (s * (3.0 * s - 2.0));
                let (x, u) = (trajectory.state(t), trajectory.input(t));
                // Simpson's weights.
                let weight = match i {
                    0 | PARTS => 1.0,
                    i if i % 2 == 1 => 4.0,
                    _ => 2.0,
                };
                sum += (slope - system.f(&x, &u)).abs() * weight;
            }
            sum.max() * h / (3 * PARTS) as f64
        })
        .collect()
}

/// The knots of a [`Problem`] as one long vector: state and input of the first, of the second, and so on, and the
/// duration last. The constraints are the `N` equations of each segment, `x₁ − x₀ − … = 0`.
#[derive(Clone, Copy, Debug)]
pub struct Direct<'a, S, const N: usize, const M: usize> {
    problem: &'a Problem<S, N, M>,
    rule: Rule,
}

/// The model at one point: how fast the state changes, and how that changes with state and input.
struct Local<const N: usize, const M: usize> {
    f: SVector<f64, N>,
    a: SMatrix<f64, N, N>,
    b: SMatrix<f64, N, M>,
}

/// One segment: the length of its step and what it starts and ends with.
struct Segment<const N: usize, const M: usize> {
    h: f64,
    x: [SVector<f64, N>; 2],
    u: [SVector<f64, M>; 2],
}

impl<S: System<N, M>, const N: usize, const M: usize> Direct<'_, S, N, M> {
    /// State and input of a knot.
    const SIZE: usize = N + M;

    fn knots(&self) -> usize {
        self.problem.mesh.len()
    }

    /// Where the duration is.
    fn last(&self) -> usize {
        self.knots() * Self::SIZE
    }

    /// The unknowns of a guess.
    pub fn pack(&self, guess: &Guess<N, M>) -> DVector<f64> {
        let mut z = DVector::zeros(self.last() + 1);
        for (k, &part) in self.problem.mesh.iter().enumerate() {
            let (x, u) = guess.at(part);
            z.fixed_rows_mut::<N>(k * Self::SIZE).copy_from(&x);
            z.fixed_rows_mut::<M>(k * Self::SIZE + N).copy_from(&u);
        }
        z[self.last()] = guess.duration();
        z
    }

    /// State and input of knot `k`.
    pub fn knot(&self, z: &DVector<f64>, k: usize) -> (SVector<f64, N>, SVector<f64, M>) {
        (
            z.fixed_rows::<N>(k * Self::SIZE).into_owned(),
            z.fixed_rows::<M>(k * Self::SIZE + N).into_owned(),
        )
    }

    fn segment(&self, z: &DVector<f64>, k: usize) -> Segment<N, M> {
        let ((x0, u0), (x1, u1)) = (self.knot(z, k), self.knot(z, k + 1));
        Segment {
            h: z[self.last()] * self.part(k),
            x: [x0, x1],
            u: [u0, u1],
        }
    }

    /// The part of the duration that segment `k` takes.
    fn part(&self, k: usize) -> f64 {
        self.problem.mesh[k + 1] - self.problem.mesh[k]
    }

    /// The part of the duration that the cost per second of knot `k` counts for.
    fn share(&self, k: usize) -> f64 {
        let after = if k + 1 < self.knots() {
            self.part(k)
        } else {
            0.0
        };
        let before = if k > 0 { self.part(k - 1) } else { 0.0 };
        match self.rule {
            Rule::Collocation => 0.5 * (before + after),
            Rule::Simulation => after,
        }
    }

    fn solve(&self, guess: &Guess<N, M>) -> Result<Plan<N, M>, Stuck> {
        let optimum = self.problem.solver.solve(self, &self.pack(guess))?;
        let z = &optimum.x;
        let (states, inputs) = (0..self.knots()).map(|k| self.knot(z, k)).unzip();
        let duration = z[self.last()];
        let times = self.problem.mesh.iter().map(|part| part * duration);
        Ok(Plan {
            trajectory: Trajectory::new(&self.problem.system, times.collect(), states, inputs),
            cost: optimum.cost,
            costates: (0..self.knots() - 1)
                .map(|k| -optimum.multipliers.fixed_rows::<N>(k * N).into_owned())
                .collect(),
            optimum,
        })
    }

    fn local(&self, x: &SVector<f64, N>, u: &SVector<f64, M>) -> Local<N, M> {
        let (a, b) = self.problem.system.jacobians(x, u);
        Local {
            f: self.problem.system.f(x, u),
            a,
            b,
        }
    }

    /// State and input in the middle of a segment.
    fn middle(
        segment: &Segment<N, M>,
        f0: &SVector<f64, N>,
        f1: &SVector<f64, N>,
    ) -> (SVector<f64, N>, SVector<f64, M>) {
        let Segment { h, x, u } = segment;
        (
            (x[0] + x[1]) * 0.5 + (f0 - f1) * (h / 8.0),
            (u[0] + u[1]) * 0.5,
        )
    }

    fn defect(&self, segment: &Segment<N, M>) -> SVector<f64, N> {
        let Segment { h, x, u } = segment;
        let system = &self.problem.system;
        match self.rule {
            Rule::Collocation => {
                let (f0, f1) = (system.f(&x[0], &u[0]), system.f(&x[1], &u[1]));
                let (xc, uc) = Self::middle(segment, &f0, &f1);
                x[1] - x[0] - (f0 + system.f(&xc, &uc) * 4.0 + f1) * (h / 6.0)
            }
            Rule::Simulation => x[1] - runge_kutta(system, &x[0], &u[0], *h),
        }
    }

    /// How the defect changes with first state and input, second state and input, and the length of the step.
    fn defect_slopes(&self, segment: &Segment<N, M>) -> DMatrix<f64> {
        let Segment { h, x, u } = segment;
        let mut all = DMatrix::zeros(N, 2 * Self::SIZE + 1);
        let last = 2 * Self::SIZE;
        match self.rule {
            Rule::Collocation => {
                let ends = [self.local(&x[0], &u[0]), self.local(&x[1], &u[1])];
                let (xc, uc) = Self::middle(segment, &ends[0].f, &ends[1].f);
                let center = self.local(&xc, &uc);
                for (end, (local, sign)) in ends.iter().zip([1.0, -1.0]).enumerate() {
                    let at = end * Self::SIZE;
                    let by_x = local.a * (-h / 6.0)
                        - center.a
                            * (SMatrix::identity() * 0.5 + local.a * (sign * h / 8.0))
                            * (2.0 * h / 3.0)
                        - SMatrix::identity() * sign;
                    let by_u = local.b * (-h / 6.0)
                        - (center.a * local.b * (sign * h / 8.0) + center.b * 0.5)
                            * (2.0 * h / 3.0);
                    all.view_mut((0, at), (N, N)).copy_from(&by_x);
                    all.view_mut((0, at + N), (N, M)).copy_from(&by_u);
                }
                let by_h = -(ends[0].f + center.f * 4.0 + ends[1].f) / 6.0
                    - center.a * (ends[0].f - ends[1].f) * (h / 12.0);
                all.view_mut((0, last), (N, 1)).copy_from(&by_h);
            }
            Rule::Simulation => {
                let system = &self.problem.system;
                let (a, b) = step_slopes(system, &x[0], &u[0], *h);
                let [slow] = Slope::<f64, 1>::inputs([*h]);
                let by_h = jacobian(&runge_kutta(
                    system,
                    &x[0].map(Slope::from),
                    &u[0].map(Slope::from),
                    slow,
                ));
                all.view_mut((0, 0), (N, N)).copy_from(&-a);
                all.view_mut((0, N), (N, M)).copy_from(&-b);
                all.view_mut((0, Self::SIZE), (N, N))
                    .copy_from(&SMatrix::<f64, N, N>::identity());
                all.view_mut((0, last), (N, 1)).copy_from(&-by_h);
            }
        }
        all
    }

    /// The second derivatives of `yᵀ f` at a point, by state and input.
    fn rates_bend(
        &self,
        x: &SVector<f64, N>,
        u: &SVector<f64, M>,
        y: &SVector<f64, N>,
    ) -> DMatrix<f64> {
        let system = &self.problem.system;
        let mut all = DMatrix::zeros(Self::SIZE, Self::SIZE);
        let xx = system.rates::<f64, Twice<N, N>>(&seeds(x, true, true), &u.map(Into::into));
        let xu = system.rates::<f64, Twice<N, M>>(&seeds(x, true, false), &seeds(u, false, true));
        let uu = system.rates::<f64, Twice<M, M>>(&x.map(Into::into), &seeds(u, true, true));
        let xu = bend(&xu, y);
        all.view_mut((0, 0), (N, N)).copy_from(&bend(&xx, y));
        all.view_mut((0, N), (N, M)).copy_from(&xu);
        all.view_mut((N, 0), (M, N)).copy_from(&xu.transpose());
        all.view_mut((N, N), (M, M)).copy_from(&bend(&uu, y));
        all
    }

    /// The second derivatives of `yᵀ defect`, in the order of [`defect_slopes`](Self::defect_slopes).
    fn defect_bend(&self, segment: &Segment<N, M>, y: &SVector<f64, N>) -> DMatrix<f64> {
        let Segment { h, x, u } = segment;
        let (size, last) = (Self::SIZE, 2 * Self::SIZE);
        let mut all = DMatrix::zeros(last + 1, last + 1);
        match self.rule {
            Rule::Collocation => {
                let ends = [self.local(&x[0], &u[0]), self.local(&x[1], &u[1])];
                let (xc, uc) = Self::middle(segment, &ends[0].f, &ends[1].f);
                let center = self.local(&xc, &uc);
                // How much state and input in the middle pull, and how they depend on the unknowns.
                let (pull, push) = (center.a.tr_mul(y), center.b.tr_mul(y));
                let mut middle = DMatrix::zeros(size, last + 1);
                let mut by_h = DVector::zeros(last + 1);
                for (end, (local, sign)) in ends.iter().zip([1.0, -1.0]).enumerate() {
                    let at = end * size;
                    let xx = SMatrix::<f64, N, N>::identity() * 0.5 + local.a * (sign * h / 8.0);
                    let xu = local.b * (sign * h / 8.0);
                    middle.view_mut((0, at), (N, N)).copy_from(&xx);
                    middle.view_mut((0, at + N), (N, M)).copy_from(&xu);
                    middle.view_mut((N, at + N), (M, M)).fill_diagonal(0.5);
                    // The model at the ends counts directly and through the middle.
                    let through = y * (-h / 6.0) - pull * (sign * h * h / 12.0);
                    let own = self.rates_bend(&x[end], &u[end], &through);
                    all.view_mut((at, at), (size, size)).copy_from(&own);
                    let turn = y * (-1.0 / 6.0) - pull * (sign * h / 12.0);
                    by_h.rows_mut(at, N).copy_from(&local.a.tr_mul(&turn));
                    by_h.rows_mut(at + N, M).copy_from(&local.b.tr_mul(&turn));
                }
                let speed = (ends[0].f - ends[1].f) / 8.0;
                middle.view_mut((0, last), (N, 1)).copy_from(&speed);
                let own = self.rates_bend(&xc, &uc, y);
                all -= middle.tr_mul(&(own * &middle)) * (2.0 * h / 3.0);
                let mut both = DVector::zeros(size);
                both.rows_mut(0, N).copy_from(&pull);
                both.rows_mut(N, M).copy_from(&push);
                by_h -= middle.tr_mul(&both) * (2.0 / 3.0);
                for i in 0..=last {
                    all[(i, last)] += by_h[i];
                    all[(last, i)] += by_h[i];
                }
            }
            Rule::Simulation => {
                let system = &self.problem.system;
                let hs = nalgebra::Vector1::new(*h);
                let (x, u, y) = (&x[0], &u[0], -y);
                let mut put = |row: usize, column: usize, block: DMatrix<f64>| {
                    let (rows, columns) = block.shape();
                    all.view_mut((column, row), (columns, rows))
                        .copy_from(&block.transpose());
                    all.view_mut((row, column), (rows, columns))
                        .copy_from(&block);
                };
                let (no, row, column, both) =
                    ((false, false), (true, false), (false, true), (true, true));
                put(
                    0,
                    0,
                    step_bend::<N, N, S, N, M>(system, (x, both), (u, no), (&hs, no), &y),
                );
                put(
                    0,
                    N,
                    step_bend::<N, M, S, N, M>(system, (x, row), (u, column), (&hs, no), &y),
                );
                put(
                    N,
                    N,
                    step_bend::<M, M, S, N, M>(system, (x, no), (u, both), (&hs, no), &y),
                );
                put(
                    0,
                    last,
                    step_bend::<N, 1, S, N, M>(system, (x, row), (u, no), (&hs, column), &y),
                );
                put(
                    N,
                    last,
                    step_bend::<M, 1, S, N, M>(system, (x, no), (u, row), (&hs, column), &y),
                );
                put(
                    last,
                    last,
                    step_bend::<1, 1, S, N, M>(system, (x, no), (u, no), (&hs, both), &y),
                );
            }
        }
        all
    }

    /// Where the unknowns of segment `k` are among all.
    fn place(&self, k: usize, i: usize) -> usize {
        if i < 2 * Self::SIZE {
            k * Self::SIZE + i
        } else {
            self.last()
        }
    }
}

impl<S: System<N, M>, const N: usize, const M: usize> Program for Direct<'_, S, N, M> {
    fn limits(&self) -> Vec<Range> {
        let problem = self.problem;
        let knots = self.knots();
        let mut limits = Vec::with_capacity(self.last() + 1);
        for k in 0..knots {
            let mut state = problem.state;
            if k == 0 {
                state = state.and(&problem.start);
            }
            if k == knots - 1 {
                state = state.and(&problem.end);
            }
            limits.extend((0..N).map(|i| state.range(i)));
            // The last input holds for no time at all.
            let is_idle = self.rule == Rule::Simulation && k == knots - 1;
            limits.extend((0..M).map(|i| {
                let range = problem.input.range(i);
                let rest = 0.0_f64.max(range.0).min(range.1);
                if is_idle { (rest, rest) } else { range }
            }));
        }
        limits.push(problem.duration);
        limits
    }

    fn targets(&self) -> Vec<Range> {
        vec![(0.0, 0.0); (self.knots() - 1) * N]
    }

    fn cost(&self, z: &DVector<f64>) -> f64 {
        let cost = &self.problem.cost;
        let duration = z[self.last()];
        let running: f64 = (0..self.knots())
            .map(|k| {
                let (x, u) = self.knot(z, k);
                self.share(k) * cost.rate(&x, &u)
            })
            .sum();
        let off = self.knot(z, self.knots() - 1).0 - cost.goal;
        duration * (running + cost.time) + off.dot(&(cost.end * off))
    }

    fn gradient(&self, z: &DVector<f64>) -> DVector<f64> {
        let cost = &self.problem.cost;
        let duration = z[self.last()];
        let mut slope = DVector::zeros(z.len());
        slope[self.last()] = cost.time;
        for k in 0..self.knots() {
            let (x, u) = self.knot(z, k);
            let (by_x, by_u) = cost.rate_slopes(&x, &u);
            let share = self.share(k);
            slope[self.last()] += share * cost.rate(&x, &u);
            slope
                .fixed_rows_mut::<N>(k * Self::SIZE)
                .copy_from(&(by_x * (share * duration)));
            slope
                .fixed_rows_mut::<M>(k * Self::SIZE + N)
                .copy_from(&(by_u * (share * duration)));
        }
        let end = self.knots() - 1;
        let off = self.knot(z, end).0 - cost.goal;
        let mut last = slope.fixed_rows_mut::<N>(end * Self::SIZE);
        last += cost.end * off * 2.0;
        slope
    }

    fn constraints(&self, z: &DVector<f64>) -> DVector<f64> {
        let mut defects = DVector::zeros((self.knots() - 1) * N);
        for k in 0..self.knots() - 1 {
            let defect = self.defect(&self.segment(z, k));
            defects.fixed_rows_mut::<N>(k * N).copy_from(&defect);
        }
        defects
    }

    fn jacobian(&self, z: &DVector<f64>) -> Vec<Entry> {
        let mut entries = Vec::new();
        for k in 0..self.knots() - 1 {
            let slopes = self.defect_slopes(&self.segment(z, k));
            for i in 0..slopes.ncols() {
                let factor = if i == 2 * Self::SIZE {
                    self.part(k)
                } else {
                    1.0
                };
                entries.extend(
                    (0..N).map(|row| (k * N + row, self.place(k, i), factor * slopes[(row, i)])),
                );
            }
        }
        entries
    }

    fn curvature(&self, z: &DVector<f64>, y: &DVector<f64>) -> Option<Vec<Entry>> {
        let cost = &self.problem.cost;
        let (duration, last) = (z[self.last()], self.last());
        let mut entries = Vec::new();
        for k in 0..self.knots() {
            let (x, u) = self.knot(z, k);
            let (by_x, by_u) = cost.rate_slopes(&x, &u);
            let share = self.share(k);
            let at = k * Self::SIZE;
            let end = if k == self.knots() - 1 { 2.0 } else { 0.0 };
            for i in 0..N {
                entries.extend((0..=i).map(|j| {
                    let value = 2.0 * share * duration * cost.state[(i, j)];
                    (at + i, at + j, value + end * cost.end[(i, j)])
                }));
                entries.push((last, at + i, share * by_x[i]));
            }
            for i in 0..M {
                entries.extend((0..=i).map(|j| {
                    let value = 2.0 * share * duration * cost.input[(i, j)];
                    (at + N + i, at + N + j, value)
                }));
                entries.push((last, at + N + i, share * by_u[i]));
            }
        }
        for k in 0..self.knots() - 1 {
            let y = y.fixed_rows::<N>(k * N).into_owned();
            let bend = self.defect_bend(&self.segment(z, k), &y);
            let factor = |i| {
                if i == 2 * Self::SIZE {
                    self.part(k)
                } else {
                    1.0
                }
            };
            for i in 0..bend.nrows() {
                entries.extend((0..=i).map(|j| {
                    let value = factor(i) * factor(j) * bend[(i, j)];
                    (self.place(k, i), self.place(k, j), value)
                }));
            }
        }
        Some(entries)
    }
}

/// One step of the classic Runge–Kutta method, whose length may be an unknown.
fn runge_kutta<S: System<N, M>, T: Number<f64>, const N: usize, const M: usize>(
    system: &S,
    x: &SVector<T, N>,
    u: &SVector<T, M>,
    h: T,
) -> SVector<T, N> {
    let times = |rates: SVector<T, N>, factor: T| rates.map(|rate| rate * factor);
    let half = h * 0.5;
    let k1 = system.rates::<f64, T>(x, u);
    let k2 = system.rates::<f64, T>(&(x + times(k1, half)), u);
    let k3 = system.rates::<f64, T>(&(x + times(k2, half)), u);
    let k4 = system.rates::<f64, T>(&(x + times(k3, h)), u);
    x + times(k1 + times(k2 + k3, T::constant(2.0)) + k4, h / 6.0)
}

/// How the end of a step changes with its state and input.
fn step_slopes<S: System<N, M>, const N: usize, const M: usize>(
    system: &S,
    x: &SVector<f64, N>,
    u: &SVector<f64, M>,
    h: f64,
) -> (SMatrix<f64, N, N>, SMatrix<f64, N, M>) {
    let by_x = runge_kutta(system, &varying(x), &u.map(Slope::<f64, N>::from), h.into());
    let by_u = runge_kutta(system, &x.map(Slope::<f64, M>::from), &varying(u), h.into());
    (jacobian(&by_x), jacobian(&by_u))
}

/// Whether something counts as the first and as the second inputs of [`Twice`].
type Roles = (bool, bool);

/// The second derivatives of `yᵀ x₁` for one step, by the values with the first role and those with the second.
fn step_bend<const P: usize, const Q: usize, S: System<N, M>, const N: usize, const M: usize>(
    system: &S,
    (x, x_roles): (&SVector<f64, N>, Roles),
    (u, u_roles): (&SVector<f64, M>, Roles),
    (h, h_roles): (&SVector<f64, 1>, Roles),
    y: &SVector<f64, N>,
) -> DMatrix<f64> {
    let next = runge_kutta::<S, Twice<P, Q>, N, M>(
        system,
        &seeds(x, x_roles.0, x_roles.1),
        &seeds(u, u_roles.0, u_roles.1),
        seeds(h, h_roles.0, h_roles.1)[0],
    );
    let block = bend(&next, y);
    DMatrix::from_column_slice(P, Q, block.as_slice())
}

/// A [`Problem`] in which only the inputs are unknown: those of the first segment, of the second, and so on.
/// The constraints are the limits of the last state, one for each element that has any.
#[derive(Clone, Copy, Debug)]
pub struct Shooting<'a, S, const N: usize, const M: usize> {
    problem: &'a Problem<S, N, M>,
}

/// What one simulation and one sweep back tell about a series of inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct Sweep<const N: usize> {
    /// The state at each knot.
    pub states: Vec<SVector<f64, N>>,
    /// What the motion costs.
    pub cost: f64,
    /// How the cost changes with each input.
    pub gradient: DVector<f64>,
    /// How the cost changes with the state at the end of each segment.
    pub costates: Vec<SVector<f64, N>>,
}

impl<'a, S: System<N, M>, const N: usize, const M: usize> Shooting<'a, S, N, M> {
    /// The optimization problem behind [`Problem::shoot`], for other solvers.
    ///
    /// # Panics
    ///
    /// If the start or the duration is not given, or if there are limits for the states in between. Direct
    /// transcription can do all that.
    pub fn new(problem: &'a Problem<S, N, M>) -> Self {
        let is_given = |(low, high): Range| low >= high;
        assert!(
            is_given(problem.duration) && (0..N).all(|i| is_given(problem.start.range(i))),
            "shooting needs a given start and duration"
        );
        assert!(
            problem.state == Limits::free(),
            "shooting cannot limit the states in between"
        );
        Self { problem }
    }

    fn segments(&self) -> usize {
        self.problem.mesh.len() - 1
    }

    fn length(&self, k: usize) -> f64 {
        self.problem.duration.0 * (self.problem.mesh[k + 1] - self.problem.mesh[k])
    }

    fn input(inputs: &DVector<f64>, k: usize) -> SVector<f64, M> {
        inputs.fixed_rows::<M>(k * M).into_owned()
    }

    /// The state at each knot.
    pub fn states(&self, inputs: &DVector<f64>) -> Vec<SVector<f64, N>> {
        let mut x = self.problem.start.low;
        let mut states = vec![x];
        for k in 0..self.segments() {
            let u = Self::input(inputs, k);
            x = runge_kutta(&self.problem.system, &x, &u, self.length(k));
            states.push(x);
        }
        states
    }

    /// How the end of each step changes with its state and input.
    fn slopes(
        &self,
        states: &[SVector<f64, N>],
        inputs: &DVector<f64>,
    ) -> Vec<(SMatrix<f64, N, N>, SMatrix<f64, N, M>)> {
        (0..self.segments())
            .map(|k| {
                let u = Self::input(inputs, k);
                step_slopes(&self.problem.system, &states[k], &u, self.length(k))
            })
            .collect()
    }

    /// Simulates forward, and then finds all slopes of the cost in one sweep back (the adjoint method, also known as
    /// backpropagation).
    ///
    /// That takes about as long as a few simulations, however many inputs there are.
    pub fn sweep(&self, inputs: &DVector<f64>) -> Sweep<N> {
        let cost = &self.problem.cost;
        let states = self.states(inputs);
        let slopes = self.slopes(&states, inputs);
        let off = states[self.segments()] - cost.goal;
        let mut total = cost.time * self.problem.duration.0 + off.dot(&(cost.end * off));
        let mut costate = cost.end * off * 2.0;
        let mut costates = vec![costate; self.segments()];
        let mut gradient = DVector::zeros(inputs.len());
        for k in (0..self.segments()).rev() {
            costates[k] = costate;
            let (h, u) = (self.length(k), Self::input(inputs, k));
            let (by_x, by_u) = cost.rate_slopes(&states[k], &u);
            let (a, b) = &slopes[k];
            total += h * cost.rate(&states[k], &u);
            gradient
                .fixed_rows_mut::<M>(k * M)
                .copy_from(&(by_u * h + b.tr_mul(&costate)));
            costate = by_x * h + a.tr_mul(&costate);
        }
        Sweep {
            states,
            cost: total,
            gradient,
            costates,
        }
    }

    /// The elements of the last state that have limits.
    fn limited(&self) -> Vec<usize> {
        (0..N)
            .filter(|&i| {
                let (low, high) = self.problem.end.range(i);
                low.is_finite() || high.is_finite()
            })
            .collect()
    }

    fn solve(&self, guess: &Guess<N, M>) -> Result<Plan<N, M>, Stuck> {
        let problem = self.problem;
        let mut start = DVector::zeros(self.segments() * M);
        for k in 0..self.segments() {
            start
                .fixed_rows_mut::<M>(k * M)
                .copy_from(&guess.at(problem.mesh[k]).1);
        }
        let optimum = problem.solver.solve(self, &start)?;
        let sweep = self.sweep(&optimum.x);
        // The forces that hold the end add to the costate, and the sweep back carries them along.
        let mut costates = sweep.costates;
        let mut force = SVector::<f64, N>::zeros();
        for (&i, y) in self.limited().iter().zip(optimum.multipliers.iter()) {
            force[i] = *y;
        }
        let slopes = self.slopes(&sweep.states, &optimum.x);
        for k in (0..self.segments()).rev() {
            costates[k] += force;
            force = slopes[k].0.tr_mul(&force);
        }
        let mut inputs: Vec<_> = (0..self.segments())
            .map(|k| Self::input(&optimum.x, k))
            .collect();
        inputs.push(SVector::zeros());
        let times = problem.mesh.iter().map(|part| part * problem.duration.0);
        Ok(Plan {
            trajectory: Trajectory::new(&problem.system, times.collect(), sweep.states, inputs),
            cost: optimum.cost,
            costates,
            optimum,
        })
    }
}

impl<S: System<N, M>, const N: usize, const M: usize> Program for Shooting<'_, S, N, M> {
    fn limits(&self) -> Vec<Range> {
        let input = &self.problem.input;
        (0..self.segments() * M)
            .map(|i| input.range(i % M))
            .collect()
    }

    fn targets(&self) -> Vec<Range> {
        let end = &self.problem.end;
        self.limited().iter().map(|&i| end.range(i)).collect()
    }

    fn cost(&self, inputs: &DVector<f64>) -> f64 {
        let cost = &self.problem.cost;
        let states = self.states(inputs);
        let running: f64 = (0..self.segments())
            .map(|k| self.length(k) * cost.rate(&states[k], &Self::input(inputs, k)))
            .sum();
        let off = states[self.segments()] - cost.goal;
        running + cost.time * self.problem.duration.0 + off.dot(&(cost.end * off))
    }

    fn gradient(&self, inputs: &DVector<f64>) -> DVector<f64> {
        self.sweep(inputs).gradient
    }

    fn constraints(&self, inputs: &DVector<f64>) -> DVector<f64> {
        let end = self.states(inputs)[self.segments()];
        DVector::from_iterator(self.limited().len(), self.limited().iter().map(|&i| end[i]))
    }

    fn jacobian(&self, inputs: &DVector<f64>) -> Vec<Entry> {
        let slopes = self.slopes(&self.states(inputs), inputs);
        // One sweep back for all limited elements together.
        let mut back = SMatrix::<f64, N, N>::identity();
        let mut entries = Vec::new();
        for (k, (a, b)) in slopes.iter().enumerate().rev() {
            let by_u = back * b;
            for (row, &i) in self.limited().iter().enumerate() {
                entries.extend((0..M).map(|j| (row, k * M + j, by_u[(i, j)])));
            }
            back *= a;
        }
        entries
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Vector1, Vector2, Vector4, matrix};
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;
    use crate::{
        nlp::residuals,
        systems::{Acrobot, DoubleIntegrator, Pendulum},
    };

    /// Compares all derivatives with small differences at a random point.
    fn check_derivatives(program: &impl Program, unknowns: usize, seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut x = DVector::from_fn(unknowns, |_, _| rng.random_range(-1.5..1.5));
        x[unknowns - 1] = 1.3;
        let y = DVector::from_fn(program.targets().len(), |_, _| rng.random_range(-1.0..1.0));
        let slope = |x: &DVector<f64>| {
            let mut slope = program.gradient(x);
            for (row, j, value) in program.jacobian(x) {
                slope[j] += value * y[row];
            }
            slope
        };
        let along = |x: &DVector<f64>| program.cost(x) + program.constraints(x).dot(&y);
        let exact = slope(&x);
        let mut bend = DMatrix::zeros(unknowns, unknowns);
        let curvature = program.curvature(&x, &y);
        let has_curvature = curvature.is_some();
        for (i, j, value) in curvature.unwrap_or_default() {
            assert!(i >= j, "below the diagonal");
            bend[(i, j)] += value;
            if i != j {
                bend[(j, i)] += value;
            }
        }
        for j in 0..unknowns {
            let (mut up, mut down) = (x.clone(), x.clone());
            up[j] += 1e-5;
            down[j] -= 1e-5;
            let small = (along(&up) - along(&down)) / 2e-5;
            assert!(
                (small - exact[j]).abs() < 1e-7 * (1.0 + small.abs()),
                "{j}: {small} {}",
                exact[j]
            );
            if has_curvature {
                let small = (slope(&up) - slope(&down)) / 2e-5;
                let gap = (&small - bend.column(j)).amax();
                assert!(gap < 1e-6 * (1.0 + small.amax()), "{j}: {gap}");
            }
        }
    }

    fn swing() -> Problem<Acrobot, 4, 1> {
        let mut problem = Problem::new(Acrobot::default(), 4, (1.3, 1.3));
        problem.mesh = vec![0.0, 0.2, 0.7, 1.0];
        problem.start = Limits::at(Vector4::new(0.1, 0.2, -0.3, 0.4));
        problem.end = Limits::at(Vector4::zeros());
        problem.end.low[1] = f64::NEG_INFINITY;
        problem.end.high[1] = f64::INFINITY;
        problem.cost = Cost {
            goal: Vector4::new(1.0, 0.0, 0.5, 0.0),
            state: SMatrix::from_diagonal(&Vector4::new(1.0, 2.0, 0.3, 0.1)),
            input: matrix![0.7],
            time: 0.4,
            end: SMatrix::from_diagonal(&Vector4::new(3.0, 1.0, 1.0, 2.0)),
        };
        problem.cost.state[(0, 1)] = 0.2;
        problem.cost.state[(1, 0)] = 0.2;
        problem
    }

    #[test]
    fn derivatives_match_small_differences() {
        let problem = swing();
        check_derivatives(&problem.direct(Rule::Collocation), 21, 1);
        check_derivatives(&problem.direct(Rule::Simulation), 21, 2);
        check_derivatives(&Shooting::new(&problem), 3, 3);
    }

    /// The least effort to push a brick by 1 m in 1 s has `u = 6 − 12 t`. The costates of `∫ u²` are those with
    /// `2 u + λ₂ = 0` and `λ₁ = −dλ₂/dt = −24`.
    #[test]
    fn collocation_finds_the_least_effort_and_its_costates() {
        let (from, to) = (Vector2::zeros(), Vector2::new(1.0, 0.0));
        let mut problem = Problem::new(DoubleIntegrator, 21, (1.0, 1.0));
        problem.start = Limits::at(from);
        problem.end = Limits::at(to);
        problem.cost.input = matrix![1.0];
        let plan = problem.collocate(&Guess::line(from, to, 1.0)).unwrap();
        // The trapezoidal rule makes ∫u² too large by h²/12 (d²u²/dt²) = h²/12 · 288, which is 0.06.
        assert!(
            (plan.cost - 12.0 * (1.0 + 2.0 / 400.0)).abs() < 1e-2,
            "{}",
            plan.cost
        );
        let shift = |t: f64| Vector2::new(-24.0, 24.0 * t - 12.0);
        for (k, costate) in plan.costates.iter().enumerate() {
            let t = (k as f64 + 0.5) / 20.0;
            assert!((costate - shift(t)).amax() < 0.15, "{t}: {costate}");
        }
        assert!(plan.optimum.iterations < 5);
    }

    #[test]
    fn shooting_and_transcription_meet() {
        let mut problem = Problem::new(Pendulum::default(), 16, (1.5, 1.5));
        problem.start = Limits::at(Vector2::zeros());
        problem.end = Limits::at(Vector2::new(1.0, 0.0));
        problem.input = Limits::within(Vector1::new(3.5));
        problem.cost.input = matrix![1.0];
        problem.cost.state = matrix![0.1, 0.0; 0.0, 0.2];
        let guess = Guess::line(Vector2::zeros(), Vector2::new(1.0, 0.0), 1.5);
        let direct = problem.transcribe(&guess).unwrap();
        let shot = problem.shoot(&guess).unwrap();
        assert!((direct.cost - shot.cost).abs() < 1e-8);
        for k in 0..15 {
            let (a, b) = (&direct.trajectory, &shot.trajectory);
            assert!((a.inputs[k] - b.inputs[k]).amax() < 1e-5, "{k}");
            assert!((a.states[k + 1] - b.states[k + 1]).amax() < 1e-6, "{k}");
            assert!((direct.costates[k] - shot.costates[k]).amax() < 1e-4, "{k}");
        }
        // The conditions hold for the program of the other method, too.
        let checked = residuals(
            &problem.direct(Rule::Simulation),
            &direct.optimum.x,
            &direct.optimum.multipliers,
        );
        assert!(checked.stationarity < 1e-7 && checked.feasibility < 1e-8);
    }

    #[test]
    fn knots_are_added_where_the_error_is() {
        let mut problem = Problem::new(Pendulum::default(), 9, (2.0, 2.0));
        problem.start = Limits::at(Vector2::zeros());
        problem.end = Limits::at(Vector2::new(2.0, 0.0));
        problem.cost.input = matrix![1.0];
        let guess = Guess::line(Vector2::zeros(), Vector2::new(2.0, 0.0), 2.0);
        let plan = problem.clone().refine(&guess, 1e-4, 6).unwrap();
        let errors = segment_errors(&problem.system, &plan.trajectory);
        assert!(errors.iter().all(|&error| error <= 1e-4), "{errors:?}");
        assert!(plan.trajectory.times.len() > 9);
    }
}
