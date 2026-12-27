//! Solvers for smooth problems with nonlinear constraints.
//!
//! ```text
//! minimize  f(x)    subject to    lᵣ ≤ c(x) ≤ uᵣ,    l ≤ x ≤ u
//! ```
//!
//! [`Sqp`] goes from point to point. At each, it replaces the cost by a parabola and the constraints by their
//! tangents, solves that quadratic program, and moves toward its answer as far as that helps (sequential quadratic
//! programming). [`AugmentedLagrangian`] instead adds the violations to the cost, as springs whose rest positions it
//! adjusts, and needs no quadratic program with constraints.
//! [`InteriorPoint`] turns the limits into a barrier that gets thinner and thinner, and only solves equations.
//! [`Solver`] chooses among them.
//!
//! A planner writes its problem as a [`Program`]. Most of its derivatives are 0, so it lists only the others as
//! [entries](Entry). [`crate::transcription`] does that for trajectories.
//!
//! ```
//! use skeg_lab_optimal::{nalgebra::{DVector, dvector}, nlp::{Entry, Program, Range, Sqp}};
//!
//! /// The point of the unit circle that is closest to (2, 1).
//! struct Circle;
//!
//! impl Program for Circle {
//!     fn limits(&self) -> Vec<Range> {
//!         vec![(f64::NEG_INFINITY, f64::INFINITY); 2]
//!     }
//!     fn targets(&self) -> Vec<Range> {
//!         vec![(1.0, 1.0)]
//!     }
//!     fn cost(&self, x: &DVector<f64>) -> f64 {
//!         (x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2)
//!     }
//!     fn gradient(&self, x: &DVector<f64>) -> DVector<f64> {
//!         dvector![2.0 * (x[0] - 2.0), 2.0 * (x[1] - 1.0)]
//!     }
//!     fn constraints(&self, x: &DVector<f64>) -> DVector<f64> {
//!         dvector![x.norm_squared()]
//!     }
//!     fn jacobian(&self, x: &DVector<f64>) -> Vec<Entry> {
//!         vec![(0, 0, 2.0 * x[0]), (0, 1, 2.0 * x[1])]
//!     }
//! }
//!
//! let best = Sqp::default().solve(&Circle, &dvector![0.5, 0.5])?;
//! assert!((best.x - dvector![2.0, 1.0] / 5.0_f64.sqrt()).amax() < 1e-7);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What they cannot do
//!
//! They find a point that no small change improves. There may be better ones elsewhere, and which one they find
//! depends on the start. If they stop because the constraints contradict each other, that is also only true
//! nearby.

mod band;
mod factor;
mod interior;
mod order;
mod sparse;

use nalgebra::{DMatrix, DVector};

pub use interior::InteriorPoint;
pub use sparse::{SparseQp, SparseSolution};
use sparse::{add_transposed, convexity, size, symmetric_times, times};

/// A number in a matrix: `(row, column, value)`.
pub type Entry = (usize, usize, f64);

/// The lowest and the highest value that is allowed. Infinite where there is no limit.
pub type Range = (f64, f64);

/// A smooth problem with limits on its unknowns and on functions of them.
pub trait Program {
    /// The limits of each unknown. Equal for one that is given.
    fn limits(&self) -> Vec<Range>;

    /// The limits of each constraint. Equal for an equation.
    fn targets(&self) -> Vec<Range>;

    /// `f(x)`, the cost.
    fn cost(&self, x: &DVector<f64>) -> f64;

    /// How the cost changes with each unknown.
    fn gradient(&self, x: &DVector<f64>) -> DVector<f64>;

    /// `c(x)`, the values that have to be within the [targets](Self::targets).
    fn constraints(&self, x: &DVector<f64>) -> DVector<f64>;

    /// How each constraint (row) changes with each unknown (column). Entries with the same place add up.
    fn jacobian(&self, x: &DVector<f64>) -> Vec<Entry>;

    /// The second derivatives of `f(x) + yᵀ c(x)`, on and below the diagonal.
    ///
    /// Without them, the solver learns a full matrix from how the gradients change (the damped BFGS method). That
    /// takes more iterations, and for more than some 200 unknowns, much more time.
    fn curvature(&self, x: &DVector<f64>, y: &DVector<f64>) -> Option<Vec<Entry>> {
        let _ = (x, y);
        None
    }
}

/// How far a point is from meeting the conditions for a minimum (those of Karush, Kuhn and Tucker).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Residuals {
    /// The largest slope of `f + yᵀ c` along an unknown, or a multiplier, that no limit on that side explains.
    pub stationarity: f64,
    /// By how much the worst limit is violated.
    pub feasibility: f64,
    /// The largest product of a multiplier and the distance to its limit.
    pub complementarity: f64,
}

/// Checks `x` and the multipliers `y` of the constraints, whoever found them.
///
/// A multiplier is positive if the constraint pushes against its upper limit, and negative at the lower one.
pub fn residuals(program: &impl Program, x: &DVector<f64>, y: &DVector<f64>) -> Residuals {
    let mut slope = program.gradient(x);
    add_transposed(&mut slope, &program.jacobian(x), y);
    let mut worst = Residuals {
        stationarity: 0.0,
        feasibility: 0.0,
        complementarity: 0.0,
    };
    let mut check = |value: f64, (low, high): Range, multiplier: f64| {
        let limit = if multiplier > 0.0 { high } else { low };
        if limit.is_finite() {
            let product = (multiplier * (value - limit)).abs();
            worst.complementarity = worst.complementarity.max(product);
        } else {
            worst.stationarity = worst.stationarity.max(multiplier.abs());
        }
        worst.feasibility = worst.feasibility.max(beyond(value, (low, high)));
    };
    for ((&x, range), &slope) in x.iter().zip(program.limits()).zip(slope.iter()) {
        check(x, range, -slope);
    }
    for ((&c, range), &y) in program
        .constraints(x)
        .iter()
        .zip(program.targets())
        .zip(y.iter())
    {
        check(c, range, y);
    }
    worst
}

/// How far a value is outside its limits.
fn beyond(value: f64, (low, high): Range) -> f64 {
    (low - value).max(value - high).max(0.0)
}

/// The sum of all violations.
fn violation(values: &DVector<f64>, targets: &[Range]) -> f64 {
    values
        .iter()
        .zip(targets)
        .map(|(&value, &range)| beyond(value, range))
        .sum()
}

/// A point at which no small change helps.
#[derive(Clone, Debug, PartialEq)]
pub struct Optimum {
    /// The unknowns.
    pub x: DVector<f64>,
    /// The cost there.
    pub cost: f64,
    /// How much the cost would fall per unit if the active limit of each constraint were moved outward, with
    /// the sign of the side: positive at the upper limit.
    pub multipliers: DVector<f64>,
    /// How well the conditions for a minimum hold.
    pub residuals: Residuals,
    /// Number of quadratic programs, or of rounds of the augmented Lagrangian.
    pub iterations: usize,
}

/// Why a solver stopped before it found a minimum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Reason {
    /// No small change makes the constraints less wrong.
    #[error("the constraints contradict each other near this point")]
    Infeasible,
    /// It ran out of iterations.
    #[error("too many iterations")]
    Iterations,
    /// The steps became too small to matter.
    #[error("no step makes progress; check the derivatives and the scaling")]
    NoProgress,
}

/// No minimum was found.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
#[error("{reason} (violation {:.1e}, slope {:.1e})", last.residuals.feasibility, last.residuals.stationarity)]
pub struct Stuck {
    /// Why it stopped.
    pub reason: Reason,
    /// Where it stopped.
    pub last: Box<Optimum>,
}

/// Sequential quadratic programming in a funnel.
///
/// The violation has to stay below a bound, the funnel. A step that promises a lower cost may use all of that room, and any
/// other has to end well below the bound, which then shrinks. That lets the search cut corners,
/// where a weighted sum of cost and violation would creep along curved constraints. Where the tangents contradict each
/// other, it takes a step that only makes the violation smaller (elastic mode).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sqp {
    /// The [`Residuals`] at which it is done. Those that contain multipliers are relative to the largest one.
    pub tolerance: f64,
    /// The most quadratic programs to solve.
    pub iterations: usize,
}

impl Default for Sqp {
    /// To 1e-8, in at most 300 iterations.
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            iterations: 300,
        }
    }
}

/// Which method to use.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Solver {
    /// Stays closer to the start, so it is the better one if that is nearly a minimum.
    Sqp(Sqp),
    /// Finds a minimum from more starts, and is much faster for more than some 200 unknowns.
    InteriorPoint(InteriorPoint),
    /// The first one, and if that gets stuck, the second one from the same start.
    Both(Sqp, InteriorPoint),
}

impl Default for Solver {
    /// Both, with at most 30 quadratic programs before the change.
    fn default() -> Self {
        let first = Sqp {
            iterations: 30,
            ..Sqp::default()
        };
        Self::Both(first, InteriorPoint::default())
    }
}

impl Solver {
    /// Searches for a minimum from `start`, which does not have to meet the constraints.
    ///
    /// # Errors
    ///
    /// [`Stuck`] with the last point, if that is not a minimum.
    ///
    /// # Panics
    ///
    /// If `start` or an answer of `program` has the wrong size.
    pub fn solve(&self, program: &impl Program, start: &DVector<f64>) -> Result<Optimum, Stuck> {
        match self {
            Self::InteriorPoint(method) => method.solve(program, start),
            Self::Sqp(method) => method.solve(program, start),
            Self::Both(first, second) => {
                let answer = first.solve(program, start);
                answer.or_else(|_| second.solve(program, start))
            }
        }
    }
}

/// A point with everything that is known about it.
struct Point {
    x: DVector<f64>,
    cost: f64,
    gradient: DVector<f64>,
    values: DVector<f64>,
    jacobian: Vec<Entry>,
    violation: f64,
}

impl Point {
    fn new(program: &impl Program, targets: &[Range], x: DVector<f64>) -> Self {
        let values = program.constraints(&x);
        assert_eq!(values.len(), targets.len(), "one value for each constraint");
        Self {
            cost: program.cost(&x),
            gradient: program.gradient(&x),
            jacobian: program.jacobian(&x),
            violation: violation(&values, targets),
            values,
            x,
        }
    }

    /// The slope of the cost plus the constraints times their multipliers.
    fn slope(&self, y: &DVector<f64>) -> DVector<f64> {
        let mut slope = self.gradient.clone();
        add_transposed(&mut slope, &self.jacobian, y);
        slope
    }
}

impl Sqp {
    /// Searches for a minimum from `start`, which does not have to meet the constraints.
    ///
    /// # Errors
    ///
    /// [`Stuck`] with the last point, if that is not a minimum.
    ///
    /// # Panics
    ///
    /// If `start` or an answer of `program` has the wrong size.
    pub fn solve(&self, program: &impl Program, start: &DVector<f64>) -> Result<Optimum, Stuck> {
        let (limits, targets) = (program.limits(), program.targets());
        let (n, m) = (limits.len(), targets.len());
        assert_eq!(start.len(), n, "one start for each unknown");
        let inside =
            |x: DVector<f64>| DVector::from_fn(n, |i, _| x[i].max(limits[i].0).min(limits[i].1));
        let mut point = Point::new(program, &targets, inside(start.clone()));
        let mut y = DVector::zeros(m);
        let mut funnel = 1.25 * point.violation.max(1.0);
        // Levenberg's trick: a weight on the length of a step, while full steps turn out badly.
        let mut caution = 0.0_f64;
        // Unknowns that push against a limit.
        let mut pushed = vec![false; n];
        // The same for steps that only make the violation smaller.
        let mut damping = 0.1;
        let mut learned = DMatrix::identity(n, n);
        let mut is_new = true;
        let mut failures = 0;

        for iterations in 0..=self.iterations {
            let residuals = residuals(program, &point.x, &y);
            let here = |y: &DVector<f64>| Optimum {
                x: point.x.clone(),
                cost: point.cost,
                multipliers: y.clone(),
                residuals,
                iterations,
            };
            let stop = |reason, y: &DVector<f64>| {
                let last = Box::new(here(y));
                Err(Stuck { reason, last })
            };
            let relative = self.tolerance * (1.0 + size(&y).max(size(&point.gradient)));
            if residuals.feasibility <= self.tolerance
                && residuals.stationarity <= relative
                && residuals.complementarity <= relative
            {
                return Ok(here(&y));
            }
            if iterations == self.iterations {
                return stop(Reason::Iterations, &y);
            }
            if !point.cost.is_finite() || failures > 10 {
                return stop(Reason::NoProgress, &y);
            }

            let curvature = program.curvature(&point.x, &y);
            let is_exact = curvature.is_some();
            let curvature = curvature.unwrap_or_else(|| lower(&learned));
            let first = 1e-4 * (1.0 + curvature.iter().map(|e| e.2.abs()).fold(0.0, f64::max));
            let step = Step {
                curvature: &curvature,
                gradient: &point.gradient,
                jacobian: &point.jacobian,
                room: limits
                    .iter()
                    .zip(point.x.iter())
                    .map(|(&(low, high), &x)| (low - x, high - x))
                    .collect(),
            };
            let shifted = |values: &DVector<f64>| -> Vec<Range> {
                targets
                    .iter()
                    .zip(values.iter())
                    .map(|(&(low, high), &value)| (low - value, high - value))
                    .collect()
            };
            let aims = shifted(&point.values);

            // Try with trust in the pushed limits, and then without.
            let tangent = step
                .solve(&aims, &pushed, caution, first)
                .or_else(|| step.solve(&aims, &vec![false; n], caution, first));
            let mut found = None;
            if let Some((d, new_y, weight)) = &tangent {
                let slope = point.gradient.dot(d);
                let noise = 1e-14 * (1.0 + point.cost.abs());
                // How far to go for the full step, and whether that is about the cost or the violation.
                let judge = |x: &DVector<f64>, length: f64| {
                    let cost = program.cost(x);
                    let trial = violation(&program.constraints(x), &targets);
                    if !cost.is_finite() || trial > funnel {
                        return None;
                    }
                    // Whether a promise of a lower cost is worth the violation that is left.
                    let is_about_cost = -length * slope > point.violation.powi(2);
                    let is_progress = if is_about_cost {
                        cost <= point.cost + 1e-4 * length * slope + noise
                    } else {
                        trial <= (0.9 * funnel).max(1e-2 * self.tolerance)
                    };
                    is_progress.then_some((is_about_cost, cost, trial))
                };
                let mut length: f64 = 1.0;
                while length > 1e-7 {
                    let next = inside(&point.x + d * length);
                    if let Some(verdict) = judge(&next, length) {
                        found = Some((next, length, verdict));
                        break;
                    }
                    // The bend of the constraints may be all that is in the way (the Maratos effect). Aim past it.
                    if length >= 1.0 {
                        let bent = program.constraints(&next) - times(&point.jacobian, d, m);
                        if let Some((d2, _, _)) =
                            step.solve(&shifted(&bent), &pushed, caution, first)
                        {
                            let corrected = inside(&point.x + d2);
                            if let Some(verdict) = judge(&corrected, 1.0) {
                                found = Some((corrected, 1.0, verdict));
                                break;
                            }
                        }
                    }
                    length *= 0.5;
                }
                if let Some((_, length, (is_about_cost, cost, trial))) = &found {
                    if !is_about_cost {
                        funnel = shrink(funnel, *trial);
                    }
                    let bend = d.dot(&symmetric_times(&curvature, d)) + weight * d.norm_squared();
                    let expected = -(slope + 0.5 * bend);
                    let is_poor = *is_about_cost && point.cost - cost < 0.25 * expected;
                    if *length < 1.0 || is_poor {
                        caution = caution.max(first) * (2.0 / length).min(16.0);
                    } else {
                        caution = if caution > first { caution / 4.0 } else { 0.0 };
                    }
                    y += (new_y - &y) * *length;
                }
            }

            let next = if let Some((next, _, _)) = found {
                failures = 0;
                next
            } else if point.violation > self.tolerance {
                // Only make the violation smaller. The multipliers then say nothing about the cost.
                let Some(next) = less_violation(program, &point, &targets, &step, &mut damping)
                else {
                    return stop(Reason::Infeasible, &y);
                };
                y.fill(0.0);
                caution = 0.0;
                let left = violation(&program.constraints(&next), &targets);
                funnel = shrink(funnel, left).max(1.1 * left);
                next
            } else {
                failures += 1;
                caution = (caution * 10.0).max(first);
                learned = DMatrix::identity(n, n);
                is_new = true;
                // The room may be too small to turn around in.
                funnel = funnel.max(10.0 * self.tolerance);
                continue;
            };

            let next = Point::new(program, &targets, inside(next));
            let slope = next.slope(&y);
            if !is_exact {
                learn(
                    &mut learned,
                    &(&next.x - &point.x),
                    &(&slope - point.slope(&y)),
                    is_new,
                );
                is_new = false;
            }
            for i in 0..n {
                let (low, high) = limits[i];
                let reach = 1e-6 * (1.0 + next.x[i].abs());
                let push = 1e-6 * (1.0 + size(&y));
                pushed[i] = (next.x[i] - low < reach && slope[i] > push)
                    || (high - next.x[i] < reach && slope[i] < -push);
            }
            point = next;
        }
        unreachable!("the last round returns")
    }
}

/// A point with a smaller violation, or nothing if there is none nearby.
///
/// It is one step of the method of Levenberg and Marquardt on the sum of the *squared* violations, which has no
/// corners to creep along.
fn less_violation(
    program: &impl Program,
    point: &Point,
    targets: &[Range],
    step: &Step<'_>,
    damping: &mut f64,
) -> Option<DVector<f64>> {
    let aims: Vec<Range> = targets
        .iter()
        .zip(point.values.iter())
        .map(|(&(low, high), &value)| (low - value, high - value))
        .collect();
    let squares = |values: &DVector<f64>| -> f64 {
        let all = values.iter().zip(targets);
        0.5 * all
            .map(|(&v, &range)| beyond(v, range).powi(2))
            .sum::<f64>()
    };
    let now = squares(&point.values);
    for _ in 0..20 {
        let Some((d, left)) = step.solve_elastic(&aims, *damping) else {
            *damping *= 10.0;
            continue;
        };
        let gain = now - left;
        if gain < 1e-9 * now {
            return None;
        }
        let next = &point.x + d;
        let part = (now - squares(&program.constraints(&next))) / gain;
        if part > 0.7 {
            *damping = (*damping / 8.0).max(1e-8);
        } else if part.is_nan() || part < 0.2 {
            *damping *= 6.0;
        }
        if part > 1e-2 {
            return Some(next);
        }
    }
    None
}

/// The next width of the funnel, after a step that ended with the violation `trial`.
fn shrink(funnel: f64, trial: f64) -> f64 {
    (0.9 * funnel).min(0.5 * (funnel + trial))
}

/// The lower triangle of a full matrix.
fn lower(matrix: &DMatrix<f64>) -> Vec<Entry> {
    let n = matrix.nrows();
    (0..n)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .map(|(i, j)| (i, j, matrix[(i, j)]))
        .collect()
}

/// Adjusts `matrix` so that it maps `moved` to `change`, the change of the slope (Powell's damped BFGS
/// update). It stays positive definite.
fn learn(matrix: &mut DMatrix<f64>, moved: &DVector<f64>, change: &DVector<f64>, is_new: bool) {
    let product = moved.dot(change);
    if moved.norm() < 1e-14 {
        return;
    }
    if is_new && product > 0.0 {
        *matrix *= change.norm_squared() / product;
    }
    let mapped = &*matrix * moved;
    let bend = moved.dot(&mapped);
    let part = if product >= 0.2 * bend {
        1.0
    } else {
        0.8 * bend / (bend - product)
    };
    let mixed = change * part + &mapped * (1.0 - part);
    let along = moved.dot(&mixed);
    matrix.ger(-1.0 / bend, &mapped, &mapped, 1.0);
    matrix.ger(1.0 / along, &mixed, &mixed, 1.0);
}

/// The parabola and the tangents at one point.
struct Step<'a> {
    curvature: &'a [Entry],
    gradient: &'a DVector<f64>,
    jacobian: &'a [Entry],
    /// How far each unknown can move.
    room: Vec<Range>,
}

impl Step<'_> {
    /// The best step, the multipliers, and the weight that was added to the curvature.
    fn solve(
        &self,
        aims: &[Range],
        pushed: &[bool],
        caution: f64,
        first: f64,
    ) -> Option<(DVector<f64>, DVector<f64>, f64)> {
        let mut held = self.room.clone();
        for (range, _) in held.iter_mut().zip(pushed).filter(|(_, pushed)| **pushed) {
            *range = (0.0, 0.0);
        }
        // Rows with a choice do not hold anything, so they do not help against downward curves.
        let mut fixed = held.clone();
        let mut rows = self.jacobian.to_vec();
        for (row, &(low, high)) in aims.iter().enumerate() {
            if low < high {
                rows.push((row, fixed.len(), -1.0));
                fixed.push((f64::NEG_INFINITY, f64::INFINITY));
            }
        }
        let weight = caution + self.lift(&rows, &fixed, aims.len(), caution, first);
        let qp = SparseQp {
            p: self.lifted(weight),
            q: self.gradient.clone(),
            a: self.jacobian.to_vec(),
            targets: aims.to_vec(),
            limits: self.room.clone(),
        };
        let best = qp.solve().ok()?;
        Some((best.x, best.y, weight))
    }

    /// The step that misses the aims by the least squares, with a price on its own square, and half of what is
    /// left of the squares.
    fn solve_elastic(&self, aims: &[Range], damping: f64) -> Option<(DVector<f64>, f64)> {
        let (n, m) = (self.room.len(), aims.len());
        let mut a = self.jacobian.to_vec();
        a.extend((0..m).map(|row| (row, n + row, -1.0)));
        let mut p: Vec<Entry> = (0..n).map(|i| (i, i, damping)).collect();
        p.extend((n..n + m).map(|i| (i, i, 1.0)));
        let mut limits = self.room.clone();
        limits.resize(n + m, (f64::NEG_INFINITY, f64::INFINITY));
        let qp = SparseQp {
            p,
            q: DVector::zeros(n + m),
            a,
            targets: aims.to_vec(),
            limits,
        };
        let best = qp.solve().ok()?;
        let left = 0.5 * best.x.rows(n, m).norm_squared();
        Some((best.x.rows(0, n).into_owned(), left))
    }

    /// What has to be added to the diagonal besides `caution`, so that there is a lowest point.
    fn lift(
        &self,
        rows: &[Entry],
        limits: &[Range],
        count: usize,
        caution: f64,
        first: f64,
    ) -> f64 {
        convexity(&self.lifted(caution), rows, limits, count, first)
    }

    fn lifted(&self, weight: f64) -> Vec<Entry> {
        let mut p = self.curvature.to_vec();
        if weight > 0.0 {
            p.extend((0..self.room.len()).map(|i| (i, i, weight)));
        }
        p
    }
}

/// Adds the violations to the cost and solves a series of problems without constraints other than the
/// limits of the unknowns.
///
/// Each violation `v` costs `y v + ½ ρ v²`. A penalty method raises `ρ` until `v` is small enough, which makes the
/// problems harder and harder to solve. This one also learns `y`, the force that holds the constraint,
/// so that `v` goes to 0 while `ρ` stays moderate (the method of multipliers).
///
/// It uses [`Sqp`] for the inner problems, and so the curvature of the program if it offers it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AugmentedLagrangian {
    /// The first weight `ρ`.
    pub weight: f64,
    /// By how much the weight grows if a round does not make the violation 4 times smaller.
    pub growth: f64,
    /// Whether to learn the multipliers. Without, it is a plain penalty method.
    pub learns: bool,
    /// The largest violation at which it is done.
    pub tolerance: f64,
    /// The most rounds.
    pub rounds: usize,
}

impl Default for AugmentedLagrangian {
    /// From weight 10, which grows 10 times, to 1e-8, in at most 40 rounds.
    fn default() -> Self {
        Self {
            weight: 10.0,
            growth: 10.0,
            learns: true,
            tolerance: 1e-8,
            rounds: 40,
        }
    }
}

impl AugmentedLagrangian {
    /// Searches for a minimum from `start`. Returns it with the largest violation and the weight of each round.
    ///
    /// # Errors
    ///
    /// [`Stuck`] with the last point, if that is not a minimum.
    ///
    /// # Panics
    ///
    /// If `start` or an answer of `program` has the wrong size.
    pub fn solve(
        &self,
        program: &impl Program,
        start: &DVector<f64>,
    ) -> Result<(Optimum, Vec<(f64, f64)>), Stuck> {
        let targets = program.targets();
        let mut inner = Springs {
            program,
            y: DVector::zeros(targets.len()),
            targets,
            weight: self.weight,
        };
        let sqp = Sqp::default();
        let mut x = start.clone();
        let mut history: Vec<(f64, f64)> = Vec::new();
        let mut round = 0;
        loop {
            let answer = sqp.solve(&inner, &x);
            let failure = answer.as_ref().err().map(|stuck| stuck.reason);
            x = answer.map_or_else(|stuck| stuck.last.x, |best| best.x);
            let forces = inner.forces(&program.constraints(&x));
            let residuals = residuals(program, &x, &forces);
            round += 1;
            let last = Optimum {
                cost: program.cost(&x),
                multipliers: forces.clone(),
                residuals,
                iterations: round,
                x: x.clone(),
            };
            let worst = residuals.feasibility;
            let before = history.last().map_or(f64::INFINITY, |last| last.0);
            history.push((worst, inner.weight));
            // An inner problem that ends early for rounding is fine as long as the whole answer is.
            let slope = residuals.stationarity.max(residuals.complementarity);
            if worst <= self.tolerance && slope <= 1e-6 * (1.0 + size(&forces)) {
                return Ok((last, history));
            }
            let reason = if round >= self.rounds {
                Some(Reason::Iterations)
            } else if inner.weight > 1e14 {
                Some(Reason::Infeasible)
            } else {
                failure.filter(|&reason| reason == Reason::NoProgress && worst > before)
            };
            if let Some(reason) = reason {
                let last = Box::new(last);
                return Err(Stuck { reason, last });
            }
            if self.learns {
                inner.y = forces;
            }
            if !self.learns || worst > 0.25 * before {
                inner.weight *= self.growth;
            }
        }
    }
}

/// A program whose constraints have become springs.
struct Springs<'a, P> {
    program: &'a P,
    targets: Vec<Range>,
    y: DVector<f64>,
    weight: f64,
}

impl<P: Program> Springs<'_, P> {
    /// How hard each spring pulls: `y + ρ v` for the violation `v`, or 0 if the constraint would have to pull its value outward.
    fn forces(&self, values: &DVector<f64>) -> DVector<f64> {
        DVector::from_fn(values.len(), |r, _| {
            let (low, high) = self.targets[r];
            let above = self.y[r] + self.weight * (values[r] - high);
            let below = self.y[r] + self.weight * (values[r] - low);
            if above > 0.0 {
                above
            } else if below < 0.0 {
                below
            } else {
                0.0
            }
        })
    }
}

impl<P: Program> Program for Springs<'_, P> {
    fn limits(&self) -> Vec<Range> {
        self.program.limits()
    }

    fn targets(&self) -> Vec<Range> {
        Vec::new()
    }

    fn cost(&self, x: &DVector<f64>) -> f64 {
        let forces = self.forces(&self.program.constraints(x));
        let springs = forces.norm_squared() - self.y.norm_squared();
        self.program.cost(x) + 0.5 * springs / self.weight
    }

    fn gradient(&self, x: &DVector<f64>) -> DVector<f64> {
        let mut slope = self.program.gradient(x);
        let forces = self.forces(&self.program.constraints(x));
        add_transposed(&mut slope, &self.program.jacobian(x), &forces);
        slope
    }

    fn constraints(&self, _x: &DVector<f64>) -> DVector<f64> {
        DVector::zeros(0)
    }

    fn jacobian(&self, _x: &DVector<f64>) -> Vec<Entry> {
        Vec::new()
    }

    fn curvature(&self, x: &DVector<f64>, _y: &DVector<f64>) -> Option<Vec<Entry>> {
        let forces = self.forces(&self.program.constraints(x));
        let mut curvature = self.program.curvature(x, &forces)?;
        let mut rows = vec![Vec::new(); forces.len()];
        for (row, j, value) in self.program.jacobian(x) {
            if forces[row] != 0.0 || self.targets[row].0 >= self.targets[row].1 {
                rows[row].push((j, value));
            }
        }
        for row in rows {
            for &(i, a) in &row {
                for &(j, b) in row.iter().filter(|(j, _)| *j <= i) {
                    curvature.push((i, j, self.weight * a * b));
                }
            }
        }
        Some(curvature)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::dvector;

    use super::*;

    const FREE: Range = (f64::NEG_INFINITY, f64::INFINITY);

    /// Problem 71 of Hock and Schittkowski, the example that comes with IPOPT.
    struct Hs71 {
        exact: bool,
    }

    impl Program for Hs71 {
        fn limits(&self) -> Vec<Range> {
            vec![(1.0, 5.0); 4]
        }
        fn targets(&self) -> Vec<Range> {
            vec![(25.0, f64::INFINITY), (40.0, 40.0)]
        }
        fn cost(&self, x: &DVector<f64>) -> f64 {
            x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
        }
        fn gradient(&self, x: &DVector<f64>) -> DVector<f64> {
            let (a, d) = (x[0], x[3]);
            let sum = a + x[1] + x[2];
            dvector![d * sum + a * d, a * d, a * d + 1.0, a * sum]
        }
        fn constraints(&self, x: &DVector<f64>) -> DVector<f64> {
            dvector![x.product(), x.norm_squared()]
        }
        fn jacobian(&self, x: &DVector<f64>) -> Vec<Entry> {
            (0..4)
                .flat_map(|j| [(0, j, x.product() / x[j]), (1, j, 2.0 * x[j])])
                .collect()
        }
        fn curvature(&self, x: &DVector<f64>, y: &DVector<f64>) -> Option<Vec<Entry>> {
            let mut all = vec![
                (0, 0, 2.0 * x[3]),
                (1, 0, x[3]),
                (2, 0, x[3]),
                (3, 0, 2.0 * x[0] + x[1] + x[2]),
                (3, 1, x[0]),
                (3, 2, x[0]),
            ];
            for i in 0..4 {
                all.push((i, i, 2.0 * y[1]));
                all.extend((0..i).map(|j| (i, j, y[0] * x.product() / (x[i] * x[j]))));
            }
            self.exact.then_some(all)
        }
    }

    #[test]
    fn a_known_problem_has_its_known_answer() {
        let start = dvector![1.0, 5.0, 5.0, 1.0];
        // From the documentation of IPOPT.
        let known = dvector![1.0, 4.742_999_64, 3.821_149_98, 1.379_408_29];
        for exact in [true, false] {
            let program = Hs71 { exact };
            let best = Sqp::default().solve(&program, &start).unwrap();
            assert!((&best.x - &known).amax() < 1e-7, "{best:?}");
            assert!((best.cost - 17.014_017_289_1).abs() < 1e-7);
            assert!((best.multipliers - dvector![-0.552_293_66, 0.161_468_57]).amax() < 1e-6);
            assert!(best.iterations < 20, "{}", best.iterations);
            let best = InteriorPoint::default().solve(&program, &start).unwrap();
            assert!((&best.x - &known).amax() < 1e-6, "{best:?}");
            assert!((best.cost - 17.014_017_289_1).abs() < 1e-6);
            assert!((best.multipliers - dvector![-0.552_293_66, 0.161_468_57]).amax() < 1e-6);
            assert!(best.iterations < 25, "{}", best.iterations);
            let (best, _) = AugmentedLagrangian::default()
                .solve(&program, &start)
                .unwrap();
            assert!((&best.x - &known).amax() < 1e-6, "{best:?}");
        }
    }

    /// Rosenbrock's valley, cut by a circle.
    struct Valley {
        radius: f64,
    }

    impl Program for Valley {
        fn limits(&self) -> Vec<Range> {
            vec![FREE; 2]
        }
        fn targets(&self) -> Vec<Range> {
            vec![(f64::NEG_INFINITY, self.radius * self.radius)]
        }
        fn cost(&self, x: &DVector<f64>) -> f64 {
            (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2)
        }
        fn gradient(&self, x: &DVector<f64>) -> DVector<f64> {
            let off = 200.0 * (x[1] - x[0] * x[0]);
            dvector![2.0 * (x[0] - 1.0) - 2.0 * x[0] * off, off]
        }
        fn constraints(&self, x: &DVector<f64>) -> DVector<f64> {
            dvector![x.norm_squared()]
        }
        fn jacobian(&self, x: &DVector<f64>) -> Vec<Entry> {
            vec![(0, 0, 2.0 * x[0]), (0, 1, 2.0 * x[1])]
        }
    }

    /// A program with its cost in a unit that is `cost` times smaller, and its constraints in one that is `rows` times smaller.
    struct InUnits<P> {
        program: P,
        cost: f64,
        rows: f64,
    }

    impl<P: Program> Program for InUnits<P> {
        fn limits(&self) -> Vec<Range> {
            self.program.limits()
        }
        fn targets(&self) -> Vec<Range> {
            let scaled = |(low, high): Range| (low * self.rows, high * self.rows);
            self.program.targets().into_iter().map(scaled).collect()
        }
        fn cost(&self, x: &DVector<f64>) -> f64 {
            self.program.cost(x) * self.cost
        }
        fn gradient(&self, x: &DVector<f64>) -> DVector<f64> {
            self.program.gradient(x) * self.cost
        }
        fn constraints(&self, x: &DVector<f64>) -> DVector<f64> {
            self.program.constraints(x) * self.rows
        }
        fn jacobian(&self, x: &DVector<f64>) -> Vec<Entry> {
            let scaled = |(i, j, value)| (i, j, value * self.rows);
            self.program.jacobian(x).into_iter().map(scaled).collect()
        }
    }

    #[test]
    fn multipliers_are_in_the_units_of_the_program() {
        let program = InUnits {
            program: Hs71 { exact: false },
            cost: 1e3,
            rows: 1e4,
        };
        let start = dvector![1.0, 5.0, 5.0, 1.0];
        let best = InteriorPoint::default().solve(&program, &start).unwrap();
        assert!((best.cost - 17_014.017_289_1).abs() < 1e-3, "{best:?}");
        let known = dvector![-0.552_293_66, 0.161_468_57] / 10.0;
        assert!((&best.multipliers - known).amax() < 1e-6, "{best:?}");
    }

    #[test]
    fn a_narrow_valley_is_followed_to_its_end() {
        let start = dvector![-1.2, 1.0];
        for (radius, end) in [
            (2.0, dvector![1.0, 1.0]),
            (1.0, dvector![0.786_415_15, 0.617_698_31]),
        ] {
            let best = InteriorPoint::default()
                .solve(&Valley { radius }, &start)
                .unwrap();
            assert!((best.x - end).amax() < 1e-6, "{radius}");
        }
        let best = Sqp::default()
            .solve(&Valley { radius: 2.0 }, &start)
            .unwrap();
        assert!((best.x - dvector![1.0, 1.0]).amax() < 1e-6);
        // The value of SciPy's documentation for the unit circle.
        let best = Sqp::default()
            .solve(&Valley { radius: 1.0 }, &start)
            .unwrap();
        assert!((best.x - dvector![0.786_415_15, 0.617_698_31]).amax() < 1e-6);
        assert!(best.multipliers[0] > 0.0);
    }

    /// `x ≥ 1` and `x² ≤ 0.5`.
    struct Impossible;

    impl Program for Impossible {
        fn limits(&self) -> Vec<Range> {
            vec![(1.0, f64::INFINITY)]
        }
        fn targets(&self) -> Vec<Range> {
            vec![(f64::NEG_INFINITY, 0.5)]
        }
        fn cost(&self, x: &DVector<f64>) -> f64 {
            -x[0]
        }
        fn gradient(&self, _x: &DVector<f64>) -> DVector<f64> {
            dvector![-1.0]
        }
        fn constraints(&self, x: &DVector<f64>) -> DVector<f64> {
            dvector![x[0] * x[0]]
        }
        fn jacobian(&self, x: &DVector<f64>) -> Vec<Entry> {
            vec![(0, 0, 2.0 * x[0])]
        }
    }

    #[test]
    fn a_contradiction_is_reported_at_the_least_bad_point() {
        let stuck = Sqp::default()
            .solve(&Impossible, &dvector![3.0])
            .unwrap_err();
        assert_eq!(stuck.reason, Reason::Infeasible, "{stuck}");
        assert!((stuck.last.x[0] - 1.0).abs() < 1e-6, "{stuck:?}");
        let stuck = InteriorPoint::default()
            .solve(&Impossible, &dvector![3.0])
            .unwrap_err();
        assert_eq!(stuck.reason, Reason::Infeasible, "{stuck}");
        // It keeps 1 % away from a limit while it looks.
        assert!((stuck.last.x[0] - 1.0).abs() < 2e-2, "{stuck:?}");
    }

    #[test]
    fn learning_the_forces_keeps_the_springs_soft() {
        let program = Valley { radius: 1.0 };
        let start = dvector![0.0, 0.0];
        let method = AugmentedLagrangian::default();
        let (best, learned) = method.solve(&program, &start).unwrap();
        assert!((best.x - dvector![0.786_415_15, 0.617_698_31]).amax() < 1e-6);
        let plain = AugmentedLagrangian {
            learns: false,
            ..method
        };
        let (_, history) = plain.solve(&program, &start).unwrap();
        let (soft, stiff) = (learned.last().unwrap().1, history.last().unwrap().1);
        assert!(soft < 1e-3 * stiff, "{learned:?} {history:?}");
    }
}
