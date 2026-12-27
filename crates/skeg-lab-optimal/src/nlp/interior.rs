//! An interior-point method for nonlinear problems.

use nalgebra::{DMatrix, DVector};

use super::{
    Entry, Optimum, Point, Program, Range, Reason, Residuals, Step, Stuck, learn, less_violation,
    lower, residuals,
    sparse::{Kkt, TRACE, add_transposed, is_given, longest, size},
};

/// A nonlinear interior-point method with a filter, as in IPOPT (Wächter and Biegler, 2006).
///
/// Each limit becomes a cost `−μ ln(room)`, a barrier, and `μ` goes to 0. One iteration solves one sparse system of
/// equations, where one of [`Sqp`](super::Sqp) solves a whole quadratic program, so it is much faster for large problems
/// and those with many limits. A step has to improve the cost or the violation compared with all points in
/// the filter, a list of what was good enough before. Unlike IPOPT, it prefers shorter steps for a while after a long one
/// turned out badly.
///
/// In exchange, it makes less of a good first guess: it moves the start away from the limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorPoint {
    /// The [`Residuals`] at which it is done. Those that contain multipliers are relative to the largest one.
    pub tolerance: f64,
    /// The most systems of equations to solve.
    pub iterations: usize,
    /// The first `μ`. A smaller one, such as 1e-6, keeps closer to a good first guess.
    pub barrier: f64,
}

impl Default for InteriorPoint {
    /// To 1e-8, in at most 1000 iterations, from a barrier of 0.1.
    fn default() -> Self {
        Self {
            tolerance: 1e-8,
            iterations: 1000,
            barrier: 0.1,
        }
    }
}

/// The problem with a slack for each constraint that has a choice, `c(x) − s = 0`, and with costs and
/// constraints in units in which their slopes are at most 100.
struct Scaled<'a, P> {
    program: &'a P,
    /// Of the unknowns and the slacks.
    limits: Vec<Range>,
    targets: Vec<Range>,
    unknowns: usize,
    /// The slack of each constraint.
    slack: Vec<Option<usize>>,
    cost_unit: f64,
    units: DVector<f64>,
    /// The limits that count: which number, where, and on which side: `v − l ≥ 0` or `u − v ≥ 0`.
    walls: Vec<(usize, f64, f64)>,
}

impl<'a, P: Program> Scaled<'a, P> {
    fn new(program: &'a P, limits: &[Range], targets: Vec<Range>, start: &DVector<f64>) -> Self {
        const STEEPEST: f64 = 100.0;
        let unit = |slope: f64| {
            if slope > STEEPEST {
                STEEPEST / slope
            } else {
                1.0
            }
        };
        let cost_unit = unit(size(&program.gradient(start)));
        let mut steepest = DVector::zeros(targets.len());
        for (row, _, value) in program.jacobian(start) {
            steepest[row] = value.abs().max(steepest[row]);
        }
        let units = steepest.map(unit);
        let unknowns = limits.len();
        let mut all = limits.to_vec();
        let mut slack = Vec::with_capacity(targets.len());
        for (row, &(low, high)) in targets.iter().enumerate() {
            slack.push((!is_given((low, high))).then_some(all.len()));
            if !is_given((low, high)) {
                all.push((low * units[row], high * units[row]));
            }
        }
        let mut walls = Vec::new();
        for (i, &(low, high)) in all.iter().enumerate() {
            if !is_given((low, high)) {
                walls.extend((low > f64::NEG_INFINITY).then_some((i, low, 1.0)));
                walls.extend((high < f64::INFINITY).then_some((i, high, -1.0)));
            }
        }
        Self {
            program,
            limits: all,
            targets,
            unknowns,
            slack,
            cost_unit,
            units,
            walls,
        }
    }

    fn x(&self, v: &DVector<f64>) -> DVector<f64> {
        v.rows(0, self.unknowns).into_owned()
    }

    /// Moves each number away from its limits, by 1 % of its size or of the room.
    fn inside(&self, v: &mut DVector<f64>) {
        const PART: f64 = 1e-2;
        for (v, &(low, high)) in v.iter_mut().zip(&self.limits) {
            if is_given((low, high)) {
                *v = low;
                continue;
            }
            let room = PART * (high - low);
            if low > f64::NEG_INFINITY {
                *v = v.max(low + (PART * low.abs().max(1.0)).min(room));
            }
            if high < f64::INFINITY {
                *v = v.min(high - (PART * high.abs().max(1.0)).min(room));
            }
        }
    }

    /// What the constraints miss.
    fn misses(&self, v: &DVector<f64>) -> DVector<f64> {
        let values = self.program.constraints(&self.x(v));
        DVector::from_fn(values.len(), |row, _| {
            let to = self.slack[row].map_or(self.targets[row].0 * self.units[row], |s| v[s]);
            values[row] * self.units[row] - to
        })
    }

    /// How far each number is from its limits.
    fn room(&self, v: &DVector<f64>) -> DVector<f64> {
        DVector::from_iterator(
            self.walls.len(),
            self.walls
                .iter()
                .map(|&(i, limit, side)| side * (v[i] - limit)),
        )
    }

    /// The cost with the barrier.
    fn height(&self, v: &DVector<f64>, barrier: f64) -> f64 {
        let logs: f64 = self.room(v).iter().map(|room| room.ln()).sum();
        self.cost_unit * self.program.cost(&self.x(v)) - barrier * logs
    }

    fn gradient(&self, v: &DVector<f64>) -> DVector<f64> {
        let own = self.program.gradient(&self.x(v)) * self.cost_unit;
        own.resize_vertically(self.limits.len(), 0.0)
    }

    fn jacobian(&self, v: &DVector<f64>) -> Vec<Entry> {
        let mut entries = self.program.jacobian(&self.x(v));
        for (row, _, value) in &mut entries {
            *value *= self.units[*row];
        }
        let slacks = self.slack.iter().enumerate();
        entries.extend(slacks.filter_map(|(row, s)| s.map(|s| (row, s, -1.0))));
        entries
    }

    /// The multipliers in the units of the program.
    fn multipliers(&self, y: &DVector<f64>) -> DVector<f64> {
        y.component_mul(&self.units) / self.cost_unit
    }

    fn curvature(&self, v: &DVector<f64>, y: &DVector<f64>) -> Option<Vec<Entry>> {
        let mut entries = self.program.curvature(&self.x(v), &self.multipliers(y))?;
        for (_, _, value) in &mut entries {
            *value *= self.cost_unit;
        }
        Some(entries)
    }
}

/// Pairs of violation and height, neither of which a new point may both exceed.
struct Filter {
    points: Vec<(f64, f64)>,
    /// The largest violation at all.
    most: f64,
}

impl Filter {
    /// How much of the violation has to go, or of the height, for a step to count.
    const PART: f64 = 1e-5;

    fn accepts(&self, violation: f64, height: f64) -> bool {
        violation < self.most
            && self
                .points
                .iter()
                .all(|&(other, above)| violation < other || height < above)
    }

    fn add(&mut self, violation: f64, height: f64) {
        let (violation, height) = (
            (1.0 - Self::PART) * violation,
            height - Self::PART * violation,
        );
        self.points
            .retain(|&(other, above)| other < violation || above < height);
        self.points.push((violation, height));
    }
}

/// The sum of the sizes.
fn sum(v: &DVector<f64>) -> f64 {
    v.iter().map(|v| v.abs()).sum()
}

impl InteriorPoint {
    /// Searches for a minimum from `start`, which does not have to meet the constraints.
    ///
    /// Without [`Program::curvature`], it learns a full matrix, which takes long for more than some 200 unknowns.
    ///
    /// # Errors
    ///
    /// [`Stuck`] with the last point, if that is not a minimum.
    ///
    /// # Panics
    ///
    /// If `start` or an answer of `program` has the wrong size.
    pub fn solve(&self, program: &impl Program, start: &DVector<f64>) -> Result<Optimum, Stuck> {
        let limits = program.limits();
        let targets = program.targets();
        assert_eq!(start.len(), limits.len(), "one start for each unknown");
        let problem = Scaled::new(program, &limits, targets, start);
        let (n, m, k) = (
            problem.limits.len(),
            problem.targets.len(),
            problem.walls.len(),
        );
        let mut v = start.clone().resize_vertically(n, 0.0);
        problem.inside(&mut v);
        let values = program.constraints(&problem.x(&v));
        assert_eq!(values.len(), m, "one value for each constraint");
        for (row, slack) in problem.slack.iter().enumerate() {
            if let Some(slack) = *slack {
                v[slack] = values[row] * problem.units[row];
            }
        }
        problem.inside(&mut v);

        let mut barrier = self.barrier;
        let mut y = DVector::zeros(m);
        let mut z = DVector::repeat(k, 1.0);
        let mut learned = DMatrix::identity(problem.unknowns, problem.unknowns);
        let mut is_new = true;
        let (mut gradient, mut jacobian) = (problem.gradient(&v), problem.jacobian(&v));
        let mut misses = problem.misses(&v);
        let first = sum(&misses).max(1.0);
        let mut filter = Filter {
            points: Vec::new(),
            most: 1e4 * first,
        };
        let mut kkt: Option<Kkt> = None;
        let mut weight = 0.0_f64;
        // Levenberg's trick: the least weight, while long steps turn out badly.
        let mut caution = 0.0_f64;
        let mut damping = 0.1;

        for iterations in 0..=self.iterations {
            let x = problem.x(&v);
            let own = problem.multipliers(&y);
            let residuals = residuals(program, &x, &own);
            let here = Optimum {
                cost: program.cost(&x),
                x,
                multipliers: own,
                residuals,
                iterations,
            };
            let relative = self.tolerance
                * (1.0 + size(&here.multipliers).max(size(&gradient) / problem.cost_unit));
            let is_done = |at: &Residuals| {
                at.feasibility <= self.tolerance
                    && at.stationarity <= relative
                    && at.complementarity <= relative
            };
            if is_done(&residuals) {
                return Ok(here);
            }
            let stop = |reason, here| {
                Err(Stuck {
                    reason,
                    last: Box::new(here),
                })
            };
            if iterations == self.iterations {
                return stop(Reason::Iterations, here);
            }
            if !here.cost.is_finite() {
                return stop(Reason::NoProgress, here);
            }

            // Lower the barrier once its own problem is solved well enough.
            let room = problem.room(&v);
            let mut slope = gradient.clone();
            add_transposed(&mut slope, &jacobian, &y);
            let mut pushed = slope.clone();
            for (&(i, _, side), z) in problem.walls.iter().zip(z.iter()) {
                pushed[i] -= side * z;
            }
            for (pushed, &range) in pushed.iter_mut().zip(&problem.limits) {
                if is_given(range) {
                    *pushed = 0.0;
                }
            }
            let mean = (sum(&y) + sum(&z)) / (m + k).max(1) as f64;
            let units = mean.max(100.0) / 100.0;
            let products = room.component_mul(&z);
            let error = |barrier: f64| {
                let gap = products
                    .iter()
                    .map(|p| (p - barrier).abs())
                    .fold(0.0, f64::max);
                (size(&pushed) / units).max(size(&misses)).max(gap / units)
            };
            let lowest = 0.1 * self.tolerance * problem.cost_unit.min(1.0);
            while barrier > lowest && error(barrier) <= 10.0 * barrier {
                barrier = (0.2 * barrier).min(barrier.powf(1.5)).max(lowest);
                filter.points.clear();
            }

            // The Newton step, with a weight on its length where the cost does not curve upward.
            let exact = problem.curvature(&v, &y);
            let is_exact = exact.is_some();
            let curvature = exact.unwrap_or_else(|| lower(&learned));
            let mut stiffness = DVector::zeros(n);
            for (w, &(i, _, _)) in problem.walls.iter().enumerate() {
                stiffness[i] += z[w] / room[w];
            }
            let system =
                kkt.get_or_insert_with(|| Kkt::new(&curvature, &jacobian, &problem.limits, m));
            system.refresh(&curvature, &jacobian, &problem.limits);
            let mut extra = caution;
            let mut diagonal = stiffness.add_scalar(extra);
            let mut tries = 0;
            while !system.factor(&diagonal, TRACE) {
                extra = if tries > 0 {
                    extra * if weight > 0.0 { 8.0 } else { 100.0 }
                } else if weight > 0.0 {
                    (weight / 3.0).max(1e-20).max(2.0 * caution)
                } else {
                    f64::max(1e-4, 2.0 * caution)
                };
                tries += 1;
                if extra > 1e40 {
                    return stop(Reason::NoProgress, here);
                }
                diagonal = stiffness.add_scalar(extra);
            }
            if tries > 0 {
                weight = extra;
            }
            let mut climb = gradient.clone();
            for (&(i, _, side), room) in problem.walls.iter().zip(room.iter()) {
                climb[i] -= side * barrier / room;
            }
            let mut step = |misses: &DVector<f64>| {
                let mut right = DVector::zeros(n + m);
                for i in (0..n).filter(|&i| system.is_free[i]) {
                    right[i] = -climb[i];
                }
                right.rows_mut(n, m).copy_from(&-misses);
                // Solves for the new multipliers, not for their change.
                let solved = system.solve(&diagonal, &right);
                (
                    solved.rows(0, n).into_owned(),
                    solved.rows(n, m).into_owned(),
                )
            };
            let (d, new_y) = step(&misses);
            let moved = |d: &DVector<f64>| {
                DVector::from_fn(k, |w, _| problem.walls[w].2 * d[problem.walls[w].0])
            };
            let part = (1.0 - barrier).max(0.99);
            let full = (part * longest(&room, &moved(&d))).min(1.0);

            // Backtrack until the filter is content.
            let violation = sum(&misses);
            let height = problem.height(&v, barrier);
            let fall = -climb.dot(&d);
            let noise = 1e-14 * height.abs().max(1.0);
            let judge = |v: &DVector<f64>, length: f64| -> Option<bool> {
                let (trial, trial_height) = (sum(&problem.misses(v)), problem.height(v, barrier));
                if !trial_height.is_finite() || !filter.accepts(trial, trial_height - noise) {
                    return None;
                }
                let is_about_cost = violation <= 1e-4 * first
                    && fall > 0.0
                    && length * fall.powf(2.3) > violation.powf(1.1);
                let is_better = if is_about_cost {
                    trial_height <= height - 1e-8 * length * fall + noise
                } else {
                    trial <= (1.0 - Filter::PART) * violation
                        || trial_height <= height - Filter::PART * violation + noise
                };
                is_better.then_some(is_about_cost)
            };
            let mut length = full;
            let mut next = None;
            while length > 1e-10 {
                let trial = &v + &d * length;
                if let Some(is_about_cost) = judge(&trial, length) {
                    next = Some((trial, length, is_about_cost));
                    break;
                }
                // The bend of the constraints may be all that is in the way (the Maratos effect). Aim past it, which
                // takes no new factorization.
                if length >= full {
                    let mut missed = problem.misses(&trial);
                    let mut aim = &misses * length;
                    let mut last = f64::INFINITY;
                    // Pointless if the step made the violation smaller, or the aim no longer gets better.
                    for _ in 0..4 {
                        let now = sum(&missed);
                        if now < violation || now > 0.99 * last || !now.is_finite() {
                            break;
                        }
                        last = now;
                        aim += &missed;
                        let bent = step(&aim).0;
                        let reach = (part * longest(&room, &moved(&bent))).min(1.0);
                        let trial = &v + bent * reach;
                        if let Some(is_about_cost) = judge(&trial, length) {
                            next = Some((trial, length, is_about_cost));
                            break;
                        }
                        missed = problem.misses(&trial);
                        aim *= reach;
                    }
                    if next.is_some() {
                        break;
                    }
                }
                length *= 0.5;
            }

            let before = (v.clone(), slope);
            if let Some((trial, length, is_about_cost)) = next {
                if !is_about_cost {
                    filter.add(violation, height);
                }
                // In a flat valley, a full step goes much too far.
                caution = if length < 0.6 * full {
                    extra.max(1e-4) * (full / length).min(8.0)
                } else if caution > 1e-4 {
                    caution / 3.0
                } else {
                    0.0
                };
                v = trial;
                y += (new_y - &y) * length;
                let dz = DVector::from_fn(k, |w, _| {
                    let moved = problem.walls[w].2 * d[problem.walls[w].0];
                    (barrier - z[w] * moved) / room[w] - z[w]
                });
                z += &dz * (part * longest(&z, &dz)).min(1.0);
            } else {
                if violation <= self.tolerance {
                    return stop(Reason::NoProgress, here);
                }
                // Only make the violation smaller (restoration), and start again from there.
                filter.add(violation, height);
                let Some(better) = restore(&problem, &v, &filter, barrier, &mut damping) else {
                    return stop(Reason::Infeasible, here);
                };
                v = better;
                y.fill(0.0);
                z = problem.room(&v).map(|room| (barrier / room).min(1e3));
            }
            for (z, room) in z.iter_mut().zip(problem.room(&v).iter()) {
                *z = z.clamp(barrier / (1e10 * room), 1e10 * barrier / room);
            }
            gradient = problem.gradient(&v);
            jacobian = problem.jacobian(&v);
            misses = problem.misses(&v);
            if !is_exact {
                let mut old = problem.gradient(&before.0);
                add_transposed(&mut old, &problem.jacobian(&before.0), &y);
                let mut slope = gradient.clone();
                add_transposed(&mut slope, &jacobian, &y);
                let moved = problem.x(&(&v - &before.0));
                learn(&mut learned, &moved, &problem.x(&(slope - old)), is_new);
                is_new = false;
            }
        }
        unreachable!("the last round returns")
    }
}

/// A point with a smaller violation that the filter accepts, or nothing if there is none nearby. Does not care for the
/// cost.
fn restore(
    problem: &Scaled<'_, impl Program>,
    v: &DVector<f64>,
    filter: &Filter,
    barrier: f64,
    damping: &mut f64,
) -> Option<DVector<f64>> {
    let program = problem.program;
    let start = sum(&problem.misses(v));
    let mut x = problem.x(v);
    for _ in 0..100 {
        let point = Point::new(program, &problem.targets, x);
        let step = Step {
            curvature: &[],
            gradient: &point.gradient,
            jacobian: &point.jacobian,
            room: problem.limits[..problem.unknowns]
                .iter()
                .zip(point.x.iter())
                .map(|(&(low, high), &x)| (low - x, high - x))
                .collect(),
        };
        x = less_violation(program, &point, &problem.targets, &step, damping)?;
        let mut all = x.clone().resize_vertically(problem.limits.len(), 0.0);
        problem.inside(&mut all);
        let values = program.constraints(&problem.x(&all));
        for (row, slack) in problem.slack.iter().enumerate() {
            if let Some(slack) = *slack {
                all[slack] = values[row] * problem.units[row];
            }
        }
        problem.inside(&mut all);
        let now = sum(&problem.misses(&all));
        if now < 0.9 * start && filter.accepts(now, problem.height(&all, barrier)) {
            return Some(all);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_filter_wants_one_of_two_to_get_better() {
        let mut filter = Filter {
            points: Vec::new(),
            most: 10.0,
        };
        assert!(filter.accepts(9.0, 1e9) && !filter.accepts(10.0, -1e9));
        filter.add(1.0, 5.0);
        filter.add(0.5, 7.0);
        // Worse than both, better than one but not than the other, better than all.
        assert!(!filter.accepts(2.0, 8.0));
        assert!(!filter.accepts(0.7, 8.0) && !filter.accepts(1.5, 6.0));
        assert!(filter.accepts(0.7, 6.0) && filter.accepts(0.1, 9.0) && filter.accepts(2.0, 4.0));
        // The same again is no progress.
        assert!(!filter.accepts(1.0, 5.0));
        // What another point makes superfluous goes.
        filter.add(0.4, 4.0);
        assert_eq!(filter.points.len(), 1);
    }
}
