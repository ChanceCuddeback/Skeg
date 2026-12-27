//! Center-of-mass plans for legged robots from the zero-moment point.
//!
//! A robot can only push on the ground where its feet are. If its center of mass stays at the height `h` and it does not
//! turn, then all that the ground does to it acts as if in one point, the *zero-moment point* `y` (also center of pressure),
//! and that point decides how the center of mass `c` accelerates: `y = c − (h / g) c̈`, separately for each horizontal
//! direction. So walking can be planned backward: choose footsteps, let the zero-moment point go from foot to foot,
//! and look for a smooth motion of the center of mass that goes with it. It has to lean *before* a step, since
//! the center of mass moves away from the zero-moment point.
//!
//! * [`ZmpPlanner`] minimizes `∫ q |y − y_d(t)|² + r |c̈|² dt` for a reference `y_d` made of polynomials. The answer is exact: a
//!   sum of polynomials and exponentials. It is the algorithm of Drake's `ZmpPlanner` (Tedrake, Kuindersma, Deits and
//!   Miura, 2015), with formulas instead of a Riccati solver. The [`ZmpPlan`] is also a feedback law.
//! * [`Preview`] is the same regulator for a loop with a fixed rate, which sees only the next few footsteps of the reference
//!   (preview control, after Kajita and others, 2003). It has no plan and no heap.
//!
//! # What it cannot do
//!
//! * The zero-moment point is asked to follow the reference and not forced to stay below the foot. Check the plan, or use a
//!   quadratic program with limits.
//! * Constant height, flat ground, and no angular momentum. Swinging arms and legs are disturbances.

use skeg::{
    nalgebra::{Matrix2, SMatrix, SVector, Vector2},
    real::{Real, real},
};

/// Where the zero-moment point should be over time: one polynomial after the other, in `D` directions.
///
/// It may jump. Before the start and after the end it stays where it is there.
#[derive(Clone, Debug, PartialEq)]
pub struct ZmpReference<const D: usize> {
    breaks: Vec<f64>,
    /// For each piece, the coefficients of `1, s, s², …` with the time `s` since the start of the piece.
    pieces: Vec<Vec<SVector<f64, D>>>,
}

impl<const D: usize> ZmpReference<D> {
    /// Polynomials between increasing times `breaks`. Each is a list of coefficients of `1, s, s², …`, where `s` counts from the
    /// start of the piece.
    ///
    /// # Panics
    ///
    /// If the times do not increase, or there is not exactly one polynomial with at least one coefficient between each two.
    pub fn new(breaks: Vec<f64>, pieces: Vec<Vec<SVector<f64, D>>>) -> Self {
        assert!(
            breaks.len() >= 2 && breaks.windows(2).all(|t| t[0] < t[1]),
            "needs at least two increasing times"
        );
        assert!(
            pieces.len() + 1 == breaks.len() && pieces.iter().all(|p| !p.is_empty()),
            "one polynomial between two times"
        );
        Self { breaks, pieces }
    }

    /// Straight lines through `points` at `times`.
    ///
    /// # Panics
    ///
    /// If the times do not increase or the lengths differ.
    pub fn lines(times: &[f64], points: &[SVector<f64, D>]) -> Self {
        assert_eq!(times.len(), points.len(), "one point for each time");
        let pieces = times
            .windows(2)
            .zip(points.windows(2))
            .map(|(t, p)| vec![p[0], (p[1] - p[0]) / (t[1] - t[0])])
            .collect();
        Self::new(times.to_vec(), pieces)
    }

    /// From foot to foot: `single` seconds on each of the `feet`, and `double` seconds from one to the next.
    ///
    /// # Panics
    ///
    /// If there are no feet or the times are not positive.
    pub fn footsteps(feet: &[SVector<f64, D>], single: f64, double: f64) -> Self {
        let times: Vec<f64> = (0..feet.len())
            .flat_map(|i| {
                let start = i as f64 * (single + double);
                [start, start + single]
            })
            .collect();
        let points: Vec<_> = feet.iter().flat_map(|foot| [*foot; 2]).collect();
        Self::lines(&times, &points)
    }

    /// When it starts.
    pub fn start(&self) -> f64 {
        self.breaks[0]
    }

    /// When it ends.
    pub fn end(&self) -> f64 {
        self.breaks[self.breaks.len() - 1]
    }

    /// The piece at time `t`, and the time since its start. Before the start and after the end, the nearest.
    fn locate(&self, t: f64) -> (usize, f64) {
        let after = self.breaks.partition_point(|&b| b <= t);
        let k = after.clamp(1, self.pieces.len()) - 1;
        (k, t.clamp(self.start(), self.end()) - self.breaks[k])
    }

    /// Where it should be at time `t`.
    pub fn value(&self, t: f64) -> SVector<f64, D> {
        let (k, s) = self.locate(t);
        polynomial(&self.pieces[k], s)
    }
}

/// The value of a polynomial, given its coefficients from the lowest power on (Horner's rule).
fn polynomial<const R: usize, const C: usize>(
    coefficients: &[SMatrix<f64, R, C>],
    s: f64,
) -> SMatrix<f64, R, C> {
    coefficients
        .iter()
        .rev()
        .fold(SMatrix::zeros(), |sum, c| sum * s + c)
}

/// The matrix exponential `exp(a t)`.
///
/// Without half its trace `m`, a 2 × 2 matrix has a square that is a number `−w²` times the identity. The planner only
/// has oscillations that die out, so `w²` is positive.
fn exp(a: &Matrix2<f64>, t: f64) -> Matrix2<f64> {
    let m = 0.5 * a.trace();
    let rest = a - Matrix2::identity() * m;
    let w = rest.determinant().max(0.0).sqrt();
    let (sin, cos) = (w * t).sin_cos();
    let slope = if w * t < 1e-9 { t } else { sin / w };
    (Matrix2::identity() * cos + rest * slope) * (m * t).exp()
}

/// Plans the center of mass for a reference of the zero-moment point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZmpPlanner {
    /// Height of the center of mass above the ground in m.
    pub height: f64,
    /// Gravity in m/s².
    pub gravity: f64,
    /// Weight `q` of the squared distance from the reference.
    pub tracking: f64,
    /// Weight `r` of the squared acceleration.
    pub effort: f64,
}

impl Default for ZmpPlanner {
    /// A height of 1 m and Drake's weights, 1 and 0.1.
    fn default() -> Self {
        Self {
            height: 1.0,
            gravity: 9.81,
            tracking: 1.0,
            effort: 0.1,
        }
    }
}

impl ZmpPlanner {
    /// `h / g`.
    fn lever(&self) -> f64 {
        self.height / self.gravity
    }

    /// The weight of the acceleration including what it does to the zero-moment point.
    fn total_effort(&self) -> f64 {
        self.effort + self.tracking * self.lever() * self.lever()
    }

    /// The gains on position and velocity of the center of mass, `c̈ = −k₁ c − k₂ ċ`, if the reference is 0.
    ///
    /// Since there are only two, the Riccati equation has a solution on paper.
    pub fn gains(&self) -> Vector2<f64> {
        let total = self.total_effort();
        let first = (self.tracking / total).sqrt();
        let second = (2.0 * (first + self.tracking * self.lever() / total)).sqrt();
        Vector2::new(first, second)
    }

    /// The cost matrix for position and velocity in one direction, if the reference is 0.
    fn cost(&self) -> Matrix2<f64> {
        let (total, k) = (self.total_effort(), self.gains());
        let mixed = total * k[0] + self.tracking * self.lever();
        Matrix2::new(total * k[0] * k[1], mixed, mixed, total * k[1])
    }

    /// The best motion from `position` with `velocity` at the start of the reference, and the best feedback around it.
    ///
    /// After the end of the reference, it stays at its last value for ever.
    ///
    /// # Panics
    ///
    /// If height, gravity or one of the weights is not positive.
    pub fn plan<const D: usize>(
        &self,
        reference: &ZmpReference<D>,
        position: SVector<f64, D>,
        velocity: SVector<f64, D>,
    ) -> ZmpPlan<D> {
        assert!(
            [self.height, self.gravity, self.tracking, self.effort]
                .iter()
                .all(|&v| v > 0.0),
            "height, gravity and weights must be positive"
        );
        let k = self.gains();
        let closed = Matrix2::new(0.0, 1.0, -k[0], -k[1]);
        let inverse = Matrix2::new(-k[1] / k[0], -1.0 / k[0], 1.0, 0.0);
        let last = reference.value(reference.end());
        // How far the reference is from its end, as polynomials.
        let shifted = |i: usize| {
            let mut coefficients = reference.pieces[i].clone();
            coefficients[0] -= last;
            coefficients
        };

        // Backward: the part of the cost that is linear in the state.
        let seen = Vector2::new(1.0 + self.lever() * k[0], self.lever() * k[1]);
        let mut pieces = Vec::with_capacity(reference.pieces.len());
        let mut linear = SMatrix::<f64, 2, D>::zeros();
        for (i, times) in reference.breaks.windows(2).enumerate().rev() {
            let seconds = times[1] - times[0];
            let wanted = shifted(i);
            let mut slope = SMatrix::<f64, 2, D>::zeros();
            let mut smooth: Vec<_> = (wanted.iter().enumerate().rev())
                .map(|(power, y)| {
                    let source = seen * y.transpose() * (2.0 * self.tracking) - slope;
                    let coefficient = inverse.transpose() * source;
                    slope = coefficient * power as f64;
                    coefficient
                })
                .collect();
            smooth.reverse();
            let decaying = linear - polynomial(&smooth, seconds);
            linear = exp(&closed.transpose(), seconds) * decaying + smooth[0];
            pieces.push(PlanPiece {
                seconds,
                wanted,
                linear: smooth,
                decaying,
                state: Vec::new(),
                start: SMatrix::zeros(),
                rest: 0.0,
            });
        }
        pieces.reverse();

        // Forward: the state.
        let total = self.total_effort();
        let echo = -0.25 / (total * k[1]);
        let echo = Matrix2::new(echo / k[0], 0.0, 0.0, echo);
        let mut state = SMatrix::<f64, 2, D>::zeros();
        state.set_row(0, &(position - last).transpose());
        state.set_row(1, &velocity.transpose());
        for piece in &mut pieces {
            let mut slope = SMatrix::<f64, 2, D>::zeros();
            let mut smooth: Vec<_> = (piece.wanted.iter().zip(&piece.linear).enumerate().rev())
                .map(|(power, (y, linear))| {
                    let mut source = slope;
                    let push = self.push(linear, y);
                    source.set_row(1, &(source.row(1) - push.transpose()));
                    let coefficient = inverse * source;
                    slope = coefficient * power as f64;
                    coefficient
                })
                .collect();
            smooth.reverse();
            piece.state = smooth;
            let echoes = echo * exp(&closed.transpose(), piece.seconds) * piece.decaying;
            piece.start = state - piece.state[0] - echoes;
            state = piece.state_at(piece.seconds, &closed, &echo);
        }
        let mut plan = ZmpPlan {
            planner: *self,
            reference: reference.clone(),
            last,
            pieces,
            after: state,
            closed,
            echo,
        };
        // What is left of the cost if the state is that at the end of the reference.
        let mut rest = 0.0;
        for i in (0..plan.pieces.len()).rev() {
            rest += plan.lost(i, 0.0);
            plan.pieces[i].rest = rest;
        }
        plan
    }

    /// The acceleration that does not depend on the state.
    fn push<const D: usize>(
        &self,
        linear: &SMatrix<f64, 2, D>,
        wanted: &SVector<f64, D>,
    ) -> SVector<f64, D> {
        (linear.row(1).transpose() * 0.5 + wanted * (self.lever() * self.tracking))
            / -self.total_effort()
    }
}

/// The plan during one piece of the reference. All positions count from the end of the reference, and rows are position and
/// velocity.
#[derive(Clone, Debug, PartialEq)]
struct PlanPiece<const D: usize> {
    seconds: f64,
    /// The reference.
    wanted: Vec<SVector<f64, D>>,
    /// The linear part of the cost: this polynomial, plus `exp(Aᵀ (seconds − s)) decaying`.
    linear: Vec<SMatrix<f64, 2, D>>,
    decaying: SMatrix<f64, 2, D>,
    /// The state: this polynomial, plus `exp(A s) start`, plus an echo of the decaying part of the cost.
    state: Vec<SMatrix<f64, 2, D>>,
    start: SMatrix<f64, 2, D>,
    /// The part of the cost from the start of this piece on that does not depend on the state.
    rest: f64,
}

impl<const D: usize> PlanPiece<D> {
    fn decayed(&self, s: f64, closed: &Matrix2<f64>) -> SMatrix<f64, 2, D> {
        exp(&closed.transpose(), self.seconds - s) * self.decaying
    }

    fn linear_at(&self, s: f64, closed: &Matrix2<f64>) -> SMatrix<f64, 2, D> {
        self.decayed(s, closed) + polynomial(&self.linear, s)
    }

    fn state_at(&self, s: f64, closed: &Matrix2<f64>, echo: &Matrix2<f64>) -> SMatrix<f64, 2, D> {
        exp(closed, s) * self.start + polynomial(&self.state, s) + echo * self.decayed(s, closed)
    }
}

/// Points and weights of the Gauss–Legendre rule with 8 points, for the positive half of −1 to 1.
const GAUSS: [(f64, f64); 4] = [
    (0.183_434_642_495_649_8, 0.362_683_783_378_362),
    (0.525_532_409_916_329, 0.313_706_645_877_887_3),
    (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
    (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
];

/// The best motion of the center of mass for a reference, and the best reaction if it is somewhere else.
#[derive(Clone, Debug, PartialEq)]
pub struct ZmpPlan<const D: usize> {
    planner: ZmpPlanner,
    reference: ZmpReference<D>,
    last: SVector<f64, D>,
    pieces: Vec<PlanPiece<D>>,
    /// The state at the end of the reference.
    after: SMatrix<f64, 2, D>,
    closed: Matrix2<f64>,
    echo: Matrix2<f64>,
}

impl<const D: usize> ZmpPlan<D> {
    /// Position and velocity relative to the end of the reference.
    fn state(&self, t: f64) -> SMatrix<f64, 2, D> {
        if t >= self.reference.end() {
            return exp(&self.closed, t - self.reference.end()) * self.after;
        }
        let (i, s) = self.reference.locate(t);
        self.pieces[i].state_at(s, &self.closed, &self.echo)
    }

    /// The linear part of the cost and the distance of the reference from its end.
    fn wishes(&self, t: f64) -> (SMatrix<f64, 2, D>, SVector<f64, D>) {
        if t >= self.reference.end() {
            return (SMatrix::zeros(), SVector::zeros());
        }
        let (i, s) = self.reference.locate(t);
        let piece = &self.pieces[i];
        (
            piece.linear_at(s, &self.closed),
            polynomial(&piece.wanted, s),
        )
    }

    /// The cost that no state can avoid, during piece `i` from `from` seconds after its start on.
    fn lost(&self, i: usize, from: f64) -> f64 {
        let piece = &self.pieces[i];
        let rate = |s: f64| {
            let wanted = polynomial(&piece.wanted, s);
            let push = self
                .planner
                .push(&piece.linear_at(s, &self.closed), &wanted);
            self.planner.tracking * wanted.norm_squared()
                - self.planner.total_effort() * push.norm_squared()
        };
        // The exponentials change by a factor of e within 0.1 s at the fastest that makes sense, so this is exact up to rounding.
        let parts = ((piece.seconds - from) / 0.1).ceil().max(1.0);
        let half = 0.5 * (piece.seconds - from) / parts;
        (0..parts as usize)
            .map(|k| {
                let middle = from + half * (2 * k + 1) as f64;
                let sum = GAUSS
                    .iter()
                    .map(|(x, w)| w * (rate(middle - half * x) + rate(middle + half * x)));
                half * sum.sum::<f64>()
            })
            .sum()
    }

    /// Where the center of mass should be at time `t`.
    pub fn position(&self, t: f64) -> SVector<f64, D> {
        self.last + self.state(t).row(0).transpose()
    }

    /// How fast the center of mass should move at time `t`.
    pub fn velocity(&self, t: f64) -> SVector<f64, D> {
        self.state(t).row(1).transpose()
    }

    /// How the center of mass should accelerate at time `t`, if it is where it should be.
    pub fn acceleration(&self, t: f64) -> SVector<f64, D> {
        self.command(t, &self.position(t), &self.velocity(t))
    }

    /// Where the zero-moment point is at time `t`, if the center of mass is where it should be.
    pub fn zmp(&self, t: f64) -> SVector<f64, D> {
        self.position(t) - self.acceleration(t) * self.planner.lever()
    }

    /// The best acceleration at time `t`, wherever the center of mass is.
    pub fn command(
        &self,
        t: f64,
        position: &SVector<f64, D>,
        velocity: &SVector<f64, D>,
    ) -> SVector<f64, D> {
        let (linear, wanted) = self.wishes(t);
        let k = self.planner.gains();
        self.planner.push(&linear, &wanted) - (position - self.last) * k[0] - velocity * k[1]
    }

    /// The cost from time `t` on, from wherever the center of mass is, with the best reaction.
    pub fn cost(&self, t: f64, position: &SVector<f64, D>, velocity: &SVector<f64, D>) -> f64 {
        let (linear, _) = self.wishes(t);
        let rest = if t >= self.reference.end() {
            0.0
        } else {
            let (i, s) = self.reference.locate(t);
            self.lost(i, s) + self.pieces.get(i + 1).map_or(0.0, |next| next.rest)
        };
        let mut state = SMatrix::<f64, 2, D>::zeros();
        state.set_row(0, &(position - self.last).transpose());
        state.set_row(1, &velocity.transpose());
        state.dot(&(self.planner.cost() * state)) + state.dot(&linear) + rest
    }
}

/// The regulator of [`ZmpPlanner`] for a loop with a fixed rate, which sees the reference `W` steps ahead (preview control).
///
/// One is needed for each horizontal direction, and both can use the same gains. In each step the caller passes the
/// reference for now and the next `W − 1` steps. The answer is the best one if the reference then stays where it is. What
/// is `t` seconds ahead counts by a factor of `exp(−k₂ t / 2)`, with the second of the planner's [`gains`](ZmpPlanner::gains): `e`
/// times less every 0.7 s with the default weights, and every `√(h / g)`, or 0.3 s, if the acceleration is almost free. A
/// window of five times that leaves an error below 1 %.
///
/// It is ready for a chip: no heap, any [`Real`], and always the same work, `W + 2` multiplications and `2 W + 3` additions. For 1.6 s
/// at 200 Hz it needs `W = 320`, which is 1.3 kB for the gains and as much for the reference in `f32`. Since the
/// reference moves on by one place per step, keep it in a ring buffer and pass a copy, or keep the footsteps and compute it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Preview<T, const W: usize> {
    /// The gains on position and velocity.
    pub feedback: [T; 2],
    /// The gains on the reference, from now on, as far as it differs from the last one seen.
    pub ahead: [T; W],
}

impl<T: Real, const W: usize> Preview<T, W> {
    /// The gains for steps of `seconds`, during which the acceleration stays the same.
    ///
    /// The cost is that of the planner, sampled at each step. `None` if a number is not positive or `W` is 0.
    pub fn new(planner: &ZmpPlanner, seconds: f64) -> Option<Self> {
        let ZmpPlanner {
            height,
            gravity,
            tracking,
            effort,
        } = *planner;
        let valid = [height, gravity, tracking, effort, seconds]
            .iter()
            .all(|&v| v > 0.0 && v.is_finite());
        if !valid || W == 0 {
            return None;
        }
        let lever = planner.lever();
        let (q, r) = (tracking * seconds, effort * seconds);
        let a = Matrix2::new(1.0, seconds, 0.0, 1.0);
        let b = Vector2::new(0.5 * seconds * seconds, seconds);
        // Position and zero-moment point are the same without an acceleration.
        let look = Vector2::new(1.0, 0.0);
        let gain = |s: &Matrix2<f64>| {
            let total = r + q * lever * lever + b.dot(&(s * b));
            ((a.transpose() * s * b - look * (lever * q)) / total, total)
        };
        // The Riccati equation, from the answer for continuous time.
        let mut s = planner.cost();
        for _ in 0..100_000 {
            let (k, total) = gain(&s);
            let next =
                a.transpose() * s * a + look * look.transpose() * q - k * k.transpose() * total;
            let change = (next - s).amax();
            s = (next + next.transpose()) * 0.5;
            if change <= 1e-15 * s.amax() {
                break;
            }
        }
        let (k, total) = gain(&s);
        let closed = a - b * k.transpose();
        let mut seen = (look + k * lever) * q;
        let mut ahead = [T::zero(); W];
        ahead[0] = real(-lever * q / total);
        for entry in &mut ahead[1..] {
            *entry = real(b.dot(&seen) / total);
            seen = closed.transpose() * seen;
        }
        Some(Self {
            feedback: [real(k[0]), real(k[1])],
            ahead,
        })
    }

    /// The best acceleration of the center of mass until the next step.
    ///
    /// `reference` is where the zero-moment point should be now and in the next steps. `None` if a number is not finite.
    pub fn command(&self, position: T, velocity: T, reference: &[T; W]) -> Option<T> {
        // Everything counts from the last reference. Small numbers keep more digits in `f32`.
        let last = reference[W - 1];
        let sum = self
            .ahead
            .iter()
            .zip(reference)
            .fold(T::zero(), |sum, (&gain, &y)| sum + gain * (y - last));
        let push = sum - self.feedback[0] * (position - last) - self.feedback[1] * velocity;
        push.is_finite().then_some(push)
    }
}

#[cfg(test)]
mod tests {
    use skeg::nalgebra::Vector1;

    use super::*;

    fn walk() -> ZmpReference<2> {
        let feet = [0.0_f64, 0.5, 1.0, 1.5].map(|x| Vector2::new(x, 0.1 * (4.0 * x - 1.0).cos()));
        ZmpReference::footsteps(&feet, 1.0, 0.5)
    }

    #[test]
    fn a_reference_goes_from_foot_to_foot() {
        let line = ZmpReference::footsteps(&[Vector1::new(1.0), Vector1::new(3.0)], 1.0, 0.5);
        for (t, y) in [
            (-1.0, 1.0),
            (0.5, 1.0),
            (1.25, 2.0),
            (1.5, 3.0),
            (2.0, 3.0),
            (9.0, 3.0),
        ] {
            assert!((line.value(t)[0] - y).abs() < 1e-14, "{t}");
        }
        assert_eq!((line.start(), line.end()), (0.0, 2.5));
    }

    #[test]
    fn a_plan_obeys_the_pendulum() {
        let (x, v) = (Vector2::new(0.1, -0.05), Vector2::new(0.2, 0.0));
        let plan = ZmpPlanner::default().plan(&walk(), x, v);
        assert!((plan.position(0.0) - x).amax() < 1e-13);
        assert!((plan.velocity(0.0) - v).amax() < 1e-13);
        let d = 1e-5;
        for t in [0.3, 1.2, 2.0, 3.1, 5.4, 6.0] {
            let velocity = (plan.position(t + d) - plan.position(t - d)) / (2.0 * d);
            let acceleration = (plan.velocity(t + d) - plan.velocity(t - d)) / (2.0 * d);
            assert!((velocity - plan.velocity(t)).amax() < 1e-8, "{t}");
            assert!((acceleration - plan.acceleration(t)).amax() < 1e-8, "{t}");
        }
        // No jumps where the pieces meet, and at rest above the last foot in the end.
        for t in [1.0, 1.5, 5.5] {
            assert!((plan.position(t - 1e-12) - plan.position(t)).amax() < 1e-11);
        }
        let end = walk().value(9.0);
        assert!((plan.position(40.0) - end).amax() < 1e-12 && plan.velocity(40.0).amax() < 1e-12);
    }

    #[test]
    fn the_cost_is_what_the_plan_pays() {
        let planner = ZmpPlanner::default();
        let (x, v) = (Vector2::new(0.1, -0.05), Vector2::new(0.2, 0.0));
        let plan = planner.plan(&walk(), x, v);
        let rate = |t: f64| {
            let miss = plan.zmp(t) - walk().value(t);
            miss.norm_squared() + 0.1 * plan.acceleration(t).norm_squared()
        };
        // Simpson's rule, with an error that falls with the fourth power of the step.
        let steps = 5000;
        let h = 25.0 / f64::from(steps);
        let sum: f64 = (0..steps)
            .map(|k| {
                let t = f64::from(k) * h;
                (rate(t) + 4.0 * rate(t + 0.5 * h) + rate(t + h)) * h / 6.0
            })
            .sum();
        assert!((sum - plan.cost(0.0, &x, &v)).abs() < 1e-9, "{sum}");
    }

    #[test]
    fn preview_needs_sensible_numbers() {
        let planner = ZmpPlanner::default();
        assert_eq!(Preview::<f64, 10>::new(&planner, 0.0), None);
        assert_eq!(Preview::<f64, 0>::new(&planner, 0.01), None);
        assert_eq!(
            Preview::<f64, 10>::new(
                &ZmpPlanner {
                    height: f64::NAN,
                    ..planner
                },
                0.01
            ),
            None
        );
        let preview = Preview::<f32, 10>::new(&planner, 0.01).expect("fine");
        assert_eq!(preview.command(f32::NAN, 0.0, &[0.0; 10]), None);
        let mut reference = [0.0; 10];
        reference[3] = f32::INFINITY;
        assert_eq!(preview.command(0.0, 0.0, &reference), None);
        // At rest above a reference that stays, there is nothing to do.
        assert_eq!(preview.command(2.5, 0.0, &[2.5; 10]), Some(0.0));
    }
}
