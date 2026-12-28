//! Smooth paths that a quadrotor can follow exactly.
//!
//! A quadrotor has fewer motors than ways to move, so most motions are impossible. But choose *any* smooth path of its
//! center (and its heading): there is one tilt and one set of thrusts that produces it, and formulas for both. (The system is
//! *differentially flat*, after Fliess, Murray and others; for quadrotors in space, after Mellinger and
//! Kumar.) So a plan is a smooth curve through some points, which is a quadratic program, and the
//! dynamics take care of themselves.
//!
//! [`SmoothPath`] finds the curve, and [`planar`] and [`Airframe::follow`] turn it into states and inputs.
//!
//! ```
//! use skeg_lab_optimal::{flatness::{SmoothPath, planar}, nalgebra::Vector2, systems::PlanarQuadrotor};
//!
//! // From rest to rest by way of (1, 2).
//! let points = [Vector2::zeros(), Vector2::new(1.0, 2.0), Vector2::new(3.0, 1.0)];
//! let path = SmoothPath::minimum_snap(&[0.0, 1.0, 2.0], &points).solve()?;
//! let (state, thrusts) = planar(&PlanarQuadrotor::default(), &path, 1.0);
//! assert!((state.xy() - points[1]).amax() < 1e-9);
//! // Moving to the right needs a tilt to the right, which is negative.
//! assert!(planar(&PlanarQuadrotor::default(), &path, 0.2).0[2] < 0.0);
//! assert!(thrusts.min() > 0.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What it cannot do
//!
//! It does not know the limits of the motors. Check the thrusts, and take more time if they are too large. The time at each
//! point is given, not searched for. There is no formula where a quadrotor would have to fall freely, because then every
//! tilt will do.

use nalgebra::{Matrix4, SVector, Vector2, Vector3, Vector4, Vector6};
use skeg::optimize::{Number, Slope};

use crate::{
    nlp::{Entry, Range, SparseQp},
    qp::NoSolution,
    systems::PlanarQuadrotor,
    transcription::twice::Twice,
};

/// Polynomials one after the other, each in the time since its start.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewisePolynomial<const D: usize> {
    /// Where the pieces start, and where the last one ends. Increasing.
    pub breaks: Vec<f64>,
    /// The coefficients of each piece: of 1, `t`, `t²`, and so on.
    pub coefficients: Vec<Vec<SVector<f64, D>>>,
}

impl<const D: usize> PiecewisePolynomial<D> {
    /// The derivative of this order at time `t`; order 0 is the value. Before the start and after the
    /// end, the first and the last piece go on.
    pub fn derivative(&self, t: f64, order: usize) -> SVector<f64, D> {
        let k = piece(&self.breaks, t);
        let t = t - self.breaks[k];
        let all = &self.coefficients[k];
        (order..all.len())
            .rev()
            .fold(SVector::zeros(), |sum, power| {
                sum * t + all[power] * falling(power, order)
            })
    }

    /// When it starts.
    pub fn start(&self) -> f64 {
        self.breaks[0]
    }

    /// When it ends.
    pub fn end(&self) -> f64 {
        self.breaks[self.breaks.len() - 1]
    }

    /// Value, slope and second derivative of the derivative of this order.
    fn twice(&self, t: f64, order: usize) -> [Twice<1, 1>; D] {
        let [value, slope, bend] = [0, 1, 2].map(|further| self.derivative(t, order + further));
        core::array::from_fn(|i| Twice::in_time(value[i], slope[i], bend[i]))
    }
}

/// The piece that `t` is in.
fn piece(breaks: &[f64], t: f64) -> usize {
    let after = breaks.partition_point(|&other| other <= t);
    after.clamp(1, breaks.len() - 1) - 1
}

/// `n (n − 1) … (n − k + 1)`: what differentiating `tⁿ` `k` times puts in front.
fn falling(n: usize, k: usize) -> f64 {
    (n + 1 - k..=n).map(|factor| factor as f64).product()
}

/// `baseⁿ`.
fn power_of(base: f64, n: usize) -> f64 {
    (0..n).map(|_| base).product()
}

/// What a path or one of its derivatives has to be at some time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pin<const D: usize> {
    /// When, in seconds.
    pub time: f64,
    /// Which derivative. 0 is the path itself.
    pub order: usize,
    /// The lowest values.
    pub low: SVector<f64, D>,
    /// The highest values.
    pub high: SVector<f64, D>,
}

impl<const D: usize> Pin<D> {
    /// Exactly this value.
    pub fn at(time: f64, order: usize, value: SVector<f64, D>) -> Self {
        Self {
            time,
            order,
            low: value,
            high: value,
        }
    }
}

/// A smooth curve to find: the piecewise polynomial that keeps `∫ ‖dʳz/dtʳ‖² dt` as small as the pins allow.
#[derive(Clone, Debug, PartialEq)]
pub struct SmoothPath<const D: usize> {
    /// Where the polynomials meet, with start and end. Increasing.
    pub breaks: Vec<f64>,
    /// The degree of the polynomials.
    pub degree: usize,
    /// The highest derivative that must not jump between two polynomials.
    pub continuity: usize,
    /// `r`, the order of the derivative to keep small: 4 for the snap.
    pub order: usize,
    /// Where the path has to go.
    pub pins: Vec<Pin<D>>,
}

impl<const D: usize> SmoothPath<D> {
    /// From rest to rest through `points` at these times with the least snap (the fourth derivative).
    ///
    /// The thrusts of a quadrotor depend on the snap, so this keeps them calm.
    ///
    /// # Panics
    ///
    /// If there is not one point for each time.
    pub fn minimum_snap(times: &[f64], points: &[SVector<f64, D>]) -> Self {
        assert_eq!(times.len(), points.len(), "one point for each time");
        let mut pins: Vec<_> = times
            .iter()
            .zip(points)
            .map(|(&time, &point)| Pin::at(time, 0, point))
            .collect();
        for order in 1..4 {
            for end in [times.first(), times.last()].into_iter().flatten() {
                pins.push(Pin::at(*end, order, SVector::zeros()));
            }
        }
        Self {
            breaks: times.to_vec(),
            degree: 7,
            continuity: 4,
            order: 4,
            pins,
        }
    }

    /// Finds the curve. The elements of the path do not depend on each other.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] if the pins contradict each other.
    ///
    /// # Panics
    ///
    /// If there are fewer than two breaks, they do not increase, or a pin has an order above the degree.
    pub fn solve(&self) -> Result<PiecewisePolynomial<D>, NoSolution> {
        assert!(
            self.breaks.len() >= 2 && self.breaks.windows(2).all(|b| b[0] < b[1]),
            "needs at least two increasing breaks"
        );
        assert!(
            self.pins.iter().all(|pin| pin.order <= self.degree),
            "a pin has an order above the degree"
        );
        let size = self.degree + 1;
        let lengths: Vec<f64> = self.breaks.windows(2).map(|b| b[1] - b[0]).collect();
        let mut coefficients = vec![vec![SVector::zeros(); size]; lengths.len()];
        let (p, a, scales) = self.program(&lengths);
        for element in 0..D {
            let mut targets = vec![(0.0, 0.0); (lengths.len() - 1) * (self.continuity + 1)];
            targets.extend(self.pins.iter().zip(&scales).map(|(pin, scale)| -> Range {
                (pin.low[element] * scale, pin.high[element] * scale)
            }));
            let n = lengths.len() * size;
            let best = SparseQp {
                p: p.clone(),
                q: nalgebra::DVector::zeros(n),
                a: a.clone(),
                targets,
                limits: vec![(f64::NEG_INFINITY, f64::INFINITY); n],
            }
            .solve()?;
            for (k, (piece, h)) in coefficients.iter_mut().zip(&lengths).enumerate() {
                for (power, coefficient) in piece.iter_mut().enumerate() {
                    coefficient[element] = best.x[k * size + power] / power_of(*h, power);
                }
            }
        }
        Ok(PiecewisePolynomial {
            breaks: self.breaks.clone(),
            coefficients,
        })
    }

    /// Cost, rows, and what the values of each pin are multiplied by. The unknowns are the coefficients for a time that
    /// runs from 0 to 1 in each piece, which keeps their sizes alike.
    fn program(&self, lengths: &[f64]) -> (Vec<Entry>, Vec<Entry>, Vec<f64>) {
        let size = self.degree + 1;
        let mean = lengths.iter().sum::<f64>() / lengths.len() as f64;
        let mut p = Vec::new();
        for (k, h) in lengths.iter().enumerate() {
            // ∫ (dʳz/dtʳ)² dt = h^(1−2r) ∫₀¹ (dʳz/dsʳ)² ds, here without a common factor.
            let weight = (h / mean) / power_of(h / mean, 2 * self.order);
            for i in self.order..size {
                for j in self.order..=i {
                    let power = (i + j + 1 - 2 * self.order) as f64;
                    let value = falling(i, self.order) * falling(j, self.order) / power;
                    p.push((k * size + i, k * size + j, 2.0 * weight * value));
                }
            }
        }
        let mut a = Vec::new();
        let mut row = 0;
        for k in 1..lengths.len() {
            for order in 0..=self.continuity {
                // Both sides, times the length of the first to the power of the order.
                let ratio = power_of(lengths[k - 1] / lengths[k], order);
                a.extend(
                    (order..size).map(|power| (row, (k - 1) * size + power, falling(power, order))),
                );
                if order < size {
                    a.push((row, k * size + order, -ratio * falling(order, order)));
                }
                row += 1;
            }
        }
        let mut scales = Vec::new();
        for pin in &self.pins {
            let k = piece(&self.breaks, pin.time);
            let s = (pin.time - self.breaks[k]) / lengths[k];
            a.extend((pin.order..size).map(|power| {
                let value = falling(power, pin.order) * power_of(s, power - pin.order);
                (row, k * size + power, value)
            }));
            scales.push(power_of(lengths[k], pin.order));
            row += 1;
        }
        (p, a, scales)
    }
}

/// State and thrusts of a quadrotor in a plane whose center is on `path` `(x, z)` at time `t`.
///
/// The path has to have four derivatives.
pub fn planar(
    quadrotor: &PlanarQuadrotor,
    path: &PiecewisePolynomial<2>,
    t: f64,
) -> (Vector6<f64>, Vector2<f64>) {
    let (at, speed) = (path.derivative(t, 0), path.derivative(t, 1));
    // What the rotors have to provide besides holding against gravity.
    let [x, z] = path.twice(t, 2);
    let up = z + quadrotor.gravity;
    let tilt = (-x).atan2(up);
    let lift = (x * x + up * up).sqrt().value() * quadrotor.mass;
    let (tilt, turn, spin) = tilt.time_derivatives();
    let difference = spin * quadrotor.inertia / quadrotor.arm;
    (
        Vector6::new(at.x, at.y, tilt, speed.x, speed.y, turn),
        Vector2::new(lift + difference, lift - difference) * 0.5,
    )
}

/// The parameters of a quadrotor in space. The defaults are those of Drake's `QuadrotorPlant`.
///
/// Rotor 1 is ahead, on the x axis of the body, and rotors 2, 3 and 4 follow counterclockwise. The
/// first and the third turn the body to the left, the others to the right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Airframe {
    /// Mass in kg.
    pub mass: f64,
    /// From the center to each rotor in m.
    pub arm: f64,
    /// Inertia about the axes of the body in kg m².
    pub inertia: Vector3<f64>,
    /// Torque about the axis of a rotor per thrust, in m.
    pub drag: f64,
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for Airframe {
    fn default() -> Self {
        Self {
            mass: 0.775,
            arm: 0.15,
            inertia: Vector3::new(0.0015, 0.0025, 0.0035),
            drag: 0.0245,
            gravity: 9.81,
        }
    }
}

/// How a quadrotor in space flies at some moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flight {
    /// Where its center is, in m.
    pub position: Vector3<f64>,
    /// Roll, pitch and yaw in rad: the turns about the fixed axes x, y and z, in this order.
    pub angles: Vector3<f64>,
    /// How fast its center moves, in m/s.
    pub velocity: Vector3<f64>,
    /// How fast roll, pitch and yaw change, in rad/s.
    pub angle_rates: Vector3<f64>,
    /// How fast it turns about the axes of its body, in rad/s.
    pub body_rates: Vector3<f64>,
    /// The torque about the axes of its body, in N m.
    pub torque: Vector3<f64>,
    /// The thrust of each rotor in N.
    pub thrusts: Vector4<f64>,
}

impl Airframe {
    /// How it has to fly to be on `path` `(x, y, z, yaw)` at time `t`.
    ///
    /// The path has to have four derivatives, and the yaw two. The formulas fail where the pitch is a quarter turn.
    pub fn follow(&self, path: &PiecewisePolynomial<4>, t: f64) -> Flight {
        let (at, speed) = (path.derivative(t, 0), path.derivative(t, 1));
        let [x, y, z, _] = path.twice(t, 2);
        let [.., yaw] = path.twice(t, 0);
        let up = z + self.gravity;
        // The direction of the thrust, seen by someone who looks along the yaw.
        let (sin, cos) = yaw.sin_cos();
        let (ahead, left) = (x * cos + y * sin, y * cos - x * sin);
        let pitch = ahead.atan2(up);
        let roll = (-left).atan2((ahead * ahead + up * up).sqrt());
        let lift = (x * x + y * y + up * up).sqrt().value() * self.mass;

        // The rates of the body and how fast those change.
        let [roll, pitch, yaw] = [roll, pitch, yaw].map(Twice::time_derivatives);
        let moving = |(value, slope, _): (f64, f64, f64)| Slope {
            value,
            slopes: [slope],
        };
        let turning = |(_, slope, bend): (f64, f64, f64)| Slope {
            value: slope,
            slopes: [bend],
        };
        let ((sr, cr), (sp, cp)) = (moving(roll).sin_cos(), moving(pitch).sin_cos());
        let (r, p, y) = (turning(roll), turning(pitch), turning(yaw));
        let rates: [Slope<f64, 1>; 3] = [r - y * sp, p * cr + y * cp * sr, y * cp * cr - p * sr];
        let body_rates = Vector3::from(rates.map(|rate| rate.value));
        let speeding = Vector3::from(rates.map(|rate| rate.slopes[0]));
        let torque = self.inertia.component_mul(&speeding)
            + body_rates.cross(&self.inertia.component_mul(&body_rates));

        Flight {
            position: at.xyz(),
            angles: Vector3::new(roll.0, pitch.0, yaw.0),
            velocity: speed.xyz(),
            angle_rates: Vector3::new(roll.1, pitch.1, yaw.1),
            body_rates,
            torque,
            thrusts: self.mix(lift, &torque),
        }
    }

    /// The thrust of each rotor for a total lift and a torque.
    fn mix(&self, lift: f64, torque: &Vector3<f64>) -> Vector4<f64> {
        let (roll, pitch) = (torque.x / self.arm, torque.y / self.arm);
        let yaw = torque.z / self.drag;
        // The inverse of: lift = Σ f, roll = f₂ − f₄, pitch = f₃ − f₁, yaw = f₁ − f₂ + f₃ − f₄.
        Matrix4::new(
            0.25, 0.0, -0.5, 0.25, //
            0.25, 0.5, 0.0, -0.25, //
            0.25, 0.0, 0.5, 0.25, //
            0.25, -0.5, 0.0, -0.25,
        ) * Vector4::new(lift, roll, pitch, yaw)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector1;

    use super::*;
    use crate::System;

    #[test]
    fn two_points_have_a_known_answer() {
        // The least jerk from rest to rest is 10 s³ − 15 s⁴ + 6 s⁵ (Flash and Hogan).
        let path = SmoothPath {
            breaks: vec![1.0, 3.0],
            degree: 5,
            continuity: 0,
            order: 3,
            pins: vec![
                Pin::at(1.0, 0, Vector1::new(0.0)),
                Pin::at(1.0, 1, Vector1::new(0.0)),
                Pin::at(1.0, 2, Vector1::new(0.0)),
                Pin::at(3.0, 0, Vector1::new(1.0)),
                Pin::at(3.0, 1, Vector1::new(0.0)),
                Pin::at(3.0, 2, Vector1::new(0.0)),
            ],
        };
        let path = path.solve().unwrap();
        for i in 0..=10 {
            let s = f64::from(i) / 10.0;
            let known = s.powi(3) * (10.0 - 15.0 * s + 6.0 * s * s);
            assert!((path.derivative(1.0 + 2.0 * s, 0)[0] - known).abs() < 1e-10);
        }
    }

    #[test]
    fn the_best_curve_is_smoother_than_asked_for() {
        // Where only the position is given, the least snap leaves derivatives up to 6 without a jump.
        let points = [0.0, 1.0, -0.5, 2.0].map(Vector1::new);
        let plan = SmoothPath::minimum_snap(&[0.0, 0.7, 1.5, 3.0], &points);
        assert_eq!(plan.continuity, 4);
        let path = plan.solve().unwrap();
        for k in 1..3 {
            for order in 0..7 {
                let after = path.derivative(path.breaks[k], order)[0];
                let mut before = path.clone();
                before.breaks.remove(k);
                before.coefficients.remove(k);
                let before = before.derivative(path.breaks[k], order)[0];
                let size = 1.0 + after.abs();
                assert!(
                    (after - before).abs() < 1e-6 * size,
                    "{order}: {after} {before}"
                );
            }
        }
    }

    #[test]
    fn a_corridor_only_binds_where_it_is_narrow() {
        let mut plan =
            SmoothPath::minimum_snap(&[0.0, 1.0, 2.0], &[0.0, 5.0, 2.0].map(Vector1::new));
        plan.pins[1].low[0] = -9.0;
        plan.pins[1].high[0] = 9.0;
        let free = plan.solve().unwrap();
        assert!((free.derivative(1.0, 0)[0] - 1.0).abs() < 1e-7, "halfway");
        plan.pins[1].high[0] = 0.4;
        let bound = plan.solve().unwrap();
        assert!((bound.derivative(1.0, 0)[0] - 0.4).abs() < 1e-7);
    }

    #[test]
    fn a_planar_quadrotor_that_starts_right_stays_on_the_path() {
        let quadrotor = PlanarQuadrotor::default();
        let points = [(0.0, 0.0), (2.0, 1.5), (4.0, 1.0)].map(|(x, z)| Vector2::new(x, z));
        let path = SmoothPath::minimum_snap(&[0.0, 1.0, 2.0], &points)
            .solve()
            .unwrap();
        // The rates of the model are those of the path at every moment.
        for i in 0..=20 {
            let t = 0.1 * f64::from(i);
            let (x, u) = planar(&quadrotor, &path, t);
            let rates = quadrotor.f(&x, &u);
            let d = 1e-5;
            let ahead = planar(&quadrotor, &path, t + d).0;
            let behind = planar(&quadrotor, &path, t - d).0;
            let gap = (rates - (ahead - behind) / (2.0 * d)).amax();
            assert!(gap < 1e-5 * (1.0 + rates.amax()), "{t}: {gap} {rates}");
        }
    }
}
