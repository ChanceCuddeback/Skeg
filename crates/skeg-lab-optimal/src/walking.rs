//! Simple models of walking and running.
//!
//! * [`RimlessWheel`]: a wheel without a rim rolls down a slope from spoke to spoke. What it gains by going down
//!   it loses at each impact, so there is one speed that repeats, with formulas for everything.
//! * [`CompassGait`]: two stiff legs with a hip walk down a slope without a motor. A motor at the hip can
//!   make that more robust: see [`OrbitLqr`](crate::transverse::OrbitLqr).
//! * [`Slip`]: a mass on a springy leg without mass runs and loses no energy (the spring-loaded inverted pendulum).
//!   The angle at which the leg touches down is the only input, once per step, and is enough to choose the
//!   height of the next flight ([`Slip::deadbeat`]).
//!
//! All are [`Hybrid`] systems. The parameters are those of Drake and of the notes. Angles are measured from upright,
//! and grow downhill for the wheel and the compass gait. Feet do not slide, and the change from one leg to the other
//! takes no time.

use core::f64::consts::PI;

use skeg::{
    nalgebra::{SVector, Vector1, Vector2, Vector4},
    optimize::Number,
    real::{Real, real},
};

use crate::hybrid::{Edge, Hybrid, Precision, return_map};

/// Spokes without a rim, with all mass at the hub, on a slope. State `(θ, θ̇)` of the spoke on the ground. No inputs.
///
/// Edge 0 is a step downhill and edge 1 a step uphill.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RimlessWheel {
    /// Length of the spokes in m.
    pub length: f64,
    /// Number of spokes.
    pub spokes: u32,
    /// Slope of the ground in rad.
    pub slope: f64,
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for RimlessWheel {
    /// Drake's: 8 spokes of 1 m on a slope of 0.08 rad.
    fn default() -> Self {
        Self {
            length: 1.0,
            spokes: 8,
            slope: 0.08,
            gravity: 9.81,
        }
    }
}

impl RimlessWheel {
    /// The step downhill.
    pub const DOWN: usize = 0;
    /// The step uphill.
    pub const UP: usize = 1;

    /// Half the angle between two spokes, `α`.
    pub fn half_angle(&self) -> f64 {
        PI / f64::from(self.spokes)
    }

    /// The angle just after a step downhill. Just before the next, it is [`after_up`](Self::after_up).
    pub fn after_down(&self) -> f64 {
        self.slope - self.half_angle()
    }

    /// The angle just after a step uphill.
    pub fn after_up(&self) -> f64 {
        self.slope + self.half_angle()
    }

    /// The part of the speed that is left after an impact.
    fn kept(&self) -> f64 {
        (2.0 * self.half_angle()).cos()
    }

    /// What a step downhill adds to `θ̇²`.
    fn gain(&self) -> f64 {
        4.0 * self.gravity / self.length * self.half_angle().sin() * self.slope.sin()
    }

    /// How fast it has to be after a step to get over the spoke, downhill and uphill: positive and negative.
    /// The first is 0 if the slope is so steep that the hub starts beyond the spoke.
    pub fn thresholds(&self) -> [f64; 2] {
        let over = |angle: f64| (2.0 * self.gravity / self.length * (1.0 - angle.cos())).sqrt();
        let down = if self.after_down() < 0.0 {
            over(self.after_down())
        } else {
            0.0
        };
        [down, -over(self.after_up())]
    }

    /// The speed just after the next impact, from that just after the last one, by a formula.
    ///
    /// The wheel starts at [`after_down`](Self::after_down) if `speed` is positive and at [`after_up`](Self::after_up) if
    /// it is negative. `None` exactly at one of the [`thresholds`](Self::thresholds), where it stops on top of a spoke.
    pub fn next_speed(&self, speed: f64) -> Option<f64> {
        let [down, up] = self.thresholds();
        let steep = self.after_down() >= 0.0;
        if speed > down || (steep && speed >= 0.0) {
            Some(self.kept() * (speed * speed + self.gain()).sqrt())
        } else if speed < up {
            Some(-self.kept() * (speed * speed - self.gain()).sqrt())
        } else if speed > up && speed < down {
            // It falls back on the spoke that it came from.
            Some(-self.kept() * speed)
        } else {
            None
        }
    }

    /// The speed just after an impact that repeats, if there is one. From any faster start, and from most slower
    /// ones, the wheel ends up there.
    pub fn rolling_speed(&self) -> Option<f64> {
        let speed = self.gain().sqrt() / (2.0 * self.half_angle()).tan();
        (speed > self.thresholds()[0]).then_some(speed)
    }

    /// By how much a small error of the [`rolling_speed`](Self::rolling_speed) shrinks per step: `cos²(2α)`.
    pub fn multiplier(&self) -> f64 {
        self.kept() * self.kept()
    }
}

impl Hybrid<2, 0> for RimlessWheel {
    fn rates<S: Real, T: Number<S>>(
        &self,
        _mode: usize,
        x: &Vector2<T>,
        _u: &SVector<T, 0>,
    ) -> Vector2<T> {
        Vector2::new(x[1], x[0].sin() * real::<S>(self.gravity / self.length))
    }

    fn edges(&self) -> &[Edge] {
        const { &[Edge::wall(0, 0), Edge::wall(0, 0)] }
    }

    fn guard<S: Real, T: Number<S>>(&self, edge: usize, x: &Vector2<T>, _u: &SVector<T, 0>) -> T {
        if edge == Self::DOWN {
            T::constant(self.after_up()) - x[0]
        } else {
            x[0] - T::constant(self.after_down())
        }
    }

    fn reset<S: Real, T: Number<S>>(
        &self,
        edge: usize,
        x: &Vector2<T>,
        _u: &SVector<T, 0>,
    ) -> Vector2<T> {
        // The angular momentum about the new foot stays the same.
        let angle = if edge == Self::DOWN {
            self.after_down()
        } else {
            self.after_up()
        };
        Vector2::new(T::constant(angle), x[1] * real::<S>(self.kept()))
    }
}

/// Two stiff legs with a point mass each and one at the hip, on a slope, with a motor at the hip.
///
/// State `(θ, φ, θ̇, φ̇)`: angles of the standing and of the swinging leg from upright. The input is the torque in N m
/// from the standing to the swinging leg. The only edge is the step: the legs change roles. The swinging foot passes
/// through the ground in the middle of a step, as if it was lifted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompassGait {
    /// Mass at the hip in kg.
    pub hip: f64,
    /// Mass of each leg in kg.
    pub leg: f64,
    /// Length of the legs in m.
    pub length: f64,
    /// From the hip to the mass of a leg in m.
    pub center: f64,
    /// Slope of the ground in rad.
    pub slope: f64,
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for CompassGait {
    /// Drake's.
    fn default() -> Self {
        Self {
            hip: 10.0,
            leg: 5.0,
            length: 1.0,
            center: 0.5,
            slope: 0.0525,
            gravity: 9.81,
        }
    }
}

impl CompassGait {
    /// Kinetic plus potential energy, with the standing foot at height 0.
    pub fn energy(&self, x: &Vector4<f64>) -> f64 {
        let (l, b) = (self.length, self.center);
        let a = l - b;
        let (stand, swing) = (x[2], x[3]);
        let turning = (self.hip + self.leg) * l * l + self.leg * a * a;
        let kinetic = 0.5 * turning * stand * stand + 0.5 * self.leg * b * b * swing * swing
            - self.leg * l * b * (x[0] - x[1]).cos() * stand * swing;
        let height = (self.hip * l + self.leg * (a + l)) * x[0].cos() - self.leg * b * x[1].cos();
        kinetic + self.gravity * height
    }

    /// How far apart the feet are when both are on the ground, in m.
    pub fn stride(&self, x: &Vector4<f64>) -> f64 {
        2.0 * self.length * (0.5 * (x[0] - x[1]).abs()).sin()
    }
}

impl Hybrid<4, 1> for CompassGait {
    fn rates<S: Real, T: Number<S>>(
        &self,
        _mode: usize,
        x: &Vector4<T>,
        u: &Vector1<T>,
    ) -> Vector4<T> {
        let c = real::<S>;
        let (l, b) = (self.length, self.center);
        let a = l - b;
        let (sin, cos) = (x[0] - x[1]).sin_cos();
        // The mass matrix ((m1, m12), (m12, m2)).
        let m1 = c((self.hip + self.leg) * l * l + self.leg * a * a);
        let m2 = c(self.leg * b * b);
        let m12 = -cos * c(self.leg * l * b);
        let whirl = sin * c(self.leg * l * b);
        let first = whirl * x[3] * x[3]
            + x[0].sin() * c((self.hip * l + self.leg * (a + l)) * self.gravity)
            - u[0];
        let second = u[0] - whirl * x[2] * x[2] - x[1].sin() * c(self.leg * b * self.gravity);
        let determinant = -(m12 * m12) + m1 * m2;
        Vector4::new(
            x[2],
            x[3],
            (first * m2 - m12 * second) / determinant,
            (second * m1 - m12 * first) / determinant,
        )
    }

    fn edges(&self) -> &[Edge] {
        const { &[Edge::wall(0, 0)] }
    }

    fn guard<S: Real, T: Number<S>>(&self, _edge: usize, x: &Vector4<T>, _u: &Vector1<T>) -> T {
        // Both feet are on the ground if the slope is halfway between the legs. That only counts when the
        // swinging leg is in front.
        let above = T::constant(2.0 * self.slope) - x[0] - x[1];
        let behind = x[1] - x[0];
        if behind.value() > above.value() {
            behind
        } else {
            above
        }
    }

    fn reset<S: Real, T: Number<S>>(
        &self,
        _edge: usize,
        x: &Vector4<T>,
        _u: &Vector1<T>,
    ) -> Vector4<T> {
        let c = real::<S>;
        let (l, b, m) = (self.length, self.center, self.leg);
        let a = l - b;
        let cos = (x[0] - x[1]).cos();
        // Two angular momenta stay the same: that of everything about the foot that lands, and that of the leg
        // that lifts off about the hip.
        let whole =
            cos * x[2] * c(self.hip * l * l + 2.0 * m * a * l) - (x[2] + x[3]) * c(m * a * b);
        let leg = -x[2] * c(m * a * b);
        // As functions of the new rates: ((p, q), (r, s)) (θ̇, φ̇).
        let r = -cos * c(m * l * b);
        let s = c(m * b * b);
        let p = r + c(self.hip * l * l + m * (a * a + l * l));
        let q = r + s;
        let determinant = p * s - q * r;
        Vector4::new(
            x[1],
            x[0],
            (whole * s - q * leg) / determinant,
            (p * leg - r * whole) / determinant,
        )
    }
}

/// A point mass on a springy leg without mass that runs on flat ground (the spring-loaded inverted pendulum).
///
/// The input is the angle `θ` of the leg in the air in rad, positive if the foot is in front of the mass. There are three
/// modes, one after the other:
///
/// * 0, [`FALL`](Self::FALL): in the air on the way down, state `(x, z, ẋ, ż)`,
/// * 1, [`STANCE`](Self::STANCE): on the ground, state `(r, θ, ṙ, θ̇)`, with length `r` and angle `θ` of the leg,
/// * 2, [`RISE`](Self::RISE): in the air on the way up, state as in 0.
///
/// Each mode ends with the edge of the same number. In the air, `x` is measured from where the foot last stood, or from
/// the start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slip {
    /// Mass in kg.
    pub mass: f64,
    /// Length of the leg without load in m.
    pub length: f64,
    /// Stiffness of the leg in N/m.
    pub stiffness: f64,
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for Slip {
    /// Those of the notes, after Geyer: a person of 80 kg with legs of 1 m, and a stiffness of 10.7 weights per leg length.
    fn default() -> Self {
        Self {
            mass: 80.0,
            length: 1.0,
            stiffness: 10.7 * 80.0 * 9.81,
            gravity: 9.81,
        }
    }
}

/// A flight and a stance of a [`Slip`], from one highest point to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hop {
    /// The next highest point: height in m.
    pub height: f64,
    /// The forward speed there in m/s. Negative if the runner did not get over its foot and goes back.
    pub speed: f64,
    /// How far it went in m.
    pub distance: f64,
    /// How long it took in seconds.
    pub seconds: f64,
    /// The change of the next height by the height at the start, with the same energy.
    pub by_height: f64,
    /// The change of the next height by the touchdown angle, in m/rad.
    pub by_angle: f64,
}

impl Slip {
    /// In the air on the way down. Ends with the touchdown.
    pub const FALL: usize = 0;
    /// On the ground. Ends when the leg is back to its full length.
    pub const STANCE: usize = 1;
    /// In the air on the way up. Ends at the highest point (the apex).
    pub const RISE: usize = 2;

    /// Kinetic, potential and spring energy in this mode. It never changes.
    pub fn energy(&self, mode: usize, x: &Vector4<f64>) -> f64 {
        let (speed2, height, short) = if mode == Self::STANCE {
            let turning = x[0] * x[3];
            (
                x[2] * x[2] + turning * turning,
                x[0] * x[1].cos(),
                self.length - x[0],
            )
        } else {
            (x[2] * x[2] + x[3] * x[3], x[1], 0.0)
        };
        0.5 * self.mass * speed2
            + self.mass * self.gravity * height
            + 0.5 * self.stiffness * short * short
    }

    /// The energy in J of `ratio` times the weight times the leg length. The notes use 1.61.
    pub fn scaled_energy(&self, ratio: f64) -> f64 {
        ratio * self.mass * self.gravity * self.length
    }

    /// The forward speed at the highest point if that is at `height`. `None` if the energy is not enough to get there.
    pub fn apex_speed(&self, energy: f64, height: f64) -> Option<f64> {
        let speed2 = 2.0 * (energy / self.mass - self.gravity * height);
        (speed2 >= 0.0).then_some(speed2.sqrt())
    }

    /// From one highest point to the next, running forward, with the leg at `angle` at the touchdown (the apex-to-apex map).
    ///
    /// `None` if there is no next: the foot would be in the ground already at the start, the energy is not enough for that
    /// `height`, the runner stops at the top, or it falls down.
    pub fn hop(&self, precision: &Precision, energy: f64, height: f64, angle: f64) -> Option<Hop> {
        let speed = self.apex_speed(energy, height)?;
        if speed == 0.0 || height <= self.length * angle.cos() || angle.abs() >= 0.5 * PI {
            return None;
        }
        let start = Vector4::new(0.0, height, speed, 0.0);
        // A leg swings back within half a period of the spring or so. Much later, it lies on the ground.
        let limit = (2.0 * height / self.gravity).sqrt()
            + 10.0 * PI * (self.mass / self.stiffness).sqrt()
            + 2.0 * (2.0 * energy / self.mass).sqrt() / self.gravity;
        let map = return_map(
            self,
            precision,
            Self::RISE,
            &start,
            &Vector1::new(angle),
            limit,
        )?;
        if map.edges != [Self::FALL, Self::STANCE, Self::RISE] || map.state[1] <= 0.0 {
            return None;
        }
        // The foot lands ahead of where the mass is at the touchdown.
        let fall = (2.0 * (height - self.length * angle.cos()) / self.gravity).sqrt();
        let foot = speed * fall + self.length * angle.sin();
        // More height with the same energy means less speed.
        let same_energy = Vector4::new(0.0, 1.0, -self.gravity / speed, 0.0);
        Some(Hop {
            height: map.state[1],
            speed: map.state[2],
            distance: foot + map.state[0],
            seconds: map.seconds,
            by_height: map.by_state.row(1).transpose().dot(&same_energy),
            by_angle: map.by_input[1],
        })
    }

    /// The touchdown angle after which the next highest point is at `target`, in one step (deadbeat control).
    ///
    /// Looks between the angles `within`, on the way from the first to the second, so that of two solutions the one closer
    /// to the first is found. `None` if there is none.
    pub fn deadbeat(
        &self,
        precision: &Precision,
        energy: f64,
        height: f64,
        target: f64,
        within: [f64; 2],
    ) -> Option<f64> {
        const PARTS: u32 = 24;
        let off = |angle| {
            let hop = self.hop(precision, energy, height, angle)?;
            (hop.speed > 0.0).then_some((hop.height - target, hop.by_angle))
        };
        let grid = |i: u32| within[0] + (within[1] - within[0]) * f64::from(i) / f64::from(PARTS);
        let mut last: Option<(f64, f64)> = None;
        for angle in (0..=PARTS).map(grid) {
            let Some((gap, _)) = off(angle) else {
                last = None;
                continue;
            };
            if gap == 0.0 {
                return Some(angle);
            }
            if let Some((other, other_gap)) = last
                && other_gap * gap < 0.0
            {
                return bracketed_newton(off, (other, other_gap), angle);
            }
            last = Some((angle, gap));
        }
        None
    }
}

/// Newton's method for `f(x).0 = 0` between `a` and `b`, where `f` has different signs, with halving as a safety net.
fn bracketed_newton(
    f: impl Fn(f64) -> Option<(f64, f64)>,
    (mut a, value): (f64, f64),
    mut b: f64,
) -> Option<f64> {
    let sign = value.signum();
    let mut x = 0.5 * (a + b);
    for _ in 0..100 {
        let (value, slope) = f(x)?;
        if value * sign > 0.0 {
            a = x;
        } else {
            b = x;
        }
        let newton = x - value / slope;
        let next = if (newton - a) * (newton - b) < 0.0 {
            newton
        } else {
            0.5 * (a + b)
        };
        if (next - x).abs() < 1e-13 {
            return Some(next);
        }
        x = next;
    }
    Some(x)
}

impl Hybrid<4, 1> for Slip {
    fn rates<S: Real, T: Number<S>>(
        &self,
        mode: usize,
        x: &Vector4<T>,
        _u: &Vector1<T>,
    ) -> Vector4<T> {
        let c = real::<S>;
        if mode != Self::STANCE {
            return Vector4::new(x[2], x[3], T::zero(), T::constant(-self.gravity));
        }
        let (sin, cos) = x[1].sin_cos();
        let push = (-x[0] + c(self.length)) * c(self.stiffness / self.mass);
        Vector4::new(
            x[2],
            x[3],
            push + x[0] * x[3] * x[3] - cos * c(self.gravity),
            (sin * c(self.gravity) - x[2] * x[3] * c(2.0)) / x[0],
        )
    }

    fn edges(&self) -> &[Edge] {
        const { &[Edge::wall(0, 1), Edge::wall(1, 2), Edge::mark(2, 0)] }
    }

    fn guard<S: Real, T: Number<S>>(&self, edge: usize, x: &Vector4<T>, u: &Vector1<T>) -> T {
        let length = T::constant(self.length);
        match edge {
            Self::FALL => x[1] - length * u[0].cos(),
            Self::STANCE => length - x[0],
            _ => x[3],
        }
    }

    fn reset<S: Real, T: Number<S>>(
        &self,
        edge: usize,
        x: &Vector4<T>,
        u: &Vector1<T>,
    ) -> Vector4<T> {
        let length = real::<S>(self.length);
        match edge {
            Self::FALL => {
                let (sin, cos) = u[0].sin_cos();
                Vector4::new(
                    T::from(length),
                    u[0],
                    x[3] * cos - x[2] * sin,
                    -(x[2] * cos + x[3] * sin) / length,
                )
            }
            Self::STANCE => {
                let (sin, cos) = x[1].sin_cos();
                let turning = x[0] * x[3];
                Vector4::new(
                    -(x[0] * sin),
                    x[0] * cos,
                    -(x[2] * sin) - turning * cos,
                    x[2] * cos - turning * sin,
                )
            }
            _ => *x,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        System,
        hybrid::{Ending, InMode, find_cycle, simulate},
    };

    const fn precise() -> Precision {
        Precision {
            tolerance: 1e-12,
            max_step: 0.01,
            event: 1e-13,
            max_events: 200,
        }
    }

    #[test]
    fn a_wheel_steps_as_the_formula_says() {
        for slope in [0.08, 0.0, 0.5] {
            let wheel = RimlessWheel {
                slope,
                ..RimlessWheel::default()
            };
            let none = SVector::<f64, 0>::zeros();
            for speed in [3.0, 1.2, 0.5, -0.4, -2.2, -5.0] {
                let angle = if speed > 0.0 {
                    wheel.after_down()
                } else {
                    wheel.after_up()
                };
                let start = Vector2::new(angle, speed);
                let once = Precision {
                    max_events: 1,
                    ..precise()
                };
                let run = simulate(&wheel, &once, 0, start, 20.0, |_| none);
                let next = wheel.next_speed(speed).expect("not at a threshold");
                assert!(
                    (run.state[1] - next).abs() < 1e-10,
                    "{slope} {speed}: {next}"
                );
            }
        }
    }

    #[test]
    fn a_wheel_rolls_only_if_it_is_steep_enough() {
        let wheel = RimlessWheel::default();
        let speed = wheel.rolling_speed().expect("it rolls");
        assert!((wheel.next_speed(speed).expect("it rolls") - speed).abs() < 1e-14);
        let d = 1e-6;
        let slope = (wheel.next_speed(speed + d).expect("it rolls")
            - wheel.next_speed(speed - d).expect("it rolls"))
            / (2.0 * d);
        assert!((slope - wheel.multiplier()).abs() < 1e-9);
        let flat = RimlessWheel {
            slope: 0.03,
            ..wheel
        };
        assert_eq!(flat.rolling_speed(), None);
        assert_eq!(wheel.next_speed(wheel.thresholds()[0]), None);
    }

    #[test]
    fn a_wheel_at_rest_does_not_sink_into_the_ground() {
        let wheel = RimlessWheel::default();
        let start = Vector2::new(wheel.after_down(), 0.0);
        let run = simulate(&wheel, &precise(), 0, start, 1.0, |_| SVector::zeros());
        assert_eq!(run.ending, Ending::TooManyEvents);
        assert!(run.time < 1e-6);
    }

    #[test]
    fn the_hip_motor_is_the_only_source_of_energy() {
        // The energy changes by torque times the rate of the angle between the legs.
        let walker = CompassGait {
            center: 0.4,
            ..CompassGait::default()
        };
        let within = InMode {
            system: &walker,
            mode: 0,
        };
        let x = Vector4::new(0.2, -0.3, 1.0, -2.0);
        for torque in [0.0, 3.0] {
            let rates = within.f(&x, &Vector1::new(torque));
            let d = 1e-6;
            let power =
                (walker.energy(&(x + rates * d)) - walker.energy(&(x - rates * d))) / (2.0 * d);
            assert!((power - torque * (x[3] - x[2])).abs() < 1e-6, "{power}");
        }
    }

    #[test]
    fn an_impact_takes_energy() {
        let walker = CompassGait::default();
        let before = Vector4::new(0.3 + walker.slope, -0.3 + walker.slope, 1.5, 1.8);
        let after = walker.reset::<f64, f64>(0, &before, &Vector1::zeros());
        assert_eq!((after[0], after[1]), (before[1], before[0]));
        // The height of the foot changes too, so only the kinetic energy counts.
        let kinetic = |x: &Vector4<f64>| {
            walker.energy(x) - walker.energy(&Vector4::new(x[0], x[1], 0.0, 0.0))
        };
        assert!(kinetic(&after) < kinetic(&before));
        assert!((walker.stride(&after) - 2.0 * 0.3_f64.sin()).abs() < 1e-14);
    }

    #[test]
    fn a_runner_keeps_its_energy() {
        let runner = Slip::default();
        let energy = runner.scaled_energy(1.61);
        let start = Vector4::new(
            0.0,
            0.9,
            runner.apex_speed(energy, 0.9).expect("enough"),
            0.0,
        );
        let angle = Vector1::new(30_f64.to_radians());
        let run = simulate(&runner, &precise(), Slip::FALL, start, 3.0, |_| angle);
        assert!(run.events.len() > 9);
        for piece in &run.pieces {
            for x in &piece.path.states {
                assert!((runner.energy(piece.mode, x) / energy - 1.0).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn one_angle_is_enough_to_choose_the_next_height() {
        let runner = Slip::default();
        let energy = runner.scaled_energy(1.61);
        let within = [35_f64.to_radians(), 20_f64.to_radians()];
        for (height, target) in [(0.9, 0.95), (1.0, 0.9), (0.95, 0.95)] {
            let angle = runner
                .deadbeat(&precise(), energy, height, target, within)
                .expect("in reach");
            let hop = runner
                .hop(&precise(), energy, height, angle)
                .expect("it runs");
            assert!((hop.height - target).abs() < 1e-10);
        }
        assert_eq!(runner.deadbeat(&precise(), energy, 0.9, 1.6, within), None);
        assert_eq!(
            runner.hop(&precise(), energy, 0.8, 0.5),
            None,
            "foot in the ground"
        );
        assert_eq!(runner.hop(&precise(), energy, 1.7, 0.5), None, "too high");
        assert_eq!(runner.hop(&precise(), energy, f64::NAN, 0.5), None);
    }

    #[test]
    fn a_compass_gait_repeats_itself() {
        let walker = CompassGait::default();
        let guess = Vector4::new(-0.218, 0.323, 1.09, 0.37);
        let cycle = find_cycle(&walker, &precise(), 0, &guess, &Vector1::zeros(), 3.0)
            .expect("a good guess");
        assert!(cycle.multipliers().iter().all(|m| m.norm() < 1.0));
        assert_eq!(cycle.pieces.len(), 1);
    }
}
