//! The model systems of the notes, and what every model can do.
//!
//! A [`System`] says how fast its state changes. It is written once, for any [`Number`], and
//! then serves for simulation, for exact derivatives, and inside a [`skeg`] controller on a
//! chip. The parameters are those of Drake's examples and of the notes, so results can be
//! compared directly. Angles of pendulums are measured from *hanging down*, and states list
//! all positions first and then all velocities.

use skeg::{
    nalgebra::{SMatrix, SVector, Vector1, Vector2, Vector4, Vector6},
    optimize::{Number, Slope},
    real::{Real, real},
    sim::rk4,
};

/// A model `ẋ = f(x, u)` with `N` states and `M` inputs.
pub trait System<const N: usize, const M: usize> {
    /// How fast each state changes. Smooth, and generic, so that derivatives are exact.
    ///
    /// `S` is the plain number behind `T`. In a body, `real::<S>(self.mass)` turns a parameter into one.
    fn rates<S: Real, T: Number<S>>(&self, x: &SVector<T, N>, u: &SVector<T, M>) -> SVector<T, N>;

    /// `f(x, u)` in plain numbers.
    fn f(&self, x: &SVector<f64, N>, u: &SVector<f64, M>) -> SVector<f64, N> {
        self.rates::<f64, f64>(x, u)
    }

    /// The Jacobians `∂f/∂x` and `∂f/∂u`, exact up to rounding.
    fn jacobians(
        &self,
        x: &SVector<f64, N>,
        u: &SVector<f64, M>,
    ) -> (SMatrix<f64, N, N>, SMatrix<f64, N, M>) {
        let a = self.rates::<f64, Slope<f64, N>>(&varying(x), &u.map(Into::into));
        let b = self.rates::<f64, Slope<f64, M>>(&x.map(Into::into), &varying(u));
        (jacobian(&a), jacobian(&b))
    }

    /// The state after `dt` seconds with a constant input: one step of fourth-order Runge–Kutta.
    fn step(&self, x: &SVector<f64, N>, u: &SVector<f64, M>, dt: f64) -> SVector<f64, N> {
        rk4(|x| self.f(x, u), x, dt)
    }

    /// The states after `0, 1, …, steps` steps of `dt` seconds under `policy(t, x)`, which acts at the
    /// start of each step and holds its input until the next.
    fn simulate(
        &self,
        start: &SVector<f64, N>,
        dt: f64,
        steps: usize,
        mut policy: impl FnMut(f64, &SVector<f64, N>) -> SVector<f64, M>,
    ) -> Vec<SVector<f64, N>> {
        let mut states = Vec::with_capacity(steps + 1);
        let mut x = *start;
        states.push(x);
        for k in 0..steps {
            x = self.step(&x, &policy(k as f64 * dt, &x), dt);
            states.push(x);
        }
        states
    }
}

impl<const N: usize, const M: usize, P: System<N, M>> System<N, M> for &P {
    fn rates<S: Real, T: Number<S>>(&self, x: &SVector<T, N>, u: &SVector<T, M>) -> SVector<T, N> {
        (**self).rates(x, u)
    }
}

/// Numbers that know how things change with each of them, for exact Jacobians.
pub fn varying<const D: usize>(values: &SVector<f64, D>) -> SVector<Slope<f64, D>, D> {
    SVector::from(Slope::inputs((*values).into()))
}

/// The slopes of `values` as a matrix, one row per value.
pub fn jacobian<const R: usize, const D: usize>(
    values: &SVector<Slope<f64, D>, R>,
) -> SMatrix<f64, R, D> {
    SMatrix::from_fn(|row, column| values[row].slopes[column])
}

/// A brick on ice: `q̈ = u`. State `(q, q̇)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DoubleIntegrator;

impl System<2, 1> for DoubleIntegrator {
    fn rates<S: Real, T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        Vector2::new(x[1], u[0])
    }
}

/// `m l² θ̈ + b θ̇ + m g l sin θ = u`. State `(θ, θ̇)`, with `θ = π` upright.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pendulum {
    /// Mass `m` in kg.
    pub mass: f64,
    /// Length `l` in m.
    pub length: f64,
    /// Damping `b` in N m s.
    pub damping: f64,
    /// Gravity `g` in m/s².
    pub gravity: f64,
}

impl Default for Pendulum {
    /// Drake's: 1 kg, 0.5 m, 0.1 N m s.
    fn default() -> Self {
        Self {
            mass: 1.0,
            length: 0.5,
            damping: 0.1,
            gravity: 9.81,
        }
    }
}

impl Pendulum {
    /// The energy, which is 0 at the height of the pivot and at rest.
    pub fn energy(&self, x: &Vector2<f64>) -> f64 {
        let speed = self.length * x[1];
        self.mass * (0.5 * speed * speed - self.gravity * self.length * x[0].cos())
    }
}

impl System<2, 1> for Pendulum {
    fn rates<S: Real, T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let inertia = real::<S>(self.mass * self.length * self.length);
        let weight = real::<S>(self.mass * self.gravity * self.length);
        let torque = u[0] - x[1] * real::<S>(self.damping) - x[0].sin() * weight;
        Vector2::new(x[1], torque / inertia)
    }
}

/// A pole that swings freely on a cart, which a force moves. State `(x, θ, ẋ, θ̇)`, with `θ = π` upright.
/// No friction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPole {
    /// Mass of the cart in kg.
    pub cart: f64,
    /// Mass at the tip of the pole in kg.
    pub pole: f64,
    /// Length of the pole in m.
    pub length: f64,
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for CartPole {
    /// Those of `cartpole.urdf` in the notes: 10 kg, 1 kg, 0.5 m.
    fn default() -> Self {
        Self {
            cart: 10.0,
            pole: 1.0,
            length: 0.5,
            gravity: 9.81,
        }
    }
}

impl System<4, 1> for CartPole {
    fn rates<S: Real, T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        let [cart, pole, length, gravity] =
            [self.cart, self.pole, self.length, self.gravity].map(real::<S>);
        let (sin, cos) = x[1].sin_cos();
        let inertia = sin * sin * pole + cart;
        let swing = x[3] * x[3] * length;
        let speeding = (u[0] + sin * (swing + cos * gravity) * pole) / inertia;
        let turning = -(u[0] * cos + swing * cos * sin * pole + sin * ((cart + pole) * gravity))
            / (inertia * length);
        Vector4::new(x[2], x[3], speeding, turning)
    }
}

/// Two links with a motor at the elbow only. State `(θ₁, θ₂, θ̇₁, θ̇₂)`: `θ₁` is the shoulder, from hanging
/// down, and `θ₂` the elbow, relative to the first link. Upright is `(π, 0, 0, 0)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acrobot {
    /// Masses of the links in kg.
    pub mass: [f64; 2],
    /// Length of the first link in m. That of the second has no effect.
    pub length: f64,
    /// Distances from each joint to the center of mass of its link in m.
    pub center: [f64; 2],
    /// Inertias of the links about their centers of mass in kg m².
    pub inertia: [f64; 2],
    /// Damping of the joints in N m s.
    pub damping: [f64; 2],
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for Acrobot {
    /// Drake's.
    fn default() -> Self {
        Self {
            mass: [1.0, 1.0],
            length: 1.0,
            center: [0.5, 1.0],
            inertia: [0.083, 0.33],
            damping: [0.1, 0.1],
            gravity: 9.81,
        }
    }
}

impl System<4, 1> for Acrobot {
    fn rates<S: Real, T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        let c = real::<S>;
        let ([m1, m2], [lc1, lc2], l1) = (self.mass, self.center, self.length);
        // Inertias about the joints.
        let i1 = self.inertia[0] + m1 * lc1 * lc1 + m2 * l1 * l1;
        let i2 = self.inertia[1] + m2 * lc2 * lc2;
        let coupling = m2 * l1 * lc2;
        let ((s1, _), (s2, c2), (s12, _)) =
            (x[0].sin_cos(), x[1].sin_cos(), (x[0] + x[1]).sin_cos());

        // The mass matrix ((a, b), (b, d)).
        let a = c2 * c(2.0 * coupling) + c(i1 + i2);
        let b = c2 * c(coupling) + c(i2);
        let d = c(i2);
        // Everything else, on the right-hand side.
        let whirl = s2 * c(coupling);
        let falling = s12 * c(self.gravity * m2 * lc2);
        let first = whirl * (x[2] * c(2.0) + x[3]) * x[3]
            - s1 * c(self.gravity * (m1 * lc1 + m2 * l1))
            - falling
            - x[2] * c(self.damping[0]);
        let second = u[0] - whirl * x[2] * x[2] - falling - x[3] * c(self.damping[1]);
        let determinant = a * d - b * b;
        Vector4::new(
            x[2],
            x[3],
            (first * d - b * second) / determinant,
            (a * second - b * first) / determinant,
        )
    }
}

/// A quadrotor in a vertical plane, with a thrust at each end of its arm. State `(x, z, θ, ẋ, ż, θ̇)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarQuadrotor {
    /// Mass in kg.
    pub mass: f64,
    /// From the center to each rotor in m.
    pub arm: f64,
    /// Inertia in kg m².
    pub inertia: f64,
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for PlanarQuadrotor {
    /// Those of `Quadrotor2D` in the notes.
    fn default() -> Self {
        Self {
            mass: 0.486,
            arm: 0.25,
            inertia: 0.00383,
            gravity: 9.81,
        }
    }
}

impl PlanarQuadrotor {
    /// The thrusts that keep it in place.
    pub fn hover(&self) -> Vector2<f64> {
        Vector2::repeat(0.5 * self.mass * self.gravity)
    }
}

impl System<6, 2> for PlanarQuadrotor {
    fn rates<S: Real, T: Number<S>>(&self, x: &Vector6<T>, u: &Vector2<T>) -> Vector6<T> {
        let c = real::<S>;
        let (sin, cos) = x[2].sin_cos();
        let lift = (u[0] + u[1]) / c(self.mass);
        Vector6::new(
            x[3],
            x[4],
            x[5],
            -lift * sin,
            lift * cos - c(self.gravity),
            (u[0] - u[1]) * c(self.arm / self.inertia),
        )
    }
}

/// The Van der Pol oscillator `q̈ + μ (q² − 1) q̇ + q = u`. State `(q, q̇)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VanDerPol {
    /// How strongly it is pulled to its limit cycle.
    pub mu: f64,
    /// Let time run backward: the limit cycle becomes the edge of the region of attraction of 0.
    pub reversed: bool,
}

impl Default for VanDerPol {
    fn default() -> Self {
        Self {
            mu: 1.0,
            reversed: false,
        }
    }
}

impl System<2, 1> for VanDerPol {
    fn rates<S: Real, T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let (one, mu) = (real::<S>(1.0), real::<S>(self.mu));
        let rates = Vector2::new(x[1], u[0] - (x[0] * x[0] - one) * x[1] * mu - x[0]);
        if self.reversed { -rates } else { rates }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_jacobians<const N: usize, const M: usize>(
        system: &impl System<N, M>,
        x: SVector<f64, N>,
        u: SVector<f64, M>,
    ) {
        let (a, b) = system.jacobians(&x, &u);
        let (a2, b2) = skeg::sim::linearize(|x, u| system.f(x, u), &x, &u);
        assert!((a - a2).amax() < 1e-6 * (1.0 + a.amax()), "{a} {a2}");
        assert!((b - b2).amax() < 1e-6 * (1.0 + b.amax()), "{b} {b2}");
    }

    #[test]
    fn jacobians_match_small_differences() {
        let x4 = Vector4::new(0.3, -1.2, 0.8, 2.0);
        check_jacobians(
            &Pendulum::default(),
            Vector2::new(1.0, -2.0),
            Vector1::new(0.4),
        );
        check_jacobians(&CartPole::default(), x4, Vector1::new(3.0));
        check_jacobians(&Acrobot::default(), x4, Vector1::new(3.0));
        check_jacobians(
            &PlanarQuadrotor::default(),
            Vector6::new(1.0, 2.0, 0.5, -1.0, 0.3, 2.0),
            Vector2::new(2.0, 3.0),
        );
        check_jacobians(
            &VanDerPol::default(),
            Vector2::new(1.0, -2.0),
            Vector1::new(0.4),
        );
    }

    #[test]
    fn without_damping_the_energy_stays() {
        let pendulum = Pendulum {
            damping: 0.0,
            ..Pendulum::default()
        };
        let start = Vector2::new(2.0, 1.0);
        let end = pendulum.simulate(&start, 1e-3, 5000, |_, _| Vector1::zeros())[5000];
        assert!((pendulum.energy(&end) - pendulum.energy(&start)).abs() < 1e-8);
    }

    #[test]
    fn equilibria_stay_where_they_are() {
        use core::f64::consts::PI;
        let zero = Vector1::zeros();
        assert!(
            CartPole::default()
                .f(&Vector4::new(1.0, PI, 0.0, 0.0), &zero)
                .amax()
                < 1e-13
        );
        assert!(
            Acrobot::default()
                .f(&Vector4::new(PI, 0.0, 0.0, 0.0), &zero)
                .amax()
                < 1e-13
        );
        let quadrotor = PlanarQuadrotor::default();
        assert!(quadrotor.f(&Vector6::zeros(), &quadrotor.hover()).amax() < 1e-13);
    }
}
