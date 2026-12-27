//! Partial feedback linearization.
//!
//! A robot with fewer motors than joints cannot follow every acceleration, but a law that knows the model can choose
//! the acceleration of as many joints as there are motors, or of as many other quantities:
//!
//! - [`collocated`]: of the joints with motors. It always works.
//! - [`non_collocated`]: of the joints *without* motors, through the forces that the others cause. That needs
//!   strong inertial coupling, which can get lost in some positions.
//! - [`task_space`]: of anything that follows from the positions, such as the height of a hand. The other two are special
//!   cases.
//!
//! The rest of the robot does what it does. These laws choose accelerations and nothing else, so whether that is a good
//! idea for the rest has to be checked separately. For swing-ups that are built on them, see [`energy`](crate::energy).
//!
//! All laws are written with the parts of the equation of motion, `M(q) q̈ = τ(q, q̇) + B u`, which a
//! [`Manipulator`] provides. States are `(q, q̇)`, as everywhere here.
//!
//! ```
//! use skeg_lab_optimal::{System, partial_feedback, systems::CartPole};
//! use skeg_lab_optimal::nalgebra::{Vector1, Vector2};
//!
//! let robot = CartPole::default();
//! let (q, v) = (Vector2::new(0.0, 2.5), Vector2::new(0.1, -0.4));
//!
//! // The force that makes the pole turn with 2 rad/s², whatever the cart has to do for that.
//! let force = partial_feedback::non_collocated(&robot, &q, &v, &Vector1::new(2.0)).unwrap();
//! let rates = robot.f(&partial_feedback::state(&q, &v), &force);
//! assert!((rates[3] - 2.0).abs() < 1e-12);
//! ```

use nalgebra::{DMatrix, DVector, Matrix2, SMatrix, SVector, Vector2};

use crate::systems::{Acrobot, CartPole};

/// The parts of `M(q) q̈ = τ(q, q̇) + B u` for `Q` joints, `M` of which have a motor.
pub trait Manipulator<const Q: usize, const M: usize> {
    /// The joints with motors, in the order of the inputs.
    fn motors(&self) -> [usize; M];

    /// The mass matrix `M(q)`.
    fn mass(&self, q: &SVector<f64, Q>) -> SMatrix<f64, Q, Q>;

    /// `τ(q, q̇)`: gravity, centrifugal and Coriolis forces, and friction, all with the sign that
    /// they have on the right-hand side.
    fn forces(&self, q: &SVector<f64, Q>, v: &SVector<f64, Q>) -> SVector<f64, Q>;

    /// The potential energy.
    fn potential(&self, q: &SVector<f64, Q>) -> f64;

    /// The energy, which only motors and friction change.
    fn energy(&self, q: &SVector<f64, Q>, v: &SVector<f64, Q>) -> f64 {
        0.5 * v.dot(&(self.mass(q) * v)) + self.potential(q)
    }
}

/// Positions and velocities as one state.
///
/// # Panics
///
/// If `N` is not twice `Q`.
pub fn state<const Q: usize, const N: usize>(
    q: &SVector<f64, Q>,
    v: &SVector<f64, Q>,
) -> SVector<f64, N> {
    assert_eq!(N, 2 * Q, "one velocity for each position");
    SVector::from_fn(|i, _| if i < Q { q[i] } else { v[i - Q] })
}

/// The positions and the velocities of a state.
///
/// # Panics
///
/// If `N` is not twice `Q`.
pub fn split<const N: usize, const Q: usize>(
    x: &SVector<f64, N>,
) -> (SVector<f64, Q>, SVector<f64, Q>) {
    assert_eq!(N, 2 * Q, "one velocity for each position");
    (
        SVector::from_fn(|i, _| x[i]),
        SVector::from_fn(|i, _| x[i + Q]),
    )
}

/// The inputs that give the joints with motors the accelerations `wanted`.
///
/// `None` only if the mass matrix is not positive definite, which no real robot has.
pub fn collocated<const Q: usize, const M: usize>(
    robot: &impl Manipulator<Q, M>,
    q: &SVector<f64, Q>,
    v: &SVector<f64, Q>,
    wanted: &SVector<f64, M>,
) -> Option<SVector<f64, M>> {
    let motors = robot.motors();
    let jacobian = SMatrix::<f64, M, Q>::from_fn(|i, j| f64::from(u8::from(motors[i] == j)));
    task_space(robot, q, v, &jacobian, &SVector::zeros(), wanted)
}

/// The inputs that give the joints *without* motors, in their order, the accelerations `wanted`.
///
/// `None` if the joints with motors have no grip on them in this position: `M₁₂` of the mass matrix lacks full rank. For a
/// cart-pole that is the case with a horizontal pole. Close to such a position the inputs get as large as you like, so
/// limit them. If there are more motors than needed, the accelerations of their joints are as small as possible.
///
/// # Panics
///
/// If `P` is not `Q − M`.
pub fn non_collocated<const Q: usize, const M: usize, const P: usize>(
    robot: &impl Manipulator<Q, M>,
    q: &SVector<f64, Q>,
    v: &SVector<f64, Q>,
    wanted: &SVector<f64, P>,
) -> Option<SVector<f64, M>> {
    assert_eq!(P + M, Q, "one acceleration for each joint without a motor");
    let passive = passive(&robot.motors(), Q);
    let jacobian = SMatrix::<f64, P, Q>::from_fn(|i, j| f64::from(u8::from(passive[i] == j)));
    task_space(robot, q, v, &jacobian, &SVector::zeros(), wanted)
}

/// The inputs that give some outputs `y = h(q)` the accelerations `wanted`.
///
/// `jacobian` is `H = ∂h/∂q`, and `drift` is `Ḣ q̇`: how `ẏ` changes if no joint accelerates.
///
/// `None` if no input can do that in this position. If there are several ways, it takes the one with the smallest
/// accelerations of the joints with motors, as the notes do.
pub fn task_space<const Q: usize, const M: usize, const P: usize>(
    robot: &impl Manipulator<Q, M>,
    q: &SVector<f64, Q>,
    v: &SVector<f64, Q>,
    jacobian: &SMatrix<f64, P, Q>,
    drift: &SVector<f64, P>,
    wanted: &SVector<f64, P>,
) -> Option<SVector<f64, M>> {
    let motors = robot.motors();
    let passive = passive(&motors, Q);
    let (mass, forces) = (robot.mass(q), robot.forces(q, v));
    let block = |rows: &[usize], columns: &[usize]| {
        DMatrix::from_fn(rows.len(), columns.len(), |i, j| {
            mass[(rows[i], columns[j])]
        })
    };
    let force = |rows: &[usize]| DVector::from_fn(rows.len(), |i, _| forces[rows[i]]);
    let slopes =
        |joints: &[usize]| DMatrix::from_fn(P, joints.len(), |i, j| jacobian[(i, joints[j])]);

    // If the joints with motors accelerate with a₂, the others do so with a₁ = free − coupling · a₂.
    let inertia = block(&passive, &passive).cholesky()?;
    let free = inertia.solve(&force(&passive));
    let coupling = inertia.solve(&block(&passive, &motors));

    let (h1, h2) = (slopes(&passive), slopes(&motors));
    let grip = h2 - &h1 * &coupling;
    let missing = DVector::from_fn(P, |i, _| wanted[i] - drift[i]) - h1 * &free;
    // The right inverse, gripᵀ (grip gripᵀ)⁻¹. Compare with 1, as `grip` has no scale of its own.
    let singular = grip.clone().svd(false, false).singular_values;
    let enough = 1e-9 * jacobian.norm().max(f64::MIN_POSITIVE);
    if singular.len() < P || singular.iter().any(|&s| s.is_nan() || s <= enough) {
        return None;
    }
    let a2 = grip.tr_mul(&(&grip * grip.transpose()).lu().solve(&missing)?);
    let a1 = free - coupling * &a2;
    let input = block(&motors, &passive) * a1 + block(&motors, &motors) * a2 - force(&motors);
    input
        .iter()
        .all(|u| u.is_finite())
        .then(|| SVector::from_column_slice(input.as_slice()))
}

/// The joints that are not in `motors`.
fn passive(motors: &[usize], joints: usize) -> Vec<usize> {
    (0..joints).filter(|j| !motors.contains(j)).collect()
}

impl Manipulator<2, 1> for CartPole {
    fn motors(&self) -> [usize; 1] {
        [0]
    }

    fn mass(&self, q: &Vector2<f64>) -> Matrix2<f64> {
        let coupling = self.pole * self.length * q[1].cos();
        let pole = self.pole * self.length * self.length;
        Matrix2::new(self.cart + self.pole, coupling, coupling, pole)
    }

    fn forces(&self, q: &Vector2<f64>, v: &Vector2<f64>) -> Vector2<f64> {
        let pull = self.pole * self.length * q[1].sin();
        Vector2::new(pull * v[1] * v[1], -pull * self.gravity)
    }

    fn potential(&self, q: &Vector2<f64>) -> f64 {
        -self.pole * self.gravity * self.length * q[1].cos()
    }
}

impl Manipulator<2, 1> for Acrobot {
    fn motors(&self) -> [usize; 1] {
        [1]
    }

    fn mass(&self, q: &Vector2<f64>) -> Matrix2<f64> {
        let ([m1, m2], [lc1, lc2]) = (self.mass, self.center);
        let elbow = self.inertia[1] + m2 * lc2 * lc2;
        let shoulder = self.inertia[0] + m1 * lc1 * lc1 + m2 * self.length * self.length;
        let coupling = m2 * self.length * lc2 * q[1].cos();
        Matrix2::new(
            shoulder + elbow + 2.0 * coupling,
            elbow + coupling,
            elbow + coupling,
            elbow,
        )
    }

    fn forces(&self, q: &Vector2<f64>, v: &Vector2<f64>) -> Vector2<f64> {
        let ([m1, m2], [lc1, lc2], g) = (self.mass, self.center, self.gravity);
        let whirl = m2 * self.length * lc2 * q[1].sin();
        let hand = g * m2 * lc2 * (q[0] + q[1]).sin();
        let arm = g * (m1 * lc1 + m2 * self.length) * q[0].sin();
        Vector2::new(
            whirl * v[1] * (2.0 * v[0] + v[1]) - arm - hand - self.damping[0] * v[0],
            -whirl * v[0] * v[0] - hand - self.damping[1] * v[1],
        )
    }

    fn potential(&self, q: &Vector2<f64>) -> f64 {
        let ([m1, m2], [lc1, lc2]) = (self.mass, self.center);
        -self.gravity
            * ((m1 * lc1 + m2 * self.length) * q[0].cos() + m2 * lc2 * (q[0] + q[1]).cos())
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector4;
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;
    use crate::System;

    /// The parts give the same motion as the model itself, and only the motors and friction change the energy.
    fn check(robot: &(impl Manipulator<2, 1> + System<4, 1>), friction: [f64; 2]) {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..20 {
            let x: Vector4<f64> = Vector4::from_fn(|_, _| rng.random_range(-3.0..3.0));
            let u = SVector::<f64, 1>::new(rng.random_range(-5.0..5.0));
            let (q, v): (Vector2<f64>, Vector2<f64>) = split(&x);
            assert_eq!(x, state::<2, 4>(&q, &v));

            let (_, a): (Vector2<f64>, Vector2<f64>) = split(&robot.f(&x, &u));
            let mut right = robot.forces(&q, &v);
            let motor = robot.motors()[0];
            right[motor] += u[0];
            assert!((robot.mass(&q) * a - right).amax() < 1e-11);

            let h = 1e-5;
            let energy = |dt: f64| {
                let (q, v) = split(&robot.step(&x, &u, dt));
                robot.energy(&q, &v)
            };
            let power = u[0] * v[motor] - friction[0] * v[0] * v[0] - friction[1] * v[1] * v[1];
            let rate = (energy(h) - energy(-h)) / (2.0 * h);
            assert!(
                (rate - power).abs() < 1e-6 * (1.0 + power.abs()),
                "{rate} {power}"
            );
        }
    }

    #[test]
    fn the_parts_belong_to_the_models() {
        check(&CartPole::default(), [0.0, 0.0]);
        let acrobot = Acrobot::default();
        check(&acrobot, acrobot.damping);
    }

    #[test]
    fn a_horizontal_pole_has_no_grip() {
        let robot = CartPole::default();
        let v = Vector2::zeros();
        let force = |angle: f64| {
            non_collocated(
                &robot,
                &Vector2::new(0.0, angle),
                &v,
                &SVector::<f64, 1>::new(1.0),
            )
        };
        assert_eq!(force(core::f64::consts::FRAC_PI_2), None);
        assert!(force(1.5).unwrap()[0].abs() > 100.0);
        assert!(force(f64::NAN).is_none());
    }
}
