//! Systems from textbooks: read from files, and compared with the equations that you get with pen and paper.
//!
//! Each file in `robots` says what its system is there to show. `drake.rs` compares the same files with Drake. All angles are 0 if everything hangs down.

use skeg::{
    design::{self, sample},
    nalgebra::{Matrix1, Matrix2, Matrix3, SMatrix, SVector, Vector1, Vector2, Vector3, Vector4},
    optimize::Number,
    real::{Real, real},
};
use skeg_body::Tree;
use skeg_lab_optimal::systems::{Acrobot, CartPole, Pendulum, System};
use skeg_urdf::Robot;

const G: f64 = 9.81;

macro_rules! system {
    ($name:literal) => {
        Robot::read(include_str!(concat!("robots/", $name, ".urdf"))).unwrap()
    };
}

/// A robot as a [`System`], with one motor and the damping of its file. A state has all positions first, and then all speeds.
struct OneMotor<const N: usize> {
    tree: Tree<f64, N>,
    motor: usize,
    damping: SVector<f64, N>,
}

impl<const N: usize> OneMotor<N> {
    fn new(robot: &Robot, motor: &str) -> Self {
        Self {
            tree: robot.tree().unwrap(),
            motor: robot.joint(motor).unwrap(),
            damping: SVector::from_fn(|i, _| robot.joints()[i].damping),
        }
    }
}

impl<const N: usize, const D: usize> System<D, 1> for OneMotor<N> {
    fn rates<S: Real, T: Number<S>>(&self, x: &SVector<T, D>, u: &Vector1<T>) -> SVector<T, D> {
        assert_eq!(D, 2 * N);
        let q = SVector::<T, N>::from_fn(|i, _| x[i]);
        let v = SVector::<T, N>::from_fn(|i, _| x[N + i]);
        let torques = SVector::from_fn(|i, _| {
            let push = if i == self.motor {
                u[0]
            } else {
                T::from(S::zero())
            };
            push - v[i] * real::<S>(self.damping[i])
        });
        let a = self.tree.cast::<S>().accelerations(&q, &v, &torques);
        SVector::from_fn(|i, _| if i < N { v[i] } else { a[i - N] })
    }
}

/// The largest number, no matter which sign, and infinity if one of them is not a number. `max` would pass over that.
fn largest<const R: usize, const C: usize>(x: &SMatrix<f64, R, C>) -> f64 {
    if x.iter().all(|x| x.is_finite()) {
        x.amax()
    } else {
        f64::INFINITY
    }
}

/// Some numbers from -3 to 3, always the same ones.
fn some<const N: usize>(case: u32, kind: u32) -> SVector<f64, N> {
    SVector::from_fn(|i, _| 3.0 * (f64::from(case * 7 + kind * 3 + 1) * 1.7 + i as f64 * 2.3).sin())
}

/// `equations` says which torques it takes to be at `q`, with the speeds `v`, and to accelerate by `a`: the mass matrix, and all the rest.
fn agrees<const N: usize>(
    robot: &Robot,
    equations: impl Fn(&SVector<f64, N>, &SVector<f64, N>) -> (SMatrix<f64, N, N>, SVector<f64, N>),
) {
    let tree = robot.tree::<N>().unwrap();
    for case in 0..50 {
        let (q, v, a) = (some(case, 0), some(case, 1), some(case, 2));
        let (mass, rest) = equations(&q, &v);
        let name = robot.name();
        let off = largest(&(tree.mass(&q) - mass));
        assert!(off < 1e-12, "the mass matrix of {name} is off by {off}");
        let off = largest(&(tree.torques(&q, &v, &a) - (mass * a + rest)));
        assert!(off < 1e-11, "the torques of {name} are off by {off}");
    }
}

/// Those that somebody wrote down in `skeg-lab-optimal` before.
#[test]
fn files_move_like_the_models_that_were_written_by_hand() {
    fn check<const N: usize, const D: usize>(ours: &OneMotor<N>, right: &impl System<D, 1>) {
        for case in 0..50 {
            let (x, u) = (some::<D>(case, 0), some::<1>(case, 1));
            let off = largest(&(ours.f(&x, &u) - right.f(&x, &u)));
            assert!(off < 1e-10, "{off}");
        }
    }
    check::<1, 2>(
        &OneMotor::new(&system!("pendulum"), "shoulder"),
        &Pendulum::default(),
    );
    check::<2, 4>(
        &OneMotor::new(&system!("acrobot"), "elbow"),
        &Acrobot::default(),
    );
    check::<2, 4>(
        &OneMotor::new(&system!("cart_pole"), "rail"),
        &CartPole::default(),
    );
}

#[test]
fn a_cart_with_two_poles_follows_its_equations() {
    let (cart, m1, m2, l1, l2) = (2.0, 0.4, 0.3, 0.5, 0.4);
    agrees::<3>(&system!("cart_two_poles"), |q, v| {
        // They are shorter with both angles from the vertical. The second joint counts from the first pole.
        let from_joints = Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
        let (q, v) = (from_joints * q, from_joints * v);
        let ((s1, c1), (s2, c2)) = (q[1].sin_cos(), q[2].sin_cos());
        let (sin, cos) = (q[1] - q[2]).sin_cos();
        let (a, b, c) = ((m1 + m2) * l1, m2 * l2, m2 * l1 * l2);
        let mass = Matrix3::new(
            cart + m1 + m2,
            a * c1,
            b * c2,
            a * c1,
            a * l1,
            c * cos,
            b * c2,
            c * cos,
            b * l2,
        );
        let rest = Vector3::new(
            -a * s1 * v[1] * v[1] - b * s2 * v[2] * v[2],
            c * sin * v[2] * v[2] + a * G * s1,
            -c * sin * v[1] * v[1] + b * G * s2,
        );
        let back = from_joints.transpose();
        (back * mass * from_joints, back * rest)
    });
}

#[test]
fn a_furuta_pendulum_follows_its_equations() {
    // The arm about its axis, and the pole.
    let (arm, m, r, l) = (0.00225 + 0.3 * 0.15 * 0.15, 0.1, 0.3, 0.25);
    agrees::<2>(&system!("furuta"), |q, v| {
        let (sin, cos) = q[1].sin_cos();
        let mass = Matrix2::new(
            arm + m * (r * r + l * l * sin * sin),
            m * r * l * cos,
            m * r * l * cos,
            m * l * l,
        );
        let coriolis = 2.0 * m * l * l * sin * cos * v[0] * v[1];
        let rest = Vector2::new(
            coriolis - m * r * l * sin * v[1] * v[1],
            -m * l * l * sin * cos * v[0] * v[0] + m * G * l * sin,
        );
        (mass, rest)
    });
}

#[test]
fn a_reaction_wheel_always_weighs_the_same() {
    let (arm, at, wheel, l) = (0.2, 0.1, 0.3, 0.2);
    let (own, spin) = (0.0007 + arm * at * at, 0.0012);
    agrees::<2>(&system!("reaction_wheel"), |q, _| {
        let mass = Matrix2::new(own + wheel * l * l + spin, spin, spin, spin);
        let pull = (arm * at + wheel * l) * G * q[0].sin();
        (mass, Vector2::new(pull, 0.0))
    });
}

#[test]
fn a_bead_on_a_beam_follows_its_equations() {
    let (beam, m) = (0.04, 0.1);
    agrees::<2>(&system!("bead_on_beam"), |q, v| {
        let ((sin, cos), r) = (q[0].sin_cos(), q[1]);
        let mass = Matrix2::new(beam + m * r * r, 0.0, 0.0, m);
        let rest = Vector2::new(
            2.0 * m * r * v[1] * v[0] + m * G * r * cos,
            -m * r * v[0] * v[0] + m * G * sin,
        );
        (mass, rest)
    });
}

#[test]
fn a_spherical_pendulum_follows_its_equations_and_locks() {
    let (m, l) = (0.7, 0.6);
    let own = m * l * l;
    let robot = system!("spherical_pendulum");
    agrees::<2>(&robot, |q, v| {
        let ((s1, c1), (s2, c2)) = (q[0].sin_cos(), q[1].sin_cos());
        let mass = Matrix2::new(own * c2 * c2, 0.0, 0.0, own);
        let rest = Vector2::new(
            -2.0 * own * s2 * c2 * v[0] * v[1] + m * G * l * s1 * c2,
            own * s2 * c2 * v[0] * v[0] + m * G * l * c1 * s2,
        );
        (mass, rest)
    });
    let quarter = Vector2::new(0.4, core::f64::consts::FRAC_PI_2);
    let mass = robot.tree::<2>().unwrap().mass(&quarter);
    assert!(mass.determinant().abs() < 1e-15, "{mass}");
}

/// An LQR for the model from the file holds it where it would fall over. It starts a bit off, and runs 100 times per second.
fn balances<const N: usize, const D: usize>(robot: &Robot, motor: &str, upright: SVector<f64, D>) {
    let system = OneMotor::<N>::new(robot, motor);
    let (name, still) = (robot.name(), Vector1::zeros());
    let dt = 0.01;
    let (rates, input) = system.jacobians(&upright, &still);
    let model = sample(&rates, &input, dt);
    assert!(
        !design::is_stable(&model.transition),
        "{name} does not fall"
    );
    let error = SMatrix::<f64, D, D>::identity() * dt;
    let gain = design::lqr(&model, &error, &(Matrix1::new(1.0) * dt)).unwrap();

    let start = upright + SVector::from_fn(|i, _| if i < N { 0.01 } else { 0.0 });
    let path = system.simulate(&start, dt, 3000, |_, x| -gain * (x - upright));
    let end = largest(&(path.last().unwrap() - upright));
    assert!(end < 1e-3, "{name} is off by {end} after 30 s");
    // Without the controller, the same start is not good enough.
    let path = system.simulate(&start, dt, 3000, |_, _| still);
    let most = path
        .iter()
        .map(|x| largest(&(x - upright)))
        .fold(0.0, f64::max);
    assert!(most > 0.5, "{name} stays by itself, within {most}");
}

#[test]
fn a_controller_from_the_file_keeps_each_from_falling() {
    use core::f64::consts::PI;
    balances::<1, 2>(&system!("pendulum"), "shoulder", Vector2::new(PI, 0.0));
    let up = Vector4::new(PI, 0.0, 0.0, 0.0);
    balances::<2, 4>(&system!("acrobot"), "elbow", up);
    balances::<2, 4>(&system!("acrobot"), "shoulder", up);
    balances::<2, 4>(&system!("reaction_wheel"), "motor", up);
    let up = Vector4::new(0.0, PI, 0.0, 0.0);
    balances::<2, 4>(&system!("cart_pole"), "rail", up);
    balances::<2, 4>(&system!("furuta"), "motor", up);
    balances::<2, 4>(&system!("bead_on_beam"), "tilt", Vector4::zeros());
    let up = SVector::from([0.0, PI, 0.0, 0.0, 0.0, 0.0]);
    balances::<3, 6>(&system!("cart_two_poles"), "rail", up);
}
