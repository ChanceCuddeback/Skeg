//! States that are vectors, angles, rotations and more: the laws that filters and controllers rely on, and
//! the mean of several states.
#![cfg(feature = "nalgebra")]

mod common;
#[path = "common/rotation.rs"]
mod rotation;

use std::f64::consts::{PI, TAU};

use common::Rng;
use rotation::Rotation;
use skeg::{
    kalman::Estimate,
    manifold::{Manifold, Pair},
    nalgebra::{Matrix2, Matrix3, SMatrix, SVector, Vector1, Vector2, Vector3, Vector6},
    real::{Real, all_finite, real},
    ukf::Ukf,
};

/// An angle in rad. After a full turn it starts again.
#[derive(Clone, Copy, Debug)]
struct Angle(f64);

impl Manifold<f64, 1> for Angle {
    fn plus(&self, step: &Vector1<f64>) -> Self {
        Self((self.0 + step[0]).rem_euclid(TAU))
    }

    fn minus(&self, from: &Self) -> Vector1<f64> {
        Vector1::new((self.0 - from.0 + PI).rem_euclid(TAU) - PI)
    }
}

/// What a cheap sensor makes of a number: it multiplies it, and adds something. (An affine map.)
///
/// First the inner change happens and then the outer one, so the order of two steps matters.
#[derive(Clone, Copy, Debug)]
struct Distortion {
    factor: f64,
    offset: f64,
}

impl Distortion {
    /// `(exp(s) - 1) / s`
    fn growth(s: f64) -> f64 {
        if s == 0.0 { 1.0 } else { s.exp_m1() / s }
    }
}

impl Manifold<f64, 2> for Distortion {
    fn plus(&self, step: &Vector2<f64>) -> Self {
        Self {
            factor: self.factor * step[0].exp(),
            offset: self.offset + self.factor * step[1] * Self::growth(step[0]),
        }
    }

    fn minus(&self, from: &Self) -> Vector2<f64> {
        let s = (self.factor / from.factor).ln();
        let offset = (self.offset - from.offset) / from.factor;
        Vector2::new(s, offset / Self::growth(s))
    }

    fn transport(&self, step: &Vector2<f64>) -> Matrix2<f64> {
        // An error `(a, b)` before `step` is `((1 + a) * x + b)` for its input, so take that back out.
        let factor = step[0].exp();
        Matrix2::new(
            1.0,
            0.0,
            step[1] * Self::growth(step[0]) / factor,
            1.0 / factor,
        )
    }
}

/// A random direction of a given length.
fn random<const N: usize>(rng: &mut Rng, length: f64) -> SVector<f64, N> {
    SVector::<f64, N>::from_fn(|_, _| rng.normal()).normalize() * length
}

fn cast<T: Real, const N: usize>(step: &SVector<f64, N>) -> SVector<T, N> {
    step.map(real)
}

/// Checks all laws from `start`, for steps up to `longest`.
fn laws_for<T, const N: usize, X>(rounds: i32, start: X, longest: f64, digits: f64)
where
    T: Real + Into<f64>,
    X: Manifold<T, N>,
{
    let off = |a: SVector<T, N>, b: SVector<T, N>| -> f64 { (a - b).norm().into() };
    let mut rng = Rng(5);
    let mut x = start;
    for i in 0..rounds {
        // Also tiny ones and none at all, where a formula could divide by 0.
        let mut length = || match i % 4 {
            0 => longest,
            1 => longest * 10_f64.powi(-(i % 9)),
            2 => 0.0,
            _ => longest * (0.5 + rng.normal() / 12.0),
        };
        let lengths = [length(), length()];
        let step: SVector<T, N> = cast(&random(&mut rng, lengths[0]));
        let y = x.plus(&cast(&random(&mut rng, lengths[1])));

        assert!(off(x.plus(&SVector::zeros()).minus(&x), SVector::zeros()) < digits);
        assert!(off(x.plus(&step).minus(&x), step) < digits, "{step}");
        let back = x.plus(&y.minus(&x)).minus(&y);
        assert!(off(back, SVector::zeros()) < digits, "{i} {back}");

        x = x.plus(&step);
    }
}

fn laws<T: Real + Into<f64>, const N: usize, X: Manifold<T, N>>(
    start: X,
    longest: f64,
    digits: f64,
) {
    laws_for(2000, start, longest, digits);
}

/// First an error and then a step has to lead to the same place as first the step and then what
/// `transport` makes of the error. In `f64`, since it takes differences.
fn transport<const N: usize, X: Manifold<f64, N>>(x: X, longest: f64) {
    let mut rng = Rng(6);
    for i in 0..500 {
        let length = longest * [1.0, 0.5, 0.1, 0.03, 1e-3, 1e-6, 0.0][i % 7];
        let step = random(&mut rng, length);
        let there = x.plus(&step);
        let seen = differences(|error| x.plus(error).plus(&step).minus(&there));
        let claimed = x.transport(&step);
        assert!((claimed - seen).norm() < 1e-8, "{step}{claimed}{seen}");
        let mut errors = seen;
        x.carry(&step, &mut errors);
        assert!((errors - claimed * seen).norm() < 1e-12, "{errors}");
    }
}

/// How the result changes with each number of the argument, close to 0.
fn differences<const N: usize>(
    f: impl Fn(&SVector<f64, N>) -> SVector<f64, N>,
) -> SMatrix<f64, N, N> {
    let small = 1e-5;
    let mut slopes = SMatrix::<f64, N, N>::zeros();
    for i in 0..N {
        let mut change = SVector::<f64, N>::zeros();
        change[i] = small;
        slopes.set_column(i, &((f(&change) - f(&-change)) / (2.0 * small)));
    }
    slopes
}

#[test]
fn a_vector_keeps_the_laws() {
    laws::<f64, 3, _>(Vector3::new(1.0, 2.0, 3.0), 10.0, 1e-9);
    laws::<f32, 2, _>(Vector2::new(1.0, 2.0), 1.0, 1e-3);
    transport(Vector2::new(1.0, 2.0), 10.0);
}

#[test]
fn an_angle_keeps_the_laws() {
    laws::<f64, 1, _>(Angle(6.0), 0.999 * PI, 1e-12);
    transport(Angle(6.0), 0.99 * PI);
}

#[test]
fn a_rotation_keeps_the_laws_up_to_half_a_turn() {
    laws::<f64, 3, _>(Rotation::exp(&Vector3::zeros()), 0.999 * PI, 1e-12);
    laws::<f32, 3, _>(Rotation::<f32>::exp(&Vector3::zeros()), 0.999 * PI, 1e-4);
    transport(Rotation::exp(&Vector3::new(1.0, 2.0, 3.0)), 0.99 * PI);
}

#[test]
fn a_distortion_keeps_the_laws() {
    let start = Distortion {
        factor: 1.0,
        offset: 0.0,
    };
    // Not for long, or the factor would become so large or small that there are no digits left.
    laws_for(30, start, 1.0, 1e-12);
    transport(start, 1.0);
}

#[test]
fn a_pair_keeps_the_laws() {
    let pair = Pair::<_, 3, _, 2>(Rotation::exp(&Vector3::zeros()), Vector2::new(1.0, 2.0));
    laws::<f64, 5, _>(pair, 0.999 * PI, 1e-12);
    transport::<5, _>(pair, 0.99 * PI);
    // Pairs can be nested.
    let nested = Pair::<_, 1, _, 5>(Angle(3.0), pair);
    laws::<f64, 6, _>(nested, 0.999 * PI, 1e-12);
    transport::<6, _>(nested, 0.99 * PI);
}

#[test]
fn a_step_of_a_pair_has_the_first_one_first() {
    let here = Pair::<_, 1, _, 2>(Angle(1.0), Vector2::new(2.0, 3.0));
    let there = Pair::<_, 1, _, 2>(Angle(1.5), Vector2::new(20.0, 30.0));
    let step: Vector3<f64> = there.minus(&here);
    assert!((step - Vector3::new(0.5, 18.0, 27.0)).norm() < 1e-12);
}

/// The example agrees with what is known about rotations: a quarter turn, and matrices.
#[test]
fn the_rotation_is_one() {
    let quarter = Rotation::<f64>::exp(&(Vector3::z() * (PI / 2.0)));
    // Turned to the left, what was to the left is now in front.
    assert!((quarter.seen(&Vector3::y()) - Vector3::x()).norm() < 1e-15);
    let mut rng = Rng(1);
    for _ in 0..100 {
        let step: Vector3<f64> = random(&mut rng, 2.0);
        // The series of the exponential of a matrix.
        let (mut matrix, mut term) = (Matrix3::identity(), Matrix3::identity());
        for k in 1..40 {
            term = term * rotation::cross(&step) / f64::from(k);
            matrix += term;
        }
        let direction = random(&mut rng, 1.0);
        let seen = Rotation::exp(&step).seen(&direction);
        assert!((seen - matrix.transpose() * direction).norm() < 1e-13);

        let there = Rotation::exp(&step);
        let slopes = differences(|change| Rotation::exp(&(step + change)).minus(&there));
        assert!((rotation::right_jacobian(&step) - slopes).norm() < 1e-8);
    }
}

#[test]
fn the_step_is_the_short_way() {
    // Three quarters of a turn to the left are one quarter to the right.
    let quarter = Vector3::new(0.0, 0.0, PI / 2.0);
    let start = Rotation::<f64>::exp(&Vector3::new(0.3, -0.2, 0.1));
    let end = start.plus(&quarter).plus(&quarter).plus(&quarter);
    assert!((end.minus(&start) + quarter).norm() < 1e-12);
    assert!((start.minus(&end) - quarter).norm() < 1e-12);

    let step = Angle(0.1).minus(&Angle(0.1).plus(&Vector1::new(1.5 * PI)));
    assert!((step[0] - 0.5 * PI).abs() < 1e-12);
}

#[test]
fn nonsense_shows_in_the_step() {
    let good = Rotation::<f64>::exp(&Vector3::zeros());
    for bad in [f64::NAN, f64::INFINITY] {
        let bad = good.plus(&Vector3::new(0.0, bad, 0.0));
        assert!(!all_finite(&bad.minus(&good)));
        assert!(!all_finite(&good.minus(&bad)));
        let pair = Pair::<_, 3, _, 3>(bad, Vector3::zeros());
        let step: Vector6<f64> = pair.minus(&Pair(good, Vector3::zeros()));
        assert!(!all_finite(&step));
    }
}

/// The mean of states is where the steps to all of them cancel out. This holds for the unscented filter if
/// its covariance is the average of the squares of these steps.
fn is_in_the_middle<const N: usize, X: Manifold<f64, N>>(
    start: X,
    sigma: f64,
    motion: fn(&X) -> X,
) {
    let mut ukf = Ukf::new(Estimate::new(start, SMatrix::identity() * (sigma * sigma)));
    ukf.predict(motion, &SMatrix::zeros()).unwrap();
    let Estimate { mean, covariance } = ukf.estimate();

    // For up to three numbers, the points are at `sqrt(3)` sigmas with a weight of 1/6 each, and the one in
    // the middle has the rest.
    let mut points = vec![(1.0 - N as f64 / 3.0, motion(&start))];
    for i in 0..N {
        for side in [-1.0, 1.0] {
            let mut away = SVector::zeros();
            away[i] = side * sigma * 3_f64.sqrt();
            points.push((1.0 / 6.0, motion(&start.plus(&away))));
        }
    }
    let (mut sum, mut square) = (SVector::<f64, N>::zeros(), SMatrix::<f64, N, N>::zeros());
    for (weight, point) in points {
        let step = point.minus(mean);
        sum += step * weight;
        square += step * step.transpose() * weight;
    }
    assert!(sum.norm() < 1e-3 * sigma, "{sum}");
    assert!((covariance - square).norm() < 1e-12, "{covariance}{square}");
}

#[test]
fn the_unscented_filter_finds_the_mean_of_states() {
    // Both bend strongly, so that the point in the middle does not end up in the middle.
    is_in_the_middle(
        Rotation::exp(&Vector3::zeros()),
        0.5,
        |x: &Rotation<f64>| {
            let step = x.log();
            let square = step.component_mul(&step);
            x.plus(&Vector3::new(
                1.0 + square[1],
                square[2],
                step[0] - square[0],
            ))
        },
    );
    let start = Distortion {
        factor: 1.0,
        offset: 0.0,
    };
    is_in_the_middle(start, 0.3, |x| {
        x.plus(&Vector2::new(
            x.offset * x.offset,
            x.offset + x.factor * x.factor,
        ))
    });
}
