//! Shared pieces for the Lyapunov analysis examples.

use std::f64::consts::TAU;

use skeg::nalgebra::{self, SMatrix, Vector2, vector};
use skeg_lab_optimal::{region::Region, sos::Polynomial};

/// `count + 1` points around the origin at the distance `edge(direction)`, as lists of both coordinates.
pub fn outline(count: usize, edge: impl Fn(&Vector2<f64>) -> f64) -> (Vec<f64>, Vec<f64>) {
    let point = |k: usize| {
        let angle = TAU * k as f64 / count as f64;
        let d = vector![angle.cos(), angle.sin()];
        let x = d * edge(&d);
        (x[0], x[1])
    };
    (0..=count).map(point).unzip()
}

/// The outline of a region in the plane.
pub fn edge(region: &Region<2>) -> (Vec<f64>, Vec<f64>) {
    outline(360, |d| region.edge(d))
}

/// The outline of `xᵀ P x = level`.
pub fn ellipse(p: &SMatrix<f64, 2, 2>, level: f64) -> (Vec<f64>, Vec<f64>) {
    outline(360, |d| (level / d.dot(&(p * d))).sqrt())
}

/// The area inside a closed line around the origin.
pub fn area(x: &[f64], y: &[f64]) -> f64 {
    let corners = x.windows(2).zip(y.windows(2));
    let twice: f64 = corners.map(|(x, y)| x[0] * y[1] - x[1] * y[0]).sum();
    0.5 * twice.abs()
}

/// `u = −K x` as a polynomial.
pub fn feedback<const N: usize>(gain: &SMatrix<f64, 1, N>) -> Polynomial {
    let x = Polynomial::variables::<N>();
    let terms = x.iter().zip(gain.iter());
    terms.fold(Polynomial::zero(N), |sum, (x, k)| sum - x * *k)
}
