//! Shared pieces for the model predictive control in real time examples.

use skeg_lab_optimal::{
    invariant::Polytope,
    nalgebra::{DVector, Matrix2, Vector2},
    skeg::design::{Sampled, sample},
};
use skeg_lab_plot::Series;

/// The double integrator: a brick on ice, pushed with a force that stays the same for `dt` seconds.
pub fn brick(dt: f64) -> Sampled<f64, 2, 1> {
    let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
    sample(&rates, &Vector2::new(0.0, 1.0), dt)
}

/// Each number between `-limit` and `limit`.
pub fn within(limits: &[f64]) -> Polytope {
    let high = DVector::from_column_slice(limits);
    Polytope::boxed(&-&high, &high)
}

/// The edge of a set in the plane.
pub fn outline(set: &Polytope) -> Series {
    let mut corners = set.vertices();
    corners.extend(corners.first().copied());
    path(&corners)
}

/// A line through points in the plane.
pub fn path(points: &[Vector2<f64>]) -> Series {
    let x: Vec<f64> = points.iter().map(|p| p.x).collect();
    let y: Vec<f64> = points.iter().map(|p| p.y).collect();
    Series::line(&x, &y)
}
