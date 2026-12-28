//! Shared pieces for the dynamic programming examples.

use core::f64::consts::PI;

use skeg::{
    design::{Sampled, lqr, sample},
    mesh::Axis,
    nalgebra::{Matrix1, Matrix2, Vector1, Vector2},
};
use skeg_lab_core::Mat;
use skeg_lab_plot::{Colormap, LinePlot, Series};

/// Size of all panels in pixels.
pub const PANEL: (u32, u32) = (520, 440);

/// `points` numbers from `low` to `high`, as inputs.
pub fn spread(low: f64, high: f64, points: usize) -> Vec<Vector1<f64>> {
    let axis = Axis::range(low, high, points);
    (0..points).map(|k| Vector1::new(axis.point(k))).collect()
}

/// The least time in which a force of at most 1 brings the double integrator to rest at 0: one push toward it, and
/// then the brakes.
pub fn least_time(x: &Vector2<f64>) -> f64 {
    let (q, v) = (x[0], x[1]);
    let push = if q + 0.5 * v * v.abs() > 0.0 {
        -1.0
    } else {
        1.0
    };
    let peak = (0.5 * v * v - push * q).max(0.0).sqrt();
    2.0 * peak - push * v
}

/// `S` of the best cost-to-go `xᵀ S x` for the double integrator with a cost of `q² + q̇² + u²` per second, if the input is held for `step`
/// seconds and each step counts `discount` times the one before.
///
/// # Panics
///
/// If the step is not positive, or the discount not between 0 and 1.
pub fn held_cost(step: f64, discount: f64) -> Matrix2<f64> {
    let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
    let held = sample(&rates, &Vector2::new(0.0, 1.0), step);
    // A discount is the same as a system that shrinks by its root in each step.
    let root = discount.sqrt();
    let held = Sampled {
        transition: held.transition * root,
        input: held.input * root,
    };
    let (error, effort) = (Matrix2::identity() * step, Matrix1::new(step));
    let gain = lqr(&held, &error, &effort).expect("can be controlled");
    // S = Q + Kᵀ R K + (A − B K)ᵀ S (A − B K), summed up.
    let closed = held.transition - held.input * gain;
    let mut term = error + gain.transpose() * effort * gain;
    let mut sum = term;
    while term.amax() > 1e-15 * sum.amax() {
        term = closed.transpose() * term * closed;
        sum += term;
    }
    sum
}

/// The cost of swinging up in the notes: `2 (θ − π)² + 2 θ̇² + u²`.
pub fn swing_up_cost(x: &Vector2<f64>, u: &Vector1<f64>) -> f64 {
    2.0 * (x - Vector2::new(PI, 0.0)).norm_squared() + u.norm_squared()
}

/// A plot in which the color says what `f` is, from `values.0` to `values.1`.
pub fn heat(
    title: &str,
    (x, y): ((f64, f64), (f64, f64)),
    values: (f64, f64),
    colors: &Colormap,
    f: impl Fn(&Vector2<f64>) -> f64,
) -> LinePlot {
    const COLUMNS: usize = 90;
    const ROWS: usize = 70;
    let mut plot = LinePlot::new()
        .title(title)
        .x_range(x.0, x.1)
        .y_range(y.0, y.1);
    let (width, height) = ((x.1 - x.0) / COLUMNS as f64, (y.1 - y.0) / ROWS as f64);
    // Thick lines from left to right, each as long as the color stays.
    for row in 0..ROWS {
        let y = y.0 + (row as f64 + 0.5) * height;
        let color = |column: usize| {
            let value = f(&Vector2::new(x.0 + (column as f64 + 0.5) * width, y));
            colors.color((value - values.0) / (values.1 - values.0))
        };
        let mut start = 0;
        for column in 1..=COLUMNS {
            if column == COLUMNS || color(column) != color(start) {
                let ends = [start, column].map(|c| x.0 + c as f64 * width);
                let line = Series::line(&ends, &[y; 2]).color(color(start));
                plot = plot.series(line.width(PANEL.1.div_ceil(ROWS as u32)));
                start = column;
            }
        }
    }
    plot
}

/// First and second coordinates of a path.
pub fn coordinates(path: &[Vector2<f64>]) -> (Vec<f64>, Vec<f64>) {
    path.iter().map(|x| (x[0], x[1])).unzip()
}

/// The largest of `f` over the points of a square of states around 0.
pub fn worst(size: f64, f: impl Fn(&Vector2<f64>) -> f64) -> f64 {
    let grid = Mat::from_fn(11, 11, |i, j| {
        f(&Vector2::new(i as f64 - 5.0, j as f64 - 5.0).scale(size / 5.0))
    });
    skeg_lab_core::linalg::max_abs(grid.as_ref())
}
