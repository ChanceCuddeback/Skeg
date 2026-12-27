//! Shared pieces for the feedback motion planning examples.

use core::f64::consts::PI;

use rand::{Rng, RngExt};
use skeg::{
    Controller, Elapsed,
    feedback::StateFeedback,
    nalgebra::{Matrix, Matrix1, Matrix2, RowVector2, SMatrix, Vector1, Vector2},
    optimize::Mpc,
    region::Region,
};
use skeg_lab_optimal::{
    funnel::{self, Search, Weights},
    lqr_trees::{Growth, Path, Reach},
    systems::Pendulum,
};

/// The largest torque in N m. It takes 4.9 to lift the pendulum directly.
pub const LIMIT: f64 = 3.0;
/// The largest torque of a plan in N m. The rest is left for the feedback.
pub const PLANNED: f64 = 2.5;
/// From one knot to the next, in seconds.
pub const STEP: f64 = 0.05;
/// From one command to the next, in seconds.
pub const PERIOD: f64 = 0.005;
/// Knots in a plan.
pub const STEPS: usize = 50;

/// Drake's gains for the pendulum in the notes: `Q = diag(10, 1)`, `R = 1`.
pub fn weights() -> Weights<2, 1> {
    Weights {
        state: Matrix2::new(10.0, 0.0, 0.0, 1.0),
        input: Matrix1::new(1.0),
    }
}

/// The LQR at the top, and where it works with this limit, according to simulations.
///
/// # Panics
///
/// If the search runs out of simulations.
pub fn top(
    system: &Pendulum,
    search: &Search,
    rng: &mut impl Rng,
) -> (RowVector2<f64>, Region<f64, 2>) {
    let up = Vector2::new(PI, 0.0);
    let (gain, mut region) =
        funnel::hold(system, &up, &Vector1::zeros(), &weights(), [true, false])
            .expect("a pendulum can be held at the top");
    region.level = funnel::level_of_half_a_turn(&region).expect("a positive definite shape");
    let policy = StateFeedback::towards(up, gain).with_limit(LIMIT);
    let searched = funnel::shrink_region(system, &policy, &mut region, 4.0, search, rng);
    assert!(searched.settled, "{searched:?}");
    (gain, region)
}

/// Plans a way from a state to the top with [`Mpc`]. `None` if it does not arrive.
pub fn plan(system: Pendulum, goal: Region<f64, 2>, from: &Vector2<f64>) -> Option<Path<2, 1>> {
    let task = Reach {
        system,
        goal,
        weights: (Vector2::new(1.0, 0.1), Vector1::new(1.0)),
        strength: 10.0,
        limit: PLANNED,
        step: STEP,
    };
    // Push to one side, to the other, or not at all at first.
    let guesses = [0.0, 1.0, -1.0].map(SMatrix::<f64, 1, STEPS>::repeat);
    let plans = guesses.into_iter().filter_map(|guess| {
        let mut planner = Mpc::<f64, _, 2, 1, STEPS>::new(task, STEP).with_passes(3000);
        planner.suggest(guess);
        let _ = planner.step(from, Elapsed::seconds(0.0))?;
        let states: Vec<_> = core::iter::once(*from)
            .chain(planner.states(from))
            .collect();
        let inputs: Vec<_> = planner
            .inputs()
            .column_iter()
            .map(Matrix::into_owned)
            .collect();
        let effort: f64 = inputs.iter().map(Matrix::norm_squared).sum();
        let arrives = goal.value(&states[STEPS]) < 0.1 * goal.level;
        arrives.then_some((effort, Path { states, inputs }))
    });
    plans
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, path)| path)
}

/// How branches grow here.
pub fn growth(search: Search) -> Growth<2, 1> {
    Growth {
        weights: weights(),
        search,
        join: 0.2,
        widest: 10.0,
    }
}

/// A random state: any angle, and up to 10 rad/s.
pub fn anywhere(rng: &mut impl Rng) -> Vector2<f64> {
    Vector2::new(rng.random_range(-PI..PI), rng.random_range(-10.0..10.0))
}

/// The edge of a region as a closed line of angles and rates.
///
/// # Panics
///
/// If its shape is not positive definite.
pub fn edge(region: &Region<f64, 2>) -> (Vec<f64>, Vec<f64>) {
    let root = region
        .shape
        .cholesky()
        .expect("a positive definite shape")
        .l();
    (0..=60)
        .map(|i| {
            let (sin, cos) = (f64::from(i) * PI / 30.0).sin_cos();
            let ball = Vector2::new(cos, sin) * region.level.sqrt();
            let offset = root.transpose().solve_upper_triangular(&ball);
            let x = region.center + offset.expect("no zero on the diagonal");
            (x[0], x[1])
        })
        .unzip()
}

/// Splits a path into lines that do not jump when the angle passes half a turn from `center`.
pub fn wrapped(states: &[Vector2<f64>], center: f64) -> Vec<(Vec<f64>, Vec<f64>)> {
    let turn = |x: &Vector2<f64>| ((x[0] - center) / (2.0 * PI)).round();
    states
        .chunk_by(|a, b| (turn(a) - turn(b)).abs() < 0.5)
        .map(|part| {
            part.iter()
                .map(|x| (x[0] - 2.0 * PI * turn(x), x[1]))
                .unzip()
        })
        .collect()
}
