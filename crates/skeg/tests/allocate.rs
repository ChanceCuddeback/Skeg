//! Sharing out: against trying every possible choice of limits.
#![cfg(feature = "nalgebra")]

mod common;

use common::Rng;
use skeg::{
    allocate::Allocator,
    nalgebra::{Matrix2x3, Matrix4, SMatrix, SVector, Vector2, Vector3, Vector4},
    real::{Real, real},
};

/// How bad commands are: what the allocator claims to make smallest, without the part that only decides between equals.
fn cost<const K: usize, const M: usize>(
    effect: &SMatrix<f64, K, M>,
    weights: &SVector<f64, K>,
    demand: &SVector<f64, K>,
    commands: &SVector<f64, M>,
) -> f64 {
    (effect * commands - demand)
        .component_mul(weights)
        .norm_squared()
}

/// The best cost of all: tries each command at its lower limit, at its upper one, and free.
fn best<const K: usize, const M: usize>(
    effect: &SMatrix<f64, K, M>,
    weights: &SVector<f64, K>,
    demand: &SVector<f64, K>,
    low: &SVector<f64, M>,
    high: &SVector<f64, M>,
) -> f64 {
    let mut best = f64::INFINITY;
    for choice in 0..3_usize.pow(M as u32) {
        let kind = |j: usize| choice / 3_usize.pow(j as u32) % 3;
        let mut commands = SVector::<f64, M>::from_fn(|j, _| match kind(j) {
            0 => low[j],
            1 => high[j],
            _ => 0.0,
        });
        // The free ones, with nearly nothing on the diagonal, so that there is an answer if several do the same.
        let columns = SMatrix::<f64, K, M>::from_fn(|i, j| {
            if kind(j) == 2 {
                effect[(i, j)] * weights[i]
            } else {
                0.0
            }
        });
        let missing = (demand - effect * commands).component_mul(weights);
        let square = columns.transpose() * columns + SMatrix::identity() * 1e-10;
        commands += square
            .cholesky()
            .unwrap()
            .solve(&(columns.transpose() * missing));
        let fits = (0..M).all(|j| (low[j] - 1e-9..=high[j] + 1e-9).contains(&commands[j]));
        if fits {
            best = best.min(cost(effect, weights, demand, &commands));
        }
    }
    best
}

fn agrees_with_trying_everything<T: Real, const K: usize, const M: usize>(tolerance: f64) {
    let mut rng = Rng(0x1234_5678_9ABC);
    let mut at_limits = 0;
    for _ in 0..500 {
        let effect = SMatrix::<f64, K, M>::from_fn(|_, _| rng.normal());
        let weights = SVector::<f64, K>::from_fn(|_, _| (rng.normal() * 1.2).exp());
        let low = SVector::<f64, M>::from_fn(|_, _| -rng.normal().abs());
        let high = SVector::<f64, M>::from_fn(|_, _| rng.normal().abs());
        let demand = SVector::<f64, K>::from_fn(|_, _| 2.0 * rng.normal());
        let shared = Allocator::new(effect.map(real::<T>), low.map(real), high.map(real))
            .with_weights(weights.map(real))
            .share(&demand.map(real))
            .unwrap();
        assert!(shared.is_best);
        let commands = shared.commands.map(|x| x.to_subset().unwrap());
        assert!((0..M).all(|j| (low[j] - 1e-6..=high[j] + 1e-6).contains(&commands[j])));
        let found = cost(&effect, &weights, &demand, &commands);
        let truth = best(&effect, &weights, &demand, &low, &high);
        let size = demand.component_mul(&weights).norm_squared();
        assert!(
            found <= truth + tolerance * size,
            "{found} instead of {truth}, of {size}"
        );
        at_limits += usize::from(truth > 1e-3 * size);
    }
    // It has to matter.
    assert!(at_limits > 100, "{at_limits}");
}

#[test]
fn it_is_as_good_as_trying_everything() {
    agrees_with_trying_everything::<f64, 2, 3>(1e-5);
    agrees_with_trying_everything::<f64, 4, 4>(1e-5);
    agrees_with_trying_everything::<f64, 4, 6>(1e-5);
    agrees_with_trying_everything::<f64, 3, 2>(1e-5);
    agrees_with_trying_everything::<f32, 4, 4>(1e-5);
    agrees_with_trying_everything::<f32, 4, 6>(1e-5);
}

/// The motors of a drone, from above: front left, rear left, rear right, front right. Thrust, and torques about x, y and z.
fn drone() -> Matrix4<f64> {
    Matrix4::new(
        1.0, 1.0, 1.0, 1.0, //
        0.1, 0.1, -0.1, -0.1, //
        -0.1, 0.1, 0.1, -0.1, //
        0.015, -0.015, 0.015, -0.015,
    )
}

#[test]
fn what_is_possible_comes_out_exactly() {
    let motors = Allocator::new(drone(), Vector4::zeros(), Vector4::repeat(5.0));
    let demand = Vector4::new(9.0, 0.1, -0.15, 0.02);
    let shared = motors.share(&demand).unwrap();
    let inverse = drone().try_inverse().unwrap();
    assert!((shared.commands - inverse * demand).norm() < 1e-4);
    assert!((shared.reached - demand).norm() < 1e-5);
}

#[test]
fn what_matters_least_suffers_first() {
    let (none, most) = (Vector4::zeros(), Vector4::repeat(5.0));
    let motors =
        Allocator::new(drone(), none, most).with_weights(Vector4::new(0.1, 10.0, 10.0, 1.0));
    // At nearly full power, it should roll as well as turn.
    let demand = Vector4::new(17.0, 0.5, 0.0, 0.08);
    let cut = (drone().try_inverse().unwrap() * demand).map(|x| x.clamp(0.0, 5.0));
    let naive = drone() * cut;
    let shared = motors.share(&demand).unwrap();
    // If the commands are simply cut off, it does not roll as it should, and also pitches.
    assert!((naive[1] - 0.5).abs() > 0.05, "{naive}");
    assert!(
        (shared.reached[1] - 0.5).abs() < 0.002,
        "{}",
        shared.reached
    );
    assert!(shared.reached[2].abs() < 0.002, "{}", shared.reached);
    assert!(shared.reached[0] < 16.99);
}

#[test]
fn the_others_make_up_for_a_broken_one() {
    // Six motors in a ring. One stands still.
    let effect = SMatrix::<f32, 4, 6>::from_fn(|i, j| {
        let angle = std::f32::consts::FRAC_PI_3 * j as f32;
        let spin = if j % 2 == 0 { 0.02 } else { -0.02 };
        [1.0, 0.2 * angle.sin(), -0.2 * angle.cos(), spin][i]
    });
    let none = SVector::<f32, 6>::zeros();
    let mut most = SVector::<f32, 6>::repeat(6.0);
    let demand = Vector4::new(12.0, 0.1, 0.0, 0.0);
    let motors =
        Allocator::new(effect, none, most).with_weights(Vector4::new(1.0, 20.0, 20.0, 1.0));
    most[2] = 0.0;
    let shared = motors.with_limits(none, most).share(&demand).unwrap();
    assert!(shared.commands[2].abs() < 1e-9);
    // It still carries its weight and does not tip over, but it may spin.
    assert!(
        (shared.reached - demand).fixed_rows::<3>(0).norm() < 0.05,
        "{}",
        shared.reached
    );
}

#[test]
fn it_prefers_what_you_say_if_it_makes_no_difference() {
    // Two pairs that do the same.
    let effect = Matrix2x3::new(1.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    let full = Vector3::repeat(10.0);
    let both = Allocator::new(effect, -full, full);
    let demand = Vector2::new(6.0, 1.0);
    let evenly = both.share(&demand).unwrap().commands;
    assert!((evenly - Vector3::new(3.0, 3.0, 1.0)).norm() < 1e-4);
    let first = both.with_preferred(Vector3::new(8.0, 0.0, 0.0));
    let commands = first.share(&demand).unwrap().commands;
    assert!((commands - Vector3::new(7.0, -1.0, 1.0)).norm() < 1e-4);
}

#[test]
fn extreme_demands_give_commands_within_the_limits() {
    let motors = Allocator::new(
        drone().cast::<f32>(),
        Vector4::zeros(),
        Vector4::repeat(5.0),
    );
    for size in [0.0, 1e-30, 1e3, 1e12] {
        let demand = Vector4::new(-size, size, size, -size);
        let shared = motors.share(&demand).unwrap();
        assert!(shared.commands.iter().all(|x| (0.0..=5.0).contains(x)));
    }
    assert!(
        motors
            .share(&Vector4::new(f32::NAN, 0.0, 0.0, 0.0))
            .is_none()
    );
    assert!(
        motors
            .share(&Vector4::new(0.0, f32::INFINITY, 0.0, 0.0))
            .is_none()
    );
}

#[test]
#[should_panic(expected = "must not be above the upper one")]
fn limits_have_an_order() {
    let _ = Allocator::new(drone(), Vector4::repeat(1.0), Vector4::zeros());
}

/// The docs say that a demand which only the difference of two nearly equal actuators can meet is met in part.
#[test]
fn nearly_equal_actuators_meet_a_demand_only_in_part() {
    use skeg::nalgebra::{Matrix2, Vector2};

    // How much of a demand of `(0, close)` comes out, which the commands -1 and 1 would meet in full.
    let part = |close: f64| {
        let effect = Matrix2::new(1.0, 1.0, 1.0, 1.0 + close);
        let wide = Vector2::repeat(1e6);
        let shared = Allocator::new(effect, -wide, wide)
            .share(&Vector2::new(0.0, close))
            .unwrap();
        // It says what came of it.
        assert!((shared.reached - effect * shared.commands).norm() < 1e-12);
        shared.reached[1] / close
    };
    assert!(part(0.1) > 0.999);
    assert!((0.95..0.97).contains(&part(0.01)), "{}", part(0.01));
    assert!((0.5..0.6).contains(&part(0.001)), "{}", part(0.001));
}
