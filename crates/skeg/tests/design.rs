//! Designs against solutions that are known in closed form.
#![cfg(feature = "nalgebra")]

use skeg::{
    design::{self, DesignError, Sampled},
    nalgebra::{Matrix1, Matrix2, Matrix4, RowVector2, Vector2, Vector4},
};

#[test]
fn sampling_a_double_integrator_is_exact() {
    let rates = Matrix2::new(0.0, 1.0, 0.0, 0.0);
    let dt = 0.3;
    let Sampled { transition, input } = design::sample(&rates, &Vector2::new(0.0, 2.0), dt);
    assert!((transition - Matrix2::new(1.0, dt, 0.0, 1.0)).norm() < 1e-15);
    assert!((input - Vector2::new(dt * dt, 2.0 * dt)).norm() < 1e-15);
}

#[test]
fn sampling_is_right_for_long_steps() {
    // A turn by 100 rad, and something that decays with it.
    let rates = Matrix2::new(-0.02, 1.0, -1.0, -0.02);
    let Sampled { transition, .. } = design::sample(&rates, &Vector2::new(0.0, 1.0), 100.0);
    let (sin, cos) = 100.0_f64.sin_cos();
    let expected = Matrix2::new(cos, sin, -sin, cos) * (-2.0_f64).exp();
    assert!((transition - expected).norm() < 1e-11, "{transition}");
}

#[test]
fn the_scalar_lqr_matches_the_formula() {
    // b² x² + (r - a² r - q b²) x - q r = 0.
    let (a, b, q, r) = (1.2_f64, 0.7, 2.0, 0.5);
    let p = r - a * a * r - q * b * b;
    let x = (-p + (p * p + 4.0 * b * b * q * r).sqrt()) / (2.0 * b * b);
    let expected = a * b * x / (r + b * b * x);

    let system = Sampled {
        transition: Matrix1::new(a),
        input: Matrix1::new(b),
    };
    let gain = design::lqr(&system, &Matrix1::new(q), &Matrix1::new(r)).unwrap();
    assert!((gain[0] - expected).abs() < 1e-13);
}

#[test]
fn no_other_gain_is_cheaper() {
    let rates = Matrix2::new(0.0, 1.0, 9.81, -0.1);
    let system = design::sample(&rates, &Vector2::new(0.0, 1.0), 0.05);
    let (error, effort) = (Matrix2::new(3.0, 0.5, 0.5, 1.0), Matrix1::new(0.2));
    let best = design::lqr(&system, &error, &effort).unwrap();
    let cost = |gain: &RowVector2<f64>| {
        let mut total = 0.0;
        for start in [
            Vector2::new(1.0, 0.0),
            Vector2::new(0.0, 1.0),
            Vector2::new(1.0, 1.0),
        ] {
            let mut x = start;
            for _ in 0..2000 {
                let u = -gain * x;
                total += x.dot(&(error * x)) + u.dot(&(effort * u));
                x = system.transition * x + system.input * u;
            }
        }
        total
    };
    let least = cost(&best);
    for direction in 0..16 {
        let (sin, cos) = (f64::from(direction) * 0.4).sin_cos();
        let other = best + RowVector2::new(cos, sin) * 0.01;
        assert!(cost(&other) > least);
    }
}

#[test]
fn the_steady_uncertainty_is_where_a_filter_really_settles() {
    let transition = Matrix2::new(1.0, 0.1, 0.0, 1.0);
    let sensor = RowVector2::new(1.0, 0.0);
    let (drift, noise) = (Matrix2::new(1e-3, 0.0, 0.0, 1e-2), Matrix1::new(0.04));
    let steady = design::steady_kalman(&transition, &sensor, &drift, &noise).unwrap();

    // The textbook recursion, long enough to settle.
    let mut p = Matrix2::identity();
    let mut gain = Vector2::zeros();
    for _ in 0..1000 {
        p = transition * p * transition.transpose() + drift;
        gain = p * sensor.transpose() / (sensor * p * sensor.transpose() + noise)[0];
        p -= gain * sensor * p;
    }
    assert!((steady.gain - gain).norm() < 1e-12);
    assert!((steady.after - p).norm() < 1e-12);
    let before = transition * p * transition.transpose() + drift;
    assert!((steady.before - before).norm() < 1e-12);
}

#[test]
fn what_cannot_work_is_an_error() {
    let one = Matrix1::new(1.0);
    // It grows, and the command does not reach it.
    let out_of_reach = Sampled {
        transition: Matrix2::new(1.1, 0.0, 0.0, 0.5),
        input: Vector2::new(0.0, 1.0),
    };
    let error = design::lqr(&out_of_reach, &Matrix2::identity(), &one);
    assert_eq!(error, Err(DesignError::NoSolution));

    // It stays where it is, and nobody minds.
    let free = Sampled {
        transition: Matrix2::new(1.0, 0.0, 0.0, 0.5),
        input: Vector2::new(1.0, 1.0),
    };
    let error = design::lqr(&free, &Matrix2::new(0.0, 0.0, 0.0, 1.0), &one);
    assert_eq!(error, Err(DesignError::NotStable));

    let system = Sampled {
        transition: Matrix2::new(1.0, 0.1, 0.0, 1.0),
        input: Vector2::new(0.0, 0.1),
    };
    for effort in [0.0, -1.0, f64::NAN] {
        let error = design::lqr(&system, &Matrix2::identity(), &Matrix1::new(effort));
        assert_eq!(error, Err(DesignError::NoSolution), "{effort}");
    }
    let nan = Matrix2::identity() * f64::NAN;
    assert!(design::lqr(&system, &nan, &one).is_err());

    // Nobody sees the first element, and it wanders.
    let blind = design::steady_kalman(
        &Matrix2::identity(),
        &RowVector2::new(0.0, 1.0),
        &Matrix2::identity(),
        &one,
    );
    assert!(blind.is_err());
}

#[test]
fn stability_is_told_from_the_eigenvalues_and_not_from_the_size() {
    // Grows a thousandfold at first, but dies out: both eigenvalues are 0.9.
    assert!(design::is_stable(&Matrix2::new(0.9, 1000.0, 0.0, 0.9)));
    assert!(!design::is_stable(&Matrix2::new(0.0, 1.0, 1.0001, 0.0)));
    assert!(!design::is_stable(&Matrix2::<f64>::identity()));
    assert!(!design::is_stable(&(Matrix2::identity() * f64::NAN)));
}

/// The reason why the docs insist on `f64`.
#[test]
fn single_precision_is_not_enough_for_some_designs() {
    // A pendulum on a cart, as in chapter 8 of the book.
    let rates = Matrix4::new(
        0.0, 1.0, 0.0, 0.0, //
        0.0, -0.2, 2.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, //
        0.0, -0.1, 6.0, 0.0,
    );
    let input = Vector4::new(0.0, 0.2, 0.0, 0.1);
    let dt = 0.002;
    let exact = design::sample(&rates, &input, dt);
    let gain = design::lqr(&exact, &(Matrix4::identity() * dt), &Matrix1::new(dt)).unwrap();
    assert!(design::is_stable(&(exact.transition - exact.input * gain)));

    let rough = design::sample(&rates.cast::<f32>(), &input.cast(), dt as f32);
    let off = design::lqr(
        &rough,
        &(Matrix4::identity() * dt as f32),
        &Matrix1::new(dt as f32),
    )
    .map_or(f64::INFINITY, |rough| {
        (rough.cast::<f64>() - gain).norm() / gain.norm()
    });
    assert!(off > 1e-3, "it got better: {off}. Update the docs");
}

/// The docs promise an error for a cost or a randomness that is not symmetric or is negative in some direction.
#[test]
fn a_cost_that_is_not_valid_is_an_error() {
    let system = Sampled {
        transition: Matrix2::new(1.0, 0.1, 0.0, 1.0),
        input: Vector2::new(0.0, 0.1),
    };
    let one = Matrix1::new(1.0);
    // Negative in one direction, but so little that a gain still comes out.
    let negative = Matrix2::new(1.0, 0.0, 0.0, -0.5);
    let lopsided = Matrix2::new(1.0, 2.0, 0.0, 1.0);
    for cost in [negative, lopsided] {
        let gain = design::lqr(&system, &cost, &one);
        assert_eq!(gain, Err(DesignError::NoSolution), "{cost}");
        // The same for the randomness of a filter.
        let sensor = RowVector2::new(1.0, 0.0);
        let steady = design::steady_kalman(&system.transition, &sensor, &cost, &one);
        assert_eq!(steady.err(), Some(DesignError::NoSolution), "{cost}");
    }

    // A cost that is 0 in some directions is a valid one, and rounding is no asymmetry.
    let flat = Matrix2::new(1.0, 0.0, 0.0, 0.0);
    let rounded = Matrix2::new(1.0, 0.1 + 1e-14, 0.1, 1.0);
    for cost in [
        flat,
        rounded,
        Matrix2::identity() * 1e-30,
        Matrix2::identity() * 1e30,
    ] {
        assert!(design::lqr(&system, &cost, &one).is_ok(), "{cost}");
    }
}
