//! Compares `skeg`, which runs on chips, with the crates in here. Both compute the same things with
//! other matrix libraries and in other ways, so a mistake would have to be made twice.
#![cfg(all(
    feature = "chip",
    feature = "control",
    feature = "dynamics",
    feature = "mlc"
))]

use skeg_lab::{
    Mat, chip,
    chip::skeg::{
        Controller, Elapsed,
        design::{self, Sampled},
        feedback::{Lqg, StateFeedback},
        filter as chip_filter,
        kalman::{Actuated, Estimate, Kalman, LinearMotion, ScalarSensor},
        nalgebra::{Matrix1, Matrix4, RowVector4, SMatrix, Vector1, Vector4},
        seek::{ExtremumSeeker, Wiggle},
        sim,
    },
    control::{Band, SisoFilter, StateSpace, butter, c2d, lqe, lqr},
    core::linalg::{diag, eigenvalues},
    dynamics::{Dynamics, linearize, rk4_step, systems::CartPendulum},
    mlc::{Esc, Integrator},
    sysid::Sindy,
};

const PI: f64 = std::f64::consts::PI;

/// The cart-pendulum of chapter 8, standing upright.
fn upright() -> (Mat, Mat, Matrix4<f64>, Vector4<f64>) {
    let (a, b) = CartPendulum::default().linear_model(true);
    let fixed = (
        chip::matrix(a.as_ref()).unwrap(),
        chip::matrix(b.as_ref()).unwrap(),
    );
    (a, b, fixed.0, fixed.1)
}

fn mat<const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> Mat {
    Mat::from_fn(R, C, |i, j| m[(i, j)])
}

fn off<const R: usize, const C: usize>(ours: &SMatrix<f64, R, C>, theirs: &Mat) -> f64 {
    let theirs: SMatrix<f64, R, C> = chip::matrix(theirs.as_ref()).unwrap();
    (ours - theirs).norm() / theirs.norm()
}

/// The largest eigenvalue by size. Below 1, the system comes to rest.
fn radius(m: &Mat) -> f64 {
    let values = eigenvalues(m.as_ref()).unwrap();
    values.iter().map(|z| z.re.hypot(z.im)).fold(0.0, f64::max)
}

#[test]
fn both_sample_a_system_alike() {
    let (a, b, rates, input) = upright();
    for dt in [0.001, 0.01, 0.1, 1.0] {
        let theirs = c2d(&StateSpace::full_state(a.clone(), b.clone()).unwrap(), dt);
        let ours = design::sample(&rates, &input, dt);
        assert!(off(&ours.transition, &theirs.a) < 1e-13, "{dt}");
        assert!(off(&ours.input, &theirs.b) < 1e-13, "{dt}");
    }
}

#[test]
fn a_sampled_lqr_approaches_the_continuous_one() {
    let (a, b, rates, input) = upright();
    let (q, r) = (Mat::identity(4, 4), diag(&[0.01]));
    let continuous = lqr(a.as_ref(), b.as_ref(), q.as_ref(), r.as_ref()).unwrap();
    // The difference comes from the pauses between commands, so it has to shrink with them.
    let difference = |dt: f64| {
        let system = design::sample(&rates, &input, dt);
        let gain = design::lqr(
            &system,
            &(Matrix4::identity() * dt),
            &Matrix1::new(0.01 * dt),
        )
        .unwrap();
        off(&gain, &continuous.k)
    };
    let (coarse, fine) = (difference(1e-2), difference(1e-3));
    assert!(fine < 5e-3, "{fine}");
    assert!((8.0..12.0).contains(&(coarse / fine)), "{coarse} {fine}");
}

/// This is why `skeg` samples the model first.
#[test]
fn a_continuous_gain_fails_at_a_low_rate_and_a_sampled_one_does_not() {
    let (a, b, rates, input) = upright();
    let continuous = lqr(
        a.as_ref(),
        b.as_ref(),
        Mat::identity(4, 4).as_ref(),
        diag(&[1e-4]).as_ref(),
    )
    .unwrap();
    let dt = 0.1;
    let system = design::sample(&rates, &input, dt);
    let gain = design::lqr(
        &system,
        &(Matrix4::identity() * dt),
        &Matrix1::new(1e-4 * dt),
    )
    .unwrap();
    let Sampled { transition, input } = system;
    let continuous: RowVector4<f64> = chip::matrix(continuous.k.as_ref()).unwrap();
    assert!(radius(&mat(&(transition - input * continuous))) > 1.0);
    assert!(radius(&mat(&(transition - input * gain))) < 1.0);
}

#[test]
fn both_agree_on_what_is_stable() {
    let (_, _, rates, input) = upright();
    let Sampled { transition, input } = design::sample(&rates, &input, 0.02);
    for k in 0..200 {
        let gain = RowVector4::new(-1.0, -3.0, 60.0, 25.0) * (f64::from(k) * 0.05);
        let closed = transition - input * gain;
        let radius = radius(&mat(&closed));
        if (radius - 1.0).abs() > 1e-9 {
            assert_eq!(design::is_stable(&closed), radius < 1.0, "{k}: {radius}");
        }
    }
}

#[test]
fn a_sampled_kalman_filter_approaches_the_continuous_one() {
    let (a, _, rates, input) = upright();
    let c = Mat::from_fn(1, 4, |_, j| if j == 0 { 1.0 } else { 0.0 });
    let (vd, vn) = (0.04, 2e-4);
    let continuous = lqe(
        a.as_ref(),
        Mat::identity(4, 4).as_ref(),
        c.as_ref(),
        (Mat::identity(4, 4) * chip_scale(vd)).as_ref(),
        diag(&[vn]).as_ref(),
    )
    .unwrap();
    let dt = 1e-4;
    let system = design::sample(&rates, &input, dt);
    let steady = design::steady_kalman(
        &system.transition,
        &RowVector4::new(1.0, 0.0, 0.0, 0.0),
        &(Matrix4::identity() * vd * dt),
        // Many readings with more noise say as much as a continuous one with less.
        &Matrix1::new(vn / dt),
    )
    .unwrap();
    assert!(off(&(steady.gain / dt), &continuous.kf) < 5e-3);
    assert!(off(&steady.after, &continuous.p) < 5e-3);
}

fn chip_scale(x: f64) -> skeg_lab::faer::Scale<f64> {
    skeg_lab::faer::Scale(x)
}

#[test]
fn both_butterworth_filters_give_the_same_output() {
    fn compare<const S: usize>() {
        for (ours, theirs) in [
            (chip_filter::Band::Low, Band::Lowpass),
            (chip_filter::Band::High, Band::Highpass),
        ] {
            let mut ours = chip_filter::butterworth::<f64, S>(ours, 30.0, 500.0);
            // Theirs wants the cutoff as a part of half the rate.
            let mut theirs = butter(2 * S, 30.0 / 250.0, theirs).unwrap();
            for i in 0..2000 {
                let x = (f64::from(i) * 0.13).sin() + f64::from(i % 97) * 0.02;
                let (ours, theirs) = (ours.step(x).unwrap(), theirs.step(x));
                assert!((ours - theirs).abs() < 1e-9, "order {}, {i}", 2 * S);
            }
        }
    }
    compare::<1>();
    compare::<2>();
    compare::<3>();
}

#[test]
fn both_simulate_and_linearize_alike() {
    let cart = CartPendulum::default();
    let rates = |x: &Vector4<f64>, u: &Vector1<f64>| {
        let mut dx = Vector4::zeros();
        cart.rhs(0.0, x.as_slice(), u.as_slice(), dx.as_mut_slice());
        dx
    };
    let (ours, input) = sim::linearize(rates, &Vector4::new(0.0, 0.0, PI, 0.0), &Vector1::zeros());
    let (theirs, theirs_input) = linearize(&cart, &[0.0, 0.0, PI, 0.0], &[0.0]);
    assert!(off(&ours, &theirs) < 1e-8);
    assert!(off(&input, &theirs_input) < 1e-8);

    let mut ours = Vector4::new(0.0, 0.0, 1.0, 0.0);
    let mut theirs = ours.as_slice().to_vec();
    for i in 0..500 {
        let u = Vector1::new((f64::from(i) * 0.01).sin());
        ours = sim::rk4(|x| rates(x, &u), &ours, 0.01);
        theirs = rk4_step(&cart, 0.0, &theirs, u.as_slice(), 0.01);
    }
    assert!((ours - Vector4::from_column_slice(&theirs)).norm() < 1e-9);
}

#[test]
fn a_found_model_runs_the_same_on_a_chip() {
    // The Lorenz system: x, y, z, xy and xz in a library up to degree 2, whose order is
    // 1, x, y, z, xx, xy, xz, yy, yz, zz.
    let mut xi = Mat::zeros(10, 3);
    for (row, column, value) in [
        (1, 0, -10.0),
        (2, 0, 10.0),
        (1, 1, 28.0),
        (2, 1, -1.0),
        (6, 1, -1.0),
        (3, 2, -8.0 / 3.0),
        (5, 2, 1.0),
    ] {
        xi[(row, column)] = value;
    }
    let found = Sindy::from_coefficients(xi, 2);
    assert_eq!(chip::terms(&found), 5);
    let model = chip::polynomial::<f64, 3, 5>(&found).unwrap();
    for x in [[-8.0, 8.0, 27.0], [1.0, 2.0, 3.0]] {
        let mut theirs = [0.0; 3];
        found.rhs(0.0, &x, &[], &mut theirs);
        let ours = model.rates(&x.into());
        assert!((ours - skeg::nalgebra::Vector3::from(theirs)).norm() < 1e-12);
    }
    assert!(chip::polynomial::<f64, 3, 4>(&found).is_err());
    assert!(chip::polynomial::<f64, 2, 5>(&found).is_err());
}

#[test]
fn a_found_model_with_inputs_is_not_for_a_chip() {
    // x' = u in the library 1, x, u.
    let mut xi = Mat::zeros(3, 1);
    xi[(2, 0)] = 1.0;
    let found = Sindy::from_coefficients_with_inputs(xi, 1, 1);
    assert!(chip::polynomial::<f64, 1, 1>(&found).is_err());
}

#[test]
fn both_find_the_same_optimum() {
    // Code 10.4 of the book, whose best input is 5.
    let score = |u: f64| 25.0 - (5.0 - u).powi(2);
    let dt = 0.01;
    let wiggle = Wiggle {
        amplitude: 0.2,
        hertz: 10.0,
    };
    let mut ours = ExtremumSeeker::new(wiggle, 5.0, 0.0, 10.0).starting_at(0.0);
    let mut high_pass = butter(1, 2.0 * dt, Band::Highpass).unwrap();
    high_pass.settle(score(0.0));
    let mut theirs = Esc::new(
        0.2,
        2.0 * PI * 10.0,
        0.0,
        high_pass,
        Integrator::new(5.0, dt),
    );
    let (mut u, mut v, mut best) = (0.0, 0.0, 0.0);
    for i in 0..2000 {
        u = ours.step(&score(u), Elapsed::seconds(dt)).unwrap();
        let step = theirs.update(f64::from(i) * dt, score(v));
        (v, best) = (step.u, step.uhat);
    }
    assert!((best - 5.0).abs() < 0.1, "{best}");
    assert!((ours.best() - best).abs() < 0.15, "{} {best}", ours.best());
}

/// The whole thing: designed here, run in `f32`, against the nonlinear simulation in here.
#[test]
fn a_cart_balances_its_pendulum_from_the_position_alone() {
    let cart = CartPendulum::default();
    let (_, _, rates, input) = upright();
    let (dt, sigma) = (0.01, 0.002);
    let system = design::sample(&rates, &input, dt);
    let gain = design::lqr(
        &system,
        &(Matrix4::identity() * dt),
        &Matrix1::new(1e-3 * dt),
    )
    .unwrap();
    let motion = LinearMotion::new(rates.cast(), Matrix4::identity() * 1e-3);
    let filter = Kalman::new(
        Actuated::new(motion, input.cast()),
        ScalarSensor::new(RowVector4::new(1.0, 0.0, 0.0, 0.0), sigma as f32),
        Estimate::new(Vector4::zeros(), Matrix4::identity() * 0.01),
    );
    let mut control = Lqg::new(
        filter,
        StateFeedback::new(gain.cast::<f32>()).with_limit(200.0),
    );

    let mut x = vec![0.0, 0.0, PI + 0.05, 0.0];
    let mut worst: f64 = 0.0;
    for i in 0..3000 {
        // Not noise, but it looks random enough.
        let noise = (f64::from(i) * 12.989_8).sin() * sigma;
        let reading = (x[0] + noise) as f32;
        let out = control.step(&reading, Elapsed::seconds(dt as f32)).unwrap();
        for _ in 0..5 {
            x = rk4_step(&cart, 0.0, &x, &[f64::from(out.command[0])], dt / 5.0);
        }
        if i > 1000 {
            worst = worst.max((x[2] - PI).abs());
        }
    }
    assert!(worst < 0.05, "{worst} rad");
    assert!(x[0].abs() < 0.2, "{x:?}");
}
