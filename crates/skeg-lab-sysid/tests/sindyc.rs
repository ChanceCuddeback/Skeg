//! The examples of Brunton, Proctor & Kutz, *Sparse Identification of Nonlinear Dynamics with Control* (2016,
//! arXiv:1605.06682).
//!
//! The paper does not say which numbers the predator-prey model has. Here, they are those of the article that came
//! after it (Kaiser, Kutz & Brunton, 2018, doi:10.1098/rspa.2018.0335).

use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use skeg_lab_core::{Mat, linalg::cond};
use skeg_lab_dynamics::{Dynamics, rk4_step, systems::Lorenz};
use skeg_lab_sysid::{Sindy, polynomial_library, stlsq};

/// What was measured, one column per sample.
struct Data {
    x: Mat,
    u: Mat,
    dx: Mat,
}

/// Simulates `system` with the input `u(t, x)`, which stays the same for a step, and measures without any error.
fn record(
    system: &impl Dynamics,
    start: &[f64],
    dt: f64,
    steps: usize,
    mut u: impl FnMut(f64, &[f64]) -> f64,
) -> Data {
    let n = start.len();
    let mut data = Data {
        x: Mat::zeros(n, steps),
        u: Mat::zeros(1, steps),
        dx: Mat::zeros(n, steps),
    };
    let (mut x, mut dx) = (start.to_vec(), vec![0.0; n]);
    for k in 0..steps {
        let t = k as f64 * dt;
        let input = [u(t, &x)];
        system.rhs(t, &x, &input, &mut dx);
        for i in 0..n {
            data.x[(i, k)] = x[i];
            data.dx[(i, k)] = dx[i];
        }
        data.u[(0, k)] = input[0];
        x = rk4_step(system, t, &x, &input, dt);
    }
    data
}

/// The furthest that `model` gets from `data` if it only knows the start and the inputs.
fn error(model: &Sindy, data: &Data, dt: f64) -> f64 {
    let mut x: Vec<f64> = data.x.col(0).iter().copied().collect();
    let mut worst = 0.0_f64;
    for k in 0..data.x.ncols() {
        for (i, x) in x.iter().enumerate() {
            // NaN counts as far away.
            let off = (x - data.x[(i, k)]).abs();
            worst = if off.is_finite() {
                worst.max(off)
            } else {
                f64::INFINITY
            };
        }
        let input: Vec<f64> = data.u.col(k).iter().copied().collect();
        x = rk4_step(model, 0.0, &x, &input[..model.input_dim()], dt);
    }
    worst
}

fn sindyc(data: &Data, order: usize, lambda: f64) -> Sindy {
    Sindy::fit_with_inputs(
        data.x.as_ref(),
        data.u.as_ref(),
        data.dx.as_ref(),
        order,
        lambda,
    )
    .unwrap()
}

/// Eq. 22: prey and predators. The input acts on the prey by its square.
struct PredatorPrey;

impl Dynamics for PredatorPrey {
    fn state_dim(&self) -> usize {
        2
    }

    fn input_dim(&self) -> usize {
        1
    }

    fn rhs(&self, _t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
        dx[0] = 0.5 * x[0] - 0.025 * x[0] * x[1] + u[0] * u[0];
        dx[1] = -0.5 * x[1] + 0.005 * x[0] * x[1];
    }
}

/// Eq. 23: the Lorenz system, with some function of the input on the first state.
struct Pushed(fn(f64) -> f64);

impl Dynamics for Pushed {
    fn state_dim(&self) -> usize {
        3
    }

    fn input_dim(&self) -> usize {
        1
    }

    fn rhs(&self, t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
        Lorenz::default().rhs(t, x, &[], dx);
        dx[0] += self.0(u[0]);
    }
}

const LORENZ: [f64; 3] = [-8.0, 8.0, 27.0];
/// The time step of the paper for the Lorenz system.
const DT: f64 = 0.001;

/// Sec. 4.1: trained with 100 time units, and tested with the 100 after that.
#[test]
fn predators_and_prey_with_a_forced_population() {
    let dt = 0.01;
    let force = |t: f64, _: &[f64]| 2.0 * t.sin() + 2.0 * (t / 10.0).sin();
    let data = record(&PredatorPrey, &[60.0, 50.0], dt, 20_000, force);
    let part = |from: usize| Data {
        x: data.x.subcols(from, 10_000).to_owned(),
        u: data.u.subcols(from, 10_000).to_owned(),
        dx: data.dx.subcols(from, 10_000).to_owned(),
    };
    let (training, test) = (part(0), part(10_000));

    let model = sindyc(&training, 2, 0.001);
    assert_eq!(
        model.equations(&["x", "y", "u"]),
        [
            "x' = 0.500 x - 0.025 x y + 1.000 u^2",
            "y' = -0.500 y + 0.005 x y"
        ]
    );
    let missed = error(&model, &test, dt);
    assert!(missed < 1e-6, "{missed}");

    // SINDy without the input does not find out what happened.
    let naive = Sindy::fit(training.x.as_ref(), training.dx.as_ref(), 2, 0.001).unwrap();
    let missed = error(&naive, &test, dt);
    assert!(missed > 10.0, "{missed}");
}

/// Fig. 3b: the input acts by its cube.
#[test]
fn lorenz_with_forcing() {
    let system = Pushed(|u| u.powi(3));
    let data = record(&system, &LORENZ, DT, 50_000, |t, _| 0.5 + (40.0 * t).sin());
    let model = sindyc(&data, 3, 0.1);
    assert_eq!(
        model.equations(&["x", "y", "z", "u"]),
        [
            "x' = -10.000 x + 10.000 y + 1.000 u^3",
            "y' = 28.000 x - 1.000 y - 1.000 x z",
            "z' = -2.667 z + 1.000 x y"
        ]
    );
}

/// Fig. 3c: the input is a feedback. It needs some noise, or nothing tells it apart from the system.
#[test]
fn lorenz_with_feedback() {
    let system = Pushed(|u| u);
    let steps = 20_000;
    let feedback = |x: &[f64]| 26.0 - x[0];
    let library = |data: &Data| {
        let all = Mat::from_fn(4, steps, |i, k| {
            if i < 3 {
                data.x[(i, k)]
            } else {
                data.u[(0, k)]
            }
        });
        cond(polynomial_library(all.as_ref(), 2).as_ref()).unwrap()
    };

    let quiet = record(&system, &LORENZ, DT, steps, |_, x| feedback(x));
    assert!(library(&quiet) > 1e12, "{}", library(&quiet));

    let mut rng = StdRng::seed_from_u64(1);
    let data = record(&system, &LORENZ, DT, steps, |_, x| {
        let noise: f64 = rng.sample(StandardNormal);
        feedback(x) + 5.0 * noise
    });
    assert!(library(&data) < 1e8, "{}", library(&data));
    let model = sindyc(&data, 2, 0.1);
    assert_eq!(
        model.equations(&["x", "y", "z", "u"]),
        [
            "x' = -10.000 x + 10.000 y + 1.000 u",
            "y' = 28.000 x - 1.000 y - 1.000 x z",
            "z' = -2.667 z + 1.000 x y"
        ]
    );

    // It also knows what another input would do. After some time, chaos wins against any model.
    let test = record(&system, &LORENZ, DT, 5_000, |t, _| 50.0 * (10.0 * t).sin());
    let missed = error(&model, &test, DT);
    assert!(missed < 1e-3, "{missed}");

    // Eq. 21: the feedback itself.
    let theta = polynomial_library(quiet.x.as_ref(), 2);
    let law = stlsq(theta.as_ref(), quiet.u.transpose(), 0.1, 10).unwrap();
    for (i, want) in [26.0, -1.0].into_iter().enumerate() {
        assert!((law[(i, 0)] - want).abs() < 1e-9);
    }
    assert!((2..law.nrows()).all(|i| law[(i, 0)] == 0.0));
}

#[test]
fn no_inputs_is_plain_sindy() {
    let data = record(&Lorenz::default(), &LORENZ, 0.01, 1000, |_, _| 0.0);
    let plain = Sindy::fit(data.x.as_ref(), data.dx.as_ref(), 3, 0.025).unwrap();
    assert_eq!((plain.input_dim(), plain.nnz()), (0, 7));
}

#[test]
fn inputs_need_one_sample_for_each_state() {
    let (x, u) = (Mat::zeros(2, 50), Mat::zeros(1, 49));
    assert!(Sindy::fit_with_inputs(x.as_ref(), u.as_ref(), x.as_ref(), 1, 0.1).is_err());
}
