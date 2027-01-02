//! Examples of Kaheman, Kutz & Brunton, *SINDy-PI: a robust algorithm for parallel implicit sparse identification of
//! nonlinear dynamics* (2020, doi:10.1098/rspa.2020.0279).

use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use skeg_lab_core::Mat;
use skeg_lab_dynamics::{Dynamics, rk4_step};
use skeg_lab_sysid::{
    RationalModel, Sindy, central_difference4, polynomial_library, sindy_pi,
    sindy_pi::{Candidate, Ratio, Ratios, best},
};

/// Michaelis-Menten kinetics with the numbers of the paper: `x' = 0.6 - 1.5 x / (0.3 + x)`.
struct Enzyme;

impl Dynamics for Enzyme {
    fn state_dim(&self) -> usize {
        1
    }

    fn rhs(&self, _t: f64, x: &[f64], _u: &[f64], dx: &mut [f64]) {
        dx[0] = 0.6 - 1.5 * x[0] / (0.3 + x[0]);
    }
}

/// Runs of 5 s with 0.1 s between measurements, each from another amount up to 12.5. `noise` is on each measurement,
/// and the rates are from differences.
fn enzyme(runs: usize, noise: f64, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let (dt, parts) = (0.1, 10);
    let (mut amounts, mut rates) = (Vec::new(), Vec::new());
    for _ in 0..runs {
        let mut x = vec![rng.random_range(0.0..12.5)];
        let seen = Mat::from_fn(50, 1, |_, _| {
            let now = x[0] + noise * rng.sample::<f64, _>(StandardNormal);
            for _ in 0..parts {
                x = rk4_step(&Enzyme, 0.0, &x, &[], dt / f64::from(parts));
            }
            now
        });
        let rate = central_difference4(seen.as_ref(), dt);
        // There is no rate for the first two and the last two.
        amounts.extend((2..48).map(|k| seen[(k, 0)]));
        rates.extend(rate.col(0).iter().copied());
    }
    (amounts, rates)
}

fn library(amounts: &[f64], rate: Vec<f64>) -> Ratios {
    let x = Mat::from_fn(1, amounts.len(), |_, k| amounts[k]);
    let terms = polynomial_library(x.as_ref(), 4);
    Ratios {
        top: terms.clone(),
        bottom: terms,
        rate,
    }
}

fn text(candidate: &Candidate) -> String {
    RationalModel::new(vec![candidate.ratio.clone()], 0, 4)
        .equations(&["x"])
        .remove(0)
}

const RIGHT: &str = "x' = (0.600 - 3.000 x) / (1.000 + 3.333 x)";

/// With exact rates, any common factor of both polynomials is just as right, and the fit has to cope with that.
#[test]
fn an_enzyme_without_noise() {
    let exact = |runs, seed| {
        let (x, _) = enzyme(runs, 0.0, seed);
        let mut dx = [0.0];
        let rate = x.iter().map(|x| {
            Enzyme.rhs(0.0, &[*x], &[], &mut dx);
            dx[0]
        });
        library(&x, rate.collect())
    };
    for lambda in [0.01, 0.05, 0.2, 0.5] {
        let found = sindy_pi(&exact(20, 1), &exact(5, 2), lambda).unwrap();
        assert_eq!(found.len(), 5);
        assert_eq!(text(best(&found).unwrap()), RIGHT, "{lambda}");
    }
}

/// With noise, a sweep of thresholds finds the same terms. The implicit method before this one failed with far less.
#[test]
fn an_enzyme_with_noise() {
    for (noise, tolerance) in [(1e-5, 0.001), (1e-4, 0.01), (1e-3, 0.2)] {
        let data = |runs, seed| {
            let (x, rate) = enzyme(runs, noise, seed);
            library(&x, rate)
        };
        let (training, test) = (data(200, 1), data(50, 2));
        let found: Vec<Candidate> = (0..30)
            .map(|k| 0.01 * 10_f64.powf(f64::from(k) / 10.0))
            .flat_map(|lambda| sindy_pi(&training, &test, lambda).unwrap())
            .collect();
        let Ratio { top, bottom } = &best(&found).unwrap().ratio;
        for (i, want) in [0.6, -3.0, 0.0, 0.0, 0.0].into_iter().enumerate() {
            assert!((top[i] - want).abs() < tolerance, "{noise}: {top:?}");
            assert_eq!(top[i] == 0.0, want == 0.0, "{noise}: {top:?}");
        }
        for (i, want) in [1.0, 10.0 / 3.0, 0.0, 0.0, 0.0].into_iter().enumerate() {
            assert!((bottom[i] - want).abs() < tolerance, "{noise}: {bottom:?}");
            assert_eq!(bottom[i] == 0.0, want == 0.0, "{noise}: {bottom:?}");
        }
    }
}

/// A pendulum of 1 kg and 1 m under a cart of 1 kg that somebody pushes: the angle from hanging, the position, and
/// both speeds. The library has sines and cosines.
struct CartPendulum;

const GRAVITY: f64 = 9.81;

impl Dynamics for CartPendulum {
    fn state_dim(&self) -> usize {
        4
    }

    fn input_dim(&self) -> usize {
        1
    }

    fn rhs(&self, _t: f64, x: &[f64], u: &[f64], dx: &mut [f64]) {
        let ((sin, cos), turn, push) = (x[0].sin_cos(), x[2], u[0]);
        let mass = 2.0 - cos * cos;
        dx[0] = x[2];
        dx[1] = x[3];
        dx[2] = -(push * cos + sin * cos * turn * turn + 2.0 * GRAVITY * sin) / mass;
        dx[3] = (push + sin * turn * turn + GRAVITY * sin * cos) / mass;
    }
}

/// The names of the terms that [`swing`] has in `N` and in `D`.
const TOP: [&str; 16] = [
    "1",
    "sin",
    "cos",
    "sin cos",
    "cos²",
    "w",
    "w²",
    "w sin",
    "w cos",
    "w² sin",
    "w² cos",
    "w² sin cos",
    "u",
    "u sin",
    "u cos",
    "v",
];
const BOTTOM: [&str; 5] = ["1", "sin", "cos", "sin cos", "cos²"];

/// Some seconds of the pendulum, and the acceleration `which`. The steps and the pushes are those of the paper.
fn swing(start: [f64; 4], seconds: usize, which: usize, push: impl Fn(f64) -> f64) -> Ratios {
    let dt = 0.001;
    let (mut x, mut dx) = (start.to_vec(), vec![0.0; 4]);
    let (mut rows, mut rate) = (Vec::new(), Vec::new());
    for k in 0..1000 * seconds {
        let u = [push(k as f64 * dt)];
        CartPendulum.rhs(0.0, &x, &u, &mut dx);
        rows.push([x[0], x[2], x[3], u[0]]);
        rate.push(dx[which]);
        x = rk4_step(&CartPendulum, 0.0, &x, &u, dt);
    }
    let top = Mat::from_fn(rows.len(), TOP.len(), |k, j| {
        let [angle, w, v, u] = rows[k];
        let (sin, cos) = angle.sin_cos();
        [
            1.0,
            sin,
            cos,
            sin * cos,
            cos * cos,
            w,
            w * w,
            w * sin,
            w * cos,
            w * w * sin,
            w * w * cos,
            w * w * sin * cos,
            u,
            u * sin,
            u * cos,
            v,
        ][j]
    });
    let bottom = Mat::from_fn(rows.len(), BOTTOM.len(), |k, j| top[(k, j)]);
    Ratios { top, bottom, rate }
}

#[test]
fn a_pendulum_under_a_pushed_cart() {
    // D is 1 - cos² / 2 for both.
    let turning = [("sin", -GRAVITY), ("w² sin cos", -0.5), ("u cos", -0.5)];
    let moving = [("sin cos", GRAVITY / 2.0), ("w² sin", 0.5), ("u", 0.5)];
    for (which, want) in [(2, turning), (3, moving)] {
        let training = swing([0.3, 0.0, 1.0, 0.0], 16, which, |t| {
            -0.2 + 0.5 * (6.0 * t).sin()
        });
        let test = swing([0.1, 0.0, 0.1, 0.0], 2, which, |t| {
            -1.0 + t.sin() + 3.0 * (2.0 * t).sin()
        });
        let found = sindy_pi(&training, &test, 0.05).unwrap();
        let winner = best(&found).unwrap();
        for (i, name) in TOP.iter().enumerate() {
            let real = want
                .iter()
                .find(|(n, _)| n == name)
                .map_or(0.0, |(_, c)| *c);
            assert!(
                (winner.ratio.top[i] - real).abs() < 1e-6,
                "{name}: {winner:?}"
            );
        }
        for (i, real) in [1.0, 0.0, 0.0, 0.0, -0.5].into_iter().enumerate() {
            assert!((winner.ratio.bottom[i] - real).abs() < 1e-6, "{winner:?}");
        }
        assert_eq!(winner.ratio.nnz(), 5);
        // The two terms that are in D are right guesses, and say the same.
        for right in [0, 4] {
            assert!(found[right].error < 1e-9, "{:?}", found[right]);
        }
    }
}

#[test]
fn a_model_with_fractions_and_inputs_can_be_simulated() {
    // x' = (2 u - x) / (1 + x²), in the libraries 1, x, u, x², x u, u² and 1, x, x².
    let ratio = Ratio {
        top: vec![0.0, -1.0, 2.0, 0.0, 0.0, 0.0],
        bottom: vec![1.0, 0.0, 1.0],
    };
    let model = RationalModel::new(vec![ratio], 1, 2);
    assert_eq!(
        model.equations(&["x", "u"]),
        ["x' = (-1.000 x + 2.000 u) / (1.000 + 1.000 x^2)"]
    );
    assert_eq!(
        (model.state_dim(), model.input_dim(), model.nnz()),
        (1, 1, 4)
    );
    let mut dx = [0.0];
    model.rhs(0.0, &[3.0], &[4.0], &mut dx);
    assert!((dx[0] - 0.5).abs() < 1e-12);
}

#[test]
fn a_plain_model_is_a_fraction_as_well() {
    let x = Mat::from_fn(2, 60, |i, k| ((1.0 + i as f64) * 0.3 * k as f64).sin());
    let u = Mat::from_fn(1, 60, |_, k| (0.7 * k as f64).cos());
    let dx = Mat::from_fn(2, 60, |i, k| {
        if i == 0 {
            x[(1, k)]
        } else {
            u[(0, k)] - x[(0, k)]
        }
    });
    let plain = Sindy::fit_with_inputs(x.as_ref(), u.as_ref(), dx.as_ref(), 2, 0.1).unwrap();
    let model = RationalModel::from(&plain);
    let names = ["x", "v", "u"];
    assert_eq!(model.equations(&names), plain.equations(&names));
    assert_eq!(model.nnz(), plain.nnz());
}

#[test]
fn wrong_sizes_are_errors() {
    let ratios = |m: usize, p: usize, rates: usize| Ratios {
        top: Mat::from_fn(m, p, |i, j| ((i + 1) * (j + 1)) as f64),
        bottom: Mat::from_fn(m, 1, |_, _| 1.0),
        rate: vec![1.0; rates],
    };
    let good = ratios(9, 2, 9);
    assert!(sindy_pi(&good, &ratios(9, 2, 8), 0.1).is_err());
    assert!(sindy_pi(&good, &ratios(9, 3, 9), 0.1).is_err());
    assert!(sindy_pi(&ratios(2, 2, 2), &good, 0.1).is_err());
}
