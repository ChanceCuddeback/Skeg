//! Policy search against SciPy and Drake. See `py/underactuated/policy_search_reference.py`.

mod common;

use common::Reference;
use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_optimal::{
    nalgebra::{
        DVector, Matrix1, Matrix2, Matrix3, RowVector2, SMatrix, SVector, Vector1, Vector2,
    },
    policy_search::{
        Baseline, ClosedLoop, Direction, LqrSearch, ParametricPolicy, PathCost, Perturbation, Time,
        WeightPerturbation,
    },
    skeg::{optimize::Number, real::Real},
    systems::{DoubleIntegrator, Pendulum},
};

fn reference() -> Reference {
    Reference::new(include_str!("reference/policy_search.txt"))
}

/// Runs a check on the three systems for both kinds of time.
fn each_lqr(mut check: impl FnMut(&Reference, &str, Time)) {
    let answers = reference();
    for (kind, time) in [
        ("continuous", Time::Continuous),
        ("discrete", Time::Discrete),
    ] {
        for case in 0..3 {
            check(&answers, &format!("{kind}{case}"), time);
        }
    }
}

fn search<const N: usize, const M: usize>(
    answers: &Reference,
    name: &str,
    time: Time,
) -> (LqrSearch<N, M>, SMatrix<f64, M, N>, SMatrix<f64, M, N>) {
    let search = LqrSearch {
        time,
        a: answers.matrix(&format!("{name}.a")),
        b: answers.matrix(&format!("{name}.b")),
        q: answers.matrix(&format!("{name}.q")),
        r: answers.matrix(&format!("{name}.r")),
        starts: answers.matrix(&format!("{name}.omega")),
    };
    (
        search,
        answers.matrix(&format!("{name}.k")),
        answers.matrix(&format!("{name}.best")),
    )
}

/// Calls a generic function with the size of the system.
macro_rules! sized {
    ($f:ident, $answers:expr, $name:expr, $time:expr) => {
        match $name.chars().last() {
            Some('0') => $f::<2, 1>($answers, $name, $time),
            Some('1') => $f::<3, 2>($answers, $name, $time),
            _ => $f::<4, 2>($answers, $name, $time),
        }
    };
}

fn relative<const R: usize, const C: usize>(
    ours: &SMatrix<f64, R, C>,
    other: &SMatrix<f64, R, C>,
) -> f64 {
    (ours - other).norm() / other.norm()
}

/// `P` and `X` from SciPy, the cost from a linear system of equations, and the gradient of that by a complex step,
/// without a formula for it. All have about 12 digits: the systems are small, and none is close to
/// the edge of stability.
#[test]
fn an_evaluation_is_that_of_scipy() {
    fn check<const N: usize, const M: usize>(answers: &Reference, name: &str, time: Time) {
        let (search, gain, _) = search::<N, M>(answers, name, time);
        let found = search.evaluate(&gain).unwrap();
        let matrix = |what: &str| answers.matrix(&format!("{name}.{what}"));
        for (what, gap) in [
            ("P", relative(&found.cost_to_go, &matrix("p"))),
            ("X", relative(&found.energy, &matrix("x"))),
        ] {
            assert!(gap < 1e-10, "{name} {what}: {gap:e}");
        }
        let cost = answers.value(&format!("{name}.cost"));
        assert!((found.cost / cost - 1.0).abs() < 1e-10, "{name}");
        let gap = relative(
            &found.gradient,
            &answers.matrix(&format!("{name}.gradient")),
        );
        assert!(gap < 1e-10, "{name} gradient: {gap:e}");
        println!("{name}: gradient {gap:e}");

        // The other two are the same slope, seen with another ruler.
        assert!(relative(&(found.natural * found.energy), &found.gradient) < 1e-12);
        let ruler = match time {
            Time::Continuous => search.r,
            Time::Discrete => search.r + search.b.transpose() * found.cost_to_go * search.b,
        };
        assert!(relative(&(ruler * found.gauss_newton), &found.natural) < 1e-12);
    }
    each_lqr(|answers, name, time| sized!(check, answers, name, time));
}

/// The gradient is 0 at Drake's gain, and all ways downhill lead there.
#[test]
fn every_way_downhill_ends_at_the_riccati_gain() {
    fn check<const N: usize, const M: usize>(answers: &Reference, name: &str, time: Time) {
        let (search, start, best) = search::<N, M>(answers, name, time);
        let at_best = search.evaluate(&best).unwrap();
        let lowest = answers.value(&format!("{name}.best_cost"));
        assert!((at_best.cost / lowest - 1.0).abs() < 1e-9, "{name}");
        assert!(at_best.gradient.norm() < 1e-7 * lowest, "{name}");
        for (direction, longest, steps) in [
            (Direction::Gradient, 1.0, 20_000),
            (Direction::Natural, 1.0, 2000),
            (Direction::GaussNewton, 0.5, 30),
        ] {
            let path = search.descend(start, direction, longest, steps).unwrap();
            assert!(path.costs.windows(2).all(|pair| pair[1] < pair[0]));
            let gap = relative(path.gains.last().unwrap(), &best);
            println!(
                "{name} {direction:?}: {} steps, {gap:e}",
                path.gains.len() - 1
            );
            // The cost is flat at its lowest point, so a search that compares costs can only get about half of
            // the 16 digits, and fewer where the valley is wide.
            assert!(gap < 1e-5, "{name} {direction:?}: {gap:e}");
        }
    }
    each_lqr(|answers, name, time| sized!(check, answers, name, time));
}

/// Each step of policy iteration is the same as with SciPy, and the error of each is about the square of
/// that before.
#[test]
fn policy_iteration_is_that_of_kleinman_and_hewer() {
    fn check<const N: usize, const M: usize>(answers: &Reference, name: &str, time: Time) {
        let (search, start, best) = search::<N, M>(answers, name, time);
        let gains = search.policy_iteration(start, 12).unwrap();
        for (i, gain) in gains.iter().take(6).enumerate() {
            let expected = answers.matrix(&format!("{name}.iterate{}", i + 1));
            assert!(relative(gain, &expected) < 1e-9, "{name} {i}");
        }
        // The first step can go too far, and then the error only halves for a while.
        let errors: Vec<f64> = gains.iter().map(|gain| relative(gain, &best)).collect();
        println!("{name}: {errors:?}");
        assert!(errors[11] < 1e-11, "{name}: {errors:?}");
        // Close by, it is quadratic: error[i + 1] < c * error[i]², until rounding takes over.
        let close = errors
            .windows(2)
            .filter(|pair| pair[0] < 0.1 && pair[1] > 1e-11);
        assert!(close.clone().count() >= 1);
        for pair in close {
            assert!(pair[1] < 3.0 * pair[0] * pair[0], "{name}: {errors:?}");
        }
    }
    each_lqr(|answers, name, time| sized!(check, answers, name, time));
}

/// The example of the notes: two gains that work, but not the one in the middle.
#[test]
fn gains_that_stabilize_can_have_one_between_them_that_does_not() {
    let search = LqrSearch {
        time: Time::Discrete,
        a: Matrix3::identity(),
        b: Matrix3::identity(),
        q: Matrix3::identity(),
        r: Matrix3::identity(),
        starts: Matrix3::identity(),
    };
    let one = Matrix3::new(1.0, 0.0, -10.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    let other = Matrix3::new(1.0, -10.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0);
    let middle = (one + other) * 0.5;
    let answers = reference();
    let radii = answers.values("nonconvex.radii");
    for (gain, radius) in [one, other, middle].iter().zip(radii) {
        assert_eq!(search.is_stabilizing(gain), *radius < 1.0);
        assert_eq!(search.evaluate(gain).is_some(), *radius < 1.0);
    }
    assert!(
        search
            .descend(middle, Direction::Gradient, 1.0, 1)
            .is_none()
    );
    assert!(search.policy_iteration(middle, 1).is_none());
    // From both sides, it still finds the same one. For A = B = Q = R = 1, that is 1/φ, the golden ratio.
    let golden = (5f64.sqrt() - 1.0) / 2.0;
    for start in [one, other] {
        let path = search
            .descend(start, Direction::Gradient, 1.0, 5000)
            .unwrap();
        let gap = (path.gains.last().unwrap() - Matrix3::identity() * golden).norm();
        assert!(gap < 1e-6, "{gap:e}");
    }
}

/// A slope that vanishes only at the lowest point: the notes say that `½ f'² ≥ 0.175 f` for `x² + 3 sin² x`, after
/// a proof by computer. Far out, the ratio goes to 2.
#[test]
fn a_function_with_dents_can_have_a_single_valley() {
    let ratio = |x: f64| {
        let slope = 2.0 * x + 6.0 * x.sin() * x.cos();
        0.5 * slope * slope / (x * x + 3.0 * x.sin().powi(2))
    };
    let least = (1..200_000)
        .map(|i| ratio(f64::from(i) * 1e-4))
        .fold(f64::INFINITY, f64::min);
    println!("least ratio {least}");
    assert!((0.175..0.177).contains(&least), "{least}");
}

/// `u = αᵀ φ(x)` with the nine features of the notes.
struct Features;

impl ParametricPolicy<2, 1, 9> for Features {
    fn input<S: Real, T: Number<S>>(
        &self,
        parameters: &SVector<T, 9>,
        x: &Vector2<T>,
    ) -> Vector1<T> {
        let ((s, c), w) = (x[0].sin_cos(), x[1]);
        let features = [T::one(), s, c, w, s * s, s * c, w * s, w * c, w * w];
        let sum = parameters
            .iter()
            .zip(features)
            .fold(T::zero(), |sum, (a, f)| sum + *a * f);
        Vector1::new(sum)
    }
}

/// To swing up. The notes have the square of the angle, which jumps when it wraps, so this has a cosine.
struct Upright;

impl PathCost<2, 1> for Upright {
    fn rate<S: Real, T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> T {
        (x[0].cos() + T::one()) * T::constant(20.0) + x[1] * x[1] + u[0] * u[0]
    }
    fn end<S: Real, T: Number<S>>(&self, x: &Vector2<T>) -> T {
        (x[0].cos() + T::one()) * T::constant(50.0) + x[1] * x[1] * T::constant(3.0)
    }
}

const SWING: ClosedLoop<Pendulum, Features, Upright> = ClosedLoop {
    system: Pendulum {
        mass: 1.0,
        length: 0.5,
        damping: 0.1,
        gravity: 9.81,
    },
    policy: Features,
    cost: Upright,
    dt: 0.05,
    steps: 50,
};

/// Drake's pendulum with Drake's automatic derivatives, through the same Runge-Kutta steps.
#[test]
fn the_gradient_along_a_path_is_that_of_drake() {
    let answers = reference();
    let weights = answers.vector::<9>("pendulum.weights");
    let (mut starts, mut mean) = (Vec::new(), (0.0, SVector::<f64, 9>::zeros()));
    for i in 0..4 {
        let start = answers.vector::<2>(&format!("pendulum{i}.start"));
        let expected = answers.vector::<9>(&format!("pendulum{i}.gradient"));
        let cost = answers.value(&format!("pendulum{i}.cost"));
        let (ours, gradient) = SWING.gradient(&weights, &start);
        let gap = relative(&gradient, &expected);
        println!("{i}: cost {:e}, gradient {gap:e}", ours / cost - 1.0);
        assert!((ours / cost - 1.0).abs() < 1e-11);
        // The path is unstable, which multiplies rounding errors by a few hundred.
        assert!(gap < 1e-10, "{i}: {gap:e}");
        assert!((SWING.cost(&weights, &start) - ours).abs() < 1e-12 * ours);
        starts.push(start);
        mean = (mean.0 + cost / 4.0, mean.1 + expected / 4.0);
    }
    let (cost, gradient) = SWING.mean_gradient(&weights, &starts);
    assert!((cost / mean.0 - 1.0).abs() < 1e-11);
    assert!(relative(&gradient, &mean.1) < 1e-10);

    // And with small differences, which have half of the digits.
    let h = 1e-6;
    let differences = SVector::<f64, 9>::from_fn(|i, _| {
        let mut moved = SVector::zeros();
        moved[i] = h;
        let cost = |weights: &SVector<f64, 9>| SWING.cost(weights, &starts[0]);
        (cost(&(weights + moved)) - cost(&(weights - moved))) / (2.0 * h)
    });
    assert!(relative(&SWING.gradient(&weights, &starts[0]).1, &differences) < 1e-6);
}

/// `u = −K x`.
struct Gain;

impl ParametricPolicy<2, 1, 2> for Gain {
    fn input<S: Real, T: Number<S>>(&self, gain: &Vector2<T>, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(-(gain[0] * x[0] + gain[1] * x[1]))
    }
}

struct Quadratic;

impl PathCost<2, 1> for Quadratic {
    fn rate<S: Real, T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> T {
        x[0] * x[0] + (x[1] * x[1] + u[0] * u[0]) * T::constant(0.1)
    }
    fn end<S: Real, T: Number<S>>(&self, x: &Vector2<T>) -> T {
        x[0] * x[0] * T::constant(2.0) + x[1] * x[1]
    }
}

/// The mean of many guesses against the exact gradient of the expected cost, from its covariance. The mean
/// of `n` guesses is off by their scatter over `√n`, and by 4 times that only once in 16 000.
#[test]
fn guesses_from_noisy_inputs_are_right_on_average() {
    let answers = reference();
    let gain = answers.vector::<2>("actions.gain");
    let start = answers.vector::<2>("actions.start");
    let expected = answers.vector::<2>("actions.gradient");
    let brick = ClosedLoop {
        system: DoubleIntegrator,
        policy: Gain,
        cost: Quadratic,
        dt: 0.2,
        steps: 10,
    };
    let mut scatter = Vec::new();
    for baseline in [0.0, answers.value("actions.cost")] {
        let mut rng = StdRng::seed_from_u64(5);
        let count = 200_000;
        let (mut costs, mut sum, mut squares) = (0.0, Vector2::zeros(), Vector2::zeros());
        for _ in 0..count {
            let (cost, guess) = brick.likelihood_ratio(&gain, &start, 0.5, baseline, &mut rng);
            costs += cost;
            sum += guess;
            squares += guess.component_mul(&guess);
        }
        let count = f64::from(count);
        let mean = sum / count;
        let error = (squares / count - mean.component_mul(&mean)).map(|v| (v / count).sqrt());
        println!("{mean:?} {expected:?} ± {error:?}");
        for i in 0..2 {
            assert!((mean[i] - expected[i]).abs() < 4.0 * error[i]);
            // So that this can fail: the error is much smaller than the gradient.
            assert!(error[i] < 0.1 * expected[i].abs());
        }
        assert!((costs / count - answers.value("actions.cost")).abs() < 0.01);
        scatter.push(error.norm());
    }
    assert!(scatter[1] < scatter[0], "{scatter:?}");
}

/// The formulas against 400 000 updates each, on a straight cost, for which they are exact.
#[test]
fn the_signal_to_noise_ratio_is_that_of_the_formula() {
    let mut rng = StdRng::seed_from_u64(7);
    let mut worst = 0_f64;
    for (perturbation, by_hand) in [
        (Perturbation::Gaussian, [1.0 / 2.0, 1.0 / 5.0, 1.0 / 11.0]),
        (Perturbation::Uniform, [1.0 / 0.8, 1.0 / 3.8, 1.0 / 9.8]),
        (Perturbation::Signs, [f64::INFINITY, 1.0 / 3.0, 1.0 / 9.0]),
    ] {
        for (parameters, by_hand) in [1, 4, 10].into_iter().zip(by_hand) {
            // Not the same slope for all, because only the length counts.
            let slope = DVector::from_fn(parameters, |i, _| 1.0 + i as f64);
            // As if the baseline were off by half of σ |slope|, up or down.
            for error in [0.0, 0.5] {
                let formula = perturbation.signal_to_noise_with_error(parameters, error);
                if error == 0.0 {
                    let gap = 1.0 / formula - 1.0 / by_hand;
                    assert!(gap.abs() < 1e-12);
                    assert!(
                        (1.0 / perturbation.signal_to_noise(parameters) - 1.0 / by_hand).abs()
                            < 1e-12
                    );
                }
                let search = WeightPerturbation {
                    perturbation,
                    sigma: 0.3,
                    rate: 0.1,
                    baseline: Baseline::Zero,
                };
                let here = DVector::from_element(parameters, 0.7);
                let truth = slope.dot(&here);
                let wanted = &slope * -search.rate;
                let count = 400_000 / parameters;
                let (mut mean, mut noise) = (DVector::zeros(parameters), 0.0);
                for i in 0..count {
                    let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                    let baseline = truth + sign * error * search.sigma * slope.norm();
                    let (update, _) =
                        search.update(&here, baseline, &mut |x| slope.dot(x), &mut rng);
                    noise += (&update - &wanted).norm_squared();
                    mean += update;
                }
                mean /= count as f64;
                assert!(
                    (&mean - &wanted).norm() < 0.03 * wanted.norm(),
                    "{mean} {wanted}"
                );
                // Compared as noise to signal, since the other can be infinite.
                let measured = noise / count as f64 / wanted.norm_squared();
                let gap = (measured - 1.0 / formula).abs() / (1.0 / formula).max(1e-3);
                worst = worst.max(gap);
                assert!(
                    gap < 0.03,
                    "{perturbation:?} {parameters}: {measured} {formula}"
                );
            }
        }
    }
    println!("largest gap {worst}");
}

/// Trials alone find the best gain. The slope at the start is about 8, so an update is less than a change:
/// `0.005 * 8 < 0.05`. With four times the rate, an estimated baseline lags behind, and about half of all runs
/// jump out of the gains that work.
#[test]
fn trials_find_the_riccati_gain() {
    let search = LqrSearch {
        time: Time::Continuous,
        a: Matrix2::new(0.0, 1.0, 0.0, 0.0),
        b: Vector2::new(0.0, 1.0),
        q: Matrix2::identity(),
        r: Matrix1::identity(),
        starts: Matrix2::identity(),
    };
    let best = DVector::from_vec(vec![1.0, 3f64.sqrt()]);
    let start = DVector::from_vec(vec![3.0, 1.0]);
    let cost = |gain: &DVector<f64>| {
        let gain = RowVector2::new(gain[0], gain[1]);
        // As on a real machine: it does not get worse forever, somebody stops it.
        search.evaluate(&gain).map_or(20.0, |found| found.cost)
    };
    for perturbation in [
        Perturbation::Gaussian,
        Perturbation::Uniform,
        Perturbation::Signs,
    ] {
        for baseline in [Baseline::Evaluated, Baseline::Estimated { weight: 0.3 }] {
            let search = WeightPerturbation {
                perturbation,
                sigma: 0.05,
                rate: 0.005,
                baseline,
            };
            for seed in 0..3 {
                let mut rng = StdRng::seed_from_u64(seed);
                let done = search.run(start.clone(), 6000, cost, &mut rng);
                assert_eq!(done.costs.len(), 6000);
                assert_eq!(done.parameters.len(), 6001);
                let gap = (done.parameters.last().unwrap() - &best).norm();
                println!("{perturbation:?} {baseline:?}: {gap:e}");
                assert!(gap < 0.05, "{perturbation:?} {baseline:?}: {gap}");
            }
        }
    }
}

/// Without a baseline, the same trials get much less far. The notes call this one naive.
#[test]
fn a_baseline_makes_the_difference() {
    let cost = |x: &DVector<f64>| 5.0 + x.norm_squared();
    let start = DVector::from_element(5, 1.0);
    let end = |baseline| {
        let search = WeightPerturbation {
            perturbation: Perturbation::Gaussian,
            sigma: 0.1,
            rate: 3e-4,
            baseline,
        };
        let runs = 20;
        (0..runs)
            .map(|seed| {
                let rng = &mut StdRng::seed_from_u64(seed);
                let done = search.run(start.clone(), 3000, cost, rng);
                done.parameters.last().unwrap().norm()
            })
            .sum::<f64>()
            / runs as f64
    };
    let zero = end(Baseline::Zero);
    let estimated = end(Baseline::Estimated { weight: 0.1 });
    let evaluated = end(Baseline::Evaluated);
    println!("zero {zero}, estimated {estimated}, evaluated {evaluated}");
    // One trial for each update beats two, and both beat none.
    assert!(estimated < 0.5 * evaluated && evaluated < 0.8 * zero);
    // On average, the distance shrinks by (1 - 2 rate) with each update.
    let expected = 5f64.sqrt() * (1.0 - 2.0 * 3e-4_f64).powi(1500);
    assert!((evaluated / expected - 1.0).abs() < 0.05, "{expected}");
}
