//! Semidefinite programs, sums of squares and regions of attraction against Drake, SciPy and exact answers.

mod common;

use common::Reference;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::nalgebra::{SMatrix, SVector, Vector1, Vector2, matrix, vector};
use skeg_lab_optimal::{
    System,
    region::{
        Dynamics, Region, barrier, common_feedback, common_lyapunov, design, fastest_growth,
        global, grow, largest_level, largest_level_by_search, lyapunov_matrix, sampled_level,
        taylor, volume,
    },
    sdp::{Sdp, Sum, Unknown},
    sos::{Affine, Monomial, Polynomial, Program, monomials},
    systems::{CartPole, Pendulum, VanDerPol},
};

fn drake() -> Reference {
    Reference::new(include_str!("reference/lyapunov.txt"))
}

fn assert_close(ours: f64, theirs: f64, relative: f64, what: &str) {
    let gap = (ours - theirs).abs() / theirs.abs().max(1e-3);
    assert!(
        gap < relative,
        "{what}: {ours} instead of {theirs}, off by {gap:.1e}"
    );
}

/// `u = −K x` as polynomials.
fn linear_policy<const N: usize>(gain: &SMatrix<f64, 1, N>) -> Vec<Polynomial> {
    let x = Polynomial::variables::<N>();
    let sum = x.iter().zip(gain.iter());
    vec![sum.fold(Polynomial::zero(N), |sum, (x, k)| sum - x * *k)]
}

#[test]
fn random_semidefinite_programs() {
    let drake = drake();
    for k in 0..3 {
        let name = |what: &str| format!("sdp{k}.{what}");
        let sizes = drake.values(&name("sizes"));
        let [first, second, free, rows] = [0, 1, 2, 3].map(|i| sizes[i] as usize);
        let mut sdp = Sdp::new();
        let blocks = [(sdp.block(first), first), (sdp.block(second), second)];
        let free: Vec<_> = (0..free).map(|_| sdp.free()).collect();
        // Upper triangles, row by row. An entry off the diagonal counts twice in ⟨A, X⟩.
        let sum_of = |values: &mut dyn Iterator<Item = f64>, extra: &[f64]| -> Sum {
            let mut sum = Sum::new();
            for (block, n) in blocks {
                for i in 0..n {
                    for j in i..n {
                        let times = if i == j { 1.0 } else { 2.0 };
                        sum.push((Unknown::Entry(block, i, j), times * values.next().unwrap()));
                    }
                }
            }
            sum.extend(free.iter().copied().zip(extra.iter().copied()));
            sum
        };
        let count = free.len();
        let none: &[f64] = &[];
        let (extra, extra_cost) = if count > 0 {
            (
                drake.values(&name("free")),
                drake.values(&name("free_cost")),
            )
        } else {
            (none, none)
        };
        let mut a = drake.values(&name("a")).iter().copied();
        for row in 0..rows {
            let sum = sum_of(&mut a, &extra[row * count..(row + 1) * count]);
            sdp.equal(sum, drake.values(&name("right"))[row]);
        }
        assert_eq!(a.next(), None);
        sdp.minimize(sum_of(
            &mut drake.values(&name("c")).iter().copied(),
            extra_cost,
        ));
        let best = sdp.solve().unwrap();
        // Both solvers stop at a relative gap of 1e-9 or less.
        assert_close(best.cost, drake.value(&name("cost")), 1e-7, &name("cost"));
        assert!(best.smallest > 0.0 && best.smallest_slack > 0.0 && best.error() < 1e-8);
        let mut x = drake.values(&name("x")).iter();
        for i in 0..first {
            for j in i..first {
                // The matrices are only as good as the root of the gap.
                let gap = best.blocks[0][(i, j)] - x.next().unwrap();
                assert!(gap.abs() < 1e-3, "{k}: {gap}");
            }
        }
    }
}

#[test]
fn lowest_values_of_polynomials() {
    let drake = drake();
    for (k, n) in [2_usize, 3, 2].into_iter().enumerate() {
        let powers = drake.values(&format!("lowest{k}.powers"));
        let coefficients = drake.values(&format!("lowest{k}.coefficients"));
        let terms = powers.chunks(n).zip(coefficients).map(|(powers, &c)| {
            let powers: Vec<u8> = powers.iter().map(|&p| p as u8).collect();
            (Monomial::new(&powers), c)
        });
        let p = Polynomial::from_terms(n, terms);
        let mut program = Program::new(n);
        let c = program.number();
        program.require_squares(&(&c * -1.0 + &p));
        program.maximize(&c);
        let best = program.solve().unwrap().number(&c);
        assert_close(
            best,
            drake.value(&format!("lowest{k}.value")),
            1e-6,
            "lowest value",
        );
        // One step below it, there is a proof, and the squares multiply out.
        let mut program = Program::new(n);
        let above = p.clone() - (best - 1e-3);
        program.require_squares(&above.clone().into());
        let solution = program.solve_inside().unwrap();
        assert!(solution.is_proof());
        let squares = solution.certificates()[0].squares();
        let sum = squares
            .iter()
            .fold(Polynomial::zero(n), |s, q| s + q.power(2));
        assert!((sum - above).size() < 1e-12);
    }
}

fn van_der_pol() -> Dynamics {
    let [x, y] = Polynomial::variables();
    let f = taylor(
        &VanDerPol {
            reversed: true,
            ..VanDerPol::default()
        },
        &Vector2::zeros(),
        &Vector1::zeros(),
        3,
    );
    let system = Dynamics::closed::<2>(&f, &[Polynomial::zero(2)]);
    let exact = [-y.clone(), &x + (&x * &x - 1.0) * &y];
    for (ours, exact) in system.pieces[0].rates.iter().zip(&exact) {
        assert!((ours - exact).size() < 1e-9);
    }
    Dynamics::smooth(exact.to_vec())
}

/// Whether the edge of the region stays strictly inside the limit cycle.
fn is_inside_the_cycle(region: &Region<2>, drake: &Reference) -> bool {
    let cycle = drake.values("vdp.cycle");
    let points = cycle.chunks(2).map(|p| Vector2::new(p[0], p[1]));
    points.into_iter().all(|p| !region.contains(&(p * 0.9999)))
}

#[test]
fn the_reversed_van_der_pol_oscillator() {
    let drake = drake();
    let system = van_der_pol();
    for k in 0..3 {
        let p: SMatrix<f64, 2, 2> = drake.matrix(&format!("vdp{k}.p"));
        let q = [
            matrix![1.0, 0.0; 0.0, 1.0],
            matrix![1.0, 0.0; 0.0, 3.0],
            matrix![2.0, 0.5; 0.5, 1.0],
        ][k];
        let a = matrix![0.0, -1.0; 1.0, -1.0];
        assert!((lyapunov_matrix(&a, &q).unwrap() - p).amax() < 1e-9);
        let v = Polynomial::quadratic(&p);
        let region = largest_level::<2>(&v, &system, 2).unwrap();
        let exact = drake.value(&format!("vdp{k}.exact"));
        // The exact one comes from a search over angles, Drake's from the same kind of program as ours.
        assert_close(region.highest, exact, 1e-6, "highest level");
        assert_close(
            region.highest,
            drake.value(&format!("vdp{k}.drake")),
            1e-6,
            "Drake",
        );
        assert!(region.level < exact && region.level > 0.9998 * exact);
        assert!(
            region
                .certificates
                .iter()
                .all(skeg_lab_optimal::sos::Certificate::is_proof)
        );
        assert!(is_inside_the_cycle(&region, &drake));
        // The other formulation stops its bisection at 4 digits.
        let other = largest_level_by_search::<2>(&v, &system, 2).unwrap();
        assert!(
            other.level < exact && other.level > 0.999 * exact,
            "{}",
            other.level
        );
        let mut rng = StdRng::seed_from_u64(k as u64);
        let sampled = sampled_level(|x| system.rates(x), &p, 100.0, 300, &mut rng);
        assert!(
            sampled >= exact * (1.0 - 1e-9) && sampled < 1.001 * exact,
            "{sampled}"
        );
    }
}

#[test]
fn alternations_come_close_to_the_limit_cycle() {
    let drake = drake();
    let system = van_der_pol();
    let v = Polynomial::quadratic(&drake.matrix::<2, 2>("vdp0.p"));
    let quadratic = grow::<2>(&v, &system, 2, 2, 6).unwrap();
    let quartic = grow::<2>(&v, &system, 4, 4, 10).unwrap();
    let area = |r: &Region<2>| {
        // ½ ∫ r² dφ
        let count = 720;
        let step = std::f64::consts::TAU / f64::from(count);
        let edge = |k: i32| {
            r.edge(&vector![
                (f64::from(k) * step).cos(),
                (f64::from(k) * step).sin()
            ])
        };
        (0..count)
            .map(|k| 0.5 * edge(k).powi(2) * step)
            .sum::<f64>()
    };
    let cycle = drake.values("vdp.cycle");
    let count = cycle.len() / 2;
    let corner = |k: usize| (cycle[2 * (k % count)], cycle[2 * (k % count) + 1]);
    let whole: f64 = (0..count)
        .map(|k| {
            let ((a, b), (c, d)) = (corner(k), corner(k + 1));
            0.5 * (a * d - b * c)
        })
        .sum::<f64>()
        .abs();
    let (p, level) = quadratic[0].ellipsoid().unwrap();
    assert_close(
        area(&quadratic[0]),
        volume(&p, level),
        1e-6,
        "area of an ellipse",
    );
    let shares = [
        &quadratic[0],
        quadratic.last().unwrap(),
        quartic.last().unwrap(),
    ]
    .map(|r| area(r) / whole);
    println!("shares of the true region: {shares:.3?}");
    // A local search, against the best of all ellipses by brute force.
    let best = drake.value("vdp.largest_ellipse") / whole;
    println!("the best ellipse has {best:.4}");
    assert!(shares[1] > shares[0] && shares[1] > 0.98 * best && shares[1] < best * (1.0 + 1e-4));
    assert!(shares[2] > 0.8 && shares[2] < 1.0);
    for region in quadratic.iter().chain(&quartic) {
        assert!(is_inside_the_cycle(region, &drake));
    }
    // Motions from just inside the edge end at 0.
    let model = VanDerPol {
        reversed: true,
        ..VanDerPol::default()
    };
    for k in 0..24 {
        let angle = f64::from(k) * std::f64::consts::TAU / 24.0;
        let d = vector![angle.cos(), angle.sin()];
        let last = quartic.last().unwrap();
        let start = d * (0.999 * last.edge(&d));
        let end = model.simulate(&start, 0.01, 6000, |_, _| Vector1::zeros())[6000];
        assert!(end.norm() < 1e-3, "{start} ends at {end}");
    }
}

#[test]
fn a_pendulum_held_upright_by_lqr() {
    let drake = drake();
    let gain: SMatrix<f64, 1, 2> = drake.matrix("pendulum.k");
    let s: SMatrix<f64, 2, 2> = drake.matrix("pendulum.s");
    let v = Polynomial::quadratic(&s);
    let policy = linear_policy(&gain);
    let upright = vector![std::f64::consts::PI, 0.0];
    for degree in [3, 5] {
        let f = taylor(&Pendulum::default(), &upright, &Vector1::zeros(), degree);
        let system = Dynamics::closed::<2>(&f, &policy);
        let region = largest_level::<2>(&v, &system, degree - 1).unwrap();
        let name = format!("pendulum.expanded{degree}");
        assert_close(region.highest, drake.value(&name), 1e-6, &name);
        assert_close(
            region.highest,
            drake.value(&format!("{name}_drake")),
            1e-6,
            &name,
        );
    }
    // With 40 % of the torque that holds the weight. The rates have corners, so only the search by SciPy is exact.
    let limit = vector![drake.value("pendulum.limit")];
    let f = taylor(&Pendulum::default(), &upright, &Vector1::zeros(), 3);
    let clipped = Dynamics::saturated::<2, 1>(&f, &policy, &-limit, &limit);
    let exact = drake.value("pendulum.linear_clipped");
    let region = largest_level::<2>(&v, &clipped, 2).unwrap();
    assert_close(region.highest, exact, 1e-5, "clipped");
    let other = largest_level_by_search::<2>(&v, &clipped, 2).unwrap();
    assert!(
        other.level < exact && other.level > 0.999 * exact,
        "{}",
        other.level
    );
}

/// The pendulum around upright in `s = sin q`, `c = 1 − cos q`, `w = q̇` and the torque `u`, without any error.
fn exact_pendulum(sign: f64) -> (Vec<Polynomial>, Vec<Polynomial>) {
    let p = Pendulum::default();
    let inertia = p.mass * p.length * p.length;
    let weight = p.mass * p.gravity * p.length;
    let [s, c, w, u] = Polynomial::variables();
    let turning = (u - &w * p.damping + &s * (sign * weight)) * (1.0 / inertia);
    let rates = vec![&w - &c * &w, &s * &w, turning];
    let [s, c, _] = Polynomial::variables();
    (rates, vec![&s * &s + &c * &c - &c * 2.0])
}

#[test]
fn the_exact_pendulum_with_a_weak_motor() {
    let drake = drake();
    let (rates, equal) = exact_pendulum(1.0);
    let k = drake.values("pendulum.k");
    let s: SMatrix<f64, 2, 2> = drake.matrix("pendulum.s");
    let limit = drake.value("pendulum.limit");
    // 2 (1 − cos q) S₁₁ + 2 S₁₂ sin q · w + S₂₂ w², which is xᵀ S x near 0.
    let p = matrix![
        s[(0, 0)], 0.0, s[(0, 1)];
        0.0, s[(0, 0)], 0.0;
        s[(0, 1)], 0.0, s[(1, 1)]
    ];
    let policy = linear_policy(&matrix![k[0], 0.0, k[1]]);
    let limits = (&vector![-limit], &vector![limit]);
    let system = Dynamics::saturated::<3, 1>(&rates, &policy, limits.0, limits.1).on(equal.clone());
    let v = Polynomial::quadratic(&p);
    let region = largest_level::<3>(&v, &system, 2).unwrap();

    let model = Pendulum::default();
    let lift = |x: &Vector2<f64>| {
        let q = x[0] - std::f64::consts::PI;
        vector![q.sin(), 1.0 - q.cos(), x[1]]
    };
    let clip = |x: &Vector2<f64>, policy: &[Polynomial]| {
        Vector1::new(policy[0].at(lift(x).as_slice()).clamp(-limit, limit))
    };
    // The lowest V where V̇ = 0 on a fine grid over the true states.
    let mut lowest = f64::INFINITY;
    for i in -400..=400 {
        for j in -400..=400 {
            let x = vector![
                std::f64::consts::PI + f64::from(i) * 0.005,
                f64::from(j) * 0.02
            ];
            let z = lift(&x);
            let rates = model.f(&x, &clip(&x, &policy));
            let q = x[0] - std::f64::consts::PI;
            let change = vector![q.cos() * rates[0], q.sin() * rates[0], rates[1]];
            if (i, j) != (0, 0) && (p * z).dot(&change) >= 0.0 {
                lowest = lowest.min((p * z).dot(&z));
            }
        }
    }
    println!(
        "exact pendulum: {} proven, {lowest} on the grid",
        region.level
    );
    assert!(region.level < lowest && region.level > 0.98 * lowest);

    // A better controller within the same limits, and motions with it.
    let designs = design::<3, 1>(&rates, &equal, &policy, &v, limits, 3, 2, 3).unwrap();
    let levels: Vec<_> = designs.iter().map(|d| d.region.level).collect();
    let size = |r: &Region<3>| r.ellipsoid().map(|(p, level)| volume(&p, level)).unwrap();
    let sizes: Vec<_> = designs.iter().map(|d| size(&d.region)).collect();
    println!("LQR {:.3}, designs {sizes:.3?}", size(&region));
    assert!(levels[0] >= 0.999 * region.level && sizes[1] > 2.0 * sizes[0]);
    let mut rng = StdRng::seed_from_u64(5);
    for (region, policy) in [
        (&region, &policy),
        (
            &designs.last().unwrap().region,
            &designs.last().unwrap().policy,
        ),
    ] {
        let mut tried = 0;
        while tried < 30 {
            let x: Vector2<f64> = vector![
                rng.random_range(0.0..std::f64::consts::TAU),
                rng.random_range(-8.0..8.0)
            ];
            let value = region.v.at(lift(&x).as_slice()) / region.level;
            if !(0.6..1.0).contains(&value) {
                continue;
            }
            tried += 1;
            let end = model.simulate(&x, 0.002, 10_000, |_, x| clip(x, policy))[10_000];
            assert!(lift(&end).norm() < 1e-2, "{x} ends at {end}");
        }
    }
}

#[test]
fn a_cart_pole_with_four_states() {
    let drake = drake();
    let upright = vector![0.0, std::f64::consts::PI, 0.0, 0.0];
    let f = taylor(&CartPole::default(), &upright, &Vector1::zeros(), 3);
    let gain: SMatrix<f64, 1, 4> = drake.matrix("cart_pole.k");
    let s: SMatrix<f64, 4, 4> = drake.matrix("cart_pole.s");
    // Without the terms above degree 3, which the feedback brings back.
    let cut = |p: &Polynomial| {
        let low = p.terms().filter(|(m, _)| m.degree() <= 3);
        Polynomial::from_terms(4, low.map(|(m, c)| (m.clone(), c)))
    };
    let mut system = Dynamics::closed::<4>(&f, &linear_policy(&gain));
    system.pieces[0].rates = system.pieces[0].rates.iter().map(cut).collect();
    let v = Polynomial::quadratic(&s);
    let region = largest_level::<4>(&v, &system, 2).unwrap();
    // The same convex program, so the same optimum, but with coefficients that differ by 1e-9.
    assert_close(
        region.highest,
        drake.value("cart_pole.level"),
        1e-4,
        "cart-pole",
    );
    let mut rng = StdRng::seed_from_u64(1);
    let sampled = sampled_level(|x| system.rates(x), &s, 1e4, 1500, &mut rng);
    println!("cart-pole: {} proven, {sampled} sampled", region.level);
    assert!(region.level < sampled);
}

#[test]
fn one_function_for_a_family_of_systems() {
    let drake = drake();
    let a = drake.values("common.a");
    let family: Vec<SMatrix<f64, 2, 2>> = a.chunks(4).map(SMatrix::from_row_slice).collect();
    let p = common_lyapunov(&family).unwrap();
    let reference: SMatrix<f64, 2, 2> = drake.matrix("common.p");
    // The trace is as good as the gap, the entries as its root.
    assert_close(p.trace(), reference.trace(), 1e-6, "trace");
    assert!((p - reference).amax() < 1e-3, "{p}{reference}");

    let a = matrix![0.0, 1.0; 9.81, 0.0];
    let motors = [(a, vector![0.0, 1.0]), (a, vector![0.0, 0.5])];
    let (gain, p) = common_feedback(&motors).unwrap();
    let q = p.try_inverse().unwrap();
    let cost = q.trace() + (gain * q * gain.transpose())[0];
    assert_close(cost, drake.value("feedback.cost"), 1e-6, "cost of the gain");
    let reference: SMatrix<f64, 1, 2> = drake.matrix("feedback.k");
    assert!((gain - reference).amax() < 1e-2, "{gain}{reference}");
}

#[test]
fn the_damped_pendulum_ends_at_rest_from_everywhere() {
    let drake = drake();
    // The program of the notes, in their variables s, c = cos θ, w.
    let model = Pendulum::default();
    let inertia = model.mass * model.length * model.length;
    let weight = model.mass * model.gravity * model.length;
    let [s, c, w] = Polynomial::variables();
    let f = [
        &c * &w,
        -(&s * &w),
        (&w * -model.damping - &s * weight) * (1.0 / inertia),
    ];
    let away = &s * &s + (c.clone() - 1.0).power(2) + &w * &w;
    let mut program = Program::new(3);
    let v = program.polynomial(&monomials(3, 0..=2));
    let free = program.polynomial(&monomials(3, 0..=2));
    let epsilon = program.number();
    program.require_squares(&(v.clone() - &(&away * 1e-4)));
    let circle = &s * &s + &c * &c - 1.0;
    program.require_squares(
        &(v.along(&f) * -1.0 - &free * &circle - &epsilon * &(&away * &(&s * &s))),
    );
    program.require_zero(&v.at(&[0.0, 1.0, 0.0]));
    let mgl = Affine::from(Polynomial::constant(3, weight));
    program.require_zero(&(v.at(&[1.0, 0.0, 0.0]) - mgl));
    program.maximize(&epsilon);
    let best = program.solve().unwrap().number(&epsilon);
    // There is no strict interior, because V̇ is 0 at the top, too. Clarabel and CSDP differ by up to 1e-3 as well.
    assert_close(best, drake.value("global_pendulum.epsilon"), 1e-2, "rate");

    // With the monomials that are 0 at both rests, there is a proof.
    let (rates, equal) = exact_pendulum(-1.0);
    let rates = Dynamics::closed::<3>(&rates, &[Polynomial::zero(3)])
        .pieces
        .remove(0)
        .rates;
    let top = vector![0.0, 2.0, 0.0];
    let found = global::<3>(&rates, &equal, 2, &[top]).unwrap();
    assert!(
        found
            .certificates
            .iter()
            .all(skeg_lab_optimal::sos::Certificate::is_proof)
    );
    let lift = |x: &Vector2<f64>| [x[0].sin(), 1.0 - x[0].cos(), x[1]];
    let mut rng = StdRng::seed_from_u64(0);
    for _ in 0..20 {
        let x = vector![rng.random_range(-3.0..3.0), rng.random_range(-15.0..15.0)];
        let states = model.simulate(&x, 0.005, 4000, |_, _| Vector1::zeros());
        let values: Vec<f64> = states.iter().map(|x| found.v.at(&lift(x))).collect();
        assert!(values.windows(2).all(|v| v[1] < v[0]), "V rises after {x}");
        assert!(values[4000] < 1e-2 * values[0]);
    }
    // And no claim of that kind for a pendulum that something drives.
    let driven: Vec<_> = exact_pendulum(-1.0).0;
    let push = [Polynomial::variables::<3>()[2].clone() * 0.3];
    let driven = Dynamics::closed::<3>(&driven, &push).pieces.remove(0).rates;
    assert!(global::<3>(&driven, &equal, 2, &[top]).is_err());
}

#[test]
fn a_set_around_the_region_of_attraction() {
    let drake = drake();
    let [x] = Polynomial::variables();
    let cubic = [x.power(3) - &x];
    let even = [0, 2, 4].map(|p| Monomial::new(&[p]));
    let solve = |slack: f64| {
        let mut program = Program::new(1);
        let b = program.polynomial(&even);
        program.require_squares(&(b.along(&cubic) * -1.0 + &(&x * &x * slack)));
        program.require_zero(&(b.at(&[0.0]) - &Polynomial::constant(1, 0.1)));
        // Even squares: 1 and x² do not mix with x.
        let w = program.squares(&[Monomial::new(&[0]), Monomial::new(&[2])])
            + program.squares(&[Monomial::new(&[1])]);
        program.require_squares(&(w.clone() - &b - &Polynomial::constant(1, 1.0)));
        let integral = w.map(|p| {
            let term = |(m, c): (&Monomial, f64)| {
                let n = i32::from(m.powers()[0]) + 1;
                c * (2.0_f64.powi(n) - (-2.0_f64).powi(n)) / f64::from(n)
            };
            Polynomial::constant(1, p.terms().map(term).sum())
        });
        program.minimize(&integral);
        let solution = program.solve().unwrap();
        (solution.number(&integral), solution.value(&b))
    };
    let (cost, b) = solve(0.1);
    assert_close(
        cost,
        drake.value("outer.notes"),
        1e-5,
        "integral of the notes",
    );
    let edge = drake.value("outer.notes_edge");
    assert!(b.at(&[edge - 1e-3]) > 0.0 && b.at(&[edge + 1e-3]) < 0.0);
    assert_close(
        solve(0.0).0,
        drake.value("outer.exact"),
        1e-5,
        "integral without slack",
    );
}

#[test]
fn rates_that_are_only_known_from_an_equation() {
    // (1 + x²) z + x − x³ = 0 for z = ẋ: attracted from −1 to 1. V = x², with z as a second variable.
    let [x, z] = Polynomial::variables();
    let g = (&x * &x + 1.0) * &z + &x - x.power(3);
    let v = &x * &x;
    let mut program = Program::new(2);
    let level = program.number();
    let lambda = program.polynomial(&monomials(2, 0..=2));
    let mu = program.polynomial(&monomials(2, 0..=3));
    let p = (Affine::from(v.clone()) - &level) * &v - &(lambda * &(&x * &z * 2.0)) - &(mu * &g);
    program.require_squares(&p);
    program.maximize(&level);
    let best = program.solve().unwrap().number(&level);
    assert!((best - 1.0).abs() < 1e-4, "{best}");
}

#[test]
fn a_fence_between_two_sets() {
    // The example of Prajna and Jadbabaie.
    let [x, y] = Polynomial::variables();
    let rates = [y.clone(), &x * -1.0 + x.power(3) * (1.0 / 3.0) - &y];
    let around = |a: f64, b: f64, radius: f64| {
        (x.clone() - a).power(2) + (y.clone() - b).power(2) - radius * radius
    };
    let start = around(1.5, 0.0, 0.5);
    let forbidden = around(-1.0, -1.0, 0.4);
    let found = barrier(&rates, &start, &forbidden, 4, 0.2).unwrap();
    for k in 0..60 {
        let angle = f64::from(k) * std::f64::consts::TAU / 60.0;
        let d = vector![angle.cos(), angle.sin()];
        let mut at: SVector<f64, 2> = vector![1.5, 0.0] + d * 0.5;
        assert!(found.b.at((vector![-1.0, -1.0] + d * 0.4).as_slice()) > 0.0);
        for _ in 0..2000 {
            assert!(found.b.at(at.as_slice()) < 0.0 && forbidden.at(at.as_slice()) > 0.0);
            at = skeg::sim::rk4(
                |x| rates.each_ref().map(|r| r.at(x.as_slice())).into(),
                &at,
                0.005,
            );
            if at.norm() > 10.0 {
                break;
            }
        }
    }
}

#[test]
fn growth_limits_how_soon_a_level_is_reached() {
    // The usual oscillator, which leaves 0.
    let [x, y] = Polynomial::variables();
    let system = Dynamics::smooth(vec![y.clone(), &y - &(&x * &x) * &y - &x]);
    let v = &x * &x + &y * &y;
    let (low, high) = (0.25, 1.0);
    let (most, _) = fastest_growth(&v, &system, low, high, 2).unwrap();
    // V̇ = 2y² (1 − x²) ≤ 2 on x² + y² ≤ 1.
    assert_close(most, 2.0, 1e-3, "growth");
    assert!(most >= 2.0);
    let model = VanDerPol::default();
    for k in 0..12 {
        let angle = f64::from(k) * 0.5;
        let start = vector![angle.cos(), angle.sin()] * low.sqrt();
        let states = model.simulate(&start, 1e-3, 5000, |_, _| Vector1::zeros());
        let reached = states.iter().position(|x| x.norm_squared() >= high);
        let seconds = reached.map_or(5.0, |k| k as f64 * 1e-3);
        assert!(seconds >= (high - low) / most, "{seconds}");
    }
}
