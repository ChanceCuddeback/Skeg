//! Linear quadratic regulators against Drake, SciPy and solutions on paper.

mod common;

use core::f64::consts::PI;

use common::Reference;
use nalgebra::{
    Matrix1, Matrix2, RowVector2, SMatrix, SVector, Vector1, Vector2, Vector3, Vector4, Vector6,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg_lab_optimal::{
    System, Trajectory,
    lqr::{
        LqrError, cost_of_gain, dlqr, dlqr_cost_of_gain, dlqr_discounted, dlqr_on_manifold,
        dlqr_with_cross, feedback_gains, least_squares, lqr, lqr_implicit, lqr_on_manifold,
        lqr_slope, lqr_with_cross, reachable, sample, stabilize, tangent,
    },
    nalgebra,
    quadrotor::Quadrotor,
    systems::{Acrobot, CartPole, DoubleIntegrator, Pendulum, PlanarQuadrotor},
    tracking::{
        Arrival, Quadratic, Stage, TimeVaryingFeedback, Tracking, finite_horizon, riccati_backward,
        riccati_steps,
    },
};

fn reference() -> Reference {
    Reference::new(include_str!("reference/lqr.txt"))
}

/// Compares relative to the largest element.
#[track_caller]
fn close<const R: usize, const C: usize>(
    found: &SMatrix<f64, R, C>,
    expected: &SMatrix<f64, R, C>,
    tolerance: f64,
) {
    let gap = (found - expected).amax() / expected.amax().max(1e-300);
    assert!(
        gap <= tolerance,
        "off by {gap:.1e}, more than {tolerance:.0e}"
    );
}

fn integrator() -> (Matrix2<f64>, Vector2<f64>) {
    DoubleIntegrator.jacobians(&Vector2::zeros(), &Vector1::zeros())
}

#[test]
fn a_brick_on_ice_is_solved_on_paper() {
    // With Q = diag(p, v) and R = r: K = (√(p/r), √((v + 2√(pr))/r)), and S follows from K = BᵀS/r and AᵀS + ….
    let (a, b) = integrator();
    for (p, v, r) in [
        (1.0_f64, 1.0_f64, 1.0_f64),
        (4.0, 0.0, 0.01),
        (1e-3, 2.0, 30.0),
    ] {
        let (gain, cost) = lqr(
            &a,
            &b,
            &Matrix2::from_diagonal(&Vector2::new(p, v)),
            &Matrix1::new(r),
        )
        .unwrap();
        let corner = (p * r).sqrt();
        let last = (r * (v + 2.0 * corner)).sqrt();
        close(&gain, &(RowVector2::new(corner, last) / r), 1e-12);
        close(
            &cost,
            &Matrix2::new(corner * last / r, corner, corner, last),
            1e-12,
        );
    }
}

fn balances<const N: usize, const M: usize>(
    name: &str,
    system: &impl System<N, M>,
    state: SVector<f64, N>,
    input: SVector<f64, M>,
    q: SVector<f64, N>,
    r: SMatrix<f64, M, M>,
    tolerance: f64,
) {
    let drake = reference();
    let q = SMatrix::from_diagonal(&q);
    let hold = stabilize(system, &state, &input, &q, &r).unwrap();
    close(&hold.gain, &drake.matrix(&format!("{name}.K")), tolerance);
    close(&hold.cost, &drake.matrix(&format!("{name}.S")), tolerance);
}

#[test]
fn the_quadrotor_moves_like_that_of_drake() {
    let drake = reference();
    let quadrotor = Quadrotor::default();
    let [ix, iy, iz] = quadrotor.inertia;
    let Quadrotor {
        mass,
        arm,
        drag,
        gravity,
        ..
    } = quadrotor;
    assert_eq!(
        [mass, arm, ix, iy, iz, 1.0, drag, gravity].as_slice(),
        drake.values("quadrotor.parameters")
    );
    for i in 0..6 {
        let (x, u) = (
            drake.vector(&format!("quadrotor{i}.x")),
            drake.vector(&format!("quadrotor{i}.u")),
        );
        close(
            &quadrotor.f(&x, &u),
            &drake.vector(&format!("quadrotor{i}.rates")),
            1e-12,
        );
        let (a, b) = quadrotor.jacobians(&x, &u);
        let (a2, b2) = skeg::sim::linearize(|x, u| quadrotor.f(x, u), &x, &u);
        close(&a, &a2, 1e-6);
        close(&b, &b2, 1e-6);
    }
}

#[test]
fn balancing_gains_are_those_of_drake() {
    let q4 = Vector4::new(10.0, 10.0, 1.0, 1.0);
    let one = Matrix1::new(1.0);
    balances(
        "acrobot",
        &Acrobot::default(),
        Vector4::new(PI, 0.0, 0.0, 0.0),
        Vector1::zeros(),
        q4,
        one,
        1e-9,
    );
    balances(
        "cart_pole",
        &CartPole::default(),
        Vector4::new(0.0, PI, 0.0, 0.0),
        Vector1::zeros(),
        q4,
        one,
        1e-9,
    );
    let planar = PlanarQuadrotor::default();
    balances(
        "planar_quadrotor",
        &planar,
        Vector6::zeros(),
        planar.hover(),
        Vector6::new(10.0, 10.0, 10.0, 1.0, 1.0, planar.arm / (2.0 * PI)),
        Matrix2::new(0.1, 0.05, 0.05, 0.1),
        1e-9,
    );
    let quadrotor = Quadrotor::default();
    let costs = SVector::from_fn(|i, _| if i < 6 { 10.0 } else { 1.0 });
    let r = SMatrix::identity();
    let state = SVector::zeros();
    balances(
        "quadrotor",
        &quadrotor,
        state,
        quadrotor.hover(),
        costs,
        r,
        1e-9,
    );
    // Drake's own controller for this model. The place does not change the gain.
    let q = SMatrix::from_diagonal(&costs);
    let hold = quadrotor
        .hover_at(&Vector3::new(1.0, -2.0, 3.0), &q, &r)
        .unwrap();
    close(
        &-hold.gain,
        &reference().matrix("quadrotor.stabilizing"),
        1e-9,
    );
    assert_eq!(hold.command(&hold.state), quadrotor.hover());
}

/// The systems that were drawn at random, `C` being the number of constraints.
fn random_systems<const N: usize, const M: usize, const C: usize>(name: &str) {
    let drake = reference();
    let at = |what: &str| format!("{name}.{what}");
    let a: SMatrix<f64, N, N> = drake.matrix(&at("A"));
    let b: SMatrix<f64, N, M> = drake.matrix(&at("B"));
    let e: SMatrix<f64, N, N> = drake.matrix(&at("E"));
    let q: SMatrix<f64, N, N> = drake.matrix(&at("Q"));
    let r: SMatrix<f64, M, M> = drake.matrix(&at("R"));
    let n: SMatrix<f64, N, M> = drake.matrix(&at("N"));
    let f: SMatrix<f64, C, N> = drake.matrix(&at("F"));
    for (what, solution) in [
        ("plain", lqr(&a, &b, &q, &r)),
        ("cross", lqr_with_cross(&a, &b, &q, &r, &n)),
        ("manifold", lqr_on_manifold(&a, &b, &q, &r, &f)),
        ("implicit", lqr_implicit(&e, &a, &b, &q, &r)),
        ("discrete", dlqr(&a, &b, &q, &r)),
        ("discrete_cross", dlqr_with_cross(&a, &b, &q, &r, &n)),
        ("discrete_manifold", dlqr_on_manifold(&a, &b, &q, &r, &f)),
        ("discounted", dlqr_discounted(&a, &b, &q, &r, 0.7)),
    ] {
        let (gain, cost) = solution.unwrap_or_else(|error| panic!("{what}: {error}"));
        close(&gain, &drake.matrix(&at(&format!("{what}.K"))), 1e-10);
        close(&cost, &drake.matrix(&at(&format!("{what}.S"))), 1e-10);
    }

    let sampled = sample(&a, &b, &q, &r, 0.3);
    let moved = drake.values(&at("sampled.moved"));
    let cost = drake.values(&at("sampled.cost"));
    let whole = N + M;
    let largest = cost.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    for i in 0..N {
        for j in 0..N {
            assert!((sampled.a[(i, j)] - moved[i * whole + j]).abs() < 1e-12 * largest);
            assert!((sampled.q[(i, j)] - cost[i * whole + j]).abs() < 1e-11 * largest);
        }
        for j in 0..M {
            assert!((sampled.b[(i, j)] - moved[i * whole + N + j]).abs() < 1e-12 * largest);
            assert!((sampled.n[(i, j)] - cost[i * whole + N + j]).abs() < 1e-11 * largest);
        }
    }
    for i in 0..M {
        for j in 0..M {
            let expected = cost[(N + i) * whole + N + j];
            assert!((sampled.r[(i, j)] - expected).abs() < 1e-11 * largest);
        }
    }
}

#[test]
fn random_systems_agree_with_drake_and_scipy() {
    random_systems::<3, 1, 1>("random0");
    random_systems::<4, 2, 2>("random1");
    random_systems::<6, 3, 3>("random2");
}

#[test]
fn the_convex_problem_has_the_same_answer() {
    // Clarabel solved it to about 1e-9.
    let drake = reference();
    let (_, cost) = lqr::<4, 2>(
        &drake.matrix("random1.A"),
        &drake.matrix("random1.B"),
        &drake.matrix("random1.Q"),
        &drake.matrix("random1.R"),
    )
    .unwrap();
    close(&cost, &drake.matrix("convex.S"), 1e-8);
}

#[test]
fn the_closed_loop_costs_what_the_cost_to_go_says() {
    // Fourth-order steps of 1 ms: the error is far below the tolerance.
    let (a, b) = integrator();
    let (q, r) = (
        Matrix2::from_diagonal(&Vector2::new(2.0, 0.5)),
        Matrix1::new(0.3),
    );
    let (best, cost) = lqr(&a, &b, &q, &r).unwrap();
    let start = Vector2::new(1.0, -0.4);
    let other = RowVector2::new(2.0, 3.0);
    for gain in [best, other] {
        let expected = cost_of_gain(&a, &b, &q, &r, &gain).unwrap();
        let rates = |z: &Vector3<f64>| {
            let x = z.fixed_rows::<2>(0).into_owned();
            let u = -gain * x;
            let moving = a * x + b * u;
            Vector3::new(moving[0], moving[1], x.dot(&(q * x)) + u.dot(&(r * u)))
        };
        let mut z = Vector3::new(start[0], start[1], 0.0);
        for _ in 0..40_000 {
            z = skeg::sim::rk4(rates, &z, 1e-3);
        }
        let predicted = start.dot(&(expected * start));
        assert!(
            (z[2] / predicted - 1.0).abs() < 1e-10,
            "{} {predicted}",
            z[2]
        );
    }
    close(&cost_of_gain(&a, &b, &q, &r, &best).unwrap(), &cost, 1e-12);
    // Any other gain costs more, from everywhere.
    let worse = cost_of_gain(&a, &b, &q, &r, &other).unwrap() - cost;
    assert!(worse.symmetric_eigenvalues().min() > 0.0);
}

#[test]
fn in_discrete_time_the_sum_is_the_cost_to_go() {
    let (a, b) = (Matrix2::new(1.0, 0.1, 0.05, 1.1), Vector2::new(0.02, 0.3));
    let (q, r) = (Matrix2::new(1.0, 0.2, 0.2, 0.5), Matrix1::new(0.4));
    let (gain, cost) = dlqr(&a, &b, &q, &r).unwrap();
    close(
        &dlqr_cost_of_gain(&a, &b, &q, &r, &gain).unwrap(),
        &cost,
        1e-13,
    );
    let start = Vector2::new(-1.0, 2.0);
    let (mut x, mut sum) = (start, 0.0);
    for _ in 0..2000 {
        let u = -gain * x;
        sum += x.dot(&(q * x)) + u.dot(&(r * u));
        x = a * x + b * u;
    }
    assert!((sum / start.dot(&(cost * start)) - 1.0).abs() < 1e-12);
    // The one on the chip only gives the gain.
    let chip = skeg::design::lqr(
        &skeg::design::Sampled {
            transition: a,
            input: b,
        },
        &q,
        &r,
    )
    .unwrap();
    close(&gain, &chip, 1e-12);
}

#[test]
fn short_steps_approach_continuous_time() {
    let (a, b) = integrator();
    let (q, r) = (Matrix2::identity(), Matrix1::new(1.0));
    let (_, limit) = lqr(&a, &b, &q, &r).unwrap();
    let drake = reference();
    let one = Matrix2::identity();
    // Euler steps with a cost of `Q dt`, as in the notes: the error is as large as the step.
    let euler = |h: f64| dlqr(&(one + a * h), &(b * h), &(q * h), &(r * h)).unwrap();
    for (h, name) in [(1.0, "1.0"), (0.1, "0.1"), (0.01, "0.01")] {
        let (gain, cost) = euler(h);
        close(&gain, &drake.matrix(&format!("steps{name}.K")), 1e-10);
        close(&cost, &drake.matrix(&format!("steps{name}.S")), 1e-10);
    }
    // Exact steps with an exact cost: only the held input costs something, the square of the step.
    let exact = |h: f64| sample(&a, &b, &q, &r, h).lqr().unwrap();
    let gap = |cost: Matrix2<f64>| (cost - limit).amax();
    let order = |f: &dyn Fn(f64) -> f64| (f(0.02) / f(0.01)).log2();
    let first = order(&|h| gap(euler(h).1));
    let second = order(&|h| gap(exact(h).1));
    assert!((first - 1.0).abs() < 0.02, "{first}");
    assert!((second - 2.0).abs() < 0.02, "{second}");
    // Holding the input can only cost more.
    assert!((exact(0.5).1 - limit).symmetric_eigenvalues().min() > 0.0);
}

#[test]
fn least_squares_finds_the_same_gains_as_riccati() {
    let drake = reference();
    let h = 0.2;
    let sampled = sample::<4, 2>(
        &drake.matrix("random1.A"),
        &drake.matrix("random1.B"),
        &drake.matrix("random1.Q"),
        &drake.matrix("random1.R"),
        h,
    );
    let (a, b, q, r) = (sampled.a, sampled.b, sampled.q, sampled.r);
    let last = q * 3.0;
    let steps = 12;
    let from_first = least_squares(&a, &b, &q, &r, &last, steps).unwrap();
    let gains = feedback_gains(&a, &b, &from_first).unwrap();
    // The Riccati difference equation, written out.
    let mut cost = last;
    for k in (0..steps).rev() {
        let total = r + b.transpose() * cost * b;
        let gain = total.try_inverse().unwrap() * b.transpose() * cost * a;
        cost = q + a.transpose() * cost * (a - b * gain);
        // The first state is multiplied with a growing matrix that has to be inverted again.
        close(&gains[k], &gain, 1e-8);
    }
}

#[test]
fn the_slope_predicts_the_gains_of_neighbors() {
    // Along the angle that an extra torque holds the pendulum at.
    let pendulum = Pendulum::default();
    let (q, r) = (Matrix2::identity(), Matrix1::new(0.7));
    let at = |angle: f64| {
        let state = Vector2::new(angle, 0.0);
        let input = Vector1::new(pendulum.mass * pendulum.gravity * pendulum.length * angle.sin());
        let hold = stabilize(&pendulum, &state, &input, &q, &r).unwrap();
        (pendulum.jacobians(&state, &input), hold)
    };
    let angle = 2.6;
    let ((a, b), hold) = at(angle);
    let p = 1e-4;
    let (((a1, b1), before), ((a2, b2), after)) = (at(angle - p), at(angle + p));
    let (gain, cost) = lqr_slope(
        &a,
        &b,
        &r,
        &(hold.gain, hold.cost),
        &((a2 - a1) / (2.0 * p)),
        &((b2 - b1) / (2.0 * p)),
    )
    .unwrap();
    // The differences are off by about p² = 1e-8.
    close(&gain, &((after.gain - before.gain) / (2.0 * p)), 1e-6);
    close(&cost, &((after.cost - before.cost) / (2.0 * p)), 1e-6);

    // Also if the inputs change what they do.
    let db = Vector2::new(0.3, -0.5);
    let (gain, cost) =
        lqr_slope(&a, &b, &r, &(hold.gain, hold.cost), &Matrix2::zeros(), &db).unwrap();
    let (k1, s1) = lqr(&a, &(b - db * p), &q, &r).unwrap();
    let (k2, s2) = lqr(&a, &(b + db * p), &q, &r).unwrap();
    close(&gain, &((k2 - k1) / (2.0 * p)), 1e-6);
    close(&cost, &((s2 - s1) / (2.0 * p)), 1e-6);
}

#[test]
fn a_constraint_is_never_left_and_never_corrected() {
    let f = SMatrix::<f64, 3, 4>::new(
        1.0, 0.1, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.1, //
        // The same as the first, in other units.
        1e4, 1e3, 0.0, 0.0,
    );
    let free = tangent(&f);
    assert_eq!(free.shape(), (2, 4));
    assert!((&free * free.transpose() - nalgebra::DMatrix::identity(2, 2)).amax() < 1e-14);
    assert!((f * free.transpose()).amax() < 1e-9);
    assert_eq!(tangent(&SMatrix::<f64, 1, 3>::zeros()).nrows(), 3);
    assert_eq!(tangent(&Matrix2::<f64>::identity()).nrows(), 0);
}

#[test]
fn a_ball_that_rolls_is_balanced_like_in_the_notes() {
    // Drake simulates the friction, and its matrices come from that. The state stays on `x = −r θ` all the same.
    let drake = reference();
    let a: SMatrix<f64, 6, 6> = drake.matrix("ballbot.A");
    let b: Vector6<f64> = drake.matrix("ballbot.B");
    let r = 0.0995;
    let mut f = SMatrix::<f64, 2, 6>::zeros();
    (f[(0, 0)], f[(0, 1)], f[(1, 3)], f[(1, 4)]) = (1.0, r, 1.0, r);
    // The notes give the cost in the directions that are left.
    let p: SMatrix<f64, 4, 6> = drake.matrix("ballbot.P");
    let q = p.transpose() * SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0)) * p;
    let one = Matrix1::new(1.0);
    let (gain, cost) = dlqr_on_manifold(&a, &b, &q, &one, &f).unwrap();
    // Steps of 1 ms leave little of what the system does in the 15 digits of `A`.
    close(&gain, &drake.matrix("ballbot.K"), 1e-8);
    close(&cost, &drake.matrix("ballbot.S"), 1e-8);
    assert_eq!(dlqr(&a, &b, &q, &one), Err(LqrError::NoSolution));
}

#[test]
fn reachable_counts_what_inputs_can_move() {
    let (a, b) = Acrobot::default().jacobians(&Vector4::new(PI, 0.0, 0.0, 0.0), &Vector1::zeros());
    assert_eq!(reachable(&a, &b).len(), 4);
    // Two equal bricks that are pushed with the same force stay side by side.
    let mut a = SMatrix::<f64, 4, 4>::zeros();
    a[(0, 1)] = 1.0;
    a[(2, 3)] = 1.0;
    let b = Vector4::new(0.0, 1.0, 0.0, 1.0);
    let found = reachable(&a, &b);
    assert_eq!(found.len(), 2);
    for direction in found {
        assert!((direction[0] - direction[2]).abs() < 1e-15);
        assert!((direction.norm() - 1.0).abs() < 1e-15);
    }
}

/// Numbers between -1 and 1.
fn drawn<const R: usize, const C: usize>(rng: &mut StdRng) -> SMatrix<f64, R, C> {
    SMatrix::from_fn(|_, _| rng.random_range(-1.0..1.0))
}

#[test]
fn a_cost_that_is_negative_in_some_direction_is_an_error() {
    let (a, b) = integrator();
    let r = Matrix1::new(1.0);
    // So little that a gain still comes out, and one that stabilizes the brick.
    let q = Matrix2::from_diagonal(&Vector2::new(1.0, -0.5));
    let moves = Matrix2::identity() + a * 0.1;
    let refused = Err(LqrError::Cost);
    assert_eq!(lqr(&a, &b, &q, &r), refused);
    assert_eq!(dlqr(&moves, &(b * 0.1), &q, &r), refused);
    assert_eq!(dlqr_discounted(&moves, &(b * 0.1), &q, &r, 0.9), refused);
    assert_eq!(lqr_implicit(&(moves * 2.0), &a, &b, &q, &r), refused);
    assert_eq!(sample(&a, &b, &q, &r, 0.1).lqr(), refused);
    let bottom = stabilize(
        &Pendulum::default(),
        &Vector2::zeros(),
        &Vector1::zeros(),
        &q,
        &r,
    );
    assert_eq!(bottom, Err(LqrError::Cost));

    // `Q` alone is fine, but not together with the cost for state and input.
    let (q, n) = (Matrix2::identity(), Vector2::new(0.0, 1.1));
    assert_eq!(lqr_with_cross(&a, &b, &q, &r, &n), refused);
    assert_eq!(dlqr_with_cross(&moves, &(b * 0.1), &q, &r, &n), refused);
    // Nor if there is no cost for the state at all.
    let none = Matrix2::zeros();
    assert_eq!(lqr_with_cross(&a, &b, &none, &r, &n), refused);

    // Only the directions that a constraint leaves free count.
    let f = SMatrix::<f64, 1, 3>::new(0.0, 0.0, 1.0);
    let a = a.fixed_resize::<3, 3>(0.0);
    let b = Vector3::new(0.0, 1.0, 0.0);
    let costs = |v: f64, off: f64| nalgebra::Matrix3::from_diagonal(&Vector3::new(1.0, v, off));
    let moves = nalgebra::Matrix3::identity() + a * 0.1;
    for (q, valid) in [(costs(-0.5, 1.0), false), (costs(0.5, -1.0), true)] {
        let continuous = lqr_on_manifold(&a, &b, &q, &r, &f);
        let discrete = dlqr_on_manifold(&moves, &(b * 0.1), &q, &r, &f);
        assert_eq!(continuous.is_ok(), valid);
        assert_eq!(discrete.is_ok(), valid);
        if !valid {
            assert_eq!(continuous, Err(LqrError::Cost));
            assert_eq!(discrete, Err(LqrError::Cost));
        }
    }
}

#[test]
fn random_negative_costs_are_refused_and_flat_ones_are_not() {
    let mut rng = StdRng::seed_from_u64(7);
    for k in 0..500 {
        let a: SMatrix<f64, 4, 4> = drawn(&mut rng);
        let b: SMatrix<f64, 4, 2> = drawn(&mut rng);
        // The cost of state and input together is a sum of three squares of six numbers. So it is 0 in three
        // directions, and without its cross term, the cost of the state is 0 in at least one.
        let mut squares: SMatrix<f64, 3, 6> = drawn(&mut rng);
        if k % 2 == 1 {
            // Two inputs that do nearly the same to the cost. Then `R⁻¹` has large numbers, and rounding does more.
            let one = squares.column(4).normalize();
            let across = one.cross(&squares.fixed_view::<3, 1>(0, 0)).normalize();
            squares.set_column(4, &one);
            squares.set_column(5, &(one + across * 3e-3));
        }
        let whole = squares.transpose() * squares * 10.0_f64.powi(rng.random_range(-12..12));
        let q: SMatrix<f64, 4, 4> = whole.fixed_view::<4, 4>(0, 0).into();
        let r: SMatrix<f64, 2, 2> = whole.fixed_view::<2, 2>(4, 4).into();
        let n: SMatrix<f64, 4, 2> = whole.fixed_view::<4, 2>(0, 4).into();
        let step = sample(&a, &b, &q, &r, 0.1);

        for (what, solution) in [
            ("plain", lqr(&a, &b, &q, &r)),
            ("cross", lqr_with_cross(&a, &b, &q, &r, &n)),
            ("discrete", dlqr(&a, &b, &q, &r)),
            ("discrete cross", dlqr_with_cross(&a, &b, &q, &r, &n)),
            ("sampled", step.lqr()),
        ] {
            assert!(solution != Err(LqrError::Cost), "{what}: {q} {r} {n}");
        }

        // Less in one direction. From one part in a million, which is far more than rounding.
        let way = drawn::<4, 1>(&mut rng).normalize();
        let left = q - n * r.try_inverse().unwrap() * n.transpose();
        let size = q.norm() * 10.0_f64.powf(rng.random_range(-6.0..0.0));
        let less = |q: SMatrix<f64, 4, 4>, cost: f64| q - way * way.transpose() * (cost + size);
        let plain = less(q, way.dot(&(q * way)));
        let cross = less(q, way.dot(&(left * way)));
        for (what, solution) in [
            ("plain", lqr(&a, &b, &plain, &r)),
            ("cross", lqr_with_cross(&a, &b, &cross, &r, &n)),
            ("discrete", dlqr(&a, &b, &plain, &r)),
            ("discrete cross", dlqr_with_cross(&a, &b, &cross, &r, &n)),
        ] {
            assert_eq!(solution, Err(LqrError::Cost), "{what}: {plain} {cross}");
        }
    }
}

#[test]
fn says_why_there_is_no_regulator() {
    let (a, b) = integrator();
    let (q, r) = (Matrix2::identity(), Matrix1::new(1.0));
    let none = Vector2::zeros();
    assert_eq!(lqr(&a, &b, &q, &-r), Err(LqrError::Cost));
    assert_eq!(lqr(&a, &b, &q, &(r * f64::NAN)), Err(LqrError::Cost));
    let lopsided = Matrix2::new(1.0, 0.5, 0.0, 1.0);
    assert_eq!(lqr(&a, &b, &lopsided, &r), Err(LqrError::Cost));
    assert_eq!(dlqr(&a, &b, &lopsided, &r), Err(LqrError::Cost));
    let unknown = Matrix2::new(1.0, 0.0, 0.0, f64::NAN);
    assert_eq!(lqr(&a, &b, &unknown, &r), Err(LqrError::Cost));
    // Nothing pushes, nothing is seen, not a number.
    assert_eq!(lqr(&a, &none, &q, &r), Err(LqrError::NoSolution));
    assert_eq!(lqr(&a, &b, &(q * 0.0), &r), Err(LqrError::NoSolution));
    assert_eq!(lqr(&(a * f64::NAN), &b, &q, &r), Err(LqrError::NoSolution));
    let grows = Matrix2::identity() * 1.1;
    assert_eq!(dlqr(&grows, &none, &q, &r), Err(LqrError::NoSolution));
    assert_eq!(
        lqr_implicit(&Matrix2::zeros(), &a, &b, &q, &r),
        Err(LqrError::Singular)
    );
    assert_eq!(
        lqr_on_manifold(&a, &b, &q, &r, &Matrix2::identity()),
        Err(LqrError::NoSolution)
    );
    assert_eq!(
        cost_of_gain(&a, &b, &q, &r, &RowVector2::zeros()),
        Err(LqrError::NoSolution)
    );
    let leaning = Vector2::new(PI - 0.1, 0.0);
    assert_eq!(
        stabilize(&Pendulum::default(), &leaning, &Vector1::zeros(), &q, &r),
        Err(LqrError::NotAtRest)
    );
}

/// Rows of numbers as a list of vectors.
fn path<const N: usize>(values: &[f64]) -> Vec<SVector<f64, N>> {
    values
        .chunks_exact(N)
        .map(SVector::from_column_slice)
        .collect()
}

/// `N` must be given for a cross term of zero, too.
struct Costs<const N: usize, const M: usize> {
    q: SMatrix<f64, N, N>,
    r: SMatrix<f64, M, M>,
    n: SMatrix<f64, N, M>,
    last: SMatrix<f64, N, N>,
}

fn follows_like_drake<const N: usize, const M: usize>(
    name: &str,
    system: &impl System<N, M>,
    costs: &Costs<N, M>,
    has_goal: bool,
) -> TimeVaryingFeedback<N, M> {
    let drake = reference();
    let read = |states: &str, inputs: &str| {
        Trajectory::new(
            system,
            drake.values(&format!("{name}.times")).to_vec(),
            path(drake.values(&format!("{name}.{states}"))),
            path(drake.values(&format!("{name}.{inputs}"))),
        )
    };
    let nominal = read("states", "inputs");
    let goal = has_goal.then(|| read("goal_states", "goal_inputs"));
    let mut task = Tracking::new(&nominal, costs.q, costs.r, costs.last).with_cross(costs.n);
    if let Some(goal) = &goal {
        task = task.with_goal(goal);
    }
    let feedback = task.solve(system, 0.01).unwrap();
    for i in 0..(nominal.times.len() / 2) {
        let at = |what: &str| format!("{name}{i}.{what}");
        let t = drake.value(&at("t"));
        let value = feedback.value(t);
        // Drake and SciPy agree to 1e-10 of S here, and this one allows itself 1e-10 per step.
        close(&value.square, &drake.matrix(&at("S")), 1e-9);
        close(&feedback.gain(t), &drake.matrix(&at("K")), 1e-9);
        let size = value.square.amax();
        let push = feedback.nominal.input(t) - feedback.input(t);
        let linear: SVector<f64, N> = drake.vector(&at("s"));
        assert!((value.linear - linear).amax() < 1e-9 * size);
        assert!((push - drake.vector::<M>(&at("k"))).amax() < 1e-9 * size);
        assert!((value.constant - drake.value(&at("c"))).abs() < 1e-9 * size);
    }
    feedback
}

#[test]
fn time_varying_feedback_is_that_of_drake() {
    let q = Matrix2::from_diagonal(&Vector2::new(3.0, 0.5));
    let mut costs = Costs {
        q,
        r: Matrix1::new(0.4),
        n: Vector2::new(0.2, -0.1),
        last: q * 2.0,
    };
    follows_like_drake("swing", &Pendulum::default(), &costs, true);
    costs.n = Vector2::zeros();
    costs.last = Matrix2::zeros();
    follows_like_drake("swing_free", &Pendulum::default(), &costs, false);
    let q = SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0));
    let costs = Costs {
        q,
        r: Matrix1::new(1.0),
        n: Vector4::zeros(),
        last: q,
    };
    let feedback = follows_like_drake("cart", &CartPole::default(), &costs, false);
    // This path obeys the equations of motion, up to what the cubic between its times leaves out: little next to the
    // 20 N that push the cart.
    let push = feedback.pushes.iter().map(SVector::amax);
    assert!(push.fold(0.0, f64::max) < 0.1);
}

#[test]
fn values_between_the_times_are_right_as_well() {
    let q = Matrix2::identity();
    let pendulum = Pendulum::default();
    let times: Vec<f64> = (0..=10).map(|k| 0.1 * f64::from(k)).collect();
    let inputs: Vec<_> = times.iter().map(|t| Vector1::new(3.0 * t.sin())).collect();
    let states = times.iter().map(|t| Vector2::new(t * t, 2.0 * t)).collect();
    let nominal = Trajectory::new(&pendulum, times, states, inputs);
    let task = Tracking::new(&nominal, q, Matrix1::new(0.1), q);
    let fine = task.solve(&pendulum, 0.001).unwrap();
    // The first errors are those of a cubic and of a straight line, both for half the spacing.
    let gaps = |spacing: f64| {
        let coarse = task.solve(&pendulum, spacing).unwrap();
        let t = 0.4 + 0.5 * spacing;
        (
            (coarse.value(t).square - fine.value(t).square).amax(),
            (coarse.gain(t) - fine.gain(t)).amax(),
        )
    };
    let (long, short) = (gaps(0.1), gaps(0.05));
    assert!(long.0 / short.0 > 10.0, "{long:?} {short:?}");
    assert!(long.1 / short.1 > 3.0, "{long:?} {short:?}");
    // Before the start and after the end.
    assert_eq!(fine.gain(-1.0), fine.gains[0]);
    assert_eq!(fine.gain(9.0), *fine.gains.last().unwrap());
    let end = fine.value(9.0);
    close(&end.square, &q, 1e-15);
}

#[test]
fn steps_backward_are_those_of_drake() {
    let drake = reference();
    let a: nalgebra::Matrix3<f64> = drake.matrix("steps.A");
    let b: SMatrix<f64, 3, 2> = drake.matrix("steps.B");
    let (x0, u0) = (
        path(drake.values("steps.x0")),
        path(drake.values("steps.u0")),
    );
    let (xd, ud) = (
        path(drake.values("steps.xd")),
        path(drake.values("steps.ud")),
    );
    let stages: Vec<_> = (0..8)
        .map(|k| {
            let mut stage = Stage::new(a, b, drake.matrix("steps.Q"), drake.matrix("steps.R"));
            stage.n = drake.matrix("steps.N");
            stage.c = a * x0[k] + b * u0[k] - x0[k + 1];
            stage.toward(&(xd[k] - x0[k]), &(ud[k] - u0[k]))
        })
        .collect();
    let last = Quadratic::around(drake.matrix("steps.Qf"), &(xd[8] - x0[8]));
    let (inputs, values) = riccati_steps(&stages, &last).unwrap();
    assert_eq!((inputs.len(), values.len()), (8, 9));
    for k in 0..8 {
        let at = |what: &str| format!("steps{k}.{what}");
        close(&values[k].square, &drake.matrix(&at("S")), 1e-12);
        close(&values[k].linear, &drake.vector(&at("s")), 1e-12);
        assert!((values[k].constant - drake.value(&at("c"))).abs() < 1e-11);
        close(&inputs[k].0, &drake.matrix(&at("K")), 1e-12);
        close(&inputs[k].1, &drake.vector(&at("k")), 1e-12);
    }
}

#[test]
fn a_limited_time_without_integration() {
    let drake = reference();
    let a: nalgebra::Matrix3<f64> = drake.matrix("random0.A");
    let b: Vector3<f64> = drake.matrix("random0.B");
    let q: nalgebra::Matrix3<f64> = drake.matrix("random0.Q");
    let r: Matrix1<f64> = drake.matrix("random0.R");
    let last = drake.matrix("limited.Qf");
    let arrival = Arrival::new(&a, &b, &q, &r).unwrap();
    let (start, target) = (
        drake.vector("limited.start"),
        drake.vector("limited.target"),
    );
    for i in 0..3 {
        let at = |what: &str| format!("limited{i}.{what}");
        let duration = drake.value(&at("duration"));
        let (gain, cost) = finite_horizon(&a, &b, &q, &r, &last, duration).unwrap();
        close(&cost, &drake.matrix(&at("S")), 1e-10);
        close(&gain, &drake.matrix(&at("K")), 1e-10);
        // The matrix to invert has a condition number of up to 1e8 for the shortest time.
        let command = arrival.command(&start, &target, duration).unwrap();
        close(&command, &drake.vector(&at("arrival")), 1e-7);
        let cost = arrival.cost(&start, &target, duration).unwrap();
        assert!((cost / drake.value(&at("cost")) - 1.0).abs() < 1e-7);

        // Integration gives the same, from a positive end and from none at all.
        for last in [last, nalgebra::Matrix3::zeros()] {
            let (_, exact) = finite_horizon(&a, &b, &q, &r, &last, duration).unwrap();
            let stage = |_| Stage::new(a, b, q, r);
            let end = Quadratic::around(last, &Vector3::zeros());
            let values = riccati_backward(stage, &[0.0, duration], &end).unwrap();
            close(&values[0].square, &exact, 1e-9);
        }
    }
    // Much time is like all the time in the world.
    let (gain, cost) = finite_horizon(&a, &b, &q, &r, &last, 1e4).unwrap();
    let forever = lqr(&a, &b, &q, &r).unwrap();
    close(&gain, &forever.0, 1e-10);
    close(&cost, &forever.1, 1e-10);
}

#[test]
fn a_brick_arrives_with_the_least_energy() {
    // From rest to rest over a distance d in T seconds: u = 6 d (T − 2 t) / T³, which costs 12 d² / T³.
    let (a, b) = integrator();
    let arrival = Arrival::new(&a, &b, &Matrix2::zeros(), &Matrix1::new(1.0)).unwrap();
    let (d, total) = (3.0, 2.0);
    let target = Vector2::new(d, 0.0);
    let cost = arrival.cost(&Vector2::zeros(), &target, total).unwrap();
    assert!((cost - 12.0 * d * d / (total * total * total)).abs() < 1e-12);
    for t in [0.0, 0.7, 1.9, 1.9999] {
        let s = t / total;
        let x = Vector2::new(d * s * s * (3.0 - 2.0 * s), 6.0 * d * s * (1.0 - s) / total);
        let u = arrival.command(&x, &target, total - t).unwrap();
        let expected = 6.0 * d * (total - 2.0 * t) / (total * total * total);
        // Errors of rounding in the position count more, the less time is left.
        assert!((u[0] - expected).abs() < 1e-6, "{t} {u} {expected}");
    }
    assert!(arrival.command(&target, &target, 0.0).is_none());
    assert!(arrival.command(&target, &target, -1.0).is_none());
    assert!(arrival.command(&target, &target, f64::NAN).is_none());
    // No force on the brick.
    let stuck = Arrival::new(&a, &Vector2::zeros(), &Matrix2::zeros(), &Matrix1::new(1.0)).unwrap();
    assert!(stuck.command(&Vector2::zeros(), &target, 1.0).is_none());
}

/// A wavy path that a brick cannot take, and a goal somewhere else.
fn impossible_path() -> (Trajectory<2, 1>, Trajectory<2, 1>) {
    let times: Vec<f64> = (0..=8).map(|k| 0.25 * f64::from(k)).collect();
    let wave = |phase: f64| {
        Trajectory::new(
            &DoubleIntegrator,
            times.clone(),
            times
                .iter()
                .map(|t| Vector2::new((3.0 * t + phase).sin(), t * phase))
                .collect(),
            times
                .iter()
                .map(|t| Vector1::new((2.0 * t - phase).cos()))
                .collect(),
        )
    };
    (wave(0.3), wave(1.1))
}

#[test]
fn following_costs_what_the_cost_to_go_says() {
    let (nominal, goal) = impossible_path();
    let q = Matrix2::from_diagonal(&Vector2::new(4.0, 1.0));
    let (r, n) = (Matrix1::new(0.2), Vector2::new(0.1, -0.3));
    let last = q * 0.7;
    let feedback = Tracking::new(&nominal, q, r, last)
        .with_cross(n)
        .with_goal(&goal)
        .solve(&DoubleIntegrator, 0.001)
        .unwrap();
    let start = Vector2::new(1.0, -1.0);
    let end = nominal.end();
    let running = |t: f64, x: &Vector2<f64>, u: &Vector1<f64>| {
        let (x, u) = (x - goal.state(t), u - goal.input(t));
        x.dot(&(q * x)) + u.dot(&(r * u)) + 2.0 * x.dot(&(n * u))
    };
    // Time is a state, too, so that the feedback acts all the time.
    let rates = |z: &Vector4<f64>| {
        let x = Vector2::new(z[0], z[1]);
        let u = feedback.command(z[2], &x);
        Vector4::new(z[1], u[0], 1.0, running(z[2], &x, &u))
    };
    let mut z = Vector4::new(start[0], start[1], 0.0, 0.0);
    for _ in 0..4000 {
        z = skeg::sim::rk4(rates, &z, end / 4000.0);
    }
    let off = Vector2::new(z[0], z[1]) - goal.state(end);
    let cost = z[3] + off.dot(&(last * off));
    let predicted = feedback.cost_to_go(0.0, &start);
    // Straight lines between the gains are off by about 1e-6, and the cost by the square of that.
    assert!((cost / predicted - 1.0).abs() < 1e-9, "{cost} {predicted}");
}

#[test]
fn holding_each_input_costs_what_the_sampled_cost_to_go_says() {
    let (nominal, goal) = impossible_path();
    let q = Matrix2::from_diagonal(&Vector2::new(4.0, 1.0));
    let (r, n) = (Matrix1::new(0.2), Vector2::new(0.1, -0.3));
    let task = Tracking::new(&nominal, q, r, q)
        .with_cross(n)
        .with_goal(&goal);
    let step = 0.0625;
    let (schedule, values) = task.solve_sampled(&DoubleIntegrator, step).unwrap();
    assert_eq!(schedule.states.len(), 33);
    assert_eq!((schedule.inputs.len(), schedule.gains.len()), (32, 32));
    let start = Vector2::new(1.0, -1.0);
    let spend = |command: &dyn Fn(usize, &Vector2<f64>) -> Vector1<f64>| {
        let mut z = Vector4::new(start[0], start[1], 0.0, 0.0);
        for k in 0..32 {
            let u = command(k, &Vector2::new(z[0], z[1]));
            let rates = |z: &Vector4<f64>| {
                let off = Vector2::new(z[0], z[1]) - goal.state(z[2]);
                let push = u - goal.input(z[2]);
                let cost = off.dot(&(q * off)) + push.dot(&(r * push)) + 2.0 * off.dot(&(n * push));
                Vector4::new(z[1], u[0], 1.0, cost)
            };
            for _ in 0..16 {
                z = skeg::sim::rk4(rates, &z, step / 16.0);
            }
        }
        let off = Vector2::new(z[0], z[1]) - goal.state(2.0);
        z[3] + off.dot(&(q * off))
    };
    let cost = spend(&|k, x| schedule.command(k, x).unwrap());
    let predicted = values[0].value(&(start - nominal.states[0]));
    // Simpson's rule for the cost, with two parts of 31 ms each.
    assert!((cost / predicted - 1.0).abs() < 1e-5, "{cost} {predicted}");
    // Nothing else does better, such as gains read off from continuous time.
    let read_off = task.solve(&DoubleIntegrator, 0.01).unwrap().sample(step);
    let other = spend(&|k, x| read_off.command(k, x).unwrap());
    assert!(other > cost && other < 1.1 * cost, "{other} {cost}");
    assert!(schedule.command(32, &start).is_none());
}

#[test]
fn short_steps_approach_the_continuous_feedback() {
    let pendulum = Pendulum::default();
    let states = pendulum.simulate(&Vector2::new(1.0, 0.0), 0.1, 10, |t, _| {
        Vector1::new(3.0 * t)
    });
    let times = (0..=10).map(|k| 0.1 * f64::from(k)).collect();
    let inputs = (0..=10).map(|k| Vector1::new(0.3 * f64::from(k))).collect();
    let nominal = Trajectory::new(&pendulum, times, states, inputs);
    let q = Matrix2::from_diagonal(&Vector2::new(10.0, 1.0));
    let task = Tracking::new(&nominal, q, Matrix1::new(0.5), q);
    let exact = task.solve(&pendulum, 0.01).unwrap();
    let gap = |step: f64| {
        let (_, values) = task.solve_sampled(&pendulum, step).unwrap();
        (values[0].square - exact.values[0].square).amax()
    };
    let order = (gap(0.02) / gap(0.01)).log2();
    assert!((order - 2.0).abs() < 0.05, "{order}");
}

#[test]
fn a_trajectory_that_ends_at_rest_is_held_there() {
    // Slowly up, with the torque that this takes.
    let pendulum = Pendulum::default();
    let times: Vec<f64> = (0..=40).map(|k| 0.05 * f64::from(k)).collect();
    let (mut states, mut inputs) = (Vec::new(), Vec::new());
    for t in &times {
        let s = t / 2.0;
        let (angle, speed) = (PI * s * s * (3.0 - 2.0 * s), PI * 3.0 * s * (1.0 - s));
        let faster = PI * 1.5 * (1.0 - 2.0 * s);
        states.push(Vector2::new(angle, speed));
        inputs.push(Vector1::new(
            0.25 * faster + 0.1 * speed + 9.81 * 0.5 * angle.sin(),
        ));
    }
    inputs[40][0] = 0.0;
    let nominal = Trajectory::new(&pendulum, times, states, inputs);
    let (q, r) = (Matrix2::identity(), Matrix1::new(1.0));
    let feedback = Tracking::to_rest(&pendulum, &nominal, q, r)
        .unwrap()
        .solve(&pendulum, 0.01)
        .unwrap();
    let up = Vector2::new(PI, 0.0);
    let hold = stabilize(&pendulum, &up, &Vector1::zeros(), &q, &r).unwrap();
    close(&feedback.gain(7.0), &hold.gain, 1e-12);
    let start = Vector2::new(-0.3, 0.5);
    let states = pendulum.simulate(&start, 0.01, 1000, |t, x| feedback.command(t, x));
    assert!((states[1000] - up).amax() < 1e-6);
    let without = pendulum.simulate(&start, 0.01, 1000, |t, _| nominal.input(t));
    assert!((without[1000] - up).amax() > 1.0);
}

#[test]
fn bad_costs_along_a_trajectory_are_errors() {
    let (nominal, _) = impossible_path();
    let one = Matrix2::identity();
    let solve =
        |q, r| Tracking::new(&nominal, q, Matrix1::new(r), one).solve(&DoubleIntegrator, 0.1);
    assert!(solve(one, 1.0).is_ok());
    assert_eq!(solve(one, 0.0), Err(LqrError::Cost));
    assert_eq!(solve(one, f64::NAN), Err(LqrError::Cost));
    // Being off is a reward: the best input is to leave as fast as possible.
    assert_eq!(solve(one * -50.0, 1.0), Err(LqrError::NoSolution));
    assert_eq!(solve(one * f64::NAN, 1.0), Err(LqrError::NoSolution));
    let steps = Tracking::new(&nominal, one, Matrix1::new(-1.0), one * 0.0);
    assert_eq!(
        steps.solve_sampled(&DoubleIntegrator, 0.1),
        Err(LqrError::Cost)
    );
}
