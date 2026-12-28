//! Robust, stochastic and output-feedback control and identification, against Drake, SciPy and formulas.
//! The answers come from `py/underactuated/robust_reference.py`, by other methods than those of the crate.

mod common;

use std::f64::consts::PI;

use common::Reference;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use skeg::{
    Controller, Elapsed,
    nalgebra::{
        self, DVector, Matrix1, Matrix1x3, Matrix2, Matrix2x4, Matrix3, SMatrix, SVector, Vector1,
        Vector2, Vector3, Vector4, Vector6,
    },
    optimize::Number,
    real::Real,
};
use skeg_lab_optimal::{
    System,
    identify::{
        Adaptive, CartPoleForces, Fit, Forces, PendulumForces, Record, Recursive, Rehearsal,
        Tracking, TwoLinkForces, energy_rows, fit, force_rows, refine,
    },
    output_feedback::{Balance, Noise, NoisyTask, Static},
    robust::{Cost, Disturbed, Shaping, Time},
    stochastic::{Cells, Chain, Edge},
    systems::{Acrobot, DoubleIntegrator, Pendulum, PlanarQuadrotor},
    tube::{Limits, TubeMpc, TubeProblem},
};

fn answers() -> Reference {
    Reference::new(include_str!("reference/robust.txt"))
}

/// The largest difference, compared with the largest entry.
fn gap<const R: usize, const C: usize>(a: &SMatrix<f64, R, C>, b: &SMatrix<f64, R, C>) -> f64 {
    (a - b).amax() / b.amax()
}

fn close(a: f64, b: f64, tolerance: f64, what: &str) {
    let gap = (a / b - 1.0).abs();
    println!("{what}: {gap:.1e}");
    assert!(gap < tolerance, "{what}: {a} is not {b}, off by {gap:e}");
}

fn normal(rng: &mut StdRng) -> f64 {
    StandardNormal.sample(rng)
}

// ---------------------------------------------------------------- robust

fn game<const N: usize, const M: usize, const W: usize>(
    name: &str,
    time: Time,
) -> (Disturbed<N, M, W>, Cost<N, M>) {
    let drake = answers();
    let system = Disturbed {
        time,
        a: drake.matrix(&format!("{name}.a")),
        b: drake.matrix(&format!("{name}.b")),
        g: drake.matrix(&format!("{name}.g")),
    };
    let q = drake.matrix(&format!("{name}.q"));
    (system, Cost::new(q, drake.matrix(&format!("{name}.r"))))
}

fn check_game<const N: usize, const M: usize, const W: usize>(name: &str, time: Time) {
    let drake = answers();
    let of = |what: &str| format!("{name}.{what}");
    let (system, cost) = game::<N, M, W>(name, time);

    let lqr = system.lqr(&cost).unwrap();
    assert!(gap(&lqr.gain, &drake.matrix(&of("lqr"))) < 1e-8);
    // Two ways to the average cost: the trace formula, and the spread of the state.
    let average = drake.value(&of("lqr_average"));
    close(lqr.average_cost, average, 1e-8, "trace formula");
    close(
        system.average_cost(&cost, &lqr.gain),
        average,
        1e-8,
        "average",
    );
    let norm = drake.value(&of("lqr_norm"));
    close(system.worst_gain(&cost, &lqr.gain), norm, 1e-7, "LQR norm");

    // At the smallest γ, S is infinite. So both solvers stop a bit before it, where S is about 1e9.
    let best = system.best_hinf(&cost, 1e-8).unwrap().gamma;
    close(best, drake.value(&of("best")), 1e-4, "smallest γ");
    let robust = system.hinf(&cost, 1.2 * drake.value(&of("best"))).unwrap();
    assert!(gap(&robust.value, &drake.matrix(&of("value"))) < 1e-7);
    assert!(gap(&robust.gain, &drake.matrix(&of("gain"))) < 1e-7);
    let norm = system.worst_gain(&cost, &robust.gain);
    close(norm, drake.value(&of("norm")), 1e-7, "H∞ norm");
    assert!(norm < robust.gamma);
}

#[test]
fn games_against_a_disturbance_agree_with_other_methods() {
    check_game::<4, 1, 2>("flow", Time::Continuous);
    check_game::<3, 2, 2>("step", Time::Discrete);
}

#[test]
fn risk_sensitive_gains_are_the_best_of_all_gains() {
    let drake = answers();
    let (system, cost) = game::<3, 2, 2>("step", Time::Discrete);
    for name in ["averse", "seeking"] {
        let theta = drake.value(&format!("risk.{name}.theta"));
        let found = system.risk_sensitive(&cost, theta).unwrap();
        close(
            found.average_cost,
            drake.value(&format!("risk.{name}.cost")),
            1e-9,
            name,
        );
        // The reference searches without slopes, and a cost is flat at its lowest point: the root of 1e-10 or so.
        let other = gap(&found.gain, &drake.matrix(&format!("risk.{name}.gain")));
        println!("risk {name}: gain {other:.1e}");
        assert!(other < 1e-4, "{other}");
    }
    let averse = system.risk_sensitive(
        &cost,
        0.3 / system.best_hinf(&cost, 1e-6).unwrap().gamma.powi(2),
    );
    assert!(averse.unwrap().average_cost > system.lqr(&cost).unwrap().average_cost);
}

#[test]
fn the_worst_disturbance_is_as_bad_as_promised() {
    // Not a formula but a run: the answer of the game makes the most of its energy.
    let (system, cost) = game::<3, 2, 2>("step", Time::Discrete);
    let robust = system.best_hinf(&cost, 1e-6).unwrap();
    let paid = cost.with_gain(&robust.gain);
    let share = |attack: &SMatrix<f64, 2, 3>| {
        let mut x = system.g * Vector2::new(1.0, 0.5);
        let (mut bad, mut energy) = (0.0, 1.25);
        for _ in 0..4000 {
            let w = attack * x;
            bad += x.dot(&(paid * x));
            energy += w.norm_squared();
            x = system.closed(&robust.gain) * x + system.g * w;
        }
        f64::sqrt(bad / energy)
    };
    let worst = share(&robust.attack);
    assert!(
        worst <= robust.gamma && worst > 0.95 * robust.gamma,
        "{worst}"
    );
    assert!(share(&SMatrix::zeros()) < worst && share(&(robust.attack * 0.5)) < worst);
}

#[test]
fn the_average_cost_is_what_a_long_run_costs() {
    let (system, cost) = game::<3, 2, 2>("step", Time::Discrete);
    let lqr = system.lqr(&cost).unwrap();
    let (closed, paid) = (system.closed(&lqr.gain), cost.with_gain(&lqr.gain));
    let mut rng = StdRng::seed_from_u64(1);
    let (mut x, mut sum) = (Vector3::zeros(), 0.0);
    let steps = 1_000_000;
    for _ in 0..steps {
        x = closed * x + system.g * Vector2::from_fn(|_, _| normal(&mut rng));
        sum += x.dot(&(paid * x));
    }
    // About 10 steps are related, so the mean of a million has an error of 0.5 % or less.
    close(
        sum / f64::from(steps),
        lqr.average_cost,
        0.015,
        "Monte Carlo",
    );
}

#[test]
fn a_quadrotor_that_knows_the_wind_flies_like_that_of_drake() {
    let drake = answers();
    let quadrotor = PlanarQuadrotor::default();
    let (a, b) = quadrotor.jacobians(&Vector6::zeros(), &quadrotor.hover());
    let push = 1.0 / quadrotor.mass;
    let g = SMatrix::<f64, 6, 2>::from_fn(|i, j| if i == j + 3 { push } else { 0.0 });
    let calm = Disturbed::continuous(a, b, g);
    let cost = Cost::new(
        SMatrix::from_diagonal(&Vector6::new(10.0, 10.0, 10.0, 1.0, 1.0, 0.25 / (2.0 * PI))),
        Matrix2::new(0.1, 0.05, 0.05, 0.1),
    );
    // w' = (−w + 2 v) / 2
    let windy: Disturbed<8, 2, 2> = calm.shaped(&Shaping::low_pass(2.0, 4.0));
    let aware = windy.lqr(&cost.padded()).unwrap();
    let off = gap(&aware.gain, &drake.matrix("wind.gain"));
    assert!(off < 1e-8, "{off} {}", aware.gain);
    close(aware.average_cost, drake.value("wind.aware"), 1e-8, "aware");
    let blind = calm.lqr(&cost).unwrap().gain;
    let blind = SMatrix::<f64, 2, 8>::from_fn(|i, j| if j < 6 { blind[(i, j)] } else { 0.0 });
    let average = windy.average_cost(&cost.padded(), &blind);
    close(average, drake.value("wind.calm"), 1e-8, "calm");
}

// ---------------------------------------------------------------- tube

/// The example of Mayne, Seron and Raković (2005).
fn mayne() -> TubeMpc<2, 1> {
    TubeMpc::new(TubeProblem {
        a: Matrix2::new(1.0, 1.0, 0.0, 1.0),
        b: Vector2::new(0.5, 1.0),
        cost: Cost::new(Matrix2::identity(), Matrix1::new(0.01)),
        gain: None,
        state: Limits::between(&Vector2::new(-10.0, -10.0), &Vector2::new(10.0, 2.0)),
        input: Limits::within(&Vector1::new(1.0)),
        disturbance: Limits::within(&Vector2::new(0.1, 0.1)),
        horizon: 9,
        excess: 0.01,
    })
    .unwrap()
}

#[test]
fn the_tube_has_the_right_size() {
    let (drake, mpc) = (answers(), mayne());
    let directions = drake.values("tube.directions");
    for (i, d) in directions.chunks(2).enumerate() {
        let reach = mpc.error_reach(&Vector2::new(d[0], d[1]));
        // The solver of the linear programs is good to about 1e-9.
        close(reach, drake.values("tube.reach")[i], 1e-7, "reach");
        let excess = reach / drake.values("tube.smallest")[i];
        assert!((1.0 - 1e-7..=1.01 + 1e-7).contains(&excess), "{excess}");
    }
}

#[test]
fn plans_agree_with_those_of_drake() {
    let (drake, mpc) = (answers(), mayne());
    let starts = drake.values("tube.starts");
    let mut worst = 0.0_f64;
    for (x, plan) in starts.chunks(2).zip(drake.values("tube.plans").chunks(13)) {
        let ours = mpc.plan(&Vector2::new(x[0], x[1])).unwrap();
        // Clarabel stops at 1e-8 of the cost, which is the square of what it means for the inputs. They cost little (0.01), so a
        // small error of the cost leaves them more room.
        assert!(
            (ours.cost - plan[0]).abs() < 1e-5 * (1.0 + plan[0]),
            "{} {}",
            ours.cost,
            plan[0]
        );
        let inputs = ours
            .inputs
            .iter()
            .zip(&plan[4..])
            .map(|(u, v)| (u[0] - v).abs());
        let command = (ours.command[0] - plan[1]).abs();
        worst = inputs.fold(worst.max(command), f64::max);
    }
    println!("inputs of tube plans: {worst:.1e}");
    assert!(worst < 1e-3, "{worst}");
    for (x, possible) in drake
        .values("tube.grid")
        .chunks(2)
        .zip(drake.values("tube.possible"))
    {
        let is_possible = mpc.plan(&Vector2::new(x[0], x[1])).is_ok();
        assert_eq!(is_possible, *possible > 0.5, "{x:?}");
    }
}

#[test]
fn no_disturbance_leaves_the_tube() {
    let mpc = mayne();
    let closed = Matrix2::new(1.0, 1.0, 0.0, 1.0) - Vector2::new(0.5, 1.0) * mpc.gain();
    // In the plane, the sides of a sum of polygons are those of its terms, so this list describes the tube exactly.
    let back = closed.try_inverse().unwrap().transpose();
    let mut sides = Vec::new();
    let mut turn = Matrix2::identity();
    for _ in 0..6 {
        for axis in [Vector2::x(), Vector2::y()] {
            let side = (turn * axis).normalize();
            sides.push((side, mpc.error_reach(&side)));
        }
        turn = back * turn;
    }
    let mut rng = StdRng::seed_from_u64(2);
    let mut closest = f64::INFINITY;
    let mut check = |e: &Vector2<f64>| {
        for (side, reach) in &sides {
            closest = closest.min((reach - side.dot(e).abs()) / reach);
        }
    };
    let mut e = Vector2::zeros();
    for _ in 0..2_000_000 {
        e = closed * e + Vector2::from_fn(|_, _| rng.random_range(-0.1..=0.1));
        check(&e);
    }
    // The worst one for each side: always the corner that takes it farther, looking ahead.
    for (side, _) in sides.clone() {
        let mut e = Vector2::zeros();
        for left in (0..200).rev() {
            let later = closed.pow(left).transpose() * side;
            e = closed * e + later.map(|d| 0.1 * d.signum());
            check(&e);
        }
    }
    println!("closest to the edge of the tube: {closest:.4}");
    assert!(closest > -1e-9, "{closest}");
    assert!(
        closest < 0.011,
        "the tube is larger than it says: {closest}"
    );
}

#[test]
fn limits_hold_whatever_happens() {
    let mpc = mayne();
    let (a, b) = (Matrix2::new(1.0, 1.0, 0.0, 1.0), Vector2::new(0.5, 1.0));
    let mut rng = StdRng::seed_from_u64(3);
    let mut most = 0.0_f64;
    for run in 0..12 {
        let mut x = Vector2::new(-6.0, -1.5);
        for k in 0..15 {
            let plan = mpc
                .plan(&x)
                .unwrap_or_else(|e| panic!("run {run}, step {k}, {x}: {e}"));
            let u = plan.command[0];
            assert!(
                u.abs() <= 1.0 + 1e-8 && x[1] <= 2.0 + 1e-8 && x[0].abs() <= 10.0,
                "{x} {u}"
            );
            most = most.max(x[1]);
            let w = match run {
                // Always toward the limit of the velocity, then corners at random, then anything.
                0 => Vector2::new(0.1, 0.1),
                1..6 => Vector2::from_fn(|_, _| if rng.random::<bool>() { 0.1 } else { -0.1 }),
                _ => Vector2::from_fn(|_, _| rng.random_range(-0.1..=0.1)),
            };
            x = a * x + b * u + w;
        }
    }
    assert!(most > 1.7, "it never came close to a limit: {most}");
}

// ---------------------------------------------------------------- stochastic

const H: f64 = 0.1;

/// The bistable system of the notes, `x[n+1] = x + h (x − x³ + σ w)`.
fn bistable(count: usize, h: f64, sigma: f64) -> Chain<1> {
    let cells = Cells::new(Vector1::new(-2.2), Vector1::new(2.2), [count]);
    let step = |x: &Vector1<f64>| x + (x - x.map(|x| x.powi(3))) * h;
    Chain::new(cells, step, Vector1::new(sigma), Edge::Keep)
}

#[test]
fn a_linear_system_settles_at_its_gaussian() {
    // x[n+1] = a x + w has the variance σ² / (1 − a²).
    let (a, sigma) = (0.9, 0.2);
    let spread = f64::sqrt(sigma * sigma / (1.0 - a * a));
    let off = |count| {
        let cells = Cells::new(Vector1::new(-4.0), Vector1::new(4.0), [count]);
        let chain = Chain::new(cells, |x| x * a, Vector1::new(sigma), Edge::Keep);
        let p = chain.stationary().unwrap();
        (0..count)
            .map(|i| {
                let z = cells.center(i)[0] / spread;
                let density = (-0.5 * z * z).exp() / (spread * (2.0 * PI).sqrt());
                (p[i] / cells.volume() - density).abs()
            })
            .fold(0.0, f64::max)
    };
    let (coarse, fine) = (off(100), off(400));
    println!("Gaussian: {coarse:.1e} with 100 cells, {fine:.1e} with 400");
    // The error falls with the square of the size of a cell.
    assert!(coarse < 2e-2 && fine < 1.5e-3 && (12.0..20.0).contains(&(coarse / fine)));
}

#[test]
fn two_valleys_fill_up_as_a_finer_method_says() {
    let drake = answers();
    let chain = bistable(1100, H, H);
    let p = chain.stationary().unwrap();
    for (at, density) in drake
        .values("bistable.at")
        .iter()
        .zip(drake.values("bistable.density"))
    {
        // Between the centers of two cells.
        let place = (at + 2.2) / chain.cells().volume() - 0.5;
        let (k, part) = (place.floor() as usize, place.fract());
        let ours = (p[k] * (1.0 - part) + p[k + 1] * part) / chain.cells().volume();
        assert!(
            (ours - density).abs() < 2e-3 * (0.05 + density),
            "{at}: {ours} {density}"
        );
    }
    let to_zero = chain.ending(|x| x[0] > 0.0).time_to_leave().unwrap();
    let start = 0.5 * (to_zero[299] + to_zero[300]);
    assert!((chain.cells().center(299)[0] + chain.cells().center(300)[0] + 2.0).abs() < 1e-12);
    close(start, drake.value("bistable.passage"), 2e-3, "passage");
}

#[test]
fn slow_flows_settle_in_detailed_balance() {
    // For dx = −U' dt + σ dW, the density is exp(−2 U / σ²) up to a constant. A finite step is off in proportion to it.
    let sigma = 0.7_f64;
    let off = |h: f64, count| {
        let chain = bistable(count, h, sigma * h.sqrt());
        let p = chain.stationary().unwrap();
        let wanted = DVector::from_fn(count, |i, _| {
            let x = chain.cells().center(i)[0];
            (-2.0 * (0.25 * x.powi(4) - 0.5 * x * x) / (sigma * sigma)).exp()
        });
        let wanted = &wanted / wanted.sum();
        (p - wanted).abs().sum()
    };
    let (long, short) = (off(0.04, 300), off(0.01, 600));
    println!("detailed balance: {long:.1e} at 0.04 s, {short:.1e} at 0.01 s");
    assert!(
        short < 0.01 && (3.0..5.0).contains(&(long / short)),
        "{long} {short}"
    );
}

#[test]
fn chaos_settles_at_the_arcsine_law() {
    // The density is infinite at both ends, so the error only falls with the root of the size of a cell.
    let off = |count| {
        let cells = Cells::new(Vector1::new(0.0), Vector1::new(1.0), [count]);
        let step = |x: &Vector1<f64>| x.map(|x| 4.0 * x * (1.0 - x));
        let chain = Chain::with_starts(cells, step, Vector1::zeros(), Edge::Keep, 50);
        let p = chain.stationary().unwrap();
        let mut sum = 0.0;
        (0..count)
            .map(|i| {
                sum += p[i];
                (sum - 2.0 / PI * ((i as f64 + 1.0) / count as f64).min(1.0).sqrt().asin()).abs()
            })
            .fold(0.0, f64::max)
    };
    let (coarse, fine) = (off(100), off(900));
    println!("arcsine law: {coarse:.1e} with 100 cells, {fine:.1e} with 900");
    assert!(
        fine < 0.02 && (2.5..3.5).contains(&(coarse / fine)),
        "{coarse} {fine}"
    );
}

#[test]
fn failures_are_as_rare_as_a_finer_method_says() {
    let drake = answers();
    let cells = Cells::new(Vector1::new(-1.5), Vector1::new(1.5), [600]);
    let step = |x: &Vector1<f64>| x + (x.map(|x| x.powi(3)) - x) * H;
    let sigmas = drake.values("valley.sigma");
    for (sigma, rate) in sigmas.iter().zip(drake.values("valley.rates")) {
        let chain = Chain::new(cells, step, Vector1::new(H * sigma), Edge::Lose);
        let slow = chain.metastable().unwrap();
        // The error grows with the square of (size of a cell / noise), and more for rare failures.
        close(slow.rate, *rate, 5e-3, "rate");
        // From the middle of the valley, the mean time is close to 1 / rate.
        let time = chain.time_to_leave().unwrap()[300];
        assert!((time * slow.rate - 1.0).abs() < 0.1, "{time}");
    }
    // Far beyond what 1 − λ can hold in 64 bits. The reference has 50 digits.
    let rare = |count| {
        let cells = Cells::new(Vector1::new(-1.5), Vector1::new(1.5), [count]);
        let chain = Chain::new(cells, step, Vector1::new(H * 0.3), Edge::Lose);
        chain.metastable().unwrap().rate / drake.value("valley.rare") - 1.0
    };
    let (coarse, fine) = (rare(300), rare(600));
    println!("rare: off by {coarse:.3} with 300 cells, {fine:.3} with 600");
    assert!(
        fine < 0.15 && (3.5..6.0).contains(&(coarse / fine)),
        "{coarse} {fine}"
    );
}

// ---------------------------------------------------------------- output feedback

fn encoders() -> (Balance<4, 1, 2>, Cost<4, 1>) {
    let q = SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0));
    let cost = Cost::new(q, Matrix1::new(1.0));
    let balance = Balance::new(
        &Acrobot::default(),
        Matrix2x4::identity(),
        (Vector4::new(PI, 0.0, 0.0, 0.0), Vector1::zeros()),
        &cost,
        (SMatrix::identity(), Matrix2::identity() * 0.1),
    );
    (balance.unwrap(), cost)
}

#[test]
fn an_acrobot_with_encoders_balances_like_that_of_drake() {
    let drake = answers();
    let (balance, _) = encoders();
    assert!(gap(&balance.gain, &drake.matrix("encoders.gain")) < 1e-8);
    assert!(gap(&balance.observer, &drake.matrix("encoders.observer")) < 1e-8);

    let start = Vector4::new(PI + 0.1, -0.1, 0.0, 0.0);
    let acrobot = Acrobot::default();
    let from = (start, balance.state);
    let (x, e) = balance.simulate(&acrobot, &acrobot, from, 1e-3, 5000);
    let mut worst = 0.0_f64;
    for (k, both) in [200, 500, 1000, 2000, 5000]
        .into_iter()
        .zip(drake.values("encoders.states").chunks(8))
    {
        worst = worst.max((x[k] - Vector4::from_column_slice(&both[..4])).amax());
        worst = worst.max((e[k] - Vector4::from_column_slice(&both[4..])).amax());
    }
    println!("encoders: {worst:.1e}");
    // Drake takes third-order steps of 1 ms, this one fourth-order steps.
    assert!(worst < 1e-5, "{worst}");
    // An observer with straight lines gives up from there, and works from a third of it.
    let line = balance.linear();
    let (x, _) = balance.simulate(&acrobot, &line, from, 1e-3, 5000);
    assert!((x[5000] - balance.state).amax() > 1.0);
    let near = (balance.state + (start - balance.state) / 3.0, balance.state);
    let (x, _) = balance.simulate(&acrobot, &line, near, 1e-3, 10_000);
    assert!((x[10_000] - balance.state).amax() < 1e-3);
}

#[test]
fn the_two_designs_do_not_disturb_each_other() {
    let (balance, _) = encoders();
    let mut ours: Vec<f64> = balance.poles().iter().map(|p| p.re).collect();
    let mut apart: Vec<f64> = (balance.a - balance.b * balance.gain)
        .complex_eigenvalues()
        .iter()
        .chain(&(balance.a - balance.observer * balance.c).complex_eigenvalues())
        .map(|p| p.re)
        .collect();
    ours.sort_by(f64::total_cmp);
    apart.sort_by(f64::total_cmp);
    for (a, b) in ours.iter().zip(&apart) {
        assert!((a - b).abs() < 1e-6 && *a < 0.0, "{a} {b}");
    }
}

fn balance_on_chip<T: Real>(dt: f64) -> f64 {
    let (balance, cost) = encoders();
    let mut chip = balance
        .on_chip::<T>(&cost, &(SMatrix::identity() * 0.01), dt)
        .unwrap();
    let acrobot = Acrobot::default();
    let narrow = |x: f64| skeg::real::real::<T>(x);
    let mut x = Vector4::new(PI + 0.03, -0.03, 0.0, 0.0);
    for k in 0..(10.0 / dt) as usize {
        let y = balance.c * (x - balance.state);
        let time = Elapsed::seconds(narrow(if k == 0 { 0.0 } else { dt }));
        let u = chip.step(&y.map(narrow), time).unwrap().command[0];
        let u = Vector1::new(nalgebra::try_convert::<T, f64>(u).unwrap());
        for _ in 0..10 {
            x = acrobot.step(&x, &u, dt / 10.0);
        }
    }
    (x - balance.state).amax()
}

#[test]
fn the_design_runs_on_a_chip() {
    let (single, double) = (balance_on_chip::<f32>(0.01), balance_on_chip::<f64>(0.01));
    println!("on chip after 10 s: {single:.1e} in f32, {double:.1e} in f64");
    assert!(double < 1e-3 && single < 1e-3, "{single} {double}");
}

#[test]
fn static_feedback_has_two_separate_answers() {
    let drake = answers();
    let problem = Static {
        a: Matrix3::new(0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        b: Vector3::new(1.0, 0.0, 0.0),
        c: Matrix1x3::new(1.0, 1.0, 3.0),
        cost: Cost::new(Matrix3::identity(), Matrix1::new(1.0)),
        start: Matrix3::identity(),
    };
    let cost = |k| problem.cost(&Matrix1::new(k));
    for (i, edge) in drake.values("static.edges").iter().enumerate() {
        // Good is above the first edge, below the second, and above the third.
        let inward = if i == 1 { -1e-3 } else { 1e-3 };
        assert!(cost(edge + inward).is_finite() && cost(edge - inward).is_infinite());
    }
    let best = drake
        .values("static.gains")
        .iter()
        .zip(drake.values("static.costs"));
    for (start, (gain, lowest)) in [0.95, 2.1].into_iter().zip(best) {
        let found = problem.descend(&Matrix1::new(start), 1e-9, 1000).unwrap();
        // A search without slopes finds the lowest point to about the root of the precision.
        close(found[0], *gain, 1e-6, "static gain");
        close(problem.cost(&found), *lowest, 1e-10, "static cost");
    }
    assert!(problem.descend(&Matrix1::new(1.5), 1e-9, 1000).is_none());
}

/// A motor that trembles in proportion to its force.
struct Tremble(f64);

impl Noise<2, 1, 1> for Tremble {
    fn channels<S: Real, T: Number<S>>(
        &self,
        _: &SVector<T, 2>,
        u: &SVector<T, 1>,
    ) -> SMatrix<T, 2, 1> {
        Vector2::new(T::zero(), u[0] * T::constant(self.0))
    }
}

#[test]
fn a_trembling_motor_gets_the_best_plan_of_all() {
    let drake = answers();
    let task = NoisyTask {
        system: DoubleIntegrator,
        noise: Tremble(1.5),
        cost: Cost::new(Matrix2::identity(), Matrix1::new(0.1)),
        end: Matrix2::identity() * 10.0,
        goal: Vector2::zeros(),
        dt: 0.25,
    };
    let start = Vector2::new(1.0, 0.0);
    let spread = Matrix2::from_diagonal(&Vector2::new(0.01, 0.04));
    let plan = task.plan(&start, &spread, &[Vector1::zeros(); 8]);
    close(plan.cost, drake.value("tremble.cost"), 1e-9, "iLQG cost");
    let inputs = plan.inputs.iter().zip(drake.values("tremble.inputs"));
    let gains = plan
        .gains
        .iter()
        .flatten()
        .zip(drake.values("tremble.gains"));
    for (ours, other) in inputs
        .map(|(a, b)| (a[0], b))
        .chain(gains.map(|(a, b)| (*a, b)))
    {
        assert!((ours - other).abs() < 1e-4, "{ours} {other}");
    }

    // On average over many runs, it costs what it says.
    let mut rng = StdRng::seed_from_u64(4);
    let runs = 100_000;
    let mut sum = 0.0;
    for _ in 0..runs {
        let mut x = start + Vector2::new(0.1 * normal(&mut rng), 0.2 * normal(&mut rng));
        for k in 0..8 {
            let u = plan.inputs[k] - plan.gains[k] * (x - plan.states[k]);
            sum += 0.25 * (x.norm_squared() + 0.1 * u[0] * u[0]);
            x = DoubleIntegrator.step(&x, &u, 0.25);
            x[1] += 1.5 * 0.5 * u[0] * normal(&mut rng);
        }
        sum += 10.0 * x.norm_squared();
    }
    close(sum / f64::from(runs), plan.cost, 0.02, "iLQG Monte Carlo");
}

// ---------------------------------------------------------------- identify

/// What Drake recorded for a mechanism, with noise.
fn recording<const D: usize>(name: &str, motor: usize, noise: f64, rng: &mut StdRng) -> Record<D> {
    let drake = answers();
    let mut trembling = |x: f64| x + noise * normal(rng);
    let states = drake.values(&format!("{name}.x"));
    Record {
        dt: 0.02,
        q: states
            .chunks(2 * D)
            .map(|x| SVector::from_fn(|i, _| trembling(x[i])))
            .collect(),
        v: states
            .chunks(2 * D)
            .map(|x| SVector::from_fn(|i, _| trembling(x[D + i])))
            .collect(),
        u: drake
            .values(&format!("{name}.u"))
            .iter()
            .map(|u| SVector::from_fn(|i, _| if i == motor { *u } else { 0.0 }))
            .collect(),
    }
}

fn cut<const D: usize>(record: &Record<D>, length: usize) -> Vec<Record<D>> {
    let parts = record.q.chunks(length).zip(record.v.chunks(length));
    parts
        .zip(record.u.chunks(length))
        .map(|((q, v), u)| Record {
            dt: record.dt,
            q: q.to_vec(),
            v: v.to_vec(),
            u: u.to_vec(),
        })
        .collect()
}

/// How far off each parameter is, in standard deviations.
fn surprise<const P: usize>(fit: &Fit<P>, truth: &SVector<f64, P>) -> f64 {
    (fit.parameters - truth)
        .component_div(&fit.deviation)
        .amax()
}

#[test]
fn simulations_of_drake_give_the_parameters_back() {
    let mut rng = StdRng::seed_from_u64(5);
    let off =
        |fit: &Fit<3>, truth: Vector3<f64>| (fit.parameters - truth).component_div(&truth).amax();

    // Without noise, only the steps of the simulation are left: 0.02 s, fourth order.
    let cart = Vector3::new(11.0, 0.5, 0.25);
    let exact = recording::<2>("cart0", 0, 0.0, &mut rng);
    let guess = Vector3::new(8.0, 0.7, 0.3);
    let found = refine(
        &CartPoleForces::default(),
        &cut(&exact, 50),
        &guess,
        (1.0, 1.0),
    )
    .unwrap();
    println!("cart-pole, exact data: {:.1e}", off(&found, cart));
    assert!(off(&found, cart) < 1e-4, "{found:?}");

    let pendulum = Vector3::new(0.25, 0.1, 0.5 * 9.81);
    let exact = recording::<1>("pendulum0", 0, 0.0, &mut rng);
    let guess = Vector3::new(0.4, 0.2, 3.0);
    let found = refine(&PendulumForces, &cut(&exact, 50), &guess, (1.0, 1.0)).unwrap();
    println!("pendulum, exact data: {:.1e}", off(&found, pendulum));
    assert!(off(&found, pendulum) < 1e-4, "{found:?}");
}

#[test]
fn noise_costs_no_more_than_it_has_to() {
    let mut rng = StdRng::seed_from_u64(6);
    let noise = 0.01;
    let truth = Vector3::new(11.0, 0.5, 0.25);
    let model = CartPoleForces::default();
    let records: Vec<_> = (0..3)
        .map(|i| recording::<2>(&format!("cart{i}"), 0, noise, &mut rng))
        .collect();
    let rows: Vec<_> = records
        .iter()
        .flat_map(|r| force_rows(&model, r, 4))
        .collect();
    let forces = fit(&rows).unwrap();
    let rows: Vec<_> = records
        .iter()
        .flat_map(|r| energy_rows(&model, r, 25))
        .collect();
    let energy = fit(&rows).unwrap();
    let off = |p: &Vector3<f64>| (p - truth).component_div(&truth).amax();
    println!(
        "cart-pole with noise: forces {:.1e}, energy {:.1e}",
        off(&forces.parameters),
        off(&energy.parameters)
    );
    assert!(off(&forces.parameters) < 0.15 && off(&energy.parameters) < 0.15);

    let short: Vec<_> = records.iter().flat_map(|r| cut(r, 50)).collect();
    let best = refine(&model, &short, &forces.parameters, (noise, noise)).unwrap();
    println!(
        "simulation error {:.1e}, {:.1} sigma, residual {:.3}",
        off(&best.parameters),
        surprise(&best, &truth),
        best.residual
    );
    // The residual is 1 give or take 1 / √(2 · 1800), and the largest of three errors below 3.5 sigma in 999 of 1000 cases.
    assert!((best.residual - 1.0).abs() < 0.05, "{}", best.residual);
    assert!(surprise(&best, &truth) < 3.5, "{best:?}");
    assert!(off(&best.parameters) < 0.01, "{best:?}");
}

#[test]
fn the_arm_of_drake_shows_its_seven_parameters() {
    let mut rng = StdRng::seed_from_u64(7);
    let truth = TwoLinkForces::parameters(&Acrobot::default());
    let record = recording::<2>("arm", 1, 1e-4, &mut rng);
    let guess = fit(&energy_rows(&TwoLinkForces, &record, 10))
        .unwrap()
        .parameters;
    let best = refine(&TwoLinkForces, &cut(&record, 30), &guess, (1e-4, 1e-4)).unwrap();
    println!(
        "arm: {:.1} sigma, {}",
        surprise(&best, &truth),
        best.parameters.transpose()
    );
    // Drake and this simulation differ by about as much as the noise here, so allow for that.
    assert!(
        (best.parameters - truth).component_div(&truth).amax() < 0.01,
        "{best:?}"
    );
}

#[test]
fn a_running_pendulum_is_identified_on_the_way() {
    let mut rng = StdRng::seed_from_u64(8);
    let record = recording::<1>("pendulum1", 0, 0.0, &mut rng);
    let rows = force_rows(&PendulumForces, &record, 2);
    let whole = fit(&rows).unwrap().parameters;
    let mut online = Recursive::new(Vector3::zeros(), Vector3::repeat(1e6_f32), 1e5);
    for (row, u) in &rows {
        online.update(&row.cast::<f32>(), u[0] as f32).unwrap();
    }
    let gap = (online.parameters().cast::<f64>() - whole)
        .component_div(&whole)
        .amax();
    println!("recursive in f32 against all at once: {gap:.1e}");
    assert!(gap < 1e-2, "{gap}");
}

fn wanted(t: f64) -> [Vector2<f64>; 3] {
    let ((s1, c1), (s2, c2)) = ((1.3 * t).sin_cos(), (2.1 * t).sin_cos());
    [
        Vector2::new(s1, 0.7 * s2),
        Vector2::new(1.3 * c1, 0.7 * 2.1 * c2),
        Vector2::new(-1.69 * s1, -0.7 * 2.1 * 2.1 * s2),
    ]
}

/// The first joint of [`wanted`] is a sine wave, for which inertia and gravity look much alike. This one tells them apart.
fn richer(t: f64) -> [Vector2<f64>; 3] {
    let [q, v, a] = wanted(t);
    let (s, c) = (3.1 * t).sin_cos();
    let more = |x: f64| Vector2::new(0.5 * x, 0.0);
    [q + more(s), v + more(3.1 * c), a - more(3.1 * 3.1 * s)]
}

/// The arm with both motors, from the reference's start. Gives the state and the parameters at each step.
fn adapt<T: Real>(
    motion: fn(f64) -> [Vector2<f64>; 3],

    rate: f64,
    dt: f64,
    steps: usize,
) -> Vec<(Vector2<f64>, Vector2<f64>, SVector<f64, 7>)> {
    let truth = TwoLinkForces::parameters(&Acrobot::default());
    let narrow = |x: f64| skeg::real::real::<T>(x);
    let wide = |x: T| nalgebra::try_convert::<T, f64>(x).unwrap();
    let mut control = Adaptive::new(
        TwoLinkForces,
        (truth * 0.3).map(narrow),
        narrow(4.0),
        Vector2::repeat(narrow(5.0)),
        SVector::repeat(narrow(rate)),
    );
    let (mut q, mut v) = (Vector2::new(0.3, -0.2), Vector2::zeros());
    let mut path = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        path.push((q, v, control.parameters().map(wide)));
        let [wanted_q, wanted_v, wanted_a] = motion(k as f64 * dt).map(|x| x.map(narrow));
        let input = Tracking {
            q: q.map(narrow),
            v: v.map(narrow),
            wanted_q,
            wanted_v,
            wanted_a,
        };
        let time = Elapsed::seconds(narrow(if k == 0 { 0.0 } else { dt }));
        let u = control.step(&input, time).unwrap().map(wide);
        // A step of the arm: Runge-Kutta on (q, v).
        let x = Vector4::new(q[0], q[1], v[0], v[1]);
        let rates = |x: &Vector4<f64>| {
            let (q, v) = (Vector2::new(x[0], x[1]), Vector2::new(x[2], x[3]));
            let a = TwoLinkForces.accelerations::<f64, f64>(&truth, &q, &v, &u);
            Vector4::new(v[0], v[1], a[0], a[1])
        };
        let x = skeg::sim::rk4(rates, &x, dt);
        (q, v) = (Vector2::new(x[0], x[1]), Vector2::new(x[2], x[3]));
    }
    path
}

/// The largest errors from 1 to 3 s and from 198 to 200 s, for a richer motion and faster adaptation.
fn errors<T: Real>(dt: f64) -> [f64; 2] {
    let second = (1.0 / dt) as usize;
    let path = adapt::<T>(richer, 10.0, dt, 200 * second);
    let error = |k: usize| (path[k].0 - richer(k as f64 * dt)[0]).amax();
    [second..3 * second, 198 * second..200 * second]
        .map(|range| range.map(error).fold(0.0, f64::max))
}

#[test]
fn adaptation_follows_the_equations_and_then_the_motion() {
    let drake = answers();
    let off = |dt: f64| {
        let path = adapt::<f64>(wanted, 3.0, dt, (5.0 / dt).round() as usize);
        let times = drake.values("adaptive.times").iter();
        times
            .zip(drake.values("adaptive.states").chunks(11))
            .map(|(t, x)| {
                let (q, v, p) = &path[(t / dt).round() as usize];
                let ours = q.iter().chain(v.iter()).chain(p.iter());
                ours.zip(x).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
            })
            .fold(0.0, f64::max)
    };
    // The controller holds its command for a step, so it is off in proportion to it.
    let (long, short) = (off(2e-3), off(1e-3));
    println!("adaptive: {long:.1e} at 2 ms, {short:.1e} at 1 ms");
    assert!(
        short < 0.05 && (1.8..2.2).contains(&(long / short)),
        "{long} {short}"
    );

    let ([early, late], [_, slower]) = (errors::<f64>(5e-4), errors::<f64>(1e-3));
    let [_, single] = errors::<f32>(1e-3);
    println!(
        "adaptive: error {early:.1e} at first, {late:.1e} after 200 s, {slower:.1e} at 1 ms, {single:.1e} in f32"
    );
    assert!(late < 2e-3 * early, "{early} {late}");
    // What is left comes from holding the command, and f32 adds nothing to it.
    assert!(late < 0.7 * slower && (single / slower - 1.0).abs() < 0.05);
}

#[test]
fn nonsense_changes_nothing() {
    let guess = Vector3::repeat(1.0_f32);
    let mut control = Adaptive::new(PendulumForces, guess, 1.0, Vector1::new(1.0), guess)
        .with_limits(Vector3::zeros(), Vector3::repeat(2.0));
    let one = Vector1::new(1.0);
    let good = Tracking {
        q: one,
        v: one,
        wanted_q: one,
        wanted_v: one,
        wanted_a: one,
    };
    let mut bad = good;
    bad.q[0] = f32::NAN;
    assert!(control.step(&bad, Elapsed::seconds(0.1)).is_none());
    bad.q[0] = f32::INFINITY;
    assert!(control.step(&bad, Elapsed::seconds(0.1)).is_none());
    assert!(control.step(&good, Elapsed::seconds(-1.0)).is_none());
    assert_eq!(control.state(), guess);
    let far = Tracking {
        v: one * 50.0,
        ..good
    };
    assert!(control.step(&far, Elapsed::seconds(1.0)).is_some());
    let kept = control.state();
    assert!(kept.iter().all(|p| (0.0..=2.0).contains(p)), "{kept}");
}

#[test]
fn a_rehearsal_is_a_least_squares_problem() {
    let drake = answers();
    let pairs = |name: &str| -> Vec<Vector2<f64>> {
        drake
            .values(name)
            .chunks(2)
            .map(Vector2::from_column_slice)
            .collect()
    };
    let rehearsal = Rehearsal {
        wanted: pairs("rehearsal.wanted"),
        error: Matrix2::from_diagonal(&Vector2::new(3.0, 0.5)),
        change: Matrix1::new(0.2),
        dt: 0.1,
    };
    let inputs: Vec<_> = drake
        .values("rehearsal.inputs")
        .iter()
        .map(|u| Vector1::new(*u))
        .collect();
    let next = rehearsal
        .improve(&Pendulum::default(), &pairs("rehearsal.states"), &inputs)
        .unwrap();
    let gap = next
        .iter()
        .zip(drake.values("rehearsal.next"))
        .map(|(a, b)| (a[0] - b).abs())
        .fold(0.0, f64::max);
    println!("rehearsal: {gap:.1e}");
    assert!(gap < 1e-10, "{gap}");
}

#[test]
fn rehearsing_beats_a_wrong_model() {
    // The model has a pendulum of 0.7 kg without friction. The real one has 1 kg.
    let (real, model) = (
        Pendulum::default(),
        Pendulum {
            mass: 0.7,
            damping: 0.0,
            ..Pendulum::default()
        },
    );
    let (steps, dt) = (60, 0.05);
    let run = |inputs: &[Vector1<f64>]| {
        real.simulate(&Vector2::zeros(), dt, steps, |t, _| {
            inputs[(t / dt).round() as usize]
        })
    };
    let push: Vec<_> = (0..steps)
        .map(|k| Vector1::new(2.0 * (0.25 * k as f64).sin()))
        .collect();
    let rehearsal = Rehearsal {
        wanted: run(&push),
        error: Matrix2::identity(),
        change: Matrix1::new(0.01),
        dt,
    };
    let mut inputs = vec![Vector1::zeros(); steps];
    let mut errors = Vec::new();
    for _ in 0..25 {
        let states = run(&inputs);
        let off = states
            .iter()
            .zip(&rehearsal.wanted)
            .map(|(a, b)| (a - b).norm_squared())
            .sum::<f64>();
        errors.push((off / steps as f64).sqrt());
        inputs = rehearsal.improve(&model, &states, &inputs).unwrap();
    }
    println!(
        "rehearsal errors: {:.1e} at first, {:.1e} at last",
        errors[0], errors[24]
    );
    assert!(errors[24] < 1e-3 * errors[0], "{errors:?}");
}
