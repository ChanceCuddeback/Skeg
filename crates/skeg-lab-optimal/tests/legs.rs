//! Walking, running, limit cycles and the zero-moment point against Drake and SciPy.
//!
//! Both sides integrate with errors of about 1e-12 per step, so states agree to about 1e-10 unless a system is
//! sensitive. Derivatives that the reference has from small differences are good to 1e-6 or so.

mod common;

use common::Reference;
use skeg_lab_optimal::{
    hybrid::{
        Cycle, Ending, InMode, Precision, Run, Section, find_cycle, multipliers, return_map,
        simulate,
    },
    skeg::nalgebra::{Matrix1, SMatrix, SVector, Vector1, Vector2, Vector4},
    systems::{Pendulum, System, VanDerPol},
    transverse::OrbitLqr,
    walking::{CompassGait, RimlessWheel, Slip},
    zmp::{Preview, ZmpPlanner, ZmpReference},
};

fn reference() -> Reference {
    Reference::new(include_str!("reference/legs.txt"))
}

fn precise() -> Precision {
    Precision {
        tolerance: 1e-13,
        max_step: 0.005,
        ..Precision::default()
    }
}

/// Row `i` of values that were written row by row.
fn row<const N: usize>(values: &[f64], i: usize) -> SVector<f64, N> {
    SVector::from_column_slice(&values[i * N..][..N])
}

fn other_walker() -> CompassGait {
    CompassGait {
        hip: 8.0,
        leg: 3.0,
        length: 0.9,
        center: 0.35,
        slope: 0.07,
        gravity: 9.0,
    }
}

#[test]
fn walkers_move_and_land_like_those_of_drake() {
    let drake = reference();
    for (name, walker) in [
        ("compass", CompassGait::default()),
        ("other", other_walker()),
    ] {
        for i in 0..3 {
            let u = Vector1::new(drake.value(&format!("{name}{i}.u")));
            let within = InMode {
                system: &walker,
                mode: 0,
            };
            let rates = within.f(&drake.vector(&format!("{name}{i}.x")), &u);
            let gap = (rates - drake.vector(&format!("{name}{i}.rates"))).amax();
            assert!(gap < 1e-11 * (1.0 + rates.amax()), "{name}{i}: {gap}");

            let before = drake.vector(&format!("{name}{i}.before"));
            let run = simulate(&walker, &precise(), 0, before, 2e-3, |_| u);
            assert_eq!(run.events.len(), 1);
            let gap = (run.state - drake.vector(&format!("{name}{i}.after"))).amax();
            assert!(gap < 1e-10, "{name}{i}: {gap}");
        }
    }
}

/// How far the standing foot has moved down the slope until `time`.
fn walked(walker: &CompassGait, run: &Run<4, 1>, time: f64) -> f64 {
    let before = run.events.iter().take_while(|e| e.time <= time);
    before.map(|e| walker.stride(&e.before)).sum()
}

#[test]
fn a_compass_gait_walks_as_in_drake() {
    let drake = reference();
    let walker = CompassGait::default();
    for (name, torque, count) in [("walk", 0.0, 11), ("pushed_walk", 0.4, 4)] {
        let feet = drake.values(&format!("{name}.feet"));
        let seconds = 0.5 * feet.len() as f64;
        let start = Vector4::new(0.0, 0.0, 0.4, -2.0);
        let run = simulate(&walker, &precise(), 0, start, seconds, |_| {
            Vector1::new(torque)
        });
        assert_eq!(run.events.len(), count, "{name}");
        for (i, foot) in feet.iter().enumerate() {
            let time = 0.5 * (i + 1) as f64;
            let (_, state) = run.at(time).expect("inside");
            let gap = (state - row::<4>(drake.values(&format!("{name}.states")), i)).amax();
            assert!(gap < 1e-9, "{name} at {time}: {gap}");
            assert!(
                (walked(&walker, &run, time) - foot).abs() < 1e-9,
                "{name} at {time}"
            );
        }
    }
}

fn compass_cycle() -> (CompassGait, Cycle<4, 1>) {
    let walker = CompassGait::default();
    let guess = Vector4::new(-0.22, 0.32, 1.1, 0.35);
    let cycle = find_cycle(&walker, &precise(), 0, &guess, &Vector1::zeros(), 3.0).expect("close");
    (walker, cycle)
}

#[test]
fn a_compass_gait_repeats_as_in_drake() {
    let drake = reference();
    let (walker, cycle) = compass_cycle();
    assert!((cycle.seconds() - drake.value("compass_cycle.period")).abs() < 1e-10);
    assert!((cycle.start() - drake.vector("compass_cycle.start")).amax() < 1e-10);
    // Drake's cycle starts in the middle of a step.
    let middle = drake.vector("compass_cycle.middle");
    let map = return_map(&walker, &precise(), 0, &middle, &Vector1::zeros(), 3.0).expect("walks");
    assert!((map.state - cycle.start()).amax() < 1e-10);
    // Drake's derivatives are small differences of a whole step.
    let ours = cycle.multipliers();
    for theirs in drake.values("compass_cycle.multipliers").chunks(2) {
        let gap = |v: &f64, w: &f64| (v - theirs[0]).hypot(w - theirs[1]);
        let nearest = ours.iter().map(|m| gap(&m.re, &m.im)).fold(1.0, f64::min);
        assert!(nearest < 1e-7, "{theirs:?} {ours:?}");
    }
    assert!(ours[3].norm() < 1e-9, "along the cycle");
}

#[test]
fn a_wheel_rolls_as_in_drake() {
    let drake = reference();
    for i in 0..4 {
        let wheel = RimlessWheel {
            slope: drake.value(&format!("wheel{i}.slope")),
            ..RimlessWheel::default()
        };
        let start = drake.vector(&format!("wheel{i}.start"));
        let run = simulate(&wheel, &precise(), 0, start, 4.0, |_| SVector::zeros());
        assert_eq!(run.ending, Ending::Time);
        let spacing = 2.0 * wheel.length * wheel.half_angle().sin();
        for (k, foot) in drake.values(&format!("wheel{i}.feet")).iter().enumerate() {
            let time = 0.5 * (k + 1) as f64;
            let (_, state) = run.at(time).expect("inside");
            let gap = (state - row::<2>(drake.values(&format!("wheel{i}.states")), k)).amax();
            assert!(gap < 1e-9, "{i} at {time}: {gap}");
            let steps = run.events.iter().take_while(|e| e.time <= time);
            let steps: i32 = steps
                .map(|e| if e.edge == RimlessWheel::DOWN { 1 } else { -1 })
                .sum();
            assert!(
                (spacing * f64::from(steps) - foot).abs() < 1e-9,
                "{i} at {time}"
            );
        }
    }
}

#[test]
fn a_wheel_has_the_cycle_of_the_formula() {
    let wheel = RimlessWheel::default();
    let guess = Vector2::new(wheel.after_down(), 1.5);
    let cycle = find_cycle(
        &wheel,
        &precise(),
        RimlessWheel::DOWN,
        &guess,
        &SVector::zeros(),
        9.0,
    )
    .expect("it rolls");
    let speed = wheel.rolling_speed().expect("it rolls");
    assert!((speed - reference().value("wheel_cycle.speed")).abs() < 1e-13);
    assert!((cycle.start()[1] - speed).abs() < 1e-10);
    // The period is an elliptic integral.
    assert!((cycle.seconds() - reference().value("wheel_cycle.period")).abs() < 1e-10);
    let values = cycle.multipliers();
    assert!(
        (values[0].re - wheel.multiplier()).abs() < 1e-10,
        "cos²(2α)"
    );
    assert!((values[0].re - 0.5).abs() < 1e-10, "8 spokes keep half");
    assert!(values[1].norm() < 1e-10);
}

#[test]
fn a_runner_hops_as_in_other_coordinates() {
    let scipy = reference();
    let runner = Slip::default();
    let energy = runner.scaled_energy(1.61);
    for i in 0..8 {
        let [height, angle] = row::<2>(scipy.values("hop.starts"), i).into();
        let hop = runner
            .hop(&precise(), energy, height, angle)
            .expect("it runs");
        let ours = Vector4::new(hop.height, hop.speed, hop.distance, hop.seconds);
        let gap = (ours - row::<4>(scipy.values("hop.ends"), i)).amax();
        assert!(gap < 1e-10, "{i}: {gap}");
        // SciPy's slopes are differences of order 4 with a step of 1e-4.
        let slopes = Vector2::new(hop.by_height, hop.by_angle);
        let gap = (slopes - row::<2>(scipy.values("hop.slopes"), i)).amax();
        assert!(gap < 1e-8, "{i}: {gap}");
    }
    // The two heights that repeat with 30 degrees, stable and unstable.
    for (i, stable) in [true, false].into_iter().enumerate() {
        let height = scipy.values("hop.fixed")[i];
        let hop = runner
            .hop(&precise(), energy, height, 30_f64.to_radians())
            .expect("it runs");
        assert!((hop.height - height).abs() < 1e-10);
        assert_eq!(hop.by_height.abs() < 1.0, stable);
    }
}

/// The section of the notes: through `q = 0` upward.
fn oscillator(mu: f64) -> Section<VanDerPol, 2> {
    Section {
        system: VanDerPol {
            mu,
            reversed: false,
        },
        normal: Vector2::new(-1.0, 0.0),
        offset: 0.0,
    }
}

#[test]
fn oscillators_have_the_known_period() {
    let scipy = reference();
    for (mu, name) in [(1.0, "1"), (0.2, "0.2"), (3.0, "3")] {
        let system = oscillator(mu);
        let guess = Vector2::new(0.0, 2.0);
        let cycle =
            find_cycle(&system, &precise(), 0, &guess, &Vector1::zeros(), 30.0).expect("one cycle");
        let known = |what: &str| scipy.value(&format!("oscillator{name}.{what}"));
        assert!((cycle.seconds() - known("period")).abs() < 1e-10, "{mu}");
        assert!((cycle.start()[1] - known("speed")).abs() < 1e-10, "{mu}");
        // The multiplier is the exponential of the divergence along the cycle.
        let values = cycle.multipliers();
        assert!(
            (values[0].re - known("multiplier")).abs() < 1e-10,
            "{values:?}"
        );
        if name == "1" {
            assert!((cycle.seconds() - 6.663_286_859_323_13).abs() < 1e-10);
        }
    }
}

/// Compares costs and gains at some places of a cycle, relative to the largest.
fn compare_lqr<const N: usize>(
    name: &str,
    mode: usize,
    lqr: &OrbitLqr<N, 1>,
    timed: bool,
    tolerance: f64,
) {
    let scipy = reference();
    let costs = scipy.values(&format!("{name}.costs"));
    let gains = scipy.values(&format!("{name}.gains"));
    let states = scipy.values(&format!("{name}.states"));
    let largest = |values: &[f64]| values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (i, phase) in scipy.values("phases").iter().enumerate() {
        let state = row::<N>(states, i);
        let time = phase * lqr.seconds();
        let place = if timed {
            lqr.at_time(time, &state)
        } else {
            lqr.locate(mode, &state).expect("on the cycle")
        };
        assert!((place.phase - time).abs() < 1e-4, "{name} {i}");
        assert!(place.offset.amax() < 1e-3);
        let cost = SMatrix::<f64, N, N>::from_row_slice(&costs[i * N * N..][..N * N]);
        let gap = (lqr.cost(&place) - cost).amax() / largest(costs);
        assert!(gap < tolerance, "{name} {i}: costs differ by {gap}");
        let gap = (lqr.gain(&place).transpose() - row::<N>(gains, i)).amax() / largest(gains);
        assert!(gap < tolerance, "{name} {i}: gains differ by {gap}");
    }
}

#[test]
fn feedback_across_an_oscillation_agrees_with_another_method() {
    // SciPy solves for all of S, with no cost along the cycle. Here, S has one row and column less. Both are compared at
    // samples of the table, where the only error is that of 1000 steps of order 4.
    let system = oscillator(1.0);
    let guess = Vector2::new(0.0, 2.0);
    let cycle = find_cycle(&system, &precise(), 0, &guess, &Vector1::zeros(), 30.0).expect("one");
    let (q, r) = (
        SMatrix::from_diagonal(&Vector2::new(1.0, 2.0)),
        Matrix1::new(0.5),
    );
    let across = OrbitLqr::transverse::<1>(&system, &cycle, &q, &r, 1000).expect("stable");
    compare_lqr("oscillator_across", 0, &across, false, 1e-7);
    let timed = OrbitLqr::timed(&system, &cycle, &q, &r, 1000).expect("controllable");
    compare_lqr("oscillator_timed", 0, &timed, true, 1e-7);
}

#[test]
fn feedback_makes_one_swing_of_a_pendulum_the_only_one() {
    // Without friction a pendulum swings at any height, so the multiplier across is 1.
    let system = Section {
        system: Pendulum {
            damping: 0.0,
            ..Pendulum::default()
        },
        normal: Vector2::new(1.0, 0.0),
        offset: 0.0,
    };
    let start = Vector2::new(0.0, -6.0);
    let none = Vector1::zeros();
    let cycle = find_cycle(&system, &precise(), 0, &start, &none, 9.0).expect("any swing repeats");
    assert!((cycle.seconds() - reference().value("pendulum.period")).abs() < 1e-10);
    assert!((multipliers(&cycle.map.by_state)[0].re - 1.0).abs() < 1e-8);
    let (q, r) = (
        SMatrix::from_diagonal(&Vector2::new(10.0, 1.0)),
        Matrix1::new(1.0),
    );
    let lqr = OrbitLqr::transverse::<1>(&system, &cycle, &q, &r, 1000).expect("controllable");
    compare_lqr("pendulum", 0, &lqr, false, 1e-7);
    assert!(lqr.multipliers[0].norm() < 0.2);
    // In the nonlinear simulation it goes back to the height that it should have.
    let off = Vector2::new(0.0, -5.0);
    let run = simulate(&system, &Precision::default(), 0, off, 6.0, |now| {
        lqr.by_state(0, now.state).expect("finite").0
    });
    let energy = |x: &Vector2<f64>| system.system.energy(x);
    assert!((energy(&run.state) - energy(&start)).abs() < 1e-3);
}

#[test]
fn feedback_through_impacts_agrees_with_another_method() {
    let (walker, cycle) = compass_cycle();
    let q = SMatrix::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0));
    let lqr = OrbitLqr::transverse::<3>(&walker, &cycle, &q, &Matrix1::new(1.0), 1000)
        .expect("the hip motor is enough");
    // SciPy's impact matrix is made of small differences.
    compare_lqr("compass_across", 0, &lqr, false, 1e-7);
    // Better than without a motor, and the cost falls to 0 in the nonlinear simulation, step after step.
    let free = cycle.multipliers()[0].norm();
    assert!(
        lqr.multipliers[0].norm() < 0.8 * free,
        "{:?}",
        lqr.multipliers
    );
    let push = Vector4::new(0.0, 0.0, -0.01, 0.03);
    let run = simulate(
        &walker,
        &Precision::default(),
        0,
        cycle.start() + push,
        8.0,
        |now| lqr.by_state(0, now.state).expect("finite").0,
    );
    let cost = |x: &Vector4<f64>| lqr.by_state(0, x).expect("finite").1;
    let costs: Vec<f64> = run.events.iter().map(|e| cost(&e.after)).collect();
    assert!(costs.len() >= 10);
    assert!(costs[0] < cost(&(cycle.start() + push)), "{costs:?}");
    assert!(costs[..6].windows(2).all(|c| c[1] < c[0]), "{costs:?}");
    assert!(costs[8] < 1e-6 * costs[0], "{costs:?}");
}

/// The settings, the reference, and position and velocity at the start.
fn zmp_case(name: &str) -> (ZmpPlanner, ZmpReference<2>, [Vector2<f64>; 2]) {
    let drake = reference();
    let values = |what: &str| drake.values(&format!("zmp_{name}.{what}")).to_vec();
    let settings = values("settings");
    let breaks = values("breaks");
    let coefficients = values("coefficients");
    let pieces = coefficients
        .chunks(coefficients.len() / (breaks.len() - 1))
        .map(|piece| piece.chunks(2).map(SVector::from_column_slice).collect())
        .collect();
    let planner = ZmpPlanner {
        height: settings[0],
        gravity: 9.81,
        tracking: settings[1],
        effort: settings[2],
    };
    (
        planner,
        ZmpReference::new(breaks, pieces),
        [0, 1].map(|i| row(&values("start"), i)),
    )
}

#[test]
fn plans_from_the_zero_moment_point_are_those_of_drake() {
    let drake = reference();
    for name in ["lines", "steps", "cubics"] {
        let (planner, reference, [x, v]) = zmp_case(name);
        let plan = planner.plan(&reference, x, v);
        let other = (Vector2::new(0.7, 0.1), Vector2::new(-0.3, 0.4));
        let last = reference.value(reference.end());
        for (i, &t) in drake.values("zmp.times").iter().enumerate() {
            let theirs = |what: &str| row::<2>(drake.values(&format!("zmp_{name}.{what}")), i);
            for (what, ours) in [
                ("positions", plan.position(t)),
                ("velocities", plan.velocity(t)),
                ("accelerations", plan.acceleration(t)),
                ("commands", plan.command(t, &other.0, &other.1)),
            ] {
                let gap = (ours - theirs(what)).amax();
                assert!(gap < 1e-11, "{name} {what} at {t}: {gap}");
            }
            let ours = plan.cost(t, &other.0, &other.1) - plan.cost(t, &last, &Vector2::zeros());
            let theirs = drake.values(&format!("zmp_{name}.cost_differences"))[i];
            assert!((ours - theirs).abs() < 1e-11, "{name} cost at {t}");
        }
        // What Drake's plan costs, by integrating it.
        let gap = plan.cost(0.0, &x, &v) - drake.value(&format!("zmp_{name}.cost"));
        assert!(gap.abs() < 1e-11, "{name} cost: {gap}");
    }
}

#[test]
fn preview_gains_are_those_of_least_squares() {
    let scipy = reference();
    let preview = Preview::<f64, 60>::new(&ZmpPlanner::default(), 0.02).expect("fine");
    let gap = SVector::from(preview.feedback) - scipy.vector::<2>("preview.feedback");
    assert!(gap.amax() < 1e-10, "{gap}");
    let ahead = scipy.values("preview.ahead");
    assert_eq!(ahead.len(), 59);
    for (ours, theirs) in preview.ahead.iter().zip(ahead) {
        assert!((ours - theirs).abs() < 1e-10);
    }
    // All weights on the reference together are that on the position, or it would not stay above a foot.
    let seen: f64 = ahead.iter().sum();
    let last = scipy.value("preview.last");
    assert!((seen + last - preview.feedback[0]).abs() < 1e-10);
}

/// Walks with preview in steps of 5 ms, and returns the largest distance from the plan.
fn walk_with_preview<const W: usize>(single: bool) -> f64 {
    let dt = 0.005;
    let (planner, reference, [mut x, mut v]) = zmp_case("lines");
    let plan = planner.plan(&reference, x, v);
    let (precise, small) = (
        Preview::<f64, W>::new(&planner, dt).expect("fine"),
        Preview::<f32, W>::new(&planner, dt).expect("fine"),
    );
    let mut worst = 0.0_f64;
    for k in 0..1700 {
        let t = f64::from(k) * dt;
        worst = worst.max((x - plan.position(t)).amax());
        let u = Vector2::from_fn(|axis, _| {
            let ahead = |i: usize| reference.value(t + i as f64 * dt)[axis];
            if single {
                let ahead = core::array::from_fn(|i| ahead(i) as f32);
                let u = small.command(x[axis] as f32, v[axis] as f32, &ahead);
                f64::from(u.expect("finite"))
            } else {
                let u = precise.command(x[axis], v[axis], &core::array::from_fn(ahead));
                u.expect("finite")
            }
        });
        x += v * dt + u * (0.5 * dt * dt);
        v += u * dt;
    }
    worst
}

#[test]
fn preview_control_follows_the_plan() {
    // Holding the acceleration for 5 ms costs about that much time times the speed of 0.4 m/s.
    let long = walk_with_preview::<1000>(false);
    assert!(long < 1e-3, "{long}");
    assert!(
        (walk_with_preview::<1000>(true) - long).abs() < 1e-5,
        "f32 is enough"
    );
    // Seeing only 0.1 s ahead is much worse: the center of mass leaves too late.
    assert!(walk_with_preview::<20>(false) > 0.1);
}
