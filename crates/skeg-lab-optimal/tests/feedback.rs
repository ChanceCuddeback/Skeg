//! Swing-ups, partial feedback linearization, funnels, LQR-trees and planners against Drake, SciPy and themselves.

mod common;

use core::f64::consts::PI;

use common::Reference;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::{
    Controller, Elapsed, Policy, design,
    feedback::StateFeedback,
    nalgebra::{
        Matrix, Matrix1, Matrix2, Matrix4, RowVector2, SMatrix, SVector, Vector1, Vector2, Vector4,
    },
    optimize::Mpc,
    region::{Funnel, Region, Stage, Switch},
    sim::rk4,
};
use skeg_lab_optimal::{
    System,
    energy::{AcrobotPump, CartPolePump, PendulumPump},
    funnel::{self, Check, Search, Weights},
    lqr_trees::{Growth, LqrTree, Path, Reach},
    partial_feedback::{Manipulator, collocated, non_collocated, split, task_space},
    planning::{Ball, Bounds, Motions, Roadmap, Rrt, shortest_path},
    systems::{Acrobot, CartPole, Pendulum},
};

fn reference() -> Reference {
    Reference::new(include_str!("reference/feedback.txt"))
}

/// The rows of a matrix of the reference.
fn rows<const N: usize>(values: &[f64]) -> impl Iterator<Item = SVector<f64, N>> {
    values.chunks_exact(N).map(SVector::from_column_slice)
}

/// The largest gap between the closed loop and Drake's, at each of its times. Drake lets the law act all the time, so this does the
/// same in each stage of a Runge–Kutta step, instead of holding the input. The limits make corners in the law, at which the error of
/// a step falls with the square of its length only. That is what the tolerances allow for: the gaps shrink with `dt`.
fn gaps<const N: usize>(
    system: &impl System<N, 1>,
    law: impl Fn(&SVector<f64, N>) -> Option<Vector1<f64>>,
    start: SVector<f64, N>,
    path: &[f64],
    (seconds, dt): (f64, f64),
) -> Vec<f64> {
    let mut x = start;
    rows::<N>(path)
        .map(|expected| {
            for _ in 0..(seconds / dt).round() as usize {
                x = rk4(|x| system.f(x, &law(x).expect("a finite state")), &x, dt);
            }
            (x - expected).amax()
        })
        .collect()
}

const fn diagonal(position: f64, speed: f64) -> Weights<2, 1> {
    Weights {
        state: Matrix2::new(position, 0.0, 0.0, speed),
        input: Matrix1::new(1.0),
    }
}

fn four() -> Weights<4, 1> {
    Weights {
        state: Matrix4::from_diagonal(&Vector4::new(10.0, 10.0, 1.0, 1.0)),
        input: Matrix1::new(1.0),
    }
}

#[test]
fn balancing_gains_are_those_of_drake() {
    fn check<const N: usize>(name: &str, gain: SMatrix<f64, 1, N>, region: Region<f64, N>) {
        let drake = reference();
        let expected = drake.matrix::<1, N>(&format!("{name}.gain"));
        let gap = (gain - expected).amax() / expected.amax();
        assert!(gap < 1e-9, "{name}: {gap}");
        let expected = drake.matrix::<N, N>(&format!("{name}.cost"));
        let gap = (region.shape - expected).amax() / expected.amax();
        assert!(gap < 1e-9, "{name}: {gap}");
    }
    let u = Vector1::zeros();
    let up = Vector2::new(PI, 0.0);
    let weights = diagonal(10.0, 1.0);
    let (gain, region) =
        funnel::hold(&Pendulum::default(), &up, &u, &weights, [true, false]).unwrap();
    check("pendulum", gain, region);
    let up = Vector4::new(0.0, PI, 0.0, 0.0);
    let (gain, region) = funnel::hold(&CartPole::default(), &up, &u, &four(), [false; 4]).unwrap();
    check("cart_pole", gain, region);
    let up = Vector4::new(PI, 0.0, 0.0, 0.0);
    let (gain, region) = funnel::hold(&Acrobot::default(), &up, &u, &four(), [false; 4]).unwrap();
    check("acrobot", gain, region);
}

#[test]
fn pumping_a_pendulum_and_a_cart_pole_goes_like_in_drake() {
    let drake = reference();
    let pump = PendulumPump {
        pendulum: Pendulum::default(),
        gain: 0.1,
        limit: 3.0,
    };
    for i in 0..3 {
        let path = drake.values(&format!("pump{i}.path"));
        let start = drake.vector(&format!("pump{i}.start"));
        let gaps = gaps(
            &pump.pendulum,
            |x| pump.command(x, 0.0),
            start,
            path,
            (0.5, 5e-5),
        );
        // The limit makes a corner in the law, which costs both integrators some digits.
        assert!(gaps.iter().all(|gap| *gap < 2e-6), "{gaps:?}");
    }
    let pump = CartPolePump {
        robot: CartPole::default(),
        gain: 20.0,
        position: 1.0,
        speed: 1.0,
        limit: 100.0,
    };
    for i in 0..2 {
        let path = drake.values(&format!("cart_pump{i}.path"));
        let start = drake.vector(&format!("cart_pump{i}.start"));
        let gaps = gaps(
            &pump.robot,
            |x| pump.command(x, 0.0),
            start,
            path,
            (0.5, 5e-5),
        );
        assert!(gaps.iter().all(|gap| *gap < 2e-6), "{gaps:?}");
    }
}

/// Drake's controller: its LQR below a cost of 1000, and the pump everywhere else. The limit of 20 N m is for both.
fn spong(drake: &Reference, gain: f64) -> [Stage<'static, f64, 4, 1, Spong>; 2] {
    let up = Vector4::new(PI, 0.0, 0.0, 0.0);
    let near =
        Region::new(up, drake.matrix("acrobot.cost"), 1e3).with_angles([true, true, false, false]);
    let hold = StateFeedback::towards(up, drake.matrix("acrobot.gain")).with_limit(20.0);
    [
        Stage::Hold {
            region: near,
            policy: Spong::Hold(hold),
        },
        Stage::Hold {
            region: Region::everywhere(),
            policy: Spong::Pump(AcrobotPump {
                gain,
                ..AcrobotPump::default()
            }),
        },
    ]
}

enum Spong {
    Hold(StateFeedback<f64, 4, 1>),
    Pump(AcrobotPump),
}

impl Policy for Spong {
    type Scalar = f64;
    type State = Vector4<f64>;
    type Command = Vector1<f64>;

    fn command(&self, x: &Vector4<f64>, age: f64) -> Option<Vector1<f64>> {
        match self {
            Self::Hold(hold) => Policy::command(hold, x, age),
            Self::Pump(pump) => pump.command(x, age),
        }
    }
}

#[test]
fn spongs_law_is_that_of_drake() {
    let drake = reference();
    let pump = AcrobotPump::default();
    let states = rows::<4>(drake.values("spong.states"));
    let mut within = 0;
    for (x, &expected) in states.zip(drake.values("spong.pump")) {
        let u = pump.command(&x, 0.0).unwrap()[0];
        assert!((u - expected).abs() < 1e-9, "{x}: {u} is not {expected}");
        within += u32::from(u.abs() < pump.limit);
    }
    assert!(within >= 5, "the limit hides everything");

    let stages = spong(&drake, 5.0);
    let states = rows::<4>(drake.values("spong.near"));
    for (x, &expected) in states.zip(drake.values("spong.balance")) {
        let choice = Switch::new(&stages)
            .step(&x, Elapsed::seconds(0.0))
            .unwrap();
        assert_eq!(choice.stage, 0);
        assert!((choice.command[0] - expected).abs() < 1e-7, "{x}");
    }
}

#[test]
fn an_acrobot_swings_up_like_in_drake() {
    let drake = reference();
    let robot = Acrobot::default();
    let run = |gain, i: usize, path: &str, times| {
        let stages = spong(&drake, gain);
        // No memory, as in Drake.
        let law = |x: &Vector4<f64>| {
            let choice = Switch::new(&stages).step(x, Elapsed::seconds(0.0));
            choice.map(|choice| choice.command)
        };
        let start = drake.vector(&format!("swing{i}.start"));
        gaps(&robot, law, start, drake.values(path), times)
    };
    // With Drake's gains, small differences grow by as much as e^600 in a second. This start is a lucky one.
    let hard = run(5.0, 2, "swing.path", (0.25, 2e-5));
    assert!(hard.iter().all(|gap| *gap < 1e-3), "{hard:?}");
    let stages = spong(&drake, 5.0);
    for i in 0..3 {
        // With a hundredth of the pump, 5 s are the same.
        let soft = run(0.05, i, &format!("swing{i}.soft"), (0.5, 1e-4));
        assert!(soft.iter().all(|gap| *gap < 1e-4), "{soft:?}");
        // With Drake's gains and one command each millisecond, it stands in the end, as it does in Drake.
        let mut control = Switch::new(&stages);
        let start = drake.vector(&format!("swing{i}.start"));
        let end = robot.simulate(&start, 1e-3, 60_000, |_, x| {
            control.step(x, Elapsed::seconds(1e-3)).unwrap().command
        })[60_000];
        for x in [end, drake.vector(&format!("swing{i}.end"))] {
            let height = -x[0].cos() - (x[0] + x[1]).cos();
            assert!((height - 2.0).abs() < 1e-6, "{x}");
        }
    }
}

#[test]
fn linearizing_laws_give_the_inputs_that_drakes_plant_needs() {
    /// For the joint with the motor, the one without, and a height.
    fn check(
        name: &str,
        robot: &(impl Manipulator<2, 1> + System<4, 1>),
        task: impl Fn(&Vector4<f64>) -> (RowVector2<f64>, f64),
    ) {
        let drake = reference();
        let states = rows::<4>(drake.values(&format!("{name}.states")));
        let inputs = rows::<3>(drake.values(&format!("{name}.inputs")));
        let wanted = drake.values(&format!("{name}.wanted"));
        for ((x, expected), &wanted) in states.zip(inputs).zip(wanted) {
            let (q, v): (Vector2<f64>, Vector2<f64>) = split(&x);
            let y = Vector1::new(wanted);
            let (jacobian, drift) = task(&x);
            let ours = [
                collocated(robot, &q, &v, &y),
                non_collocated(robot, &q, &v, &y),
                task_space(robot, &q, &v, &jacobian, &Vector1::new(drift), &y),
            ]
            .map(|u| u.expect("the motor has a grip")[0]);
            let motor = robot.motors()[0];
            for (which, (u, &expected)) in ours.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (u - expected).abs() < 1e-9 * (1.0 + expected.abs()),
                    "{name}, law {which}: {u} is not {expected}"
                );
                // It does what was asked for.
                let a = robot.f(&x, &Vector1::new(*u));
                let a = Vector2::new(a[2], a[3]);
                let got = [a[motor], a[1 - motor], (jacobian * a)[0] + drift][which];
                assert!((got - wanted).abs() < 1e-9 * (1.0 + u.abs()));
            }
        }
    }
    check("cart_pole", &CartPole::default(), |x| {
        let (sin, cos) = x[1].sin_cos();
        (RowVector2::new(0.0, 0.5 * sin), 0.5 * cos * x[3] * x[3])
    });
    // The height of the hand, with 2 m from the elbow.
    check("acrobot", &Acrobot::default(), |x| {
        let ((s1, c1), (s12, c12)) = (x[0].sin_cos(), (x[0] + x[1]).sin_cos());
        let w = x[2] + x[3];
        let jacobian = RowVector2::new(s1 + 2.0 * s12, 2.0 * s12);
        (jacobian, c1 * x[2] * x[2] + 2.0 * c12 * w * w)
    });
}

#[test]
fn with_more_motors_than_needed_the_joints_move_as_little_as_possible() {
    /// Three masses of 1, 2 and 4 kg in a row, with springs of 1 N/m between them. The last two have motors.
    struct Train;
    impl Manipulator<3, 2> for Train {
        fn motors(&self) -> [usize; 2] {
            [1, 2]
        }
        fn mass(&self, _: &SVector<f64, 3>) -> SMatrix<f64, 3, 3> {
            // The last two hang together, so that they are not independent.
            SMatrix::from_row_slice(&[1.0, 0.5, 0.0, 0.5, 2.0, 0.2, 0.0, 0.2, 4.0])
        }
        fn forces(&self, q: &SVector<f64, 3>, _: &SVector<f64, 3>) -> SVector<f64, 3> {
            let (a, b) = (q[1] - q[0], q[2] - q[1]);
            SVector::<f64, 3>::new(a, b - a, -b)
        }
        fn potential(&self, _: &SVector<f64, 3>) -> f64 {
            0.0
        }
    }
    let (q, v) = (SVector::<f64, 3>::new(0.1, 0.5, -0.2), SVector::zeros());
    // Something that all three contribute to: y = q₁ + q₂ + 2 q₃.
    let jacobian = SMatrix::<f64, 1, 3>::new(1.0, 1.0, 2.0);
    let zero = Vector1::zeros();
    let u = task_space(&Train, &q, &v, &jacobian, &zero, &Vector1::new(3.0)).unwrap();
    let push = Train.forces(&q, &v) + SVector::<f64, 3>::new(0.0, u[0], u[1]);
    let a = Train.mass(&q).lu().solve(&push).unwrap();
    assert!(((jacobian * a)[0] - 3.0).abs() < 1e-12);
    // a₁ = 0.4 − 0.5 a₂, so 0.4 + 0.5 a₂ + 2 a₃ = 3, and the shortest solution of that is along (0.5, 2).
    let shortest = Vector2::new(0.5, 2.0) * (2.6 / 4.25);
    assert!((Vector2::new(a[1], a[2]) - shortest).amax() < 1e-12, "{a}");
}

#[test]
fn the_largest_value_in_an_ellipsoid_is_that_of_the_dual_program() {
    fn check<const N: usize>() {
        let clarabel = reference();
        for i in 0..5 {
            let get = |what: &str| format!("fit{N}{i}.{what}");
            let center = SVector::<f64, N>::repeat(0.3);
            let outer = Region::new(center, clarabel.matrix(&get("outer")), 2.0);
            let inner = Region::new(
                center + clarabel.vector::<N>(&get("offset")),
                clarabel.matrix(&get("inner")),
                clarabel.value(&get("level")),
            );
            let expected = clarabel.value(&get("value"));
            let value = funnel::largest_value(&inner, &outer).unwrap();
            assert!(
                (value - expected).abs() < 1e-7 * (1.0 + expected),
                "{value} {expected}"
            );

            // The level that fits is where this value gets to the level outside.
            if let Some(level) = funnel::level_that_fits(&inner, &outer, 0.7) {
                let value = funnel::largest_value(&Region { level, ..inner }, &outer).unwrap();
                assert!((value - 1.4).abs() < 1e-9);
            } else {
                assert!(outer.value(&inner.center) > 1.4);
            }
        }
    }
    check::<2>();
    check::<4>();
}

#[test]
fn samples_fill_a_region_evenly() {
    let mut rng = StdRng::seed_from_u64(2);
    let shape = Matrix2::new(3.0, 1.0, 1.0, 0.5);
    let region = Region::new(Vector2::new(1.0, -1.0), shape, 0.7);
    let (mut inner, mut right) = (0, 0);
    for _ in 0..4000 {
        let x = funnel::sample(&region, None, &mut rng).unwrap();
        assert!(region.value(&x) <= 0.7 * (1.0 + 1e-12));
        inner += i32::from(region.value(&x) < 0.35);
        right += i32::from(x[0] > 1.0);
        let x = funnel::sample(&region, Some(0.5), &mut rng).unwrap();
        assert!((region.value(&x) - 0.35).abs() < 1e-12);
    }
    // Half the value is half the area. Four sigmas are 126.
    assert!(
        (inner - 2000).abs() < 126 && (right - 2000).abs() < 126,
        "{inner} {right}"
    );
}

#[test]
fn bounds_from_samples_are_those_of_scipy() {
    for row in rows::<4>(reference().values("bounds")) {
        let check = Check {
            samples: row[0] as usize,
            failures: row[1] as usize,
        };
        let bound = check.failures_at_most(row[2]);
        assert!((bound - row[3]).abs() < 1e-9, "{bound} {row}");
    }
}

#[test]
fn along_a_plan_that_stays_the_gains_become_those_of_a_steady_lqr() {
    let robot = CartPole::default();
    let up = Vector4::new(0.0, PI, 0.0, 0.0);
    let (weights, step) = (four(), 0.02);
    let (states, inputs) = (vec![up; 1001], vec![Vector1::zeros(); 1000]);
    let end = Matrix4::identity();
    let knots =
        funnel::stabilize(&robot, &states, &inputs, step, &weights, &end, [false; 4]).unwrap();
    let (a, b) = robot.jacobians(&up, &Vector1::zeros());
    let model = design::sample(&a, &b, step);
    let gain = design::lqr(&model, &(weights.state * step), &(weights.input * step)).unwrap();
    // The Runge–Kutta step of the plan and the exact exponential differ by (4.6 · 0.02)⁵ / 120 = 5e-8, and the gains by
    // a few times that.
    let gap = (knots[0].gain + gain).amax() / gain.amax();
    assert!(gap < 1e-6, "{gap}");
    // The shape is what the rest costs: that of a small error, simulated with these gains.
    let error = Vector4::new(0.1, 0.05, -0.1, 0.2) * 1e-4;
    let (mut x, mut cost) = (up + error, 0.0);
    for knot in &knots[..1000] {
        let e = x - up;
        let u = knot.gain * e;
        cost += (e.dot(&(weights.state * e)) + u.dot(&(weights.input * u))) * step;
        x = robot.step(&x, &u, step);
    }
    let ratio = knots[0].region.value(&(up + error)) / cost;
    assert!((ratio - 1.0).abs() < 1e-5, "{ratio}");
}

/// The time between two commands in the tests of funnels.
const PERIOD: f64 = 0.005;
const LIMIT: f64 = 3.0;

fn search(streak: usize) -> Search {
    Search {
        period: PERIOD,
        streak,
        most: 20_000,
    }
}

/// The LQR of the notes at the top of the pendulum, and a level from simulations.
fn top(streak: usize, rng: &mut StdRng) -> (RowVector2<f64>, Region<f64, 2>) {
    let system = Pendulum::default();
    let up = Vector2::new(PI, 0.0);
    let zero = Vector1::zeros();
    let (gain, mut region) =
        funnel::hold(&system, &up, &zero, &diagonal(10.0, 1.0), [true, false]).unwrap();
    region.level = funnel::level_of_half_a_turn(&region).unwrap();
    let hold = StateFeedback::towards(up, gain).with_limit(LIMIT);
    let searched = funnel::shrink_region(&system, &hold, &mut region, 4.0, &search(streak), rng);
    assert!(searched.settled);
    (gain, region)
}

#[test]
fn simulations_find_the_largest_region_of_the_balancing_law() {
    let exact = reference().value("pendulum.level");
    let mut rng = StdRng::seed_from_u64(1);
    let (gain, region) = top(500, &mut rng);
    // Too low only by the 1 % of a shrinking, and too high only by what the samples have missed, a small tip of the
    // ellipse. Holding the command for 5 ms makes no difference that shows.
    let ratio = region.level / exact;
    assert!(ratio > 0.985 && ratio < 1.01, "{ratio}");

    let hold = StateFeedback::towards(region.center, gain).with_limit(LIMIT);
    let system = Pendulum::default();
    let check = |part: f64, rng: &mut StdRng| {
        let level = exact * part;
        funnel::check_region(
            &system,
            &hold,
            &Region { level, ..region },
            PERIOD,
            4.0,
            500,
            rng,
        )
    };
    assert_eq!(check(0.98, &mut rng).failures, 0);
    assert!(check(1.3, &mut rng).failures > 0);
}

/// A way to the top with less than the largest torque, from `Mpc`.
fn plan(goal: Region<f64, 2>, from: &Vector2<f64>) -> Option<Path<2, 1>> {
    let task = Reach {
        system: Pendulum::default(),
        goal,
        weights: (Vector2::new(1.0, 0.1), Vector1::new(1.0)),
        strength: 10.0,
        limit: 2.5,
        step: 0.05,
    };
    let mut planner = Mpc::<f64, _, 2, 1, 50>::new(task, 0.05).with_passes(3000);
    planner.suggest(SMatrix::repeat(if from[1] < 0.0 { -1.0 } else { 1.0 }));
    planner.step(from, Elapsed::seconds(0.0))?;
    let states: Vec<_> = core::iter::once(*from)
        .chain(planner.states(from))
        .collect();
    let inputs = planner
        .inputs()
        .column_iter()
        .map(Matrix::into_owned)
        .collect();
    (goal.value(&states[50]) < 0.1 * goal.level).then_some(Path { states, inputs })
}

/// Simulated ten times as finely between two commands.
struct Fine(Pendulum);
impl System<2, 1> for Fine {
    fn rates<S: skeg::real::Real, T: skeg::optimize::Number<S>>(
        &self,
        x: &Vector2<T>,
        u: &Vector1<T>,
    ) -> Vector2<T> {
        self.0.rates(x, u)
    }
    fn step(&self, x: &Vector2<f64>, u: &Vector1<f64>, dt: f64) -> Vector2<f64> {
        (0..10).fold(*x, |x, _| self.0.step(&x, u, 0.1 * dt))
    }
}

#[test]
fn a_funnel_keeps_its_promise() {
    let system = Pendulum::default();
    let mut rng = StdRng::seed_from_u64(3);
    let (_, root) = top(200, &mut rng);
    let path = plan(root, &Vector2::new(0.1, 0.0)).expect("a way up");
    let angles = [true, false];
    let weights = diagonal(10.0, 1.0);
    let Path { states, inputs } = &path;
    let mut knots =
        funnel::stabilize(&system, states, inputs, 0.05, &weights, &root.shape, angles).unwrap();
    // The knots follow the plan, which the model really does, and all of the shapes are proper.
    for (k, knot) in knots.iter().enumerate() {
        assert_eq!(knot.region.center, states[k]);
        assert!(knot.region.shape.cholesky().is_some());
        if k < 50 {
            assert!((system.step(&states[k], &inputs[k], 0.05) - states[k + 1]).amax() < 1e-12);
        }
    }

    let last = funnel::level_that_fits(&knots[50].region, &root, 1.0).unwrap();
    for knot in &mut knots {
        knot.region.level = funnel::level_of_half_a_turn(&knot.region).unwrap();
    }
    knots[50].region.level = last;
    let wide = knots.clone();
    let searched = funnel::shrink(&system, &mut knots, 0.05, LIMIT, &search(300), &mut rng);
    assert!(searched.settled && searched.failures > 0, "{searched:?}");
    assert!((knots[50].region.level - last).abs() < 1e-15);
    assert!(knots.iter().all(|knot| knot.region.level > 0.05));

    // Fresh numbers, and a model that is simulated ten times as finely between the commands.
    let mut rng = StdRng::seed_from_u64(1234);
    let funnel = Funnel::new(&knots, 0.05).with_limit(LIMIT);
    let check = funnel::check(&Fine(system), &funnel, PERIOD, 2000, &mut rng);
    assert!(check.failures_at_most(0.99) < 0.005, "{check:?}");
    // And the check can fail: before the search, the funnel was too wide.
    let funnel = Funnel::new(&wide, 0.05).with_limit(LIMIT);
    let check = funnel::check(&system, &funnel, PERIOD, 200, &mut rng);
    assert!(check.failures > 40, "{check:?}");
}

#[test]
fn a_tree_brings_whatever_it_covers_to_the_top() {
    let system = Pendulum::default();
    let mut rng = StdRng::seed_from_u64(5);
    let (gain, root) = top(200, &mut rng);
    let mut tree = LqrTree::new(root, gain, LIMIT, 0.05);
    let anywhere =
        |rng: &mut StdRng| Vector2::new(rng.random_range(-PI..PI), rng.random_range(-10.0..10.0));
    let probes: Vec<_> = (0..1000).map(|_| anywhere(&mut rng)).collect();
    let covered = |tree: &LqrTree<2, 1>| probes.iter().filter(|x| tree.covers(x)).count();
    let before = covered(&tree);
    let growth = Growth {
        weights: diagonal(10.0, 1.0),
        search: search(200),
        join: 0.2,
        widest: 10.0,
    };
    tree.cover(
        &system,
        anywhere,
        |x| plan(root, x),
        &growth,
        (100, 10),
        &mut rng,
    );
    let after = covered(&tree);
    // The LQR alone covers a small spot, and few branches cover most of the space.
    assert!(before < 150 && after > 600, "{before} {after}");
    // Each branch leads to an earlier stage.
    for (i, branch) in tree.branches().iter().enumerate() {
        assert!(branch.into <= i);
    }

    let stages = tree.stages();
    let mut arrived = 0;
    let starts: Vec<_> = probes.iter().filter(|x| tree.covers(x)).take(300).collect();
    for start in &starts {
        let mut control = Switch::new(&stages);
        let mut x = **start;
        let mut last = stages.len();
        for _ in 0..1500 {
            let Some(choice) = control.step(&x, Elapsed::seconds(PERIOD)) else {
                break;
            };
            assert!(choice.stage <= last, "it only gets closer to the goal");
            last = choice.stage;
            x = system.step(&x, &choice.command, PERIOD);
        }
        arrived += usize::from((x[0].cos() + 1.0).abs() < 1e-6 && x[1].abs() < 1e-3);
    }
    // Simulations allow for a rare failure at an edge.
    assert!(
        arrived * 1000 >= starts.len() * 995,
        "{arrived} of {}",
        starts.len()
    );
}

/// The obstacles, start and goal of the notes' exercise on RRTs.
fn exercise() -> ([Ball<2>; 6], Vector2<f64>, Vector2<f64>, Bounds<2>) {
    let balls = [
        (9.0, 6.0, 2.0),
        (9.0, 8.0, 1.0),
        (9.0, 10.0, 2.0),
        (4.0, 5.0, 2.0),
        (7.0, 5.0, 2.0),
        (4.0, 10.0, 1.0),
    ];
    let balls = balls.map(|(x, y, radius)| Ball {
        center: Vector2::new(x, y),
        radius,
    });
    let bounds = Bounds {
        low: Vector2::repeat(-2.0),
        high: Vector2::repeat(15.0),
    };
    (
        balls,
        Vector2::new(11.0, 0.0),
        Vector2::new(6.0, 8.0),
        bounds,
    )
}

/// Looks at 1000 points of each line.
fn is_free(path: &[Vector2<f64>], balls: &[Ball<2>]) -> bool {
    path.windows(2).all(|ends| {
        (0..=1000).all(|i| {
            let x = ends[0] + (ends[1] - ends[0]) * (f64::from(i) / 1000.0);
            balls
                .iter()
                .all(|ball| (x - ball.center).norm() >= ball.radius - 1e-9)
        })
    })
}

#[test]
fn trees_and_roadmaps_get_around_obstacles() {
    let (balls, start, goal, bounds) = exercise();
    let free = |a: &Vector2<f64>, b: &Vector2<f64>| !balls.iter().any(|ball| ball.blocks(a, b));
    assert!(
        !is_free(&[start, goal], &balls),
        "the straight line is blocked"
    );
    let length = |path: &[Vector2<f64>]| -> f64 {
        path.windows(2).map(|ends| (ends[1] - ends[0]).norm()).sum()
    };
    let rrt = Rrt {
        bounds,
        reach: 1.0,
        towards_goal: 0.05,
        most: 5000,
    };
    let mut crooked = 0.0;
    for seed in 0..10 {
        let mut rng = StdRng::seed_from_u64(seed);
        let tree = rrt.grow(&start, &goal, free, &mut rng);
        let nodes = tree.solution().expect("5000 points are plenty");
        let path: Vec<_> = nodes.iter().map(|node| node.point).collect();
        assert_eq!((path[0], path[path.len() - 1]), (start, goal));
        assert!(is_free(&path, &balls));
        assert!(
            path.windows(2)
                .all(|ends| (ends[1] - ends[0]).norm() <= 1.0 + 1e-12)
        );
        crooked += length(&path) / 10.0;
        // The same seed gives the same tree.
        let again = rrt.grow(&start, &goal, free, &mut StdRng::seed_from_u64(seed));
        assert_eq!(again, tree);
    }
    let map = Roadmap::new(&bounds, 1500, 1.5, free, &mut StdRng::seed_from_u64(1));
    let (total, path) = map.path(&start, &goal, free).expect("many points");
    assert!(is_free(&path, &balls));
    assert!((total - length(&path)).abs() < 1e-12);
    assert!(total < crooked, "{total} {crooked}");
}

#[test]
fn a_dense_roadmap_gets_close_to_the_shortest_way_around_a_disk() {
    let ball = Ball {
        center: Vector2::zeros(),
        radius: 1.0,
    };
    let free = |a: &Vector2<f64>, b: &Vector2<f64>| !ball.blocks(a, b);
    let bounds = Bounds {
        low: Vector2::new(-2.2, -1.5),
        high: Vector2::new(2.2, 1.5),
    };
    let map = Roadmap::new(&bounds, 3000, 0.4, free, &mut StdRng::seed_from_u64(1));
    let (start, goal) = (Vector2::new(-2.0, 0.0), Vector2::new(2.0, 0.0));
    let (length, _) = map.path(&start, &goal, free).unwrap();
    // Two tangents of √3, and between them an arc of 60°.
    let shortest = 2.0 * 3.0_f64.sqrt() + PI / 3.0;
    assert!(
        length > shortest && length < 1.02 * shortest,
        "{length} {shortest}"
    );
}

#[test]
fn shortest_ways_are_those_of_scipy() {
    let scipy = reference();
    let points: Vec<_> = rows::<2>(scipy.values("graph.points")).collect();
    let count = points.len();
    let edges = scipy.values("graph.edges");
    let neighbors = |node: usize| {
        let row = &edges[node * count..(node + 1) * count];
        let known = row.iter().copied().enumerate();
        known.filter(|&(_, length)| length > 0.0)
    };
    for from in 0..10 {
        for to in 0..count {
            let expected = scipy.values("graph.lengths")[from * count + to];
            // No edge is shorter than the straight line, so that is a fair guess.
            let straight = |node: usize| (points[node] - points[to]).norm();
            let dijkstra = shortest_path(count, neighbors, from, to, |_| 0.0);
            let star = shortest_path(count, neighbors, from, to, straight);
            for answer in [dijkstra, star] {
                let Some((length, path)) = answer else {
                    assert!(expected < 0.0, "there is a way");
                    continue;
                };
                assert!((length - expected).abs() < 1e-12, "{length} {expected}");
                let sum: f64 = path.windows(2).map(|e| edges[e[0] * count + e[1]]).sum();
                assert!((sum - length).abs() < 1e-12);
                assert_eq!((path[0], path[path.len() - 1]), (from, to));
            }
        }
    }
}

#[test]
fn a_tree_of_motions_swings_up_a_pendulum() {
    let system = Pendulum::default();
    let motions = Motions {
        system,
        inputs: Bounds {
            low: Vector1::new(-LIMIT),
            high: Vector1::new(LIMIT),
        },
        seconds: 0.1,
        steps: 5,
        tries: 4,
    };
    let rrt = Rrt {
        bounds: Bounds {
            low: Vector2::new(-PI, -10.0),
            high: Vector2::new(PI, 10.0),
        },
        reach: 0.0,
        towards_goal: 0.05,
        most: 20_000,
    };
    let up = Vector2::new(PI, 0.0);
    let scale = Region::new(Vector2::zeros(), Matrix2::new(1.0, 0.0, 0.0, 0.05), 1.0)
        .with_angles([true, false]);
    let distance = |a: &Vector2<f64>, b: &Vector2<f64>| scale.value(&(b - a));
    let slow = |_: &Vector2<f64>, x: &Vector2<f64>| x[1].abs() < 9.0;
    let mut rng = StdRng::seed_from_u64(1);
    let arrived = |x: &Vector2<f64>| distance(x, &up) < 0.02;
    let tree = rrt.grow_with_dynamics(
        &motions,
        (&Vector2::zeros(), &up),
        distance,
        arrived,
        slow,
        &mut rng,
    );
    let path = tree.solution().expect("20 000 tries are plenty");
    assert!(path.len() > 5);
    // Do it again, much more finely, all in one go. The errors of the tree are those of its Runge–Kutta steps of 20 ms.
    let mut x = path[0].point;
    for node in &path[1..] {
        let input = node.from.unwrap().1;
        assert!(input[0].abs() <= LIMIT);
        for _ in 0..1000 {
            x = system.step(&x, &input, 1e-4);
            assert!(x[1].abs() < 9.01);
        }
        assert!((x - node.point).amax() < 1e-3, "{x} {}", node.point);
    }
    assert!(distance(&x, &up) < 0.021);
}
