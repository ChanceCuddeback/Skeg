//! The solver against formulas, and swinging up a pendulum in a simulated world.
#![cfg(feature = "nalgebra")]

#[path = "../examples/cart_pole/model.rs"]
mod cart;

use core::task::Poll;

use cart::{SwingUp, rates};
use skeg::{
    Anytime, Controller, Elapsed,
    nalgebra::{SMatrix, Vector1, Vector2, Vector3, Vector4, try_convert},
    optimize::{
        Limit, Mpc, Number, Objective, Optimizer, Panoc, Problem, Progress, Shooting, Slope,
        Status, Task,
        sets::{
            Ball, Both, Budget, Choice, Cone, Everything, FlatCone, HalfSpace, Plane, Range,
            RoundCone, Set, Shares,
        },
    },
    real::{Real, real},
    sim::rk4,
};

/// No time has passed yet.
const START: Elapsed<f64> = Elapsed {
    since_last: 0.0,
    give_or_take: 0.0,
};

/// Every function against its derivative from a table.
#[test]
fn slopes_follow_the_rules_of_calculus() {
    let at = 0.7_f64;
    let [x] = Slope::inputs([at]);
    let three = Slope::constant(3.0);
    let cases = [
        ("neg", -x, -at, -1.0),
        ("add", x + x, 1.4, 2.0),
        ("sub", three - x, 2.3, -1.0),
        ("mul", x * x * x, at.powi(3), 3.0 * at * at),
        ("div", three / x, 3.0 / at, -3.0 / (at * at)),
        ("scale", (x * 4.0 + 1.0 - 0.5) / 2.0, 1.65, 2.0),
        ("squared", x.squared(), at * at, 2.0 * at),
        ("sin", x.sin(), at.sin(), at.cos()),
        ("cos", x.cos(), at.cos(), -at.sin()),
        ("exp", (x * 2.0).exp(), 1.4_f64.exp(), 2.0 * 1.4_f64.exp()),
        ("ln", x.ln(), at.ln(), 1.0 / at),
        ("sqrt", x.sqrt(), at.sqrt(), 0.5 / at.sqrt()),
        ("tanh", x.tanh(), at.tanh(), 1.0 / at.cosh().powi(2)),
        // The angle of (3, x), and that of (x, 3).
        (
            "atan2 y",
            x.atan2(three),
            (at / 3.0).atan(),
            3.0 / (9.0 + at * at),
        ),
        (
            "atan2 x",
            three.atan2(x),
            3.0_f64.atan2(at),
            -3.0 / (9.0 + at * at),
        ),
    ];
    for (name, slope, value, factor) in cases {
        assert!((slope.value() - value).abs() < 1e-14, "{name}: {slope:?}");
        assert!(
            (slope.slopes[0] - factor).abs() < 1e-14,
            "{name}: {slope:?} but {factor}"
        );
    }
    let mut sum = x;
    sum += x;
    sum -= three;
    sum *= x;
    sum /= three;
    // (2 x - 3) x / 3
    assert!((sum.slopes[0] - (4.0 * at - 3.0) / 3.0).abs() < 1e-14);
}

/// In single precision, the sine is our own.
#[test]
fn sine_and_cosine_are_right_to_the_last_digit() {
    let mut worst = 0.0_f64;
    for i in -400_000..=400_000_i32 {
        // Up to 1000, where it changes to another way, and a bit beyond.
        let x = i as f32 * 0.002_513;
        let (sin, cos) = Number::<f32>::sin_cos(x);
        let (right_sin, right_cos) = f64::from(x).sin_cos();
        worst = worst
            .max((f64::from(sin) - right_sin).abs())
            .max((f64::from(cos) - right_cos).abs());
        // Relative to the sine close to 0, where it matters most.
        if x.abs() < 0.1 {
            assert!((f64::from(sin) - right_sin).abs() <= 1e-7 * right_sin.abs());
        }
    }
    println!("off by {worst:e}");
    assert!(worst < 1e-7, "{worst:e}");
    for x in [f32::NAN, f32::INFINITY] {
        assert!(Number::<f32>::sin_cos(x).0.is_nan());
    }
    assert_eq!(Number::<f64>::sin_cos(0.7), 0.7_f64.sin_cos());
}

/// The nearest point of a convex set is the one from which no other point of the set lies in the
/// direction of the original one.
#[test]
fn sets_find_the_nearest_point() {
    fn check(set: &impl Set<f64, 3>, inside: impl Fn(&Vector3<f64>) -> bool) {
        let points = || {
            (0..500_i32).map(|i| {
                let wave = |f: f64| 4.0 * (f64::from(i) * f + f).sin();
                Vector3::new(wave(1.3), wave(2.9), wave(0.7))
            })
        };
        for point in points() {
            let mut nearest = point;
            set.project(&mut nearest);
            assert!(inside(&nearest), "{point} became {nearest}");
            let mut again = nearest;
            set.project(&mut again);
            assert!((again - nearest).norm() < 1e-12, "it moved again");
            for mut other in points().step_by(7) {
                set.project(&mut other);
                assert!((point - nearest).dot(&(other - nearest)) < 1e-9);
            }
        }
    }
    check(&Everything, |_| true);
    let range = Range::new(
        Vector3::new(-1.0, 0.5, f64::NEG_INFINITY),
        Vector3::new(1.0, 0.5, 2.0),
    );
    check(&range, |x| {
        x[0].abs() <= 1.0 && (x[1] - 0.5).abs() < 1e-15 && x[2] <= 2.0
    });
    let center = Vector3::new(1.0, 0.0, -1.0);
    let ball = Ball {
        center,
        radius: 1.5,
    };
    check(&ball, |x| (x - center).norm() <= 1.5 + 1e-12);
    check(&Shares { total: 2.0 }, |x| {
        x.min() >= 0.0 && (x.sum() - 2.0).abs() < 1e-12
    });
    let direction = Vector3::new(1.0, -2.0, 0.5);
    let half = HalfSpace {
        direction,
        most: 0.7,
    };
    check(&half, |x| x.dot(&direction) <= 0.7 + 1e-12);
    let plane = Plane {
        direction,
        value: 0.7,
    };
    check(&plane, |x| (x.dot(&direction) - 0.7).abs() < 1e-12);
    check(&Cone { slope: 0.6 }, |x| {
        x.xy().norm() <= 0.6 * x[2] + 1e-12
    });
    let (slope, radius, height) = (0.6, 0.8, 0.5);
    check(&RoundCone { slope, radius }, |x| {
        x.xy().norm() <= slope * x[2] + 1e-12 && x.norm() <= radius + 1e-12
    });
    check(&FlatCone { slope, height }, |x| {
        x.xy().norm() <= slope * x[2] + 1e-12 && x[2] <= height + 1e-12
    });
    check(&Budget { most: 1.5 }, |x| x.lp_norm(1) <= 1.5 + 1e-12);
    let both = Both::<_, _, 2, 1> {
        first: Budget { most: 1.0 },
        rest: Range::within(0.5),
    };
    check(&both, |x| {
        x.xy().lp_norm(1) <= 1.0 + 1e-12 && x[2].abs() <= 0.5
    });
}

/// A set of points has holes, so all points have to be compared.
#[test]
fn a_choice_takes_the_nearest_point() {
    let points = [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]].map(Vector2::from);
    for (from, to) in [([0.4, 0.3], 0), ([0.6, 0.3], 1), ([0.5, 1.4], 2)] {
        let mut point = Vector2::from(from);
        Choice { points }.project(&mut point);
        assert_eq!(point, points[to]);
    }
}

#[test]
#[should_panic(expected = "a lower limit must not be above the upper one")]
fn a_range_the_wrong_way_round_is_refused() {
    let _ = Range::<f32, 1>::within(-1.0);
}

/// Pushes a mass, with a target that it can reach exactly. Without limits, the best plan is a formula.
#[derive(Clone, Copy)]
struct Push {
    target: f64,
}

impl<S: Real> Task<S, 1, 1> for Push {
    fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
        x + u
    }
    fn cost<T: Number<S>>(&self, _: usize, _: &Vector1<T>, u: &Vector1<T>) -> T {
        u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
        (x[0] - T::constant(self.target)).squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
}

/// `H u² + (H u - t)²` is lowest at `u = t / (H + 1)`.
#[test]
fn a_plan_matches_the_formula() {
    let mut mpc = Mpc::<f64, _, 1, 1, 4>::new(Push { target: 1.0 }, 1.0).with_tolerance(1e-9);
    let plan = mpc.step(&Vector1::new(0.0), START).unwrap();
    assert_eq!(plan.status, Status::Solved);
    for input in mpc.inputs() {
        assert!((input - 0.2).abs() < 1e-8, "{}", mpc.inputs());
    }
    let ends: Vec<f64> = mpc
        .states(&Vector1::new(0.0))
        .iter()
        .map(|x| x[0])
        .collect();
    for (end, expected) in ends.iter().zip([0.2, 0.4, 0.6, 0.8]) {
        assert!((end - expected).abs() < 1e-7, "{ends:?}");
    }
    // The target can move.
    mpc.task_mut().target = -5.0;
    let plan = mpc.step(&Vector1::new(0.0), Elapsed::seconds(0.0)).unwrap();
    assert!((plan.input[0] + 1.0).abs() < 1e-8, "{plan:?}");
}

/// The same, but there is a wall that it must not pass.
struct Wall(f64);

impl<S: Real> Task<S, 1, 1, 1> for Wall {
    fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
        x + u
    }
    fn cost<T: Number<S>>(&self, _: usize, _: &Vector1<T>, u: &Vector1<T>) -> T {
        u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
        (x[0] - T::one()).squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &Vector1<T>, _: &Vector1<T>) -> Vector1<T> {
        Vector1::new(x[0] - T::constant(self.0))
    }
}

/// Up to the wall in equal steps. And without it, as in the formula above.
#[test]
fn a_limit_only_pushes_while_it_is_in_the_way() {
    // Not strict at first, so that the prices have to do the work.
    let mut mpc = Mpc::<f64, _, 1, 1, 4, 1>::new(Wall(0.5), 1.0)
        .with_tolerance(1e-9)
        .with_limits(1e-7, 1.0);
    let at_wall = mpc.step(&Vector1::new(0.0), START).unwrap();
    assert_eq!(at_wall.status, Status::Solved);
    assert!((at_wall.input[0] - 0.125).abs() < 1e-6, "{at_wall:?}");
    // It wants to end at 0.8, so the wall is now just out of the way.
    *mpc.task_mut() = Wall(0.8005);
    let free = mpc.step(&Vector1::new(0.0), START).unwrap();
    assert_eq!(free.status, Status::Solved);
    assert!((free.input[0] - 0.2).abs() < 1e-6, "{free:?}");
}

const DT: f64 = 0.05;

/// Swings up for 8 s in a world that computes more finely than the plan. Returns the last state and the
/// furthest position.
fn swing_up<S: Real>(passes: u32, mut world: Vector4<f64>) -> (Vector4<f64>, f64) {
    let mut control = Mpc::<S, _, 4, 1, 20, 2>::new(task(3.0, 0.4), real(DT)).with_passes(passes);
    let mut furthest = 0.0_f64;
    let mut time = 0.0;
    for _ in 0..160 {
        let decision = control
            .step(&world.map(real::<S>), Elapsed::seconds(real(time)))
            .expect("a valid state");
        time = DT;
        let push: f64 = try_convert(decision.input[0]).unwrap();
        assert!(push.abs() <= 3.0, "{decision:?}");
        assert!(decision.passes <= passes + 5);
        for _ in 0..10 {
            world = rk4(|x| rates::<f64, f64>(x, push), &world, DT / 10.0);
            furthest = furthest.max(world[0].abs());
        }
    }
    (world, furthest)
}

fn task(force: f64, rail: f64) -> SwingUp {
    SwingUp {
        step: DT,
        force,
        rail,
    }
}

/// It hangs and swings a bit at first. 3 N is too weak to pull it up in one go. (Holding it at 45° takes
/// 5.9 N.)
#[test]
fn it_swings_up_a_pendulum_on_a_short_rail() {
    fn check<S: Real>(passes: u32, most: f64) {
        for angle in [2.4, 2.7, 3.0, 3.3, 3.6, 3.9] {
            let (end, furthest) = swing_up::<S>(passes, Vector4::new(0.0, 0.0, angle, 0.0));
            let turns = (end[2] / core::f64::consts::TAU).round();
            let off = end[2] - turns * core::f64::consts::TAU;
            println!(
                "{passes} from {angle}: {off:.4} rad off at {:.4} m, at most {furthest:.3} m",
                end[0]
            );
            assert!(off.abs() < 0.05 && end[0].abs() < 0.05, "{end}");
            assert!(furthest < most, "it left the rail: {furthest}");
        }
    }
    check::<f64>(500, 0.43);
    check::<f32>(500, 0.43);
    // It gets up with much less as well, but then it cannot always keep to the rail.
    check::<f32>(50, 1.0);
}

#[test]
fn the_last_plan_saves_work() {
    let state = Vector4::new(0.1, 0.0, 0.3, 0.0);
    let new = || Mpc::<f64, _, 4, 1, 20, 2>::new(task(5.0, 1.0), DT).with_passes(10_000);
    let mut warm = new();
    let first = warm.step(&state, START).unwrap();
    // The state that the plan leads to.
    let state = Task::<f64, 4, 1, 2>::next(warm.task(), &state, &first.input);
    let after_warm = warm.step(&state, Elapsed::seconds(DT)).unwrap().passes;
    let mut cold = new();
    let after_cold = cold.step(&state, START).unwrap().passes;
    println!("{after_warm} instead of {after_cold}");
    assert!(after_warm * 2 < after_cold);
    // The inputs may differ a bit where that hardly matters, but both plans are equally good.
    let cost = |mpc: &Mpc<f64, _, 4, 1, 20, 2>| {
        Shooting::<f64, _, 4, 20, 2>::new(mpc.task(), &state).cost(mpc.inputs())
    };
    assert!((cost(&warm) / cost(&cold) - 1.0).abs() < 1e-3);
}

/// A cart that cannot brake in time.
#[test]
fn it_says_so_if_a_limit_cannot_be_kept() {
    let mut control = Mpc::<f64, _, 4, 1, 20, 2>::new(task(1.0, 0.1), DT).with_passes(500_000);
    let fast = Vector4::new(0.0, 3.0, 0.0, 0.0);
    let decision = control.step(&fast, START).unwrap();
    assert_eq!(decision.status, Status::Stuck, "{decision:?}");
    // 3 m/s for 1 s, less what 1 N takes off.
    assert!(decision.excess > 1.5, "{decision:?}");
    assert!((decision.input[0] + 1.0).abs() < 1e-6, "it should brake");

    // It recovers as soon as there is a way again.
    let calm = control
        .step(&Vector4::zeros(), Elapsed::seconds(DT))
        .unwrap();
    assert_eq!(calm.status, Status::Solved, "{calm:?}");
    assert!(calm.excess <= 0.01, "{calm:?}");
    // And with a new plan, it sees that there is nothing to do.
    control.suggest(SMatrix::zeros());
    let calm = control
        .step(&Vector4::zeros(), Elapsed::seconds(DT))
        .unwrap();
    assert!(calm.input[0].abs() < 1e-3, "{calm:?}");
}

/// It must not get stricter forever, or the numbers overflow.
#[test]
fn a_limit_can_stay_impossible_for_long() {
    let mut control = Mpc::<f32, _, 4, 1, 20, 2>::new(task(1.0, 0.1), DT as f32);
    let far = Vector4::new(3.0, 0.0, 0.0, 0.0);
    for _ in 0..200 {
        let decision = control.step(&far, Elapsed::seconds(DT as f32)).unwrap();
        assert_ne!(decision.status, Status::Solved);
        assert!((2.0..4.0).contains(&decision.excess), "{decision:?}");
    }
    control.suggest(SMatrix::zeros());
    let calm = control
        .step(&Vector4::zeros(), Elapsed::seconds(DT as f32))
        .unwrap();
    assert_eq!(calm.status, Status::Solved, "{calm:?}");
    assert!(calm.input[0].abs() < 0.01, "{calm:?}");
}

#[test]
fn running_out_of_time_is_no_secret() {
    let mut control = Mpc::<f64, _, 4, 1, 20, 2>::new(task(3.0, 0.4), DT).with_passes(20);
    let decision = control
        .step(&Vector4::new(0.0, 0.0, 3.0, 0.0), START)
        .unwrap();
    assert_eq!(decision.status, Status::OutOfTime);
    assert!((18..=25).contains(&decision.passes), "{decision:?}");
}

#[test]
fn nonsense_changes_nothing() {
    let mut control = Mpc::<f64, _, 4, 1, 20, 2>::new(task(3.0, 0.4), DT);
    let state = Vector4::new(0.0, 0.0, 0.2, 0.0);
    control.step(&state, START).unwrap();
    let before = control.state();
    let broken = Vector4::new(0.0, f64::NAN, 0.0, 0.0);
    assert_eq!(control.step(&broken, Elapsed::seconds(DT)), None);
    assert_eq!(control.step(&state, Elapsed::seconds(-1.0)), None);
    assert_eq!(control.step(&state, Elapsed::seconds(f64::NAN)), None);
    assert_eq!(control.state(), before);
    assert_eq!(control.advance(), Poll::Ready(None), "nothing has begun");
}

/// Its model divides by zero in one place.
struct Hole;

impl<S: Real> Task<S, 1, 1> for Hole {
    fn next<T: Number<S>>(&self, x: &Vector1<T>, u: &Vector1<T>) -> Vector1<T> {
        x + u
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector1<T>, u: &Vector1<T>) -> T {
        // One, but not at 0.
        T::one() / x[0] * x[0] + u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
        x[0].squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(S::one())
    }
}

/// A limit must not turn NaN into a command at full power.
#[test]
fn a_model_that_gives_nan_gives_no_command() {
    let mut control = Mpc::<f64, _, 1, 1, 3>::new(Hole, 1.0);
    assert!(control.step(&Vector1::new(0.5), START).is_some());
    let before = control.state();
    let time = Elapsed::seconds(1.0);
    assert_eq!(control.step(&Vector1::new(0.0), time), None);
    assert_eq!(control.state(), before);
}

/// The lowest point is at 2, but the slope is NaN from 1 on.
struct Cliff;

impl Objective<f64, 1, 1> for Cliff {
    fn cost(&self, x: &Vector1<f64>) -> f64 {
        (x[0] - 2.0).powi(2) / 2.0
    }
    fn gradient(&self, x: &Vector1<f64>) -> (f64, Vector1<f64>) {
        let slope = if x[0] < 1.0 { x[0] - 2.0 } else { f64::NAN };
        (self.cost(x), Vector1::new(slope))
    }
    fn project(&self, x: &mut Vector1<f64>) {
        Range::within(5.0).project(x);
    }
}

#[test]
fn the_solver_stops_at_nan() {
    let mut solver = Panoc::<f64, 1, 1, 3>::new(1e-6);
    solver.start(&Cliff, Vector1::new(0.0));
    let mut progress = Progress::Running;
    while progress == Progress::Running {
        assert!(solver.iterations() < 100);
        progress = solver.advance(&Cliff);
    }
    assert_eq!(progress, Progress::Stuck);
    // The last point that was fine, and not the limit, which NaN turns into.
    assert!((1.0..2.1).contains(&solver.best()[0]), "{}", solver.best());
    assert!(solver.remaining().is_infinite());
}

/// Very steep up to 0, and flat from there to the lowest point at 100.
struct Slide;

impl Objective<f64, 1, 1> for Slide {
    fn cost(&self, x: &Vector1<f64>) -> f64 {
        let x = x[0];
        5e5 * x.min(0.0).powi(2) + 0.5 * (x / 100.0 - 1.0).powi(2)
    }
    fn gradient(&self, x: &Vector1<f64>) -> (f64, Vector1<f64>) {
        let slope = 1e6 * x[0].min(0.0) + (x[0] / 100.0 - 1.0) / 100.0;
        (self.cost(x), Vector1::new(slope))
    }
    fn project(&self, _: &mut Vector1<f64>) {}
}

/// Short steps are only right for the steep part. It would take millions of them for the flat one.
#[test]
fn steps_get_longer_again_where_it_is_flat() {
    // Without memory (`K` is 0), so that no guess helps.
    let mut solver = Panoc::<f64, 1, 1, 0>::new(1e-9);
    solver.start(&Slide, Vector1::new(-1.0));
    while solver.advance(&Slide) == Progress::Running {
        assert!(solver.iterations() < 200, "{}", solver.best());
    }
    assert!((solver.best()[0] - 100.0).abs() < 1e-3, "{}", solver.best());
}

/// Other work can go on between the portions, and the answer is the same.
#[test]
fn it_can_work_in_small_portions() {
    let mut at_once = Mpc::<f32, _, 4, 1, 20, 2>::new(task(3.0, 0.4), DT as f32);
    let mut portions = at_once;
    let state = Vector4::new(0.0, 0.0, 0.4, 0.0);
    let expected = at_once.step(&state, Elapsed::START).unwrap();
    assert!(portions.begin(&state, Elapsed::START));
    let mut calls = 0;
    let decision = loop {
        calls += 1;
        if let Poll::Ready(decision) = portions.advance() {
            break decision.unwrap();
        }
    };
    assert_eq!(decision, expected);
    assert_eq!(portions.state(), at_once.state());
    assert!(calls > decision.passes / 3);
}

#[test]
fn it_goes_on_from_a_saved_state() {
    let mut first = Mpc::<f64, _, 4, 1, 20, 2>::new(task(3.0, 0.4), DT).with_passes(150);
    let mut second = first;
    let state = Vector4::new(0.0, 0.0, 3.0, 0.0);
    first.step(&state, START).unwrap();
    second.restore(first.state());
    let time = Elapsed::seconds(DT);
    assert_eq!(first.step(&state, time), second.step(&state, time));
}

/// Only the plan's timing matters here, so do not let it improve anything.
#[test]
fn a_plan_moves_on_with_the_time() {
    let plan = SMatrix::<f64, 1, 4>::new(0.1, 0.2, 0.3, 0.4);
    let after = |times: &[f64]| {
        let mut mpc = Mpc::<f64, _, 1, 1, 4>::new(Push { target: 0.0 }, 0.1).with_passes(0);
        mpc.suggest(plan);
        for time in times {
            let decision = mpc.step(&Vector1::new(0.0), Elapsed::seconds(*time));
            assert_eq!(decision.unwrap().status, Status::OutOfTime);
        }
        *mpc.inputs()
    };
    let two = SMatrix::<f64, 1, 4>::new(0.3, 0.4, 0.4, 0.4);
    assert_eq!(after(&[0.0]), plan);
    assert_eq!(after(&[0.2]), two);
    // Uneven, but together they are two steps.
    assert_eq!(after(&[0.06, 0.03, 0.12]), two);
    // Called four times as often as planned.
    assert_eq!(after(&[0.025; 8]), two);
    // The whole plan is over.
    assert_eq!(after(&[0.5]), SMatrix::<f64, 1, 4>::zeros());
}

/// The inputs may have any shape, such as a thrust in any direction.
#[test]
fn it_steers_a_thrust_within_a_circle() {
    struct Boat;
    impl<S: Real> Task<S, 4, 2> for Boat {
        fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector2<T>) -> Vector4<T> {
            let dt = T::constant(0.2);
            Vector4::new(
                x[0] + x[2] * dt,
                x[1] + x[3] * dt,
                x[2] + u[0] * dt,
                x[3] + u[1] * dt,
            )
        }
        fn cost<T: Number<S>>(&self, _: usize, x: &Vector4<T>, u: &Vector2<T>) -> T {
            x[0].squared() + x[1].squared() + (u[0].squared() + u[1].squared()) * T::constant(0.01)
        }
        fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
            x.map(Number::<S>::squared).sum() * T::constant(10.0)
        }
        fn allowed(&self) -> impl Set<S, 2> {
            Ball {
                center: Vector2::zeros(),
                radius: S::one(),
            }
        }
    }
    let mut control = Mpc::<f32, Boat, 4, 2, 15>::new(Boat, 0.2);
    // Far off in the direction (3, 4), so it pushes the other way with all it has.
    let mut state = Vector4::new(3.0, 4.0, 0.0, 0.0);
    let first = control.step(&state, Elapsed::START).unwrap().input;
    assert!((first - Vector2::new(-0.6, -0.8)).norm() < 0.01, "{first}");
    for _ in 0..80 {
        let decision = control.step(&state, Elapsed::seconds(0.2)).unwrap();
        assert!(decision.input.norm() <= 1.0 + 1e-6);
        state = Boat.next(&state, &decision.input);
    }
    assert!(state.norm() < 0.02, "{state}");
}

/// Problem 71 of the collection by Hock and Schittkowski, which most solvers are tested with. Their
/// book has the answer.
struct Famous;

impl<S: Real> Problem<S, 4, 2> for Famous {
    fn cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]
    }
    fn allowed(&self) -> impl Set<S, 4> {
        Range::new(Vector4::repeat(real(1.0)), Vector4::repeat(real(5.0)))
    }
    fn excess<T: Number<S>>(&self, x: &Vector4<T>) -> Vector2<T> {
        // At least 25, and exactly 40.
        let product = T::constant(25.0) - x[0] * x[1] * x[2] * x[3];
        Vector2::new(
            product,
            x.map(Number::<S>::squared).sum() - T::constant(40.0),
        )
    }
    fn limit(&self, row: usize) -> Limit {
        [Limit::NotAbove, Limit::Zero][row]
    }
}

/// The problem of Rosen and Suzuki. Its answer has no fractions.
struct RosenSuzuki;

impl<S: Real> Problem<S, 4, 3> for RosenSuzuki {
    fn cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        let c = T::constant;
        x[0].squared() + x[1].squared() + x[2].squared() * c(2.0) + x[3].squared()
            - x[0] * c(5.0)
            - x[1] * c(5.0)
            - x[2] * c(21.0)
            + x[3] * c(7.0)
    }
    fn allowed(&self) -> impl Set<S, 4> {
        Everything
    }
    fn excess<T: Number<S>>(&self, x: &Vector4<T>) -> Vector3<T> {
        let c = T::constant;
        let [a, b, d, e] = x.map(Number::<S>::squared).into();
        Vector3::new(
            a + b + d + e + x[0] - x[1] + x[2] - x[3] - c(8.0),
            a + b * c(2.0) + d + e * c(2.0) - x[0] - x[3] - c(10.0),
            a * c(2.0) + b + d + x[0] * c(2.0) - x[1] - x[3] - c(5.0),
        )
    }
}

#[test]
fn it_solves_problems_from_the_book() {
    let mut famous = Optimizer::<f64, _, 4, 2>::new(Famous)
        .with_passes(50_000)
        .with_tolerance(1e-7)
        .with_limits(1e-8, 10.0);
    famous.suggest(Vector4::new(1.0, 5.0, 5.0, 1.0));
    let answer = famous.solve().unwrap();
    println!("71: {answer:?}");
    assert_eq!(answer.status, Status::Solved);
    let known = Vector4::new(1.0, 4.742_999_4, 3.821_150_3, 1.379_408_2);
    assert!((answer.choice - known).norm() < 1e-5);
    let cost = Problem::<f64, 4, 2>::cost(&Famous, &answer.choice);
    assert!((cost - 17.014_017_3).abs() < 1e-6, "{cost}");

    let mut rosen = Optimizer::<f64, _, 4, 3>::new(RosenSuzuki)
        .with_passes(50_000)
        .with_tolerance(1e-7)
        .with_limits(1e-8, 10.0);
    let answer = rosen.solve().unwrap();
    println!("Rosen and Suzuki: {answer:?}");
    assert_eq!(answer.status, Status::Solved);
    assert!((answer.choice - Vector4::new(0.0, 1.0, 2.0, -1.0)).norm() < 1e-6);
}

/// What a chip would do: single precision, and nothing changed.
#[test]
fn it_solves_them_in_f32_as_it_is() {
    let mut famous = Optimizer::<f32, _, 4, 2>::new(Famous).with_passes(10_000);
    famous.suggest(Vector4::new(1.0, 5.0, 5.0, 1.0));
    let answer = famous.solve().unwrap();
    println!("71 in f32: {answer:?}");
    assert_eq!(answer.status, Status::Solved);
    let known = Vector4::new(1.0, 4.743, 3.821_15, 1.379_408);
    assert!((answer.choice - known).norm() < 0.02);

    let mut rosen = Optimizer::<f32, _, 4, 3>::new(RosenSuzuki).with_passes(10_000);
    let answer = rosen.solve().unwrap();
    println!("Rosen and Suzuki in f32: {answer:?}");
    assert_eq!(answer.status, Status::Solved);
    assert!((answer.choice - Vector4::new(0.0, 1.0, 2.0, -1.0)).norm() < 0.02);
}

/// It has to be 1, but may be 0 at most.
struct Impossible;

impl<S: Real> Problem<S, 1, 1> for Impossible {
    fn cost<T: Number<S>>(&self, x: &Vector1<T>) -> T {
        x[0].squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::new(Vector1::new(-S::one()), Vector1::zeros())
    }
    fn excess<T: Number<S>>(&self, x: &Vector1<T>) -> Vector1<T> {
        Vector1::new(x[0] - T::one())
    }
    fn limit(&self, _: usize) -> Limit {
        Limit::Zero
    }
}

/// It must not get stricter with each try, or the numbers overflow. That takes three tries in `f32`.
#[test]
fn it_says_each_time_that_there_is_no_way() {
    let mut optimizer = Optimizer::<f32, _, 1, 1>::new(Impossible).with_passes(10_000);
    for _ in 0..20 {
        let answer = optimizer.solve().expect("a valid problem");
        assert_eq!(answer.status, Status::Stuck);
        // It is 1 too low, which is just as wrong as 1 too high.
        assert!((answer.excess - 1.0).abs() < 1e-3, "{answer:?}");
    }
}

/// From here to there, at rest at both ends, with the least effort.
struct Move;

const LEG: usize = 10;

impl<S: Real> Task<S, 2, 1, 2> for Move {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        Vector2::new(x[0] + x[1] + u[0] * T::constant(0.5), x[1] + u[0])
    }
    fn cost<T: Number<S>>(&self, _: usize, _: &Vector2<T>, u: &Vector1<T>) -> T {
        u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, _: &Vector2<T>) -> T {
        T::zero()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
    fn excess<T: Number<S>>(&self, step: usize, x: &Vector2<T>, _: &Vector1<T>) -> Vector2<T> {
        let target = Vector2::new(x[0] - T::one(), x[1]);
        target * if step == LEG - 1 { T::one() } else { T::zero() }
    }
    fn limit(&self, _: usize) -> Limit {
        Limit::Zero
    }
}

/// The least effort falls in a straight line from start to end: `u = a (9 - 2 k)`. The distance is the
/// sum of `u (9.5 - k)`, which is `a` times half the sum of `(9 - 2 k)²`, or `165 a`.
#[test]
fn a_plan_can_end_exactly_where_it_has_to() {
    let mut mpc = Mpc::<f64, _, 2, 1, LEG, 2>::new(Move, 1.0)
        .with_passes(50_000)
        .with_tolerance(1e-9)
        .with_limits(1e-9, 1.0);
    let decision = mpc.step(&Vector2::zeros(), START).unwrap();
    assert_eq!(decision.status, Status::Solved, "{decision:?}");
    for (k, input) in mpc.inputs().iter().enumerate() {
        let expected = (9.0 - 2.0 * k as f64) / 165.0;
        assert!((input - expected).abs() < 1e-8, "{k}: {input}");
    }
}
