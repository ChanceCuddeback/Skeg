//! Regions, funnels, and handing over between controllers.
#![cfg(feature = "nalgebra")]

mod common;

use core::{cell::Cell, f64::consts::PI};

use common::Rng;
use skeg::{
    Constant, Controller, Elapsed, Policy,
    feedback::StateFeedback,
    nalgebra::{Matrix2, RowVector2, SVector, Vector1, Vector2},
    real::{Real, real},
    region::{Choice, Funnel, Knot, Region, Stage, Switch},
    sim::rk4,
};

type Fixed<T> = Constant<T, Vector2<T>, Vector1<T>>;

fn say<T: Real>(u: f64) -> Fixed<T> {
    Constant::new(Vector1::new(real(u)))
}

/// A disk around a point on the first axis.
fn disk<T: Real>(center: f64, radius: f64) -> Region<T, 2> {
    Region::new(
        Vector2::new(real(center), T::zero()),
        Matrix2::identity(),
        real(radius * radius),
    )
}

/// A funnel that moves from 4 to 0 on the first axis in 4 steps of 0.5 s, while its radius falls from 2 to 1.
fn knots<T: Real>() -> [Knot<T, 2, 1>; 5] {
    core::array::from_fn(|k| Knot {
        region: Region {
            level: real(4.0 - 0.75 * k as f64),
            ..disk(4.0 - k as f64, 1.0)
        },
        input: Vector1::new(real(10.0 * k as f64)),
        gain: RowVector2::new(real(-1.0), real(-2.0)),
    })
}

fn num<T: Real>(x: T) -> f64 {
    x.to_subset().expect("a number")
}

fn at<T: Real>(x: f64, y: f64) -> Vector2<T> {
    Vector2::new(real(x), real(y))
}

fn regions_in<T: Real>(tolerance: f64) {
    let shape = Matrix2::new(2.0, 0.5, 0.5, 1.0);
    let region = Region::<f64, 2>::new(Vector2::new(PI, 1.0), shape, 1.5)
        .with_angles([true, false])
        .cast::<T>();
    // 0.1 past half a turn, and 3 turns further: 2 · 0.01 + 2 · 0.5 · 0.1 · 0.2 + 0.04 = 0.08.
    let state = at::<T>(7.0 * PI + 0.1, 1.2);
    let close = |a: T, b: f64| assert!((num(a) - b).abs() < tolerance, "{a} is not {b}");
    close(region.value(&state), 0.08);
    close(region.offset(&state)[0], 0.1);
    close(region.unwound(&state)[0], PI + 0.1);
    assert_eq!(
        region.unwound(&state)[1],
        state[1],
        "not an angle, so not touched"
    );
    assert!(region.contains(&state) && !region.contains(&at(0.0, 1.0)));
    // The second number is no angle.
    assert!(!region.contains(&at(PI, 1.0 + 2.0 * PI)));

    let nan = at::<T>(f64::NAN, 0.0);
    assert!(!region.contains(&nan) && !Region::everywhere().contains(&nan));
    assert!(!Region::everywhere().contains(&at::<T>(f64::INFINITY, 0.0)));
    assert!(Region::everywhere().contains(&at::<T>(1e6, -1e6)));
}

#[test]
fn a_region_knows_whole_turns() {
    regions_in::<f64>(1e-13);
    regions_in::<f32>(1e-5);
}

fn funnels_in<T: Real>(tolerance: f64) {
    let knots = knots::<T>();
    let funnel = Funnel::new(&knots, real(0.5));
    let t = real::<T>;
    let close = |a: T, b: f64| assert!((num(a) - b).abs() < tolerance, "{a} is not {b}");
    close(funnel.seconds(), 2.0);

    // In the middle of the second step: the center is at 2.5, the squared radius 2.875.
    let region = funnel.region(t(0.75)).unwrap();
    close(region.center[0], 2.5);
    close(region.level, 2.875);
    // The input of the second knot, and the feedback for being off by (0.5, −1).
    close(
        funnel.command(&at(3.0, -1.0), t(0.75)).unwrap()[0],
        10.0 - 0.5 + 2.0,
    );
    close(
        funnel
            .with_limit(t(3.0))
            .command(&at(3.0, -1.0), t(0.75))
            .unwrap()[0],
        3.0,
    );

    // Outside of the region or of the time, and for what makes no sense.
    assert_eq!(funnel.command(&at(4.2, 0.0), t(0.75)), None);
    for age in [-0.1, 2.0, 1e30, f64::NAN, f64::INFINITY] {
        assert_eq!(funnel.command(&at(0.0, 0.0), t(age)), None, "{age}");
    }
    assert_eq!(funnel.command(&at(f64::NAN, 0.0), t(0.75)), None);

    // The squared distances of 2.6 from the first four knots are 1.96, 0.16, 0.36 and 2.56, and the squared radii 4, 3.25,
    // 2.5 and 1.75. So the third is the last one that has it inside, and the second if only a tenth counts.
    let state = at(2.6, 0.0);
    assert_eq!(funnel.entrance(&state, T::one()), Some(t(1.0)));
    close(funnel.entrance(&state, t(0.1)).unwrap(), 0.5);
    assert_eq!(funnel.entrance(&state, t(0.01)), None);
    // Nobody enters at the end.
    assert_eq!(funnel.entrance(&at(-0.5, 0.0), T::one()), None);
}

#[test]
fn a_funnel_moves_along_its_plan() {
    funnels_in::<f64>(1e-13);
    funnels_in::<f32>(1e-5);
}

/// Three stages, for times that are sums of powers of 2, so that ages are exact: a small disk at 0, a funnel that leads there, and everything.
fn stages<T: Real>(knots: &[Knot<T, 2, 1>]) -> [Stage<'_, T, 2, 1, Fixed<T>>; 3] {
    [
        Stage::Hold {
            region: disk(0.0, 1.0),
            policy: say(1.0),
        },
        Stage::Follow(Funnel::new(knots, real(0.5))),
        Stage::Hold {
            region: Region::everywhere(),
            policy: say(3.0),
        },
    ]
}

fn handing_over_in<T: Real>() {
    let knots = knots::<T>();
    let stages = stages(&knots);
    let mut control = Switch::new(&stages);
    let mut ask = |x: f64, dt: f64| {
        let choice: Choice<T, 1> = control
            .step(&at(x, 0.0), Elapsed::seconds(real(dt)))
            .expect("the last stage is everywhere");
        (choice.stage, num(choice.age))
    };
    // Far away, and still there.
    assert_eq!(ask(9.0, 0.0), (2, 0.0));
    assert_eq!(ask(9.0, 0.25), (2, 0.25));
    // At the edge of the funnel, 3.8 of a squared radius of 4: not far enough inside.
    assert_eq!(ask(4.0 + 3.8_f64.sqrt(), 0.25), (2, 0.5));
    // In the middle of it, it starts at the last knot that fits.
    assert_eq!(ask(3.7, 0.25), (1, 0.5));
    // It stays in there up to the edge: a radius of 1.75 around 2.75.
    assert_eq!(ask(2.75 + 1.7, 0.125), (1, 0.625));
    // Pushed out, back to the last stage, with a new age.
    assert_eq!(ask(6.5, 0.125), (2, 0.0));
    // In at the last possible knot. When its time is over, the edge of the next region is good enough.
    assert_eq!(ask(1.0, 0.25), (1, 1.5));
    assert_eq!(ask(0.98, 0.25), (1, 1.75));
    assert_eq!(ask(0.98, 0.25), (0, 0.0));
    // An earlier stage takes over in the middle of a funnel.
    assert_eq!(ask(3.7, 0.25), (1, 0.5));
    assert_eq!(ask(0.85, 0.125), (0, 0.0));
}

#[test]
fn it_hands_over_towards_the_goal() {
    handing_over_in::<f64>();
    handing_over_in::<f32>();
}

#[test]
fn noise_at_the_edge_does_not_make_it_chatter() {
    let stages = [
        Stage::Hold {
            region: disk::<f32>(0.0, 1.0),
            policy: say(1.0),
        },
        Stage::Hold {
            region: Region::everywhere(),
            policy: say(2.0),
        },
    ];
    let changes = |entry: f32| {
        let mut control = Switch::<_, 2, 1, _>::new(&stages).with_entry(entry);
        let mut rng = Rng(5);
        let mut last = None;
        let mut changes = 0;
        for k in 0..2000 {
            // Slowly inward, with noise.
            let x = 1.2 - 4e-4 * f64::from(k) + 0.02 * rng.normal();
            let choice = control.step(&at(x, 0.0), Elapsed::seconds(0.01)).unwrap();
            changes += i32::from(last.is_some_and(|last| last != choice.stage));
            last = Some(choice.stage);
        }
        assert_eq!(last, Some(0));
        changes
    };
    assert!(changes(1.0) > 10);
    assert_eq!(changes(0.7), 1);
}

#[test]
fn what_makes_no_sense_changes_nothing() {
    let knots = knots::<f32>();
    let stages = stages(&knots);
    // Without the stage that is everywhere.
    let mut control = Switch::new(&stages[..2]);
    let start = control.step(&at(3.7, 0.0), Elapsed::START).unwrap();
    assert_eq!((start.stage, start.age), (1, 0.5));
    let before = control.state();
    for (x, dt) in [
        (f64::NAN, 0.1),
        (f64::INFINITY, 0.1),
        (3.0, f32::NAN),
        (3.0, -0.1),
    ] {
        assert_eq!(control.step(&at(x, 0.0), Elapsed::seconds(dt)), None);
        assert_eq!(control.state(), before);
    }
    // A state that nothing is good for. It forgets the funnel, and enters it again afterwards.
    assert_eq!(control.step(&at(50.0, 0.0), Elapsed::seconds(0.1)), None);
    assert_ne!(control.state(), before);
    let again = control.step(&at(3.7, 0.0), Elapsed::seconds(0.1)).unwrap();
    assert_eq!(again, start);

    // Back to what a recording says. A stage that is not there counts as none.
    control.restore(before);
    let next = control.step(&at(3.7, 0.0), Elapsed::seconds(0.1)).unwrap();
    assert_eq!((next.stage, next.age), (1, 0.6));
    let mut short = Switch::new(&stages[..1]);
    short.restore(before);
    assert_eq!(short.step(&at(3.7, 0.0), Elapsed::START), None);
}

/// A policy that expires, gives NaN, or counts how often it is asked.
struct Moody<'a> {
    calls: &'a Cell<u32>,
    lasts: f32,
    gives: f32,
}

impl Policy for Moody<'_> {
    type Scalar = f32;
    type State = Vector2<f32>;
    type Command = Vector1<f32>;

    fn command(&self, _: &Vector2<f32>, age: f32) -> Option<Vector1<f32>> {
        self.calls.set(self.calls.get() + 1);
        (age < self.lasts).then_some(Vector1::new(self.gives))
    }
}

#[test]
fn a_policy_that_gives_up_is_replaced_and_work_is_limited() {
    let calls = Cell::new(0);
    let hold = |lasts, gives| Stage::Hold {
        region: Region::everywhere(),
        policy: Moody {
            calls: &calls,
            lasts,
            gives,
        },
    };
    let stages: [Stage<'_, f32, 2, 1, _>; 3] =
        [hold(9.0, f32::NAN), hold(0.0, 1.0), hold(9.0, 2.0)];
    let mut control = Switch::new(&stages);
    for _ in 0..5 {
        calls.set(0);
        let choice = control.step(&at(0.0, 0.0), Elapsed::seconds(0.01)).unwrap();
        assert_eq!((choice.stage, choice.command[0]), (2, 2.0));
        // Each at most twice.
        assert!(calls.get() <= 6);
    }
}

/// Swings up a pendulum with a pump and an LQR, in the numbers of a chip, with the weak motor of the notes.
#[test]
fn a_pendulum_swings_up_and_stays() {
    struct Pump;
    impl Policy for Pump {
        type Scalar = f32;
        type State = Vector2<f32>;
        type Command = Vector1<f32>;
        fn command(&self, x: &Vector2<f32>, _: f32) -> Option<Vector1<f32>> {
            let excess = 0.125 * x[1] * x[1] - 4.905 * (1.0 + x[0].cos());
            Some(Vector1::new(
                (0.1 * x[1] - 0.3 * x[1] * excess).clamp(-3.0, 3.0),
            ))
        }
    }
    enum Law {
        Pump(Pump),
        Hold(StateFeedback<f32, 2, 1>),
    }
    impl Policy for Law {
        type Scalar = f32;
        type State = Vector2<f32>;
        type Command = Vector1<f32>;
        fn command(&self, x: &Vector2<f32>, age: f32) -> Option<Vector1<f32>> {
            match self {
                Self::Pump(pump) => pump.command(x, age),
                Self::Hold(hold) => Policy::command(hold, x, age),
            }
        }
    }
    let up = Vector2::new(core::f32::consts::PI, 0.0);
    // The gain and the cost-to-go of the LQR in the notes, and the level that they switch at.
    let gain = RowVector2::new(10.741, 2.426);
    let near = Region::new(up, Matrix2::new(15.232, 2.6853, 2.6853, 0.6065), 2.0);
    let stages = [
        Stage::Hold {
            region: near.with_angles([true, false]),
            policy: Law::Hold(StateFeedback::towards(up, gain).with_limit(3.0)),
        },
        Stage::Hold {
            region: Region::everywhere(),
            policy: Law::Pump(Pump),
        },
    ];
    for start in [0.1, -0.5, 20.0] {
        let mut control = Switch::new(&stages);
        let mut x = SVector::<f64, 2>::new(start, 0.0);
        let mut changes = Vec::new();
        for _ in 0..2000 {
            let choice = control.step(&x.cast(), Elapsed::seconds(0.005)).unwrap();
            if changes.last() != Some(&choice.stage) {
                changes.push(choice.stage);
            }
            let u = f64::from(choice.command[0]);
            let rates =
                |x: &Vector2<f64>| Vector2::new(x[1], (u - 0.1 * x[1] - 4.905 * x[0].sin()) / 0.25);
            x = rk4(rates, &x, 0.005);
        }
        assert_eq!(changes, [1, 0], "from {start}");
        assert!((x[0].cos() + 1.0).abs() < 1e-8 && x[1].abs() < 1e-3, "{x}");
    }
}

#[test]
#[should_panic(expected = "a start and an end")]
fn a_funnel_needs_two_knots() {
    let _ = Funnel::new(&knots::<f32>()[..1], 0.1);
}
