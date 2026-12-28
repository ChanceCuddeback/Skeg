//! Sampling-based control against exact answers. `py/underactuated/policy_search_reference.py` wrote those
//! down: Clarabel for linear plans, and IPOPT for a swing-up.
#![cfg(feature = "nalgebra")]

use core::{cell::Cell, task::Poll};
use std::collections::HashMap;

use skeg::{
    Anytime, Controller, Elapsed, Policy,
    nalgebra::{SMatrix, SVector, Vector1, Vector2, Vector4},
    optimize::{
        Mpc, Number, Task,
        sampling::{Choice, Combine, Noise, SamplingMpc},
        sets::{Range, Set},
    },
    real::{Real, real},
    sim::rk4,
};

/// The answers from Python by name.
fn answers() -> HashMap<&'static str, Vec<f64>> {
    let lines = include_str!("reference/sampling.txt").lines();
    lines
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let (name, values) = line.split_once(" = ").unwrap();
            let values = values.split(' ').map(|value| value.parse().unwrap());
            (name, values.collect())
        })
        .collect()
}

/// A cart on a rail, driven by its acceleration.
#[derive(Clone, Copy)]
struct Cart {
    limit: f64,
}

impl<S: Real> Task<S, 2, 1> for Cart {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let dt = T::constant(0.1);
        Vector2::new(
            x[0] + x[1] * dt + u[0] * dt * dt * T::constant(0.5),
            x[1] + u[0] * dt,
        )
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        x[0].squared() + x[1].squared() * T::constant(0.1) + u[0].squared() * T::constant(0.05)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        (x[0].squared() + x[1].squared()) * T::constant(10.0)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(self.limit))
    }
}

/// How much more than the best plan it costs, on average over some seeds.
fn gap(combine: Combine<f64>, samples: u32, rounds: u32) -> f64 {
    let answers = answers();
    let best = answers["linear.best_cost"][0];
    let start = Vector2::from_column_slice(&answers["linear.start"]);
    let runs = 8;
    let sum: f64 = (0..runs)
        .map(|seed| {
            let mut control =
                SamplingMpc::<f64, _, 2, 1, 15>::new(Cart { limit: 1.5 }, 0.1, combine)
                    .with_noise(Vector1::new(0.5), 3.0)
                    .with_samples(samples, rounds)
                    .with_seed(seed);
            let choice = control.step(&start, Elapsed::seconds(0.0)).unwrap();
            assert!(control.inputs().amax() <= 1.5);
            // Clarabel's limits are exact to 1e-11, so nothing can be better.
            assert!(choice.cost > best - 1e-6, "{} {best}", choice.cost);
            choice.cost / best - 1.0
        })
        .sum();
    sum / f64::from(runs as u8)
}

#[test]
fn more_samples_come_closer_to_the_best_plan() {
    // The elites soon agree, and then they look no further. So they stop at 2 %.
    for (combine, most) in [
        (Combine::Weighted { temperature: 0.02 }, [0.2, 0.01, 1e-4]),
        (Combine::Elites, [0.4, 0.06, 0.04]),
        (Combine::Best, [0.2, 0.02, 1e-3]),
    ] {
        let gaps = [(20, 5), (100, 10), (1000, 20)].map(|(n, rounds)| gap(combine, n, rounds));
        println!("{combine:?}: {gaps:?}");
        assert!(gaps[1] < gaps[0] && gaps[2] < gaps[1]);
        assert!(gaps.iter().zip(most).all(|(gap, most)| *gap < most));
    }
}

/// Drake's pendulum with a motor that cannot lift it: 3 N m, and it would take 4.9.
#[derive(Clone, Copy)]
struct SwingUp;

impl<S: Real> Task<S, 2, 1> for SwingUp {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let c = |x: f64| -> S { real(x) };
        let rates = |x: &Vector2<T>| {
            let torque = u[0] - x[1] * c(0.1) - x[0].sin() * c(9.81 * 0.5);
            Vector2::new(x[1], torque / c(0.25))
        };
        rk4(rates, x, c(0.1))
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        let c = T::constant;
        ((x[0].cos() + T::one()) * c(2.0) + (x[1].squared() + u[0].squared()) * c(0.05)) * c(0.1)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        (x[0].cos() + T::one()) * T::constant(20.0) + x[1].squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(3.0))
    }
}

/// The best plan of IPOPT from 30 starts, against one decision from zeros: hanging down, without a hint.
#[test]
fn a_swing_up_costs_little_more_than_with_ipopt() {
    let answers = answers();
    let best = answers["swing_up.best_cost"][0];
    let hanging = Vector2::zeros();

    // The model and the cost are the same: IPOPT's plan costs what IPOPT says.
    let mut control = SamplingMpc::<f64, _, 2, 1, 25>::new(SwingUp, 0.1, Combine::Best);
    control.suggest(SMatrix::from_column_slice(&answers["swing_up.best"]));
    let mut control = control.with_samples(0, 1);
    let same = control.step(&hanging, Elapsed::seconds(0.0)).unwrap();
    assert!((same.cost - best).abs() < 1e-5, "{} {best}", same.cost);

    // To the solver with slopes, left and right look the same, so it stays where it is.
    let mut smooth = Mpc::<f64, _, 2, 1, 25>::new(SwingUp, 0.1).with_passes(20_000);
    let stuck = smooth.step(&hanging, Elapsed::seconds(0.0)).unwrap();
    assert_eq!(stuck.input, Vector1::zeros());

    for (combine, margin) in [
        (Combine::Weighted { temperature: 0.05 }, 0.15),
        (Combine::Elites, 0.45),
        (Combine::Best, 0.15),
    ] {
        for seed in 0..2 {
            let mut control = SamplingMpc::<f32, _, 2, 1, 25, 0, 10>::new(SwingUp, 0.1, combine)
                .with_noise(Vector1::new(1.5), 4.0)
                .with_samples(2000, 20)
                .with_seed(seed);
            let choice = control.step(&hanging.cast(), Elapsed::START).unwrap();
            let gap = f64::from(choice.cost) / best - 1.0;
            // IPOPT lets its limits go by 3e-8.
            assert!(gap > -1e-5);

            // The rest is only polish: from there, the solver with slopes gets to the best plan of all.
            smooth.suggest(control.inputs().cast());
            smooth.step(&hanging, Elapsed::seconds(0.0)).unwrap();
            let mut plain = SamplingMpc::<f64, _, 2, 1, 25>::new(SwingUp, 0.1, Combine::Best)
                .with_samples(0, 1);
            plain.suggest(*smooth.inputs());
            let polished = plain.step(&hanging, Elapsed::seconds(0.0)).unwrap().cost / best - 1.0;
            println!("{combine:?} {seed}: {gap:.3}, polished {polished:.4}");
            assert!(gap < margin, "{combine:?}: {gap}");
            assert!(polished < 0.02, "{combine:?}: {polished}");
        }
    }
}

/// A finger that can only push a puck, and does not touch it yet. State: where both are, and how fast.
#[derive(Clone, Copy)]
struct Push;

impl<S: Real> Task<S, 4, 1> for Push {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        let c = T::constant;
        // Several short steps, because the contact is stiff.
        let ([mut finger, mut puck, mut fast, mut slide], dt) = ((*x).into(), c(0.01));
        for _ in 0..5 {
            let depth: T = finger - puck;
            let force = if depth.value() > S::zero() {
                depth * c(300.0)
            } else {
                T::zero()
            };
            fast += (u[0] - force) * dt;
            slide += (force - slide * c(3.0)) * dt;
            finger += fast * dt;
            puck += slide * dt;
        }
        Vector4::new(finger, puck, fast, slide)
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector4<T>, u: &Vector1<T>) -> T {
        (x[1] - T::one()).squared() + u[0].squared() * T::constant(1e-4)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        (x[1] - T::one()).squared() * T::constant(10.0)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(10.0))
    }
}

/// As long as the finger does not touch the puck, no small change moves it. So the solver with slopes sees
/// no reason to do anything. The margin is for a puck that slid too far, because nothing can pull it back.
#[test]
fn it_finds_contact_where_slopes_are_zero() {
    let start = Vector4::new(0.0_f32, 0.2, 0.0, 0.0);
    let mut smooth = Mpc::<f32, _, 4, 1, 30>::new(Push, 0.05);
    let stuck = smooth.step(&start, Elapsed::START).unwrap();
    assert!(stuck.input[0].abs() < 1e-3, "{stuck:?}");

    for combine in [
        Combine::Weighted { temperature: 0.05 },
        Combine::Elites,
        Combine::Best,
    ] {
        let mut control = SamplingMpc::<f32, _, 4, 1, 30>::new(Push, 0.05, combine)
            .with_noise(Vector1::new(3.0), 5.0)
            .with_samples(50, 2);
        let (mut state, mut time) = (start, Elapsed::START);
        for _ in 0..80 {
            let choice = control.step(&state, time).unwrap();
            state = Push.next(&state, &choice.input);
            time = Elapsed::seconds(0.05);
        }
        println!("{combine:?}: {state:?}");
        assert!((state[1] - 1.0).abs() < 0.1, "{combine:?}: {state}");
    }
}

const STEPS: usize = 12;

/// Counts how often the model is asked, and can turn nasty.
#[derive(Clone, Copy)]
struct Counted<'a> {
    calls: &'a Cell<u32>,
    /// The speed from which on the model gives NaN.
    broken_from: f64,
    /// How far it may go.
    wall: f64,
}

impl<S: Real> Task<S, 2, 1, 1> for Counted<'_> {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        self.calls.set(self.calls.get() + 1);
        let mut next = Cart { limit: 1.0 }.next(x, u);
        if next[1].value() > real(self.broken_from) {
            next[0] = T::constant(f64::NAN);
        }
        next
    }
    fn cost<T: Number<S>>(&self, step: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        Task::<S, 2, 1>::cost(&Cart { limit: 1.0 }, step, x, u)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        Task::<S, 2, 1>::final_cost(&Cart { limit: 1.0 }, x)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(1.0))
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &Vector2<T>, _: &Vector1<T>) -> Vector1<T> {
        Vector1::new(x[0] - T::constant(self.wall))
    }
}

type Control<'a> = SamplingMpc<f32, Counted<'a>, 2, 1, STEPS, 1, 4>;

const RULES: [Combine<f32>; 3] = [
    Combine::Weighted { temperature: 0.5 },
    Combine::Elites,
    Combine::Best,
];

fn free(calls: &Cell<u32>) -> Counted<'_> {
    Counted {
        calls,
        broken_from: f64::INFINITY,
        wall: f64::INFINITY,
    }
}

fn control(task: Counted<'_>, combine: Combine<f32>) -> Control<'_> {
    SamplingMpc::new(task, 0.1, combine)
        .with_noise(Vector1::new(0.5), 2.0)
        .with_samples(20, 3)
}

#[test]
fn each_portion_is_one_simulation_at_most() {
    let calls = Cell::new(0);
    let mut noise = Noise::new(1);
    for combine in RULES {
        for broken_from in [f64::INFINITY, 0.3, -1.0] {
            let task = Counted {
                broken_from,
                ..free(&calls)
            };
            let mut control = control(task, combine);
            for _ in 0..30 {
                let state = Vector2::new(noise.normal::<f32>(), noise.normal::<f32>());
                calls.set(0);
                assert!(control.begin(&state, Elapsed::seconds(0.1)));
                assert_eq!(calls.get(), 0);
                let (mut all, mut portions) = (0, 0);
                let choice = loop {
                    calls.set(0);
                    let answer = control.advance();
                    portions += 1;
                    all += calls.get();
                    assert!(calls.get() <= STEPS as u32);
                    if let Poll::Ready(choice) = answer {
                        break choice;
                    }
                };
                // Two to start, and three rounds of 20 variations, 4 elites and the average.
                assert!(portions <= 2 + 3 * (20 + 4 + 1), "{portions}");
                if let Some(choice) = choice {
                    assert_eq!(all, choice.rollouts * STEPS as u32);
                    assert!(choice.input[0].abs() <= 1.0);
                    assert!(choice.cost <= choice.before);
                }
            }
        }
    }
}

/// Whenever time is up, at most three more portions are needed, and the plan is no worse than the last one.
#[test]
fn it_can_be_wrapped_up_at_any_moment() {
    let calls = Cell::new(0);
    let state = Vector2::new(1.0, 0.0);
    for combine in RULES {
        let mut first = None;
        for portions in 0..80 {
            let mut control = control(free(&calls), combine);
            assert!(control.begin(&state, Elapsed::START));
            if (0..portions).any(|_| control.advance().is_ready()) {
                break;
            }
            control.wrap_up();
            let mut more = 0;
            let choice = loop {
                more += 1;
                if let Poll::Ready(choice) = control.advance() {
                    break choice.expect("a valid state");
                }
            };
            assert!(more <= 3, "{combine:?} {portions}: {more}");
            assert!(choice.cost <= choice.before);
            // It uses what it has seen until then.
            if portions > 10 {
                assert!(choice.cost < choice.before, "{combine:?} {portions}");
            }
            first.get_or_insert(choice.before);
        }
        assert!(first.is_some());
    }
}

#[test]
fn nonsense_gives_nothing_and_is_forgotten() {
    let calls = Cell::new(0);
    for combine in RULES {
        let mut control = control(free(&calls), combine);
        let good = Vector2::new(1.0, 0.0);
        control.step(&good, Elapsed::START).unwrap();
        let before = control.state();
        for (state, time) in [
            (Vector2::new(f32::NAN, 0.0), Elapsed::START),
            (Vector2::new(0.0, f32::INFINITY), Elapsed::START),
            (good, Elapsed::seconds(f32::NAN)),
            (good, Elapsed::seconds(-1.0)),
        ] {
            assert_eq!(control.step(&state, time), None);
            assert_eq!(control.advance(), Poll::Ready(None));
        }
        // Nothing that it can do from here makes sense.
        control.task_mut().broken_from = -10.0;
        assert_eq!(control.step(&good, Elapsed::START), None);
        // A limit that is NaN is not one that is kept.
        control.task_mut().broken_from = f64::INFINITY;
        control.task_mut().wall = f64::NAN;
        assert_eq!(control.step(&good, Elapsed::START), None);
        assert_eq!(control.state(), before);
    }
}

/// Some variations lead to NaN. They do not count, and the others still do.
#[test]
fn it_steers_around_nan() {
    let calls = Cell::new(0);
    for combine in RULES {
        let task = Counted {
            broken_from: 0.45,
            ..free(&calls)
        };
        // It has to go up, and must not be faster than 0.45.
        let start = Vector2::new(-1.0, 0.0);
        let mut control = control(task, combine).with_samples(100, 5);
        let choice = control.step(&start, Elapsed::START).unwrap();
        assert!(choice.cost.is_finite() && choice.cost < choice.before * 0.8);
        let top = control.plan().states().row(1).max();
        assert!(top > 0.2 && top <= 0.45, "{combine:?}: {top}");

        // A plan that breaks down from a new state is given up for zeros.
        let fast = Vector2::new(-1.0, 0.44);
        let choice = control.step(&fast, Elapsed::START).unwrap();
        assert!(choice.cost.is_finite());
    }
}

#[test]
fn it_keeps_other_limits_if_it_can() {
    let calls = Cell::new(0);
    for combine in RULES {
        let task = Counted {
            wall: 0.05,
            ..free(&calls)
        };
        // It rolls toward the wall, and full brakes stop it after 4.5 cm.
        let start = Vector2::new(0.0, 0.3);
        // Without a wall, it would not brake that hard.
        let mut careless = control(free(&calls), combine).with_samples(100, 5);
        careless.step(&start, Elapsed::START).unwrap();
        let furthest = careless.plan().states().row(0).max();
        assert!(furthest > 0.055, "{combine:?}: {furthest}");
        let mut control = control(task, combine).with_samples(100, 5);
        let mut state = start;
        let mut time = Elapsed::START;
        for _ in 0..20 {
            let choice = control.step(&state, time).unwrap();
            assert!(choice.excess < 1e-3, "{combine:?}: {choice:?}");
            state = Cart { limit: 1.0 }.next(&state, &choice.input);
            assert!(state[0] < 0.051);
            time = Elapsed::seconds(0.1);
        }
        // From here, it cannot, and says so.
        let choice = control
            .step(&Vector2::new(0.1, 1.0), Elapsed::seconds(0.1))
            .unwrap();
        assert!(choice.excess > 0.2, "{combine:?}: {choice:?}");
    }
}

/// The rest of the plan moves to the front, and time adds up.
#[test]
fn a_plan_moves_on_with_time() {
    let calls = Cell::new(0);
    let plan = SMatrix::<f32, 1, STEPS>::from_fn(|_, k| k as f32 * 0.05);
    let state = Vector2::zeros();
    let start = || {
        let mut control = control(free(&calls), Combine::Best).with_samples(0, 1);
        control.suggest(plan);
        control
    };
    let mut control = start();
    let first = |choice: Option<Choice<f32, 1>>| choice.unwrap().input;
    assert_eq!(
        first(control.step(&state, Elapsed::seconds(0.0))),
        Vector1::new(0.0)
    );
    assert_eq!(
        first(control.step(&state, Elapsed::seconds(0.2))),
        Vector1::new(0.1)
    );
    assert_eq!(control.inputs().column(STEPS - 1), plan.column(STEPS - 1));
    // Two times 0.04 s are almost a step, but one is not.
    assert_eq!(
        first(control.step(&state, Elapsed::seconds(0.04))),
        Vector1::new(0.1)
    );
    assert_eq!(
        first(control.step(&state, Elapsed::seconds(0.04))),
        Vector1::new(0.15)
    );
    // An interrupted decision counts as time as well.
    let mut control = start();
    assert!(control.begin(&state, Elapsed::seconds(0.1)));
    assert_eq!(
        first(control.step(&state, Elapsed::seconds(0.1))),
        Vector1::new(0.1)
    );
    // After the end of the plan, it starts again from zeros.
    assert_eq!(
        first(control.step(&state, Elapsed::seconds(5.0))),
        Vector1::new(0.0)
    );
}

#[test]
fn it_does_the_same_again_from_a_saved_state() {
    let calls = Cell::new(0);
    for combine in RULES {
        let mut control = control(free(&calls), combine);
        let state = Vector2::new(1.0, 0.0);
        control.step(&state, Elapsed::START).unwrap();
        let saved = control.state();
        let next = control.step(&state, Elapsed::seconds(0.1));
        // The noise goes on, so that it does not try the same again.
        assert_ne!(control.step(&state, Elapsed::START), next);
        control.restore(saved);
        assert_eq!(control.step(&state, Elapsed::seconds(0.1)), next);

        let plan = control.plan();
        assert_eq!(plan.states().column(0), state);
        let command = plan.command(&state, 0.0).unwrap();
        assert_eq!(command, next.unwrap().input);

        // It made the best plan again from its seed. That is the same one, and costs what it says.
        let mut plain = SamplingMpc::<f32, _, 2, 1, STEPS, 1, 4>::new(free(&calls), 0.1, combine)
            .with_samples(0, 1);
        plain.suggest(*control.inputs());
        let again = plain.step(&state, Elapsed::START);
        assert!((again.unwrap().cost - next.unwrap().cost).abs() < 1e-6);
    }
}

/// In `f32` as well as in `f64`, with the same noise. One round, because later ones start from what differs.
#[test]
fn single_precision_is_enough() {
    let calls = Cell::new(0);
    let state = Vector2::new(1.0_f64, 0.0);
    let mut single = control(free(&calls), RULES[0]).with_samples(200, 1);
    let choice = single.step(&state.cast(), Elapsed::START).unwrap();
    let mut double = SamplingMpc::<f64, _, 2, 1, STEPS, 1, 4>::new(
        free(&calls),
        0.1,
        Combine::Weighted { temperature: 0.5 },
    )
    .with_noise(Vector1::new(0.5), 2.0)
    .with_samples(200, 1);
    let other = double.step(&state, Elapsed::seconds(0.0)).unwrap();
    assert!((f64::from(choice.cost) / other.cost - 1.0).abs() < 1e-5);
    assert!((single.inputs().cast::<f64>() - double.inputs()).amax() < 1e-4);
}

/// Mean, spread and fourth moment of the noise, and that numbers have nothing to do with the next one.
#[test]
fn the_noise_is_almost_normal() {
    let mut noise = Noise::new(9);
    let count = 200_000;
    let numbers: Vec<f64> = (0..count).map(|_| noise.normal()).collect();
    let mean = |f: &dyn Fn(usize) -> f64| (1..count).map(f).sum::<f64>() / (count - 1) as f64;
    // The scatter of these averages is at most 0.005 for the first three, and 0.02 for the last one.
    assert!(mean(&|i| numbers[i]).abs() < 0.01);
    assert!((mean(&|i| numbers[i].powi(2)) - 1.0).abs() < 0.015);
    assert!(mean(&|i| numbers[i] * numbers[i - 1]).abs() < 0.01);
    assert!((mean(&|i| numbers[i].powi(4)) - 2.9).abs() < 0.08);
    let ups = (0..count).filter(|_| noise.sign::<f32>() > 0.0).count();
    assert!(ups.abs_diff(count / 2) < 1000, "{ups}");

    let single: SVector<f32, 4> = SVector::from_fn(|_, _| Noise::new(3).normal());
    let double: SVector<f64, 4> = SVector::from_fn(|_, _| Noise::new(3).normal());
    assert_eq!(single.cast::<f64>(), double);
}
