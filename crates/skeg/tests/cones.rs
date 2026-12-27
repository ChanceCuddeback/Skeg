//! Plans with cones against Clarabel: a rocket that lands, and a body on two feet.
#![cfg(feature = "nalgebra")]

mod common;
#[path = "common/plans.rs"]
mod plans;

use core::fmt::Debug;

use common::Rng;
use plans::{Answers, Known};
use skeg::{
    Controller, Elapsed,
    nalgebra::{SMatrix, SVector, Vector3, Vector4},
    optimize::{
        Limit, Mpc, Number, Status, Task,
        ilqr::Ilqr,
        linear::LinearMpc,
        sets::{Both, Cast, Cone, FlatCone, Range, RoundCone, Set},
    },
    real::{Real, real},
    sim::rk4,
};

type Feet<S> = Both<FlatCone<S>, FlatCone<S>, 2, 2>;

/// The plan has to be the one of Clarabel, in both precisions.
fn check<U, Y, const N: usize, const M: usize, const H: usize, const C: usize>(
    name: &str,
    known: &Known<N, M, H, C, U, Y>,
    status: Status,
) where
    U: Set<f64, M> + Copy + Debug + Cast<f32, Output: Set<f32, M> + Copy>,
    Y: Set<f64, C> + Copy + Debug + Cast<f32, Output: Set<f32, C> + Copy>,
{
    let mut control = LinearMpc::<f64, N, M, H, C, U, Y>::new(known.task, 0.1).unwrap();
    if let Some(price) = known.price {
        control = control.with_price(price);
    }
    control.set_drift(known.drift);
    control.set_path(known.targets, known.usual);

    let mut exact = control.with_tolerance(1e-10).with_rounds(200_000);
    let decision = exact.step(&known.start, Elapsed::seconds(0.0)).unwrap();
    let off = (exact.inputs() - known.inputs).amax();
    let states = SMatrix::from_columns(&exact.states(&known.start));
    let off_states = (states - known.states).amax();
    let passes = decision.passes;
    println!("{name}: off by {off:.1e}, {off_states:.1e} after {passes} passes");
    assert_eq!(decision.status, status, "{name}");
    assert!(off < 1e-6 && off_states < 1e-6, "{name}");
    if status == Status::Solved {
        let more = known.cost(exact.inputs()) / known.cost - 1.0;
        assert!(more.abs() < 1e-7, "{name}: {more}");
        assert!(decision.excess < 1e-8, "{name}: {}", decision.excess);
    }

    // On a chip: single precision, and an ordinary tolerance.
    let mut usual = control.cast::<f32>().with_rounds(5000);
    let decision = usual.step(&known.start.cast(), Elapsed::START).unwrap();
    let inputs = usual.inputs().cast::<f64>();
    let off = (inputs - known.inputs).amax();
    let more = known.cost(&inputs) / known.cost - 1.0;
    let (passes, excess) = (decision.passes, decision.excess);
    println!(
        "    in f32, by {off:.1e} after {passes} passes, costs {more:.1e} more, excess {excess:.1e}"
    );
    assert_eq!(decision.status, status, "{name}: {decision:?}");
    if status == Status::Solved {
        assert!(more.abs() < 0.01 && excess < 0.01, "{name}");
    }
    // All inputs are allowed, to the last digit.
    for input in usual.inputs().column_iter() {
        let (input, mut nearest) = (input.into_owned(), input.into_owned());
        usual.task().inputs.project(&mut nearest);
        assert!((input - nearest).amax() <= 1e-6 * input.amax(), "{name}");
    }
}

fn number(answers: &Answers, name: &str, what: &str) -> f64 {
    answers.get::<1, 1>(name, what)[0]
}

#[test]
fn a_rocket_lands_like_that_of_clarabel() {
    let answers = Answers::read(include_str!("reference/cone.txt"));
    for (name, status) in [
        ("rocket0", Status::Solved),
        ("rocket1", Status::Solved),
        ("outside", Status::Stuck),
        ("gust", Status::Stuck),
    ] {
        let number = |what| number(&answers, name, what);
        let engine = RoundCone {
            slope: number("tilt"),
            radius: number("radius"),
        };
        let glide = Cone {
            slope: number("glide"),
        };
        let mut known = Known::<6, 3, 20, 3, _, _>::with_sets(&answers, name, engine, glide);
        known.task.outputs = SMatrix::identity();
        check(name, &known, status);
    }
}

#[test]
fn feet_do_not_slip() {
    let answers = Answers::read(include_str!("reference/cone.txt"));
    for name in ["body0", "body1"] {
        let foot = FlatCone {
            slope: number(&answers, name, "tilt"),
            height: number(&answers, name, "height"),
        };
        let (first, rest) = (foot, foot);
        let feet: Feet<f64> = Both { first, rest };
        let known = Known::<6, 4, 15, 0, _, _>::with_sets(&answers, name, feet, Range::within(0.0));
        check(name, &known, Status::Solved);
    }
}

/// The rocket for the nonlinear solvers. With `drag`, no linear one can plan for it.
#[derive(Clone, Copy)]
struct Rocket {
    error: SVector<f64, 6>,
    last: SMatrix<f64, 6, 6>,
    engine: RoundCone<f64>,
    glide: f64,
    drag: f64,
}

impl Rocket {
    fn new(answers: &Answers, name: &str, drag: f64) -> Self {
        Self {
            error: answers.get::<6, 6>(name, "error").diagonal(),
            last: answers.get(name, "last"),
            engine: RoundCone {
                slope: number(answers, name, "tilt"),
                radius: number(answers, name, "radius"),
            },
            glide: number(answers, name, "glide"),
            drag,
        }
    }
}

impl<S: Real> Task<S, 6, 3, 3> for Rocket {
    fn next<T: Number<S>>(&self, x: &SVector<T, 6>, u: &Vector3<T>) -> SVector<T, 6> {
        let c = T::constant;
        let rates = |x: &SVector<T, 6>| {
            let v = Vector3::new(x[3], x[4], x[5]);
            let speed =
                (v[0].squared() + v[1].squared() + v[2].squared() + c(1e-4)).sqrt() * c(self.drag);
            let pull = |i: usize| u[i] - v[i] * speed;
            SVector::from([v[0], v[1], v[2], pull(0), pull(1), pull(2) - c(9.81)])
        };
        rk4(rates, x, real::<S>(0.25))
    }
    fn cost<T: Number<S>>(&self, step: usize, x: &SVector<T, 6>, u: &Vector3<T>) -> T {
        let c = T::constant;
        let push = u[0].squared() + u[1].squared() + (u[2] - c(9.81)).squared();
        // Nothing can be done about where it starts.
        let errors = if step == 0 { 0.0 } else { 1.0 };
        x.iter()
            .zip(self.error.iter())
            .fold(push * c(0.1), |sum, (x, error)| {
                sum + x.squared() * c(error * errors)
            })
    }
    fn final_cost<T: Number<S>>(&self, x: &SVector<T, 6>) -> T {
        let mut sum = T::zero();
        for i in 0..6 {
            for j in 0..6 {
                sum += x[i] * x[j] * T::constant(self.last[(i, j)]);
            }
        }
        sum
    }
    fn allowed(&self) -> impl Set<S, 3> {
        Cast::<S>::cast(&self.engine)
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &SVector<T, 6>, _: &Vector3<T>) -> Vector3<T> {
        Vector3::new(x[0], x[1], x[2] * T::constant(self.glide))
    }
    fn limit(&self, row: usize) -> Limit {
        if row < 2 { Limit::Side } else { Limit::Axis }
    }
}

/// Both solvers find the plans of Clarabel, and with drag those of IPOPT.
#[test]
fn nonlinear_solvers_land_the_rocket_as_well() {
    let answers = Answers::read(include_str!("reference/cone.txt"));
    for (name, drag) in [
        ("rocket0", 0.0),
        ("rocket1", 0.0),
        ("drag0", 0.05),
        ("drag1", 0.05),
    ] {
        let task = Rocket::new(&answers, name, drag);
        let start: SVector<f64, 6> = answers.get(name, "start");
        let known: SMatrix<f64, 3, 20> = answers.get(name, "inputs");
        let usual: SMatrix<f64, 3, 20> = answers.get(name, "usual");

        let mut exact = Ilqr::<f64, _, 6, 3, 20, 3>::new(task, 0.25)
            .with_iterations(500)
            .with_tolerance(1e-7)
            .with_limits(1e-8, 1e3);
        exact.suggest(usual);
        let mut bent = exact.with_bends();
        let decision = bent.step(&start, Elapsed::seconds(0.0)).unwrap();
        let off = (bent.inputs() - known).amax();
        println!("{name}: DDP is off by {off:.1e} after {decision:?}");
        assert_eq!(decision.status, Status::Solved, "{name}");
        assert!(off < 1e-4, "{name}");
        let decision = exact.step(&start, Elapsed::seconds(0.0)).unwrap();
        let off = (exact.inputs() - known).amax();
        println!("    iLQR is off by {off:.1e} after {decision:?}");
        assert_eq!(decision.status, Status::Solved, "{name}");
        assert!(off < 1e-4, "{name}");

        let mut exact = Mpc::<f64, _, 6, 3, 20, 3>::new(task, 0.25)
            .with_passes(1_000_000)
            .with_tolerance(1e-6)
            .with_limits(1e-7, 1e3);
        exact.suggest(usual);
        let decision = exact.step(&start, Elapsed::seconds(0.0)).unwrap();
        let off = (exact.inputs() - known).amax();
        println!("    MPC by {off:.1e} after {decision:?}");
        assert_eq!(decision.status, Status::Solved, "{name}");
        assert!(off < 1e-4, "{name}");

        let mut rough = Ilqr::<f32, _, 6, 3, 20, 3>::new(task, 0.25).with_tolerance(0.1);
        rough.suggest(usual.cast());
        let decision = rough.step(&start.cast(), Elapsed::seconds(0.0)).unwrap();
        let off = (rough.inputs().cast::<f64>() - known).amax();
        println!("    iLQR in f32 by {off:.1e} after {decision:?}");
        assert_eq!(decision.status, Status::Solved, "{name}");
        // It may break the cone by a centimeter, and uses that.
        assert!(off < 0.3 && decision.excess < 0.01, "{name}");
    }
}

/// The price of the corridor has to climb from 0 to the most that it may be, although the plan leaves it by
/// millimeters only. With the usual weights, that takes thousands of rounds.
#[test]
fn a_hopeless_limit_is_given_up_soon() {
    let answers = Answers::read(include_str!("reference/cone.txt"));
    let engine = RoundCone {
        slope: 0.3,
        radius: 14.0,
    };
    let glide = Cone { slope: 0.8 };
    let mut known = Known::<6, 3, 20, 3, _, _>::with_sets(&answers, "gust", engine, glide);
    known.task.outputs = SMatrix::identity();
    let design = LinearMpc::<f64, 6, 3, 20, 3, _, _>::new(known.task, 0.25).unwrap();
    let mut control = design.with_price(1000.0).cast::<f32>().with_rounds(400);
    control.set_drift(known.drift.cast());
    control.set_path(known.targets.cast(), known.usual.cast());
    let decision = control.step(&known.start.cast(), Elapsed::START).unwrap();
    let off = (decision.input.cast::<f64>() - known.inputs.column(0)).amax();
    println!("off by {off:.1e} after {} passes", decision.passes);
    assert_eq!(decision.status, Status::Stuck);
    assert!(decision.passes < 500 && off < 0.05, "{off} {decision:?}");
}

/// Lands from many places, with gusts and with a new plan in each step, as on a chip.
#[test]
fn a_rocket_lands_in_gusts() {
    let answers = Answers::read(include_str!("reference/cone.txt"));
    let engine = RoundCone {
        slope: 0.3,
        radius: 14.0,
    };
    let glide = Cone { slope: 0.8 };
    let mut known = Known::<6, 3, 20, 3, _, _>::with_sets(&answers, "rocket0", engine, glide);
    known.task.outputs = SMatrix::identity();
    let design = LinearMpc::<f64, 6, 3, 20, 3, _, _>::new(known.task, 0.25).unwrap();
    let mut control = design.with_price(1000.0).cast::<f32>().with_rounds(400);
    control.set_drift(known.drift.cast());
    control.set_target(SVector::zeros(), Vector3::new(0.0, 0.0, 9.81));
    let mut rng = Rng(11);
    let (mut most, mut late) = (0, 0);
    for _ in 0..20 {
        let mut control = control;
        let height = 11.0 + rng.normal();
        let mut state = SVector::<f64, 6>::from_fn(|i, _| match i {
            0 | 1 => 0.35 * height * rng.normal().clamp(-1.0, 1.0),
            2 => height,
            5 => -5.0,
            _ => rng.normal(),
        });
        for k in 0..60 {
            let time = Elapsed::seconds(if k == 0 { 0.0 } else { 0.25 });
            let decision = control.step(&state.cast(), time).unwrap();
            (most, late) = (
                most.max(decision.passes),
                late + u32::from(decision.status == Status::OutOfTime),
            );
            let input = decision.input.cast::<f64>();
            assert!(input.xy().norm() <= 0.3 * input[2] + 1e-5);
            assert!(input.norm() <= 14.0 + 1e-5);
            let gust =
                SVector::<f64, 6>::from_fn(|i, _| if i < 3 { 0.0 } else { 0.01 * rng.normal() });
            let model = &known.task.model;
            state = model.transition * state + model.input * input + known.drift + gust;
            // The pad is not a hole: at the very end, gusts push it around by a few centimeters.
            assert!(state.xy().norm() <= 0.8 * state[2] + 0.06, "{k}: {state}");
        }
        assert!(state.norm() < 0.1, "{state}");
    }
    println!("{most} passes at most, and {late} of 1200 plans were late");
    // One of them can only just stay in the corridor, and would take 490 rounds.
    assert!(late <= 1);
}

/// Numbers in one cone get one weight, whatever their efforts are, and others keep their own.
#[test]
fn a_cone_has_one_weight() {
    let answers = Answers::read(include_str!("reference/cone.txt"));
    let cone = Cone { slope: 0.5 };
    let set = Both::<_, _, 2, 2> {
        first: cone,
        rest: Range::within(1.0),
    };
    let mut known =
        Known::<6, 4, 15, 0, _, _>::with_sets(&answers, "body0", set, Range::within(0.0));
    known.task.effort = SMatrix::from_diagonal(&Vector4::new(0.1, 0.4, 0.1, 0.4));
    let control = LinearMpc::<f64, 6, 4, 15, 0, _, _>::new(known.task, 0.05).unwrap();
    let weights = control.weights().0;
    assert!((weights[0] - weights[1]).abs() < 1e-15);
    assert!((weights[3] / weights[2] - 4.0).abs() < 1e-12);
    let given = Vector4::new(1.0, 4.0, 1.0, 4.0);
    let control = control.with_weights(given, SMatrix::zeros()).unwrap();
    assert_eq!(control.weights().0, &Vector4::new(2.0, 2.0, 1.0, 4.0));
}
