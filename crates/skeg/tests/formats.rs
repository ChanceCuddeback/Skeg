//! Each saved state begins with the number of its format. This checks that another number is refused, and that nobody
//! changes a format without a new number.
#![cfg(all(feature = "nalgebra", feature = "serde"))]

use core::fmt::Debug;

use serde::{Serialize, de::DeserializeOwned};
use skeg::{
    Constant, Controller, Elapsed,
    design::{lqr, sample},
    feedback::{Lqg, StateFeedback},
    health::Health,
    kalman::{Actuated, Estimate, Kalman, LinearMotion, ScalarSensor, Verdict},
    nalgebra::{Matrix1, Matrix2, RowVector2, SVector, Vector1, Vector2},
    optimize::{
        Mhe, Mpc, Number, Observed, Optimizer, Problem, Task,
        exact::ExactMpc,
        ilqr::Ilqr,
        linear::{LinearMpc, LinearTask},
        sampling::{Combine, SamplingMpc},
        sets::{Everything, Range, Set},
        tube::{Rest, Tube, TubeMpc},
    },
    pid::{Gains, Pid, Tracking},
    real::Real,
    region::{Region, Stage, Switch},
    seek::{ExtremumSeeker, Wiggle},
    tune::Tuner,
};

/// A box on ice, with everything that a solver may ask about it.
#[derive(Clone, Copy)]
struct Slide;

impl<S: Real> Task<S, 2, 1, 1> for Slide {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        Vector2::new(x[0] + x[1], x[1] + u[0])
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        x[0].squared() + u[0].squared()
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        x[0].squared()
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Everything
    }
}

impl<S: Real> Observed<S, 2, 1, 1, 1> for Slide {
    fn next<T: Number<S>>(
        &self,
        x: &Vector2<T>,
        _: &SVector<S, 1>,
        push: &Vector2<T>,
        _: S,
    ) -> Vector2<T> {
        x + push
    }
    fn reading<T: Number<S>>(&self, x: &Vector2<T>) -> Vector1<T> {
        Vector1::new(x[0])
    }
    fn noise(&self) -> Vector1<S> {
        Vector1::new(S::one())
    }
}

impl<S: Real> Problem<S, 2, 1> for Slide {
    fn cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        x[0].squared() + x[1].squared()
    }
    fn allowed(&self) -> impl Set<S, 2> {
        Everything
    }
}

/// What is in a state, without the numbers: `n` for a whole one and `x` for any other. The number of a format stays.
fn layout(state: &impl Debug) -> String {
    let text = format!("{state:?}");
    let mut layout = String::new();
    let mut rest = text.as_str();
    while let Some(first) = rest.chars().next() {
        let is_name = layout.ends_with(|c: char| c.is_alphanumeric() || "_<".contains(c));
        let digits = rest.find(|c: char| !(c.is_ascii_digit() || ".-+e".contains(c)));
        let number = &rest[..digits.unwrap_or(rest.len())];
        if !is_name && number.contains(|c: char| c.is_ascii_digit()) {
            layout.push(if number.contains(['.', 'e']) {
                'x'
            } else {
                'n'
            });
            rest = &rest[number.len()..];
        } else {
            layout.push(first);
            rest = &rest[first.len_utf8()..];
        }
    }
    layout
}

/// Checks the numbers at some places in the bytes: that of the state, and those of the states in it.
#[track_caller]
fn check<S>(state: &S, numbers: &[(usize, u8)], expected: &str)
where
    S: Serialize + DeserializeOwned + PartialEq + Debug,
{
    let mut space = [0; 1024];
    let bytes = postcard::to_slice(state, &mut space).unwrap().to_vec();
    assert_eq!(postcard::from_bytes::<S>(&bytes).as_ref(), Ok(state));
    assert_eq!(numbers[0].0, 0, "the number of the format comes first");
    for &(place, number) in numbers {
        assert_eq!(bytes[place], number, "at byte {place} of {bytes:?}");
        for other in (0..=u8::MAX).filter(|other| *other != number) {
            let mut bytes = bytes.clone();
            bytes[place] = other;
            assert!(
                postcard::from_bytes::<S>(&bytes).is_err(),
                "it read format {other}"
            );
        }
    }
    // As it was before there were numbers.
    assert!(
        postcard::from_bytes::<S>(&bytes[1..]).is_err(),
        "it read a state without a number"
    );
    assert_eq!(
        layout(state),
        expected,
        "What this saves has changed. Then bytes from before must not be read any more: count up the number of its format, \
         and write that into CHANGELOG.md. If only a name changed, change it here."
    );
}

fn start() -> Estimate<f32, 2> {
    Estimate::new(Vector2::zeros(), Matrix2::identity())
}

/// A step, so that what is `None` at first is there as well.
#[track_caller]
fn after<C: Controller<Scalar: Real>>(
    mut control: C,
    input: &C::Input,
    seconds: C::Scalar,
) -> C::State {
    let output = control.step(input, Elapsed::seconds(seconds));
    assert!(output.is_some(), "it must do a step");
    control.state()
}

#[test]
fn simple_controllers() {
    let gains = Gains {
        proportional: 1.0_f32,
        integral: 1.0,
        derivative: 0.0,
    };
    let error = Tracking {
        target: 1.0,
        measured: 0.0,
    };
    check(
        &after(Pid::new(gains, -1.0, 1.0), &error, 0.1),
        &[(0, 1)],
        "PidState { format: Format<1>, integral: x, derivative: x, last: Some(x) }",
    );
    let wiggle = Wiggle {
        amplitude: 0.1_f32,
        hertz: 1.0,
    };
    let seeker = ExtremumSeeker::new(wiggle, 1.0, 0.0, 1.0);
    check(
        &after(seeker, &0.5, 0.1),
        &[(0, 1)],
        "SeekerState { format: Format<1>, best: x, phase: x, average: Some(x) }",
    );
    let tuner = Tuner::<f32, 2>::new(Vector2::zeros(), Vector2::repeat(1.0), 0.1);
    check(
        &after(tuner, &0.5, 0.1),
        &[(0, 1)],
        "TunerState { format: Format<1>, best: [[x, x]], change: [[x, x]], usual: Some(x), noise: Noise { words: [n, n, n, n] }, trials: n }",
    );
    let stages = [Stage::Hold {
        region: Region::<f32, 2>::everywhere(),
        policy: Constant::<_, Vector2<f32>, _>::new(Vector1::new(0.0)),
    }];
    check(
        &after(Switch::new(&stages), &Vector2::zeros(), 0.1),
        &[(0, 101)],
        "SwitchState { format: Format<101>, active: Some((n, x)) }",
    );
}

#[test]
fn filters() {
    let mut health = Health::<f32, 1>::new(2, 4.0);
    let verdict = Verdict {
        sensor: 0,
        accepted: true,
        surprise: 1.0,
        lean: 0.0,
        values: 1,
    };
    let _ = (health.judge(&verdict), health.judge(&verdict));
    check(
        &health.state(),
        &[(0, 101)],
        "HealthState { format: Format<101>, tallies: [Tally { readings: n, values: n, surprise: x, lean: x, status: Some(Healthy) }] }",
    );

    let sensor = ScalarSensor::new(RowVector2::new(1.0, 0.0), 1.0);
    let motion = LinearMotion::constant_velocity(1.0);
    check(
        &Kalman::new(motion, sensor, start()).state(),
        &[(0, 1)],
        "KalmanState { format: Format<1>, known: RootEstimate { estimate: Estimate { mean: [[x, x]], covariance: [[x, x], [x, x]] }, root: [[x, x], [x, x]] }, shared: Offset([[x, x]]) }",
    );
    let lqg = Lqg::new(
        Kalman::new(
            Actuated::new(motion, Vector2::new(0.0, 1.0)),
            sensor,
            start(),
        ),
        StateFeedback::new(RowVector2::new(1.0, 1.0)),
    );
    check(
        &lqg.state(),
        &[(0, 1), (1, 1)],
        "LqgState { format: Format<1>, filter: KalmanState { format: Format<1>, known: RootEstimate { estimate: Estimate { mean: [[x, x]], covariance: [[x, x], [x, x]] }, root: [[x, x], [x, x]] }, shared: Offset([[x, x]]) }, command: [[x]] }",
    );
    let mhe = Mhe::<f32, _, 2, 1, 1, 2, 1>::new(Slide, start());
    check(
        &mhe.state(),
        &[(0, 1)],
        "MheState { format: Format<1>, before: RootEstimate { estimate: Estimate { mean: [[x, x]], covariance: [[x, x], [x, x]] }, root: [[x, x], [x, x]] }, count: n, inputs: [[x], [x]], readings: [[x], [x]], is_read: [[false, false]], gaps: [[x, x]], unknown: [[x, x], [x, x]], limits: Limits { prices: [[x], [x]], weight: x } }",
    );
}

#[test]
fn planners() {
    check(
        &Mpc::<f32, _, 2, 1, 2, 1>::new(Slide, 0.1).state(),
        &[(0, 1)],
        "MpcState { format: Format<1>, track: Track { inputs: [[x], [x]], states: [[x, x], [x, x]], end: [[x, x]], gains: [[[[x], [x]], [[x], [x]]]] }, limits: Limits { prices: [[x], [x]], weight: x }, passed: x }",
    );
    check(
        &Ilqr::<f32, _, 2, 1, 2, 1>::new(Slide, 0.1).state(),
        &[(0, 1)],
        "IlqrState { format: Format<1>, track: Track { inputs: [[x], [x]], states: [[x, x], [x, x]], end: [[x, x]], gains: [[[[x], [x]], [[x], [x]]]] }, prices: Prices { prices: [[x], [x]], weight: x }, passed: x, caution: Caution { size: x, pace: x } }",
    );
    let sampling = SamplingMpc::<f32, _, 2, 1, 2, 1>::new(Slide, 0.1, Combine::Best);
    check(
        &sampling.state(),
        &[(0, 1)],
        "SamplingState { format: Format<1>, from: [[x, x]], inputs: [[x], [x]], passed: x, noise: Noise { words: [n, n, n, n] } }",
    );
    check(
        &Optimizer::<f32, _, 2, 1>::new(Slide).state(),
        &[(0, 1)],
        "OptimizerState { format: Format<1>, choice: [[x, x]], limits: Limits { prices: [[x]], weight: x } }",
    );
}

#[test]
fn planners_for_linear_models() {
    let model = sample(
        &Matrix2::new(0.0, 1.0, 0.0, 0.0),
        &Vector2::new(0.0, 1.0),
        0.1,
    );
    let (error, effort, push) = (Matrix2::identity(), Matrix1::new(0.1), Range::within(2.0));
    let gain = lqr(&model, &error, &effort).unwrap();
    let task = LinearTask::new(model, error, effort, push)
        .unwrap()
        .with_outputs(RowVector2::new(1.0, 0.0), Range::within(1.0));
    check(
        &LinearMpc::<f64, 2, 1, 2, 1>::new(task, 0.1)
            .unwrap()
            .state(),
        &[(0, 1)],
        "LinearMpcState { format: Format<1>, inputs: [[x], [x]], input_prices: [[x], [x]], outputs: [[x], [x]], output_prices: [[x], [x]], passed: x }",
    );
    check(
        &ExactMpc::<f64, 2, 1, 2, 4, 1>::new(task, 0.1)
            .unwrap()
            .state(),
        &[(0, 1)],
        "ExactMpcState { format: Format<1>, pushes: [[x, x, x, x]], passed: x }",
    );

    let tube = Tube::new(model, gain, model.input * 0.2).unwrap();
    let task = tube.tighten(&task).unwrap();
    let planner = LinearMpc::<f64, 2, 1, 2, 1>::new(task, 0.1).unwrap();
    let careful =
        TubeMpc::new(planner, tube, push).with_backup(Rest::new(&task, gain).unwrap(), 1e-3);
    // The planner in it has its own.
    check(
        &after(careful, &Vector2::new(0.1, 0.0), 0.0),
        &[(0, 1), (1, 1)],
        "TubeMpcState { format: Format<1>, planner: LinearMpcState { format: Format<1>, inputs: [[x], [x]], input_prices: [[x], [x]], outputs: [[x], [x]], output_prices: [[x], [x]], passed: x }, planned: Some([[[x, x]], [[x, x]]]), backup: Some(Backup { plan: [[x], [x]], steps: n, step: n, place: [[x, x]], hold: [[x]] }), surprises: n, rescues: n }",
    );
}
