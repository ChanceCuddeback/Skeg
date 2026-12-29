//! Plans for states that are no vectors.
#![cfg(feature = "nalgebra")]

use skeg::{
    Controller, Elapsed, Policy,
    manifold::{Manifold, Noted, Pair, Space},
    nalgebra::{SMatrix, SVector, Scalar, Vector3, Vector4, Vector6},
    optimize::{
        AnyTask, Limit, Mpc, Number, Slope, Status, Task,
        ilqr::Ilqr,
        sets::{Range, Set},
    },
    real::{Real, real},
};

/// How something is turned: from its own axes to those of the room. A unit quaternion, with the real part first. Steps are about its own axes.
#[derive(Clone, Copy, Debug)]
struct Turn<T: Scalar>(Vector4<T>);

impl<T: Scalar + Copy> Turn<T> {
    /// First `other`, then this one.
    fn after<S: Real>(&self, other: &Self) -> Self
    where
        T: Number<S>,
    {
        let ([a, b, c, d], [e, f, g, h]): ([T; 4], [T; 4]) = (self.0.into(), other.0.into());
        Self(Vector4::new(
            a * e - b * f - c * g - d * h,
            a * f + b * e + c * h - d * g,
            a * g - b * h + c * e + d * f,
            a * h + b * g - c * f + d * e,
        ))
    }
}

/// A turn about an axis by its length.
fn exp<S: Real, T: Number<S>>(axis: &Vector3<T>) -> Turn<T> {
    let square: T = squares(axis);
    let c = T::constant;
    // A root has no slope at 0, so the first terms of the series have to do close to it.
    let (cos, share) = if square.value() < real(1e-4) {
        (
            c(1.0) - square * c(1.0 / 8.0) + square * square * c(1.0 / 384.0),
            c(0.5) - square * c(1.0 / 48.0) + square * square * c(1.0 / 3840.0),
        )
    } else {
        let angle = square.sqrt();
        let (sin, cos) = (angle * c(0.5)).sin_cos();
        (cos, sin / angle)
    };
    Turn(Vector4::new(
        cos,
        axis[0] * share,
        axis[1] * share,
        axis[2] * share,
    ))
}

/// The other way round, by at most half a turn.
fn log<S: Real, T: Number<S>>(turn: &Turn<T>) -> Vector3<T> {
    let sign = T::constant(if turn.0[0].value() < S::zero() {
        -1.0
    } else {
        1.0
    });
    let [cos, x, y, z] = turn.0.map(|x| x * sign).into();
    let axis = Vector3::new(x, y, z);
    let square: T = squares(&axis);
    let c = T::constant;
    let share = if square.value() < real(1e-4) {
        c(2.0) + square * c(1.0 / 3.0) + square * square * c(3.0 / 20.0)
    } else {
        let sin = square.sqrt();
        sin.atan2(cos) * c(2.0) / sin
    };
    axis.map(|x| x * share)
}

/// 1 if two turns are the same, and 0 if one is half a turn away from the other. It is smooth.
fn likeness<S: Real, T: Number<S>>(turn: &Turn<T>, other: &Turn<S>) -> T {
    let sum = (0..4).fold(T::zero(), |sum, i| sum + turn.0[i] * other.0[i]);
    sum.squared()
}

impl<S: Real> Manifold<S, 3> for Turn<S> {
    fn plus(&self, step: &Vector3<S>) -> Self {
        self.after::<S>(&exp::<S, S>(step))
    }
    fn minus(&self, from: &Self) -> Vector3<S> {
        from.step_to(self)
    }
}

impl<S: Real> Space<S, 3> for Turn<S> {
    type With<T: Number<S>> = Turn<T>;
    fn origin() -> Self {
        Self(Vector4::x())
    }
    fn moved<T: Number<S>>(&self, step: &Vector3<T>) -> Turn<T> {
        Turn(self.0.map(Into::into)).after::<S>(&exp::<S, T>(step))
    }
    fn step_to<T: Number<S>>(&self, to: &Turn<T>) -> Vector3<T> {
        let [cos, x, y, z] = self.0.into();
        let back = Turn(Vector4::new(cos, -x, -y, -z).map(Into::into));
        log::<S, T>(&back.after::<S>(to))
    }
}

/// How a satellite is turned, and how fast it turns about its own axes.
type Turning<T> = Pair<Turn<T>, 3, Vector3<T>, 3>;

const STEP: f64 = 0.1;

/// Turns until it looks like `goal`, and does not turn any more.
#[derive(Clone, Copy)]
struct Satellite {
    goal: Turn<f64>,
    strongest: f64,
}

impl AnyTask<f64, 6, 3> for Satellite {
    type State = Turning<f64>;

    fn next<T: Number<f64>>(
        &self,
        _: usize,
        Pair(turn, rate): &Turning<T>,
        input: &Vector3<T>,
    ) -> Turning<T> {
        // It is longer than wide, so it wobbles.
        let inertia = [1.0, 1.5, 2.0].map(T::constant);
        let spin = Vector3::from_fn(|i, _| rate[i] * inertia[i]);
        let twist = [
            rate[1] * spin[2] - rate[2] * spin[1],
            rate[2] * spin[0] - rate[0] * spin[2],
            rate[0] * spin[1] - rate[1] * spin[0],
        ];
        let dt = T::constant(STEP);
        let later = Vector3::from_fn(|i, _| rate[i] + (input[i] - twist[i]) / inertia[i] * dt);
        Pair(
            turn.after::<f64>(&exp::<f64, T>(&later.map(|rate| rate * dt))),
            later,
        )
    }

    fn cost<T: Number<f64>>(&self, _: usize, state: &Turning<T>, input: &Vector3<T>) -> T {
        self.off(state) * 0.1 + squares(input) * 0.05
    }

    fn final_cost<T: Number<f64>>(&self, state: &Turning<T>) -> T {
        self.off(state) * 500.0
    }

    fn allowed(&self) -> impl Set<f64, 3> {
        Range::within(self.strongest)
    }
}

impl Satellite {
    /// 0 at the goal. It has no jump anywhere, also not half a turn away.
    fn off<T: Number<f64>>(&self, Pair(turn, rate): &Turning<T>) -> T {
        T::one() - likeness(turn, &self.goal) + squares(rate) * 0.5
    }
}

fn squares<S: Real, T: Number<S>, const N: usize>(x: &SVector<T, N>) -> T {
    x.iter().fold(T::zero(), |sum, x| sum + x.squared())
}

fn turned(x: f64, y: f64, z: f64) -> Turn<f64> {
    exp::<f64, f64>(&Vector3::new(x, y, z))
}

#[test]
fn a_vector_is_a_space() {
    let here = SVector::<f64, 2>::new(1.0, 2.0);
    assert_eq!(here.coordinates(), here);
    assert_eq!(SVector::at(&here), here);
    let varied = here.moved(&SVector::from(Slope::inputs([0.0, 0.0])));
    assert_eq!((varied[1].value, varied[1].slopes), (2.0, [0.0, 1.0]));
    let back = SVector::<f64, 2>::new(0.5, 0.0).step_to(&varied);
    assert_eq!((back[0].value, back[0].slopes), (0.5, [1.0, 0.0]));
}

/// The slopes of a step on a curved state are those of `plus` and `minus`.
#[test]
fn slopes_of_steps_are_right() {
    let task = Satellite {
        goal: turned(0.0, 0.0, 0.0),
        strongest: 1.0,
    };
    let input = Vector3::new(0.3, -0.4, 0.2);
    // Not turned at all, by any angle, and by half a turn.
    for axis in [
        [0.0; 3],
        [1.0, -0.7, 0.4],
        [0.0, 0.0, core::f64::consts::PI],
    ] {
        let here: Turning<f64> = Pair(exp::<f64, f64>(&axis.into()), Vector3::new(1.0, -2.0, 0.5));
        let next = AnyTask::next(&task, 0, &here, &input);
        let steps = SVector::<_, 6>::from(Slope::inputs([0.0; 6]));
        let moved = AnyTask::next(&task, 0, &here.moved(&steps), &input.map(Into::into));
        let step: SVector<_, 6> = next.step_to(&moved);
        for j in 0..6 {
            let mut small = Vector6::zeros();
            small[j] = 1e-6;
            let to = |step| AnyTask::next(&task, 0, &here.plus(&step), &input).minus(&next);
            let change: Vector6<f64> = (to(small) - to(-small)) / 2e-6;
            for i in 0..6 {
                assert!(step[i].value.abs() < 1e-14);
                let slope = step[i].slopes[j];
                assert!(
                    (slope - change[i]).abs() < 1e-8,
                    "{axis:?} {i} {j}: {slope}"
                );
            }
        }
    }
}

/// It turns by more than a whole turn, so no single vector could say where it is.
#[test]
fn a_plan_can_tumble() {
    let task = Satellite {
        goal: turned(0.4, -0.2, 0.1),
        strongest: 3.0,
    };
    let start: Turning<f64> = Pair(turned(0.0, 0.0, 3.0), Vector3::new(0.5, 0.3, 4.0));
    let mut control = Ilqr::<f64, _, 6, 3, 60>::new(task, STEP).with_iterations(300);
    let decision = control.step(&start, Elapsed::seconds(0.0)).unwrap();
    assert_eq!(decision.status, Status::Solved);
    let plan = control.plan();
    let end = Turning::at(plan.end());
    let off: Vector6<f64> = end.minus(&Pair(task.goal, Vector3::zeros()));
    assert!(off.amax() < 0.05, "{off}");
    let whole: f64 = (0..60)
        .map(|k| plan.states().column(k)[5] * STEP)
        .sum::<f64>();
    assert!(whole > 2.0, "it should have gone on turning: {whole}");

    // `Mpc` finds a plan that is as good.
    let cost = |inputs: &SMatrix<f64, 3, 60>| {
        let (mut state, mut sum) = (start, 0.0);
        for k in 0..60 {
            let input = inputs.column(k).into_owned();
            sum += AnyTask::cost(&task, k, &state, &input);
            state = AnyTask::next(&task, k, &state, &input);
        }
        sum + AnyTask::final_cost(&task, &state)
    };
    let mut other = Mpc::<f64, _, 6, 3, 60>::new(task, STEP)
        .with_passes(20_000)
        .with_tolerance(1e-4);
    other.suggest(*control.inputs());
    other.step(&start, Elapsed::seconds(0.0)).unwrap();
    let (ours, theirs) = (cost(control.inputs()), cost(other.inputs()));
    assert!((ours - theirs).abs() < 1e-3 * ours, "{ours} {theirs}");
}

/// Where the x axis of the room points does not matter. For a solver that sees the state as a vector, it does.
#[test]
fn a_turned_room_changes_nothing() {
    let (goal, from) = (turned(0.4, -0.2, 0.1), turned(0.3, 1.0, -0.8));
    let rate = Vector3::new(0.2, -0.3, 1.0);
    let inputs = [
        turned(0.0, 0.0, 0.0),
        turned(2.0, -1.0, 1.5),
        turned(0.0, 3.1, 0.0),
    ]
    .map(|room| {
        let task = Satellite {
            goal: room.after::<f64>(&goal),
            strongest: 0.6,
        };
        let mut control = Ilqr::<f64, _, 6, 3, 30>::new(task, STEP).with_iterations(20);
        let start = Pair(room.after::<f64>(&from), rate);
        control.step(&start, Elapsed::seconds(0.0)).unwrap();
        // Also a bit later, and off the plan.
        let off = start.plus(&Vector6::new(0.01, -0.02, 0.01, 0.0, 0.1, 0.0));
        let command = control.plan().command(&off, 0.04).unwrap();
        (*control.inputs(), command)
    });
    for (other, command) in &inputs[1..] {
        assert!((other - inputs[0].0).amax() < 1e-7);
        assert!((command - inputs[0].1).amax() < 1e-7);
    }
}

/// Coasts for a while, and may only push after that. It must not be too fast, and says how hard it pushed.
struct Late;

/// Where something is and how fast it moves, and how hard it was pushed in the last step.
type Pushed<T> = Noted<SVector<T, 2>, SVector<T, 1>>;

impl AnyTask<f64, 2, 1, 1> for Late {
    type State = Pushed<f64>;
    fn next<T: Number<f64>>(
        &self,
        step: usize,
        state: &Pushed<T>,
        input: &SVector<T, 1>,
    ) -> Pushed<T> {
        // The motor is off at first, and gets weaker the faster it goes.
        let motor = if step < 5 { T::zero() } else { input[0] };
        let push = motor - state.0[1] * 0.5;
        let speed = state.0[1] + push * 0.1;
        Noted(
            SVector::<T, 2>::new(state.0[0] + speed * 0.1, speed),
            SVector::<T, 1>::new(push),
        )
    }
    fn cost<T: Number<f64>>(&self, _: usize, _: &Pushed<T>, input: &SVector<T, 1>) -> T {
        input[0].squared() * 1e-3
    }
    fn final_cost<T: Number<f64>>(&self, state: &Pushed<T>) -> T {
        (state.0[0] - 1.0).squared() * 100.0 + state.0[1].squared() * 10.0
    }
    fn allowed(&self) -> impl Set<f64, 1> {
        Range::within(5.0)
    }
    fn excess<T: Number<f64>>(
        &self,
        _: usize,
        state: &Pushed<T>,
        _: &SVector<T, 1>,
    ) -> SVector<T, 1> {
        SVector::<T, 1>::new(state.1[0] - 1.2)
    }
    fn limit(&self, _: usize) -> Limit {
        Limit::NotAbove
    }
}

/// A limit can be about something that happens during a step, and a model can change from step to step.
#[test]
fn limits_see_what_happened_in_the_step() {
    let check = |inputs: &SMatrix<f64, 1, 25>| {
        let mut state = Noted(SVector::zeros(), SVector::zeros());
        let mut most = f64::MIN;
        for k in 0..25 {
            state = Late.next(k, &state, &inputs.column(k).into_owned());
            most = most.max(state.1[0]);
        }
        assert!((state.0[0] - 1.0).abs() < 0.05, "{state:?}");
        assert!((most - 1.2).abs() < 0.02, "the limit should matter: {most}");
        assert!(inputs.fixed_columns::<5>(0).amax() < 1e-3);
    };
    let start = Noted(SVector::zeros(), SVector::zeros());
    for has_bends in [false, true] {
        let mut control = Ilqr::<f64, _, 2, 1, 25, 1>::new(Late, 0.1);
        if has_bends {
            control = control.with_bends();
        }
        let decision = control.step(&start, Elapsed::seconds(0.0)).unwrap();
        assert_eq!(decision.status, Status::Solved);
        assert!(decision.excess < 0.011, "{}", decision.excess);
        check(control.inputs());
    }
    let mut control = Mpc::<f64, _, 2, 1, 25, 1>::new(Late, 0.1).with_passes(20_000);
    control.step(&start, Elapsed::seconds(0.0)).unwrap();
    check(control.inputs());
}

/// Who writes a [`Task`] for vectors does not have to know about any of this.
#[test]
fn every_task_is_one() {
    struct Slide;
    impl Task<f64, 1, 1> for Slide {
        fn next<T: Number<f64>>(&self, x: &SVector<T, 1>, u: &SVector<T, 1>) -> SVector<T, 1> {
            x + u
        }
        fn cost<T: Number<f64>>(&self, _: usize, x: &SVector<T, 1>, u: &SVector<T, 1>) -> T {
            x[0].squared() + u[0].squared()
        }
        fn final_cost<T: Number<f64>>(&self, x: &SVector<T, 1>) -> T {
            x[0].squared()
        }
        fn allowed(&self) -> impl Set<f64, 1> {
            Range::within(1.0)
        }
    }
    fn next<P: AnyTask<f64, 1, 1, State = SVector<f64, 1>>>(task: &P) -> f64 {
        task.next(
            3,
            &SVector::<f64, 1>::new(1.0),
            &SVector::<f64, 1>::new(2.0),
        )[0]
    }
    assert!((next(&Slide) - 3.0).abs() < 1e-15);
}
