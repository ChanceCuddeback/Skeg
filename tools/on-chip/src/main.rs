//! Controllers that hold a system on a chip, for `run.py`, which counts the clock cycles of each step.
//!
//! Each scene is a loop as on real hardware: the state comes in, the controller decides, and the system moves on.
//! Only what lies between [`start`] and [`stop`] counts.
#![no_std]
#![no_main]

use core::{hint::black_box, panic::PanicInfo, task::Poll};

use skeg::{
    Anytime, Controller, Elapsed,
    design::{Sampled, lqr, sample},
    nalgebra::{SMatrix, SVector, Vector1, Vector2, Vector3, Vector4},
    optimize::{
        Decision, Limit, Mpc, Number, Slope, Status, Task,
        exact::ExactMpc,
        ilqr::Ilqr,
        linear::{LinearMpc, LinearTask},
        sets::{Cast, Cone, Range, RoundCone, Set},
        tube::{Careful, Rest, Tube, TubeMpc},
    },
    real::{Real, real},
    safety::{Barriers, SafetyFilter, Verdict, braking},
    sim::rk4,
};

use skeg_body::{Aim, Effort, Feel, Felt, Floating, Follow, Joints, Pose, Seen, Sense, State, Strained, Terrain, Touch, Tree, Trodden, Walk, Wanted, Whole, WholeBody, Wish};
use skeg_body::steps::{Choices, EDGES, Edge, Exact, Falling, Grid, Nearest, PAIRS, PIECES, Pair, Pieces, Planner, Region, Route, Situation, Sparse, TreeSearch};
use skeg_ur::{Ur, ur5e};

#[path = "../../../crates/skeg/examples/cart_pole/model.rs"]
mod model;

#[panic_handler]
fn panic(_: &PanicInfo<'_>) -> ! {
    failed()
}

/// `run.py` stops here and complains.
#[unsafe(no_mangle)]
#[inline(never)]
extern "C" fn failed() -> ! {
    loop {
        black_box(0);
    }
}

/// From here on, the clock runs.
#[unsafe(no_mangle)]
#[inline(never)]
extern "C" fn start() {
    black_box(0);
}

/// The clock stops. Tells how many passes it took, whether it was late, and the first input.
#[unsafe(no_mangle)]
#[inline(never)]
extern "C" fn stop(passes: u32, late: u32, input: u32) {
    black_box((passes, late, input));
}

fn timed<C, const N: usize, const M: usize>(
    control: &mut C,
    state: &SVector<f32, N>,
    seconds: f32,
) -> SVector<f32, M>
where
    C: Controller<Scalar = f32, Input = SVector<f32, N>, Output = Decision<f32, M>>,
{
    let time = Elapsed::seconds(seconds);
    start();
    let decision = black_box(&mut *control).step(black_box(state), time);
    let Some(decision) = black_box(decision) else {
        failed()
    };
    let is_late = decision.status == Status::OutOfTime;
    stop(decision.passes, is_late.into(), decision.input[0].to_bits());
    decision.input
}

/// Evenly spread numbers from -1 to 1 (xorshift).
struct Random(u32);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        f64::from(self.0) / f64::from(u32::MAX) * 2.0 - 1.0
    }
}

/// A random system that is a bit unstable, with gusts, and a strong one every 25 steps, like in
/// `linear_mpc_timing`.
fn linear<C, const N: usize, const M: usize, const H: usize>(
    seed: u32,
    steps: u32,
    controller: impl FnOnce(LinearTask<f64, N, M>) -> Option<C>,
) where
    C: Controller<Scalar = f32, Input = SVector<f32, N>, Output = Decision<f32, M>>,
{
    let mut random = Random(seed);
    let scale = [
        1.0, 0.7071, 0.5774, 0.5, 0.4472, 0.4082, 0.378, 0.3536, 0.3333, 0.3162, 0.3015, 0.2887,
    ];
    let transition = SMatrix::<f64, N, N>::from_fn(|i, j| {
        if i == j {
            1.02
        } else {
            0.1 * random.next() * scale[N - 1]
        }
    });
    let input = SMatrix::<f64, N, M>::from_fn(|_, _| 0.2 * random.next());
    let model = Sampled { transition, input };
    let (error, effort) = (SMatrix::identity(), SMatrix::identity() * 0.1);
    let Ok(task) = LinearTask::new(model, error, effort, Range::within(1.0)) else {
        failed()
    };
    let Some(mut control) = controller(task) else {
        failed()
    };
    let (a, b) = (transition.cast::<f32>(), input.cast::<f32>());
    let mut state = SVector::<f32, N>::zeros();
    for k in 0..steps {
        let input = timed(&mut control, &state, 0.02);
        let size = if k.is_multiple_of(25) { 0.25 } else { 0.01 };
        state = a * state + b * input + SVector::from_fn(|_, _| (size * random.next()) as f32);
        // If the inputs are too weak to hold it, the scene says nothing about a controller.
        if state.amax() > 10.0 {
            failed();
        }
    }
}

/// A size of the linear problem, once for each solver.
macro_rules! linear {
    ($spread:ident, $exact:ident, $seed:literal, $n:literal, $m:literal, $h:literal) => {
        #[unsafe(no_mangle)]
        extern "C" fn $spread(steps: u32, rounds: u32) {
            linear::<_, $n, $m, $h>($seed, steps, |task| {
                let design = LinearMpc::<f64, $n, $m, $h>::new(task, 0.02).ok()?;
                Some(design.cast::<f32>().with_rounds(rounds))
            });
        }

        #[unsafe(no_mangle)]
        extern "C" fn $exact(steps: u32, rounds: u32) {
            linear::<_, $n, $m, $h>($seed, steps, |task| {
                let design = ExactMpc::<f64, $n, $m, $h, { $m * $h }>::new(task, 0.02).ok()?;
                Some(design.cast::<f32>().with_rounds(rounds))
            });
        }
    };
}

/// Two of the states have limits as well, and breaking them has a price.
macro_rules! walls {
    ($name:ident, $solver:ident, $($more:tt)*) => {
        #[unsafe(no_mangle)]
        extern "C" fn $name(steps: u32, rounds: u32) {
            linear::<_, 4, 2, 15>(5, steps, |task| {
                let speeds = SMatrix::<f64, 2, 4>::identity();
                let task = task.with_outputs(speeds, Range::within(0.3));
                let design = $solver::<f64, 4, 2, 15, $($more)*>::new(task, 0.02).ok()?;
                Some(design.with_price(300.0).cast::<f32>().with_rounds(rounds))
            });
        }
    };
}

walls!(linear_walls, LinearMpc, 2);
walls!(exact_walls, ExactMpc, 60, 2);

linear!(linear_2_1_20, exact_2_1_20, 7, 2, 1, 20);
linear!(linear_6_2_20, exact_6_2_20, 5, 6, 2, 20);
linear!(linear_12_4_10, exact_12_4_10, 5, 12, 4, 10);
linear!(linear_12_4_20, exact_12_4_20, 5, 12, 4, 20);

/// Lands a rocket again and again, with gusts, as in the test `cones.rs`. The engine tilts by a slope of 0.3, and the
/// way down has to stay in a cone.
fn land<C>(mut control: C, steps: u32)
where
    C: Controller<Scalar = f32, Input = SVector<f32, 6>, Output = Decision<f32, 3>>,
{
    let mut random = Random(5);
    let mut state = SVector::<f32, 6>::zeros();
    for k in 0..steps {
        if k.is_multiple_of(40) {
            let height = 11.0 + random.next();
            state = SVector::from([
                0.4 * height * random.next(),
                0.4 * height * random.next(),
                height,
                random.next(),
                random.next(),
                -5.0,
            ])
            .cast();
        }
        let input = timed(&mut control, &state, ROCKET_STEP as f32);
        state = Rocket { drag: 0.0 }.next(&state, &input);
        state[3] += 0.02 * random.next() as f32;
    }
}

const ROCKET_STEP: f64 = 0.25;
const ENGINE: RoundCone<f64> = RoundCone {
    slope: 0.3,
    radius: 14.0,
};
const GLIDE: Cone<f64> = Cone { slope: 0.8 };
const GRAVITY: f64 = 9.81;

#[unsafe(no_mangle)]
extern "C" fn cone_rocket(steps: u32, rounds: u32) {
    land(cone_control(rounds), steps);
}

/// Each portion of the work counts as a step.
struct Portions<C>(C);

impl<C: Anytime<Scalar = f32, Output = Decision<f32, 3>>> Controller for Portions<C> {
    type Scalar = f32;
    type Input = C::Input;
    type Output = Decision<f32, 3>;
    type State = ();

    fn step(&mut self, state: &C::Input, time: Elapsed<f32>) -> Option<Decision<f32, 3>> {
        if !self.0.begin(state, time) {
            return None;
        }
        loop {
            stop(1, 0, 0);
            start();
            if let Poll::Ready(decision) = self.0.advance() {
                return decision;
            }
        }
    }
    fn state(&self) {}
    fn restore(&mut self, (): ()) {}
}

/// The same landings, portion by portion.
#[unsafe(no_mangle)]
extern "C" fn cone_portions(steps: u32, rounds: u32) {
    land(Portions(cone_control(rounds)), steps);
}

type Landing = LinearTask<f64, 6, 3, 3, RoundCone<f64>, Cone<f64>>;
type Lander<U, Y> = LinearMpc<f32, 6, 3, 20, 3, U, Y>;

fn cone_task() -> Landing {
    let transition = SMatrix::<f64, 6, 6>::from_fn(|i, j| match (i, j) {
        _ if i == j => 1.0,
        _ if i + 3 == j => ROCKET_STEP,
        _ => 0.0,
    });
    let input = SMatrix::<f64, 6, 3>::from_fn(|i, j| match (i, j) {
        _ if i == j => ROCKET_STEP * ROCKET_STEP / 2.0,
        _ if i == j + 3 => ROCKET_STEP,
        _ => 0.0,
    });
    let error = SVector::from([1.0, 1.0, 1.0, 0.3, 0.3, 0.3]);
    let task = LinearTask::new(
        Sampled { transition, input },
        SMatrix::from_diagonal(&error),
        SMatrix::identity() * 0.1,
        ENGINE,
    );
    let Ok(task) = task else { failed() };
    task.with_outputs(SMatrix::<f64, 3, 6>::identity(), GLIDE)
}

/// Lands at a height.
fn lander<U, Y>(
    task: LinearTask<f64, 6, 3, 3, U, Y>,
    height: f64,
    rounds: u32,
) -> Lander<<U as Cast<f32>>::Output, <Y as Cast<f32>>::Output>
where
    U: Set<f64, 3> + Cast<f32, Output: Set<f32, 3> + Copy> + Copy,
    Y: Set<f64, 3> + Cast<f32, Output: Set<f32, 3> + Copy> + Copy,
{
    let Ok(design) = LinearMpc::<f64, 6, 3, 20, 3, _, _>::new(task, ROCKET_STEP) else {
        failed()
    };
    let hover = Vector3::new(0.0, 0.0, GRAVITY as f32);
    let mut control = design.with_price(1000.0).cast::<f32>().with_rounds(rounds);
    control.set_drift(-task.model.input.cast::<f32>() * hover);
    let place = SVector::from([0.0, 0.0, height as f32, 0.0, 0.0, 0.0]);
    control.set_target(place, hover);
    control
}

fn cone_control(rounds: u32) -> Lander<RoundCone<f32>, Cone<f32>> {
    lander(cone_task(), 0.0, rounds)
}

/// The same with room for gusts, and with or without a backup.
fn careful_lander(
    rounds: u32,
    is_safe: bool,
) -> impl Anytime<Scalar = f32, Input = SVector<f32, 6>, Output = Decision<f32, 3>> {
    let task = cone_task();
    let gusts = SMatrix::<f64, 6, 3>::from_fn(|i, j| if i == j + 3 { 0.02 } else { 0.0 });
    let Ok(gain) = lqr(&task.model, &task.error, &task.effort) else {
        failed()
    };
    let (Ok(tube), Ok(rest)) = (Tube::new(task.model, gain, gusts), Rest::new(&task, gain)) else {
        failed()
    };
    let Some(task) = tube.tighten(&task) else {
        failed()
    };
    // A bit above the tip of the cone.
    let planner = lander(task, 1.0, rounds);
    let control = TubeMpc::new(planner, tube.cast(), Cast::<f32>::cast(&ENGINE));
    if is_safe {
        control.with_backup(rest.cast(), 0.01)
    } else {
        control
    }
}

#[unsafe(no_mangle)]
extern "C" fn cone_tube(steps: u32, rounds: u32) {
    land(careful_lander(rounds, false), steps);
}

#[unsafe(no_mangle)]
extern "C" fn cone_backup(steps: u32, rounds: u32) {
    land(careful_lander(rounds, true), steps);
}

/// The same, but each portion of the work counts as a step.
#[unsafe(no_mangle)]
extern "C" fn cone_backup_portions(steps: u32, rounds: u32) {
    land(Portions(careful_lander(rounds, true)), steps);
}

/// The same for the nonlinear solvers.
#[derive(Clone, Copy)]
struct Rocket {
    drag: f32,
}

impl<S: Real> Task<S, 6, 3, 3> for Rocket {
    fn next<T: Number<S>>(&self, x: &SVector<T, 6>, u: &Vector3<T>) -> SVector<T, 6> {
        let rates = |x: &SVector<T, 6>| {
            let v = Vector3::new(x[3], x[4], x[5]);
            let square = v[0].squared() + v[1].squared() + v[2].squared();
            let speed = (square + T::constant(1e-4)).sqrt() * real::<S>(self.drag.into());
            let pull = |i: usize| u[i] - v[i] * speed;
            let up = pull(2) - real::<S>(GRAVITY);
            SVector::from([v[0], v[1], v[2], pull(0), pull(1), up])
        };
        rk4(rates, x, real::<S>(ROCKET_STEP))
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &SVector<T, 6>, u: &Vector3<T>) -> T {
        let c = T::constant;
        let places = x[0].squared() + x[1].squared() + x[2].squared();
        let speeds = x[3].squared() + x[4].squared() + x[5].squared();
        let push = u[0].squared() + u[1].squared() + (u[2] - c(GRAVITY)).squared();
        places + speeds * c(0.3) + push * c(0.1)
    }
    fn final_cost<T: Number<S>>(&self, x: &SVector<T, 6>) -> T {
        let places = x[0].squared() + x[1].squared() + x[2].squared();
        let speeds = x[3].squared() + x[4].squared() + x[5].squared();
        places * T::constant(5.0) + speeds * T::constant(2.0)
    }
    fn allowed(&self) -> impl Set<S, 3> {
        Cast::<S>::cast(&ENGINE)
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &SVector<T, 6>, _: &Vector3<T>) -> Vector3<T> {
        Vector3::new(x[0], x[1], x[2] * T::constant(GLIDE.slope))
    }
    fn limit(&self, row: usize) -> Limit {
        if row < 2 { Limit::Side } else { Limit::Axis }
    }
}

/// Plans with drag, and lands without.
#[unsafe(no_mangle)]
extern "C" fn cone_ilqr(steps: u32, _: u32) {
    let control = Ilqr::<f32, _, 6, 3, 20, 3>::new(Rocket { drag: 0.05 }, ROCKET_STEP as f32);
    land(control.in_real_time().with_limits(0.01, 3e3), steps);
}

/// How a [`waiting cart`](wait) deals with gusts.
#[derive(Clone, Copy)]
enum Room {
    /// Not at all.
    None,
    /// With the same room at all times.
    Fixed,
    /// The same with a backup.
    Backup,
    /// With more and more room along the plan.
    Growing,
}

/// A cart that waits at a wall in gusts, as in the documentation of `optimize::tube`.
fn wait(steps: u32, rounds: u32, room: Room) {
    let rates = SMatrix::<f64, 2, 2>::new(0.0, 1.0, 0.0, 0.0);
    let model = sample(&rates, &Vector2::new(0.0, 1.0), 0.1);
    let (error, effort) = (SMatrix::identity(), SMatrix::<f64, 1, 1>::new(0.1));
    let push = Range::within(2.0);
    let (Ok(task), Ok(gain)) = (
        LinearTask::new(model, error, effort, push),
        lqr(&model, &error, &effort),
    ) else {
        failed()
    };
    let task = task.with_outputs(SMatrix::<f64, 1, 2>::new(1.0, 0.0), Range::within(1.0));
    let Ok(tube) = Tube::new(model, gain, model.input * 0.2) else {
        failed()
    };
    let planned = match room {
        Room::Fixed | Room::Backup => tube.tighten(&task),
        Room::None | Room::Growing => Some(task),
    };
    let Some(planned) = planned else { failed() };
    let Ok(design) = ExactMpc::<f64, 2, 1, 20, 40, 1>::new(planned, 0.1) else {
        failed()
    };
    let mut planner = design.cast::<f32>().with_rounds(rounds);
    planner.set_target(Vector2::new(1.0, 0.0), Vector1::zeros());
    let Ok(rest) = Rest::new(&planned, gain) else {
        failed()
    };
    let tube = tube.cast::<f32>();
    let (a, b) = (model.transition.cast::<f32>(), model.input.cast::<f32>());
    let mut random = Random(5);
    let mut state = Vector2::<f32>::zeros();
    let mut step = |input: Vector1<f32>| {
        state = a * state + b * input.add_scalar(0.2 * random.next() as f32);
        state
    };
    match room {
        Room::Fixed | Room::Backup => {
            let mut control = TubeMpc::new(planner, tube, Range::within(2.0));
            if matches!(room, Room::Backup) {
                control = control.with_backup(rest.cast(), 1e-3);
            }
            let mut state = Vector2::zeros();
            for _ in 0..steps {
                state = step(timed(&mut control, &state, 0.1));
            }
        }
        Room::None | Room::Growing => {
            if matches!(room, Room::Growing) {
                let Ok(careful) = planner.with_tube(&tube) else {
                    failed()
                };
                planner = careful;
            }
            let mut state = Vector2::zeros();
            for _ in 0..steps {
                state = step(timed(&mut planner, &state, 0.1));
            }
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn tube_none(steps: u32, rounds: u32) {
    wait(steps, rounds, Room::None);
}

#[unsafe(no_mangle)]
extern "C" fn tube_fixed(steps: u32, rounds: u32) {
    wait(steps, rounds, Room::Fixed);
}

#[unsafe(no_mangle)]
extern "C" fn tube_backup(steps: u32, rounds: u32) {
    wait(steps, rounds, Room::Backup);
}

#[unsafe(no_mangle)]
extern "C" fn tube_growing(steps: u32, rounds: u32) {
    wait(steps, rounds, Room::Growing);
}

const CART: model::SwingUp = model::SwingUp {
    step: 0.025,
    force: 5.0,
    rail: 0.4,
};

/// Swings a pendulum up on a cart, as in `ilqr_realtime`.
fn cart_pole<C>(mut control: C, steps: u32)
where
    C: Controller<Scalar = f32, Input = Vector4<f32>, Output = Decision<f32, 1>>,
{
    let mut state = Vector4::new(0.0_f32, 0.0, 3.1, 0.0);
    for _ in 0..steps {
        let input: Vector1<f32> = timed(&mut control, &state, 0.025);
        state = rk4(|x| model::rates::<f32, f32>(x, input[0]), &state, 0.025);
    }
}

#[unsafe(no_mangle)]
extern "C" fn cart_pole_ilqr(steps: u32, _: u32) {
    let control = Ilqr::<f32, _, 4, 1, 30, 2>::new(CART, 0.025);
    cart_pole(control.in_real_time().with_limits(0.01, 3e3), steps);
}

/// The same in gusts, with room for them at the ends of the rail. Finding out how much counts as well.
#[unsafe(no_mangle)]
extern "C" fn tube_ilqr(steps: u32, _: u32) {
    struct Whole(Ilqr<f32, Careful<model::SwingUp, f32, 30, 2>, 4, 1, 30, 2>);

    impl Controller for Whole {
        type Scalar = f32;
        type Input = Vector4<f32>;
        type Output = Decision<f32, 1>;
        type State = ();

        fn step(&mut self, state: &Vector4<f32>, time: Elapsed<f32>) -> Option<Decision<f32, 1>> {
            let decision = self.0.step(state, time);
            let weights = Vector4::new(2.0, 0.04, 2.0, 0.01);
            let plan = self.0.plan().with_feedback(weights, Vector1::new(0.02));
            let gusts = Vector4::new(0.0, 0.02, 0.0, 0.02);
            self.0.task_mut().leave_room(&plan.reach(&gusts));
            decision
        }
        fn state(&self) {}
        fn restore(&mut self, (): ()) {}
    }

    let control = Ilqr::new(Careful::new(CART), 0.025);
    let control = control.in_real_time().with_limits(0.01, 3e3);
    cart_pole(Whole(control), steps);
}

#[unsafe(no_mangle)]
extern "C" fn cart_pole_mpc(steps: u32, passes: u32) {
    let control = Mpc::<f32, _, 4, 1, 30, 2>::new(CART, 0.025);
    cart_pole(control.with_passes(passes), steps);
}

/// A drone with drag, driven by its acceleration, among balls that hang in the air.
struct Drone([Vector4<f32>; 4]);

impl<S: Real> Barriers<S, 6, 3, 4> for Drone {
    fn next<T: Number<S>>(&self, x: &SVector<T, 6>, u: &Vector3<T>) -> SVector<T, 6> {
        let rates = |x: &SVector<T, 6>| {
            let square = x[3].squared() + x[4].squared() + x[5].squared();
            let drag = (square + T::constant(1e-6)).sqrt() * T::constant(0.1);
            let speeding = |i: usize| u[i] - drag * x[i + 3];
            SVector::from([x[3], x[4], x[5], speeding(0), speeding(1), speeding(2)])
        };
        rk4(rates, x, real(0.02))
    }
    fn room<T: Number<S>>(&self, x: &SVector<T, 6>) -> Vector4<T> {
        Vector4::from_fn(|i, _| {
            let ball = self.0[i].map(|x| real::<S>(x.into()));
            let away = [x[0] - ball[0], x[1] - ball[1], x[2] - ball[2]];
            let distance = (away[0].squared() + away[1].squared() + away[2].squared()).sqrt();
            let rate = (away[0] * x[3] + away[1] * x[4] + away[2] * x[5]) / distance;
            braking(distance - ball[3], rate, T::constant(3.0))
        })
    }
}

/// Runs a filter behind somebody who does not look where he is going, and makes sure that nothing gets hit.
fn guard<B, const N: usize, const M: usize, const C: usize>(
    filter: &SafetyFilter<B, f32, M, C>,
    steps: u32,
    wanted: impl Fn(u32, &SVector<f32, N>) -> SVector<f32, M>,
) where
    B: Barriers<f32, N, M, C>,
{
    let mut state = SVector::<f32, N>::zeros();
    for k in 0..steps {
        let wanted = wanted(k, &state);
        start();
        let checked = black_box(filter).check(black_box(&state), &wanted);
        let Some(checked) = black_box(checked) else {
            failed()
        };
        let is_changed = checked.verdict == Verdict::Changed;
        let is_late = checked.verdict == Verdict::Impossible;
        stop(
            1 + u32::from(is_changed),
            is_late.into(),
            checked.input[0].to_bits(),
        );
        state = filter.barriers().next(&state, &checked.input);
        if filter.barriers().room::<f32>(&state).min() < -1e-3 {
            failed();
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn safety_drone(steps: u32, _: u32) {
    let balls = Drone([
        Vector4::new(2.0, 0.3, 0.1, 0.5),
        Vector4::new(4.0, -0.8, -0.2, 0.6),
        Vector4::new(4.2, 1.2, 0.3, 0.4),
        Vector4::new(3.0, 0.0, 1.0, 0.3),
    ]);
    let filter = SafetyFilter::new(balls, Range::within(4.0));
    guard(&filter, steps, |k, x: &SVector<f32, 6>| {
        let side = if (k / 200).is_multiple_of(2) {
            6.0
        } else {
            0.0
        };
        let goal = Vector3::new(side, 0.5, 0.2);
        Vector3::from_fn(|i, _| 3.0 * (goal[i] - x[i]) - 1.5 * x[i + 3])
    });
}

/// A cart between two walls.
struct Rail;

impl<S: Real> Barriers<S, 2, 1, 2> for Rail {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let c = T::constant;
        Vector2::new(
            x[0] + x[1] * c(0.01) + u[0] * c(0.000_05),
            x[1] + u[0] * c(0.01),
        )
    }
    fn room<T: Number<S>>(&self, x: &Vector2<T>) -> Vector2<T> {
        let brake = T::constant(2.0);
        Vector2::new(
            braking(T::one() - x[0], -x[1], brake),
            braking(T::one() + x[0], x[1], brake),
        )
    }
}

#[unsafe(no_mangle)]
extern "C" fn safety_cart(steps: u32, _: u32) {
    let filter = SafetyFilter::new(Rail, Range::within(2.0));
    guard(&filter, steps, |k, _: &Vector2<f32>| {
        Vector1::new(if (k / 200).is_multiple_of(2) {
            2.0
        } else {
            -2.0
        })
    });
}

/// Asks a UR5e something in random states: where the joints are, how fast they move, and how that should change.
fn ask(
    steps: u32,
    mut question: impl FnMut(&Tree<f32, 6>, [&SVector<f32, 6>; 3]) -> SVector<f32, 6>,
) {
    let Ok(arm) = Tree::new(ur5e::links()) else {
        failed()
    };
    let arm = arm.cast::<f32>();
    let mut random = Random(5);
    for _ in 0..steps {
        let mut state =
            |most: f64| SVector::<f32, 6>::from_fn(|_, _| (most * random.next()) as f32);
        let (q, v, a) = (state(3.0), state(3.0), state(10.0));
        start();
        let answer = black_box(question(black_box(&arm), [&q, &v, &a]));
        stop(1, 0, answer[0].to_bits());
        if !answer.iter().all(|x| x.is_finite()) {
            failed();
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn ur5e_torques(steps: u32, _: u32) {
    ask(steps, |arm, [q, v, a]| arm.torques(q, v, a));
}

#[unsafe(no_mangle)]
extern "C" fn ur5e_mass(steps: u32, _: u32) {
    ask(steps, |arm, [q, ..]| arm.mass(q).column(0).into_owned());
}

#[unsafe(no_mangle)]
extern "C" fn ur5e_accelerations(steps: u32, _: u32) {
    ask(steps, |arm, [q, v, a]| arm.accelerations(q, v, a));
}

/// All slopes along the torques.
#[unsafe(no_mangle)]
extern "C" fn ur5e_slopes(steps: u32, _: u32) {
    ask(steps, |arm, [q, v, a]| {
        let torques = SVector::<Slope<f32, 6>, 6>::from(Slope::inputs((*a).into()));
        let answer = arm.accelerations(&q.map(Into::into), &v.map(Into::into), &torques);
        SVector::from(answer[5].slopes)
    });
}

/// A step of the controller, and what to tell the robot.
#[unsafe(no_mangle)]
extern "C" fn ur5e_follow(steps: u32, _: u32) {
    let robot = Ur::<f32>::ur5e();
    let mut control = None;
    ask(steps, |arm, [q, v, a]| {
        let control = control.get_or_insert_with(|| Follow::new(*arm, SVector::repeat(400.0)));
        let joints = Joints {
            positions: *q,
            speeds: *v,
        };
        let wanted = Wanted {
            positions: q * 0.9,
            speeds: v * 0.9,
            accelerations: *a,
        };
        let torques = control.step(&(joints, wanted), Elapsed::seconds(0.002));
        let command = torques.and_then(|torques| robot.command(&joints, &torques));
        command.map_or(SVector::repeat(f32::NAN), |command| command.direct_torque)
    });
}

#[path = "../../../examples/ua-arm/src/table.rs"]
mod table;

/// Somebody follows a path that leads through the table, as in the example `keep_distance`.
#[unsafe(no_mangle)]
extern "C" fn ur5e_guarded(steps: u32, _: u32) {
    let Ok(arm) = Tree::new(ur5e::links()) else {
        failed()
    };
    let arm = arm.cast::<f32>();
    let mut guard = table::Guard::new(arm, 0.05);
    let mut control = Follow::new(arm, SVector::repeat(100.0));
    let mut state = SVector::<f32, 12>::zeros();
    state
        .fixed_rows_mut::<6>(0)
        .copy_from(&table::path::<f32>(0.0).positions);
    for k in 0..steps {
        let [positions, speeds] = table::split(&state);
        let wanted = table::path(f64::from(k) * 0.002);
        let joints = Joints { positions, speeds };
        let Some(wanted) = control.step(&(joints, wanted), Elapsed::seconds(0.002)) else {
            failed()
        };
        start();
        let checked = black_box(&mut guard).check(black_box(&state), &wanted);
        let Some(checked) = black_box(checked) else {
            failed()
        };
        let is_changed = checked.verdict == Verdict::Changed;
        let is_late = checked.verdict == Verdict::Impossible;
        stop(
            1 + u32::from(is_changed),
            is_late.into(),
            checked.input[0].to_bits(),
        );
        state = guard.next(&state, &checked.input);
        if guard.room(&state).min() < -2e-3 {
            failed();
        }
    }
}

#[path = "../../../examples/ua-legs/src/eye.rs"]
mod eye;

#[path = "../../../examples/ua-legs/src/four_legs.rs"]
mod four_legs;

#[path = "../../../examples/ua-legs/src/g1.rs"]
mod g1;

/// No scene jumps, and planning that needs a heap. But the robots say what a jump would need, so this only has the same shape.
mod jump {
    use skeg::nalgebra::SVector;
    use skeg_body::{Floating, Foot, Motor, State};

    #[allow(dead_code, reason = "see above")]
    pub struct Jump<const N: usize, const F: usize, const R: usize> {
        pub robot: Floating<f64, N>,
        pub feet: [Foot<f64>; F],
        pub strongest: SVector<f64, N>,
        pub motors: Option<[Motor<f64>; N]>,
        pub ends: [SVector<f64, N>; 2],
        pub start: State<f64, N>,
        pub goal: State<f64, N>,
        pub air: [usize; 2],
        pub flight: f64,
    }
}

#[path = "../../../examples/ua-legs/src/g1_links.rs"]
mod g1_links;

#[path = "../../../examples/ua-legs/src/explore.rs"]
#[allow(dead_code, reason = "a chip does not explore")]
mod explore;

#[path = "../../../examples/ua-legs/src/humanoid.rs"]
#[allow(dead_code, reason = "a chip does not need all of it")]
mod humanoid;

#[path = "../../../examples/ua-legs/src/motors.rs"]
mod motors;

/// Asks it something in random states.
fn ask_on_legs(
    steps: u32,
    mut question: impl FnMut(&Floating<f32, 12>, &State<f32, 12>, &Whole<f32, 12>) -> Whole<f32, 12>,
) {
    let robot = four_legs::robot().cast::<f32>();
    let mut random = Random(6);
    for _ in 0..steps {
        let mut whole = |most: f64| {
            let mut next = || (most * random.next()) as f32;
            Whole {
                moving: Vector3::from_fn(|_, _| next()),
                turning: Vector3::from_fn(|_, _| next()),
                joints: SVector::from_fn(|_, _| next()),
            }
        };
        let (place, speeds, wanted) = (whole(1.0), whole(3.0), whole(10.0));
        let state = State {
            pose: Pose::origin().moved(&place.moving, &place.turning, 1.0),
            positions: place.joints,
            speeds,
        };
        start();
        let answer = black_box(question(black_box(&robot), black_box(&state), &wanted));
        stop(1, 0, answer.joints[0].to_bits());
        let all = answer.joints.sum() + answer.moving.sum() + answer.turning.sum();
        if !all.is_finite() {
            failed();
        }
    }
}

#[unsafe(no_mangle)]
extern "C" fn legs_forces(steps: u32, _: u32) {
    ask_on_legs(steps, |robot, state, wanted| robot.forces(state, wanted));
}

#[unsafe(no_mangle)]
extern "C" fn legs_mass(steps: u32, _: u32) {
    ask_on_legs(steps, |robot, state, _| {
        let mass = robot.mass(state);
        Whole {
            moving: mass.base.fixed_view::<3, 1>(0, 3).into_owned(),
            turning: mass.coupling.fixed_view::<3, 1>(3, 0).into_owned(),
            joints: mass.joints.column(0).into_owned(),
        }
    });
}

#[unsafe(no_mangle)]
extern "C" fn legs_accelerations(steps: u32, _: u32) {
    ask_on_legs(steps, |robot, state, forces| {
        robot.accelerations(state, forces)
    });
}

/// How the joints should move is known. What do the motors do, and what does the body?
#[unsafe(no_mangle)]
extern "C" fn legs_torques(steps: u32, _: u32) {
    ask_on_legs(steps, |robot, state, wanted| {
        let push = [wanted.moving, wanted.turning];
        let (joints, [moving, turning]) = robot.torques(state, &wanted.joints, &push);
        Whole {
            moving,
            turning,
            joints,
        }
    });
}

/// Four legs, and with `--rounds 1`, their controller knows its motors.
fn on_legs(friction: f64, rounds: u32) -> four_legs::Control<f32> {
    let control = four_legs::control(friction);
    if rounds == 1 {
        control.with_motors(four_legs::motors().map(|motor| motor.cast()))
    } else {
        control
    }
}

/// It stands, and is a bit off: up to about so many m and rad, and five times that per second.
fn stand(steps: u32, off: f64, rounds: u32) {
    let control = on_legs(0.6, rounds);
    let home = four_legs::standing::<f32>();
    let wanted = four_legs::Wanted {
        pose: home.pose,
        moving: Vector3::zeros(),
        speeding: Vector3::zeros(),
    };
    let mut random = Random(7);
    for _ in 0..steps {
        let mut some = |most: f64| Vector3::from_fn(|_, _| (most * random.next()) as f32);
        let mut state = home;
        state.pose = state.pose.moved(&some(off), &some(off), 1.0);
        state.speeds.moving = some(5.0 * off);
        state.speeds.turning = some(5.0 * off);
        let aim = four_legs::aim(&state, &wanted);
        start();
        let effort = black_box(&control).step(black_box(&state), &aim);
        let Some(effort) = black_box(effort) else {
            failed()
        };
        stop(
            1 + effort.rounds,
            u32::from(!effort.is_best),
            effort.torques[0].to_bits(),
        );
    }
}

#[unsafe(no_mangle)]
extern "C" fn legs_stand(steps: u32, rounds: u32) {
    stand(steps, 0.01, rounds);
}

/// Something hit it hard. What it wants is too much for friction, so many numbers are at a limit.
#[unsafe(no_mangle)]
extern "C" fn legs_bumped(steps: u32, rounds: u32) {
    stand(steps, 0.2, rounds);
}

/// It walks and gets hit all the time: `Walk` decides, and `WholeBody` finds the torques for that. The state is one that could be, but it does not follow from the last one.
#[unsafe(no_mangle)]
extern "C" fn legs_walk(steps: u32, rounds: u32) {
    let control = on_legs(0.3, rounds);
    walk_with(
        steps,
        |state, aim| black_box(&control).step(state, aim),
        four_legs::walk(),
        &four_legs::standing(),
        1.0,
        true,
    );
}

/// `Walk` alone.
#[unsafe(no_mangle)]
extern "C" fn legs_decide(steps: u32, _: u32) {
    let control = four_legs::control(0.3);
    walk_with(
        steps,
        |state, aim| black_box(&control).step(state, aim),
        four_legs::walk(),
        &four_legs::standing(),
        1.0,
        false,
    );
}

/// The same, but it plans three steps ahead.
#[unsafe(no_mangle)]
extern "C" fn legs_plan(steps: u32, all: u32) {
    let control = four_legs::control(0.3);
    walk_with(
        steps,
        |state, aim| black_box(&control).step(state, aim),
        four_legs::walk().with_plan(),
        &four_legs::standing(),
        1.0,
        all == 1,
    );
}

#[unsafe(no_mangle)]
extern "C" fn human_plan(steps: u32, _: u32) {
    let control = g1::control(0.4);
    walk_with(
        steps,
        |state, aim| black_box(&control).step(state, aim),
        g1::walk().with_plan(),
        &g1::standing(),
        1.0,
        false,
    );
}

/// It trots, and works out how it moves from its own sensors. They shake.
#[unsafe(no_mangle)]
extern "C" fn legs_sense(steps: u32, _: u32) {
    // Two feet at a time, and all of them in between.
    let standing = |step: u32, f: usize| step % 8 > 5 || (f == 0 || f == 3) == (step % 16 < 8);
    sense_with(steps, four_legs::sense(), &four_legs::standing(), standing);
}

/// It finds out which feet stand from its motors.
#[unsafe(no_mangle)]
extern "C" fn legs_touch(steps: u32, _: u32) {
    touch_with(steps, four_legs::touch(), &four_legs::standing());
}

/// It feels the ground with all feet.
#[unsafe(no_mangle)]
extern "C" fn legs_feel(steps: u32, _: u32) {
    feel_with(steps, four_legs::feel(0.4), &four_legs::standing(), false);
}

/// `Walk` asks for the ground at one place. It does that once for each foot, and twice in a step.
#[unsafe(no_mangle)]
extern "C" fn legs_spot(steps: u32, _: u32) {
    feel_with(steps, four_legs::feel(0.4), &four_legs::standing(), true);
}

#[unsafe(no_mangle)]
extern "C" fn human_feel(steps: u32, _: u32) {
    feel_with(steps, g1::feel(0.4), &g1::standing(), false);
}

#[unsafe(no_mangle)]
extern "C" fn human_spot(steps: u32, _: u32) {
    feel_with(steps, g1::feel(0.4), &g1::standing(), true);
}

/// The same for a humanoid with 29 joints. A foot has four corners.
#[unsafe(no_mangle)]
extern "C" fn human_sense(steps: u32, _: u32) {
    let standing = |step: u32, f: usize| step % 8 > 5 || (f < 4) == (step % 16 < 8);
    sense_with(steps, g1::sense(), &g1::standing(), standing);
}

#[unsafe(no_mangle)]
extern "C" fn human_touch(steps: u32, _: u32) {
    touch_with(steps, g1::touch(), &g1::standing());
}

/// The map of the humanoid, with ground that is a bit rough in each of its cells.
fn mapped(random: &mut Random) -> eye::Map {
    let mut map = g1::map();
    for k in 0..64 * 64 {
        let [x, y] = [k / 64, k % 64].map(|i| (i as f32 - 31.5) * 0.04);
        // Now and then, a cell sticks out so far that a foot cannot stand there.
        let height = if random.next() > 0.98 { 0.05 } else { 0.005 * random.next() as f32 };
        for _ in 0..2 {
            map.see(&Vector3::new(x, y, height), 0.01);
        }
    }
    map
}

/// The camera of a humanoid sees 100 points, in its own axes, and all of them go into the map.
#[unsafe(no_mangle)]
extern "C" fn map_see(steps: u32, _: u32) {
    let mut random = Random(12);
    let (robot, eye) = (g1::robot().cast::<f32>(), g1::eyes()[1].cast());
    let mut map = mapped(&mut random);
    for _ in 0..steps {
        let state = g1::standing::<f32>();
        let points: [Vector3<f32>; 100] = core::array::from_fn(|_| {
            let far = 1.3 + 0.2 * random.next() as f32;
            Vector3::new(1.0, 0.8 * random.next() as f32, 0.5 * random.next() as f32) * far
        });
        start();
        let pose = black_box(&eye).place(&robot, black_box(&state));
        let mut count = 0;
        for point in black_box(&points) {
            let away = pose.turn * point;
            count += u32::from(map.see(&(pose.place + away), eye.doubt(&away)));
        }
        stop(1, 0, count);
    }
}

/// It goes on by a bit. Every few steps, a row of the map has to go.
#[unsafe(no_mangle)]
extern "C" fn map_go(steps: u32, _: u32) {
    let mut random = Random(12);
    let mut map = mapped(&mut random);
    for step in 0..steps {
        let to = Vector2::new(0.008, 0.001) * step as f32;
        start();
        let went = black_box(&mut map).go(black_box(&to), 0.02);
        stop(1, 0, u32::from(went));
    }
}

/// A foot with four corners stands, and corrects all of it.
#[unsafe(no_mangle)]
extern "C" fn map_feel(steps: u32, _: u32) {
    let mut random = Random(12);
    let mut map = mapped(&mut random);
    for _ in 0..steps {
        let foot = [(-0.05, -0.03), (0.12, -0.03), (-0.05, 0.03), (0.12, 0.03)].map(|(x, y)| Vector3::new(x, y, 0.01 * random.next() as f32));
        start();
        let felt = black_box(&mut map).feel(black_box(&foot), 0.01);
        stop(1, 0, u32::from(felt));
    }
}

/// What is the ground like at a place?
#[unsafe(no_mangle)]
extern "C" fn map_spot(steps: u32, _: u32) {
    let mut random = Random(12);
    let map = mapped(&mut random);
    for _ in 0..steps {
        let place = Vector2::new(random.next() as f32, random.next() as f32);
        start();
        let spot = black_box(&map).spot(black_box(&place));
        let Some(spot) = black_box(spot) else { failed() };
        stop(1, 0, spot.height.to_bits());
    }
}

/// Where can a foot stand, within 0.2 m of a place?
#[unsafe(no_mangle)]
extern "C" fn map_safe(steps: u32, _: u32) {
    let mut random = Random(12);
    let map = mapped(&mut random);
    for _ in 0..steps {
        let place = Vector2::new(random.next() as f32, random.next() as f32);
        start();
        let safe = black_box(&map).safe(black_box(&place), 0.2);
        let found = black_box(safe).is_some();
        stop(1, u32::from(!found), 0);
    }
}

/// It looks for limbs that could hit each other, and how to keep them apart.
#[unsafe(no_mangle)]
extern "C" fn human_limbs(steps: u32, _: u32) {
    let (control, limbs) = (g1::control::<f32>(0.4), g1::limbs());
    let mut random = Random(11);
    for _ in 0..steps {
        let mut state = g1::standing::<f32>();
        state.positions = state.positions.map(|x| x + (0.1 * random.next()) as f32);
        state.speeds.joints = state.positions.map(|_| random.next() as f32);
        start();
        let bounds = black_box(&limbs).bounds::<{ g1::JOINTS }, { g1::NEAR }>(control.robot(), black_box(&state));
        let Some(first) = black_box(bounds)[0] else { failed() };
        stop(1, 0, first.least.to_bits());
    }
}

/// Six stairs around a place, as the middle of a foot can be on them.
fn stairs(place: &Vector2<f32>) -> [Option<Region<f32>>; PIECES] {
    let near = (place.x / 0.3) as i32 as f32;
    core::array::from_fn(|i| {
        let from = (near + i as f32 - 2.5) * 0.3 + 0.1;
        let mut edges = [None; EDGES];
        edges[0] = Some(Edge { way: Vector2::x(), most: from + 0.11 });
        edges[1] = Some(Edge { way: -Vector2::x(), most: -from });
        edges[2] = Some(Edge { way: Vector2::y(), most: 1.0 });
        edges[3] = Some(Edge { way: -Vector2::y(), most: 1.0 });
        Some(Region { edges, at: Vector3::new(from, 0.0, 0.1 * i as f32), up: Vector3::z() })
    })
}

/// A humanoid that somebody hit chooses its next three steps on stairs, with this planner: 0 `Exact`, 1 `Nearest`, 2 `Sparse`, 3 `Grid`, 4 `Route`, 5 `TreeSearch`.
#[unsafe(no_mangle)]
extern "C" fn human_choose(steps: u32, which: u32) {
    fn choose(steps: u32, mut planner: impl Planner<f32, 2>) {
        let mut random = Random(14);
        let homes = [Vector2::new(0.0, 0.12), Vector2::new(0.0, -0.12)];
        let mut pairs = [[None; PAIRS]; 2];
        pairs[0][0] = Some(Pair { other: 1, side: Vector2::y(), least: 0.14 });
        pairs[1][0] = Some(Pair { other: 0, side: -Vector2::y(), least: 0.14 });
        for _ in 0..steps {
            let mut some = |most: f64| Vector2::new((most * random.next()) as f32, (most * random.next()) as f32);
            let situation = Situation {
                center: Vector2::zeros(),
                rest: Vector2::new(0.05, 0.03) + some(0.06),
                fall: Falling { rate: 3.8 },
                group: 1,
                left: 0.25,
                seconds: 0.4,
                count: 2,
                sizes: &[4.0, 4.0],
                places: &[homes[0] + some(0.03), homes[1] + some(0.03)],
                homes: &homes,
                heading: 0.0,
                turning: 0.0,
                moving: Vector2::new(0.5, 0.0),
                reach: [0.4, 0.3],
                pairs: &pairs,
                time: Some([0.15, 0.4]),
                ankle: [0.085, 0.03],
            };
            let Some(free) = situation.solve() else { failed() };
            let choices = Choices {
                regions: free.places.map(|place| stairs(&place)),
                kept: Some(free.places[0]),
                switch: 0.01,
            };
            start();
            let plan = black_box(&mut planner).plan(black_box(&situation), black_box(&choices));
            let Some((plan, _)) = black_box(plan) else { failed() };
            stop(1, 0, plan.left.to_bits());
        }
    }
    match which {
        0 => choose(steps, Exact::default()),
        1 => choose(steps, Nearest::default()),
        2 => choose(steps, Sparse::default()),
        3 => choose(steps, Grid::default()),
        4 => choose(steps, Route::default()),
        _ => choose(steps, TreeSearch::default()),
    }
}

/// It looks for flat pieces in a map with stairs, 1 m to each side.
#[unsafe(no_mangle)]
extern "C" fn map_pieces(steps: u32, _: u32) {
    let mut random = Random(15);
    let mut map = g1::map();
    for k in 0..64 * 64 {
        let [x, y] = [k / 64, k % 64].map(|i| (i as f32 - 31.5) * 0.04);
        let height = 0.1 * ((x + 3.1) / 0.3) as i32 as f32 + 0.005 * random.next() as f32;
        for _ in 0..2 {
            map.see(&Vector3::new(x, y, height), 0.01);
        }
    }
    let mut pieces = Pieces::<f32, 16>::default();
    for _ in 0..steps {
        let place = Vector2::new(0.1 * random.next() as f32, 0.1 * random.next() as f32);
        start();
        black_box(&mut pieces).look(black_box(&map), black_box(&place), 1.0);
        let count = black_box(&pieces).iter().count();
        stop(1, 0, count as u32);
    }
}

/// It walks and gets hit all the time.
#[unsafe(no_mangle)]
extern "C" fn human_walk(steps: u32, _: u32) {
    // If it walks, its solver needs 5 to 22 rounds. That is about as much as here.
    let (control, limbs) = (g1::control(0.4), g1::limbs());
    walk_with(
        steps,
        |state, aim| g1::effort(black_box(&control), &limbs, state, aim),
        g1::walk(),
        &g1::standing(),
        0.1,
        true,
    );
}

/// What a robot feels that hardly moves.
fn shaking<const N: usize, const F: usize>(random: &mut Random, home: &State<f32, N>) -> Felt<f32, N, F> {
    let mut some = |most: f64| (most * random.next()) as f32;
    Felt {
        turning: Vector3::from_fn(|_, _| some(0.02)),
        acceleration: Vector3::from_fn(|_, _| some(0.2)) + Vector3::new(0.0, 0.0, 9.81),
        joints: Joints {
            positions: home.positions.map(|x| x + some(0.001)),
            speeds: home.positions.map(|_| some(0.05)),
        },
        standing: [true; F],
    }
}

fn sense_with<const N: usize, const F: usize>(
    steps: u32,
    mut sense: Sense<f32, N, F>,
    home: &State<f32, N>,
    standing: impl Fn(u32, usize) -> bool,
) {
    let mut random = Random(9);
    for step in 0..steps {
        let mut felt = shaking::<N, F>(&mut random, home);
        felt.standing = core::array::from_fn(|f| standing(step, f));
        start();
        let state = black_box(&mut sense).step(black_box(&felt), Elapsed::seconds(0.002));
        let Some(state) = black_box(state) else { failed() };
        stop(1, 0, state.speeds.moving.x.to_bits());
    }
}

fn touch_with<const N: usize, const F: usize, const U: usize>(
    steps: u32,
    mut touch: Touch<f32, N, F, U>,
    home: &State<f32, N>,
) {
    let mut random = Random(10);
    for _ in 0..steps {
        let strained = Strained {
            felt: shaking::<N, F>(&mut random, home),
            torques: home.positions.map(|_| (5.0 * random.next()) as f32),
            planned: [true; F],
        };
        start();
        let touched = black_box(&mut touch).step(black_box(&strained), Elapsed::seconds(0.002));
        let Some(touched) = black_box(touched) else { failed() };
        stop(1, 0, touched.pushes[0].x.to_bits());
    }
}

fn feel_with<const N: usize, const F: usize>(steps: u32, mut feel: Feel<f32, N, F>, home: &State<f32, N>, asks: bool) {
    let mut random = Random(12);
    for _ in 0..steps {
        let mut some = |most: f64| Vector3::from_fn(|_, _| (most * random.next()) as f32);
        let pushes = [Vector3::new(0.0, 0.0, 40.0) + some(5.0); F];
        let mut state = *home;
        state.speeds.moving = some(0.02);
        let trodden = Trodden {
            state,
            touching: [true; F],
            planned: [true; F],
            effort: Some(Effort {
                torques: SVector::zeros(),
                pushes,
                accelerations: Whole::zeros(),
                is_best: true,
                rounds: 0,
            }),
            pushes,
            corrected: some(1e-3),
        };
        if !asks {
            start();
        }
        let footing = black_box(&mut feel).step(black_box(&trodden), Elapsed::seconds(0.002));
        let Some(footing) = black_box(footing) else { failed() };
        if asks {
            let place = Vector2::new(0.2, 0.1);
            start();
            let spot = black_box(&feel).spot(black_box(&place));
            let Some(spot) = black_box(spot) else { failed() };
            stop(1, 0, spot.height.to_bits());
        } else {
            stop(1, 0, footing.friction.to_bits());
        }
    }
}

fn walk_with<const N: usize, const F: usize>(
    steps: u32,
    effort: impl Fn(&State<f32, N>, &Aim<f32, N, F>) -> Option<Effort<f32, N, F>>,
    mut walk: Walk<f32, N, F>,
    home: &State<f32, N>,
    shaken: f64,
    all: bool,
) {
    let mut random = Random(8);
    for _ in 0..steps {
        let mut some = |most: f64| Vector3::from_fn(|_, _| (shaken * most * random.next()) as f32);
        let mut state = *home;
        state.pose = state.pose.moved(&some(0.02), &some(0.03), 1.0);
        state.speeds.moving = some(0.4);
        state.speeds.turning = some(0.3);
        let seen = Seen {
            state,
            touching: [true; F],
            wish: Wish {
                moving: Vector2::new(0.5, 0.0),
                turning: 0.2,
            },
        };
        start();
        let aim = black_box(&mut walk).step(black_box(&seen), Elapsed::seconds(0.002));
        let Some(aim) = black_box(aim) else { failed() };
        if all {
            let Some(effort) = effort(&seen.state, &aim) else {
                failed()
            };
            stop(
                1 + effort.rounds,
                u32::from(!effort.is_best),
                effort.torques[0].to_bits(),
            );
        } else {
            stop(1, 0, aim.accelerations.moving.x.to_bits());
        }
    }
}
