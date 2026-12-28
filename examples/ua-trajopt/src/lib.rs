//! Trajectory optimization, after the chapter of that name in *Underactuated Robotics*.
//!
//! The problems that several binaries share, and a controller that keeps a system on a plan.

use skeg::{
    nalgebra::{self, SMatrix, SVector, Vector1, Vector2, Vector4, matrix},
    optimize::{Number, Slope},
    sim::rk4,
};
use skeg_lab_optimal::{
    System, Trajectory,
    systems::{Acrobot, CartPole, Pendulum, jacobian, varying},
    transcription::{Guess, Limits, Problem},
};

use core::f64::consts::PI;

/// From hanging at rest to `goal` at rest with 21 knots and the cost `∫ 10 u² dt + time · T`.
fn swing<S: System<N, 1>, const N: usize>(
    system: S,
    goal: SVector<f64, N>,
    duration: (f64, f64),
    limit: f64,
    time: f64,
) -> Problem<S, N, 1> {
    let mut problem = Problem::new(system, 21, duration);
    problem.start = Limits::at(SVector::zeros());
    problem.end = Limits::at(goal);
    problem.input = Limits::within(Vector1::new(limit));
    problem.cost.input = matrix![10.0];
    problem.cost.time = time;
    problem
}

/// The pendulum of the notes, with a torque of at most 3 N m.
pub fn pendulum() -> (Problem<Pendulum, 2, 1>, Guess<2, 1>) {
    let goal = Vector2::new(PI, 0.0);
    let problem = swing(Pendulum::default(), goal, (1.0, 10.0), 3.0, 0.0);
    (problem, Guess::line(Vector2::zeros(), goal, 4.0))
}

/// The cart-pole of the notes, with any force.
pub fn cart_pole() -> (Problem<CartPole, 4, 1>, Guess<4, 1>) {
    let goal = Vector4::new(0.0, PI, 0.0, 0.0);
    let problem = swing(CartPole::default(), goal, (2.0, 8.0), f64::INFINITY, 1.0);
    (problem, Guess::line(Vector4::zeros(), goal, 4.0))
}

/// The acrobot of the notes, with a torque of at most 8 N m, and the guess that the notes give.
pub fn acrobot() -> (Problem<Acrobot, 4, 1>, Guess<4, 1>) {
    let goal = Vector4::new(PI, 0.0, 0.0, 0.0);
    let problem = swing(Acrobot::default(), goal, (1.0, 4.0), 8.0, 1.0);
    let guess = Guess {
        times: vec![0.0, 0.2, 1.4, 2.0, 4.0],
        states: vec![
            Vector4::zeros(),
            Vector4::new(0.35, -0.71, 2.63, -5.34),
            Vector4::new(-1.19, 0.77, -6.87, 15.17),
            Vector4::new(1.12, 2.48, 5.99, -3.22),
            goal,
        ],
        inputs: vec![Vector1::zeros(); 5],
    };
    (problem, guess)
}

/// Plays the inputs of a plan from `start` in `steps` steps, without looking at the state.
pub fn play<const N: usize>(
    system: &impl System<N, 1>,
    plan: &Trajectory<N, 1>,
    start: &SVector<f64, N>,
    steps: usize,
) -> Vec<SVector<f64, N>> {
    follow(system, plan, &[], start, steps)
}

/// The gains of a finite-horizon LQR along a plan, one for each of `steps` steps: what to add to the planned input for
/// each unit that the state is off.
pub fn gains<const N: usize>(
    system: &impl System<N, 1>,
    plan: &Trajectory<N, 1>,
    q: &SMatrix<f64, N, N>,
    r: f64,
    end: &SMatrix<f64, N, N>,
    steps: usize,
) -> Vec<SMatrix<f64, 1, N>> {
    let dt = plan.end() / steps as f64;
    let mut cost = *end;
    let mut gains = Vec::with_capacity(steps);
    for k in (0..steps).rev() {
        let t = (k as f64 + 0.5) * dt;
        let (x, u) = (plan.state(t), plan.input(t));
        let a = jacobian(&rk4(
            |x| system.rates::<f64, Slope<f64, N>>(x, &u.map(Number::<f64>::constant)),
            &varying(&x),
            dt,
        ));
        let b = jacobian(&rk4(
            |x| system.rates::<f64, Slope<f64, 1>>(x, &varying(&u)),
            &x.map(Number::<f64>::constant),
            dt,
        ));
        let pull = b.transpose() * cost;
        let gain = -(pull * a) / (r * dt + (pull * b)[0]);
        cost = q * dt + a.transpose() * cost * (a + b * gain);
        cost = (cost + cost.transpose()) * 0.5;
        gains.push(gain);
    }
    gains.reverse();
    gains
}

/// Follows a plan from `start` with these gains, one for each step. Without gains, it only plays the inputs.
pub fn follow<const N: usize>(
    system: &impl System<N, 1>,
    plan: &Trajectory<N, 1>,
    gains: &[SMatrix<f64, 1, N>],
    start: &SVector<f64, N>,
    steps: usize,
) -> Vec<SVector<f64, N>> {
    let dt = plan.end() / steps as f64;
    system.simulate(start, dt, steps, |t, x| {
        let planned = plan.input(t + 0.5 * dt);
        let k = (t / dt).round() as usize;
        gains
            .get(k)
            .map_or(planned, |gain| planned + gain * (x - plan.state(t)))
    })
}

/// `count` times from the start to the end of a plan.
pub fn times<const N: usize, const M: usize>(plan: &Trajectory<N, M>, count: usize) -> Vec<f64> {
    (0..=count)
        .map(|i| plan.end() * i as f64 / count as f64)
        .collect()
}

/// Element `i` of each vector.
pub fn element<const N: usize>(vectors: &[SVector<f64, N>], i: usize) -> Vec<f64> {
    vectors.iter().map(|v| v[i]).collect()
}
