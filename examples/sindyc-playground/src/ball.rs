//! The real thing: a ball in a landscape with two valleys and a hill between them, which somebody pushes.
//!
//! Nothing else in this app may look at [`rates`], because that is the secret to find.

use skeg::{
    nalgebra::{Vector2, Vector3},
    sim::rk4,
};

/// Position and speed.
pub type State = Vector2<f64>;

/// The time between two measurements, in s.
pub const DT: f64 = 0.05;
/// How many steps of the simulation there are in that time.
const PARTS: usize = 5;
/// How much the speed slows it down.
const FRICTION: f64 = 0.2;

/// The terms of the second equation, v' = x - 0.2 v + u - x³: the powers of x, v and u, and how much of each.
pub const SECRET: [([usize; 3], f64); 4] = [
    ([1, 0, 0], 1.0),
    ([0, 1, 0], -FRICTION),
    ([0, 0, 1], 1.0),
    ([3, 0, 0], -1.0),
];

/// How fast position and speed change under a push.
pub fn rates(state: &State, push: f64) -> State {
    let (x, v) = (state.x, state.y);
    State::new(v, x - x * x * x - FRICTION * v + push)
}

/// How high the ground is, if the ball feels its slope.
pub fn height(x: f64) -> f64 {
    0.25 * x.powi(4) - 0.5 * x * x
}

/// The ball after [`DT`], with a push that depends on time and state.
pub fn step(state: &State, time: f64, push: impl Fn(f64, &State) -> f64) -> State {
    let dt = DT / PARTS as f64;
    let mut state = *state;
    for k in 0..PARTS {
        let start = time + k as f64 * dt;
        // The time is a state as well, so that the push is smooth within a step.
        let mut all = Vector3::new(state.x, state.y, start);
        all = rk4(
            |s: &Vector3<f64>| {
                let state = State::new(s.x, s.y);
                let r = rates(&state, push(s.z, &state));
                Vector3::new(r.x, r.y, 1.0)
            },
            &all,
            dt,
        );
        state = State::new(all.x, all.y);
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_secret_is_what_the_ball_does() {
        let (state, push) = (State::new(0.7, 1.3), 0.4);
        let sum: f64 = SECRET
            .iter()
            .map(|(powers, c)| {
                let values = [state.x, state.y, push];
                let factors = values.iter().zip(powers);
                c * factors
                    .map(|(value, n)| value.powf(*n as f64))
                    .product::<f64>()
            })
            .sum();
        assert!((rates(&state, push).y - sum).abs() < 1e-12);
    }

    #[test]
    fn the_ball_rolls_into_a_valley() {
        let mut state = State::new(0.1, 0.0);
        for _ in 0..2000 {
            state = step(&state, 0.0, |_, _| 0.0);
        }
        assert!((state - State::new(1.0, 0.0)).norm() < 1e-3);
        assert!(height(1.0) < height(0.0));
    }
}
