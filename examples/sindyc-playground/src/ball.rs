//! The real thing: a ball in a landscape with two valleys and a hill between them, which somebody pushes.
//!
//! Nothing else in this app may look at [`World::rates`], because that is the secret to find.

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

/// Terms with the powers of x, v and u, and how much of each.
pub type Terms = &'static [([usize; 3], f64)];

/// What makes the two valleys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum World {
    /// The ground. The force is a sum of powers: v' = x - 0.2 v + u - x³.
    Ground,
    /// A bowl, and a magnet under its middle that pushes the ball away. That is weaker further out, so the force is a
    /// fraction: v' = 2 x / (1 + x²) - x - 0.2 v + u.
    Magnet,
}

impl World {
    /// The secret as one fraction: the terms above and below the line.
    pub const fn secret(self) -> (Terms, Terms) {
        match self {
            Self::Ground => (
                &[
                    ([1, 0, 0], 1.0),
                    ([0, 1, 0], -FRICTION),
                    ([0, 0, 1], 1.0),
                    ([3, 0, 0], -1.0),
                ],
                &[([0, 0, 0], 1.0)],
            ),
            Self::Magnet => (
                &[
                    ([1, 0, 0], 1.0),
                    ([0, 1, 0], -FRICTION),
                    ([0, 0, 1], 1.0),
                    ([3, 0, 0], -1.0),
                    ([2, 1, 0], -FRICTION),
                    ([2, 0, 1], 1.0),
                ],
                &[([0, 0, 0], 1.0), ([2, 0, 0], 1.0)],
            ),
        }
    }

    /// The secret in words.
    pub const fn answer(self) -> &'static str {
        match self {
            Self::Ground => "x' = v   and   v' = x - 0.2 v + u - x³",
            Self::Magnet => "x' = v   and   v' = (x - 0.2 v + u - x³ - 0.2 x² v + x² u) / (1 + x²)",
        }
    }

    /// How fast position and speed change under a push.
    pub fn rates(self, state: &State, push: f64) -> State {
        let (x, v) = (state.x, state.y);
        let force = match self {
            Self::Ground => x - x.powi(3),
            Self::Magnet => 2.0 * x / (1.0 + x * x) - x,
        };
        State::new(v, force - FRICTION * v + push)
    }

    /// How high the ground would be if only it made the force.
    pub fn height(self, x: f64) -> f64 {
        match self {
            Self::Ground => 0.25 * x.powi(4) - 0.5 * x * x,
            Self::Magnet => 0.5 * x * x - (x * x).ln_1p(),
        }
    }
}

/// The ball after [`DT`], with a push that depends on time and state.
pub fn step(world: World, state: &State, time: f64, push: impl Fn(f64, &State) -> f64) -> State {
    let dt = DT / PARTS as f64;
    let mut state = *state;
    for k in 0..PARTS {
        let start = time + k as f64 * dt;
        // The time is a state as well, so that the push is smooth within a step.
        let mut all = Vector3::new(state.x, state.y, start);
        all = rk4(
            |s: &Vector3<f64>| {
                let state = State::new(s.x, s.y);
                let r = world.rates(&state, push(s.z, &state));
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

    const WORLDS: [World; 2] = [World::Ground, World::Magnet];

    #[test]
    fn the_secret_is_what_the_ball_does() {
        let (state, push) = (State::new(0.7, 1.3), 0.4);
        let sum = |terms: Terms| -> f64 {
            let values = [state.x, state.y, push];
            let term = |powers: &[usize; 3]| -> f64 {
                let factors = values.iter().zip(powers);
                factors.map(|(value, n)| value.powf(*n as f64)).product()
            };
            terms.iter().map(|(powers, c)| c * term(powers)).sum()
        };
        for world in WORLDS {
            let (top, bottom) = world.secret();
            assert!((world.rates(&state, push).y - sum(top) / sum(bottom)).abs() < 1e-12);
        }
    }

    #[test]
    fn the_height_goes_with_the_force() {
        for world in WORLDS {
            for x in [-1.5, 0.3, 1.0] {
                let slope = (world.height(x + 1e-5) - world.height(x - 1e-5)) / 2e-5;
                let force = world.rates(&State::new(x, 0.0), 0.0).y;
                assert!((slope + force).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn the_ball_rolls_into_a_valley() {
        for world in WORLDS {
            let mut state = State::new(0.1, 0.0);
            for _ in 0..2000 {
                state = step(world, &state, 0.0, |_, _| 0.0);
            }
            assert!((state - State::new(1.0, 0.0)).norm() < 1e-3);
        }
    }
}
