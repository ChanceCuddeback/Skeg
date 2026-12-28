//! The mountain car (S&B Example 10.1): an engine too weak to climb the hill
//! directly has to swing back and forth to build up speed.

use rand::{Rng, RngExt};

use crate::env::{DiscreteActions, Environment, Step};

/// Position and velocity of an underpowered car in a valley.
///
/// Actions are full throttle in reverse (0), coast (1) and full throttle forward
/// (2). Every step costs −1 until the car reaches the right edge at `x = 0.5`.
/// Episodes start at rest at a random position in `[−0.6, −0.4)`.
#[derive(Clone, Debug, PartialEq)]
pub struct MountainCar {
    /// Steps after which an episode is truncated.
    pub max_steps: usize,
    position: f64,
    velocity: f64,
    steps: usize,
}

impl MountainCar {
    /// Range of the position. The goal is its upper end; the lower end is a wall
    /// that stops the car.
    pub const POSITION: (f64, f64) = (-1.2, 0.5);
    /// Range of the velocity.
    pub const VELOCITY: (f64, f64) = (-0.07, 0.07);

    /// A car whose episodes are cut off after `max_steps`.
    pub fn new(max_steps: usize) -> Self {
        Self {
            max_steps,
            position: -0.5,
            velocity: 0.0,
            steps: 0,
        }
    }

    /// `[POSITION, VELOCITY]`, in the form that the feature maps take.
    pub const fn bounds() -> [(f64, f64); 2] {
        [Self::POSITION, Self::VELOCITY]
    }

    /// Start an episode in a state of your choice, and return the observation.
    pub fn reset_to(&mut self, position: f64, velocity: f64) -> Vec<f64> {
        self.position = position;
        self.velocity = velocity;
        self.steps = 0;
        vec![position, velocity]
    }
}

impl Default for MountainCar {
    fn default() -> Self {
        Self::new(10_000)
    }
}

impl Environment for MountainCar {
    type Action = usize;

    fn observation_dim(&self) -> usize {
        2
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.reset_to(rng.random_range(-0.6..-0.4), 0.0)
    }

    fn step(&mut self, action: usize) -> Step {
        assert!(action < 3, "mountain car has 3 actions, got {action}");
        let throttle = action as f64 - 1.0;
        let (v_lo, v_hi) = Self::VELOCITY;
        let (x_lo, x_hi) = Self::POSITION;
        self.velocity = (self.velocity + 0.001 * throttle - 0.0025 * (3.0 * self.position).cos())
            .clamp(v_lo, v_hi);
        self.position = (self.position + self.velocity).clamp(x_lo, x_hi);
        if self.position <= x_lo {
            self.velocity = 0.0;
        }
        self.steps += 1;
        let terminated = self.position >= x_hi;
        Step {
            observation: vec![self.position, self.velocity],
            reward: -1.0,
            terminated,
            truncated: !terminated && self.steps >= self.max_steps,
        }
    }
}

impl DiscreteActions for MountainCar {
    fn num_actions(&self) -> usize {
        3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Steps until the episode ends under `policy`, and whether it reached the goal.
    fn drive(policy: impl Fn(&[f64]) -> usize) -> (usize, bool) {
        let mut car = MountainCar::new(1000);
        let mut obs = car.reset_to(-0.5, 0.0);
        for t in 1.. {
            let step = car.step(policy(&obs));
            if step.done() {
                return (t, step.terminated);
            }
            obs = step.observation;
        }
        unreachable!()
    }

    #[test]
    fn full_throttle_is_not_enough() {
        assert_eq!(drive(|_| 2), (1000, false));
    }

    #[test]
    fn pushing_along_the_velocity_reaches_the_goal() {
        // Energy pumping: always accelerate the way the car already moves.
        let (steps, reached) = drive(|obs| if obs[1] < 0.0 { 0 } else { 2 });
        assert!(reached && steps < 200, "{steps} steps");
    }

    #[test]
    fn the_left_wall_stops_the_car() {
        let mut car = MountainCar::default();
        car.reset_to(-1.19, -0.07);
        let step = car.step(0);
        assert_eq!(step.observation, [-1.2, 0.0]);
        assert!(!step.done());
    }
}
