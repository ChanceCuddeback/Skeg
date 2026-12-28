//! Shared pieces for the linear quadratic regulators examples.

use skeg_lab_optimal::{
    System,
    skeg::{
        nalgebra::{SMatrix, SVector, Vector1, Vector6},
        optimize::Number,
        real::{Real, real},
    },
};

/// A robot that balances on a ball, seen from the side (the ballbot of the notes).
///
/// The state is `(x, θ, φ)` and its rates: the position of the ball, its angle, and the angle of the robot relative to the ball,
/// all angles against the clock seen from the front. A motor between the two turns them against each other.
///
/// The ball rolls without slipping, so `x = −r θ`. The state still has both, as a simulator that knows nothing of
/// rolling would. The force that keeps the ball from slipping follows from the constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ballbot {
    /// Mass of the ball in kg.
    pub ball: f64,
    /// Its inertia in kg m².
    pub ball_inertia: f64,
    /// Its radius in m.
    pub radius: f64,
    /// Mass of the robot in kg.
    pub bot: f64,
    /// Its inertia about its center of mass in kg m².
    pub bot_inertia: f64,
    /// How high its center of mass is above that of the ball in m.
    pub height: f64,
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for Ballbot {
    /// Those of the notebook.
    fn default() -> Self {
        Self {
            ball: 5.0,
            ball_inertia: 0.02,
            radius: 0.1,
            bot: 4.0,
            bot_inertia: 0.018,
            height: 0.05,
            gravity: 9.81,
        }
    }
}

impl Ballbot {
    /// `F` of `F x = 0`: rolling couples the positions, and so also their rates.
    pub fn rolling(&self) -> SMatrix<f64, 2, 6> {
        let r = self.radius;
        SMatrix::from_row_slice(&[
            1.0, r, 0.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, r, 0.0,
        ])
    }
}

impl System<6, 1> for Ballbot {
    fn rates<S: Real, T: Number<S>>(&self, x: &Vector6<T>, u: &Vector1<T>) -> Vector6<T> {
        let c = real::<S>;
        // The lean of the robot, and how fast it turns.
        let (sin, cos) = (x[1] + x[2]).sin_cos();
        let whirl = x[4] + x[5];
        let lever = self.bot * self.height;
        // Everything that the ball has to move along, with its own turning at the ground.
        let mass = self.ball + self.bot + self.ball_inertia / (self.radius * self.radius);
        let inertia = self.bot_inertia + lever * self.height;
        // mass · ẍ − lever cos · α = push and −lever cos · ẍ + inertia · α = turn, for the robot's α.
        let push = u[0] / c(self.radius) - sin * whirl * whirl * c(lever);
        let turn = u[0] + sin * c(lever * self.gravity);
        let coupling = cos * c(lever);
        let determinant = -coupling * coupling + c(mass * inertia);
        let rolling = (push * c(inertia) + coupling * turn) / determinant;
        let leaning = (turn * c(mass) + coupling * push) / determinant;
        let ball = -rolling / c(self.radius);
        Vector6::new(x[3], x[4], x[5], rolling, ball, leaning - ball)
    }
}

/// The parts of some vectors, as lists to draw.
pub fn column<const N: usize>(vectors: &[SVector<f64, N>], i: usize) -> Vec<f64> {
    vectors.iter().map(|v| v[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `py/underactuated/lqr_reference.py` wrote down.
    fn drake(name: &str) -> &'static [f64] {
        let text = include_str!("../../../crates/skeg-lab-optimal/tests/reference/lqr.txt");
        let line = text
            .lines()
            .find_map(|line| line.strip_prefix(name)?.strip_prefix(" = "))
            .expect("a line for each name");
        line.split(' ')
            .map(|v| v.parse().expect("a number"))
            .collect::<Vec<_>>()
            .leak()
    }

    #[test]
    fn the_ballbot_rolls_like_that_of_drake() {
        let robot = Ballbot::default();
        for i in 0..4 {
            let x = Vector6::from_column_slice(drake(&format!("ballbot{i}.x")));
            let u = Vector1::from_column_slice(drake(&format!("ballbot{i}.u")));
            let expected = Vector6::from_column_slice(drake(&format!("ballbot{i}.rates")));
            let rates = robot.f(&x, &u);
            assert!(
                (rates - expected).amax() < 1e-11 * expected.amax(),
                "{i}: {rates} {expected}"
            );
        }
    }
}
