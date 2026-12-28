//! A trajectory: states and inputs over time, with values in between.

use skeg::nalgebra::SVector;

use crate::System;

/// States and inputs at increasing times.
///
/// Between two times, the input is a straight line and the state a cubic that has the right value
/// and the right slope at both ends. That is also how direct collocation sees a trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct Trajectory<const N: usize, const M: usize> {
    /// Times in seconds, increasing.
    pub times: Vec<f64>,
    /// The state at each time.
    pub states: Vec<SVector<f64, N>>,
    /// The input at each time.
    pub inputs: Vec<SVector<f64, M>>,
    /// How fast the state changes at each time.
    pub rates: Vec<SVector<f64, N>>,
}

impl<const N: usize, const M: usize> Trajectory<N, M> {
    /// The trajectory of `system` through these states and inputs.
    ///
    /// # Panics
    ///
    /// If there are fewer than two times, they do not increase, or the lengths differ.
    pub fn new(
        system: &impl System<N, M>,
        times: Vec<f64>,
        states: Vec<SVector<f64, N>>,
        inputs: Vec<SVector<f64, M>>,
    ) -> Self {
        assert!(
            times.len() >= 2 && times.windows(2).all(|t| t[0] < t[1]),
            "needs at least two increasing times"
        );
        assert!(
            states.len() == times.len() && inputs.len() == times.len(),
            "one state and one input for each time"
        );
        let rates = states
            .iter()
            .zip(&inputs)
            .map(|(x, u)| system.f(x, u))
            .collect();
        Self {
            times,
            states,
            inputs,
            rates,
        }
    }

    /// When it starts.
    pub fn start(&self) -> f64 {
        self.times[0]
    }

    /// When it ends.
    pub fn end(&self) -> f64 {
        self.times[self.times.len() - 1]
    }

    /// The segment that `t` is in, and how far into it, from 0 to 1. Before the start and after the
    /// end, it is the nearest end.
    fn locate(&self, t: f64) -> (usize, f64) {
        let after = self.times.partition_point(|&other| other <= t);
        let k = after.clamp(1, self.times.len() - 1) - 1;
        let part = (t - self.times[k]) / (self.times[k + 1] - self.times[k]);
        (k, part.clamp(0.0, 1.0))
    }

    /// The state at time `t`.
    pub fn state(&self, t: f64) -> SVector<f64, N> {
        let (k, s) = self.locate(t);
        let h = self.times[k + 1] - self.times[k];
        let (s2, s3) = (s * s, s * s * s);
        self.states[k] * (2.0 * s3 - 3.0 * s2 + 1.0)
            + self.rates[k] * (h * (s3 - 2.0 * s2 + s))
            + self.states[k + 1] * (3.0 * s2 - 2.0 * s3)
            + self.rates[k + 1] * (h * (s3 - s2))
    }

    /// The input at time `t`.
    pub fn input(&self, t: f64) -> SVector<f64, M> {
        let (k, s) = self.locate(t);
        self.inputs[k] * (1.0 - s) + self.inputs[k + 1] * s
    }
}

#[cfg(test)]
mod tests {
    use skeg::nalgebra::{Vector1, Vector2};

    use super::*;
    use crate::systems::DoubleIntegrator;

    #[test]
    fn a_cubic_is_exact_in_between() {
        // u = t gives q̇ = t²/2 and q = t³/6.
        let at = |t: f64| Vector2::new(t * t * t / 6.0, t * t / 2.0);
        let times = vec![0.0, 0.5, 2.0];
        let states = times.iter().map(|&t| at(t)).collect();
        let inputs = times.iter().map(|&t| Vector1::new(t)).collect();
        let path = Trajectory::new(&DoubleIntegrator, times, states, inputs);
        for t in [0.0, 0.2, 0.5, 1.7, 2.0] {
            assert!((path.state(t) - at(t)).amax() < 1e-14, "{t}");
            assert!((path.input(t)[0] - t).abs() < 1e-14);
        }
        assert_eq!(path.state(-1.0), path.states[0]);
        assert_eq!(path.state(9.0), path.states[2]);
        assert!(path.start() < path.end());
    }
}
