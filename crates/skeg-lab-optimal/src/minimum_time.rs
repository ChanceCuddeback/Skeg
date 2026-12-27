//! Minimum-time control of linear systems.
//!
//! What is the smallest number of steps from here to a target, if the inputs have limits? For a fixed
//! number of steps, a linear program says how close to the target one can get. More steps never make that
//! worse, as long as the state can stay at the target. So the smallest number is found by bisection.
//!
//! The plan holds each input for a whole step, so it takes a bit longer than the fastest one in continuous
//! time. With shorter steps, the difference vanishes, and the inputs approach full power one way, then the
//! other (bang-bang).
//!
//! ```
//! use skeg_lab_optimal::{invariant::Polytope, minimum_time::MinimumTime};
//! use skeg_lab_optimal::nalgebra::{Matrix2, Vector2, dvector};
//! use skeg_lab_optimal::skeg::design::sample;
//!
//! // A brick on ice, 2 m away, pushed with at most 1 N. The fastest way takes 2 √2 = 2.83 s.
//! let brick = MinimumTime {
//!     model: sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 0.1),
//!     inputs: Polytope::boxed(&dvector![-1.0], &dvector![1.0]),
//!     target: Vector2::zeros(),
//! };
//! assert_eq!(brick.solve(&Vector2::new(-2.0, 0.0), 1000).expect("reachable").steps(), 29);
//! ```

use nalgebra::{DMatrix, DVector, SVector};
use skeg::design::Sampled;

use crate::{
    invariant::{Polytope, dynamic},
    qp::Qp,
};

/// Being this close to the target counts as there, for each number of the state.
const CLOSE: f64 = 1e-6;

/// Get from any state to a target in as few steps as possible.
#[derive(Clone, Debug, PartialEq)]
pub struct MinimumTime<const N: usize, const M: usize> {
    /// How the state moves in one step.
    pub model: Sampled<f64, N, M>,
    /// Which inputs are allowed. Bounded, with the inputs inside that hold the target.
    pub inputs: Polytope,
    /// Where to go.
    pub target: SVector<f64, N>,
}

/// A plan that is as fast as possible.
#[derive(Clone, Debug, PartialEq)]
pub struct Fastest<const N: usize, const M: usize> {
    /// The input of each step. The last step often needs less than full power, and then there are many
    /// plans that are equally fast. This is one from the middle.
    pub inputs: Vec<SVector<f64, M>>,
    /// The state before each step, and the one after the last.
    pub states: Vec<SVector<f64, N>>,
}

impl<const N: usize, const M: usize> Fastest<N, M> {
    /// How many steps it takes.
    pub const fn steps(&self) -> usize {
        self.inputs.len()
    }
}

/// Why there is no fastest plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MinimumTimeError {
    /// No allowed input keeps the state at the target, so more time need not help.
    #[error("the state cannot stay at the target")]
    CannotStay,
    /// It takes more steps than allowed, or it is impossible.
    #[error("the target is too far away")]
    TooFar,
}

impl<const N: usize, const M: usize> MinimumTime<N, M> {
    /// The fastest plan from a state, if it takes no more than `most` steps.
    ///
    /// Each linear program costs the cube of the number of steps. With 300 of them, all of it takes about
    /// a second.
    ///
    /// # Errors
    ///
    /// See [`MinimumTimeError`].
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    pub fn solve(
        &self,
        from: &SVector<f64, N>,
        most: usize,
    ) -> Result<Fastest<N, M>, MinimumTimeError> {
        let reach = |steps: usize| self.closest(from, steps).filter(|(_, gap)| *gap < CLOSE);
        if self
            .closest(&self.target, 1)
            .is_none_or(|(_, gap)| gap >= CLOSE)
        {
            return Err(MinimumTimeError::CannotStay);
        }
        if (from - self.target).amax() < CLOSE {
            return Ok(self.follow(from, Vec::new()));
        }
        // Twice as many until it is enough, then halve what is left.
        let (mut too_few, mut enough) = (0, 1);
        let mut best = loop {
            if let Some((inputs, _)) = reach(enough) {
                break inputs;
            }
            if enough >= most {
                return Err(MinimumTimeError::TooFar);
            }
            too_few = enough;
            enough = (2 * enough).min(most);
        };
        while enough - too_few > 1 {
            let middle = usize::midpoint(too_few, enough);
            if let Some((inputs, _)) = reach(middle) {
                (enough, best) = (middle, inputs);
            } else {
                too_few = middle;
            }
        }
        Ok(self.follow(from, best))
    }

    /// The inputs that lead as close to the target as possible in so many steps, and how far away it still
    /// is, at most for each number of the state.
    ///
    /// `None` if no input is allowed, or if the numbers are badly scaled.
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    pub fn closest(
        &self,
        from: &SVector<f64, N>,
        steps: usize,
    ) -> Option<(Vec<SVector<f64, M>>, f64)> {
        let all = steps * M;
        let sides = self.inputs.h().len();
        // Unknown: all inputs, and the distance.
        let mut g = DMatrix::zeros(steps * sides + 2 * N, all + 1);
        let mut h = DVector::zeros(g.nrows());
        let mut reach = dynamic(&self.model.input);
        let transition = dynamic(&self.model.transition);
        let mut end = *from;
        for k in 0..steps {
            g.view_mut((k * sides, k * M), (sides, M))
                .copy_from(self.inputs.g());
            h.rows_mut(k * sides, sides).copy_from(self.inputs.h());
            // An early input has the whole plan to act.
            let column = (steps - 1 - k) * M;
            g.view_mut((steps * sides, column), (N, M))
                .copy_from(&reach);
            g.view_mut((steps * sides + N, column), (N, M))
                .copy_from(&-&reach);
            reach = &transition * reach;
            end = self.model.transition * end;
        }
        let missing = self.target - end;
        for i in 0..N {
            for (row, side) in [(steps * sides + i, 1.0), (steps * sides + N + i, -1.0)] {
                g[(row, all)] = -1.0;
                h[row] = side * missing[i];
            }
        }
        let mut cost = DVector::zeros(all + 1);
        cost[all] = 1.0;
        let best = Qp::linear(cost).at_most(g, h).solve().ok()?;
        let inputs = (0..steps)
            .map(|k| SVector::from_fn(|i, _| best.x[k * M + i]))
            .collect();
        Some((inputs, best.x[all]))
    }

    fn follow(&self, from: &SVector<f64, N>, inputs: Vec<SVector<f64, M>>) -> Fastest<N, M> {
        let mut states = vec![*from];
        for input in &inputs {
            let x = states[states.len() - 1];
            states.push(self.model.transition * x + self.model.input * input);
        }
        Fastest { inputs, states }
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Vector1, dvector};

    use super::*;

    #[test]
    fn one_number_is_a_matter_of_counting() {
        let walk = MinimumTime {
            model: Sampled {
                transition: Matrix1::new(1.0),
                input: Matrix1::new(1.0),
            },
            inputs: Polytope::boxed(&dvector![-1.0], &dvector![2.0]),
            target: Vector1::new(3.0),
        };
        for (from, steps) in [(3.0, 0), (2.9, 1), (0.9, 2), (-7.0, 5), (6.0, 3), (6.1, 4)] {
            let plan = walk.solve(&Vector1::new(from), 100).unwrap();
            assert_eq!(plan.steps(), steps, "{from}");
            assert!((plan.states[steps][0] - 3.0).abs() < 1e-5);
        }
        assert_eq!(
            walk.solve(&Vector1::new(-200.0), 100),
            Err(MinimumTimeError::TooFar)
        );
        // Where the ground slides away too fast.
        let slide = MinimumTime {
            model: Sampled {
                transition: Matrix1::new(2.0),
                input: Matrix1::new(1.0),
            },
            ..walk
        };
        assert_eq!(
            slide.solve(&Vector1::new(0.0), 100),
            Err(MinimumTimeError::CannotStay)
        );
    }
}
