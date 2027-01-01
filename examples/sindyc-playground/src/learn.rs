//! Finds the equation of the ball in what was measured.

use skeg_lab_core::{Mat, Result, linalg::cond};
use skeg_lab_dynamics::{Dynamics, rk4_step};
use skeg_lab_sysid::{Sindy, central_difference4, polynomial_library, stlsq, term_names};

use crate::ball::{DT, State};

/// What was measured at some moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Position and speed.
    pub state: State,
    /// The push.
    pub push: f64,
}

/// How to look for the equation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Method {
    /// Whether the push is in the list of terms. That is the difference between `SINDYc` and `SINDy`.
    pub knows_push: bool,
    /// The highest power of a term.
    pub order: usize,
    /// Smaller coefficients are thrown out.
    pub threshold: f64,
}

/// An equation that was found.
#[derive(Clone, Debug)]
pub struct Found {
    /// The equation.
    pub model: Sindy,
    /// The coefficients before any term was thrown out.
    pub before: Mat,
    /// How well the terms can be told apart: 1 is best, and above 1e10 they cannot.
    pub confusion: f64,
}

impl Found {
    /// Fits `samples`, one every [`DT`]. `None` if there are too few.
    pub fn new(samples: &[Sample], method: &Method) -> Option<Self> {
        Self::try_new(samples, method).ok()
    }

    fn try_new(samples: &[Sample], method: &Method) -> Result<Self> {
        if samples.len() < 5 {
            return Err(skeg_lab_core::Error::Dimension("too few samples".into()));
        }
        let all = Mat::from_fn(samples.len(), 2, |k, i| samples[k].state[i]);
        let speed = central_difference4(all.as_ref(), DT);
        // There is no derivative for the first two and the last two.
        let inner = &samples[2..samples.len() - 2];
        let x = Mat::from_fn(2, inner.len(), |i, k| inner[k].state[i]);
        let inputs = usize::from(method.knows_push);
        let u = Mat::from_fn(inputs, inner.len(), |_, k| inner[k].push);
        let model = Sindy::fit_with_inputs(
            x.as_ref(),
            u.as_ref(),
            speed.transpose(),
            method.order,
            method.threshold,
        )?;
        let both = Mat::from_fn(2 + inputs, inner.len(), |i, k| {
            if i < 2 { x[(i, k)] } else { u[(0, k)] }
        });
        let library = polynomial_library(both.as_ref(), method.order);
        Ok(Self {
            model,
            before: stlsq(library.as_ref(), speed.as_ref(), 0.0, 0)?,
            confusion: cond(library.as_ref())?,
        })
    }

    /// The names of the states, and of the push if the model knows it.
    pub fn variables(&self) -> &'static [&'static str] {
        &["x", "v", "u"][..2 + self.model.input_dim()]
    }

    /// The names of the terms.
    pub fn names(&self) -> Vec<String> {
        term_names(self.variables(), self.model.order)
    }

    /// Where the ball should be after [`DT`].
    pub fn step(&self, state: &State, push: f64) -> State {
        let u = [push];
        let next = rk4_step(
            &self.model,
            0.0,
            state.as_slice(),
            &u[..self.model.input_dim()],
            DT,
        );
        State::new(next[0], next[1])
    }
}
