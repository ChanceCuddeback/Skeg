//! Finds the equation of the ball in what was measured.

use skeg_lab_core::{Error, Mat, Result, linalg::cond};
use skeg_lab_dynamics::{Dynamics, rk4_step};
use skeg_lab_sysid::{
    RationalModel, Sindy, central_difference4, polynomial_library, sindy_pi,
    sindy_pi::{Candidate, Ratio, Ratios, best},
    stlsq, term_names,
};

use crate::ball::{DT, State};

/// What was measured at some moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Position and speed.
    pub state: State,
    /// The push.
    pub push: f64,
}

/// Who looks for the equation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// It has terms of x and v.
    Sindy,
    /// It also has terms of the push u.
    Sindyc,
    /// It also has fractions, for v'. For x' it does the same as `SINDYc`, because x' is v, and so the terms with x'
    /// would be there twice.
    SindyPi,
}

/// How to look for the equation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Method {
    /// Who does it.
    pub kind: Kind,
    /// The highest power of a term.
    pub order: usize,
    /// Smaller coefficients are thrown out.
    pub threshold: f64,
}

/// How many of the samples are to fit the equation with `SINDy-PI`, of 5. The others are to choose the best guess.
const TRAINING: usize = 4;

/// An equation that was found.
#[derive(Clone, Debug)]
pub struct Found {
    /// The equation.
    pub model: RationalModel,
    /// The coefficients of v' before any term was thrown out.
    pub before: Ratio,
    /// How well the terms can be told apart: 1 is best, and above 1e10 they cannot.
    pub confusion: f64,
    /// What became of each guess of `SINDy-PI`. Empty for the others.
    pub guesses: Vec<Candidate>,
    /// Which guess won.
    pub winner: Option<usize>,
}

impl Found {
    /// Fits `samples`, one every [`DT`]. `None` if there are too few.
    pub fn new(samples: &[Sample], method: &Method) -> Option<Self> {
        Self::try_new(samples, method).ok()
    }

    fn try_new(samples: &[Sample], method: &Method) -> Result<Self> {
        if samples.len() < 5 {
            return Err(Error::Dimension("too few samples".into()));
        }
        let Method {
            order, threshold, ..
        } = *method;
        let all = Mat::from_fn(samples.len(), 2, |k, i| samples[k].state[i]);
        let speed = central_difference4(all.as_ref(), DT);
        // There is no derivative for the first two and the last two.
        let inner = &samples[2..samples.len() - 2];
        let x = Mat::from_fn(2, inner.len(), |i, k| inner[k].state[i]);
        let inputs = usize::from(method.kind != Kind::Sindy);
        let u = Mat::from_fn(inputs, inner.len(), |_, k| inner[k].push);
        let both = Mat::from_fn(2 + inputs, inner.len(), |i, k| {
            if i < 2 { x[(i, k)] } else { u[(0, k)] }
        });
        let top = polynomial_library(both.as_ref(), order);
        let bottom = polynomial_library(x.as_ref(), order);

        let plain =
            Sindy::fit_with_inputs(x.as_ref(), u.as_ref(), speed.transpose(), order, threshold)?;
        let mut model = RationalModel::from(&plain);
        if method.kind != Kind::SindyPi {
            let before = stlsq(top.as_ref(), speed.as_ref().subcols(1, 1), 0.0, 0)?;
            let before = before.col(0).iter().copied().collect();
            return Ok(Self {
                model,
                before: Ratio::plain(before, bottom.ncols()),
                confusion: cond(top.as_ref())?,
                guesses: Vec::new(),
                winner: None,
            });
        }

        let part = |from: usize, to: usize| Ratios {
            top: top.as_ref().subrows(from, to - from).to_owned(),
            bottom: bottom.as_ref().subrows(from, to - from).to_owned(),
            rate: (from..to).map(|k| speed[(k, 1)]).collect(),
        };
        let cut = inner.len() * TRAINING / 5;
        let (training, test) = (part(0, cut), part(cut, inner.len()));
        let guesses = sindy_pi(&training, &test, threshold)?;
        let best = best(&guesses).ok_or_else(|| Error::Dimension("no guesses".into()))?;
        let winner = best.left;
        model.equations[1] = best.ratio.clone();
        Ok(Self {
            model,
            before: sindy_pi(&training, &test, 0.0)?[winner].ratio.clone(),
            confusion: cond(top.as_ref())?,
            guesses,
            winner: Some(winner),
        })
    }

    /// The names of the states, and of the push if the model knows it.
    pub fn variables(&self) -> &'static [&'static str] {
        &["x", "v", "u"][..2 + self.model.input_dim()]
    }

    /// The names of the terms above the line.
    pub fn names(&self) -> Vec<String> {
        term_names(self.variables(), self.model.order)
    }

    /// The names of the terms below the line, which are also those of the guesses.
    pub fn names_below(&self) -> Vec<String> {
        term_names(&["x", "v"], self.model.order)
    }

    /// Where a term below the line is in the list of those above it.
    pub fn same_above(&self, below: usize) -> Option<usize> {
        let powers = &self.model.bottom_exponents()[below];
        let same = |above: &Vec<usize>| {
            above.starts_with(powers) && above[powers.len()..].iter().all(|n| *n == 0)
        };
        self.model.top_exponents().iter().position(same)
    }

    /// How many terms there were to choose from.
    pub fn choices(&self) -> usize {
        2 * self.model.top_exponents().len() + self.guesses.len()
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
