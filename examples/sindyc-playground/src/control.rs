//! An MPC that knows only the equation that was found.

use skeg::{
    Controller, Elapsed,
    nalgebra::{Vector1, Vector2},
    optimize::{
        Number, Task,
        ilqr::Ilqr,
        sets::{Range, Set},
    },
    sim::rk4,
};

use crate::{ball::State, learn::Found};

/// The time between two plans, in s.
pub const STEP: f64 = 0.1;
/// How many steps it plans.
pub const AHEAD: usize = 50;

/// Terms with their powers of x, v and u, and how much of each goes into both rates.
#[derive(Clone, Debug)]
struct Balance {
    terms: Vec<([usize; 3], [f64; 2])>,
    most: f64,
}

impl Balance {
    fn rates<T: Number<f64>>(&self, state: &Vector2<T>, push: T) -> Vector2<T> {
        let mut rates = Vector2::from_element(T::zero());
        for (powers, coefficients) in &self.terms {
            let mut term = T::one();
            for (value, power) in [state[0], state[1], push].into_iter().zip(powers) {
                for _ in 0..*power {
                    term *= value;
                }
            }
            for i in 0..2 {
                rates[i] += term * coefficients[i];
            }
        }
        rates
    }
}

impl Task<f64, 2, 1> for Balance {
    fn next<T: Number<f64>>(&self, state: &Vector2<T>, input: &Vector1<T>) -> Vector2<T> {
        rk4(|x| self.rates(x, input[0]), state, STEP)
    }
    fn cost<T: Number<f64>>(&self, _step: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        x[0] * x[0] + x[1] * x[1] * 0.1 + u[0] * u[0] * 0.1
    }
    fn final_cost<T: Number<f64>>(&self, x: &Vector2<T>) -> T {
        (x[0] * x[0] + x[1] * x[1]) * 20.0
    }
    fn allowed(&self) -> impl Set<f64, 1> {
        Range::within(self.most)
    }
}

/// Brings the ball onto the hill and keeps it there.
#[derive(Clone, Debug)]
pub struct Pilot {
    mpc: Ilqr<f64, Balance, 2, 1, AHEAD>,
}

impl Pilot {
    /// Uses `found`, and pushes with at most `most`.
    pub fn new(found: &Found, most: f64) -> Self {
        let model = &found.model;
        let terms = (0..model.xi.nrows())
            .map(|i| {
                let powers = &model.exponents()[i];
                let power = |k: usize| powers.get(k).copied().unwrap_or(0);
                (
                    [power(0), power(1), power(2)],
                    [model.xi[(i, 0)], model.xi[(i, 1)]],
                )
            })
            .filter(|(_, c)| c.iter().any(|c| *c != 0.0))
            .collect();
        Self {
            mpc: Ilqr::new(Balance { terms, most }, STEP),
        }
    }

    /// What to push now. `since` is the time since the last question, in s.
    ///
    /// 0 if it has no answer, as with an equation that blows up.
    pub fn push(&mut self, state: &State, since: f64) -> f64 {
        self.mpc
            .step(state, Elapsed::seconds(since))
            .map(|decision| decision.input[0])
            .filter(|push| push.is_finite())
            .unwrap_or(0.0)
    }

    /// Where it thinks that the ball will be after each step from `state` on.
    pub fn ahead(&self, state: &State) -> Vec<State> {
        let mut state = *state;
        let pushes = self.mpc.inputs().column_iter();
        pushes
            .map(|push| {
                state = self.mpc.task().next(&state, &push.into_owned());
                state
            })
            .collect()
    }
}
