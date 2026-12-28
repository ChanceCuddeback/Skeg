//! Plans of Clarabel for linear systems with limits. `py/underactuated/linear_reference.py` and
//! `cone_reference.py` wrote them down, and checked them with OSQP or SCS.
#![allow(dead_code, reason = "no test file uses all of it")]

use std::collections::HashMap;

use skeg::{
    design::Sampled,
    nalgebra::{SMatrix, SVector},
    optimize::{linear::LinearTask, sets::Range},
};

/// The answers from Python by name.
pub struct Answers(HashMap<&'static str, Vec<f64>>);

impl Answers {
    /// The plans with ranges only.
    pub fn linear() -> Self {
        Self::read(include_str!("../reference/linear.txt"))
    }

    pub fn read(text: &'static str) -> Self {
        let lines = text.lines();
        let values = lines
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let (name, values) = line.split_once(" = ").unwrap();
                let values = values.split(' ').map(|value| value.parse().unwrap());
                (name, values.collect())
            })
            .collect();
        Self(values)
    }

    /// They are written row by row. What is not there has no numbers, or an infinite one.
    pub fn get<const R: usize, const C: usize>(
        &self,
        case: &str,
        what: &str,
    ) -> SMatrix<f64, R, C> {
        self.0
            .get(format!("{case}.{what}").as_str())
            .map_or_else(SMatrix::zeros, |values| SMatrix::from_row_slice(values))
    }
}

/// One plan, and what it is about.
pub struct Known<
    const N: usize,
    const M: usize,
    const H: usize,
    const C: usize,
    U = Range<f64, M>,
    Y = Range<f64, C>,
> {
    pub task: LinearTask<f64, N, M, C, U, Y>,
    pub price: Option<f64>,
    pub drift: SVector<f64, N>,
    pub targets: SMatrix<f64, N, H>,
    pub usual: SMatrix<f64, M, H>,
    pub start: SVector<f64, N>,
    pub inputs: SMatrix<f64, M, H>,
    pub states: SMatrix<f64, N, H>,
    pub cost: f64,
}

impl<const N: usize, const M: usize, const H: usize, const C: usize> Known<N, M, H, C> {
    pub fn new(answers: &Answers, name: &str) -> Self {
        let inputs = Range::new(answers.get(name, "low"), answers.get(name, "high"));
        let limits = Range::new(answers.get(name, "least"), answers.get(name, "most"));
        Self::with_sets(answers, name, inputs, limits)
    }
}

impl<const N: usize, const M: usize, const H: usize, const C: usize, U, Y> Known<N, M, H, C, U, Y> {
    /// The answers know nothing about the sets.
    pub fn with_sets(answers: &Answers, name: &str, inputs: U, limits: Y) -> Self {
        let task = LinearTask {
            model: Sampled {
                transition: answers.get(name, "a"),
                input: answers.get(name, "b"),
            },
            error: answers.get(name, "error"),
            effort: answers.get(name, "effort"),
            last: answers.get(name, "last"),
            inputs,
            outputs: answers.get(name, "outputs"),
            limits,
        };
        Self {
            task,
            price: answers
                .0
                .get(format!("{name}.price").as_str())
                .map(|price| price[0]),
            drift: answers.get(name, "drift"),
            targets: answers.get(name, "targets"),
            usual: answers.get(name, "usual"),
            start: answers.get(name, "start"),
            inputs: answers.get(name, "inputs"),
            states: answers.get(name, "states"),
            cost: answers.get::<1, 1>(name, "cost")[0],
        }
    }

    /// What a plan costs, simulated in `f64`.
    pub fn cost(&self, inputs: &SMatrix<f64, M, H>) -> f64 {
        let LinearTask {
            model,
            error,
            effort,
            last,
            ..
        } = &self.task;
        let (mut x, mut cost) = (self.start, 0.0);
        for k in 0..H {
            x = model.transition * x + model.input * inputs.column(k) + self.drift;
            let (dx, du) = (
                x - self.targets.column(k),
                inputs.column(k) - self.usual.column(k),
            );
            let weight = if k + 1 == H { last } else { error };
            cost += dx.dot(&(weight * dx)) + du.dot(&(effort * du));
        }
        cost
    }
}
