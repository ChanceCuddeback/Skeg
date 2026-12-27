//! Plans for linear systems, which are convex problems.

use nalgebra::{DMatrix, DVector, SMatrix, SVector};
use skeg_lab_control::{StateSpace, c2d};
use skeg_lab_core::Mat;

use super::Limits;
use crate::{
    nlp::{Range, SparseQp},
    qp::{NoSolution, Qp},
};

/// How the size of a state or an input counts, after each element is multiplied by its weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    /// The sum of the sizes. It pays to leave most of them at 0. (A linear program.)
    One,
    /// The sum of the *squares*, each times its weight. (A quadratic program.)
    Two,
    /// The largest size. (A linear program.)
    Infinity,
}

/// The way of a linear system `x[n+1] = A x[n] + B u[n]` that costs least:
///
/// ```text
/// minimize  Σₙ ‖x[n]‖ + ‖u[n]‖ + ‖x[end]‖    within limits
/// ```
///
/// where each size is weighted, and the sum runs over all steps.
///
/// Plan to a state other than 0 by measuring from there.
///
/// ```
/// use skeg_lab_optimal::{
///     nalgebra::{Vector1, Vector2, matrix},
///     transcription::{Limits, LinearPlan, Norm},
/// };
///
/// // Push a brick from -2 m to 0 with the least effort in 3 s, with a force of at most 1.
/// let mut plan = LinearPlan::held(&matrix![0.0, 1.0; 0.0, 0.0], &matrix![0.0; 1.0], 0.1, 30);
/// plan.start = Vector2::new(-2.0, 0.0);
/// plan.end = Limits::at(Vector2::zeros());
/// plan.input = Limits::within(Vector1::new(1.0));
/// plan.input_weight = Vector1::new(1.0);
/// let best = plan.transcribe()?;
/// assert!(best.inputs[0][0] > 0.99 && best.states[30].amax() < 1e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearPlan<const N: usize, const M: usize> {
    /// `A`.
    pub a: SMatrix<f64, N, N>,
    /// `B`.
    pub b: SMatrix<f64, N, M>,
    /// Number of steps, which is the number of inputs.
    pub steps: usize,
    /// The first state.
    pub start: SVector<f64, N>,
    /// Limits of the last state.
    pub end: Limits<N>,
    /// Limits of the states after the first one.
    pub state: Limits<N>,
    /// Limits of the inputs.
    pub input: Limits<M>,
    /// What size means.
    pub norm: Norm,
    /// Weights of the elements of the states before the last one. Not negative.
    pub state_weight: SVector<f64, N>,
    /// Weights of the elements of the inputs. Not negative.
    pub input_weight: SVector<f64, M>,
    /// Weights of the elements of the last state. Not negative.
    pub end_weight: SVector<f64, N>,
}

/// The best way of a [`LinearPlan`].
#[derive(Clone, Debug, PartialEq)]
pub struct LinearAnswer<const N: usize, const M: usize> {
    /// The states, one more than there are steps.
    pub states: Vec<SVector<f64, N>>,
    /// The inputs.
    pub inputs: Vec<SVector<f64, M>>,
    /// What it costs.
    pub cost: f64,
    /// How much the cost would rise with the state after each step (the costate). Empty after shooting, which has no
    /// equations for the states.
    pub costates: Vec<SVector<f64, N>>,
}

/// Where the unknowns of each step are.
struct Layout {
    /// The first input of each step.
    inputs: Vec<usize>,
    /// The first state after each step.
    states: Vec<usize>,
}

impl<const N: usize, const M: usize> LinearPlan<N, M> {
    /// Steps of a system in discrete time, from 0, without limits or costs. The norm is [`Norm::Two`].
    pub fn new(a: SMatrix<f64, N, N>, b: SMatrix<f64, N, M>, steps: usize) -> Self {
        Self {
            a,
            b,
            steps,
            start: SVector::zeros(),
            end: Limits::free(),
            state: Limits::free(),
            input: Limits::free(),
            norm: Norm::Two,
            state_weight: SVector::zeros(),
            input_weight: SVector::zeros(),
            end_weight: SVector::zeros(),
        }
    }

    /// The same for `ẋ = A x + B u` with inputs that hold for `dt` seconds, without an error from the time step.
    ///
    /// # Panics
    ///
    /// If `dt` is not finite.
    pub fn held(a: &SMatrix<f64, N, N>, b: &SMatrix<f64, N, M>, dt: f64, steps: usize) -> Self {
        let system = StateSpace::new(
            Mat::from_fn(N, N, |i, j| a[(i, j)]),
            Mat::from_fn(N, M, |i, j| b[(i, j)]),
            Mat::identity(N, N),
            Mat::zeros(N, M),
        )
        .expect("the sizes match");
        let held = c2d(&system, dt);
        Self::new(
            SMatrix::from_fn(|i, j| held.a[(i, j)]),
            SMatrix::from_fn(|i, j| held.b[(i, j)]),
            steps,
        )
    }

    /// Solves with states and inputs as unknowns (direct transcription).
    ///
    /// The time grows in proportion to the number of steps.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] if the limits cannot be met.
    pub fn transcribe(&self) -> Result<LinearAnswer<N, M>, NoSolution> {
        let (qp, layout) = self.program();
        let best = qp.solve()?;
        let costates = (0..self.steps)
            .map(|k| -best.y.fixed_rows::<N>(k * N).into_owned())
            .collect();
        Ok(self.answer(&best.x, best.cost, costates, &layout))
    }

    /// Solves with only the inputs as unknowns (direct shooting): the states are written as sums of what each input
    /// before them did.
    ///
    /// The answer is the same. There are fewer unknowns, but each state depends on all of them, so the time grows with the
    /// cube of the number of steps. High powers of an unstable `A` also cost digits.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] if the limits cannot be met.
    pub fn shoot(&self) -> Result<LinearAnswer<N, M>, NoSolution> {
        let (qp, layout) = self.program();
        let all = qp.q.len();
        // Everything as `offset + map * v`, where v are the unknowns that are not states.
        let is_state = |i: usize| {
            layout
                .states
                .iter()
                .any(|&first| (first..first + N).contains(&i))
        };
        let free: Vec<usize> = (0..all).filter(|&i| !is_state(i)).collect();
        let mut offset = DVector::zeros(all);
        let mut map = DMatrix::zeros(all, free.len());
        for (column, &i) in free.iter().enumerate() {
            map[(i, column)] = 1.0;
        }
        let mut before = self.start;
        let mut slopes =
            nalgebra::OMatrix::<f64, nalgebra::Const<N>, nalgebra::Dyn>::zeros(free.len());
        for (&input, &state) in layout.inputs.iter().zip(&layout.states) {
            before = self.a * before;
            slopes = self.a * slopes + self.b * map.rows(input, M);
            offset.fixed_rows_mut::<N>(state).copy_from(&before);
            map.rows_mut(state, N).copy_from(&slopes);
        }

        let mut p = DMatrix::zeros(all, all);
        for &(i, j, value) in &qp.p {
            p[(i, j)] += value;
        }
        // Everything is on the diagonal.
        let reduced_p = map.tr_mul(&(&p * &map));
        let reduced_q = map.tr_mul(&(&qp.q + &p * &offset));
        let base = 0.5 * offset.dot(&(&p * &offset)) + qp.q.dot(&offset);

        // Limits, as rows of `G v ≤ h` and `C v = d`.
        let mut rows = DMatrix::zeros(qp.targets.len(), all);
        for &(row, column, value) in &qp.a {
            rows[(row, column)] += value;
        }
        let rows = rows.rows(self.steps * N, qp.targets.len() - self.steps * N);
        let (mut above, mut equal) = (Vec::new(), Vec::new());
        let mut add = |row: nalgebra::RowDVector<f64>, at: f64, (low, high): Range| {
            if low >= high {
                equal.push((row, low - at));
                return;
            }
            if low > f64::NEG_INFINITY {
                above.push((-&row, at - low));
            }
            if high < f64::INFINITY {
                above.push((row, high - at));
            }
        };
        for (row, &range) in rows.row_iter().zip(&qp.targets[self.steps * N..]) {
            add(row * &map, (row * &offset)[0], range);
        }
        for (i, &range) in qp.limits.iter().enumerate() {
            add(map.row(i).into_owned(), offset[i], range);
        }
        let stack = |rows: Vec<(nalgebra::RowDVector<f64>, f64)>| {
            let mut matrix = DMatrix::zeros(rows.len(), free.len());
            let mut right = DVector::zeros(rows.len());
            for (i, (row, value)) in rows.into_iter().enumerate() {
                matrix.row_mut(i).copy_from(&row);
                right[i] = value;
            }
            (matrix, right)
        };
        let ((g, h), (c, d)) = (stack(above), stack(equal));
        let best = Qp::new(reduced_p, reduced_q)
            .equal(c, d)
            .at_most(g, h)
            .solve()?;
        let x = offset + map * best.x;
        Ok(self.answer(&x, best.cost + base, Vec::new(), &layout))
    }

    fn answer(
        &self,
        x: &DVector<f64>,
        cost: f64,
        costates: Vec<SVector<f64, N>>,
        layout: &Layout,
    ) -> LinearAnswer<N, M> {
        let mut states = vec![self.start];
        states.extend(
            layout
                .states
                .iter()
                .map(|&i| x.fixed_rows::<N>(i).into_owned()),
        );
        let inputs = layout
            .inputs
            .iter()
            .map(|&i| x.fixed_rows::<M>(i).into_owned())
            .collect();
        LinearAnswer {
            cost: cost + self.price_of_start(),
            states,
            inputs,
            costates,
        }
    }

    /// The first state is given, but its size counts.
    fn price_of_start(&self) -> f64 {
        let sizes = self.state_weight.component_mul(&self.start.abs());
        match self.norm {
            Norm::One => sizes.sum(),
            Norm::Two => sizes.dot(&self.start.abs()),
            Norm::Infinity => sizes.max(),
        }
    }

    /// The program for direct transcription. The first `N` rows for each step are its dynamics.
    fn program(&self) -> (SparseQp, Layout) {
        let mut qp = SparseQp {
            p: Vec::new(),
            q: DVector::zeros(0),
            a: Vec::new(),
            targets: vec![(0.0, 0.0); N * self.steps],
            limits: Vec::new(),
        };
        let mut prices: Vec<(usize, f64)> = Vec::new();
        let mut layout = Layout {
            inputs: Vec::new(),
            states: Vec::new(),
        };
        // Adds the size of the values from `first` on to the cost.
        let mut add_size = |qp: &mut SparseQp, first: usize, weights: &[f64]| {
            let weighted = || {
                weights
                    .iter()
                    .enumerate()
                    .filter(|(_, weight)| **weight > 0.0)
            };
            if self.norm == Norm::Two {
                qp.p.extend(weighted().map(|(i, &w)| (first + i, first + i, 2.0 * w)));
                return;
            }
            // One slack for each value, or one for all, that is at least as large as they are.
            let mut slack = None;
            for (i, &weight) in weighted() {
                if slack.is_none() || self.norm == Norm::One {
                    slack = Some(qp.limits.len());
                    prices.push((qp.limits.len(), 1.0));
                    qp.limits.push((0.0, f64::INFINITY));
                }
                let slack = slack.expect("set above");
                for side in [1.0, -1.0] {
                    qp.a.push((qp.targets.len(), slack, 1.0));
                    qp.a.push((qp.targets.len(), first + i, side * weight));
                    qp.targets.push((0.0, f64::INFINITY));
                }
            }
        };
        for k in 0..self.steps {
            let input = qp.limits.len();
            layout.inputs.push(input);
            qp.limits.extend((0..M).map(|i| self.input.range(i)));
            add_size(&mut qp, input, self.input_weight.as_slice());

            let state = qp.limits.len();
            let is_last = k == self.steps - 1;
            let limits = if is_last {
                self.state.and(&self.end)
            } else {
                self.state
            };
            qp.limits.extend((0..N).map(|i| limits.range(i)));
            let weights = if is_last {
                &self.end_weight
            } else {
                &self.state_weight
            };
            add_size(&mut qp, state, weights.as_slice());

            // x[n+1] − A x[n] − B u[n] = 0
            for row in 0..N {
                qp.a.push((k * N + row, state + row, 1.0));
                for column in 0..M {
                    qp.a.push((k * N + row, input + column, -self.b[(row, column)]));
                }
                if let Some(&before) = layout.states.last() {
                    for column in 0..N {
                        qp.a.push((k * N + row, before + column, -self.a[(row, column)]));
                    }
                } else {
                    let given = (self.a * self.start)[row];
                    qp.targets[k * N + row] = (given, given);
                }
            }
            layout.states.push(state);
        }
        qp.q = DVector::zeros(qp.limits.len());
        for (i, price) in prices {
            qp.q[i] = price;
        }
        (qp, layout)
    }
}
