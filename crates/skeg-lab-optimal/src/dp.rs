//! Dynamic programming for continuous states: value iteration on a mesh, and as a linear program.
//!
//! The *cost-to-go* `J(x)` is what the best policy still has to pay from the state `x`. If it is known, the best input
//! only has to look one step ahead:
//!
//! ```text
//! J(x) = min over u of [ h · cost(x, u) + γ J(the state h seconds later) ]
//! ```
//!
//! Value iteration starts from `J = 0` and uses this equation as an assignment, again and again. For that, `J` has to be a finite list of
//! numbers. Here they are the values at the nodes of a [`Grid`], with [barycentric interpolation](skeg::mesh) in between.
//!
//! ```
//! use skeg::{Policy, mesh::{Axis, Grid}, nalgebra::{Vector1, Vector2}};
//! use skeg_lab_optimal::{dp::{ValueIteration, on_chip}, systems::DoubleIntegrator};
//!
//! // Bring a brick to rest at 0 as fast as possible, with a force of at most 1.
//! // With steps of 0.2 s, full force leads from node to node of this grid.
//! let grid = Grid::new([Axis::range(-2.0, 2.0, 201), Axis::range(-2.0, 2.0, 21)]);
//! let inputs = [-1.0, 0.0, 1.0].map(Vector1::new);
//! let fastest = ValueIteration::new(grid, 0.2).solve(
//!     &DoubleIntegrator,
//!     &inputs,
//!     |_, _| 1.0,
//!     |x| x.amax() < 1e-9,
//! )?;
//! // From rest at 1, that takes 2 seconds: one of pushing and one of braking.
//! let time = fastest.cost_to_go.value(&Vector2::new(1.0, 0.0)).ok_or("not a state")?[0];
//! assert!((time - 2.0).abs() < 1e-9);
//!
//! // What goes into the loop.
//! let policy = on_chip(&fastest.policy);
//! assert_eq!(policy.command(&Vector2::new(1.0, 0.0), 0.0), Some(Vector1::new(-1.0)));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Three ways to solve it
//!
//! - [`ValueIteration::solve`] tries every input from a list. It works for any system and any cost.
//! - [`ValueIteration::solve_smooth`] works out the best input from the slope of `J`. The system has to be
//!   linear in its input, and the input has to cost its square ([`Effort`]). In exchange, inputs can be anything between their limits.
//! - [`MeshProcess::linear_program`] finds the largest `J` that is nowhere above the right side of the equation above, which is the
//!   solution. It is much slower, and here to show that it is the same. [`linear_program_with_features`] does this for a `J`
//!   that is a sum of a few functions, and does not need a mesh.
//!
//! # How accurate is it?
//!
//! - **The step.** The cost counts as if it were constant during a step, and so does the input. The error is in proportion to `h`.
//! - **The mesh.** Blending the corners of a cell instead of having the right value costs about (size of a cell)² / `h` per second. So a shorter
//!   step alone makes it *worse*. A good step is one in which a typical state crosses about one cell.
//!   Then the error is in proportion to the size of a cell.
//! - **A narrow target.** If all has to end at a single node, a state between nodes finds it only by chance, and the error shrinks much more slowly:
//!   for the shortest time to a point, by about a sixth each time the cells are halved. Take a target of several cells, a cost that grows smoothly from the target, or a grid that fits
//!   the system, as in the example above. (There, only every second node has a way to the target. From the others, the time is wrong.)
//! - **The edge.** A state that leaves the box continues at the nearest point of it, which is too cheap. Make the box larger than what you
//!   need, and do not trust the cost of states whose way leads outside.
//!
//! What it solves exactly is another problem: a [`MeshProcess`], in which a state between nodes jumps to a random corner of its cell, with the weights as probabilities.
//!
//! # What is not here
//!
//! `skeg-lab-rl` has dynamic programming for states that are finite in number (`tabular`), and a solver for two states, one input and a
//! discount per second (`hjb`). Costs that change with time, average costs, and schemes that follow the
//! level sets of `J` are left out.

use nalgebra::{DMatrix, DVector};
use skeg::{
    mesh::{Axis, Grid, Mesh},
    nalgebra::{SMatrix, SVector},
};

use crate::{
    System,
    qp::{NoSolution, Qp},
};

/// `M` numbers at each node, on a heap.
pub type Table<const N: usize, const M: usize> = Mesh<f64, Vec<[f64; M]>, N, M>;

/// What dynamic programming finds.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution<const N: usize, const M: usize> {
    /// The cost that is still to come with the best policy.
    pub cost_to_go: Table<N, 1>,
    /// The best input at each node. If several are equally good, the smallest. See [`on_chip`].
    pub policy: Table<N, M>,
    /// How often it went over all nodes.
    pub sweeps: usize,
}

/// Value iteration does not come to an end.
///
/// Without a discount, that is so if there is a state from which nothing reaches a state without cost. Between nodes, a state is
/// a bit of each of them, so there has to be a node, or a whole cell of targets, where the best policy can stay without cost.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
#[error("after {sweeps} sweeps, the cost-to-go still changes by {change}")]
pub struct NotConverged {
    /// How often it went over all nodes.
    pub sweeps: usize,
    /// The largest change in the last sweep.
    pub change: f64,
}

/// What an input costs, and its limits: `Σ weight · u²` with `low ≤ u ≤ high`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effort<const M: usize> {
    /// All positive. (The diagonal of `R`.)
    pub weights: SVector<f64, M>,
    /// The smallest inputs. May be −∞.
    pub low: SVector<f64, M>,
    /// The largest inputs. May be ∞.
    pub high: SVector<f64, M>,
}

impl<const M: usize> Effort<M> {
    /// Without limits.
    pub fn new(weights: SVector<f64, M>) -> Self {
        Self {
            weights,
            low: SVector::repeat(f64::NEG_INFINITY),
            high: SVector::repeat(f64::INFINITY),
        }
    }

    /// With the same limit in both directions.
    #[must_use]
    pub fn within(mut self, limit: SVector<f64, M>) -> Self {
        (self.low, self.high) = (-limit, limit);
        self
    }

    /// `Σ weight · u²`.
    pub fn cost(&self, u: &SVector<f64, M>) -> f64 {
        self.weights.dot(&u.component_mul(u))
    }

    /// The input with the smallest `Σ weight · u² + push · u`.
    ///
    /// With `push = Bᵀ ∇J` and `B = ∂f/∂u`, this is the best input according to the Hamilton–Jacobi–Bellman equation,
    /// `0 = min over u of [cost(x, u) + ∇J · f(x, u)]`. The weights belong to one input each, so cutting off at
    /// a limit does not change what is best for the others.
    pub fn best(&self, push: &SVector<f64, M>) -> SVector<f64, M> {
        SVector::from_fn(|i, _| {
            (-0.5 * push[i] / self.weights[i])
                .max(self.low[i])
                .min(self.high[i])
        })
    }
}

/// What has to be known for [value iteration on a mesh](self), apart from the system and its cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueIteration<const N: usize> {
    /// Where the cost-to-go is stored.
    pub grid: Grid<f64, N>,
    /// For how long an input is held, in seconds.
    pub time_step: f64,
    /// How much the cost of each step counts, compared to the one before (`γ`). 1 if all count the same.
    pub discount: f64,
    /// It ends when no value changes by more in a sweep. The error that is left is larger, by up to `1 / (1 − discount)`.
    pub tolerance: f64,
    /// It gives up after so many sweeps.
    pub max_sweeps: usize,
}

impl<const N: usize> ValueIteration<N> {
    /// Without a discount, to a tolerance of 1e-9.
    ///
    /// # Panics
    ///
    /// If the time step is not positive.
    pub fn new(grid: Grid<f64, N>, time_step: f64) -> Self {
        assert!(time_step > 0.0, "a step takes time");
        Self {
            grid,
            time_step,
            discount: 1.0,
            tolerance: 1e-9,
            max_sweeps: 100_000,
        }
    }

    /// Each step counts `discount` times as much as the one before.
    ///
    /// Then the cost-to-go is finite even if no state is without cost. But the policy changes too: it no longer cares about what is
    /// far ahead, and may even let an unstable system go.
    ///
    /// # Panics
    ///
    /// If it is not above 0, or if it is above 1.
    #[must_use]
    pub fn with_discount(mut self, discount: f64) -> Self {
        assert!(discount > 0.0 && discount <= 1.0, "0 < discount ≤ 1");
        self.discount = discount;
        self
    }

    /// The same, but a cost `t` seconds from now counts `exp(−t / seconds)`, whatever the time step is.
    ///
    /// # Panics
    ///
    /// If `seconds` is not positive.
    #[must_use]
    pub fn with_time_constant(self, seconds: f64) -> Self {
        let discount = (-self.time_step / seconds).exp();
        self.with_discount(discount)
    }

    /// Ends when no value changes by more than `tolerance`.
    #[must_use]
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// The best policy among these `inputs`, for a `cost(x, u)` per second.
    ///
    /// It is over, without further cost, at the nodes for which `is_target` holds. Without a target, let it be `|_| false`.
    ///
    /// # Errors
    ///
    /// [`NotConverged`] if the cost-to-go is not finite somewhere, or if it needs more sweeps.
    ///
    /// # Panics
    ///
    /// If there is no input, or if the system or the cost gives NaN or infinity at a node.
    pub fn solve<const M: usize>(
        &self,
        system: &impl System<N, M>,
        inputs: &[SVector<f64, M>],
        cost: impl Fn(&SVector<f64, N>, &SVector<f64, M>) -> f64,
        is_target: impl Fn(&SVector<f64, N>) -> bool,
    ) -> Result<Solution<N, M>, NotConverged> {
        MeshProcess::new(self, system, inputs, cost, is_target)
            .solve(self.tolerance, self.max_sweeps)
    }

    /// The best policy among all inputs within limits, for a cost of `state_cost(x) + effort` per second and a system that is linear in its input.
    ///
    /// The best input follows from the slope of the cost-to-go ([`Effort::best`]). That slope jumps from cell to cell. So it takes the one where
    /// the last input leads to, then the one where the new input leads to, and the one across both neighbors, looks in between if they disagree, and keeps the
    /// input for which the right side of the equation is lowest. (Continuous fitted value iteration.)
    ///
    /// On a coarse mesh, it can miss a better input that is far from there. Compared to trying 121 inputs, the cost-to-go of a pendulum came out up to
    /// 2 % higher with cells of 15°.
    ///
    /// # Errors
    ///
    /// [`NotConverged`] as in [`solve`](Self::solve).
    ///
    /// # Panics
    ///
    /// If a weight is not positive, or if the system is not linear in its input at a node, or gives NaN or infinity.
    pub fn solve_smooth<const M: usize>(
        &self,
        system: &impl System<N, M>,
        effort: &Effort<M>,
        state_cost: impl Fn(&SVector<f64, N>) -> f64,
        is_target: impl Fn(&SVector<f64, N>) -> bool,
    ) -> Result<Solution<N, M>, NotConverged> {
        assert!(effort.weights.min() > 0.0, "an input needs a price");
        let nodes: Vec<_> = (0..self.grid.nodes())
            .map(|node| {
                let x = self.grid.point(node);
                (!is_target(&x)).then(|| Ahead::new(system, x, self.time_step, state_cost(&x)))
            })
            .collect();

        let nothing = SVector::<f64, M>::zeros();
        let idle = effort.best(&nothing);
        let mut values = vec![[0.0]; nodes.len()];
        let mut inputs = vec![idle; nodes.len()];
        let sweeps = self.sweep(nodes.len(), |node| {
            let Some(ahead) = &nodes[node] else {
                return 0.0;
            };
            let mesh = Mesh::new(self.grid, values.as_slice());
            let (value, input) = self.improve(ahead, effort, &mesh, &inputs[node]);
            inputs[node] = input;
            let change = (value - values[node][0]).abs();
            values[node][0] = value;
            change
        })?;
        Ok(Solution {
            cost_to_go: Mesh::new(self.grid, values),
            policy: Mesh::new(self.grid, inputs.into_iter().map(Into::into).collect()),
            sweeps,
        })
    }

    /// The lowest right side of the equation that the slopes lead to, and its input.
    fn improve<const M: usize>(
        &self,
        ahead: &Ahead<N, M>,
        effort: &Effort<M>,
        mesh: &Mesh<f64, &[[f64; 1]], N, 1>,
        last: &SVector<f64, M>,
    ) -> (f64, SVector<f64, M>) {
        let landing = |u: &SVector<f64, M>| ahead.drift + ahead.push * u;
        let total = |u: &SVector<f64, M>| {
            let later = mesh.value(&landing(u)).map_or(f64::NAN, |j| j[0]);
            self.time_step * (ahead.cost + effort.cost(u)) + self.discount * later
        };
        // The effort counts for the whole step, and the slope for its end.
        let follow = |slope: SVector<f64, N>| {
            effort.best(&(ahead.push.tr_mul(&slope) * (self.discount / self.time_step)))
        };
        let there = |u: &SVector<f64, M>| {
            let slope = mesh.slopes(&landing(u)).unwrap_or_else(SMatrix::zeros);
            follow(slope.transpose())
        };
        let mut best = (total(last), *last);
        let mut consider = |u: SVector<f64, M>| {
            let candidate = total(&u);
            if candidate < best.0 {
                best = (candidate, u);
            }
        };
        let across = SVector::from_fn(|k, _| self.slope_across(mesh, &ahead.state, k));
        let first = there(last);
        let second = there(&first);
        consider(follow(across));
        consider(first);
        if second != first {
            // The best input leads to a crease of the cost-to-go, and the slopes at both sides of it point to the other side. So look in between.
            // From sweep to sweep, this comes closer.
            consider(second);
            for part in [0.5, 0.125, 0.03125] {
                consider(last.lerp(&first, part));
            }
        }
        best
    }

    /// The slope along one axis between the two neighbors of a node, or between it and its only one.
    fn slope_across(
        &self,
        mesh: &Mesh<f64, &[[f64; 1]], N, 1>,
        x: &SVector<f64, N>,
        axis: usize,
    ) -> f64 {
        let line = &self.grid.axes()[axis];
        let (mut before, mut after) = (*x, *x);
        before[axis] -= line.step();
        after[axis] += line.step();
        if !line.is_around() {
            before[axis] = before[axis].max(line.low());
            after[axis] = after[axis].min(line.high());
        }
        let value = |x| mesh.value(&x).map_or(f64::NAN, |j| j[0]);
        (value(after) - value(before)) / (after[axis] - before[axis])
    }

    fn sweep(&self, nodes: usize, update: impl FnMut(usize) -> f64) -> Result<usize, NotConverged> {
        sweep(nodes, self.tolerance, self.max_sweeps, update)
    }
}

/// Calls `update` with each node until none changes by more than `tolerance`. Back and forth, because news travels
/// along the order of the nodes in one sweep, and against it only by one cell. (Symmetric Gauss–Seidel.)
fn sweep(
    nodes: usize,
    tolerance: f64,
    max_sweeps: usize,
    mut update: impl FnMut(usize) -> f64,
) -> Result<usize, NotConverged> {
    let mut largest = f64::INFINITY;
    for sweeps in 1..=max_sweeps {
        largest = 0.0;
        for k in 0..nodes {
            let change = update(if sweeps % 2 == 1 { k } else { nodes - 1 - k });
            // NaN must not get lost.
            if change > largest || change.is_nan() {
                largest = change;
            }
        }
        if largest <= tolerance {
            return Ok(sweeps);
        }
        if !largest.is_finite() {
            return Err(NotConverged {
                sweeps,
                change: largest,
            });
        }
    }
    Err(NotConverged {
        sweeps: max_sweeps,
        change: largest,
    })
}

/// Where a node leads to in one step: to `drift + push · u`.
pub(crate) struct Ahead<const N: usize, const M: usize> {
    pub state: SVector<f64, N>,
    pub drift: SVector<f64, N>,
    pub push: SMatrix<f64, N, M>,
    /// Of the state alone, per second.
    pub cost: f64,
}

impl<const N: usize, const M: usize> Ahead<N, M> {
    pub fn new(
        system: &impl System<N, M>,
        state: SVector<f64, N>,
        time_step: f64,
        cost: f64,
    ) -> Self {
        let nothing = SVector::<f64, M>::zeros();
        let rates = system.f(&state, &nothing);
        let drift = system.step(&state, &nothing, time_step);
        let mut push = SMatrix::<f64, N, M>::zeros();
        for j in 0..M {
            let one = SVector::<f64, M>::from_fn(|i, _| f64::from(u8::from(i == j)));
            let (more, less) = (system.f(&state, &one), system.f(&state, &-one));
            let bend = (more + less - rates * 2.0).amax();
            assert!(
                bend <= 1e-9 * (1.0 + more.amax() + less.amax()),
                "the system is not linear in its input at {state:?}"
            );
            // For a whole step, that is so only up to a few higher powers of the step.
            let to = system.step(&state, &one, time_step) - system.step(&state, &-one, time_step);
            push.set_column(j, &(to * 0.5));
        }
        assert!(
            cost.is_finite() && drift.iter().chain(push.iter()).all(|x| x.is_finite()),
            "neither the system nor the cost may be infinite at {state:?}"
        );
        Self {
            state,
            drift,
            push,
            cost,
        }
    }
}

/// A system on a mesh, seen as a game of chance: from a node, an input leads to the corners of the cell where the system would be after
/// one step, with the weights of the interpolation as probabilities. (A Markov decision process.)
///
/// On average, it goes where the system goes. But it spreads, and that is the error that a mesh makes: a policy
/// that has to hit something narrow looks more expensive than it is.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshProcess<const N: usize, const M: usize> {
    grid: Grid<f64, N>,
    inputs: Vec<SVector<f64, M>>,
    discount: f64,
    targets: Vec<bool>,
    /// What a step costs, for each node and each input.
    costs: Vec<f64>,
    /// `N + 1` nodes and probabilities for each of these.
    corners: Vec<(u32, f64)>,
}

impl<const N: usize, const M: usize> MeshProcess<N, M> {
    /// The tolerance and the number of sweeps of `settings` are not used here. The other arguments are those of
    /// [`ValueIteration::solve`].
    ///
    /// # Panics
    ///
    /// If there is no input, or if the system or the cost gives NaN or infinity at a node.
    pub fn new(
        settings: &ValueIteration<N>,
        system: &impl System<N, M>,
        inputs: &[SVector<f64, M>],
        cost: impl Fn(&SVector<f64, N>, &SVector<f64, M>) -> f64,
        is_target: impl Fn(&SVector<f64, N>) -> bool,
    ) -> Self {
        assert!(!inputs.is_empty(), "needs an input to choose from");
        let grid = settings.grid;
        let nodes = grid.nodes();
        assert!(u32::try_from(nodes).is_ok(), "too many nodes");
        let mut process = Self {
            grid,
            inputs: inputs.to_vec(),
            discount: settings.discount,
            targets: Vec::with_capacity(nodes),
            costs: Vec::with_capacity(nodes * inputs.len()),
            corners: Vec::with_capacity(nodes * inputs.len() * (N + 1)),
        };
        for node in 0..nodes {
            let x = grid.point(node);
            process.targets.push(is_target(&x));
            for u in inputs {
                let price = settings.time_step * cost(&x, u);
                let next = system.step(&x, u, settings.time_step);
                let found = grid.corners(&next, |corner, weight| {
                    process.corners.push((corner as u32, weight));
                });
                assert!(
                    price.is_finite() && found.is_some(),
                    "neither the system nor the cost may be infinite at {x:?}"
                );
                process.costs.push(price);
            }
        }
        process
    }

    /// Whether everything is over at a node.
    ///
    /// # Panics
    ///
    /// If there is no such node.
    pub fn is_target(&self, node: usize) -> bool {
        self.targets[node]
    }

    /// What one step costs from a node, with the input of this index.
    ///
    /// # Panics
    ///
    /// If there is no such node or input.
    pub fn cost(&self, node: usize, input: usize) -> f64 {
        assert!(input < self.inputs.len(), "no such input");
        self.costs[node * self.inputs.len() + input]
    }

    /// Where one step leads from a node, with the input of this index: nodes and their probabilities.
    ///
    /// # Panics
    ///
    /// If there is no such node or input.
    pub fn transitions(
        &self,
        node: usize,
        input: usize,
    ) -> impl ExactSizeIterator<Item = (usize, f64)> + '_ {
        assert!(input < self.inputs.len(), "no such input");
        let first = (node * self.inputs.len() + input) * (N + 1);
        self.corners[first..=first + N]
            .iter()
            .map(|&(corner, weight)| (corner as usize, weight))
    }

    /// The right side of the equation.
    fn total(&self, node: usize, input: usize, values: &[[f64; 1]]) -> f64 {
        let later: f64 = self
            .transitions(node, input)
            .map(|(corner, weight)| weight * values[corner][0])
            .sum();
        self.cost(node, input) + self.discount * later
    }

    /// Value iteration.
    ///
    /// # Errors
    ///
    /// [`NotConverged`] if the cost-to-go still changes by more than `tolerance` after so many sweeps.
    pub fn solve(&self, tolerance: f64, max_sweeps: usize) -> Result<Solution<N, M>, NotConverged> {
        let mut values = vec![[0.0]; self.targets.len()];
        let sweeps = sweep(values.len(), tolerance, max_sweeps, |node| {
            if self.targets[node] {
                return 0.0;
            }
            let value = (0..self.inputs.len())
                .map(|input| self.total(node, input, &values))
                .fold(f64::INFINITY, f64::min);
            let change = (value - values[node][0]).abs();
            values[node][0] = value;
            change
        })?;
        Ok(self.solution(values, sweeps))
    }

    /// The same as a linear program: the largest sum of all `J`, with `J(x) ≤ cost(x, u) + γ E[J(next)]` for all states and inputs.
    ///
    /// Its work grows with the cube of the number of nodes, so take a few hundred at most. Without a discount, everything that can go on
    /// without cost has to be a target. Otherwise any constant could be added to `J`, and there is no largest one.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] if the cost-to-go is not finite.
    pub fn linear_program(&self) -> Result<Solution<N, M>, NoSolution> {
        let (nodes, inputs) = (self.targets.len(), self.inputs.len());
        let mut left = DMatrix::zeros(nodes * inputs, nodes);
        let mut right = DVector::zeros(nodes * inputs);
        for node in 0..nodes {
            for input in 0..inputs {
                let row = node * inputs + input;
                left[(row, node)] = 1.0;
                if self.targets[node] {
                    continue;
                }
                right[row] = self.cost(node, input);
                for (corner, weight) in self.transitions(node, input) {
                    left[(row, corner)] -= self.discount * weight;
                }
            }
        }
        let best = Qp::linear(DVector::repeat(nodes, -1.0))
            .at_most(left, right)
            .solve()?;
        let values = best.x.iter().map(|&value| [value]).collect();
        Ok(self.solution(values, 0))
    }

    /// What the best policy looks like if `values` is the cost-to-go.
    fn solution(&self, values: Vec<[f64; 1]>, sweeps: usize) -> Solution<N, M> {
        let policy = (0..values.len())
            .map(|node| {
                let mut best = (f64::INFINITY, self.inputs[0]);
                for (input, u) in self.inputs.iter().enumerate() {
                    let total = if self.targets[node] {
                        0.0
                    } else {
                        self.total(node, input, &values)
                    };
                    // What is left of the iteration must not decide between equals.
                    let equal = 1e-9 * (1.0 + total.abs());
                    if total < best.0 - equal
                        || (total <= best.0 + equal && u.norm_squared() < best.1.norm_squared())
                    {
                        best = (total, *u);
                    }
                }
                best.1.into()
            })
            .collect();
        Solution {
            cost_to_go: Mesh::new(self.grid, values),
            policy: Mesh::new(self.grid, policy),
            sweeps,
        }
    }
}

/// Fits the weights `w` of a cost-to-go `J(x) = w · features(x)` with a linear program: the largest sum of `J` over all `states`, with
/// `J(x) ≤ time_step · cost(x, u) + discount · J(next)` for all of them and all `inputs`.
///
/// If the limits hold everywhere and not only in these states, `J` is nowhere above the true cost-to-go. If the features cannot
/// say what that is, the answer depends on which states there are. (Approximate linear programming, by D. P. de Farias and B. Van Roy.)
///
/// # Errors
///
/// [`NoSolution`] if there is no largest one. Without a discount, a constant feature is enough for that.
pub fn linear_program_with_features<const N: usize, const M: usize, const K: usize>(
    system: &impl System<N, M>,
    (states, inputs): (&[SVector<f64, N>], &[SVector<f64, M>]),
    cost: impl Fn(&SVector<f64, N>, &SVector<f64, M>) -> f64,
    features: impl Fn(&SVector<f64, N>) -> SVector<f64, K>,
    (time_step, discount): (f64, f64),
) -> Result<SVector<f64, K>, NoSolution> {
    let mut left = DMatrix::zeros(states.len() * inputs.len(), K);
    let mut right = DVector::zeros(states.len() * inputs.len());
    let mut sum = SVector::<f64, K>::zeros();
    let mut row = 0;
    for x in states {
        let here = features(x);
        sum += here;
        for u in inputs {
            let next = features(&system.step(x, u, time_step));
            left.set_row(row, &(here - next * discount).transpose());
            right[row] = time_step * cost(x, u);
            row += 1;
        }
    }
    let best = Qp::linear(DVector::from_column_slice((-sum).as_slice()))
        .at_most(left, right)
        .solve()?;
    Ok(SVector::from_column_slice(best.x.as_slice()))
}

/// A table with the values of any function at the nodes, such as of a controller that is too slow for the chip.
pub fn tabulate<const N: usize, const M: usize>(
    grid: Grid<f64, N>,
    f: impl Fn(&SVector<f64, N>) -> SVector<f64, M>,
) -> Table<N, M> {
    let table = (0..grid.nodes()).map(|node| f(&grid.point(node)).into());
    Mesh::new(grid, table.collect())
}

/// The same table in single precision, as for a chip.
pub fn on_chip<const N: usize, const M: usize>(
    mesh: &Table<N, M>,
) -> Mesh<f32, Vec<[f32; M]>, N, M> {
    let axes = mesh.grid().axes().map(|axis| {
        let (low, high) = (axis.low() as f32, axis.high() as f32);
        if axis.is_around() {
            Axis::around(low, high, axis.points())
        } else {
            Axis::range(low, high, axis.points())
        }
    });
    let table = mesh.table().iter().map(|row| row.map(|x| x as f32));
    Mesh::new(Grid::new(axes), table.collect())
}

/// A Rust module with a table as a `static`, which goes into flash: `pub static NAME: Mesh<f32, …>`.
pub fn rust_source<const N: usize, const M: usize>(
    mesh: &Mesh<f32, Vec<[f32; M]>, N, M>,
    name: &str,
) -> String {
    let axes: Vec<_> = mesh
        .grid()
        .axes()
        .iter()
        .map(|axis| {
            let kind = if axis.is_around() { "around" } else { "range" };
            let (low, high, points) = (axis.low(), axis.high(), axis.points());
            format!("    Axis::{kind}({low:?}, {high:?}, {points}),")
        })
        .collect();
    let rows: Vec<_> = mesh
        .table()
        .iter()
        .map(|row| format!("    {row:?},"))
        .collect();
    format!(
        "// Written by skeg_lab_optimal::dp::rust_source.
use skeg::mesh::{{Axis, Grid, Mesh}};

const GRID: Grid<f32, {N}> = Grid::new([
{}
]);

static TABLE: [[f32; {M}]; GRID.nodes()] = [
{}
];

pub static {name}: Mesh<f32, &[[f32; {M}]], {N}, {M}> = Mesh::borrowed(GRID, &TABLE);
",
        axes.join("\n"),
        rows.join("\n"),
    )
}
