//! Explicit model predictive control: the whole policy, worked out in advance.
//!
//! A [`Constrained`] problem is an LQR problem over a finite number of steps, with flat limits for states and
//! inputs. For one state at a time, [`plan`](Constrained::plan) solves it as a quadratic program. That is what
//! model predictive control does in each step.
//!
//! For small problems, one can go further and solve it for *all* states at once. If one knew which limits
//! the best plan touches, it would be the answer to a linear system of equations, so a linear function of the
//! state. That stays true as long as no other limit gets in the way and none lets go, which are linear
//! inequalities. So the policy is a list of [`Region`]s, each a polytope with a gain and an offset. [`Explicit`]
//! finds them all, by trying the combinations of limits (Bemporad, Morari, Dua and Pistikopoulos, "The explicit
//! linear quadratic regulator for constrained systems", 2002; Gupta, Bhartiya and Nataraj, 2011).
//!
//! What is left for the loop is to find the right region. [`Explicit::command`] goes through the list.
//! [`Lookup`] is a decision tree that needs a few dot products (Tøndel, Johansen and Bemporad, 2003), which
//! is all that a chip would have to do.
//!
//! The number of regions grows quickly with the number of steps and limits. For more than a few of them,
//! `skeg::optimize::linear` solves the problem while it runs.
//!
//! ```
//! use skeg_lab_optimal::{explicit_mpc::{Constrained, Explicit}, invariant::Polytope};
//! use skeg_lab_optimal::nalgebra::{Matrix1, Matrix2, Vector2, dvector};
//! use skeg_lab_optimal::skeg::design::sample;
//!
//! let model = sample(&Matrix2::new(0.0, 1.0, 0.0, 0.0), &Vector2::new(0.0, 1.0), 1.0);
//! let inputs = Polytope::boxed(&dvector![-1.0], &dvector![1.0]);
//! let states = Polytope::boxed(&dvector![-5.0, -5.0], &dvector![5.0, 5.0]);
//! let problem = Constrained::stabilizing(model, Matrix2::identity(), Matrix1::new(1.0), states, inputs, 3)
//!     .expect("an LQR exists");
//! let policy = Explicit::new(&problem);
//!
//! let x = Vector2::new(-3.0, 1.0);
//! let online = problem.plan(&x).expect("a plan exists").inputs[0];
//! let offline = policy.command(&x).expect("the same");
//! assert!((online - offline).amax() < 1e-6);
//! ```

use nalgebra::{DMatrix, DVector, SMatrix, SVector};
use skeg::design::Sampled;

use crate::{
    invariant::{Polytope, Terminal, dynamic},
    qp::{NoSolution, Qp},
};

/// The best control of a linear system over a finite number of steps, with limits.
///
/// It minimizes the sum of `x' error x + u' effort u` over all steps, plus `x' last x` at the end.
/// The state has to be in `states` before each step, also the first one, and in `end` after the last.
#[derive(Clone, Debug, PartialEq)]
pub struct Constrained<const N: usize, const M: usize> {
    /// How the state moves in one step.
    pub model: Sampled<f64, N, M>,
    /// How bad it is to be away from 0. Symmetric, without negative eigenvalues.
    pub error: SMatrix<f64, N, N>,
    /// How expensive inputs are. Symmetric, and all eigenvalues above 0.
    pub effort: SMatrix<f64, M, M>,
    /// How bad it is to be away from 0 at the end. Like `error`.
    pub last: SMatrix<f64, N, N>,
    /// Where the state may be.
    pub states: Polytope,
    /// Which inputs are allowed.
    pub inputs: Polytope,
    /// Where the state may be at the end.
    pub end: Polytope,
    /// How many steps to plan. At least 1.
    pub steps: usize,
}

/// The best plan for one state.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearPlan<const N: usize, const M: usize> {
    /// The input of each step.
    pub inputs: Vec<SVector<f64, M>>,
    /// The state before each step, and the one after the last.
    pub states: Vec<SVector<f64, N>>,
    /// What it costs, including the first state.
    pub cost: f64,
}

/// The problem without states: `½ z' H z + (F x)' z` with `G z ≤ w + E x`, for all inputs `z` in a row.
struct Condensed {
    h: DMatrix<f64>,
    f: DMatrix<f64>,
    g: DMatrix<f64>,
    w: DVector<f64>,
    e: DMatrix<f64>,
}

impl<const N: usize, const M: usize> Constrained<N, M> {
    /// Ends in the [terminal set](Terminal) of the LQR, with its cost. So there always is a next plan, and
    /// the state comes to rest at 0.
    ///
    /// `None` if there is no such set.
    ///
    /// # Panics
    ///
    /// If the sizes do not match.
    pub fn stabilizing(
        model: Sampled<f64, N, M>,
        error: SMatrix<f64, N, N>,
        effort: SMatrix<f64, M, M>,
        states: Polytope,
        inputs: Polytope,
        steps: usize,
    ) -> Option<Self> {
        let terminal = Terminal::new(&model, &error, &effort, &states, &inputs)?;
        Some(Self {
            model,
            error,
            effort,
            last: terminal.cost,
            states,
            inputs,
            end: terminal.set,
            steps,
        })
    }

    /// The best plan from a state.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] if no plan keeps the limits.
    ///
    /// # Panics
    ///
    /// If the sizes do not match, or if there are no steps.
    pub fn plan(&self, from: &SVector<f64, N>) -> Result<LinearPlan<N, M>, NoSolution> {
        let start = dynamic(from).column(0).into_owned();
        if !self.states.contains(&start, 1e-9) {
            return Err(NoSolution);
        }
        let Condensed { h, f, g, w, e } = self.condensed();
        let best = Qp::new(h, f * &start).at_most(g, w + e * &start).solve()?;
        let inputs: Vec<SVector<f64, M>> = (0..self.steps)
            .map(|k| SVector::from_fn(|i, _| best.x[k * M + i]))
            .collect();
        let mut states = vec![*from];
        let mut cost = 0.0;
        for input in &inputs {
            let x = states[states.len() - 1];
            cost += x.dot(&(self.error * x)) + input.dot(&(self.effort * input));
            states.push(self.model.transition * x + self.model.input * input);
        }
        let end = states[self.steps];
        cost += end.dot(&(self.last * end));
        Ok(LinearPlan {
            inputs,
            states,
            cost,
        })
    }

    /// Puts the model into the cost and the limits. (Direct shooting, or condensing.)
    fn condensed(&self) -> Condensed {
        assert!(self.steps > 0, "a plan needs steps");
        let all = self.steps * M;
        let (a, b) = (dynamic(&self.model.transition), dynamic(&self.model.input));
        let mut h = DMatrix::zeros(all, all);
        let mut f = DMatrix::zeros(all, N);
        // The state before step `k` is `ahead * x + reach * z`.
        let mut ahead = DMatrix::<f64>::identity(N, N);
        let mut reach = DMatrix::<f64>::zeros(N, all);
        let mut limits: Vec<(DMatrix<f64>, DVector<f64>, DMatrix<f64>)> = Vec::new();
        for k in 0..=self.steps {
            let (weight, allowed) = match k {
                0 => (&self.error, None),
                _ if k == self.steps => (&self.last, Some(&self.end)),
                _ => (&self.error, Some(&self.states)),
            };
            let weighted = dynamic(weight) * &reach;
            h += reach.tr_mul(&weighted);
            f += weighted.tr_mul(&ahead);
            if let Some(allowed) = allowed {
                limits.push((
                    allowed.g() * &reach,
                    allowed.h().clone(),
                    -allowed.g() * &ahead,
                ));
            }
            if k < self.steps {
                let mut effort = h.view_mut((k * M, k * M), (M, M));
                effort += self.effort;
                let sides = self.inputs.h().len();
                let mut g = DMatrix::zeros(sides, all);
                g.columns_mut(k * M, M).copy_from(self.inputs.g());
                limits.push((g, self.inputs.h().clone(), DMatrix::zeros(sides, N)));
                reach = &a * reach;
                let mut own = reach.columns_mut(k * M, M);
                own += &b;
                ahead = &a * ahead;
            }
        }
        let rows = limits.iter().map(|limit| limit.1.len()).sum();
        let mut result = Condensed {
            h,
            f,
            g: DMatrix::zeros(rows, all),
            w: DVector::zeros(rows),
            e: DMatrix::zeros(rows, N),
        };
        let mut at = 0;
        for (g, w, e) in limits {
            result.g.rows_mut(at, w.len()).copy_from(&g);
            result.w.rows_mut(at, w.len()).copy_from(&w);
            result.e.rows_mut(at, w.len()).copy_from(&e);
            at += w.len();
        }
        result
    }
}

/// A part of the state space in which the best input is `gain * x + offset`. (Critical region.)
#[derive(Clone, Debug, PartialEq)]
pub struct Region<const N: usize, const M: usize> {
    /// Where that is so.
    pub set: Polytope,
    /// How the first input changes with the state.
    pub gain: SMatrix<f64, M, N>,
    /// The rest of the first input.
    pub offset: SVector<f64, M>,
    /// How many limits the plan touches there.
    pub active: usize,
}

impl<const N: usize, const M: usize> Region<N, M> {
    fn command(&self, x: &SVector<f64, N>) -> SVector<f64, M> {
        self.gain * x + self.offset
    }
}

/// The solution of a [`Constrained`] problem for all states: the first input as a function of the state,
/// linear in pieces and without jumps.
#[derive(Clone, Debug, PartialEq)]
pub struct Explicit<const N: usize, const M: usize> {
    /// All pieces. Together, they are all states for which there is a plan. Two of them can overlap where
    /// the limits depend on each other, and say the same there.
    pub regions: Vec<Region<N, M>>,
}

/// Regions with an inside smaller than this are left out. A neighbor is as good there.
const THIN: f64 = 1e-7;

impl<const N: usize, const M: usize> Explicit<N, M> {
    /// Finds all regions.
    ///
    /// This tries every combination of limits that can hold at the same time, so it is only for small
    /// problems: a few hundred regions, and up to about 6 inputs in a plan.
    ///
    /// Combinations whose limits depend on each other are left out (they lack linear independence). In
    /// theory, that can leave gaps, and in practice almost never does.
    ///
    /// # Panics
    ///
    /// If the sizes do not match, or if a cost is not valid.
    pub fn new(problem: &Constrained<N, M>) -> Self {
        let mut problem = problem.clone();
        // The same limit twice would look like a combination.
        for set in [&mut problem.states, &mut problem.inputs, &mut problem.end] {
            *set = set.minimal();
        }
        let sides = problem.condensed();
        let hessian = sides
            .h
            .clone()
            .cholesky()
            .expect("the effort must be above 0");
        let search = Search {
            free: -hessian.solve(&sides.f),
            moves: hessian.solve(&sides.g.transpose()),
            states: problem.states,
            sides,
        };
        let (count, most) = search.sides.g.shape();
        let mut regions: Vec<Region<N, M>> = Vec::new();
        // A combination is only worth trying if each smaller one can hold.
        let mut combinations: Vec<Vec<usize>> = vec![Vec::new()];
        for size in 0..=most {
            let mut larger = Vec::new();
            for active in combinations {
                if !search.possible(&active) {
                    continue;
                }
                // If a third limit follows from two others, any two of them describe the same region.
                let new = search.region(&active).filter(|new: &Region<N, M>| {
                    let same = |old: &Region<N, M>| old.set.contains_set(&new.set, THIN);
                    !regions.iter().any(same)
                });
                regions.extend(new);
                if size < most {
                    let next = active.last().map_or(0, |last| last + 1);
                    larger.extend((next..count).map(|i| [active.as_slice(), &[i]].concat()));
                }
            }
            combinations = larger;
        }
        Self { regions }
    }

    /// The best input, from the region that the state is in. `None` if no plan keeps the limits.
    ///
    /// It goes through all regions until one fits.
    pub fn command(&self, x: &SVector<f64, N>) -> Option<SVector<f64, M>> {
        let state = dynamic(x).column(0).into_owned();
        // On a border, rounding must not make both sides say no.
        let region = self
            .regions
            .iter()
            .find(|region| region.set.contains(&state, 1e-6))?;
        Some(region.command(x))
    }
}

/// What it takes to look for regions.
struct Search {
    sides: Condensed,
    /// The best plan without limits is `free * x`.
    free: DMatrix<f64>,
    /// How the plan moves with the price of each limit, `H⁻¹ G'`.
    moves: DMatrix<f64>,
    states: Polytope,
}

impl Search {
    /// Whether there is a state and a plan that touches these limits and keeps all others.
    fn possible(&self, active: &[usize]) -> bool {
        if active.is_empty() {
            return true;
        }
        let Condensed { g, w, e, .. } = &self.sides;
        let ((rows, inputs), states) = (g.shape(), e.ncols());
        // Unknown: the plan, the state, and how far the touched limits are broken at most.
        let size = inputs + states + 1;
        let first = self.states.h().len();
        let mut left = DMatrix::zeros(first + rows + active.len() + 1, size);
        let mut right = DVector::zeros(left.nrows());
        left.view_mut((0, inputs), (first, states))
            .copy_from(self.states.g());
        right.rows_mut(0, first).copy_from(self.states.h());
        left.view_mut((first, 0), (rows, inputs)).copy_from(g);
        left.view_mut((first, inputs), (rows, states))
            .copy_from(&-e);
        right.rows_mut(first, rows).copy_from(w);
        for (i, &side) in active.iter().enumerate() {
            // `w + E x - G z ≤ gap`.
            let row = first + rows + i;
            left.view_mut((row, 0), (1, inputs))
                .copy_from(&-g.row(side));
            left.view_mut((row, inputs), (1, states))
                .copy_from(&e.row(side));
            left[(row, size - 1)] = -1.0;
            right[row] = -w[side];
        }
        let last = left.nrows() - 1;
        left[(last, size - 1)] = -1.0;
        let mut cost = DVector::zeros(size);
        cost[size - 1] = 1.0;
        let best = Qp::linear(cost).at_most(left, right).solve();
        best.is_ok_and(|best| best.cost < 1e-6)
    }

    /// Where the best plan touches just these limits. `None` if that is nowhere, or only on a border.
    fn region<const N: usize, const M: usize>(&self, active: &[usize]) -> Option<Region<N, M>> {
        let Condensed { g, w, e, .. } = &self.sides;
        // The plan is `free x - moves p`, and the prices `p` make it touch the limits.
        let touched = g.select_rows(active);
        let moves = self.moves.select_columns(active);
        let mut gain = self.free.clone();
        let mut offset = DVector::zeros(gain.nrows());
        let mut prices = Polytope::new(DMatrix::zeros(0, N), DVector::zeros(0));
        if !active.is_empty() {
            let matrix = &touched * &moves;
            let factor = matrix.clone().cholesky()?;
            // Limits that depend on each other have no unique prices.
            let diagonal = factor.l_dirty().diagonal();
            if (0..active.len()).any(|i| diagonal[i].powi(2) < 1e-9 * matrix[(i, i)]) {
                return None;
            }
            let slope = factor.solve(&(&touched * &self.free - e.select_rows(active)));
            let base = factor.solve(&-w.select_rows(active));
            gain -= &moves * &slope;
            offset -= &moves * &base;
            // No price is negative: `slope x + base ≥ 0`.
            prices = Polytope::new(-slope, base);
        }
        // All other limits hold.
        let others: Vec<usize> = (0..w.len()).filter(|i| !active.contains(i)).collect();
        let g = g.select_rows(&others);
        let set = Polytope::new(
            &g * &gain - e.select_rows(&others),
            w.select_rows(&others) - &g * &offset,
        )
        .intersection(&prices)
        .intersection(&self.states);
        if set.center().is_none_or(|(_, radius)| radius < THIN) {
            return None;
        }
        Some(Region {
            set: set.minimal(),
            gain: SMatrix::from_fn(|i, j| gain[(i, j)]),
            offset: SVector::from_fn(|i, _| offset[i]),
            active: active.len(),
        })
    }
}

/// Finds the region of a state with a few comparisons. (Binary search tree for point location.)
///
/// In each node, it checks on which side of a plane the state is. In the end, only one region is left, and
/// it checks whether the state really is in there. On a chip, that is a table of constants and a loop
/// with at most [`depth`](Self::depth) rounds.
#[derive(Clone, Debug, PartialEq)]
pub struct Lookup<const N: usize, const M: usize> {
    regions: Vec<Region<N, M>>,
    /// The first one is the root.
    nodes: Vec<Node<N>>,
}

#[derive(Clone, Debug, PartialEq)]
enum Node<const N: usize> {
    /// Go on with `inside` if `side · x ≤ limit`, and with `outside` otherwise.
    Plane {
        side: SVector<f64, N>,
        limit: f64,
        inside: usize,
        outside: usize,
    },
    /// No other region than this is possible.
    Leaf(Option<usize>),
}

impl<const N: usize, const M: usize> Lookup<N, M> {
    /// Builds the tree. In each node, it takes the plane that leaves the fewest regions on its worse side.
    pub fn new(policy: &Explicit<N, M>) -> Self {
        let regions = policy.regions.clone();
        // All planes that are a side of some region, each of them once.
        let mut planes: Vec<(DVector<f64>, f64)> = Vec::new();
        for region in &regions {
            for (row, &h) in region.set.g().row_iter().zip(region.set.h()) {
                let g = row.transpose();
                let same = |(side, limit): &(DVector<f64>, f64)| {
                    ((side - &g).amax() < 1e-6 && (limit - h).abs() < 1e-6)
                        || ((side + &g).amax() < 1e-6 && (limit + h).abs() < 1e-6)
                };
                if !planes.iter().any(same) {
                    planes.push((g, h));
                }
            }
        }
        // How far each region reaches to both sides of each plane.
        let reach: Vec<Vec<(f64, f64)>> = regions
            .iter()
            .map(|region| {
                let far = |side: &DVector<f64>| region.set.support(side).unwrap_or(f64::INFINITY);
                let both =
                    |(side, limit): &(DVector<f64>, f64)| (limit + far(&-side), far(side) - limit);
                planes.iter().map(both).collect()
            })
            .collect();
        let mut tree = Self {
            regions,
            nodes: Vec::new(),
        };
        let all: Vec<usize> = (0..tree.regions.len()).collect();
        tree.grow(&planes, &reach, &all);
        tree
    }

    /// Adds a node for these candidates, and everything below. Returns its number.
    fn grow(
        &mut self,
        planes: &[(DVector<f64>, f64)],
        reach: &[Vec<(f64, f64)>],
        candidates: &[usize],
    ) -> usize {
        let at = self.nodes.len();
        self.nodes.push(Node::Leaf(candidates.first().copied()));
        if candidates.len() < 2 {
            return at;
        }
        let split = |plane: usize| -> (Vec<usize>, Vec<usize>) {
            let on = |i: &&usize| reach[**i][plane].0 > THIN;
            let off = |i: &&usize| reach[**i][plane].1 > THIN;
            (
                candidates.iter().filter(on).copied().collect(),
                candidates.iter().filter(off).copied().collect(),
            )
        };
        let sizes = |plane: &usize| {
            let (inside, outside) = split(*plane);
            (
                inside.len().max(outside.len()),
                inside.len() + outside.len(),
            )
        };
        let best = (0..planes.len()).min_by_key(sizes);
        let Some(plane) = best.filter(|plane| sizes(plane).0 < candidates.len()) else {
            // Every two regions have a plane between them, so this cannot be. If rounding says so, the
            // first one has to do.
            return at;
        };
        let (inside, outside) = split(plane);
        let inside = self.grow(planes, reach, &inside);
        let outside = self.grow(planes, reach, &outside);
        let (side, limit) = &planes[plane];
        self.nodes[at] = Node::Plane {
            side: SVector::from_fn(|i, _| side[i]),
            limit: *limit,
            inside,
            outside,
        };
        at
    }

    /// The best input. `None` if no plan keeps the limits.
    pub fn command(&self, x: &SVector<f64, N>) -> Option<SVector<f64, M>> {
        let mut at = 0;
        loop {
            match &self.nodes[at] {
                Node::Plane {
                    side,
                    limit,
                    inside,
                    outside,
                } => {
                    at = if side.dot(x) <= *limit {
                        *inside
                    } else {
                        *outside
                    };
                }
                Node::Leaf(region) => {
                    let region = &self.regions[(*region)?];
                    let state = dynamic(x).column(0).into_owned();
                    return region.set.contains(&state, 1e-6).then(|| region.command(x));
                }
            }
        }
    }

    /// The most planes that it ever compares with before it knows the region.
    pub fn depth(&self) -> usize {
        self.depth_from(0)
    }

    fn depth_from(&self, at: usize) -> usize {
        match &self.nodes[at] {
            Node::Leaf(_) => 0,
            Node::Plane {
                inside, outside, ..
            } => 1 + self.depth_from(*inside).max(self.depth_from(*outside)),
        }
    }

    /// How many planes and leaves there are.
    pub fn size(&self) -> usize {
        self.nodes.len()
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Vector1, dvector};

    use super::*;

    /// One step of `x⁺ = x + u`: the policy is a line that is cut off at both ends.
    #[test]
    fn one_number_and_one_step() {
        let problem = Constrained {
            model: Sampled {
                transition: Matrix1::new(1.0),
                input: Matrix1::new(1.0),
            },
            error: Matrix1::new(1.0),
            effort: Matrix1::new(1.0),
            last: Matrix1::new(1.0),
            states: Polytope::boxed(&dvector![-10.0], &dvector![10.0]),
            inputs: Polytope::boxed(&dvector![-1.0], &dvector![1.0]),
            end: Polytope::boxed(&dvector![-8.0], &dvector![8.0]),
            steps: 1,
        };
        let policy = Explicit::new(&problem);
        // u = -x / 2 up to |x| = 2, then ±1. Beyond |x| = 9, one step is not enough.
        assert_eq!(policy.regions.len(), 3, "{policy:?}");
        let tree = Lookup::new(&policy);
        for (x, u) in [(1.0, -0.5), (-1.9, 0.95), (3.0, -1.0), (-8.9, 1.0)] {
            let x = Vector1::new(x);
            let offline = policy.command(&x).unwrap();
            assert!((offline[0] - u).abs() < 1e-9, "{x} {offline}");
            assert_eq!(tree.command(&x), Some(offline));
            assert!((problem.plan(&x).unwrap().inputs[0][0] - u).abs() < 1e-6);
        }
        for x in [9.1, -11.0] {
            let x = Vector1::new(x);
            assert_eq!(policy.command(&x), None);
            assert_eq!(tree.command(&x), None);
            assert_eq!(problem.plan(&x), Err(NoSolution));
        }
    }
}
