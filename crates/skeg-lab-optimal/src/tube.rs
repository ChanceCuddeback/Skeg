//! Tube MPC: plans with room for disturbances.
//!
//! A plan that uses a limit fully breaks it with the next gust. If the largest gust is known, there is a
//! way to be sure: plan for a system without disturbances, and let a fixed gain keep the real one
//! close to the plan (Mayne, Seron and Raković, 2005).
//!
//! ```text
//! real system    x[n+1] = A x[n] + B u[n] + w[n],   w in a known set
//! plan           z[n+1] = A z[n] + B v[n]
//! command        u = v − K (x − z)
//! error          e = x − z,   e[n+1] = (A − B K) e[n] + w[n]
//! ```
//!
//! The error does not depend on the plan. There is a set that it never leaves, the *tube*. So it is
//! enough to plan with limits that are tighter by the size of the tube. [`TubeMpc::new`] works all of that out:
//!
//! 1. the tube: an invariant set that is larger than the smallest one by a stated share (Raković et al., 2005),
//! 2. the tighter limits,
//! 3. a set to end in, from where `u = −K z` keeps all limits forever.
//!
//! [`TubeMpc::plan`] then solves one quadratic program. If it has an answer once, it has one at every later step,
//! and the real system never breaks a limit.
//!
//! ```
//! use skeg::nalgebra::{Matrix1, Matrix2, Vector1, Vector2};
//! use skeg_lab_optimal::{robust::Cost, tube::{Limits, TubeMpc, TubeProblem}};
//!
//! // A cart: position and velocity. It may not go past 1 m, and gusts push it.
//! let mpc = TubeMpc::new(TubeProblem {
//!     a: Matrix2::new(1.0, 0.1, 0.0, 1.0),
//!     b: Vector2::new(0.005, 0.1),
//!     cost: Cost::new(Matrix2::identity(), Matrix1::new(0.1)),
//!     gain: None,
//!     state: Limits::within(&Vector2::new(1.0, 2.0)),
//!     input: Limits::within(&Vector1::new(3.0)),
//!     disturbance: Limits::within(&Vector2::new(0.002, 0.02)),
//!     horizon: 20,
//!     excess: 0.01,
//! })?;
//! let plan = mpc.plan(&Vector2::new(0.9, 0.0))?;
//! assert!(plan.command[0] < 0.0);
//! // The plan stays away from 1 m by as much as the gusts can do.
//! let room = 1.0 - mpc.state_limits().offsets[0];
//! assert!(room > 0.002 && plan.states.iter().all(|z| z[0] <= 1.0 - room + 1e-7));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # In the loop
//!
//! The quadratic program here takes milliseconds on a computer. On a chip, the plan can run on its own,
//! without looking at the real state again: a [solver](skeg::optimize) with the
//! [tighter limits](TubeMpc::state_limits) steers `z`, and the only thing that has to be fast is
//! `u = v − K (x − z)`. The guarantee stays the same. What gets lost is that a new plan can start from the
//! best place in the tube around the real state. [`skeg::optimize::tube`] does just that. It has no set to end in either. With a
//! [backup](skeg::optimize::tube::TubeMpc::with_backup), it checks instead that it can brake after each plan.
//!
//! # What it cannot do
//!
//! - **Models have to be linear**, and the limits and disturbances convex and with flat sides. An error of the model can be
//!   counted as part of the disturbance if it is bounded.
//! - Disturbances with a direction that they never take, such as a force that changes only a velocity, need a
//!   small extent along that direction too.
//! - The tube always has the same size, so close to the limits it is more careful than
//!   necessary. Plans that also choose how to answer to disturbances (disturbance feedback) are not here.

use nalgebra::{Cholesky, Const, DMatrix, DVector, Dyn, OMatrix, SMatrix, SVector};
use skeg_lab_control::dlyap;

use crate::{
    qp::{NoSolution, Qp},
    robust::{Cost, Disturbed, NoController, faer, fixed},
};

/// All `x` with `normals[i] · x ≤ offsets[i]` for every `i`.
#[derive(Clone, Debug, PartialEq)]
pub struct Limits<const D: usize> {
    /// Which way each limit points.
    pub normals: Vec<SVector<f64, D>>,
    /// How far one can go along each of them.
    pub offsets: Vec<f64>,
}

impl<const D: usize> Limits<D> {
    /// Each element is between `-most` and `most`.
    pub fn within(most: &SVector<f64, D>) -> Self {
        Self::between(&-most, most)
    }

    /// Each element is between those of `low` and `high`. The first `D` limits are the upper ones.
    pub fn between(low: &SVector<f64, D>, high: &SVector<f64, D>) -> Self {
        let axis = |i: usize, sign: f64| SVector::from_fn(|j, _| if i == j { sign } else { 0.0 });
        Self {
            normals: (0..D)
                .map(|i| axis(i, 1.0))
                .chain((0..D).map(|i| axis(i, -1.0)))
                .collect(),
            offsets: high.iter().copied().chain(low.iter().map(|x| -x)).collect(),
        }
    }

    /// How far inside `x` is: the smallest distance to a limit, in units of its normal. Negative if it breaks one.
    pub fn room(&self, x: &SVector<f64, D>) -> f64 {
        self.normals
            .iter()
            .zip(&self.offsets)
            .map(|(n, o)| o - n.dot(x))
            .fold(f64::INFINITY, f64::min)
    }

    /// The point that is farthest along `direction`, or `None` if there is no farthest one.
    fn farthest(&self, direction: &SVector<f64, D>) -> Option<SVector<f64, D>> {
        let size = direction.amax();
        if size == 0.0 {
            return Some(SVector::zeros());
        }
        // Scaled, so that the tolerance of the solver means the same for all shapes.
        let widest = self.offsets.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        let g = DMatrix::from_fn(self.normals.len(), D, |i, j| self.normals[i][j]);
        let h = DVector::from_iterator(self.offsets.len(), self.offsets.iter().map(|o| o / widest));
        let towards = DVector::from_iterator(D, direction.iter().map(|d| -d / size));
        let best = Qp::linear(towards).at_most(g, h).solve().ok()?;
        Some(SVector::from_fn(|i, _| best.x[i] * widest))
    }

    /// How far it goes along each axis.
    fn sizes(&self) -> SVector<f64, D> {
        SVector::from_fn(|i, _| {
            let axis = SVector::from_fn(|j, _| if i == j { 1.0 } else { 0.0 });
            self.reach(&axis).max(self.reach(&-axis))
        })
    }

    /// How far one can get along `direction` (the support function). Infinite if there is no end.
    fn reach(&self, direction: &SVector<f64, D>) -> f64 {
        self.farthest(direction)
            .map_or(f64::INFINITY, |x| x.dot(direction))
    }
}

/// What a [`TubeMpc`] is for.
#[derive(Clone, Debug, PartialEq)]
pub struct TubeProblem<const N: usize, const M: usize> {
    /// `A` of `x[n+1] = A x[n] + B u[n] + w[n]`.
    pub a: SMatrix<f64, N, N>,
    /// `B`.
    pub b: SMatrix<f64, N, M>,
    /// The cost of each step.
    pub cost: Cost<N, M>,
    /// `K`, which keeps the system close to the plan with `−K (x − z)`. `None` for the LQR of `cost`.
    pub gain: Option<SMatrix<f64, M, N>>,
    /// Where the state must stay. A bounded set around 0.
    pub state: Limits<N>,
    /// Where the input must stay. A bounded set around 0.
    pub input: Limits<M>,
    /// Which disturbances there can be. A bounded set with 0 in its inside.
    pub disturbance: Limits<N>,
    /// Steps to plan ahead.
    pub horizon: usize,
    /// How much larger the tube may be than the smallest one that there is, such as 0.01. Less costs more variables.
    pub excess: f64,
}

/// Why there is no [`TubeMpc`] for a problem.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TubeError {
    /// The gain does not stabilize the system, or there is none.
    #[error("no gain that stabilizes the system")]
    NotStable,
    /// The set of disturbances has no inside around 0, or no end.
    #[error("the disturbances must be a bounded set with 0 in its inside")]
    BadDisturbance,
    /// The disturbances alone can break a limit, so nothing is left for a plan.
    #[error("the disturbances are too large for the limits")]
    NoRoom,
}

impl From<NoController> for TubeError {
    fn from(_: NoController) -> Self {
        Self::NotStable
    }
}

/// A model-predictive controller that keeps its limits under any disturbance from a known set.
/// See the [module docs](self).
#[derive(Clone, Debug)]
pub struct TubeMpc<const N: usize, const M: usize> {
    problem: TubeProblem<N, M>,
    gain: SMatrix<f64, M, N>,
    /// `(A − B K)^i` for the terms of the tube.
    powers: Vec<SMatrix<f64, N, N>>,
    /// What makes the sum of these terms invariant.
    scale: f64,
    state: Limits<N>,
    input: Limits<M>,
    end: Limits<N>,
    end_cost: SMatrix<f64, N, N>,
    /// How large the disturbances are along each axis.
    unit: SVector<f64, N>,
}

/// What a [`TubeMpc`] wants to do.
#[derive(Clone, Debug, PartialEq)]
pub struct TubePlan<const N: usize, const M: usize> {
    /// The planned states `z`, from now to the end of the horizon. The first one is close to the real state, but not
    /// the same.
    pub states: Vec<SVector<f64, N>>,
    /// The planned inputs `v`.
    pub inputs: Vec<SVector<f64, M>>,
    /// What to do now: `v − K (x − z)`.
    pub command: SVector<f64, M>,
    /// What the plan costs, including everything after the horizon.
    pub cost: f64,
}

impl<const N: usize, const M: usize> TubeMpc<N, M> {
    /// Works out the tube, the tighter limits and the set to end in.
    ///
    /// # Errors
    ///
    /// If there is no room for a tube.
    ///
    /// # Panics
    ///
    /// If `horizon` is 0, `excess` is not above 0, or a set of limits is empty.
    pub fn new(problem: TubeProblem<N, M>) -> Result<Self, TubeError> {
        assert!(problem.horizon > 0, "needs at least one step");
        assert!(problem.excess > 0.0, "the excess must be above 0");
        let TubeProblem {
            a, b, cost, excess, ..
        } = problem;
        let gain = match problem.gain {
            Some(gain) => gain,
            None => {
                Disturbed::discrete(a, b, SMatrix::<f64, N, 1>::zeros())
                    .lqr(&cost)?
                    .gain
            }
        };
        let closed = a - b * gain;
        let end_cost = dlyap(
            faer(&closed.transpose()).as_ref(),
            faer(&cost.with_gain(&gain)).as_ref(),
        )
        .map_err(|_| TubeError::NotStable)?;

        let (powers, scale) = tube(&closed, &problem.disturbance, excess)?;
        let mut mpc = Self {
            gain,
            powers,
            scale,
            state: problem.state.clone(),
            input: problem.input.clone(),
            end: Limits {
                normals: Vec::new(),
                offsets: Vec::new(),
            },
            end_cost: fixed(&end_cost),
            unit: problem.disturbance.sizes(),
            problem,
        };
        for i in 0..mpc.state.normals.len() {
            mpc.state.offsets[i] -= mpc.error_reach(&mpc.state.normals[i]);
        }
        for i in 0..mpc.input.normals.len() {
            // The input moves by −K e.
            let direction = -(gain.transpose() * mpc.input.normals[i]);
            mpc.input.offsets[i] -= mpc.error_reach(&direction);
        }
        let offsets = mpc.state.offsets.iter().chain(&mpc.input.offsets);
        if offsets.into_iter().any(|o| o.is_nan() || *o <= 0.0) {
            return Err(TubeError::NoRoom);
        }
        mpc.end = kept_forever(&closed, &gain, &mpc.state, &mpc.input).ok_or(TubeError::NoRoom)?;
        Ok(mpc)
    }

    /// `K`.
    pub const fn gain(&self) -> &SMatrix<f64, M, N> {
        &self.gain
    }

    /// The limits for the planned states.
    pub const fn state_limits(&self) -> &Limits<N> {
        &self.state
    }

    /// The limits for the planned inputs.
    pub const fn input_limits(&self) -> &Limits<M> {
        &self.input
    }

    /// Where each plan has to end. With `v = −K z`, a plan never leaves this set, and keeps all limits in it.
    pub const fn end_limits(&self) -> &Limits<N> {
        &self.end
    }

    /// `P`: from the end of the horizon on, everything costs `zᵀ P z`.
    pub const fn end_cost(&self) -> &SMatrix<f64, N, N> {
        &self.end_cost
    }

    /// How far the error can get along a direction, whatever the disturbances do. It describes the tube
    /// completely (its support function).
    pub fn error_reach(&self, direction: &SVector<f64, N>) -> f64 {
        self.scale
            * self
                .powers
                .iter()
                .map(|p| self.problem.disturbance.reach(&(p.transpose() * direction)))
                .sum::<f64>()
    }

    /// The point of the tube that is farthest along a direction. Use it to draw the tube.
    pub fn farthest_error(&self, direction: &SVector<f64, N>) -> SVector<f64, N> {
        self.powers
            .iter()
            .filter_map(|p| {
                let w = &self.problem.disturbance;
                Some(p * w.farthest(&(p.transpose() * direction))?)
            })
            .sum::<SVector<f64, N>>()
            * self.scale
    }

    /// Plans from the state `x`.
    ///
    /// The plan may start anywhere in the tube around `x`, so that a disturbance does not force it to change.
    ///
    /// # Errors
    ///
    /// If no plan keeps the limits from there. After a first plan this does not happen, as long as the disturbances are in
    /// their set.
    pub fn plan(&self, x: &SVector<f64, N>) -> Result<TubePlan<N, M>, NoSolution> {
        // Variables: v₀ … v_{H−1}, and one disturbance for each term of the tube, in units of its size. Each
        // z_k is a constant plus a matrix times the variables.
        let (horizon, terms) = (self.problem.horizon, self.powers.len());
        let first = horizon * M;
        let size = first + terms * N;
        let Cost { state, input } = self.problem.cost;

        // x − z₀ is in the tube.
        let mut map = OMatrix::<f64, Const<N>, Dyn>::zeros(size);
        for (i, power) in self.powers.iter().enumerate() {
            let block = -power * SMatrix::from_diagonal(&self.unit) * self.scale;
            map.view_mut((0, first + i * N), (N, N)).copy_from(&block);
        }
        let mut constant = *x;
        let mut p = DMatrix::zeros(size, size);
        let mut q = DVector::zeros(size);
        let mut rows = Rows::new(size);
        let mut pay = |map: &OMatrix<f64, Const<N>, Dyn>,
                       constant: &SVector<f64, N>,
                       cost: &SMatrix<f64, N, N>| {
            let weighted = map.tr_mul(cost);
            p += &weighted * map * 2.0;
            q += weighted * constant * 2.0;
        };
        for k in 0..horizon {
            pay(&map, &constant, &state);
            rows.add(&self.state, &map, &constant);
            let mut v = OMatrix::<f64, Const<M>, Dyn>::zeros(size);
            v.view_mut((0, k * M), (M, M)).fill_with_identity();
            rows.add(&self.input, &v, &SVector::zeros());
            map = self.problem.a * map + self.problem.b * v;
            constant = self.problem.a * constant;
        }
        pay(&map, &constant, &self.end_cost);
        rows.add(&self.end, &map, &constant);
        for i in 0..terms {
            let mut w = OMatrix::<f64, Const<N>, Dyn>::zeros(size);
            w.view_mut((0, first + i * N), (N, N))
                .copy_from(&SMatrix::<f64, N, N>::from_diagonal(&self.unit));
            rows.add(&self.problem.disturbance, &w, &SVector::zeros());
        }
        for k in 0..horizon {
            let mut block = p.view_mut((k * M, k * M), (M, M));
            block += input * 2.0;
        }

        // Many disturbances lead to the same z₀, so the cost is flat along some directions. A small price on changing them
        // makes the answer unique, and repeating it takes the price away again (the proximal point method).
        let price = 1e-6 * p.amax();
        for i in first..size {
            p[(i, i)] += price;
        }
        let solver = Closest::new(p, &rows).ok_or(NoSolution)?;
        let mut best = DVector::zeros(size);
        for _ in 0..3 {
            let mut towards = q.clone();
            for i in first..size {
                towards[i] -= price * best[i];
            }
            best = solver.solve(&towards).ok_or(NoSolution)?;
        }

        let mut z = *x;
        for (i, power) in self.powers.iter().enumerate() {
            let w = SVector::<f64, N>::from_fn(|j, _| best[first + i * N + j] * self.unit[j]);
            z -= power * w * self.scale;
        }
        let (mut states, mut inputs, mut cost) = (vec![z], Vec::with_capacity(horizon), 0.0);
        for k in 0..horizon {
            let v = SVector::<f64, M>::from_fn(|i, _| best[k * M + i]);
            cost += z.dot(&(state * z)) + v.dot(&(input * v));
            z = self.problem.a * z + self.problem.b * v;
            states.push(z);
            inputs.push(v);
        }
        cost += z.dot(&(self.end_cost * z));
        Ok(TubePlan {
            command: inputs[0] - self.gain * (x - states[0]),
            states,
            inputs,
            cost,
        })
    }
}

/// Limits `g · ξ ≤ h` for the variables `ξ` of a plan.
struct Rows {
    /// One column for each limit.
    normals: DMatrix<f64>,
    offsets: Vec<f64>,
}

impl Rows {
    fn new(size: usize) -> Self {
        Self {
            normals: DMatrix::zeros(size, 0),
            offsets: Vec::new(),
        }
    }

    /// The point `map ξ + constant` is within `limits`.
    fn add<const D: usize>(
        &mut self,
        limits: &Limits<D>,
        map: &OMatrix<f64, Const<D>, Dyn>,
        constant: &SVector<f64, D>,
    ) {
        let before = self.offsets.len();
        let normals = std::mem::replace(&mut self.normals, DMatrix::zeros(0, 0));
        self.normals = normals.resize_horizontally(before + limits.normals.len(), 0.0);
        for (i, (n, o)) in limits.normals.iter().zip(&limits.offsets).enumerate() {
            self.normals.set_column(before + i, &map.tr_mul(n));
            self.offsets.push(o - n.dot(constant));
        }
    }
}

/// Minimizes `½ ξᵀ P ξ + qᵀ ξ` with limits, for a positive definite `P`, by adding one broken limit after the other
/// (the dual method of Goldfarb and Idnani, 1983).
///
/// [`Qp`] would be the obvious choice. But its interior-point method needs some room between the limits, and
/// at the edge of what is possible a plan has next to none: it gave up on about one in seven plans that do exist. This
/// one ends after finitely many steps, and it knows for sure if there is no answer.
struct Closest {
    /// `P = L Lᵀ`.
    root: Cholesky<f64, Dyn>,
    /// The limits for `y = Lᵀ ξ`, each scaled to a normal of length 1.
    normals: DMatrix<f64>,
    offsets: Vec<f64>,
}

impl Closest {
    fn new(p: DMatrix<f64>, rows: &Rows) -> Option<Self> {
        let root = p.cholesky()?;
        let mut normals = root.l().solve_lower_triangular(&rows.normals)?;
        let mut offsets = rows.offsets.clone();
        for (mut n, o) in normals.column_iter_mut().zip(&mut offsets) {
            let size = n.norm();
            if size > 0.0 {
                n /= size;
                *o /= size;
            }
        }
        Some(Self {
            root,
            normals,
            offsets,
        })
    }

    fn solve(&self, q: &DVector<f64>) -> Option<DVector<f64>> {
        // The nearest point to y₀ that keeps the limits.
        let lower = self.root.l();
        let mut y = -lower.solve_lower_triangular(q)?;
        let tolerance = 1e-10 * (1.0 + y.amax());
        // The limits that hold it back, and how strongly.
        let (mut active, mut forces): (Vec<usize>, Vec<f64>) = (Vec::new(), Vec::new());
        for _ in 0..100 * (1 + self.offsets.len()) {
            let broken = self.normals.tr_mul(&y);
            let (worst, gap) = (0..self.offsets.len())
                .map(|i| (i, broken[i] - self.offsets[i]))
                .max_by(|a, b| a.1.total_cmp(&b.1))?;
            if gap <= tolerance {
                return lower.tr_solve_lower_triangular(&y);
            }
            if active.contains(&worst) {
                return None;
            }
            let normal = self.normals.column(worst);
            let mut force = 0.0;
            loop {
                // What is left of the new normal without those that already push, and how these have to give way.
                let (share, rest) = self.split(&active, &normal.into_owned())?;
                let square = rest.norm_squared();
                let gap = normal.dot(&y) - self.offsets[worst];
                let full = if square > 1e-14 {
                    gap / square
                } else {
                    f64::INFINITY
                };
                let (first, partial) = (0..active.len())
                    .filter(|&j| share[j] > 1e-12)
                    .map(|j| (j, forces[j] / share[j]))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or((0, f64::INFINITY));
                let step = full.min(partial);
                if step.is_infinite() || step.is_nan() {
                    return None;
                }
                for (f, s) in forces.iter_mut().zip(share.iter()) {
                    *f = (*f - step * s).max(0.0);
                }
                force += step;
                if full.is_finite() {
                    y -= &rest * step;
                }
                if full <= partial {
                    active.push(worst);
                    forces.push(force);
                    break;
                }
                active.remove(first);
                forces.remove(first);
            }
        }
        None
    }

    /// Writes `normal` as a sum of the active ones, and a rest at a right angle to all of them.
    fn split(
        &self,
        active: &[usize],
        normal: &DVector<f64>,
    ) -> Option<(DVector<f64>, DVector<f64>)> {
        if active.is_empty() {
            return Some((DVector::zeros(0), normal.clone()));
        }
        let qr = self.normals.select_columns(active).qr();
        let (q, r) = (qr.q(), qr.r());
        let along = q.tr_mul(normal);
        let mut rest = normal - &q * &along;
        // Once more, because the first round leaves some rounding.
        let again = q.tr_mul(&rest);
        rest -= &q * &again;
        let share = r.solve_upper_triangular(&(along + again))?;
        Some((share, rest))
    }
}

/// The powers of `closed` and the factor in front of their sum, so that
/// `factor · (W + closed W + closed² W + …)` is a set that `e → closed e + w` never leaves.
fn tube<const N: usize>(
    closed: &SMatrix<f64, N, N>,
    disturbance: &Limits<N>,
    excess: f64,
) -> Result<(Vec<SMatrix<f64, N, N>>, f64), TubeError> {
    if disturbance.offsets.iter().any(|o| o.is_nan() || *o <= 0.0) {
        return Err(TubeError::BadDisturbance);
    }
    let mut powers = vec![SMatrix::identity()];
    // 10 000 steps are more than anything needs that was sampled in a sensible way.
    for _ in 0..10_000 {
        let next: SMatrix<f64, N, N> = closed * powers[powers.len() - 1];
        // The smallest share with closed^s W ⊂ share · W.
        let share = disturbance
            .normals
            .iter()
            .zip(&disturbance.offsets)
            .map(|(n, o)| disturbance.reach(&(next.transpose() * n)) / o)
            .fold(0.0, f64::max);
        if share.is_infinite() {
            return Err(TubeError::BadDisturbance);
        }
        // The tube is at most 1 / (1 − share) times the smallest one.
        if share <= excess / (1.0 + excess) {
            return Ok((powers, 1.0 / (1.0 - share)));
        }
        powers.push(next);
    }
    Err(TubeError::NotStable)
}

/// All `z` from which `z → closed z` and `v = −gain z` keep the limits forever (Gilbert and Tan, 1991).
fn kept_forever<const N: usize, const M: usize>(
    closed: &SMatrix<f64, N, N>,
    gain: &SMatrix<f64, M, N>,
    state: &Limits<N>,
    input: &Limits<M>,
) -> Option<Limits<N>> {
    let mut kept = state.clone();
    kept.normals
        .extend(input.normals.iter().map(|n| -(gain.transpose() * n)));
    kept.offsets.extend(&input.offsets);
    let now = kept.clone();
    let mut power = *closed;
    for _ in 0..1000 {
        // The limits of a later step. Once all of them follow from the earlier ones, so do all others.
        let mut is_new = false;
        for (n, o) in now.normals.iter().zip(&now.offsets) {
            let later = power.transpose() * n;
            if kept.reach(&later) > o * (1.0 + 1e-7) {
                kept.normals.push(later);
                kept.offsets.push(*o);
                is_new = true;
            }
        }
        if !is_new {
            return Some(kept);
        }
        power = closed * power;
    }
    None
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Vector1, Vector2};

    use super::*;

    fn scalar(disturbance: f64) -> TubeProblem<1, 1> {
        TubeProblem {
            a: Matrix1::new(1.2),
            b: Matrix1::new(1.0),
            cost: Cost::new(Matrix1::new(1.0), Matrix1::new(1.0)),
            gain: Some(Matrix1::new(0.7)),
            state: Limits::within(&Vector1::new(2.0)),
            input: Limits::within(&Vector1::new(1.5)),
            disturbance: Limits::within(&Vector1::new(disturbance)),
            horizon: 5,
            excess: 1e-6,
        }
    }

    #[test]
    fn one_state_has_formulas() {
        // e → 0.5 e + w with |w| ≤ 0.1 stays within 0.1 / (1 − 0.5).
        let mpc = TubeMpc::new(scalar(0.1)).unwrap();
        assert!((mpc.error_reach(&Vector1::new(-1.0)) - 0.2).abs() < 1e-6);
        assert!((mpc.state_limits().offsets[0] - 1.8).abs() < 1e-6);
        assert!((mpc.input_limits().offsets[1] - (1.5 - 0.14)).abs() < 1e-6);
        // The input is the tighter limit: |0.7 z| ≤ 1.36.
        let end = mpc.end_limits().reach(&Vector1::new(1.0));
        assert!((end - 1.8_f64.min(1.36 / 0.7)).abs() < 1e-6, "{end}");
        // P = 0.25 P + 1 + 0.49
        assert!((mpc.end_cost()[0] - 1.49 / 0.75).abs() < 1e-12);
    }

    #[test]
    fn the_plan_uses_the_tube_around_the_state() {
        let mpc = TubeMpc::new(scalar(0.1)).unwrap();
        // Within the tube around 0, the best plan is to do nothing but correct.
        let plan = mpc.plan(&Vector1::new(0.15)).unwrap();
        assert!(plan.cost.abs() < 1e-6, "{}", plan.cost);
        assert!((plan.command[0] + 0.7 * 0.15).abs() < 1e-3);
        assert!(mpc.plan(&Vector1::new(1.99)).is_ok());
        assert!(mpc.plan(&Vector1::new(2.01)).is_err());
    }

    #[test]
    fn too_much_is_too_much() {
        assert_eq!(TubeMpc::new(scalar(1.1)).unwrap_err(), TubeError::NoRoom);
        assert_eq!(
            TubeMpc::new(scalar(0.0)).unwrap_err(),
            TubeError::BadDisturbance
        );
        let lazy = TubeProblem {
            gain: Some(Matrix1::zeros()),
            ..scalar(0.1)
        };
        assert_eq!(TubeMpc::new(lazy).unwrap_err(), TubeError::NotStable);
    }

    #[test]
    fn limits_know_their_farthest_point() {
        let limits = Limits::between(&Vector2::new(-1.0, 0.0), &Vector2::new(2.0, 3.0));
        assert!((limits.reach(&Vector2::new(1.0, -2.0)) - 2.0).abs() < 1e-7);
        assert!((limits.reach(&Vector2::new(-1.0, 1.0)) - 4.0).abs() < 1e-7);
        assert!((limits.room(&Vector2::new(1.5, 1.0)) - 0.5).abs() < 1e-15);
        let open = Limits {
            normals: vec![Vector2::new(1.0, 0.0)],
            offsets: vec![1.0],
        };
        assert!(open.reach(&Vector2::new(0.0, 1.0)).is_infinite());
    }
}
