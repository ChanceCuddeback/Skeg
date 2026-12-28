//! Eligibility traces with linear function approximation (S&B Ch. 12).
//!
//! The λ-return mixes the n-step returns of all lengths,
//!
//! ```text
//! G^λₜ = rₜ₊₁ + γₜ₊₁ [(1 − λₜ₊₁) v̂(sₜ₊₁) + λₜ₊₁ G^λₜ₊₁],
//! ```
//!
//! and needs the future. An **eligibility trace** `z`, a vector as long as the
//! weights `w`, gets the same effect from the past: it remembers which weights
//! took part in recent predictions, and every TD error `δ` is sent back along it,
//! `w += α δ z`. [`td`](crate::td) and [`tabular`](crate::tabular) do this for
//! tables. Here `v̂(s) = w · x(s)` for any [`FeatureMap`], and `λ` and `γ` may
//! depend on the state (§12.8).
//!
//! # Learners
//!
//! Every method is a [`TraceLearner`] that is fed one [`TraceStep`] at a time.
//!
//! | Learner | What it is | S&B |
//! |---|---|---|
//! | [`TdLambda`] | semi-gradient TD(λ); accumulating, replacing or dutch trace; off-policy with `ρ` | §12.2, 12.7, 12.9 |
//! | [`TruncatedTd`] | TTD(λ): λ-returns cut after `n` steps, applied `n` steps late | §12.3 |
//! | [`OnlineLambdaReturn`] | redoes all updates whenever a step is added; O(T²), the ideal | §12.4 |
//! | [`TrueOnlineTd`] | the same weights in O(d) per step, with a dutch trace | §12.5 |
//! | [`ActionTdLambda`] | action values with an expected backup: Expected SARSA(λ), Tree-Backup(λ), Watkins's Q(λ) | §12.9, 12.10 |
//! | [`GtdLambda`], [`GqLambda`], [`HtdLambda`], [`EmphaticTd`] | stable off-policy | §12.11 |
//!
//! SARSA(λ) is TD(λ) on state–action features, so [`sarsa_lambda_linear`] runs any
//! of the on-policy learners, and with [`TrueOnlineTd`] it is true online SARSA(λ).
//! [`expected_lambda_control`] runs the off-policy control methods and
//! [`predict_episode`] evaluates a policy.
//!
//! # Conventions
//!
//! A terminal state has no features, so its value is zero and nothing bootstraps
//! from it. A time limit is not a terminal state: the last step then carries the
//! features of the state that was reached, and bootstraps from them. Traces are
//! cleared when an episode starts.
//!
//! [`LinearPrediction`] computes the exact answers: the true values, the weights
//! that each family converges to, and the matrix that decides if it converges.

use rand::{Rng, RngExt};
use skeg_lab_core::{Mat, linalg};

use crate::env::{DiscreteActions, Environment};
use crate::features::{FeatureMap, FeatureVec, PerAction, add_scaled, dot};
use crate::mdp::FiniteMdp;
use crate::policy::{TabularPolicy, argmax_random_tie, epsilon_greedy_probs};

/// A trace vector that only visits its nonzero entries.
///
/// With tile coding a few hundred of many thousand traces are nonzero, so the
/// trace keeps a list of the active indices next to a dense array of values.
/// Decay, the update of the weights and dot products cost O(active). A trace never
/// decays to exactly zero, though, so entries whose magnitude is at most `cutoff`
/// are dropped. With `cutoff = 0` (the default of every learner) the trace is
/// exact. A small cutoff such as `1e-4` forgets a feature after about
/// `ln(1e-4) / ln(γλ)` steps; what is lost is at most
/// `cutoff / (1 − γλ)` times the largest `α |δ|` per weight and visit.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseTrace {
    values: Vec<f64>,
    active: Vec<usize>,
    is_active: Vec<bool>,
    cutoff: f64,
}

impl SparseTrace {
    /// A zero trace for `dim` weights that drops entries of magnitude `cutoff` or less.
    ///
    /// # Panics
    ///
    /// If `cutoff` is negative or NaN.
    pub fn new(dim: usize, cutoff: f64) -> Self {
        assert!(cutoff >= 0.0, "the trace cutoff cannot be negative");
        Self {
            values: vec![0.0; dim],
            active: Vec::new(),
            is_active: vec![false; dim],
            cutoff,
        }
    }

    /// Set every entry to zero.
    pub fn reset(&mut self) {
        for &i in &self.active {
            self.values[i] = 0.0;
            self.is_active[i] = false;
        }
        self.active.clear();
    }

    /// `z ← factor · z`, dropping the entries that become negligible.
    #[expect(
        clippy::float_cmp,
        reason = "only a factor of exactly 1 (e.g. ρ on-policy) can be skipped"
    )]
    pub fn scale(&mut self, factor: f64) {
        if factor == 1.0 {
            return;
        }
        let Self {
            values,
            active,
            is_active,
            cutoff,
        } = self;
        active.retain(|&i| {
            values[i] *= factor;
            // Written so that a NaN stays and is noticed, not silently dropped.
            let drop = values[i].abs() <= *cutoff;
            if drop {
                values[i] = 0.0;
                is_active[i] = false;
            }
            !drop
        });
    }

    /// `z[i]`.
    pub fn get(&self, i: usize) -> f64 {
        self.values[i]
    }

    /// `z[i] ← value`.
    pub fn set(&mut self, i: usize, value: f64) {
        if !self.is_active[i] {
            self.is_active[i] = true;
            self.active.push(i);
        }
        self.values[i] = value;
    }

    /// `z ← z + scale · x`.
    pub fn add(&mut self, scale: f64, x: &[(usize, f64)]) {
        for &(i, xi) in x {
            self.set(i, self.values[i] + scale * xi);
        }
    }

    /// `z · x` for a sparse vector.
    pub fn dot(&self, x: &[(usize, f64)]) -> f64 {
        dot(&self.values, x)
    }

    /// `z · v` for a dense vector.
    pub fn dot_dense(&self, v: &[f64]) -> f64 {
        self.active.iter().map(|&i| self.values[i] * v[i]).sum()
    }

    /// `w ← w + scale · z`.
    pub fn add_to(&self, scale: f64, w: &mut [f64]) {
        for &i in &self.active {
            w[i] += scale * self.values[i];
        }
    }

    /// Number of entries that are stored.
    pub fn active(&self) -> usize {
        self.active.len()
    }
}

/// One transition `sₜ → sₜ₊₁` as the learners see it.
///
/// For state values `x = x(sₜ)` and `next = x(sₜ₊₁)`. For action values
/// `x = x(sₜ, aₜ)`, and `next` is `x(sₜ₊₁, aₜ₊₁)` (SARSA) or the average of
/// `x(sₜ₊₁, ·)` under the target policy (see [`expected_features`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceStep<'a> {
    /// Features of the prediction that is updated.
    pub x: &'a [(usize, f64)],
    /// Reward for the transition.
    pub reward: f64,
    /// Features that the target bootstraps from; empty at a terminal state.
    pub next: &'a [(usize, f64)],
    /// Discount `γₜ₊₁ = γ(sₜ₊₁)` on entering the next state.
    pub gamma: f64,
    /// `λₜ₊₁ = λ(sₜ₊₁)`: how much of the target after `sₜ₊₁` is *not* bootstrapped.
    pub lambda: f64,
    /// Importance ratio `ρₜ = π(aₜ | sₜ) / b(aₜ | sₜ)`; 1 on-policy. The learners for
    /// action values take the coefficient of the old trace here, which is
    /// `π(aₜ | sₜ)` for tree backups and 0 or 1 for Watkins's Q(λ).
    pub rho: f64,
    /// Interest `iₜ ≥ 0` in getting `sₜ` right. Only [`EmphaticTd`] uses it.
    pub interest: f64,
}

impl<'a> TraceStep<'a> {
    /// An on-policy step with interest 1.
    pub fn new(
        x: &'a [(usize, f64)],
        reward: f64,
        next: &'a [(usize, f64)],
        gamma: f64,
        lambda: f64,
    ) -> Self {
        Self {
            x,
            reward,
            next,
            gamma,
            lambda,
            rho: 1.0,
            interest: 1.0,
        }
    }

    /// The same step with importance ratio (or trace coefficient) `rho`.
    #[must_use]
    pub fn with_rho(self, rho: f64) -> Self {
        Self { rho, ..self }
    }

    /// The same step with interest `interest`.
    #[must_use]
    pub fn with_interest(self, interest: f64) -> Self {
        Self { interest, ..self }
    }

    /// The TD error `δ = r + γ w · x' − w · x`.
    fn td_error(&self, w: &[f64]) -> f64 {
        self.reward + self.gamma * dot(w, self.next) - dot(w, self.x)
    }
}

/// An online learner of linear values that carries a trace through an episode.
///
/// Call [`start_episode`](Self::start_episode), then [`step`](Self::step) for each
/// transition in order (the `next` of one step is the `x` of the following one for
/// state values), then [`end_episode`](Self::end_episode).
pub trait TraceLearner {
    /// The current weights.
    fn weights(&self) -> &[f64];

    /// Forget the previous episode.
    fn start_episode(&mut self);

    /// Learn from one transition.
    fn step(&mut self, s: &TraceStep<'_>);

    /// Finish what the episode left pending. Most learners have nothing to do.
    fn end_episode(&mut self) {}
}

/// How the trace of [`TdLambda`] responds to the features of a visited state.
///
/// Before each rule the old trace has already decayed by `γₜλₜ`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearTrace {
    /// `z += x`: repeated visits add up.
    Accumulating,
    /// `zᵢ = xᵢ` where `xᵢ ≠ 0`: a revisit resets the trace. Meant for binary features.
    Replacing,
    /// [`Replacing`](Self::Replacing), and the traces of the same state features for
    /// all *other* actions are set to zero: the agent has just chosen again in
    /// this state, so its earlier choices there no longer earn credit. For features
    /// laid out by [`PerAction`], where `block` is the number of weights per action.
    ReplacingClear {
        /// Number of weights per action, `PerAction::states.dim()`.
        block: usize,
    },
    /// `z += (1 − α z · x) x`: between the two above. This is the trace of true online
    /// TD(λ), here *without* its two correction terms; see [`TrueOnlineTd`].
    Dutch,
}

/// Semi-gradient TD(λ) (S&B §12.2): `w += α δ z`.
///
/// Off-policy the trace is `z ← ρ (γλ z + x)`, the policy-evaluation form with
/// control variates (§12.9): when `ρ = 0` the target falls back to the current
/// value, not to zero. That corrects *which returns* are averaged but not *how
/// often states are updated*, so it can still diverge; [`GtdLambda`] and the others
/// cannot.
///
/// On features of state–action pairs this is SARSA(λ).
#[derive(Clone, Debug)]
pub struct TdLambda {
    w: Vec<f64>,
    z: SparseTrace,
    alpha: f64,
    kind: LinearTrace,
    decay: f64,
}

impl TdLambda {
    /// Start from `weights` with step size `alpha`.
    pub fn new(weights: Vec<f64>, alpha: f64, kind: LinearTrace) -> Self {
        Self {
            z: SparseTrace::new(weights.len(), 0.0),
            w: weights,
            alpha,
            kind,
            decay: 0.0,
        }
    }

    /// Drop trace entries up to `cutoff`; see [`SparseTrace`].
    #[must_use]
    pub fn with_cutoff(mut self, cutoff: f64) -> Self {
        self.z = SparseTrace::new(self.w.len(), cutoff);
        self
    }

    /// The current trace.
    pub fn trace(&self) -> &SparseTrace {
        &self.z
    }
}

impl TraceLearner for TdLambda {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.z.reset();
        self.decay = 0.0;
    }

    fn step(&mut self, s: &TraceStep<'_>) {
        let delta = s.td_error(&self.w);
        self.z.scale(self.decay);
        match self.kind {
            LinearTrace::Accumulating => self.z.add(1.0, s.x),
            LinearTrace::Replacing => replace(&mut self.z, s.x),
            LinearTrace::ReplacingClear { block } => {
                for &(i, _) in s.x {
                    // Indices of the same feature under every action.
                    for j in (i % block..self.w.len()).step_by(block) {
                        if self.z.get(j).abs() > 0.0 {
                            self.z.set(j, 0.0);
                        }
                    }
                }
                replace(&mut self.z, s.x);
            }
            LinearTrace::Dutch => {
                let overlap = self.z.dot(s.x);
                self.z.add(1.0 - self.alpha * overlap, s.x);
            }
        }
        self.z.scale(s.rho);
        self.z.add_to(self.alpha * delta, &mut self.w);
        self.decay = s.gamma * s.lambda;
    }
}

fn replace(z: &mut SparseTrace, x: &[(usize, f64)]) {
    // A dense basis also lists its zeros, and those are not visits.
    for &(i, xi) in x.iter().filter(|(_, xi)| xi.abs() > 0.0) {
        z.set(i, xi);
    }
}

/// True online TD(λ) (S&B §12.5; van Seijen & Sutton 2014).
///
/// It gives exactly the weights of the [`OnlineLambdaReturn`] at every step, for
/// the cost of ordinary TD(λ). With `V = w · x`, `V' = w · x'` and `V_old` the value
/// of `x` before the last update,
///
/// ```text
/// z ← γλ z + (1 − α γλ z · x) x
/// w ← w + α (δ + V − V_old) z − α (V − V_old) x.
/// ```
///
/// The terms in `V − V_old` account for the last update having moved the value of
/// the state it led to. On-policy only.
#[derive(Clone, Debug)]
pub struct TrueOnlineTd {
    w: Vec<f64>,
    z: SparseTrace,
    alpha: f64,
    decay: f64,
    v_old: f64,
}

impl TrueOnlineTd {
    /// Start from `weights` with step size `alpha`.
    pub fn new(weights: Vec<f64>, alpha: f64) -> Self {
        Self {
            z: SparseTrace::new(weights.len(), 0.0),
            w: weights,
            alpha,
            decay: 0.0,
            v_old: 0.0,
        }
    }

    /// Drop trace entries up to `cutoff`; see [`SparseTrace`].
    #[must_use]
    pub fn with_cutoff(mut self, cutoff: f64) -> Self {
        self.z = SparseTrace::new(self.w.len(), cutoff);
        self
    }
}

impl TraceLearner for TrueOnlineTd {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.z.reset();
        self.decay = 0.0;
        // With z = 0 the first update is α δ x whatever V_old is: it cancels.
        self.v_old = 0.0;
    }

    /// # Panics
    ///
    /// If `rho` is not 1: the equivalence holds on-policy only.
    fn step(&mut self, s: &TraceStep<'_>) {
        assert!(
            (s.rho - 1.0).abs() < 1e-12,
            "true online TD(λ) is on-policy, got ρ = {}",
            s.rho
        );
        let v = dot(&self.w, s.x);
        let v_next = dot(&self.w, s.next);
        let delta = s.reward + s.gamma * v_next - v;
        self.z.scale(self.decay);
        let overlap = self.z.dot(s.x);
        self.z.add(1.0 - self.alpha * overlap, s.x);
        let moved = v - self.v_old;
        self.z.add_to(self.alpha * (delta + moved), &mut self.w);
        add_scaled(&mut self.w, -self.alpha * moved, s.x);
        self.v_old = v_next;
        self.decay = s.gamma * s.lambda;
    }
}

/// A stored transition of a forward-view method.
#[derive(Clone, Debug)]
struct Stored {
    x: FeatureVec,
    reward: f64,
    gamma: f64,
    lambda: f64,
    rho: f64,
    /// `v̂(sₜ, wₜ₋₁)` and `v̂(sₜ₊₁, wₜ)`: each state is valued once, with the weights
    /// at the time it was reached.
    v: f64,
    v_next: f64,
}

impl Stored {
    fn new(s: &TraceStep<'_>, w: &[f64], previous: Option<&Self>) -> Self {
        Self {
            x: s.x.to_vec(),
            reward: s.reward,
            gamma: s.gamma,
            lambda: s.lambda,
            rho: s.rho,
            v: previous.map_or_else(|| dot(w, s.x), |p| p.v_next),
            v_next: dot(w, s.next),
        }
    }
}

/// `G^λ_{t:h}` for every stored step, where `h` is the end of the last one.
/// The return beyond the horizon is replaced by the value of the last state.
/// Off-policy, `(1 − ρ) v̂(sₜ)` is the control variate of §12.9.
fn truncated_returns(steps: &[Stored]) -> Vec<f64> {
    let mut g = steps.last().map_or(0.0, |s| s.v_next);
    let mut out: Vec<f64> = steps
        .iter()
        .rev()
        .map(|s| {
            let target = s.reward + s.gamma * ((1.0 - s.lambda) * s.v_next + s.lambda * g);
            g = s.rho * target + (1.0 - s.rho) * s.v;
            g
        })
        .collect();
    out.reverse();
    out
}

/// The online λ-return algorithm (S&B §12.4).
///
/// When step `h` arrives, the λ-returns of *all* earlier states can look one step
/// further. The algorithm goes back to the weights from before the episode and redoes
/// every update with the longer returns. This is what TD(λ) approximates, and what
/// [`TrueOnlineTd`] computes exactly. Step `h` costs O(h), an episode O(T²), and
/// the whole episode is stored: use it as ground truth, not to learn.
#[derive(Clone, Debug)]
pub struct OnlineLambdaReturn {
    w: Vec<f64>,
    start: Vec<f64>,
    steps: Vec<Stored>,
    alpha: f64,
}

impl OnlineLambdaReturn {
    /// Start from `weights` with step size `alpha`.
    pub fn new(weights: Vec<f64>, alpha: f64) -> Self {
        Self {
            start: weights.clone(),
            w: weights,
            steps: Vec::new(),
            alpha,
        }
    }
}

impl TraceLearner for OnlineLambdaReturn {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.start.clone_from(&self.w);
        self.steps.clear();
    }

    fn step(&mut self, s: &TraceStep<'_>) {
        let stored = Stored::new(s, &self.w, self.steps.last());
        self.steps.push(stored);
        self.w.clone_from(&self.start);
        for (s, g) in self.steps.iter().zip(truncated_returns(&self.steps)) {
            let error = g - dot(&self.w, &s.x);
            add_scaled(&mut self.w, self.alpha * error, &s.x);
        }
    }
}

/// Truncated TD(λ), or TTD(λ) (S&B §12.3).
///
/// The λ-return is cut off `n` steps ahead, `G^λ_{t:t+n}`, and the update of `sₜ` waits
/// until step `t + n`. This is the λ-return version of n-step TD: no trace, but `n`
/// stored steps. The last `n − 1` updates happen in
/// [`end_episode`](TraceLearner::end_episode), with returns cut at the end of the episode.
/// `n = 1` is TD(0) for every `λ`.
#[derive(Clone, Debug)]
pub struct TruncatedTd {
    w: Vec<f64>,
    steps: Vec<Stored>,
    alpha: f64,
    n: usize,
}

impl TruncatedTd {
    /// Start from `weights` with step size `alpha` and horizon `n`.
    ///
    /// # Panics
    ///
    /// If `n` is zero.
    pub fn new(weights: Vec<f64>, alpha: f64, n: usize) -> Self {
        assert!(n > 0, "n must be at least 1");
        Self {
            w: weights,
            steps: Vec::new(),
            alpha,
            n,
        }
    }

    /// Update the oldest stored state from the steps that are there.
    fn update_oldest(&mut self) {
        let g = truncated_returns(&self.steps)[0];
        let oldest = self.steps.remove(0);
        let error = g - dot(&self.w, &oldest.x);
        add_scaled(&mut self.w, self.alpha * error, &oldest.x);
    }
}

impl TraceLearner for TruncatedTd {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.steps.clear();
    }

    fn step(&mut self, s: &TraceStep<'_>) {
        let stored = Stored::new(s, &self.w, self.steps.last());
        self.steps.push(stored);
        if self.steps.len() == self.n {
            self.update_oldest();
        }
    }

    fn end_episode(&mut self) {
        while !self.steps.is_empty() {
            self.update_oldest();
        }
    }
}

/// TD(λ) for action values with an expected backup (S&B §12.9 and 12.10).
///
/// The error `δ = r + γ Σₐ π(a | s') q̂(s', a) − q̂(s, a)` contains no sampled next action,
/// so the action just taken needs no correction and only the *old* trace is weighted:
///
/// ```text
/// z ← γλ c z + x(s, a),    w += α δ z.
/// ```
///
/// The coefficient `c` is [`TraceStep::rho`], and it names the algorithm (with `next`
/// from [`expected_features`]):
///
/// | `c` | Algorithm |
/// |---|---|
/// | `π(a ∣ s) / b(a ∣ s)` | Expected SARSA(λ) with importance sampling |
/// | `π(a ∣ s)` | Tree-Backup(λ), which needs no `b` |
/// | 1 if `a` is greedy, else 0 | Watkins's Q(λ): the trace ends at an exploratory action |
#[derive(Clone, Debug)]
pub struct ActionTdLambda {
    w: Vec<f64>,
    z: SparseTrace,
    alpha: f64,
    decay: f64,
}

impl ActionTdLambda {
    /// Start from `weights` with step size `alpha`.
    pub fn new(weights: Vec<f64>, alpha: f64) -> Self {
        Self {
            z: SparseTrace::new(weights.len(), 0.0),
            w: weights,
            alpha,
            decay: 0.0,
        }
    }

    /// Drop trace entries up to `cutoff`; see [`SparseTrace`].
    #[must_use]
    pub fn with_cutoff(mut self, cutoff: f64) -> Self {
        self.z = SparseTrace::new(self.w.len(), cutoff);
        self
    }
}

impl TraceLearner for ActionTdLambda {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.z.reset();
        self.decay = 0.0;
    }

    fn step(&mut self, s: &TraceStep<'_>) {
        let delta = s.td_error(&self.w);
        self.z.scale(self.decay * s.rho);
        self.z.add(1.0, s.x);
        self.z.add_to(self.alpha * delta, &mut self.w);
        self.decay = s.gamma * s.lambda;
    }
}

/// The update shared by GTD(λ) and GQ(λ), after the trace has been updated:
/// TD(λ), a correction along the next features, and the LMS rule for `v`.
fn gradient_td_update(
    w: &mut [f64],
    v: &mut [f64],
    z: &SparseTrace,
    s: &TraceStep<'_>,
    (alpha, beta): (f64, f64),
) {
    let delta = s.td_error(w);
    let correction = s.gamma * (1.0 - s.lambda) * z.dot_dense(v);
    let expected = dot(v, s.x);
    z.add_to(alpha * delta, w);
    add_scaled(w, -alpha * correction, s.next);
    z.add_to(beta * delta, v);
    add_scaled(v, -beta * expected, s.x);
}

/// GTD(λ), gradient TD for state values, also called TDC(λ) (S&B §12.11).
///
/// Stochastic gradient descent on the projected Bellman error, so it is stable
/// off-policy. The gradient is a product of two expectations; a second weight vector
/// `v` learns one of them at step size `β`:
///
/// ```text
/// z ← ρ (γλ z + x)
/// w ← w + α δ z − α γ (1 − λ) (z · v) x'
/// v ← v + β δ z − β (v · x) x.
/// ```
///
/// With `β = 0` the vector `v` stays zero and this is off-policy TD(λ).
#[derive(Clone, Debug)]
pub struct GtdLambda {
    w: Vec<f64>,
    v: Vec<f64>,
    z: SparseTrace,
    steps: (f64, f64),
    decay: f64,
}

impl GtdLambda {
    /// Start from `weights` with step size `alpha` for `w` and `beta` for `v`.
    pub fn new(weights: Vec<f64>, alpha: f64, beta: f64) -> Self {
        Self {
            v: vec![0.0; weights.len()],
            z: SparseTrace::new(weights.len(), 0.0),
            w: weights,
            steps: (alpha, beta),
            decay: 0.0,
        }
    }
}

impl TraceLearner for GtdLambda {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.z.reset();
        self.decay = 0.0;
    }

    fn step(&mut self, s: &TraceStep<'_>) {
        self.z.scale(self.decay);
        self.z.add(1.0, s.x);
        self.z.scale(s.rho);
        gradient_td_update(&mut self.w, &mut self.v, &self.z, s, self.steps);
        self.decay = s.gamma * s.lambda;
    }
}

/// GQ(λ), gradient TD for action values (S&B §12.11).
///
/// [`GtdLambda`] with the trace of [`ActionTdLambda`], `z ← γλρ z + x(s, a)`, and the
/// average next features under the target policy, so it learns `q` of a policy other
/// than the one that acts. With `β = 0` it is [`ActionTdLambda`].
#[derive(Clone, Debug)]
pub struct GqLambda {
    w: Vec<f64>,
    v: Vec<f64>,
    z: SparseTrace,
    steps: (f64, f64),
    decay: f64,
}

impl GqLambda {
    /// Start from `weights` with step size `alpha` for `w` and `beta` for `v`.
    pub fn new(weights: Vec<f64>, alpha: f64, beta: f64) -> Self {
        Self {
            v: vec![0.0; weights.len()],
            z: SparseTrace::new(weights.len(), 0.0),
            w: weights,
            steps: (alpha, beta),
            decay: 0.0,
        }
    }
}

impl TraceLearner for GqLambda {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.z.reset();
        self.decay = 0.0;
    }

    fn step(&mut self, s: &TraceStep<'_>) {
        self.z.scale(self.decay * s.rho);
        self.z.add(1.0, s.x);
        gradient_td_update(&mut self.w, &mut self.v, &self.z, s, self.steps);
        self.decay = s.gamma * s.lambda;
    }
}

/// HTD(λ), the hybrid of TD(λ) and GTD(λ) (S&B §12.11).
///
/// It carries a second trace `z_b ← γλ z_b + x` without importance ratios. The correction
/// is proportional to `z − z_b`, so on-policy it vanishes and HTD(λ) *is* TD(λ),
/// whatever `β`; off-policy it has the stability of the gradient methods:
///
/// ```text
/// w ← w + α δ z + α ((z − z_b) · v) (x − γ x')
/// v ← v + β δ z − β (z_b · v) (x − γ x').
/// ```
#[derive(Clone, Debug)]
pub struct HtdLambda {
    w: Vec<f64>,
    v: Vec<f64>,
    z: SparseTrace,
    z_b: SparseTrace,
    alpha: f64,
    beta: f64,
    decay: f64,
}

impl HtdLambda {
    /// Start from `weights` with step size `alpha` for `w` and `beta` for `v`.
    pub fn new(weights: Vec<f64>, alpha: f64, beta: f64) -> Self {
        Self {
            v: vec![0.0; weights.len()],
            z: SparseTrace::new(weights.len(), 0.0),
            z_b: SparseTrace::new(weights.len(), 0.0),
            w: weights,
            alpha,
            beta,
            decay: 0.0,
        }
    }
}

impl TraceLearner for HtdLambda {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.z.reset();
        self.z_b.reset();
        self.decay = 0.0;
    }

    fn step(&mut self, s: &TraceStep<'_>) {
        let delta = s.td_error(&self.w);
        self.z.scale(self.decay);
        self.z.add(1.0, s.x);
        self.z.scale(s.rho);
        self.z_b.scale(self.decay);
        self.z_b.add(1.0, s.x);
        let zb_v = self.z_b.dot_dense(&self.v);
        let excess = self.z.dot_dense(&self.v) - zb_v;
        self.z.add_to(self.alpha * delta, &mut self.w);
        add_scaled(&mut self.w, self.alpha * excess, s.x);
        add_scaled(&mut self.w, -self.alpha * excess * s.gamma, s.next);
        self.z.add_to(self.beta * delta, &mut self.v);
        add_scaled(&mut self.v, -self.beta * zb_v, s.x);
        add_scaled(&mut self.v, self.beta * zb_v * s.gamma, s.next);
        self.decay = s.gamma * s.lambda;
    }
}

/// Emphatic TD(λ) (S&B §12.11).
///
/// One weight vector and one step size, and still stable off-policy. Off-policy TD
/// fails because states are updated as often as the *behavior* visits them. Emphatic
/// TD weights each update by the emphasis `M`, built from the followon trace `F` that
/// tracks how much the target policy, started from states of interest, would come here:
///
/// ```text
/// Fₜ = ρₜ₋₁ γₜ Fₜ₋₁ + iₜ
/// Mₜ = λₜ iₜ + (1 − λₜ) Fₜ
/// zₜ = ρₜ (γₜ λₜ zₜ₋₁ + Mₜ xₜ),    w += α δ z.
/// ```
///
/// The price is variance: `F` multiplies ratios, so its spread can be huge. With
/// `λ = 1`, `M` is the interest and nothing distinguishes it from off-policy TD(1).
#[derive(Clone, Debug)]
pub struct EmphaticTd {
    w: Vec<f64>,
    z: SparseTrace,
    alpha: f64,
    /// `ρₜ₋₁ Fₜ₋₁`, and `γₜ`, `λₜ` of the current state.
    followon: f64,
    gamma: f64,
    lambda: f64,
}

impl EmphaticTd {
    /// Start from `weights` with step size `alpha`.
    pub fn new(weights: Vec<f64>, alpha: f64) -> Self {
        Self {
            z: SparseTrace::new(weights.len(), 0.0),
            w: weights,
            alpha,
            followon: 0.0,
            gamma: 0.0,
            lambda: 0.0,
        }
    }
}

impl TraceLearner for EmphaticTd {
    fn weights(&self) -> &[f64] {
        &self.w
    }

    fn start_episode(&mut self) {
        self.z.reset();
        // In the first state F = i, so M = i whatever λ is.
        (self.followon, self.gamma, self.lambda) = (0.0, 0.0, 0.0);
    }

    fn step(&mut self, s: &TraceStep<'_>) {
        let delta = s.td_error(&self.w);
        let followon = self.gamma * self.followon + s.interest;
        let emphasis = self.lambda * s.interest + (1.0 - self.lambda) * followon;
        self.z.scale(self.gamma * self.lambda);
        self.z.add(emphasis, s.x);
        self.z.scale(s.rho);
        self.z.add_to(self.alpha * delta, &mut self.w);
        self.followon = s.rho * followon;
        (self.gamma, self.lambda) = (s.gamma, s.lambda);
    }
}

/// Learn state values from one episode of `env`, and return its undiscounted return.
///
/// `policy` maps an observation to the action to take and its importance ratio
/// `ρ = π(a | s) / b(a | s)`, which is 1 when evaluating the policy that acts.
/// `gamma` and `lambda` are functions of the *next* observation (S&B §12.8); pass
/// `|_| 0.9` for a constant.
pub fn predict_episode<E, F, L, R>(
    env: &mut E,
    map: &F,
    learner: &mut L,
    mut policy: impl FnMut(&[f64], &mut R) -> (usize, f64),
    gamma: impl Fn(&[f64]) -> f64,
    lambda: impl Fn(&[f64]) -> f64,
    rng: &mut R,
) -> f64
where
    E: Environment<Action = usize>,
    F: FeatureMap + ?Sized,
    L: TraceLearner + ?Sized,
    R: Rng + ?Sized,
{
    let mut obs = env.reset(rng);
    let mut x = map.features(&obs);
    let mut next = FeatureVec::new();
    let mut total = 0.0;
    learner.start_episode();
    loop {
        let (action, rho) = policy(&obs, rng);
        let step = env.step(action);
        total += step.reward;
        let done = step.done();
        obs = step.observation;
        if step.terminated {
            next.clear();
        } else {
            map.write(&obs, &mut next);
        }
        let (g, l) = (gamma(&obs), lambda(&obs));
        learner.step(&TraceStep::new(&x, step.reward, &next, g, l).with_rho(rho));
        if done {
            learner.end_episode();
            return total;
        }
        std::mem::swap(&mut x, &mut next);
    }
}

/// Settings of the control loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControlConfig {
    /// Number of episodes.
    pub episodes: usize,
    /// Discount.
    pub gamma: f64,
    /// Trace decay.
    pub lambda: f64,
    /// Exploration rate of the ε-greedy behavior.
    pub epsilon: f64,
}

/// What happened in each training episode. The weights stay in the learner.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EpisodeLog {
    /// Undiscounted return per episode.
    pub returns: Vec<f64>,
    /// Number of steps per episode.
    pub lengths: Vec<usize>,
}

/// `q̂(s, ·)` from the features of `s`, each action having its own block of weights.
fn action_values(w: &[f64], x: &[(usize, f64)], block: usize) -> Vec<f64> {
    w.chunks_exact(block).map(|w_a| dot(w_a, x)).collect()
}

/// `x(s, a)` from the features of `s`.
fn in_block(x: &[(usize, f64)], action: usize, block: usize) -> FeatureVec {
    x.iter().map(|&(i, xi)| (action * block + i, xi)).collect()
}

fn choose<R: Rng + ?Sized>(values: &[f64], epsilon: f64, rng: &mut R) -> usize {
    if rng.random_bool(epsilon) {
        rng.random_range(0..values.len())
    } else {
        argmax_random_tie(values, rng)
    }
}

/// The average `Σₐ probs[a] x(s, a)` of the state–action features of `state`.
/// Its dot product with `w` is the expected action value under `probs`.
pub fn expected_features<F: FeatureMap>(
    q: &PerAction<F>,
    state: &[f64],
    probs: &[f64],
) -> FeatureVec {
    mix_blocks(&q.states.features(state), probs, q.states.dim())
}

fn mix_blocks(x: &[(usize, f64)], probs: &[f64], block: usize) -> FeatureVec {
    probs
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p > 0.0)
        .flat_map(|(a, &p)| x.iter().map(move |&(i, xi)| (a * block + i, p * xi)))
        .collect()
}

/// SARSA(λ) with linear action values and an ε-greedy policy (S&B §12.7).
///
/// `learner` holds the weights of `q` (`q.dim()` of them) and the kind of trace:
/// [`TdLambda`] for the classic algorithm, [`TrueOnlineTd`] for true online SARSA(λ).
///
/// # Panics
///
/// If the learner's weights do not have length `q.dim()`.
pub fn sarsa_lambda_linear<E, F, L, R>(
    env: &mut E,
    q: &PerAction<F>,
    learner: &mut L,
    cfg: &ControlConfig,
    rng: &mut R,
) -> EpisodeLog
where
    E: DiscreteActions,
    F: FeatureMap,
    L: TraceLearner + ?Sized,
    R: Rng + ?Sized,
{
    assert_eq!(learner.weights().len(), q.dim(), "one weight per feature");
    let block = q.states.dim();
    let mut log = EpisodeLog::default();
    let mut features = FeatureVec::new();
    for _ in 0..cfg.episodes {
        q.states.write(&env.reset(rng), &mut features);
        let values = action_values(learner.weights(), &features, block);
        let mut a = choose(&values, cfg.epsilon, rng);
        let mut x = in_block(&features, a, block);
        let (mut total, mut length) = (0.0, 0);
        learner.start_episode();
        loop {
            let step = env.step(a);
            total += step.reward;
            length += 1;
            q.states.write(&step.observation, &mut features);
            let values = action_values(learner.weights(), &features, block);
            a = choose(&values, cfg.epsilon, rng);
            let next = if step.terminated {
                FeatureVec::new()
            } else {
                in_block(&features, a, block)
            };
            learner.step(&TraceStep::new(
                &x,
                step.reward,
                &next,
                cfg.gamma,
                cfg.lambda,
            ));
            if step.done() {
                break;
            }
            x = next;
        }
        learner.end_episode();
        log.returns.push(total);
        log.lengths.push(length);
    }
    log
}

/// Target policy and trace coefficient of [`expected_lambda_control`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpectedTrace {
    /// Watkins's Q(λ): greedy target. The trace is cut after an exploratory action,
    /// so with a lot of exploration it rarely reaches far.
    Watkins,
    /// Tree-Backup(λ): the coefficient is the target probability of the action
    /// taken. It never needs the behavior's probabilities.
    TreeBackup {
        /// The target policy is ε-greedy with this ε (0 is greedy).
        target_epsilon: f64,
    },
    /// Expected SARSA(λ) with the full importance ratio `π / b`.
    ImportanceSampling {
        /// The target policy is ε-greedy with this ε (0 is greedy).
        target_epsilon: f64,
    },
}

impl ExpectedTrace {
    /// Target probabilities `π(· | s)`, and the trace coefficient of every action.
    fn target(self, values: &[f64], behavior_epsilon: f64) -> (Vec<f64>, Vec<f64>) {
        match self {
            Self::Watkins => {
                let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let cut = values.iter().map(|&v| f64::from(u8::from(v >= best)));
                // One of the tied actions is enough: they all have the largest value.
                let first = values.iter().position(|&v| v >= best);
                let pi = (0..values.len()).map(|a| f64::from(u8::from(first == Some(a))));
                (pi.collect(), cut.collect())
            }
            Self::TreeBackup { target_epsilon } => {
                let pi = epsilon_greedy_probs(values, target_epsilon);
                (pi.clone(), pi)
            }
            Self::ImportanceSampling { target_epsilon } => {
                let pi = epsilon_greedy_probs(values, target_epsilon);
                let b = epsilon_greedy_probs(values, behavior_epsilon);
                // An action with b = 0 is never taken, so its ratio is never used.
                let ratio = |(p, b): (&f64, &f64)| if *b > 0.0 { p / b } else { 0.0 };
                let rho = pi.iter().zip(&b).map(ratio).collect();
                (pi, rho)
            }
        }
    }
}

/// Off-policy control with traces and expected backups (S&B §12.10): behave
/// ε-greedily with `cfg.epsilon`, learn about the target policy of `method`.
///
/// `learner` is an [`ActionTdLambda`], or a [`GqLambda`] for the stable version.
///
/// # Panics
///
/// If the learner's weights do not have length `q.dim()`.
pub fn expected_lambda_control<E, F, L, R>(
    env: &mut E,
    q: &PerAction<F>,
    learner: &mut L,
    method: ExpectedTrace,
    cfg: &ControlConfig,
    rng: &mut R,
) -> EpisodeLog
where
    E: DiscreteActions,
    F: FeatureMap,
    L: TraceLearner + ?Sized,
    R: Rng + ?Sized,
{
    assert_eq!(learner.weights().len(), q.dim(), "one weight per feature");
    let block = q.states.dim();
    let mut log = EpisodeLog::default();
    let mut features = FeatureVec::new();
    for _ in 0..cfg.episodes {
        q.states.write(&env.reset(rng), &mut features);
        let values = action_values(learner.weights(), &features, block);
        let mut a = choose(&values, cfg.epsilon, rng);
        let mut coefficient = method.target(&values, cfg.epsilon).1[a];
        let mut x = in_block(&features, a, block);
        let (mut total, mut length) = (0.0, 0);
        learner.start_episode();
        loop {
            let step = env.step(a);
            total += step.reward;
            length += 1;
            q.states.write(&step.observation, &mut features);
            let values = action_values(learner.weights(), &features, block);
            a = choose(&values, cfg.epsilon, rng);
            let (pi, coefficients) = method.target(&values, cfg.epsilon);
            let mean = if step.terminated {
                FeatureVec::new()
            } else {
                mix_blocks(&features, &pi, block)
            };
            learner.step(
                &TraceStep::new(&x, step.reward, &mean, cfg.gamma, cfg.lambda)
                    .with_rho(coefficient),
            );
            if step.done() {
                break;
            }
            coefficient = coefficients[a];
            x = in_block(&features, a, block);
        }
        learner.end_episode();
        log.returns.push(total);
        log.lengths.push(length);
    }
    log
}

/// Policy evaluation with linear features on a known finite MDP, solved exactly.
///
/// With `P` and `r` those of the target policy, `Γ = diag γ(s)`, `Λ = diag λ(s)` and `D` a
/// diagonal weighting of the states, TD methods with traces settle where `A w = b`,
///
/// ```text
/// A = Xᵀ D (I − PΓΛ)⁻¹ (I − PΓ) X,    b = Xᵀ D (I − PΓΛ)⁻¹ r.
/// ```
///
/// TD(λ), GTD(λ) and HTD(λ) share the weighting by the *behavior's* state distribution, and
/// so the same solution. Emphatic TD(λ) has its own ([`emphasis`](Self::emphasis)).
/// TD(λ) converges to it only if all eigenvalues of `A` have a positive real part.
#[derive(Clone, Debug)]
pub struct LinearPrediction {
    /// Transition matrix of the target policy; the row of a terminal state is zero.
    pub p: Mat,
    /// Expected reward per state under the target policy.
    pub r: Vec<f64>,
    /// Features, one row per state.
    pub x: Mat,
    /// Discount per state.
    pub gamma: Vec<f64>,
    /// Trace decay per state.
    pub lambda: Vec<f64>,
}

impl LinearPrediction {
    /// Evaluate `policy` on `mdp`, with the features of state `s` in `features[s]`.
    ///
    /// # Panics
    ///
    /// If the number of states disagrees between the arguments.
    pub fn new(
        mdp: &FiniteMdp,
        policy: &TabularPolicy,
        features: &[FeatureVec],
        dim: usize,
        gamma: Vec<f64>,
        lambda: Vec<f64>,
    ) -> Self {
        let n = mdp.num_states();
        assert!(
            [
                policy.num_states(),
                features.len(),
                gamma.len(),
                lambda.len()
            ] == [n; 4],
            "every argument needs one entry per state"
        );
        let (p, r) = policy_chain(mdp, policy);
        let mut x = Mat::zeros(n, dim);
        for (s, row) in features.iter().enumerate() {
            if !mdp.is_terminal(s) {
                for &(i, xi) in row {
                    x[(s, i)] = xi;
                }
            }
        }
        Self {
            p,
            r,
            x,
            gamma,
            lambda,
        }
    }

    /// `I − P diag(c)`.
    fn i_minus_p(&self, c: impl Fn(usize) -> f64) -> Mat {
        let n = self.r.len();
        Mat::from_fn(n, n, |i, j| {
            f64::from(u8::from(i == j)) - self.p[(i, j)] * c(j)
        })
    }

    /// `(I − PΓΛ)⁻¹ m`: sums `m` along the target policy's trajectories with
    /// weights `Π γλ`.
    fn sum_along_traces(&self, m: &Mat) -> Mat {
        linalg::solve(
            self.i_minus_p(|j| self.gamma[j] * self.lambda[j]).as_ref(),
            m.as_ref(),
        )
    }

    /// True values `v = (I − PΓ)⁻¹ r` of the target policy.
    pub fn true_values(&self) -> Vec<f64> {
        let v = linalg::solve(
            self.i_minus_p(|j| self.gamma[j]).as_ref(),
            column(&self.r).as_ref(),
        );
        to_vec(&v)
    }

    /// `A` and `b` for states weighted by `weighting`.
    pub fn system(&self, weighting: &[f64]) -> (Mat, Vec<f64>) {
        let xd = Mat::from_fn(self.x.ncols(), self.x.nrows(), |i, s| {
            self.x[(s, i)] * weighting[s]
        });
        let bellman = self.i_minus_p(|j| self.gamma[j]) * &self.x;
        let a = &xd * self.sum_along_traces(&bellman);
        let b = &xd * self.sum_along_traces(&column(&self.r));
        (a, to_vec(&b))
    }

    /// The weights at which the expected update is zero, `A⁻¹ b`.
    pub fn fixed_point(&self, weighting: &[f64]) -> Vec<f64> {
        let (a, b) = self.system(weighting);
        to_vec(&linalg::solve(a.as_ref(), column(&b).as_ref()))
    }

    /// The weighting that emphatic TD(λ) puts on the states when the behavior visits
    /// them with frequencies `visits`: the solution of `m (I − PΓΛ)⁻¹ (I − PΓ) = visits · i`.
    /// With `λ = 1` it is `visits · i` itself.
    pub fn emphasis(&self, visits: &[f64], interest: &[f64]) -> Vec<f64> {
        let k = self.sum_along_traces(&self.i_minus_p(|j| self.gamma[j]));
        let d: Vec<f64> = visits.iter().zip(interest).map(|(d, i)| d * i).collect();
        to_vec(&linalg::solve(k.transpose(), column(&d).as_ref()))
    }

    /// `X w`, the approximate value of every state.
    pub fn values(&self, w: &[f64]) -> Vec<f64> {
        to_vec(&(&self.x * column(w)))
    }

    /// Root of the value error `Σ weighting(s) [v(s) − w · x(s)]²`.
    pub fn value_error(&self, weighting: &[f64], w: &[f64]) -> f64 {
        self.true_values()
            .iter()
            .zip(self.values(w))
            .zip(weighting)
            .map(|((v, u), d)| d * (v - u).powi(2))
            .sum::<f64>()
            .sqrt()
    }
}

fn column(v: &[f64]) -> Mat {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn to_vec(m: &Mat) -> Vec<f64> {
    (0..m.nrows()).map(|i| m[(i, 0)]).collect()
}

/// Transition matrix and expected rewards of following `policy` in `mdp`.
fn policy_chain(mdp: &FiniteMdp, policy: &TabularPolicy) -> (Mat, Vec<f64>) {
    let n = mdp.num_states();
    let mut p = Mat::zeros(n, n);
    let mut r = vec![0.0; n];
    for s in (0..n).filter(|&s| !mdp.is_terminal(s)) {
        for (a, pi) in policy.row(s).iter().enumerate() {
            for o in mdp.outcomes(s, a) {
                p[(s, o.next)] += pi * o.prob;
                r[s] += pi * o.prob * o.reward;
            }
        }
    }
    (p, r)
}

/// The long-run fraction of time that `policy` spends in each state of a continuing
/// `mdp` (no terminal states, and every state reachable from every other).
pub fn stationary_distribution(mdp: &FiniteMdp, policy: &TabularPolicy) -> Vec<f64> {
    let (p, _) = policy_chain(mdp, policy);
    let n = mdp.num_states();
    // d (I − P) = 0 has one redundant equation; Σ d = 1 takes its place.
    let a = Mat::from_fn(n, n, |i, j| {
        if i == n - 1 {
            1.0
        } else {
            f64::from(u8::from(i == j)) - p[(j, i)]
        }
    });
    let b = Mat::from_fn(n, 1, |i, _| f64::from(u8::from(i == n - 1)));
    to_vec(&linalg::solve(a.as_ref(), b.as_ref()))
}

/// Learn the values of `target` from `steps` transitions of `behavior` on a continuing
/// `mdp`, starting in `state`; returns the state reached.
///
/// `problem` supplies `γ(s)` and `λ(s)`, and `features[s]` the features. The trace is
/// *not* reset, so a long run can be split into several calls: call
/// [`TraceLearner::start_episode`] once before the first.
///
/// # Panics
///
/// If the run enters a terminal state.
#[expect(
    clippy::too_many_arguments,
    reason = "two policies, a model, its features and a learner"
)]
pub fn predict_continuing<L, R>(
    mdp: &FiniteMdp,
    problem: &LinearPrediction,
    features: &[FeatureVec],
    (behavior, target): (&TabularPolicy, &TabularPolicy),
    learner: &mut L,
    steps: usize,
    mut state: usize,
    rng: &mut R,
) -> usize
where
    L: TraceLearner + ?Sized,
    R: Rng + ?Sized,
{
    let mut probs = Vec::new();
    for _ in 0..steps {
        assert!(!mdp.is_terminal(state), "the MDP must be continuing");
        let a = behavior.sample(state, rng);
        let outcomes = mdp.outcomes(state, a);
        probs.clear();
        probs.extend(outcomes.iter().map(|o| o.prob));
        let o = outcomes[crate::policy_gradient::sample_index(&probs, rng)];
        let (gamma, lambda) = (problem.gamma[o.next], problem.lambda[o.next]);
        learner.step(
            &TraceStep::new(&features[state], o.reward, &features[o.next], gamma, lambda)
                .with_rho(target.prob(state, a) / behavior.prob(state, a)),
        );
        state = o.next;
    }
    state
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;
    use crate::env::{DiscreteStates, Step};
    use crate::features::{OneHot, TileCoding};
    use crate::gridworld::GridWorld;
    use crate::mdp::Outcome;
    use crate::mountain_car::MountainCar;
    use crate::random_walk::RandomWalk;
    use crate::tabular::{QTable, TabularConfig, Training, q_learning, sarsa_lambda};
    use crate::td::{Trace, n_step_td, td_lambda};

    fn largest_gap(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    fn assert_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
        let gap = largest_gap(a, b);
        assert!(gap <= tol, "{what}: gap {gap:e}\n{a:?}\n{b:?}");
    }

    /// An owned step, for recorded or made-up episodes.
    #[derive(Clone)]
    struct Owned {
        x: FeatureVec,
        reward: f64,
        next: FeatureVec,
        gamma: f64,
        lambda: f64,
        rho: f64,
    }

    impl Owned {
        fn step(&self) -> TraceStep<'_> {
            TraceStep::new(&self.x, self.reward, &self.next, self.gamma, self.lambda)
                .with_rho(self.rho)
        }
    }

    /// An episode of `len` steps through random dense feature vectors. The last
    /// state is terminal (no features) or a cut-off one.
    fn random_episode(
        len: usize,
        dim: usize,
        terminal: bool,
        mut discount: impl FnMut(&mut StdRng) -> (f64, f64),
        mut rho: impl FnMut(&mut StdRng) -> f64,
        rng: &mut StdRng,
    ) -> Vec<Owned> {
        let mut xs: Vec<FeatureVec> = (0..=len)
            .map(|_| (0..dim).map(|i| (i, rng.random_range(-1.0..1.0))).collect())
            .collect();
        if terminal {
            xs[len].clear();
        }
        xs.windows(2)
            .map(|w| {
                let (gamma, lambda) = discount(rng);
                Owned {
                    x: w[0].clone(),
                    reward: rng.random_range(-1.0..1.0),
                    next: w[1].clone(),
                    gamma,
                    lambda,
                    rho: rho(rng),
                }
            })
            .collect()
    }

    /// Feed the same episodes to both learners and compare weights after every step.
    fn assert_same_weights(
        a: &mut impl TraceLearner,
        b: &mut impl TraceLearner,
        episodes: &[Vec<Owned>],
        tol: f64,
        what: &str,
    ) {
        for episode in episodes {
            a.start_episode();
            b.start_episode();
            for s in episode {
                a.step(&s.step());
                b.step(&s.step());
                assert_close(a.weights(), b.weights(), tol, what);
            }
            a.end_episode();
            b.end_episode();
            assert_close(a.weights(), b.weights(), tol, what);
        }
    }

    fn weights(dim: usize) -> Vec<f64> {
        (0..dim).map(|i| 0.3 - 0.2 * i as f64).collect()
    }

    #[test]
    fn traces_add_up_to_the_forward_view() {
        // While the weights stand still, the updates of an episode sum to
        // Σ (Gₜ − w · xₜ) xₜ with the λ-return of §12.8 and §12.9. A tiny step size
        // makes them stand still. γ, λ and the ratio differ at every step, so a
        // coefficient from the wrong step shows.
        const DIM: usize = 4;
        let alpha = 1e-7;
        let mut rng = StdRng::seed_from_u64(21);
        let mut episode = random_episode(
            12,
            DIM,
            false,
            |rng| (rng.random_range(0.5..1.0), rng.random_range(0.2..1.0)),
            |rng| rng.random_range(0.0..2.0),
            &mut rng,
        );
        // Expected next features need not be those of the next step.
        for s in &mut episode {
            s.next = (0..DIM).map(|i| (i, rng.random_range(-1.0..1.0))).collect();
        }
        let w = weights(DIM);

        // `state_values`: the ratio also weights the step's own error.
        let forward_view = |state_values: bool| {
            let mut sum = vec![0.0; DIM];
            // The error Gₜ₊₁ − w · xₜ₊₁, times the ratio of step t + 1 for action values.
            let mut later = 0.0;
            for s in episode.iter().rev() {
                let target = s.reward + s.gamma * (dot(&w, &s.next) + s.lambda * later);
                let error = target - dot(&w, &s.x);
                later = s.rho * error;
                add_scaled(&mut sum, if state_values { later } else { error }, &s.x);
            }
            sum
        };
        let check = |learner: &mut dyn TraceLearner, state_values: bool, what: &str| {
            learner.start_episode();
            for s in &episode {
                learner.step(&s.step());
            }
            let change: Vec<f64> = learner
                .weights()
                .iter()
                .zip(&w)
                .map(|(new, old)| (new - old) / alpha)
                .collect();
            assert_close(&change, &forward_view(state_values), 1e-4, what);
        };
        let kind = LinearTrace::Accumulating;
        check(&mut TdLambda::new(w.clone(), alpha, kind), true, "TD");
        check(&mut GtdLambda::new(w.clone(), alpha, 0.0), true, "GTD");
        check(&mut HtdLambda::new(w.clone(), alpha, 0.0), true, "HTD");
        check(
            &mut ActionTdLambda::new(w.clone(), alpha),
            false,
            "action TD",
        );
        check(&mut GqLambda::new(w.clone(), alpha, 0.0), false, "GQ");
    }

    #[test]
    fn gradient_corrections_match_a_worked_example() {
        // Three off-policy steps with a nonzero second weight vector, worked out
        // separately with NumPy from the equations in the doc comments.
        let pair = |a: f64, b: f64| vec![(0, a), (1, b)];
        let step = |x, reward, next, gamma, lambda, rho| Owned {
            x,
            reward,
            next,
            gamma,
            lambda,
            rho,
        };
        let steps = [
            step(pair(1.0, 0.5), 1.0, pair(0.5, -1.0), 0.9, 0.6, 0.5),
            step(pair(-0.5, 1.0), -0.5, pair(1.0, 1.0), 0.8, 0.3, 1.5),
            step(pair(0.2, -1.0), 2.0, pair(0.0, 0.4), 0.7, 0.5, 0.8),
        ];
        let check = |learner: &mut dyn TraceLearner, want: [f64; 2], what: &str| {
            learner.start_episode();
            for s in &steps {
                learner.step(&s.step());
            }
            assert_close(learner.weights(), &want, 1e-10, what);
        };
        let w = vec![0.3, -0.2];
        let want = [0.368_676_558_960, -0.256_237_640_471];
        check(&mut GtdLambda::new(w.clone(), 0.1, 0.2), want, "GTD");
        let want = [0.445_743_184_539, -0.273_798_367_923];
        check(&mut GqLambda::new(w.clone(), 0.1, 0.2), want, "GQ");
        let want = [0.374_231_925_920, -0.253_306_742_232];
        check(&mut HtdLambda::new(w, 0.1, 0.2), want, "HTD");
    }

    #[test]
    fn a_listed_zero_does_not_clear_a_replacing_trace() {
        let mut td = TdLambda::new(vec![0.0; 2], 0.1, LinearTrace::Replacing);
        td.start_episode();
        let (first, second) = ([(0, 1.0), (1, 1.0)], [(0, 0.0), (1, 1.0)]);
        td.step(&TraceStep::new(&first, 0.0, &second, 1.0, 0.5));
        td.step(&TraceStep::new(&second, 0.0, &[], 1.0, 0.5));
        assert!((td.trace().get(0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn true_online_td_is_the_online_lambda_return_algorithm() {
        let mut rng = StdRng::seed_from_u64(0);
        for lambda in [0.0, 0.5, 0.9, 1.0] {
            for gamma in [0.8, 1.0] {
                for alpha in [0.01, 0.1, 0.4] {
                    let episodes: Vec<_> = [true, false, true]
                        .iter()
                        .map(|&end| {
                            random_episode(25, 4, end, |_| (gamma, lambda), |_| 1.0, &mut rng)
                        })
                        .collect();
                    assert_same_weights(
                        &mut TrueOnlineTd::new(weights(4), alpha),
                        &mut OnlineLambdaReturn::new(weights(4), alpha),
                        &episodes,
                        1e-11,
                        &format!("λ = {lambda}, γ = {gamma}, α = {alpha}"),
                    );
                }
            }
        }
    }

    #[test]
    fn true_online_td_is_exact_with_varying_lambda_and_gamma() {
        let mut rng = StdRng::seed_from_u64(1);
        let vary = |rng: &mut StdRng| (rng.random_range(0.0..1.0), rng.random_range(0.0..1.0));
        let episodes: Vec<_> = (0..5)
            .map(|_| random_episode(30, 4, true, vary, |_| 1.0, &mut rng))
            .collect();
        assert_same_weights(
            &mut TrueOnlineTd::new(weights(4), 0.3),
            &mut OnlineLambdaReturn::new(weights(4), 0.3),
            &episodes,
            1e-11,
            "varying",
        );
    }

    #[test]
    fn ordinary_td_lambda_is_not_the_online_lambda_return_algorithm() {
        // Guards the test above against comparing something trivial.
        let mut rng = StdRng::seed_from_u64(0);
        let episode = random_episode(25, 4, true, |_| (1.0, 0.9), |_| 1.0, &mut rng);
        for kind in [LinearTrace::Accumulating, LinearTrace::Dutch] {
            let mut td = TdLambda::new(weights(4), 0.1, kind);
            let mut truth = OnlineLambdaReturn::new(weights(4), 0.1);
            for s in &episode {
                td.step(&s.step());
                truth.step(&s.step());
            }
            assert!(largest_gap(td.weights(), truth.weights()) > 1e-3);
        }
    }

    #[test]
    fn truncated_returns_match_a_direct_sum_over_n_step_returns() {
        // The definition: (1 − λ) Σ λⁿ⁻¹ G_{t:t+n} + λ^{h−t−1} G_{t:h}.
        let mut rng = StdRng::seed_from_u64(2);
        let (gamma, lambda) = (0.9_f64, 0.7_f64);
        let power = |base: f64, n: usize| base.powf(n as f64);
        let w = weights(3);
        let episode = random_episode(8, 3, false, |_| (gamma, lambda), |_| 1.0, &mut rng);
        let mut steps: Vec<Stored> = Vec::new();
        for s in &episode {
            let stored = Stored::new(&s.step(), &w, steps.last());
            steps.push(stored);
        }
        let h = steps.len();
        let g = truncated_returns(&steps);
        for t in 0..h {
            let n_step = |n: usize| {
                let rewards: f64 = (0..n).map(|k| power(gamma, k) * steps[t + k].reward).sum();
                rewards + power(gamma, n) * dot(&w, &episode[t + n - 1].next)
            };
            let longest = h - t;
            let direct: f64 = (1..longest)
                .map(|n| (1.0 - lambda) * power(lambda, n - 1) * n_step(n))
                .sum::<f64>()
                + power(lambda, longest - 1) * n_step(longest);
            assert!((g[t] - direct).abs() < 1e-12, "t = {t}");
        }
    }

    #[test]
    fn off_policy_traces_sum_to_the_lambda_return_with_control_variates() {
        // With the weights held fixed, Σ (G^λₜ − v̂ₜ) xₜ (forward) equals Σ δₜ zₜ
        // (backward) exactly. The learner cannot hold its weights fixed, but with a tiny α
        // its total update divided by α is the sum up to O(α).
        let mut rng = StdRng::seed_from_u64(3);
        let vary = |rng: &mut StdRng| (rng.random_range(0.5..1.0), rng.random_range(0.0..1.0));
        let rho = |rng: &mut StdRng| rng.random_range(0.0..2.0);
        let episode = random_episode(15, 4, true, vary, rho, &mut rng);
        let (w, alpha) = (weights(4), 1e-7);
        let mut steps: Vec<Stored> = Vec::new();
        for s in &episode {
            let stored = Stored::new(&s.step(), &w, steps.last());
            steps.push(stored);
        }
        let mut forward = vec![0.0; 4];
        for (s, g) in steps.iter().zip(truncated_returns(&steps)) {
            add_scaled(&mut forward, g - dot(&w, &s.x), &s.x);
        }
        let mut td = TdLambda::new(w.clone(), alpha, LinearTrace::Accumulating);
        td.start_episode();
        for s in &episode {
            td.step(&s.step());
        }
        let backward: Vec<f64> = td
            .weights()
            .iter()
            .zip(&w)
            .map(|(a, b)| (a - b) / alpha)
            .collect();
        assert_close(&backward, &forward, 1e-4, "summed updates");
    }

    #[test]
    fn td_lambda_on_one_hot_features_is_the_tabular_td_lambda() {
        let map = OneHot { n_states: 21 };
        for (kind, tabular) in [
            (LinearTrace::Accumulating, Trace::Accumulating),
            (LinearTrace::Replacing, Trace::Replacing),
        ] {
            for lambda in [0.0, 0.8, 1.0] {
                let mut env = RandomWalk::nineteen();
                let mut v = vec![0.0; 21];
                let mut learner = TdLambda::new(v.clone(), 0.1, kind);
                let (mut r1, mut r2) = (StdRng::seed_from_u64(4), StdRng::seed_from_u64(4));
                for _ in 0..10 {
                    td_lambda(
                        &mut env,
                        &mut v,
                        |_| 0,
                        lambda,
                        0.1,
                        0.95,
                        tabular,
                        true,
                        &mut r1,
                    );
                    predict_episode(
                        &mut env,
                        &map,
                        &mut learner,
                        |_, _| (0, 1.0),
                        |_| 0.95,
                        |_| lambda,
                        &mut r2,
                    );
                }
                assert_close(learner.weights(), &v, 1e-12, "tabular TD(λ)");
            }
        }
    }

    #[test]
    fn td_0_is_shared_by_true_online_and_truncated_td() {
        let map = OneHot { n_states: 21 };
        let mut env = RandomWalk::nineteen();
        let mut v = vec![0.0; 21];
        let mut true_online = TrueOnlineTd::new(v.clone(), 0.2);
        // λ does not matter when the horizon is one step.
        let mut truncated = TruncatedTd::new(v.clone(), 0.2, 1);
        for seed in 0..20 {
            let rng = || StdRng::seed_from_u64(seed);
            let act = |_: &[f64], _: &mut StdRng| (0, 1.0);
            n_step_td(&mut env, &mut v, |_| 0, 1, 0.2, 1.0, &mut rng());
            predict_episode(
                &mut env,
                &map,
                &mut true_online,
                act,
                |_| 1.0,
                |_| 0.0,
                &mut rng(),
            );
            predict_episode(
                &mut env,
                &map,
                &mut truncated,
                act,
                |_| 1.0,
                |_| 0.9,
                &mut rng(),
            );
        }
        assert_close(true_online.weights(), &v, 1e-12, "true online TD(0)");
        assert_close(truncated.weights(), &v, 1e-12, "TTD with n = 1");
    }

    #[test]
    fn truncated_td_with_lambda_1_is_n_step_td() {
        let map = OneHot { n_states: 21 };
        let mut env = RandomWalk::nineteen();
        // The repo's n-step TD values the bootstrap state when the window closes, TTD
        // when the state is reached (the same moment: the n-th step). They agree.
        let mut v = vec![0.0; 21];
        let mut truncated = TruncatedTd::new(v.clone(), 0.2, 4);
        for seed in 0..20 {
            n_step_td(
                &mut env,
                &mut v,
                |_| 0,
                4,
                0.2,
                0.9,
                &mut StdRng::seed_from_u64(seed),
            );
            predict_episode(
                &mut env,
                &map,
                &mut truncated,
                |_, _| (0, 1.0),
                |_| 0.9,
                |_| 1.0,
                &mut StdRng::seed_from_u64(seed),
            );
        }
        assert_close(truncated.weights(), &v, 1e-12, "4-step TD");
    }

    /// A discrete environment whose observation is the state index, for [`OneHot`].
    struct Indexed(GridWorld);

    impl Environment for Indexed {
        type Action = usize;

        fn observation_dim(&self) -> usize {
            1
        }

        fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
            self.0.reset(rng);
            vec![self.0.state() as f64]
        }

        fn step(&mut self, action: usize) -> Step {
            let step = self.0.step(action);
            Step {
                observation: vec![self.0.state() as f64],
                ..step
            }
        }
    }

    impl DiscreteActions for Indexed {
        fn num_actions(&self) -> usize {
            self.0.num_actions()
        }
    }

    const TABULAR: TabularConfig = TabularConfig {
        episodes: 60,
        alpha: 0.4,
        gamma: 0.95,
        epsilon: 0.1,
        q_init: 0.0,
    };

    fn control_config(lambda: f64) -> ControlConfig {
        ControlConfig {
            episodes: TABULAR.episodes,
            gamma: TABULAR.gamma,
            lambda,
            epsilon: TABULAR.epsilon,
        }
    }

    fn maze_features() -> PerAction<OneHot> {
        let env = GridWorld::dyna_maze();
        PerAction::new(
            OneHot {
                n_states: env.num_states(),
            },
            env.num_actions(),
        )
    }

    /// The linear weights, laid out as the table is: `q(s, a)` row by row.
    fn as_table(w: &[f64], q: &PerAction<OneHot>) -> Vec<f64> {
        (0..q.states.n_states)
            .flat_map(|s| q.values(w, &[s as f64]))
            .collect()
    }

    fn table_values(q: &QTable) -> Vec<f64> {
        (0..q.num_states())
            .flat_map(|s| q.row(s).to_vec())
            .collect()
    }

    fn assert_same_training(learner: &impl TraceLearner, log: &EpisodeLog, t: &Training) {
        assert_eq!(log.lengths, t.lengths);
        assert_close(
            &as_table(learner.weights(), &maze_features()),
            &table_values(&t.q),
            1e-12,
            "q",
        );
    }

    #[test]
    fn sarsa_lambda_on_one_hot_features_is_the_tabular_one() {
        let q = maze_features();
        for (kind, tabular) in [
            (LinearTrace::Accumulating, Trace::Accumulating),
            (LinearTrace::Replacing, Trace::Replacing),
        ] {
            let mut rng = StdRng::seed_from_u64(5);
            let want = sarsa_lambda(
                &mut GridWorld::dyna_maze(),
                &TABULAR,
                0.8,
                tabular,
                &mut rng,
            );
            let mut learner = TdLambda::new(vec![0.0; q.dim()], TABULAR.alpha, kind);
            let log = sarsa_lambda_linear(
                &mut Indexed(GridWorld::dyna_maze()),
                &q,
                &mut learner,
                &control_config(0.8),
                &mut StdRng::seed_from_u64(5),
            );
            assert_same_training(&learner, &log, &want);
        }
    }

    #[test]
    fn watkins_with_lambda_0_is_q_learning() {
        let q = maze_features();
        let want = q_learning(
            &mut GridWorld::dyna_maze(),
            &TABULAR,
            &mut StdRng::seed_from_u64(6),
        );
        let mut learner = ActionTdLambda::new(vec![0.0; q.dim()], TABULAR.alpha);
        let log = expected_lambda_control(
            &mut Indexed(GridWorld::dyna_maze()),
            &q,
            &mut learner,
            ExpectedTrace::Watkins,
            &control_config(0.0),
            &mut StdRng::seed_from_u64(6),
        );
        assert_same_training(&learner, &log, &want);
    }

    /// Tabular Expected SARSA, written out for the comparison below.
    fn expected_sarsa(env: &mut GridWorld, cfg: &TabularConfig, rng: &mut StdRng) -> Training {
        let mut q = QTable::new(env.num_states(), env.num_actions(), cfg.q_init);
        let (mut returns, mut lengths) = (Vec::new(), Vec::new());
        for _ in 0..cfg.episodes {
            env.reset(rng);
            let mut a = crate::epsilon_greedy(&q, env.state(), cfg.epsilon, rng);
            let (mut total, mut length) = (0.0, 0);
            loop {
                let s = env.state();
                let step = env.step(a);
                let s2 = env.state();
                a = {
                    let next = crate::epsilon_greedy(&q, s2, cfg.epsilon, rng);
                    let mean: f64 = epsilon_greedy_probs(q.row(s2), cfg.epsilon)
                        .iter()
                        .zip(q.row(s2))
                        .map(|(p, v)| p * v)
                        .sum();
                    let bootstrap = if step.terminated { 0.0 } else { mean };
                    let entry = q.get_mut(s, a);
                    *entry += cfg.alpha * (step.reward + cfg.gamma * bootstrap - *entry);
                    next
                };
                total += step.reward;
                length += 1;
                if step.done() {
                    break;
                }
            }
            returns.push(total);
            lengths.push(length);
        }
        Training {
            q,
            returns,
            lengths,
        }
    }

    #[test]
    fn tree_backup_with_lambda_0_is_expected_sarsa() {
        let q = maze_features();
        let want = expected_sarsa(
            &mut GridWorld::dyna_maze(),
            &TABULAR,
            &mut StdRng::seed_from_u64(7),
        );
        let method = ExpectedTrace::TreeBackup {
            target_epsilon: TABULAR.epsilon,
        };
        let mut learner = ActionTdLambda::new(vec![0.0; q.dim()], TABULAR.alpha);
        let log = expected_lambda_control(
            &mut Indexed(GridWorld::dyna_maze()),
            &q,
            &mut learner,
            method,
            &control_config(0.0),
            &mut StdRng::seed_from_u64(7),
        );
        assert_same_training(&learner, &log, &want);
    }

    #[test]
    fn traces_speed_up_off_policy_control() {
        // Total steps of 60 episodes on the sparse-reward maze, over 10 runs.
        let q = maze_features();
        let steps = |method, lambda| -> usize {
            (0..10)
                .map(|seed| {
                    let mut learner = ActionTdLambda::new(vec![0.0; q.dim()], 0.2);
                    let log = expected_lambda_control(
                        &mut Indexed(GridWorld::dyna_maze()),
                        &q,
                        &mut learner,
                        method,
                        &control_config(lambda),
                        &mut StdRng::seed_from_u64(seed),
                    );
                    log.lengths.iter().sum::<usize>()
                })
                .sum()
        };
        for method in [
            ExpectedTrace::Watkins,
            ExpectedTrace::TreeBackup {
                target_epsilon: 0.0,
            },
            ExpectedTrace::ImportanceSampling {
                target_epsilon: 0.0,
            },
        ] {
            let (one_step, traces) = (steps(method, 0.0), steps(method, 0.9));
            assert!(traces < one_step, "{method:?}: {traces} vs {one_step}");
        }
    }

    #[test]
    fn trace_coefficients_follow_the_target_policy() {
        let values = [1.0, 3.0, 2.0, 0.0];
        let (pi, cut) = ExpectedTrace::Watkins.target(&values, 0.2);
        assert_eq!(
            (pi.as_slice(), cut.as_slice()),
            (&[0.0, 1.0, 0.0, 0.0][..], &[0.0, 1.0, 0.0, 0.0][..])
        );
        let (_, rho) = ExpectedTrace::ImportanceSampling {
            target_epsilon: 0.0,
        }
        .target(&values, 0.2);
        assert_close(&rho, &[0.0, 1.0 / 0.85, 0.0, 0.0], 1e-12, "ρ");
        let on_policy = ExpectedTrace::ImportanceSampling {
            target_epsilon: 0.2,
        };
        assert_close(&on_policy.target(&values, 0.2).1, &[1.0; 4], 1e-12, "ρ = 1");
    }

    #[test]
    fn replacing_clear_zeroes_the_other_actions_only() {
        // Two actions with three features each: feature 1 is seen under both.
        let kind = LinearTrace::ReplacingClear { block: 3 };
        let mut td = TdLambda::new(vec![0.0; 6], 0.1, kind);
        td.start_episode();
        let (first, second) = ([(0, 1.0), (1, 1.0)], [(4, 1.0), (5, 1.0)]);
        td.step(&TraceStep::new(&first, 1.0, &second, 1.0, 0.5));
        td.step(&TraceStep::new(&second, 1.0, &[], 1.0, 0.5));
        let z: Vec<f64> = (0..6).map(|i| td.trace().get(i)).collect();
        // Feature 0 decays; feature 1 is cleared for action 0 and set for action 1.
        assert_close(&z, &[0.5, 0.0, 0.0, 0.0, 1.0, 1.0], 1e-15, "trace");
        // Entries that are cleared and set again must not be stored twice. Feature 1 of
        // action 1, cleared just now, keeps its slot until the next decay.
        td.step(&TraceStep::new(&first, 1.0, &[], 1.0, 0.5));
        assert_eq!(td.trace().active(), 4);
    }

    #[test]
    fn a_trace_cutoff_changes_little_and_stores_less() {
        let map = TileCoding::new(&MountainCar::bounds(), &[8, 8], 8);
        let q = PerAction::new(map, 3);
        let cfg = ControlConfig {
            episodes: 3,
            gamma: 1.0,
            lambda: 0.8,
            epsilon: 0.0,
        };
        let run = |cutoff| {
            let mut learner =
                TdLambda::new(vec![0.0; q.dim()], 0.05, LinearTrace::Replacing).with_cutoff(cutoff);
            let mut env = MountainCar::new(300);
            let mut rng = StdRng::seed_from_u64(8);
            sarsa_lambda_linear(&mut env, &q, &mut learner, &cfg, &mut rng);
            learner
        };
        let (exact, cut) = (run(0.0), run(1e-9));
        assert_close(exact.weights(), cut.weights(), 1e-6, "cutoff");
        assert!(cut.trace().active() < exact.trace().active());
    }

    #[test]
    fn a_time_limit_bootstraps_and_a_terminal_state_does_not() {
        // One step with reward 1, then either the end of the world or of the clock.
        let mut td = TrueOnlineTd::new(vec![0.0, 10.0], 0.5);
        td.start_episode();
        td.step(&TraceStep::new(&[(0, 1.0)], 1.0, &[], 0.9, 0.9));
        assert_close(td.weights(), &[0.5, 10.0], 1e-12, "terminated");
        let mut td = TrueOnlineTd::new(vec![0.0, 10.0], 0.5);
        td.start_episode();
        td.step(&TraceStep::new(&[(0, 1.0)], 1.0, &[(1, 1.0)], 0.9, 0.9));
        assert_close(td.weights(), &[5.0, 10.0], 1e-12, "truncated");
    }

    #[test]
    fn state_dependent_discount_acts_as_a_soft_termination() {
        // γ(s) = 0 at the right half of the walk hides everything beyond it: from the
        // left, the walk is worth −1 · P(exit left before state 10), linear in s.
        let map = OneHot { n_states: 21 };
        let mut env = RandomWalk::nineteen();
        let mut learner = TrueOnlineTd::new(vec![0.0; 21], 0.01);
        let mut rng = StdRng::seed_from_u64(9);
        for _ in 0..4000 {
            predict_episode(
                &mut env,
                &map,
                &mut learner,
                |_, _| (0, 1.0),
                |s| if s[0] < 10.0 { 1.0 } else { 0.0 },
                |s| if s[0] < 5.0 { 0.9 } else { 0.5 },
                &mut rng,
            );
        }
        let want: Vec<f64> = (0..10).map(|s| -1.0 + f64::from(s + 1) / 11.0).collect();
        assert_close(&learner.weights()[..10], &want, 0.08, "soft termination");
    }

    #[test]
    fn on_policy_the_gradient_methods_reduce_to_td_lambda() {
        let mut rng = StdRng::seed_from_u64(10);
        let episodes: Vec<_> = (0..4)
            .map(|_| random_episode(20, 4, true, |_| (0.9, 0.6), |_| 1.0, &mut rng))
            .collect();
        let td = || TdLambda::new(weights(4), 0.05, LinearTrace::Accumulating);
        // HTD(λ) is TD(λ) whatever β is.
        let mut htd = HtdLambda::new(weights(4), 0.05, 0.3);
        assert_same_weights(&mut htd, &mut td(), &episodes, 1e-12, "HTD");
        // GTD(λ) is not, but at λ = 1 its correction vanishes, on- and off-policy.
        let mut gtd = GtdLambda::new(weights(4), 0.05, 0.3);
        let mut plain = td();
        for s in &episodes[0] {
            gtd.step(&s.step());
            plain.step(&s.step());
        }
        assert!(largest_gap(gtd.weights(), plain.weights()) > 1e-4);
        let rho = |rng: &mut StdRng| rng.random_range(0.0..2.0);
        let mc = [random_episode(20, 4, true, |_| (0.9, 1.0), rho, &mut rng)];
        let mut gtd = GtdLambda::new(weights(4), 0.05, 0.3);
        assert_same_weights(&mut gtd, &mut td(), &mc, 1e-12, "GTD(1)");
        // So does the emphasis of emphatic TD(1).
        let mut etd = EmphaticTd::new(weights(4), 0.05);
        assert_same_weights(&mut etd, &mut td(), &mc, 1e-12, "ETD(1)");
    }

    #[test]
    fn without_its_second_step_size_gradient_td_is_off_policy_td() {
        let mut rng = StdRng::seed_from_u64(11);
        let rho = |rng: &mut StdRng| rng.random_range(0.0..2.0);
        let episodes = [random_episode(20, 4, true, |_| (0.9, 0.6), rho, &mut rng)];
        assert_same_weights(
            &mut GtdLambda::new(weights(4), 0.05, 0.0),
            &mut TdLambda::new(weights(4), 0.05, LinearTrace::Accumulating),
            &episodes,
            1e-12,
            "GTD(λ), β = 0",
        );
        assert_same_weights(
            &mut GqLambda::new(weights(4), 0.05, 0.0),
            &mut ActionTdLambda::new(weights(4), 0.05),
            &episodes,
            1e-12,
            "GQ(λ), β = 0",
        );
    }

    #[test]
    #[should_panic(expected = "on-policy")]
    fn true_online_td_refuses_importance_ratios() {
        TrueOnlineTd::new(vec![0.0], 0.1)
            .step(&TraceStep::new(&[(0, 1.0)], 0.0, &[], 1.0, 0.9).with_rho(2.0));
    }

    /// A ring of four states: action 0 steps back, action 1 forward, each failing
    /// (staying) with probability 0.2. The reward depends on the state left. Two features.
    fn ring() -> (FiniteMdp, Vec<FeatureVec>) {
        let mut mdp = FiniteMdp::new(4, 2);
        for s in 0..4 {
            let reward = [1.0, 0.0, -1.0, 0.5][s];
            for (a, to) in [(0, (s + 3) % 4), (1, (s + 1) % 4)] {
                let go = |prob, next| Outcome { prob, next, reward };
                mdp.set(s, a, vec![go(0.8, to), go(0.2, s)]);
            }
        }
        let features = [[1.0, 0.0], [1.0, 0.5], [0.5, 1.0], [0.0, 1.0]]
            .iter()
            .map(|row| row.iter().copied().enumerate().collect())
            .collect();
        (mdp, features)
    }

    /// Always a mild preference, `forward` for action 1.
    fn leaning(forward: [f64; 4]) -> TabularPolicy {
        let mut policy = TabularPolicy::uniform(4, 2);
        for (s, p) in forward.into_iter().enumerate() {
            policy.set(s, &[1.0 - p, p]);
        }
        policy
    }

    struct OffPolicy {
        mdp: FiniteMdp,
        features: Vec<FeatureVec>,
        behavior: TabularPolicy,
        target: TabularPolicy,
        visits: Vec<f64>,
    }

    impl OffPolicy {
        fn new() -> Self {
            let (mdp, features) = ring();
            let behavior = leaning([0.3, 0.5, 0.4, 0.6]);
            let target = leaning([0.8, 0.7, 0.3, 0.5]);
            Self {
                visits: stationary_distribution(&mdp, &behavior),
                mdp,
                features,
                behavior,
                target,
            }
        }

        fn problem(&self, lambda: [f64; 4]) -> LinearPrediction {
            // γ varies over the states too.
            let gamma = vec![0.7, 0.8, 0.6, 0.75];
            LinearPrediction::new(
                &self.mdp,
                &self.target,
                &self.features,
                2,
                gamma,
                lambda.to_vec(),
            )
        }
    }

    /// The average weights over the second half of a long run.
    fn settled(
        setup: &OffPolicy,
        problem: &LinearPrediction,
        learner: &mut impl TraceLearner,
        steps: usize,
    ) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(12);
        let mut state = 0;
        let mut mean = vec![0.0; 2];
        learner.start_episode();
        let chunks = 2000;
        for chunk in 0..chunks {
            state = predict_continuing(
                &setup.mdp,
                problem,
                &setup.features,
                (&setup.behavior, &setup.target),
                learner,
                steps / chunks,
                state,
                &mut rng,
            );
            if chunk >= chunks / 2 {
                for (m, w) in mean.iter_mut().zip(learner.weights()) {
                    *m += w / (chunks / 2) as f64;
                }
            }
        }
        mean
    }

    #[test]
    fn off_policy_methods_converge_to_their_exact_fixed_points() {
        let setup = OffPolicy::new();
        for lambda in [[0.0; 4], [0.5, 0.9, 0.3, 0.6]] {
            let problem = setup.problem(lambda);
            let want = problem.fixed_point(&setup.visits);
            let alpha = 0.002;
            let steps = 400_000;
            let zero = vec![0.0; 2];
            let mut td = TdLambda::new(zero.clone(), alpha, LinearTrace::Accumulating);
            let mut gtd = GtdLambda::new(zero.clone(), alpha, 0.02);
            let mut htd = HtdLambda::new(zero.clone(), alpha, 0.02);
            for (name, w) in [
                ("TD", settled(&setup, &problem, &mut td, steps)),
                ("GTD", settled(&setup, &problem, &mut gtd, steps)),
                ("HTD", settled(&setup, &problem, &mut htd, steps)),
            ] {
                assert_close(&w, &want, 0.03, name);
            }
            let m = problem.emphasis(&setup.visits, &[1.0; 4]);
            let emphatic = problem.fixed_point(&m);
            let mut etd = EmphaticTd::new(zero, alpha / 4.0);
            let w = settled(&setup, &problem, &mut etd, steps);
            assert_close(&w, &emphatic, 0.03, "ETD");
            // The test can tell the two answers apart.
            let apart = largest_gap(&want, &emphatic);
            assert!(apart > 0.06, "λ = {lambda:?}: only {apart:.3} apart");
        }
    }

    #[test]
    fn at_lambda_1_every_fixed_point_minimizes_the_value_error() {
        let setup = OffPolicy::new();
        let problem = setup.problem([1.0; 4]);
        let d = &setup.visits;
        let m = problem.emphasis(d, &[1.0; 4]);
        assert_close(&m, d, 1e-12, "emphasis at λ = 1");
        let w = problem.fixed_point(&m);
        // At a minimum, Σ d (v − w · x) x = 0.
        let (v, u) = (problem.true_values(), problem.values(&w));
        for i in 0..2 {
            let gradient: f64 = (0..4)
                .map(|s| d[s] * (v[s] - u[s]) * problem.x[(s, i)])
                .sum();
            assert!(gradient.abs() < 1e-12, "{gradient:e}");
        }
        // With bootstrapping the error is larger.
        let td0 = setup.problem([0.0; 4]).fixed_point(d);
        assert!(problem.value_error(d, &td0) > problem.value_error(d, &w) + 1e-4);
    }

    #[test]
    fn emphasis_agrees_with_the_followon_trace() {
        // In the long run E[F] solves f = d · i + (PΓ)ᵀ f, and m = Λ d i + (I − Λ) f.
        let setup = OffPolicy::new();
        let problem = setup.problem([0.2, 0.9, 0.0, 0.5]);
        let interest = [1.0, 0.0, 2.0, 0.5];
        let base: Vec<f64> = setup
            .visits
            .iter()
            .zip(interest)
            .map(|(d, i)| d * i)
            .collect();
        let mut f = vec![0.0; 4];
        for _ in 0..500 {
            f = (0..4)
                .map(|j| {
                    let inflow: f64 = (0..4)
                        .map(|i| f[i] * problem.p[(i, j)] * problem.gamma[j])
                        .sum();
                    base[j] + inflow
                })
                .collect();
        }
        let want: Vec<f64> = (0..4)
            .map(|s| problem.lambda[s] * base[s] + (1.0 - problem.lambda[s]) * f[s])
            .collect();
        assert_close(
            &problem.emphasis(&setup.visits, &interest),
            &want,
            1e-12,
            "emphasis",
        );
    }

    #[test]
    fn gq_converges_to_the_target_policys_action_values() {
        // One-hot state–action features: the fixed point is q_π itself.
        let setup = OffPolicy::new();
        let problem = setup.problem([0.6; 4]);
        let v = problem.true_values();
        let discounted: Vec<f64> = v.iter().zip(&problem.gamma).map(|(v, g)| v * g).collect();
        let q = PerAction::new(OneHot { n_states: 4 }, 2);
        let mut learner = GqLambda::new(vec![0.0; 8], 0.01, 0.01);
        let mut rng = StdRng::seed_from_u64(13);
        let mut s = 0;
        learner.start_episode();
        for _ in 0..200_000 {
            let a = setup.behavior.sample(s, &mut rng);
            let outcomes = setup.mdp.outcomes(s, a);
            let o = outcomes[usize::from(rng.random_bool(outcomes[1].prob))];
            let x = q.features(&[s as f64], a);
            let mean = expected_features(&q, &[o.next as f64], setup.target.row(o.next));
            let rho = setup.target.prob(s, a) / setup.behavior.prob(s, a);
            let (g, l) = (problem.gamma[o.next], problem.lambda[o.next]);
            learner.step(&TraceStep::new(&x, o.reward, &mean, g, l).with_rho(rho));
            s = o.next;
        }
        for s in 0..4 {
            for (a, got) in q.values(learner.weights(), &[s as f64]).iter().enumerate() {
                let want = setup.mdp.q_value(&discounted, 1.0, s, a);
                assert!((got - want).abs() < 0.1, "q({s}, {a}) = {got}, not {want}");
            }
        }
    }

    #[test]
    fn true_online_sarsa_learns_to_leave_the_valley() {
        let tiles = TileCoding::new(&MountainCar::bounds(), &[8, 8], 8);
        let q = PerAction::new(tiles, 3);
        let mut learner = TrueOnlineTd::new(vec![0.0; q.dim()], 0.1).with_cutoff(1e-4);
        let cfg = ControlConfig {
            episodes: 60,
            gamma: 1.0,
            lambda: 0.9,
            epsilon: 0.0,
        };
        let mut rng = StdRng::seed_from_u64(14);
        let log = sarsa_lambda_linear(
            &mut MountainCar::default(),
            &q,
            &mut learner,
            &cfg,
            &mut rng,
        );
        let late = log.lengths[40..].iter().sum::<usize>() / 20;
        assert!(late < 200, "{late} steps per episode after training");
    }
}
