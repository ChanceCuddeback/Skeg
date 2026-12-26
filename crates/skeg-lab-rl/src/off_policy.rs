//! Off-policy learning with function approximation (S&B Ch. 11).
//!
//! The agent follows a *behavior* policy `b` but wants the values of a *target*
//! policy `π`. The importance sampling ratio `ρ = π(a|s) / b(a|s)` corrects the
//! targets, but not how often each state is updated. With bootstrapping and
//! function approximation on top (the "deadly triad"), semi-gradient TD can then
//! diverge, however small the step size.
//!
//! One transition is a [`LinearStep`], and each method is one update of the weights
//! `w` of `v̂(s, w) = w · x(s)`, with `δ = r + γ w · x' − w · x`:
//!
//! | Update | Rule | Section |
//! |---|---|---|
//! | [`semi_gradient_td`] | `w += α ρ δ x` | 11.1 |
//! | [`naive_residual_gradient`] | `w += α ρ δ (x − γ x')` | 11.5 |
//! | [`residual_gradient`] | the same, with two independent next states | 11.5 |
//! | [`gtd2`] | `w += α ρ (x − γ x') (x · v)` | 11.7 |
//! | [`tdc`] | `w += α ρ (δ x − γ x' (x · v))` | 11.7 |
//! | [`EmphaticTd`] | `w += α M ρ δ x` | 11.8 |
//!
//! GTD2 and TDC learn a second vector, `v += β ρ (δ − x · v) x`, which predicts the
//! TD error from the features. [`expected_sarsa_off_policy`] is the control version
//! of the semi-gradient update; with a greedy target it is Q-learning.
//!
//! [`LinearProblem`] is the exact counterpart: from the model it computes the value,
//! Bellman and projected Bellman errors (§11.4), the weights that minimize each, and
//! the updates averaged over states and transitions, as synchronous sweeps.
//!
//! [`Counterexample`] has the small problems that separate the methods: Baird's
//! (Fig. 11.1), A-split and A-presplit (Examples 11.2 and 11.3).
//! [`LinearProblem::tsitsiklis_van_roy`] is Example 11.1.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, RngExt, SeedableRng};
use skeg_lab_core::linalg::{diag, pinv, solve};
use skeg_lab_core::{Mat, MatRef};

use crate::env::{DiscreteActions, DiscreteStates, Environment, Step};
use crate::features::{FeatureMap, FeatureVec, PerAction, add_scaled, dot};
use crate::mdp::{FiniteMdp, Outcome};
use crate::policy::TabularPolicy;
use crate::policy_gradient::sample_index;

// ---------------------------------------------------------------------------
// Updates from samples
// ---------------------------------------------------------------------------

/// One transition as the linear methods see it: features instead of states.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearStep {
    /// Features `x` of the state left.
    pub x: FeatureVec,
    /// Reward for the transition.
    pub reward: f64,
    /// Features `x'` of the state entered; empty if it is terminal, which makes its
    /// value 0. After a time limit (truncation) the state still has its features.
    pub x_next: FeatureVec,
    /// Importance sampling ratio `π(a|s) / b(a|s)` of the action taken.
    pub rho: f64,
}

impl LinearStep {
    /// The TD error `δ = r + γ w · x' − w · x`.
    pub fn td_error(&self, w: &[f64], gamma: f64) -> f64 {
        self.target(w, gamma) - dot(w, &self.x)
    }

    /// The one-step target `r + γ w · x'`.
    fn target(&self, w: &[f64], gamma: f64) -> f64 {
        self.reward + gamma * dot(w, &self.x_next)
    }
}

/// Semi-gradient off-policy TD(0): `w += α ρ δ x`. On-policy (`ρ = 1`) this is
/// ordinary linear TD(0). Off-policy it can diverge. Returns `δ`.
pub fn semi_gradient_td(w: &mut [f64], step: &LinearStep, alpha: f64, gamma: f64) -> f64 {
    let delta = step.td_error(w, gamma);
    add_scaled(w, alpha * step.rho * delta, &step.x);
    delta
}

/// Naive residual gradient: `w += α ρ δ (x − γ x')`, true gradient descent on the
/// squared TD *error*. It always converges, but to weights that make the values of
/// successive states similar, which are wrong even with a table (Example 11.2).
/// Returns `δ`.
pub fn naive_residual_gradient(w: &mut [f64], step: &LinearStep, alpha: f64, gamma: f64) -> f64 {
    let delta = step.td_error(w, gamma);
    let scale = alpha * step.rho * delta;
    add_scaled(w, scale, &step.x);
    add_scaled(w, -gamma * scale, &step.x_next);
    delta
}

/// Residual gradient with double sampling: gradient descent on the *Bellman* error,
/// `w += α (ρ₁ (r₁ + γ w · x₁') − w · x) (x − γ ρ₂ x₂')`.
///
/// `first` and `second` are independent draws of action and next state from the
/// *same* state. The Bellman error is an expectation over next states, so its
/// squared gradient is a product of two expectations; one sample used in both
/// factors would add their covariance. That needs a simulator, or a deterministic
/// problem, where the second draw is a copy of the first. Returns the error factor.
pub fn residual_gradient(
    w: &mut [f64],
    first: &LinearStep,
    second: &LinearStep,
    alpha: f64,
    gamma: f64,
) -> f64 {
    debug_assert_eq!(first.x, second.x, "both samples must leave the same state");
    let error = first.rho * first.target(w, gamma) - dot(w, &first.x);
    add_scaled(w, alpha * error, &first.x);
    add_scaled(w, -alpha * gamma * second.rho * error, &second.x_next);
    error
}

/// Step sizes of the gradient-TD methods.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientTdConfig {
    /// Step size `α` of the weights `w`.
    pub alpha: f64,
    /// Step size `β` of the second vector `v`. It has to track the slowly moving
    /// `w`, so it is usually larger than `α`.
    pub beta: f64,
    /// Discount factor.
    pub gamma: f64,
}

/// The step both gradient-TD methods share: `v += β ρ (δ − x · v) x`.
fn update_secondary(v: &mut [f64], step: &LinearStep, delta: f64, xv: f64, beta: f64) {
    add_scaled(v, beta * step.rho * (delta - xv), &step.x);
}

/// GTD2: `w += α ρ (x − γ x') (x · v)`, stochastic gradient descent on the
/// projected Bellman error. Both updates use the old `w` and `v`. Returns `δ`.
pub fn gtd2(w: &mut [f64], v: &mut [f64], step: &LinearStep, cfg: &GradientTdConfig) -> f64 {
    let delta = step.td_error(w, cfg.gamma);
    let xv = dot(v, &step.x);
    let scale = cfg.alpha * step.rho * xv;
    add_scaled(w, scale, &step.x);
    add_scaled(w, -cfg.gamma * scale, &step.x_next);
    update_secondary(v, step, delta, xv, cfg.beta);
    delta
}

/// TDC, TD(0) with gradient correction: `w += α ρ (δ x − γ x' (x · v))`. The same
/// gradient as [`gtd2`] with one more expectation worked out by hand, so it starts as
/// semi-gradient TD (while `v = 0`) and the correction keeps it stable. Both updates
/// use the old `w` and `v`. Returns `δ`.
pub fn tdc(w: &mut [f64], v: &mut [f64], step: &LinearStep, cfg: &GradientTdConfig) -> f64 {
    let delta = step.td_error(w, cfg.gamma);
    let xv = dot(v, &step.x);
    let scale = cfg.alpha * step.rho;
    add_scaled(w, scale * delta, &step.x);
    add_scaled(w, -cfg.gamma * scale * xv, &step.x_next);
    update_secondary(v, step, delta, xv, cfg.beta);
    delta
}

/// One-step emphatic TD: `w += α M ρ δ x`, with the emphasis
/// `Mₜ = γ ρₜ₋₁ Mₜ₋₁ + Iₜ`.
///
/// The emphasis reweights the states toward what the target policy would visit, so
/// the expected update is stable again. `M` is a running product of ratios, and its
/// variance can be huge: on Baird's counterexample single runs are useless.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EmphaticTd {
    /// Emphasis `M` of the latest update (0 before the first).
    pub emphasis: f64,
    /// Ratio of the latest update.
    rho: f64,
}

impl EmphaticTd {
    /// Before the first step of an episode, when nothing has been followed yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// One update for a state of the given `interest` (`Iₜ ≥ 0`, usually 1).
    /// Returns `δ`. Start every episode with a [`new`](Self::new) value.
    pub fn update(
        &mut self,
        w: &mut [f64],
        step: &LinearStep,
        interest: f64,
        alpha: f64,
        gamma: f64,
    ) -> f64 {
        self.emphasis = gamma * self.rho * self.emphasis + interest;
        self.rho = step.rho;
        semi_gradient_td(w, step, alpha * self.emphasis, gamma)
    }
}

/// Parameters of [`expected_sarsa_off_policy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControlConfig {
    /// Number of episodes.
    pub episodes: usize,
    /// Step size `α`.
    pub alpha: f64,
    /// Discount factor.
    pub gamma: f64,
}

/// Semi-gradient off-policy Expected SARSA (S&B §11.1) on `q̂(s, a) = w · x(s, a)`:
/// `w += α (r + γ Σₐ π(a|s') q̂(s', a) − q̂(s, a)) x(s, a)`.
///
/// `behavior` and `target` turn the action values of a state into probabilities.
/// A greedy target, `|q| epsilon_greedy_probs(q, 0.0)`, gives Q-learning, and a
/// target equal to the behavior gives on-policy Expected SARSA. There is no
/// importance sampling: the target averages over `π`, and the action updated is the
/// one taken. The state distribution stays uncorrected, so divergence is possible.
///
/// `w` is updated in place. Returns the undiscounted return of every episode. The
/// environment must end its episodes, by a terminal state or a time limit.
pub fn expected_sarsa_off_policy<E, F, B, T, R>(
    env: &mut E,
    features: &PerAction<F>,
    w: &mut [f64],
    behavior: B,
    target: T,
    cfg: &ControlConfig,
    rng: &mut R,
) -> Vec<f64>
where
    E: DiscreteActions,
    F: FeatureMap,
    B: Fn(&[f64]) -> Vec<f64>,
    T: Fn(&[f64]) -> Vec<f64>,
    R: Rng + ?Sized,
{
    let mut returns = Vec::with_capacity(cfg.episodes);
    for _ in 0..cfg.episodes {
        let mut obs = env.reset(rng);
        let mut total = 0.0;
        loop {
            let q = features.values(w, &obs);
            let action = sample_index(&behavior(&q), rng);
            let step = env.step(action);
            total += step.reward;
            let next_value = if step.terminated {
                0.0
            } else {
                let q_next = features.values(w, &step.observation);
                target(&q_next)
                    .iter()
                    .zip(&q_next)
                    .map(|(p, q)| p * q)
                    .sum()
            };
            let delta = step.reward + cfg.gamma * next_value - q[action];
            add_scaled(w, cfg.alpha * delta, &features.features(&obs, action));
            if step.done() {
                break;
            }
            obs = step.observation;
        }
        returns.push(total);
    }
    returns
}

// ---------------------------------------------------------------------------
// Exact quantities from the model
// ---------------------------------------------------------------------------

/// Linear prediction with a known model: everything about `v̂ = X w` that an
/// expectation can say, without sampling.
///
/// For states weighted by `d`, the squared norm of a value vector is
/// `‖v‖² = Σₛ d(s) v(s)²`. With the Bellman error vector `δ̄ = r + γ P X w − X w`
/// and the projection `Π` onto the values that the features can represent,
///
/// * value error `VE = ‖v_π − X w‖²`,
/// * Bellman error `BE = ‖δ̄‖²`,
/// * projected Bellman error `PBE = ‖Π δ̄‖²`.
///
/// Their minimizers differ in general: [`min_ve`](Self::min_ve),
/// [`min_be`](Self::min_be) and [`td_fixed_point`](Self::td_fixed_point).
#[derive(Clone, Debug)]
pub struct LinearProblem {
    /// Transition matrix under the target policy. Rows may sum to less than 1; the
    /// rest is the probability of terminating.
    p: Mat,
    /// Expected reward per state under the target policy.
    r: Vec<f64>,
    /// State weighting, summing to 1.
    d: Vec<f64>,
    /// Features, one row per state.
    x: Mat,
    gamma: f64,
}

impl LinearProblem {
    /// A problem from the target policy's transition matrix `p` (`n × n`), expected
    /// rewards `r`, state weighting `d` (normalized here) and features `x` (`n × k`,
    /// one row per state). A row of `p` that sums to less than 1 terminates with the
    /// remaining probability.
    ///
    /// # Panics
    ///
    /// If the dimensions disagree, a row of `p` is not a (sub)distribution, `d` has a
    /// negative entry or only zeros, or `gamma` is outside `[0, 1]`.
    pub fn new(p: Mat, r: Vec<f64>, d: Vec<f64>, x: Mat, gamma: f64) -> Self {
        let n = r.len();
        assert!(
            p.nrows() == n && p.ncols() == n && x.nrows() == n,
            "p must be {n} × {n} and x must have {n} rows"
        );
        assert!((0.0..=1.0).contains(&gamma), "gamma must be in [0, 1]");
        for row in p.row_iter() {
            let total: f64 = row.iter().sum();
            assert!(
                row.iter().all(|&q| q >= 0.0) && total < 1.0 + 1e-9,
                "a row of p sums to {total} or has a negative entry"
            );
        }
        Self {
            p,
            r,
            d: Vec::new(),
            x,
            gamma,
        }
        .with_weighting(d)
    }

    /// The same problem with another state weighting (normalized here).
    ///
    /// # Panics
    ///
    /// If `d` has the wrong length, a negative entry, or only zeros.
    #[must_use]
    pub fn with_weighting(mut self, mut d: Vec<f64>) -> Self {
        assert_eq!(d.len(), self.r.len(), "one weight per state");
        let total: f64 = d.iter().sum();
        assert!(
            total > 0.0 && d.iter().all(|&q| q >= 0.0),
            "state weights must be nonnegative and not all zero"
        );
        for q in &mut d {
            *q /= total;
        }
        self.d = d;
        self
    }

    /// The `target` policy in `mdp`, with states weighted by `d` and described by
    /// `features` (of the observation `[s]`). Terminal states get zero features.
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new), or if the policy is for another number of states or actions.
    pub fn from_mdp<F: FeatureMap>(
        mdp: &FiniteMdp,
        target: &TabularPolicy,
        d: Vec<f64>,
        features: &F,
        gamma: f64,
    ) -> Self {
        let (p, r) = policy_model(mdp, target);
        let mut x = Mat::zeros(mdp.num_states(), features.dim());
        for s in (0..mdp.num_states()).filter(|&s| !mdp.is_terminal(s)) {
            for (i, xi) in features.features(&[s as f64]) {
                x[(s, i)] = xi;
            }
        }
        Self::new(p, r, d, x, gamma)
    }

    /// Tsitsiklis and Van Roy's counterexample (Example 11.1). Two states with
    /// estimated values `w` and `2w`: the first leads to the second, which stays with
    /// probability `1 − epsilon` and otherwise terminates. All rewards are 0, so
    /// `w = 0` is exact, yet [`projected_backup`](Self::projected_backup) multiplies
    /// `w` by `γ (6 − 4ε) / 5`, which can exceed 1. Both states weigh the same here;
    /// under the on-policy weighting `[ε, 1]` the factor is below 1.
    ///
    /// # Panics
    ///
    /// If `epsilon` or `gamma` is outside `[0, 1]`.
    pub fn tsitsiklis_van_roy(gamma: f64, epsilon: f64) -> Self {
        let mut p = Mat::zeros(2, 2);
        p[(0, 1)] = 1.0;
        p[(1, 1)] = 1.0 - epsilon;
        let x = Mat::from_fn(2, 1, |i, _| (i + 1) as f64);
        Self::new(p, vec![0.0; 2], vec![1.0; 2], x, gamma)
    }

    /// Number of states.
    pub fn num_states(&self) -> usize {
        self.r.len()
    }

    /// Number of weights.
    pub fn dim(&self) -> usize {
        self.x.ncols()
    }

    /// The normalized state weighting `d`.
    pub fn weighting(&self) -> &[f64] {
        &self.d
    }

    /// The approximate values `X w`.
    pub fn values(&self, w: &[f64]) -> Vec<f64> {
        mul(self.x.as_ref(), w)
    }

    /// The Bellman operator `r + γ P v` of the target policy.
    pub fn bellman(&self, v: &[f64]) -> Vec<f64> {
        mul(self.p.as_ref(), v)
            .iter()
            .zip(&self.r)
            .map(|(pv, r)| r + self.gamma * pv)
            .collect()
    }

    /// The Bellman error of every state, `δ̄ = r + γ P X w − X w`: the TD error
    /// averaged over the target policy's transitions.
    pub fn bellman_errors(&self, w: &[f64]) -> Vec<f64> {
        let v = self.values(w);
        sub(&self.bellman(&v), &v)
    }

    /// The true values `v_π = (I − γ P)⁻¹ r`. Not finite if `γ = 1` and the policy
    /// never terminates.
    pub fn true_values(&self) -> Vec<f64> {
        column(&solve(
            self.i_minus_gamma_p().as_ref(),
            col(&self.r).as_ref(),
        ))
    }

    /// Weighted squared norm `Σₛ d(s) v(s)²`.
    fn norm2(&self, v: &[f64]) -> f64 {
        self.d.iter().zip(v).map(|(d, v)| d * v * v).sum()
    }

    /// Mean squared value error `‖v_π − X w‖²`.
    pub fn ve(&self, w: &[f64]) -> f64 {
        self.norm2(&sub(&self.true_values(), &self.values(w)))
    }

    /// Mean squared Bellman error `‖δ̄‖²`.
    pub fn be(&self, w: &[f64]) -> f64 {
        self.norm2(&self.bellman_errors(w))
    }

    /// Mean squared projected Bellman error `‖Π δ̄‖²`.
    ///
    /// # Panics
    ///
    /// If `w` is not finite.
    pub fn pbe(&self, w: &[f64]) -> f64 {
        self.norm2(&mul(self.projection().as_ref(), &self.bellman_errors(w)))
    }

    /// The projection `Π = X (Xᵀ D X)⁺ Xᵀ D`, which maps any values to the closest
    /// representable ones in the weighted norm. Dependent features are allowed.
    ///
    /// # Panics
    ///
    /// If the singular value decomposition fails (features that are not finite).
    pub fn projection(&self) -> Mat {
        &self.x * self.fit()
    }

    /// The `k × n` matrix that maps values to the weights of their projection,
    /// `(√D X)⁺ √D`.
    fn fit(&self) -> Mat {
        self.weighted_pinv(self.x.as_ref())
    }

    /// `(√D A)⁺ √D`: weighted least squares, the smallest solution if several exist.
    fn weighted_pinv(&self, a: MatRef<'_>) -> Mat {
        let root = diag(&self.d.iter().map(|d| d.sqrt()).collect::<Vec<_>>());
        pinv((&root * a).as_ref()).expect("SVD of finite features") * &root
    }

    fn i_minus_gamma_p(&self) -> Mat {
        Mat::from_fn(self.r.len(), self.r.len(), |i, j| {
            f64::from(i == j) - self.gamma * self.p[(i, j)]
        })
    }

    /// The matrix `A = Xᵀ D (I − γ P) X` of the expected semi-gradient update
    /// `w += α (b − A w)`. The update is stable, for small enough `α`, if every
    /// eigenvalue of `−A` has a negative real part. On-policy that holds.
    pub fn td_matrix(&self) -> Mat {
        self.x.transpose() * diag(&self.d) * self.i_minus_gamma_p() * &self.x
    }

    /// The weights where semi-gradient TD stands still, `A w = b` with `b = Xᵀ D r`,
    /// so that the PBE is zero. The smallest solution if there are several. TD need not
    /// get there: the point exists whether or not the update is stable.
    ///
    /// # Panics
    ///
    /// If the singular value decomposition fails (features that are not finite).
    pub fn td_fixed_point(&self) -> Vec<f64> {
        let b = self.features_times(&self.r, &self.d);
        let inverse = pinv(self.td_matrix().as_ref()).expect("SVD of a finite matrix");
        mul(inverse.as_ref(), &b)
    }

    /// The weights with the smallest Bellman error, where residual gradient with double
    /// sampling converges.
    ///
    /// # Panics
    ///
    /// If the singular value decomposition fails (features that are not finite).
    pub fn min_be(&self) -> Vec<f64> {
        let a = self.i_minus_gamma_p() * &self.x;
        mul(self.weighted_pinv(a.as_ref()).as_ref(), &self.r)
    }

    /// The weights with the smallest value error, where gradient Monte Carlo converges.
    ///
    /// # Panics
    ///
    /// If the singular value decomposition fails (features that are not finite).
    pub fn min_ve(&self) -> Vec<f64> {
        mul(self.fit().as_ref(), &self.true_values())
    }

    /// `Σₛ weight(s) y(s) x(s)`.
    fn features_times(&self, y: &[f64], weight: &[f64]) -> Vec<f64> {
        let wy: Vec<f64> = y.iter().zip(weight).map(|(y, d)| y * d).collect();
        mul(self.x.transpose(), &wy)
    }

    /// Expected semi-gradient TD (semi-gradient DP): one synchronous sweep
    /// `w += α Σₛ d(s) δ̄(s) x(s)`.
    pub fn semi_gradient_sweep(&self, w: &mut [f64], alpha: f64) {
        let step = self.features_times(&self.bellman_errors(w), &self.d);
        axpy(w, alpha, &step);
    }

    /// Expected [`gtd2`]: one synchronous sweep over `w` and `v`. The discount is
    /// the problem's; `cfg.gamma` is not used.
    pub fn gtd2_sweep(&self, w: &mut [f64], v: &mut [f64], cfg: &GradientTdConfig) {
        let xv = self.values(v);
        let (dw, dv) = self.gradient_parts(w, &xv);
        let xxv = self.features_times(&xv, &self.d);
        axpy(w, cfg.alpha, &sub(&xxv, &dw));
        axpy(v, cfg.beta, &dv);
    }

    /// Expected [`tdc`]: one synchronous sweep over `w` and `v`. The discount is
    /// the problem's; `cfg.gamma` is not used.
    pub fn tdc_sweep(&self, w: &mut [f64], v: &mut [f64], cfg: &GradientTdConfig) {
        let td = self.features_times(&self.bellman_errors(w), &self.d);
        let (dw, dv) = self.gradient_parts(w, &self.values(v));
        axpy(w, cfg.alpha, &sub(&td, &dw));
        axpy(v, cfg.beta, &dv);
    }

    /// `(γ E[x' (x · v)], E[(δ − x · v) x])`, given `x · v` per state.
    fn gradient_parts(&self, w: &[f64], xv: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let dxv: Vec<f64> = xv
            .iter()
            .zip(&self.d)
            .map(|(a, d)| self.gamma * a * d)
            .collect();
        let correction = mul(self.x.transpose(), &mul(self.p.transpose(), &dxv));
        let secondary = self.features_times(&sub(&self.bellman_errors(w), xv), &self.d);
        (correction, secondary)
    }

    /// Expected [`EmphaticTd`]: one synchronous sweep
    /// `w += α Σₛ f(s) δ̄(s) x(s)`, after `f ← d · interest + γ Pᵀ f`.
    ///
    /// `f(s) = d(s) E[Mₜ | Sₜ = s]` is the expected emphasis times the state weight.
    /// Start it at zero. The recursion for `f` is exact if `d` is the stationary
    /// distribution of the behavior policy.
    pub fn emphatic_sweep(&self, w: &mut [f64], f: &mut [f64], interest: &[f64], alpha: f64) {
        let followed = mul(self.p.transpose(), f);
        for (s, fs) in f.iter_mut().enumerate() {
            *fs = self.d[s] * interest[s] + self.gamma * followed[s];
        }
        let step = self.features_times(&self.bellman_errors(w), f);
        axpy(w, alpha, &step);
    }

    /// One step of value iteration with function approximation: the weights whose
    /// values are closest to the Bellman backup `r + γ P X w`, i.e. a complete
    /// least-squares fit instead of a small step. Even that can diverge
    /// (Example 11.1).
    ///
    /// # Panics
    ///
    /// If the singular value decomposition fails (features that are not finite).
    #[must_use]
    pub fn projected_backup(&self, w: &[f64]) -> Vec<f64> {
        mul(self.fit().as_ref(), &self.bellman(&self.values(w)))
    }
}

/// Transition matrix and expected rewards of a policy. Terminal rows are zero.
fn policy_model(mdp: &FiniteMdp, policy: &TabularPolicy) -> (Mat, Vec<f64>) {
    let n = mdp.num_states();
    assert!(
        policy.num_states() == n && policy.num_actions() == mdp.num_actions(),
        "the policy is for another MDP"
    );
    let mut p = Mat::zeros(n, n);
    let mut r = vec![0.0; n];
    for s in (0..n).filter(|&s| !mdp.is_terminal(s)) {
        for (a, &pa) in policy.row(s).iter().enumerate() {
            for o in mdp.outcomes(s, a) {
                p[(s, o.next)] += pa * o.prob;
                r[s] += pa * o.prob * o.reward;
            }
        }
    }
    (p, r)
}

fn col(v: &[f64]) -> Mat {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

fn column(m: &Mat) -> Vec<f64> {
    m.col(0).iter().copied().collect()
}

/// `A v`.
fn mul(a: MatRef<'_>, v: &[f64]) -> Vec<f64> {
    assert_eq!(a.ncols(), v.len(), "matrix–vector dimensions");
    a.row_iter()
        .map(|row| row.iter().zip(v).map(|(a, v)| a * v).sum())
        .collect()
}

fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

/// `y += scale · x`.
fn axpy(y: &mut [f64], scale: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += scale * x;
    }
}

// ---------------------------------------------------------------------------
// Counterexamples
// ---------------------------------------------------------------------------

/// Features listed state by state, for problems small enough to write them down.
/// The observation is `[s]`, the state index.
#[derive(Clone, Debug, PartialEq)]
pub struct ListedFeatures {
    dim: usize,
    rows: Vec<FeatureVec>,
}

impl ListedFeatures {
    /// `rows[s]` are the nonzero features of state `s`, out of `dim`.
    ///
    /// # Panics
    ///
    /// If an index is not below `dim`.
    pub fn new(dim: usize, rows: Vec<FeatureVec>) -> Self {
        assert!(
            rows.iter().flatten().all(|&(i, _)| i < dim),
            "feature index out of range"
        );
        Self { dim, rows }
    }
}

impl FeatureMap for ListedFeatures {
    fn dim(&self) -> usize {
        self.dim
    }

    fn write(&self, state: &[f64], out: &mut FeatureVec) {
        out.clone_from(&self.rows[state[0] as usize]);
    }
}

/// A small off-policy prediction problem: model, features, target and behavior
/// policy. It is an [`Environment`], a stream of [`LinearStep`]s under the behavior
/// policy ([`next_step`](Self::next_step)), and an exact [`LinearProblem`]
/// ([`problem`](Self::problem)).
#[derive(Clone, Debug)]
pub struct Counterexample {
    mdp: FiniteMdp,
    features: ListedFeatures,
    target: TabularPolicy,
    behavior: TabularPolicy,
    /// Probability of starting an episode in each state.
    start: Vec<f64>,
    gamma: f64,
    rng: Xoshiro256PlusPlus,
    state: usize,
    done: bool,
}

/// Baird's *dashed* action: to one of the six upper states, uniformly.
pub const DASHED: usize = 0;
/// Baird's *solid* action: to the seventh, lower state.
pub const SOLID: usize = 1;

impl Counterexample {
    fn new(
        mdp: FiniteMdp,
        features: ListedFeatures,
        target: TabularPolicy,
        behavior: TabularPolicy,
        start: Vec<f64>,
        gamma: f64,
    ) -> Self {
        Self {
            mdp,
            features,
            target,
            behavior,
            start,
            gamma,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
            state: 0,
            done: true,
        }
    }

    /// Baird's counterexample (S&B Fig. 11.1), `γ = 0.99`: 7 states, 8 weights.
    ///
    /// [`DASHED`] leads to one of the first six states at random, [`SOLID`] to the
    /// seventh (index 6). The behavior policy picks them with probability 6/7 and 1/7,
    /// so it visits all states equally; the target policy always picks solid. Rewards
    /// are 0 and so are all true values, which many weights represent exactly. The first
    /// six values are `2 wᵢ + w₈`, the seventh is `w₇ + 2 w₈`. Episodes never end, and
    /// they start in any state with equal probability.
    pub fn baird() -> Self {
        let n = 7;
        let mut mdp = FiniteMdp::new(n, 2);
        let outcome = |next, prob| Outcome {
            prob,
            next,
            reward: 0.0,
        };
        for s in 0..n {
            mdp.set(s, DASHED, (0..6).map(|i| outcome(i, 1.0 / 6.0)).collect());
            mdp.set(s, SOLID, vec![outcome(6, 1.0)]);
        }
        let mut rows: Vec<FeatureVec> = (0..6).map(|i| vec![(i, 2.0), (7, 1.0)]).collect();
        rows.push(vec![(6, 1.0), (7, 2.0)]);
        let mut behavior = TabularPolicy::uniform(n, 2);
        for s in 0..n {
            behavior.set(s, &[6.0 / 7.0, 1.0 / 7.0]);
        }
        Self::new(
            mdp,
            ListedFeatures::new(8, rows),
            TabularPolicy::deterministic(&[SOLID; 7], 2),
            behavior,
            vec![1.0 / n as f64; n],
            0.99,
        )
    }

    /// The weights `(1, 1, 1, 1, 1, 1, 10, 1)` that Figs. 11.2, 11.5 and 11.6 start from.
    pub fn baird_initial_weights() -> Vec<f64> {
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 1.0]
    }

    /// The A-split problem (Example 11.2), on-policy with `γ = 1` and a table.
    ///
    /// Episodes start in A (0) and move to B (1) or C (2) with equal probability and
    /// reward 0. B terminates with reward 1, C with reward 0. State 3 is terminal. The
    /// true values are `(1/2, 1, 0)`; the naive residual gradient settles on
    /// `(1/2, 3/4, 1/4)`.
    pub fn a_split() -> Self {
        let mut mdp = FiniteMdp::new(4, 1);
        let outcome = |next, prob, reward| Outcome { prob, next, reward };
        mdp.set(0, 0, vec![outcome(1, 0.5, 0.0), outcome(2, 0.5, 0.0)]);
        mdp.set(1, 0, vec![outcome(3, 1.0, 1.0)]);
        mdp.set(2, 0, vec![outcome(3, 1.0, 0.0)]);
        mdp.set_terminal(3);
        let rows = vec![vec![(0, 1.0)], vec![(1, 1.0)], vec![(2, 1.0)], vec![]];
        Self::on_policy(mdp, rows, vec![1.0, 0.0, 0.0, 0.0])
    }

    /// The A-presplit problem (Example 11.3), on-policy with `γ = 1`.
    ///
    /// A-split with the coin tossed before the episode: it starts in A1 (0), which leads
    /// to B (2), or in A2 (1), which leads to C (3). State 4 is terminal. The features
    /// give A1 and A2 one shared weight, so the data look exactly like those of
    /// [`a_split`](Self::a_split), in the same weights `(A, B, C)`. But everything is
    /// deterministic, and the smallest Bellman error is at `(1/2, 3/4, 1/4)`.
    pub fn a_presplit() -> Self {
        let mut mdp = FiniteMdp::new(5, 1);
        for (s, next, reward) in [(0, 2, 0.0), (1, 3, 0.0), (2, 4, 1.0), (3, 4, 0.0)] {
            mdp.set(
                s,
                0,
                vec![Outcome {
                    prob: 1.0,
                    next,
                    reward,
                }],
            );
        }
        mdp.set_terminal(4);
        let rows = vec![
            vec![(0, 1.0)],
            vec![(0, 1.0)],
            vec![(1, 1.0)],
            vec![(2, 1.0)],
            vec![],
        ];
        Self::on_policy(mdp, rows, vec![0.5, 0.5, 0.0, 0.0, 0.0])
    }

    /// One action, three weights, `γ = 1`.
    fn on_policy(mdp: FiniteMdp, rows: Vec<FeatureVec>, start: Vec<f64>) -> Self {
        let policy = TabularPolicy::uniform(mdp.num_states(), 1);
        let features = ListedFeatures::new(3, rows);
        Self::new(mdp, features, policy.clone(), policy, start, 1.0)
    }

    /// The full transition model.
    pub fn mdp(&self) -> &FiniteMdp {
        &self.mdp
    }

    /// The state features.
    pub fn features(&self) -> &ListedFeatures {
        &self.features
    }

    /// The policy whose values are wanted.
    pub fn target(&self) -> &TabularPolicy {
        &self.target
    }

    /// The policy that acts.
    pub fn behavior(&self) -> &TabularPolicy {
        &self.behavior
    }

    /// Discount factor.
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Fraction of time the behavior policy spends in each state: the stationary
    /// distribution if episodes never end, otherwise the normalized expected number of
    /// visits per episode (S&B §9.2).
    pub fn state_distribution(&self) -> Vec<f64> {
        let n = self.mdp.num_states();
        let (p, _) = policy_model(&self.mdp, &self.behavior);
        let continuing = (0..n).all(|s| !self.mdp.is_terminal(s));
        // Visits satisfy η = start + Pᵀ η. Without termination that has no finite
        // solution; adding 1 1ᵀ to I − Pᵀ and solving for 1 gives the fixed point of
        // Pᵀ that sums to 1.
        let ones = f64::from(continuing);
        let a = Mat::from_fn(n, n, |i, j| f64::from(i == j) - p[(j, i)] + ones);
        let rhs = Mat::from_fn(n, 1, |i, _| if continuing { 1.0 } else { self.start[i] });
        let mut visits = column(&solve(a.as_ref(), rhs.as_ref()));
        for (s, v) in visits.iter_mut().enumerate() {
            if self.mdp.is_terminal(s) {
                *v = 0.0;
            }
        }
        let total: f64 = visits.iter().sum();
        visits.iter().map(|v| v / total).collect()
    }

    /// The exact prediction problem, with states weighted by
    /// [`state_distribution`](Self::state_distribution).
    pub fn problem(&self) -> LinearProblem {
        LinearProblem::from_mdp(
            &self.mdp,
            &self.target,
            self.state_distribution(),
            &self.features,
            self.gamma,
        )
    }

    /// Mean squared TD error `Σ d(s) E[ρ δ²]`, the objective of
    /// [`naive_residual_gradient`]. It depends on the spread of the next states, not only
    /// on their mean, so a [`LinearProblem`] does not determine it.
    pub fn squared_td_error(&self, w: &[f64]) -> f64 {
        self.transitions()
            .iter()
            .map(|(prob, _, t)| prob * t.rho * t.td_error(w, self.gamma).powi(2))
            .sum()
    }

    /// Every possible transition with its long-run probability under the behavior
    /// policy, and the state it leaves. The probabilities sum to 1.
    pub fn transitions(&self) -> Vec<(f64, usize, LinearStep)> {
        let d = self.state_distribution();
        let mut all = Vec::new();
        for s in (0..d.len()).filter(|&s| !self.mdp.is_terminal(s)) {
            for (a, &b) in self.behavior.row(s).iter().enumerate() {
                for o in self.mdp.outcomes(s, a) {
                    all.push((
                        d[s] * b * o.prob,
                        s,
                        self.linear_step(s, a, o.reward, o.next),
                    ));
                }
            }
        }
        all
    }

    fn linear_step(&self, s: usize, a: usize, reward: f64, next: usize) -> LinearStep {
        LinearStep {
            x: self.features.rows[s].clone(),
            reward,
            x_next: self.features.rows[next].clone(),
            rho: self.target.prob(s, a) / self.behavior.prob(s, a),
        }
    }

    /// Take one step with the behavior policy, starting a new episode first if the last
    /// one ended. Returns whether the step starts an episode, the state it leaves, and
    /// the transition.
    pub fn next_step<R: Rng + ?Sized>(&mut self, rng: &mut R) -> (bool, usize, LinearStep) {
        let first = self.done;
        if first {
            self.reset(rng);
        }
        let s = self.state;
        let a = self.behavior.sample(s, rng);
        let step = self.step(a);
        (first, s, self.linear_step(s, a, step.reward, self.state))
    }

    /// An independent transition out of state `s` under the behavior policy, without
    /// moving the environment: the second sample that [`residual_gradient`] needs.
    pub fn resample<R: Rng + ?Sized>(&self, s: usize, rng: &mut R) -> LinearStep {
        let a = self.behavior.sample(s, rng);
        let o = draw(self.mdp.outcomes(s, a), rng);
        self.linear_step(s, a, o.reward, o.next)
    }
}

/// Draw one outcome with its probability.
fn draw<R: Rng + ?Sized>(outcomes: &[Outcome], rng: &mut R) -> Outcome {
    let probs: Vec<f64> = outcomes.iter().map(|o| o.prob).collect();
    outcomes[sample_index(&probs, rng)]
}

impl Environment for Counterexample {
    type Action = usize;

    /// `[s]`, the state index as a float.
    fn observation_dim(&self) -> usize {
        1
    }

    fn reset<R: Rng + ?Sized>(&mut self, rng: &mut R) -> Vec<f64> {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(rng.random());
        self.state = sample_index(&self.start, rng);
        self.done = false;
        vec![self.state as f64]
    }

    /// # Panics
    ///
    /// If the episode has ended.
    fn step(&mut self, action: usize) -> Step {
        assert!(!self.done, "step called on a finished episode; call reset");
        let o = draw(self.mdp.outcomes(self.state, action), &mut self.rng);
        self.state = o.next;
        self.done = self.mdp.is_terminal(o.next);
        Step {
            observation: vec![o.next as f64],
            reward: o.reward,
            terminated: self.done,
            truncated: false,
        }
    }
}

impl DiscreteActions for Counterexample {
    fn num_actions(&self) -> usize {
        self.mdp.num_actions()
    }
}

impl DiscreteStates for Counterexample {
    fn num_states(&self) -> usize {
        self.mdp.num_states()
    }

    fn state(&self) -> usize {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use skeg_lab_core::linalg::{eigenvalues, relative_error};

    use super::*;
    use crate::features::{OneHot, TileCoding};
    use crate::policy::epsilon_greedy_probs;
    use crate::{GridWorld, RandomWalk, n_step_td, value_iteration};

    /// One of the error measures.
    type Measure = fn(&LinearProblem, &[f64]) -> f64;

    fn assert_close(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len());
        assert!(
            a.iter().zip(b).all(|(a, b)| (a - b).abs() < tol),
            "{a:?} vs {b:?}"
        );
    }

    fn max_abs(v: &[f64]) -> f64 {
        v.iter().fold(0.0, |m, x| m.max(x.abs()))
    }

    /// Three states, two features, an off-policy weighting; nothing special about it.
    fn generic_problem() -> LinearProblem {
        let p = [[0.1, 0.6, 0.3], [0.5, 0.0, 0.4], [0.2, 0.2, 0.6]];
        let x = [[1.0, 0.0], [1.0, 2.0], [0.5, -1.0]];
        LinearProblem::new(
            Mat::from_fn(3, 3, |i, j| p[i][j]),
            vec![1.0, -0.5, 2.0],
            vec![0.5, 0.2, 0.3],
            Mat::from_fn(3, 2, |i, j| x[i][j]),
            0.9,
        )
    }

    /// Arbitrary weights with no symmetry.
    fn some_weights(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..n).map(|_| rng.random_range(-2.0..2.0)).collect()
    }

    #[test]
    fn baird_behaves_as_described() {
        let task = Counterexample::baird();
        assert_close(&task.state_distribution(), &[1.0 / 7.0; 7], 1e-12);
        let problem = task.problem();
        assert_close(&problem.true_values(), &[0.0; 7], 1e-12);
        // Values 2 wᵢ + w₈ = 3 and w₇ + 2 w₈ = 12.
        let w = Counterexample::baird_initial_weights();
        assert_close(
            &problem.values(&w),
            &[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 12.0],
            1e-12,
        );
        assert!((problem.ve(&w) - (6.0 * 9.0 + 144.0) / 7.0).abs() < 1e-12);
        // Seven independent rows: every value function is representable, so the
        // projection does nothing.
        assert!(relative_error(diag(&[1.0; 7]).as_ref(), problem.projection().as_ref()) < 1e-12);
    }

    #[test]
    fn semi_gradient_diverges_on_baird() {
        let task = Counterexample::baird();
        let problem = task.problem();
        let update = problem.td_matrix() * -1.0;
        let fastest = eigenvalues(update.as_ref()).unwrap().last().unwrap().re;
        assert!(fastest > 0.01, "largest real part {fastest}");

        // The sweeps grow at the rate of that eigenvalue, for any step size.
        for alpha in [0.01, 0.001] {
            let mut w = Counterexample::baird_initial_weights();
            let sweeps = (40.0 / (alpha * fastest)) as usize;
            for _ in 0..sweeps {
                problem.semi_gradient_sweep(&mut w, alpha);
            }
            let before = max_abs(&w);
            problem.semi_gradient_sweep(&mut w, alpha);
            let growth = max_abs(&w) / before;
            assert!((growth - (1.0 + alpha * fastest)).abs() < 1e-9, "{growth}");
        }

        // The sampled version diverges too, on every seed.
        for seed in 0..10 {
            let mut env = task.clone();
            let mut rng = StdRng::seed_from_u64(seed);
            let mut w = Counterexample::baird_initial_weights();
            for _ in 0..5000 {
                let (_, _, step) = env.next_step(&mut rng);
                semi_gradient_td(&mut w, &step, 0.01, 0.99);
            }
            assert!(max_abs(&w) > 1e3, "seed {seed}: {w:?}");
        }
    }

    #[test]
    fn on_policy_weighting_stabilizes_semi_gradient_td() {
        // The target policy sits in state 7, so weight that state only.
        let mut d = vec![0.0; 7];
        d[6] = 1.0;
        let on_policy = Counterexample::baird().problem().with_weighting(d);
        let ev = eigenvalues(on_policy.td_matrix().as_ref()).unwrap();
        assert!(ev.iter().all(|e| e.re > -1e-12), "{ev:?}");
    }

    #[test]
    fn tdc_on_baird_reduces_pbe_but_barely_ve() {
        let problem = Counterexample::baird().problem();
        let cfg = GradientTdConfig {
            alpha: 0.005,
            beta: 0.05,
            gamma: 0.99,
        };
        let mut w = Counterexample::baird_initial_weights();
        let mut v = vec![0.0; 8];
        for _ in 0..1000 {
            problem.tdc_sweep(&mut w, &mut v, &cfg);
        }
        let (ve, pbe) = (problem.ve(&w).sqrt(), problem.pbe(&w).sqrt());
        assert!(pbe < 0.01, "√PBE = {pbe}");
        assert!((1.9..2.0).contains(&ve), "√VE = {ve}");
    }

    #[test]
    fn expected_emphatic_td_converges_on_baird() {
        let problem = Counterexample::baird().problem();
        let mut w = Counterexample::baird_initial_weights();
        let mut f = vec![0.0; 7];
        for _ in 0..1000 {
            problem.emphatic_sweep(&mut w, &mut f, &[1.0; 7], 0.03);
        }
        // f = (I − γ Pᵀ)⁻¹ d: 1/7 for the upper states, and f₇ = 1/7 + γ Σ f.
        let lower = (1.0 + 0.99 * 6.0) / 0.01 / 7.0;
        assert!((f[6] - lower).abs() < 1e-2 * lower, "{f:?}");
        assert!(problem.ve(&w).sqrt() < 1e-3, "{w:?}");
    }

    /// Average an update over all transitions, as the change of `w` and `v`.
    fn enumerate(
        task: &Counterexample,
        w: &[f64],
        v: &[f64],
        update: impl Fn(&mut [f64], &mut [f64], &LinearStep),
    ) -> (Vec<f64>, Vec<f64>) {
        let (mut dw, mut dv) = (vec![0.0; w.len()], vec![0.0; v.len()]);
        for (prob, _, step) in task.transitions() {
            let (mut w1, mut v1) = (w.to_vec(), v.to_vec());
            update(&mut w1, &mut v1, &step);
            axpy(&mut dw, prob, &sub(&w1, w));
            axpy(&mut dv, prob, &sub(&v1, v));
        }
        (dw, dv)
    }

    #[test]
    fn sampled_updates_average_to_the_expected_sweeps() {
        let task = Counterexample::baird();
        let problem = task.problem();
        let (w, v) = (some_weights(8, 1), some_weights(8, 2));
        let cfg = GradientTdConfig {
            alpha: 0.3,
            beta: 0.7,
            gamma: 0.99,
        };

        let (dw, _) = enumerate(&task, &w, &v, |w, _, step| {
            semi_gradient_td(w, step, cfg.alpha, cfg.gamma);
        });
        let mut w1 = w.clone();
        problem.semi_gradient_sweep(&mut w1, cfg.alpha);
        assert_close(&dw, &sub(&w1, &w), 1e-12);

        let (dw, dv) = enumerate(&task, &w, &v, |w, v, step| {
            tdc(w, v, step, &cfg);
        });
        let (mut w1, mut v1) = (w.clone(), v.clone());
        problem.tdc_sweep(&mut w1, &mut v1, &cfg);
        assert_close(&dw, &sub(&w1, &w), 1e-12);
        assert_close(&dv, &sub(&v1, &v), 1e-12);

        let (dw, dv) = enumerate(&task, &w, &v, |w, v, step| {
            gtd2(w, v, step, &cfg);
        });
        let (mut w1, mut v1) = (w.clone(), v.clone());
        problem.gtd2_sweep(&mut w1, &mut v1, &cfg);
        assert_close(&dw, &sub(&w1, &w), 1e-12);
        assert_close(&dv, &sub(&v1, &v), 1e-12);
    }

    #[test]
    fn emphatic_updates_average_to_the_expected_sweep() {
        // The second update of an episode, over all pairs of transitions that connect.
        let task = Counterexample::baird();
        let problem = task.problem();
        let w = some_weights(8, 3);
        let d = task.state_distribution();
        let all = task.transitions();
        let mut dw = vec![0.0; 8];
        for (p0, _, first) in &all {
            for (p1, s1, second) in &all {
                if task.features.rows[*s1] != first.x_next {
                    continue;
                }
                let mut learner = EmphaticTd::new();
                learner.update(&mut w.clone(), first, 1.0, 0.0, 0.99);
                let mut w1 = w.clone();
                learner.update(&mut w1, second, 1.0, 0.1, 0.99);
                axpy(&mut dw, p0 * p1 / d[*s1], &sub(&w1, &w));
            }
        }
        let mut f = vec![0.0; 7];
        problem.emphatic_sweep(&mut w.clone(), &mut f, &[1.0; 7], 0.0);
        let mut w1 = w.clone();
        problem.emphatic_sweep(&mut w1, &mut f, &[1.0; 7], 0.1);
        assert_close(&dw, &sub(&w1, &w), 1e-12);
    }

    #[test]
    fn gradient_methods_follow_the_gradient_of_the_pbe() {
        // With v at its fixed point, both expected updates are −½ ∇PBE.
        let problem = generic_problem();
        let w = [0.4, -1.1];
        let delta = problem.bellman_errors(&w);
        let v = mul(problem.fit().as_ref(), &delta);
        let h = 1e-5;
        let descent: Vec<f64> = (0..2)
            .map(|i| {
                let at = |s: f64| {
                    let mut w = w;
                    w[i] += s;
                    problem.pbe(&w)
                };
                -0.5 * (at(h) - at(-h)) / (2.0 * h)
            })
            .collect();
        let cfg = GradientTdConfig {
            alpha: 1.0,
            beta: 1.0,
            gamma: 0.9,
        };
        for sweep in [LinearProblem::gtd2_sweep, LinearProblem::tdc_sweep] {
            let (mut w1, mut v1) = (w, v.clone());
            sweep(&problem, &mut w1, &mut v1, &cfg);
            assert_close(&sub(&w1, &w), &descent, 1e-8);
            assert_close(&v1, &v, 1e-12);
        }
    }

    #[test]
    fn projection_is_a_weighted_projection() {
        let problem = generic_problem();
        let pi = problem.projection();
        assert!(relative_error(pi.as_ref(), (&pi * &pi).as_ref()) < 1e-12);
        assert!(relative_error(problem.x.as_ref(), (&pi * &problem.x).as_ref()) < 1e-12);
        // The remainder is orthogonal to the features in the weighted inner product.
        let u = [0.3, -2.0, 1.0];
        let rest = sub(&u, &mul(pi.as_ref(), &u));
        assert!(max_abs(&problem.features_times(&rest, &problem.d)) < 1e-12);
    }

    #[test]
    fn each_solution_minimizes_its_own_error() {
        let problem = generic_problem();
        let cases: [(Vec<f64>, Measure); 3] = [
            (problem.min_ve(), LinearProblem::ve),
            (problem.min_be(), LinearProblem::be),
            (problem.td_fixed_point(), LinearProblem::pbe),
        ];
        for (best, error) in &cases {
            let floor = error(&problem, best);
            for seed in 0..50 {
                let mut w = best.clone();
                axpy(&mut w, 0.1, &some_weights(2, seed));
                assert!(error(&problem, &w) > floor);
            }
        }
        assert!(problem.pbe(&cases[2].0) < 1e-20);
        // The PBE ignores only what the features cannot express, so PBE ≤ BE.
        for seed in 0..50 {
            let w = some_weights(2, seed);
            assert!(problem.pbe(&w) <= problem.be(&w) + 1e-12);
        }
        // The three really are different points here.
        assert!(max_abs(&sub(&cases[0].0, &cases[1].0)) > 0.05);
        assert!(max_abs(&sub(&cases[1].0, &cases[2].0)) > 0.05);
        assert!(max_abs(&sub(&cases[0].0, &cases[2].0)) > 0.05);
    }

    #[test]
    fn with_a_table_all_solutions_are_the_true_values() {
        let problem = Counterexample::a_split().problem();
        let truth = [0.5, 1.0, 0.0];
        assert_close(&problem.true_values(), &[0.5, 1.0, 0.0, 0.0], 1e-12);
        assert_close(&problem.min_ve(), &truth, 1e-12);
        assert_close(&problem.min_be(), &truth, 1e-12);
        assert_close(&problem.td_fixed_point(), &truth, 1e-12);
    }

    #[test]
    fn presplit_bellman_error_has_the_wrong_minimum() {
        let problem = Counterexample::a_presplit().problem();
        assert_close(problem.weighting(), &[0.25, 0.25, 0.25, 0.25, 0.0], 1e-12);
        assert_close(&problem.min_be(), &[0.5, 0.75, 0.25], 1e-12);
        assert_close(&problem.min_ve(), &[0.5, 1.0, 0.0], 1e-12);
        assert_close(&problem.td_fixed_point(), &[0.5, 1.0, 0.0], 1e-12);
    }

    /// Mean of the weights over the second half of `steps` sampled updates.
    fn learn(
        mut task: Counterexample,
        steps: usize,
        mut update: impl FnMut(&Counterexample, usize, &mut [f64], &LinearStep, &mut StdRng),
    ) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(5);
        let mut w = vec![0.0; 3];
        let mut mean = vec![0.0; 3];
        for t in 0..steps {
            let (_, s, step) = task.next_step(&mut rng);
            update(&task, s, &mut w, &step, &mut rng);
            if t >= steps / 2 {
                axpy(&mut mean, 2.0 / steps as f64, &w);
            }
        }
        mean
    }

    #[test]
    fn residual_gradients_on_the_split_problems() {
        let (alpha, steps) = (0.02, 100_000);
        let wrong = [0.5, 0.75, 0.25];
        let truth = [0.5, 1.0, 0.0];
        // The two problems produce the same data, so the naive method cannot tell.
        for task in [Counterexample::a_split(), Counterexample::a_presplit()] {
            let w = learn(task.clone(), steps, |_, _, w, step, _| {
                naive_residual_gradient(w, step, alpha, 1.0);
            });
            assert_close(&w, &wrong, 0.02);
            let w = learn(task, steps, |_, _, w, step, _| {
                semi_gradient_td(w, step, alpha, 1.0);
            });
            assert_close(&w, &truth, 0.02);
        }
        // A second sample repairs the split problem; the presplit one is deterministic,
        // so there the second sample changes nothing.
        for (task, want) in [
            (Counterexample::a_split(), truth),
            (Counterexample::a_presplit(), wrong),
        ] {
            let w = learn(task, steps, |task, s, w, step, rng| {
                let second = task.resample(s, rng);
                residual_gradient(w, step, &second, alpha, 1.0);
            });
            assert_close(&w, &want, 0.02);
        }
    }

    #[test]
    fn naive_residual_gradient_minimizes_the_squared_td_error() {
        let task = Counterexample::a_split();
        let best = task.squared_td_error(&[0.5, 0.75, 0.25]);
        // Half the steps leave A with δ = ±1/4, half leave B or C with the same size.
        assert!((best - 1.0 / 16.0).abs() < 1e-12);
        assert!(best < task.squared_td_error(&[0.5, 1.0, 0.0]));
        for seed in 0..50 {
            assert!(task.squared_td_error(&some_weights(3, seed)) > best);
        }
    }

    #[test]
    fn tsitsiklis_van_roy_growth_factor() {
        for (gamma, epsilon) in [(0.99, 0.01), (0.8, 0.0), (0.95, 0.5), (1.0, 0.25)] {
            let problem = LinearProblem::tsitsiklis_van_roy(gamma, epsilon);
            let w = problem.projected_backup(&[1.0])[0];
            assert!((w - gamma * (6.0 - 4.0 * epsilon) / 5.0).abs() < 1e-12);
            // On-policy: one visit to the first state per 1/ε visits to the second.
            let on_policy = problem.with_weighting(vec![epsilon, 1.0]);
            assert!(on_policy.projected_backup(&[1.0])[0] < 1.0);
        }
    }

    #[test]
    fn with_ratio_one_the_updates_are_td0() {
        // Semi-gradient TD on one-hot features against the tabular n-step TD, n = 1.
        let (alpha, gamma) = (0.1, 0.9);
        let mut table = vec![0.0; 21];
        n_step_td(
            &mut RandomWalk::nineteen(),
            &mut table,
            |_| 0,
            1,
            alpha,
            gamma,
            &mut StdRng::seed_from_u64(9),
        );
        let walk = |update: &mut dyn FnMut(&mut [f64], &LinearStep)| {
            let mut env = RandomWalk::nineteen();
            let map = OneHot { n_states: 21 };
            let mut w = vec![0.0; 21];
            let mut obs = env.reset(&mut StdRng::seed_from_u64(9));
            loop {
                let step = env.step(0);
                let sample = LinearStep {
                    x: map.features(&obs),
                    reward: step.reward,
                    x_next: if step.terminated {
                        FeatureVec::new()
                    } else {
                        map.features(&step.observation)
                    },
                    rho: 1.0,
                };
                update(&mut w, &sample);
                if step.done() {
                    return w;
                }
                obs = step.observation;
            }
        };
        assert!(max_abs(&table) > 0.0);
        let td = walk(&mut |w, step| {
            semi_gradient_td(w, step, alpha, gamma);
        });
        assert_close(&td, &table, 1e-15);
        // TDC without its second vector is TD(0) as well.
        let cfg = GradientTdConfig {
            alpha,
            beta: 0.0,
            gamma,
        };
        let mut v = vec![0.0; 21];
        let corrected = walk(&mut |w, step| {
            tdc(w, &mut v, step, &cfg);
        });
        assert_close(&corrected, &table, 1e-15);
    }

    #[test]
    fn on_policy_emphasis_is_the_same_for_every_state() {
        // With the stationary distribution d, f settles at d / (1 − γ): TD(0) with a
        // larger step size.
        let baird = Counterexample::baird();
        let on_policy = LinearProblem::from_mdp(
            baird.mdp(),
            baird.behavior(),
            baird.state_distribution(),
            baird.features(),
            0.5,
        );
        let mut f = vec![0.0; 7];
        for _ in 0..60 {
            on_policy.emphatic_sweep(&mut [0.0; 8], &mut f, &[1.0; 7], 0.0);
        }
        assert_close(&f, &[2.0 / 7.0; 7], 1e-12);
        let w = some_weights(8, 4);
        let (mut a, mut b) = (w.clone(), w);
        on_policy.emphatic_sweep(&mut a, &mut f, &[1.0; 7], 0.1);
        on_policy.semi_gradient_sweep(&mut b, 0.2);
        assert_close(&a, &b, 1e-12);
    }

    #[test]
    fn control_with_a_greedy_target_learns_optimal_values() {
        let mut env = GridWorld::cliff_walking();
        // The grid's observation is (row, column); turn it into a table over cells.
        let (rows, cols) = (env.rows() as f64, env.cols());
        let cells = TileCoding::new(&[(0.0, rows), (0.0, cols as f64)], &[env.rows(), cols], 1);
        let features = PerAction::new(cells, env.num_actions());
        let mut w = vec![0.0; features.dim()];
        let cfg = ControlConfig {
            episodes: 3000,
            alpha: 0.5,
            gamma: 1.0,
        };
        let mut rng = StdRng::seed_from_u64(0);
        let returns = expected_sarsa_off_policy(
            &mut env,
            &features,
            &mut w,
            |q| epsilon_greedy_probs(q, 0.2),
            |q| epsilon_greedy_probs(q, 0.0),
            &cfg,
            &mut rng,
        );
        assert_eq!(returns.len(), cfg.episodes);
        let start = env.reset(&mut rng);
        let optimal = value_iteration(&env.to_mdp(), 1.0, 1e-10, 1000);
        let best = features
            .values(&w, &start)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);
        let want = optimal.values[env.state()];
        assert!((best - want).abs() < 1e-3, "{best} vs {want}");
    }

    #[test]
    #[should_panic(expected = "step called on a finished episode")]
    fn stepping_past_the_end_panics() {
        Counterexample::a_split().step(0);
    }
}
