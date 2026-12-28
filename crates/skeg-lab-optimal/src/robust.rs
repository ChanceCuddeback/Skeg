//! Robust and risk-sensitive linear control.
//!
//! An LQR is the best controller for noise that has no memory and no intentions. This module asks
//! what happens under other disturbances, and designs for them. Everything starts from a linear
//! system with a disturbance `w`, a [`Disturbed`] system, in continuous or discrete time:
//!
//! ```text
//! ẋ = A x + B u + G w        or        x[n+1] = A x[n] + B u[n] + G w[n]
//! ```
//!
//! | Disturbance | Ask for | Name in textbooks |
//! |---|---|---|
//! | white noise | [`Disturbed::lqr`], [`Disturbed::average_cost`] | stochastic LQR, H₂ |
//! | noise with a memory, such as gusts | [`Disturbed::shaped`], then the same | LQR with a shaping filter |
//! | the worst signal of limited energy | [`Disturbed::hinf`], [`Disturbed::best_hinf`] | H∞ control, L₂ gain, a linear quadratic game |
//! | noise, but bad days count more | [`Disturbed::risk_sensitive`] | LEQG |
//!
//! All of them give a gain `K` for `u = −K x`, so on the chip each one is a
//! [`StateFeedback`](skeg::feedback::StateFeedback).
//!
//! ```
//! use skeg::nalgebra::{Matrix1, Matrix2, Vector2};
//! use skeg_lab_optimal::robust::{Cost, Disturbed};
//!
//! // A pendulum that stands on its head. Something pushes it.
//! let pendulum = Disturbed::continuous(
//!     Matrix2::new(0.0, 1.0, 9.81, 0.0),
//!     Vector2::new(0.0, 1.0),
//!     Vector2::new(0.0, 1.0),
//! );
//! let cost = Cost::new(Matrix2::identity(), Matrix1::new(1.0));
//! let lqr = pendulum.lqr(&cost)?;
//! let robust = pendulum.best_hinf(&cost, 1e-6)?;
//!
//! // The LQR is better on average, and the other one if somebody is out to get you.
//! let average = |k| pendulum.average_cost(&cost, k);
//! let worst = |k| pendulum.worst_gain(&cost, k);
//! assert!(average(&lqr.gain) < average(&robust.gain));
//! assert!(worst(&lqr.gain) > worst(&robust.gain));
//! # Ok::<(), skeg_lab_optimal::robust::NoController>(())
//! ```
//!
//! # What it cannot do
//!
//! - It says nothing about errors of `A` and `B` themselves. A small L₂ gain helps against them (the
//!   small-gain theorem), but uncertainty with a known structure needs µ-synthesis, which is not here.
//! - The state has to be measured. For sensors, see [`output_feedback`](crate::output_feedback).
//! - Limits on states and inputs are ignored. For those, see [`tube`](crate::tube).

use nalgebra::{DMatrix, SMatrix, SymmetricEigen};
use skeg_lab_control::{StateSpace, care, dlyap, hinf_norm, lyap};
use skeg_lab_core::Mat;

/// There is no such controller.
///
/// Either the inputs cannot stabilize the system, or a cost is not valid, or what was asked for is
/// more than any controller can do: a gain `γ` that is too small, or too much fear of risk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("no controller: the system cannot be stabilized, or no controller can promise that much")]
pub struct NoController;

/// What a state and an input cost: `xᵀ Q x + uᵀ R u`, per second or per step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cost<const N: usize, const M: usize> {
    /// `Q`, symmetric and without negative eigenvalues.
    pub state: SMatrix<f64, N, N>,
    /// `R`, symmetric and positive definite.
    pub input: SMatrix<f64, M, M>,
}

impl<const N: usize, const M: usize> Cost<N, M> {
    /// From `Q` and `R`.
    pub const fn new(state: SMatrix<f64, N, N>, input: SMatrix<f64, M, M>) -> Self {
        Self { state, input }
    }

    /// The same cost for a state with more elements at the end, which cost nothing.
    pub fn padded<const S: usize>(&self) -> Cost<S, M> {
        const { assert!(S >= N, "the new state must be larger") };
        let state = SMatrix::from_fn(|i, j| {
            if i < N && j < N {
                self.state[(i, j)]
            } else {
                0.0
            }
        });
        Cost::new(state, self.input)
    }

    /// `Q + Kᵀ R K`: what a state costs together with the input that `u = −K x` answers with.
    pub fn with_gain(&self, gain: &SMatrix<f64, M, N>) -> SMatrix<f64, N, N> {
        self.state + gain.transpose() * self.input * gain
    }
}

/// Whether a system flows or steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Time {
    /// `ẋ = A x + B u + G w`.
    Continuous,
    /// `x[n+1] = A x[n] + B u[n] + G w[n]`.
    Discrete,
}

/// A linear system with `N` states, `M` inputs and `W` disturbances.
///
/// If the disturbance is noise, it has unit covariance (per step) or unit density (per second), so
/// `G Gᵀ` is the covariance of what enters the state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Disturbed<const N: usize, const M: usize, const W: usize> {
    /// Which of the two equations holds.
    pub time: Time,
    /// `A`.
    pub a: SMatrix<f64, N, N>,
    /// `B`.
    pub b: SMatrix<f64, N, M>,
    /// `G`, how the disturbance enters.
    pub g: SMatrix<f64, N, W>,
}

/// A controller for noise, from [`Disturbed::lqr`] or [`Disturbed::risk_sensitive`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Regulator<const N: usize, const M: usize> {
    /// `K` of `u = −K x`.
    pub gain: SMatrix<f64, M, N>,
    /// `S`: starting from `x` costs `xᵀ S x` more than starting from 0.
    pub value: SMatrix<f64, N, N>,
    /// What the noise costs on average, per second or per step. For a risk-sensitive controller it is
    /// the average in the sense of its own cost.
    pub average_cost: f64,
}

/// A controller for the worst case, from [`Disturbed::hinf`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorstCase<const N: usize, const M: usize, const W: usize> {
    /// `K` of `u = −K x`.
    pub gain: SMatrix<f64, M, N>,
    /// `L` of `w = L x`, the most harmful answer to this controller.
    pub attack: SMatrix<f64, W, N>,
    /// `S`. The storage `xᵀ S x` proves the gain: see [`Disturbed::dissipation`].
    pub value: SMatrix<f64, N, N>,
    /// `γ`: `Σ (xᵀ Q x + uᵀ R u) ≤ γ² Σ |w|²` for every disturbance, starting from 0.
    pub gamma: f64,
}

/// A filter that turns white noise `v` into a disturbance `w` with a memory:
/// `ẇ = A w + B v` or `w[n+1] = A w[n] + B v[n]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaping<const W: usize, const V: usize> {
    /// `A`, which must be stable.
    pub a: SMatrix<f64, W, W>,
    /// `B`.
    pub b: SMatrix<f64, W, V>,
}

impl<const W: usize> Shaping<W, W> {
    /// Gusts in continuous time: `τ ẇ = −w + s v` for each element, where `s²` is the density of the
    /// noise that drives them.
    ///
    /// Their standard deviation is `s / √(2τ)`, and they forget within about `τ` seconds.
    pub fn low_pass(time_constant: f64, density: f64) -> Self {
        Self {
            a: SMatrix::identity() * (-1.0 / time_constant),
            b: SMatrix::identity() * (density.sqrt() / time_constant),
        }
    }
}

impl<const N: usize, const M: usize, const W: usize> Disturbed<N, M, W> {
    /// `ẋ = A x + B u + G w`.
    pub const fn continuous(
        a: SMatrix<f64, N, N>,
        b: SMatrix<f64, N, M>,
        g: SMatrix<f64, N, W>,
    ) -> Self {
        let time = Time::Continuous;
        Self { time, a, b, g }
    }

    /// `x[n+1] = A x[n] + B u[n] + G w[n]`.
    pub const fn discrete(
        a: SMatrix<f64, N, N>,
        b: SMatrix<f64, N, M>,
        g: SMatrix<f64, N, W>,
    ) -> Self {
        let time = Time::Discrete;
        Self { time, a, b, g }
    }

    /// The same system with a disturbance that has a memory. The new state is `(x, w)`, with `S = N + W`
    /// elements, and what disturbs it is the white noise that drives the filter.
    ///
    /// A controller for it answers to the disturbance itself, so it needs an estimate of that. An observer
    /// or a [`Kalman`](skeg::kalman::Kalman) filter for the larger system provides one.
    pub fn shaped<const S: usize, const V: usize>(
        &self,
        filter: &Shaping<W, V>,
    ) -> Disturbed<S, M, V> {
        const { assert!(S == N + W, "the new state is (x, w)") };
        let a = SMatrix::from_fn(|i, j| match (i < N, j < N) {
            (true, true) => self.a[(i, j)],
            (true, false) => self.g[(i, j - N)],
            (false, true) => 0.0,
            (false, false) => filter.a[(i - N, j - N)],
        });
        let b = SMatrix::from_fn(|i, j| if i < N { self.b[(i, j)] } else { 0.0 });
        let g = SMatrix::from_fn(|i, j| if i < N { 0.0 } else { filter.b[(i - N, j)] });
        let time = self.time;
        Disturbed { time, a, b, g }
    }

    /// The controller with the lowest average cost under white noise.
    ///
    /// It is the same as without noise. Only the cost differs, which would be 0 otherwise: noise
    /// keeps adding `tr(Gᵀ S G)`.
    ///
    /// # Errors
    ///
    /// If the inputs cannot stabilize the system, or a cost is not valid.
    pub fn lqr(&self, cost: &Cost<N, M>) -> Result<Regulator<N, M>, NoController> {
        self.risk_sensitive(cost, 0.0)
    }

    /// The controller with the lowest risk-sensitive cost (linear exponential quadratic Gaussian, LEQG):
    ///
    /// ```text
    /// (2 / θ) log E exp(θ / 2 · Σ (xᵀ Q x + uᵀ R u))    per step or second
    /// ```
    ///
    /// With `θ > 0`, bad outcomes count more than good ones, and the gain depends on the noise. `θ = 0` is
    /// the [LQR](Self::lqr), and `θ < 0` hopes for the best. It is the same controller as
    /// [`hinf`](Self::hinf) with `γ = 1 / √θ`.
    ///
    /// # Errors
    ///
    /// Like [`lqr`](Self::lqr). Also if `θ` is so large that the cost is infinite for every controller:
    /// from `1 / γ²` on, for the smallest `γ` of [`best_hinf`](Self::best_hinf).
    pub fn risk_sensitive(
        &self,
        cost: &Cost<N, M>,
        theta: f64,
    ) -> Result<Regulator<N, M>, NoController> {
        let (value, gain, _) = self.play(cost, theta)?;
        let noise = self.g.transpose() * value * self.g;
        let average_cost = match self.time {
            Time::Discrete if theta != 0.0 => {
                let left = SMatrix::<f64, W, W>::identity() - noise * theta;
                let root = left.cholesky().ok_or(NoController)?;
                -2.0 * root.l().diagonal().map(f64::ln).sum() / theta
            }
            _ => noise.trace(),
        };
        Ok(Regulator {
            gain,
            value,
            average_cost,
        })
    }

    /// The controller that keeps the gain from the disturbance to the cost below `gamma`, if there is
    /// one (H∞ control with a measured state).
    ///
    /// It is the best move in a game against a disturbance that wants to make
    /// `Σ (xᵀ Q x + uᵀ R u − γ² |w|²)` large.
    ///
    /// # Errors
    ///
    /// If no controller achieves this `gamma`.
    pub fn hinf(&self, cost: &Cost<N, M>, gamma: f64) -> Result<WorstCase<N, M, W>, NoController> {
        if gamma.is_nan() || gamma <= 0.0 {
            return Err(NoController);
        }
        let (value, gain, attack) = self.play(cost, gamma.powi(-2))?;
        Ok(WorstCase {
            gain,
            attack,
            value,
            gamma,
        })
    }

    /// The controller with the smallest gain from the disturbance to the cost, by bisection. `gamma` is at most
    /// a share `tolerance` above the smallest that is possible.
    ///
    /// The last bit is expensive: close to the limit, the gain `K` often grows a lot for next to nothing.
    /// So use a tolerance of a few percent for a real robot, and a small one only to find out the limit.
    ///
    /// # Errors
    ///
    /// If the inputs cannot stabilize the system, or a cost is not valid.
    ///
    /// # Panics
    ///
    /// If `tolerance` is not above 0.
    pub fn best_hinf(
        &self,
        cost: &Cost<N, M>,
        tolerance: f64,
    ) -> Result<WorstCase<N, M, W>, NoController> {
        assert!(tolerance > 0.0, "the tolerance must be above 0");
        // What the LQR achieves can be achieved.
        let mut high = self.worst_gain(cost, &self.lqr(cost)?.gain) * (1.0 + 1e-6);
        if high == 0.0 {
            return Err(NoController);
        }
        let mut best = self.hinf(cost, high)?;
        let mut low = 0.0;
        while high > low * (1.0 + tolerance) && high > f64::MIN_POSITIVE {
            let middle = 0.5 * (low + high);
            match self.hinf(cost, middle) {
                Ok(better) => (best, high) = (better, middle),
                Err(_) => low = middle,
            }
        }
        Ok(best)
    }

    /// `A − B K`.
    pub fn closed(&self, gain: &SMatrix<f64, M, N>) -> SMatrix<f64, N, N> {
        self.a - self.b * gain
    }

    /// The average cost per second or step of `u = −K x` under white noise. Infinite if it is not stable.
    ///
    /// (The square of the H₂ norm from the disturbance to the cost.)
    pub fn average_cost(&self, cost: &Cost<N, M>, gain: &SMatrix<f64, M, N>) -> f64 {
        self.spread(gain)
            .map_or(f64::INFINITY, |x| (cost.with_gain(gain) * x).trace())
    }

    /// The covariance of the state under white noise once it has settled, or `None` if `u = −K x` is not
    /// stable.
    pub fn spread(&self, gain: &SMatrix<f64, M, N>) -> Option<SMatrix<f64, N, N>> {
        let noise = faer(&(self.g * self.g.transpose()));
        let closed = faer(&self.closed(gain));
        match self.time {
            Time::Continuous => lyap(closed.as_ref(), noise.as_ref()),
            Time::Discrete => dlyap(closed.as_ref(), noise.as_ref()),
        }
        .ok()
        .map(|x| fixed(&x))
    }

    /// How much a disturbance can cost at most with `u = −K x`: the smallest `γ` with
    /// `Σ (xᵀ Q x + uᵀ R u) ≤ γ² Σ |w|²` for every `w`. Infinite if it is not stable.
    ///
    /// (The L₂ gain or H∞ norm from the disturbance to the cost.) It is exact up to about 9 digits, and not
    /// the largest value on a grid of frequencies.
    pub fn worst_gain(&self, cost: &Cost<N, M>, gain: &SMatrix<f64, M, N>) -> f64 {
        let closed = self.closed(gain);
        // Any C with Cᵀ C = Q + Kᵀ R K.
        let output = root(&cost.with_gain(gain));
        let none = SMatrix::<f64, N, W>::zeros();
        let [a, b, c, d] = match self.time {
            Time::Continuous => [faer(&closed), faer(&self.g), faer(&output), faer(&none)],
            Time::Discrete => {
                // z = (1 + s) / (1 − s) maps the unit circle to the imaginary axis, so the norm stays.
                let identity = SMatrix::<f64, N, N>::identity();
                let Some(inverse) = (closed + identity).try_inverse() else {
                    return f64::INFINITY;
                };
                let two = 2.0_f64.sqrt();
                [
                    faer(&(inverse * (closed - identity))),
                    faer(&(inverse * self.g * two)),
                    faer(&(output * inverse * two)),
                    faer(&-(output * inverse * self.g)),
                ]
            }
        };
        StateSpace::new(a, b, c, d)
            .and_then(|system| hinf_norm(&system))
            .unwrap_or(f64::INFINITY)
    }

    /// Checks a proof that `u = −K x` has a gain of at most `gamma`: it has if this is not positive.
    ///
    /// It is the largest eigenvalue of the quadratic form
    /// `d/dt xᵀ P x + xᵀ Q x + uᵀ R u − γ² |w|²` in `(x, w)`. If that is never positive and neither is `−P`, the
    /// storage `xᵀ P x` can only grow by what the disturbance puts in. (A dissipation inequality, or the
    /// bounded real lemma.) For a result of [`hinf`](Self::hinf), `P` is its `value`, and the answer is 0
    /// up to rounding, because the game leaves no room.
    pub fn dissipation(
        &self,
        cost: &Cost<N, M>,
        gain: &SMatrix<f64, M, N>,
        storage: &SMatrix<f64, N, N>,
        gamma: f64,
    ) -> f64 {
        let (closed, cost) = (self.closed(gain), cost.with_gain(gain));
        let (xx, xw, ww) = match self.time {
            Time::Continuous => (
                closed.transpose() * storage + storage * closed + cost,
                storage * self.g,
                SMatrix::zeros(),
            ),
            Time::Discrete => (
                closed.transpose() * storage * closed - storage + cost,
                closed.transpose() * storage * self.g,
                self.g.transpose() * storage * self.g,
            ),
        };
        let ww: SMatrix<f64, W, W> = ww - SMatrix::identity() * gamma.powi(2);
        let form = DMatrix::from_fn(N + W, N + W, |i, j| match (i < N, j < N) {
            (true, true) => xx[(i, j)],
            (true, false) => xw[(i, j - N)],
            (false, true) => xw[(j, i - N)],
            (false, false) => ww[(i - N, j - N)],
        });
        SymmetricEigen::new(form).eigenvalues.max()
    }

    /// Solves the game in which each `|w|²` costs the disturbance `1 / θ`. Gives `S`, `K` and `L`.
    #[expect(clippy::type_complexity, reason = "three matrices, used three times")]
    fn play(
        &self,
        cost: &Cost<N, M>,
        theta: f64,
    ) -> Result<(SMatrix<f64, N, N>, SMatrix<f64, M, N>, SMatrix<f64, W, N>), NoController> {
        let effort = cost.input.cholesky().ok_or(NoController)?;
        let (value, gain, attack) = match self.time {
            Time::Continuous => {
                let value = self.flow_riccati(cost, theta)?;
                let gain = effort.solve(&(self.b.transpose() * value));
                (value, gain, self.g.transpose() * value * theta)
            }
            Time::Discrete => {
                let value = self.step_riccati(cost, &effort.inverse(), theta)?;
                // The disturbance moves last, and has a best answer only if it does not pay to be infinite.
                let sg = value * self.g;
                let left = SMatrix::<f64, W, W>::identity() - self.g.transpose() * sg * theta;
                let left = left.cholesky().ok_or(NoController)?;
                let after = value + sg * left.solve(&sg.transpose()) * theta;
                let total = cost.input + self.b.transpose() * after * self.b;
                let gain = total
                    .cholesky()
                    .ok_or(NoController)?
                    .solve(&(self.b.transpose() * after * self.a));
                let attack = left.solve(&(sg.transpose() * self.closed(&gain))) * theta;
                (value, gain, attack)
            }
        };
        // Of all solutions, the right one is not negative, and the game comes to rest.
        let scale = value.amax();
        let lowest = SymmetricEigen::new(dynamic(&value)).eigenvalues.min();
        let played = self.closed(&gain) + self.g * attack;
        if lowest < -1e-9 * scale
            || !self.is_stable(&played)
            || !self.is_stable(&self.closed(&gain))
        {
            return Err(NoController);
        }
        Ok((value, gain, attack))
    }

    /// `0 = Q + Aᵀ S + S A − S (B R⁻¹ Bᵀ − θ G Gᵀ) S`.
    fn flow_riccati(
        &self,
        cost: &Cost<N, M>,
        theta: f64,
    ) -> Result<SMatrix<f64, N, N>, NoController> {
        // The disturbance is one more input, whose effort counts negative. `care` only needs `R` to have an
        // inverse, and checks its own result.
        let players = if theta == 0.0 { M } else { M + W };
        let input = Mat::from_fn(N, players, |i, j| {
            if j < M {
                self.b[(i, j)]
            } else {
                self.g[(i, j - M)]
            }
        });
        let effort = Mat::from_fn(players, players, |i, j| {
            if i < M && j < M {
                cost.input[(i, j)]
            } else if i == j {
                -1.0 / theta
            } else {
                0.0
            }
        });
        let (a, q) = (faer(&self.a), faer(&cost.state));
        let value = care(a.as_ref(), input.as_ref(), q.as_ref(), effort.as_ref());
        value.map(|x| fixed(&x)).map_err(|_| NoController)
    }

    /// `S = Q + Aᵀ S (I + (B R⁻¹ Bᵀ − θ G Gᵀ) S)⁻¹ A`.
    ///
    /// Each round covers twice as many steps as the one before (structure-preserving doubling).
    fn step_riccati(
        &self,
        cost: &Cost<N, M>,
        effort: &SMatrix<f64, M, M>,
        theta: f64,
    ) -> Result<SMatrix<f64, N, N>, NoController> {
        let identity = SMatrix::<f64, N, N>::identity();
        let start = self.b * effort * self.b.transpose() - self.g * self.g.transpose() * theta;
        let (mut ahead, mut reach, mut value) = (self.a, start, cost.state);
        for _ in 0..60 {
            let w = (identity + reach * value)
                .try_inverse()
                .ok_or(NoController)?;
            let next = symmetric(&(value + ahead.transpose() * value * w * ahead));
            reach = symmetric(&(reach + ahead * w * reach * ahead.transpose()));
            ahead = ahead * w * ahead;
            let change = (next - value).norm();
            value = next;
            if !value.norm().is_finite() || !reach.norm().is_finite() {
                return Err(NoController);
            }
            if change <= 1e-13 * value.norm() {
                break;
            }
        }
        let w = (identity + start * value)
            .try_inverse()
            .ok_or(NoController)?;
        let left = cost.state + self.a.transpose() * value * w * self.a - value;
        if left.norm() <= 1e-8 * value.norm() {
            Ok(value)
        } else {
            Err(NoController)
        }
    }

    fn is_stable(&self, a: &SMatrix<f64, N, N>) -> bool {
        dynamic(a)
            .complex_eigenvalues()
            .iter()
            .all(|l| match self.time {
                Time::Continuous => l.re < 0.0,
                Time::Discrete => l.norm() < 1.0,
            })
    }
}

/// A symmetric `C` with `C C = m`, for an `m` without negative eigenvalues.
fn root<const N: usize>(m: &SMatrix<f64, N, N>) -> SMatrix<f64, N, N> {
    let eigen = SymmetricEigen::new(dynamic(&symmetric(m)));
    let roots = eigen.eigenvalues.map(|l| l.max(0.0).sqrt());
    let half = &eigen.eigenvectors * DMatrix::from_diagonal(&roots);
    let whole = half * eigen.eigenvectors.transpose();
    SMatrix::from_fn(|i, j| whole[(i, j)])
}

fn symmetric<const N: usize>(m: &SMatrix<f64, N, N>) -> SMatrix<f64, N, N> {
    (m + m.transpose()) * 0.5
}

fn dynamic<const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> DMatrix<f64> {
    DMatrix::from_fn(R, C, |i, j| m[(i, j)])
}

/// For the functions of `skeg-lab-control`.
pub(crate) fn faer<const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> Mat {
    Mat::from_fn(R, C, |i, j| m[(i, j)])
}

/// Back from them.
pub(crate) fn fixed<const R: usize, const C: usize>(m: &Mat) -> SMatrix<f64, R, C> {
    SMatrix::from_fn(|i, j| m[(i, j)])
}

#[cfg(test)]
mod tests {
    use nalgebra::{Matrix1, Matrix2, Vector1, Vector2};

    use super::*;

    fn scalar(a: f64, b: f64, g: f64) -> [Disturbed<1, 1, 1>; 2] {
        let [a, b, g] = [a, b, g].map(Matrix1::new);
        [Disturbed::continuous(a, b, g), Disturbed::discrete(a, b, g)]
    }

    #[test]
    fn one_state_has_a_formula() {
        // 0 = q + 2 a s − (b²/r − g²/γ²) s² in continuous time.
        let (a, b, g, q, r, gamma) = (0.7, 2.0, 1.5, 3.0, 0.5, 1.2);
        let [flow, _] = scalar(a, b, g);
        let cost = Cost::new(Matrix1::new(q), Matrix1::new(r));
        let c = b * b / r - g * g / (gamma * gamma);
        let s = (a + f64::sqrt(a * a + q * c)) / c;
        let found = flow.hinf(&cost, gamma).unwrap();
        assert!((found.value[0] - s).abs() < 1e-10 * s);
        assert!((found.gain[0] - b * s / r).abs() < 1e-10);
        assert!((found.attack[0] - g * s / gamma.powi(2)).abs() < 1e-10);
    }

    #[test]
    fn the_smallest_gain_of_one_state_has_a_formula() {
        // a² + q (b²/r − g²/γ²) ≥ 0 is where the solution ends for a < 0. For a > 0 it already ends where
        // S grows without limit, at b²/r = g²/γ².
        let (b, g, q, r) = (2.0, 1.5, 3.0, 0.5_f64);
        let cost = Cost::new(Matrix1::new(q), Matrix1::new(r));
        let best = |a| scalar(a, b, g)[0].best_hinf(&cost, 1e-9).unwrap().gamma;
        let stable = g / f64::sqrt(0.49 / q + b * b / r);
        assert!((best(-0.7) / stable - 1.0).abs() < 1e-6, "{}", best(-0.7));
        let unstable = g / f64::sqrt(b * b / r);
        assert!((best(0.7) / unstable - 1.0).abs() < 1e-6, "{}", best(0.7));
    }

    #[test]
    fn the_value_proves_the_gain() {
        let a = Matrix2::new(1.0, 0.1, 0.9, 1.0);
        let b = Vector2::new(0.0, 0.1);
        let g = Matrix2::new(0.05, 0.0, 0.02, 0.1);
        let cost = Cost::new(Matrix2::identity(), Matrix1::new(0.3));
        for system in [Disturbed::discrete(a, b, g), Disturbed::continuous(a, b, g)] {
            let best = system.best_hinf(&cost, 1e-6).unwrap();
            let gamma = 1.1 * best.gamma;
            let robust = system.hinf(&cost, gamma).unwrap();
            let rest = system.dissipation(&cost, &robust.gain, &robust.value, gamma);
            assert!(rest < 1e-9 * robust.value.amax(), "{rest}");
            // The same proof fails for a smaller gain.
            assert!(system.dissipation(&cost, &robust.gain, &robust.value, 0.9 * gamma) > 1e-6);
            assert!(system.worst_gain(&cost, &robust.gain) < gamma);
            assert!(system.hinf(&cost, 0.999 * best.gamma).is_err());
        }
    }

    #[test]
    fn unreachable_systems_have_no_controller() {
        let system = Disturbed::discrete(
            Matrix2::new(1.1, 0.0, 0.0, 0.5),
            Vector2::new(0.0, 1.0),
            Vector2::new(1.0, 0.0),
        );
        let cost = Cost::new(Matrix2::identity(), Vector1::new(1.0));
        assert_eq!(system.lqr(&cost), Err(NoController));
        assert_eq!(system.best_hinf(&cost, 1e-3), Err(NoController));
        assert!(system.average_cost(&cost, &SMatrix::zeros()).is_infinite());
        assert!(system.worst_gain(&cost, &SMatrix::zeros()).is_infinite());
    }
}
