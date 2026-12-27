//! System identification, online adaptation and iterative learning control.
//!
//! The equations of a mechanism are nonlinear in its state, but linear in a few *lumped parameters*:
//!
//! ```text
//! M(q) a + C(q, v) v + friction + gravity  =  Y(q, v, a) α  =  u
//! ```
//!
//! For a pendulum, `α = (m l², b, m g l)`. [`Forces`] writes a mechanism down in this way, once, and everything here works with it:
//!
//! | You have | Use | What it minimizes |
//! |---|---|---|
//! | a recording | [`force_rows`] or [`energy_rows`], then [`fit`] | the error of the forces or of the energy, in one go |
//! | a first guess from that | [`refine`] | the error of a whole simulation |
//! | a robot that is running | [`Recursive`] | the error of the forces, forgetting old ones |
//! | a robot that must follow something meanwhile | [`Adaptive`] | nothing: it only adapts as far as the task needs it |
//! | a motion that repeats | [`Rehearsal`] | the error of the next try |
//!
//! [`Recursive`] and [`Adaptive`] need no heap, work with `f32`, and do the same work in every step, so they could run on a chip as they are.
//!
//! ```
//! use skeg::nalgebra::{Vector1, Vector3};
//! use skeg_lab_optimal::identify::{Forces, PendulumForces, fit};
//!
//! // m l² = 0.25, b = 0.1, m g l = 4.9. The torques for some motions:
//! let truth = Vector3::new(0.25, 0.1, 4.9);
//! let motions = [(0.3, 1.0, 2.0), (1.0, -2.0, 0.5), (-0.7, 0.4, -3.0), (2.0, 3.0, 1.0)];
//! let rows = motions.map(|(q, v, a)| {
//!     let [q, v, a] = [q, v, a].map(Vector1::new);
//!     let row = PendulumForces.regressor::<f64, f64>(&q, &v, &v, &a);
//!     (row, row * truth)
//! });
//! let found = fit(&rows).expect("four motions tell three numbers");
//! assert!((found.parameters - truth).amax() < 1e-12);
//! ```
//!
//! # What can go wrong
//!
//! - **The motion has to show it.** At rest, no recording tells the friction. [`Fit::condition`] is large then, and
//!   [`Fit::deviation`] says which parameters are uncertain.
//! - **Noise in positions biases [`fit`]**, because the noise is also in `Y`. Smooth first with [`derivatives`], use
//!   [`energy_rows`], which need no acceleration, and finish with [`refine`], which has no such bias.
//! - Lumped parameters are all that the motion depends on. The single masses and lengths behind them often cannot be told apart.
//!
//! Linear models without known structure are in `skeg-lab-sysid`.

use nalgebra::{ComplexField, DMatrix, DVector, RowSVector, SMatrix, SVector};

use skeg::{
    Controller, Elapsed, nalgebra,
    optimize::{Number, Slope},
    real::{Real, all_finite, real, symmetric},
};

use crate::{
    System,
    systems::{jacobian, varying},
};

/// The equations of a mechanism with `D` joints, written as a matrix times its `P` lumped parameters.
pub trait Forces<const D: usize, const P: usize> {
    /// `Y`, with `Y α = M(q) a + C(q, v) r + friction · r + gravity(q)`.
    ///
    /// `r` is a velocity as well, and the same as `v` for the real motion. [`Adaptive`] needs them apart. `C` must be the choice
    /// for which `Ṁ − 2 C` is antisymmetric.
    fn regressor<S: Real, T: Number<S>>(
        &self,
        q: &SVector<T, D>,
        v: &SVector<T, D>,
        r: &SVector<T, D>,
        a: &SVector<T, D>,
    ) -> SMatrix<T, D, P>;

    /// The energy, as a row times the parameters.
    fn energy(&self, q: &SVector<f64, D>, v: &SVector<f64, D>) -> RowSVector<f64, P>;

    /// The power that friction takes, as a row times the parameters.
    fn friction(&self, v: &SVector<f64, D>) -> RowSVector<f64, P>;

    /// The acceleration for a force on each joint.
    fn accelerations<S: Real, T: Number<S>>(
        &self,
        parameters: &SVector<T, P>,
        q: &SVector<T, D>,
        v: &SVector<T, D>,
        u: &SVector<T, D>,
    ) -> SVector<T, D> {
        let none = SVector::<T, D>::from_element(T::zero());
        let force = |v: &SVector<T, D>, a: &SVector<T, D>| {
            let y = self.regressor::<S, T>(q, v, v, a);
            SVector::<T, D>::from_fn(|i, _| {
                (0..P).fold(T::zero(), |sum, j| sum + y[(i, j)] * parameters[j])
            })
        };
        let rest = force(&none, &none);
        let mut right = u - force(v, &none);
        let mut mass = SMatrix::<T, D, D>::from_element(T::zero());
        for i in 0..D {
            let mut unit = none;
            unit[i] = T::one();
            mass.set_column(i, &(force(&none, &unit) - rest));
        }
        // Gauss without swapping rows, which is safe for a mass matrix.
        for i in 0..D {
            for j in i + 1..D {
                let factor = mass[(j, i)] / mass[(i, i)];
                for k in i..D {
                    let above = mass[(i, k)];
                    mass[(j, k)] -= factor * above;
                }
                let above = right[i];
                right[j] -= factor * above;
            }
        }
        for i in (0..D).rev() {
            for k in i + 1..D {
                let below = right[k];
                right[i] -= mass[(i, k)] * below;
            }
            right[i] /= mass[(i, i)];
        }
        right
    }
}

/// A pendulum with a motor. Its parameters are `m l²`, the damping `b`, and `m g l`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PendulumForces;

impl Forces<1, 3> for PendulumForces {
    fn regressor<S: Real, T: Number<S>>(
        &self,
        q: &SVector<T, 1>,
        _: &SVector<T, 1>,
        r: &SVector<T, 1>,
        a: &SVector<T, 1>,
    ) -> SMatrix<T, 1, 3> {
        SMatrix::<T, 1, 3>::new(a[0], r[0], q[0].sin())
    }

    fn energy(&self, q: &SVector<f64, 1>, v: &SVector<f64, 1>) -> RowSVector<f64, 3> {
        RowSVector::<f64, 3>::new(0.5 * v[0] * v[0], 0.0, -q[0].cos())
    }

    fn friction(&self, v: &SVector<f64, 1>) -> RowSVector<f64, 3> {
        RowSVector::<f64, 3>::new(0.0, v[0] * v[0], 0.0)
    }
}

/// A cart with a pole, joints `(x, θ)`. Its parameters are `m_cart + m_pole`, `m_pole l` and `m_pole l²`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPoleForces {
    /// Gravity in m/s², which has to be known: otherwise nothing fixes the unit of mass of the unforced pole.
    pub gravity: f64,
}

impl Default for CartPoleForces {
    fn default() -> Self {
        Self { gravity: 9.81 }
    }
}

impl Forces<2, 3> for CartPoleForces {
    fn regressor<S: Real, T: Number<S>>(
        &self,
        q: &SVector<T, 2>,
        v: &SVector<T, 2>,
        r: &SVector<T, 2>,
        a: &SVector<T, 2>,
    ) -> SMatrix<T, 2, 3> {
        let (sin, cos) = q[1].sin_cos();
        let zero = T::zero();
        SMatrix::<T, 2, 3>::new(
            a[0],
            cos * a[1] - sin * v[1] * r[1],
            zero,
            zero,
            cos * a[0] + sin * real::<S>(self.gravity),
            a[1],
        )
    }

    fn energy(&self, q: &SVector<f64, 2>, v: &SVector<f64, 2>) -> RowSVector<f64, 3> {
        let (_, cos) = f64::sin_cos(q[1]);
        RowSVector::<f64, 3>::new(
            0.5 * v[0] * v[0],
            v[0] * v[1] * cos - self.gravity * cos,
            0.5 * v[1] * v[1],
        )
    }

    fn friction(&self, _: &SVector<f64, 2>) -> RowSVector<f64, 3> {
        RowSVector::zeros()
    }
}

/// Two links with a motor at each joint: the arm behind [`Acrobot`](crate::systems::Acrobot).
///
/// With the names from there, the parameters are `I₁ + m₁ c₁² + m₂ l²`, `I₂ + m₂ c₂²`, `m₂ l c₂`, `g (m₁ c₁ + m₂ l)`, `g m₂ c₂` and the two
/// dampings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TwoLinkForces;

impl TwoLinkForces {
    /// The parameters of an arm.
    pub fn parameters(arm: &crate::systems::Acrobot) -> SVector<f64, 7> {
        let ([m1, m2], [c1, c2], l) = (arm.mass, arm.center, arm.length);
        SVector::<f64, 7>::from([
            arm.inertia[0] + m1 * c1 * c1 + m2 * l * l,
            arm.inertia[1] + m2 * c2 * c2,
            m2 * l * c2,
            arm.gravity * (m1 * c1 + m2 * l),
            arm.gravity * m2 * c2,
            arm.damping[0],
            arm.damping[1],
        ])
    }
}

impl Forces<2, 7> for TwoLinkForces {
    fn regressor<S: Real, T: Number<S>>(
        &self,
        q: &SVector<T, 2>,
        v: &SVector<T, 2>,
        r: &SVector<T, 2>,
        a: &SVector<T, 2>,
    ) -> SMatrix<T, 2, 7> {
        let ((s1, _), (s2, c2), (s12, _)) =
            (q[0].sin_cos(), q[1].sin_cos(), (q[0] + q[1]).sin_cos());
        let zero = T::zero();
        let both = a[0] + a[1];
        let first = c2 * (a[0] + both) - s2 * (v[1] * r[0] + (v[0] + v[1]) * r[1]);
        let second = c2 * a[0] + s2 * v[0] * r[0];
        SMatrix::<T, 2, 7>::from_row_slice(&[
            a[0], both, first, s1, s12, r[0], zero, //
            zero, both, second, zero, s12, zero, r[1],
        ])
    }

    fn energy(&self, q: &SVector<f64, 2>, v: &SVector<f64, 2>) -> RowSVector<f64, 7> {
        let both = v[0] + v[1];
        RowSVector::<f64, 7>::from([
            0.5 * v[0] * v[0],
            0.5 * both * both,
            q[1].cos() * v[0] * both,
            -q[0].cos(),
            -(q[0] + q[1]).cos(),
            0.0,
            0.0,
        ])
    }

    fn friction(&self, v: &SVector<f64, 2>) -> RowSVector<f64, 7> {
        RowSVector::<f64, 7>::from([0.0, 0.0, 0.0, 0.0, 0.0, v[0] * v[0], v[1] * v[1]])
    }
}

/// What a mechanism did, at equal intervals.
#[derive(Clone, Debug, PartialEq)]
pub struct Record<const D: usize> {
    /// Seconds between two samples.
    pub dt: f64,
    /// Measured positions.
    pub q: Vec<SVector<f64, D>>,
    /// Measured velocities.
    pub v: Vec<SVector<f64, D>>,
    /// The force on each joint, held constant from each sample to the next.
    pub u: Vec<SVector<f64, D>>,
}

/// Smooths samples that are `dt` apart, and gives them with their first and second derivatives.
///
/// It fits a polynomial of degree `degree` to each sample and its `reach` neighbors on both sides (Savitzky and Golay). It looks ahead, so
/// it adds no delay, but only works on a recording. The first and last `reach` samples are left out.
///
/// # Panics
///
/// If the polynomial needs more samples than there are in a window, or has a degree below 2.
#[expect(clippy::type_complexity, reason = "three lists of the same kind")]
pub fn derivatives<const D: usize>(
    samples: &[SVector<f64, D>],
    dt: f64,
    reach: usize,
    degree: usize,
) -> (
    Vec<SVector<f64, D>>,
    Vec<SVector<f64, D>>,
    Vec<SVector<f64, D>>,
) {
    let window = 2 * reach + 1;
    assert!(degree >= 2 && degree < window, "the window is too short");
    // Times from −1 to 1, so that the powers stay of the same size.
    let unit = reach as f64;
    let powers = DMatrix::from_fn(window, degree + 1, |i, j| {
        std::iter::repeat_n((i as f64 - unit) / unit, j).product::<f64>()
    });
    let weights = powers
        .svd(true, true)
        .pseudo_inverse(1e-14)
        .expect("both sides were computed");
    let filter = |row: usize, scale: f64| {
        samples
            .windows(window)
            .map(|near| {
                near.iter()
                    .enumerate()
                    .map(|(i, x)| x * (weights[(row, i)] * scale))
                    .sum()
            })
            .collect()
    };
    let h = unit * dt;
    (filter(0, 1.0), filter(1, 1.0 / h), filter(2, 2.0 / (h * h)))
}

/// One equation for [`fit`] from each sample of a recording: the force that its motion needs.
///
/// Positions and velocities are smoothed with [`derivatives`], and accelerations come from the velocities. The same filter also goes over
/// the products of the matrix and over the forces, so what it takes away is missing on both sides.
///
/// # Panics
///
/// If the lengths differ, or like [`derivatives`].
pub fn force_rows<const D: usize, const P: usize>(
    mechanism: &impl Forces<D, P>,
    record: &Record<D>,
    reach: usize,
) -> Vec<(SMatrix<f64, D, P>, SVector<f64, D>)> {
    record.check();
    let (q, _, _) = derivatives(&record.q, record.dt, reach, 3);
    let (v, a, _) = derivatives(&record.v, record.dt, reach, 3);
    // Each force lasts from one sample to the next, so at a sample it is between two of them.
    let middle: Vec<_> = (0..record.u.len())
        .map(|k| (record.u[k] + record.u[k.saturating_sub(1)]) * 0.5)
        .collect();
    let (u, _, _) = derivatives(&middle, record.dt, reach, 3);
    (0..q.len())
        .map(|k| {
            let y = mechanism.regressor::<f64, f64>(&q[k], &v[k], &v[k], &a[k]);
            (y, u[k])
        })
        .collect()
}

/// One equation for [`fit`] from each stretch of `stretch` samples: the energy at its end is that at its start, plus the work of the
/// forces, minus friction.
///
/// It needs no acceleration, which is the noisiest part of a recording.
///
/// # Panics
///
/// If the lengths differ, or `stretch` is 0.
pub fn energy_rows<const D: usize, const P: usize>(
    mechanism: &impl Forces<D, P>,
    record: &Record<D>,
    stretch: usize,
) -> Vec<(RowSVector<f64, P>, SVector<f64, 1>)> {
    record.check();
    assert!(stretch > 0, "a stretch must have a length");
    (0..record.q.len().saturating_sub(stretch))
        .map(|from| {
            let to = from + stretch;
            let mut row = mechanism.energy(&record.q[to], &record.v[to])
                - mechanism.energy(&record.q[from], &record.v[from]);
            let mut work = 0.0;
            for k in from..to {
                let (v, next) = (&record.v[k], &record.v[k + 1]);
                row += (mechanism.friction(v) + mechanism.friction(next)) * (0.5 * record.dt);
                // Force times way is exact, because the force does not change on the way.
                work += record.u[k].dot(&(record.q[k + 1] - record.q[k]));
            }
            (row, SVector::<f64, 1>::new(work))
        })
        .collect()
}

impl<const D: usize> Record<D> {
    fn check(&self) {
        assert!(
            self.q.len() == self.v.len() && self.q.len() == self.u.len(),
            "one position, velocity and force for each sample"
        );
    }
}

/// Parameters from [`fit`] or [`refine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit<const P: usize> {
    /// The parameters.
    pub parameters: SVector<f64, P>,
    /// The standard deviation of each one, estimated from what is left over. It is honest only if the leftovers are independent noise.
    pub deviation: SVector<f64, P>,
    /// How much harder the least visible combination of parameters is to see than the most visible one. Around 1 is
    /// good, and 1000 means that the motion does not tell.
    pub condition: f64,
    /// The root mean square of what is left over.
    pub residual: f64,
}

/// The parameters with the smallest squared error of `Y α = u` over all rows. `None` if the rows do not tell all of them.
pub fn fit<const R: usize, const P: usize>(
    rows: &[(SMatrix<f64, R, P>, SVector<f64, R>)],
) -> Option<Fit<P>> {
    let count = rows.len() * R;
    if count < P {
        return None;
    }
    let y = DMatrix::from_fn(count, P, |i, j| rows[i / R].0[(i % R, j)]);
    let u = DVector::from_fn(count, |i, _| rows[i / R].1[i % R]);
    let svd = y.clone().svd(true, true);
    let (most, least) = (svd.singular_values.max(), svd.singular_values.min());
    if least.is_nan() || least <= 1e-12 * most {
        return None;
    }
    let x = svd.solve(&u, 0.0).ok()?;
    let left = (&y * &x - u).norm_squared();
    let variance = left / (count - P).max(1) as f64;
    let vectors = svd.v_t?;
    let deviation = SVector::from_fn(|j, _| {
        let sum: f64 = (0..P)
            .map(|k| (vectors[(k, j)] / svd.singular_values[k]).powi(2))
            .sum();
        (variance * sum).sqrt()
    });
    Some(Fit {
        parameters: SVector::from_fn(|i, _| x[i]),
        deviation,
        condition: most / least,
        residual: (left / count as f64).sqrt(),
    })
}

/// Positions in the first column, and velocities in the second.
type Pair<T, const D: usize> = SMatrix<T, D, 2>;

/// Finds the parameters with which a simulation stays closest to the recordings (simulation error, Gauss–Newton with exact slopes).
///
/// Each recording also gets its own best start, because the first sample is as noisy as all others. `noise` is the standard deviation of the
/// sensors: of each position, and of each velocity. If it is right and Gaussian, no other method gets more out of
/// the data, and [`Fit::residual`] comes out as about 1.
///
/// **Cut long recordings into short ones**, of a second or so. Small errors grow along the way, and for a long recording of something unstable
/// the way to the best parameters is full of dead ends. Start from the result of [`fit`]. `None` if the first guess does not lead
/// to a finite simulation, or if the recordings do not tell all parameters.
///
/// # Panics
///
/// If the lengths of a recording differ.
pub fn refine<const D: usize, const P: usize>(
    mechanism: &impl Forces<D, P>,
    records: &[Record<D>],
    guess: &SVector<f64, P>,
    noise: (f64, f64),
) -> Option<Fit<P>> {
    records.iter().for_each(Record::check);
    let weights = [1.0 / noise.0, 1.0 / noise.1];
    let mut parameters = *guess;
    let mut starts: Vec<Pair<f64, D>> = records
        .iter()
        .map(|r| Pair::from_fn(|i, j| if j == 0 { r.q[0][i] } else { r.v[0][i] }))
        .collect();
    let count = records.iter().map(|r| r.q.len()).sum::<usize>() * 2 * D;
    let cost = |parameters: &SVector<f64, P>, starts: &[Pair<f64, D>]| {
        let costs = records.iter().zip(starts);
        costs
            .map(|(r, start)| {
                let path = simulate::<f64, D, P>(mechanism, parameters, *start, r);
                misses(&path, r, weights).norm_squared()
            })
            .sum::<f64>()
    };
    let mut now = cost(&parameters, &starts);
    let mut caution = 1e-6;
    for _ in 0..100 {
        // The starts only matter for their own recording, so they are eliminated there.
        let mut whole = DMatrix::<f64>::zeros(P, P);
        let mut right = DVector::<f64>::zeros(P);
        let mut parts = Vec::with_capacity(records.len());
        for (r, start) in records.iter().zip(&starts) {
            let (left, jp, js) = slopes(mechanism, &parameters, start, r, weights);
            let mut ss = js.tr_mul(&js);
            for i in 0..2 * D {
                ss[(i, i)] *= 1.0 + caution;
            }
            let root = ss.cholesky()?;
            let sp = js.tr_mul(&jp);
            let s = js.tr_mul(&left);
            let (from_p, alone) = (root.solve(&sp), root.solve(&s));
            whole += jp.tr_mul(&jp) - sp.tr_mul(&from_p);
            right += jp.tr_mul(&left) - sp.tr_mul(&alone);
            parts.push((from_p, alone));
        }
        let exact = whole.clone();
        for i in 0..P {
            whole[(i, i)] *= 1.0 + caution;
        }
        let step = -whole.cholesky()?.solve(&right);
        let next = parameters + SVector::from_fn(|i, _| step[i]);
        let moved: Vec<_> = starts
            .iter()
            .zip(&parts)
            .map(|(start, (from_p, alone))| {
                let change = -(from_p * &step + alone);
                start + Pair::from_fn(|i, j| change[i + j * D])
            })
            .collect();
        let after = cost(&next, &moved);
        let is_done = step
            .iter()
            .zip(parameters.iter())
            .all(|(s, p)| s.abs() < 1e-10 * (1e-3 + p.abs()));
        if after <= now {
            (parameters, starts, now) = (next, moved, after);
            caution = f64::max(caution * 0.1, 1e-12);
        } else {
            caution *= 10.0;
        }
        if is_done || caution > 1e10 {
            let inverse = exact.clone().cholesky()?.inverse();
            let values = exact.symmetric_eigenvalues();
            let used = P + 2 * D * records.len();
            let variance = now / count.saturating_sub(used).max(1) as f64;
            return Some(Fit {
                parameters,
                deviation: SVector::from_fn(|i, _| (inverse[(i, i)] * variance).sqrt()),
                condition: (values.max() / values.min()).sqrt(),
                residual: variance.sqrt(),
            });
        }
    }
    None
}

/// The states at the samples of a recording, from a start and with its forces.
fn simulate<T: Number<f64>, const D: usize, const P: usize>(
    mechanism: &impl Forces<D, P>,
    parameters: &SVector<T, P>,
    start: Pair<T, D>,
    record: &Record<D>,
) -> Vec<Pair<T, D>> {
    let mut path = Vec::with_capacity(record.q.len());
    let mut x = start;
    path.push(x);
    let dt = record.dt;
    for u in &record.u[..record.u.len() - 1] {
        let u = u.map(T::from);
        let rates = |x: &Pair<T, D>| {
            let (q, v) = (x.column(0).into_owned(), x.column(1).into_owned());
            let a = mechanism.accelerations::<f64, T>(parameters, &q, &v, &u);
            Pair::<T, D>::from_columns(&[v, a])
        };
        let times = |x: Pair<T, D>, factor: f64| x.map(|x| x * factor);
        let k1 = rates(&x);
        let k2 = rates(&(x + times(k1, 0.5 * dt)));
        let k3 = rates(&(x + times(k2, 0.5 * dt)));
        let k4 = rates(&(x + times(k3, dt)));
        x += times(k1 + times(k2 + k3, 2.0) + k4, dt / 6.0);
        path.push(x);
    }
    path
}

/// The weighted differences to a recording, one after the other.
fn misses<const D: usize>(path: &[Pair<f64, D>], r: &Record<D>, w: [f64; 2]) -> DVector<f64> {
    DVector::from_iterator(
        path.len() * 2 * D,
        path.iter().enumerate().flat_map(|(k, x)| {
            let off = [x.column(0) - r.q[k], x.column(1) - r.v[k]];
            (0..2 * D).map(move |i| off[i / D][i % D] * w[i / D])
        }),
    )
}

/// The differences, and how they change with the parameters and with the start.
fn slopes<const D: usize, const P: usize>(
    mechanism: &impl Forces<D, P>,
    parameters: &SVector<f64, P>,
    start: &Pair<f64, D>,
    record: &Record<D>,
    weights: [f64; 2],
) -> (DVector<f64>, DMatrix<f64>, DMatrix<f64>) {
    let rows = record.q.len() * 2 * D;
    let known = start.map(Slope::<f64, P>::from);
    let path = simulate(mechanism, &varying(parameters), known, record);
    let by_parameter = DMatrix::from_fn(rows, P, |i, j| {
        let (k, i) = (i / (2 * D), i % (2 * D));
        path[k][(i % D, i / D)].slopes[j] * weights[i / D]
    });
    let plain: Vec<_> = path.iter().map(|x| x.map(|x| x.value)).collect();
    let mut by_start = DMatrix::zeros(rows, 2 * D);
    let known = parameters.map(Slope::<f64, D>::from);
    for column in 0..2 {
        // First as if only the positions varied, and then the velocities.
        let mut from = start.map(Slope::<f64, D>::from);
        from.set_column(column, &varying(&start.column(column).into_owned()));
        for (k, x) in simulate(mechanism, &known, from, record).iter().enumerate() {
            for i in 0..2 * D {
                for j in 0..D {
                    by_start[(k * 2 * D + i, column * D + j)] =
                        x[(i % D, i / D)].slopes[j] * weights[i / D];
                }
            }
        }
    }
    (misses(&plain, record, weights), by_parameter, by_start)
}

/// Least squares that takes one equation after the other, and slowly forgets old ones (recursive least squares).
///
/// Each one costs a fixed amount of work, about `4 P²` products. If nothing new comes in, it stops forgetting before it knows nothing at all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recursive<T, const P: usize> {
    parameters: SVector<T, P>,
    /// A square root of the covariance (Potter). Rounding can then not make a variance negative, which it does
    /// with the textbook formula in `f32`.
    root: SMatrix<T, P, P>,
    keep: T,
    most: T,
}

impl<T: Real, const P: usize> Recursive<T, P> {
    /// Starts from a guess, and `doubt`, the variance of each of its elements relative to that of one equation.
    ///
    /// `memory` is the number of equations after which one counts only a third.
    ///
    /// # Panics
    ///
    /// If `doubt` is not above 0, or `memory` is not above 1.
    pub fn new(guess: SVector<T, P>, doubt: SVector<T, P>, memory: T) -> Self {
        assert!(
            doubt.iter().all(|d| *d > T::zero()),
            "doubt must be above 0"
        );
        assert!(memory > T::one(), "memory must be above 1");
        Self {
            parameters: guess,
            root: SMatrix::from_diagonal(&doubt.map(ComplexField::sqrt)),
            keep: T::one() - T::one() / memory,
            most: doubt.sum(),
        }
    }

    /// The present estimate.
    pub const fn parameters(&self) -> &SVector<T, P> {
        &self.parameters
    }

    /// The covariance of the estimate, relative to the variance of one equation.
    pub fn doubt(&self) -> SMatrix<T, P, P> {
        self.root * self.root.transpose()
    }

    /// Takes in `row · α = value`. Returns how far off its prediction was, or `None` for numbers that make no sense, which change nothing.
    pub fn update(&mut self, row: &RowSVector<T, P>, value: T) -> Option<T> {
        let off = value - (row * self.parameters)[0];
        let seen = self.root.transpose() * row.transpose();
        let total = self.keep + seen.norm_squared();
        let gain = self.root * seen / total;
        let parameters = self.parameters + gain * off;
        // root (1 − share · seen seenᵀ) is a root of the new covariance.
        let share = T::one() / (T::one() + ComplexField::sqrt(self.keep / total));
        let kept = self.root - gain * share * seen.transpose();
        let older = kept / ComplexField::sqrt(self.keep);
        // Without news, dividing again and again would let it grow without limit.
        let root = if older.norm_squared() <= self.most {
            older
        } else {
            kept
        };
        if !all_finite(&parameters) || !all_finite(&root) {
            return None;
        }
        (self.parameters, self.root) = (parameters, root);
        Some(off)
    }
}

/// Where a mechanism is, and where it should be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tracking<T, const D: usize> {
    /// The position.
    pub q: SVector<T, D>,
    /// The velocity.
    pub v: SVector<T, D>,
    /// The wanted position.
    pub wanted_q: SVector<T, D>,
    /// The wanted velocity.
    pub wanted_v: SVector<T, D>,
    /// The wanted acceleration.
    pub wanted_a: SVector<T, D>,
}

/// A controller that follows a motion without knowing masses or friction, and learns what it needs on the way (Slotine and Li, 1987).
///
/// ```text
/// r = wanted v + Λ (wanted q − q)       the velocity that leads back
/// s = v − r                             how far off that is
/// u = Y(q, v, r, ṙ) α − K s             the forces for it, with the present parameters
/// α' = −Γ Yᵀ s                          which change to explain the error
/// ```
///
/// The tracking error goes to 0, whatever the true parameters are. **The parameters need not become right:** they stop as soon as the task works.
/// For that, the wanted motion has to show all of them.
///
/// Each joint needs its own motor, so it is not for a cart-pole or an acrobot. The proof is about continuous time and
/// perfect sensors. With noise or a slow loop, a small error remains, and a motion that does not show all parameters lets them
/// drift, in the worst case to a negative mass. So set [limits](Self::with_limits).
///
/// It needs no heap, and a step is one evaluation of `Y` and two products with it.
#[derive(Clone, Copy, Debug)]
pub struct Adaptive<T, F, const D: usize, const P: usize> {
    mechanism: F,
    parameters: SVector<T, P>,
    low: SVector<T, P>,
    high: SVector<T, P>,
    lead: T,
    damping: SVector<T, D>,
    rate: SVector<T, P>,
}

impl<T: Real, F: Forces<D, P>, const D: usize, const P: usize> Adaptive<T, F, D, P> {
    /// Starts from a guess of the parameters. `lead` is `Λ` in 1/s, `damping` the diagonal of `K`, and `rate` that of `Γ`.
    pub fn new(
        mechanism: F,
        guess: SVector<T, P>,
        lead: T,
        damping: SVector<T, D>,
        rate: SVector<T, P>,
    ) -> Self {
        // Larger than anything, also for `f32`.
        let most = real::<T>(1e30);
        Self {
            mechanism,
            parameters: guess,
            low: SVector::repeat(-most),
            high: SVector::repeat(most),
            lead,
            damping,
            rate,
        }
    }

    /// Keeps each parameter within what is possible, such as masses above 0. That does not harm the proof.
    ///
    /// # Panics
    ///
    /// If a lower limit is above the upper one.
    #[must_use]
    pub fn with_limits(mut self, low: SVector<T, P>, high: SVector<T, P>) -> Self {
        assert!(
            low.iter().zip(high.iter()).all(|(l, h)| l <= h),
            "limits are swapped"
        );
        (self.low, self.high) = (low, high);
        self
    }

    /// What it believes at present.
    pub const fn parameters(&self) -> &SVector<T, P> {
        &self.parameters
    }
}

impl<T: Real, F: Forces<D, P>, const D: usize, const P: usize> Controller for Adaptive<T, F, D, P> {
    type Scalar = T;
    type Input = Tracking<T, D>;
    type Output = SVector<T, D>;
    type State = SVector<T, P>;

    fn step(&mut self, input: &Tracking<T, D>, time: Elapsed<T>) -> Option<SVector<T, D>> {
        if !time.is_valid() {
            return None;
        }
        let r = input.wanted_v + (input.wanted_q - input.q) * self.lead;
        let r_rate = input.wanted_a + (input.wanted_v - input.v) * self.lead;
        let s = input.v - r;
        let y = self
            .mechanism
            .regressor::<T, T>(&input.q, &input.v, &r, &r_rate);
        let change = (y.transpose() * s).component_mul(&self.rate) * time.since_last;
        let mut parameters = self.parameters - change;
        for (x, (low, high)) in parameters
            .iter_mut()
            .zip(self.low.iter().zip(self.high.iter()))
        {
            *x = if *x < *low {
                *low
            } else if *x > *high {
                *high
            } else {
                *x
            };
        }
        let command = y * parameters - s.component_mul(&self.damping);
        if !all_finite(&parameters) || !all_finite(&command) {
            return None;
        }
        self.parameters = parameters;
        Some(command)
    }

    fn state(&self) -> SVector<T, P> {
        self.parameters
    }

    fn restore(&mut self, state: SVector<T, P>) {
        self.parameters = state;
    }
}

/// Makes a motion that repeats better from one try to the next (model-based iterative learning control).
///
/// After each try, it asks the model how to change the inputs to remove the error that was *measured*. The model only has to get the
/// direction about right: its errors slow the learning down, but do not limit how good it gets, unlike for a plan that is made
/// with the model alone.
///
/// It learns only what repeats. Noise that differs each time goes into the inputs, the more the smaller
/// [`change`](Self::change) is.
#[derive(Clone, Debug, PartialEq)]
pub struct Rehearsal<const N: usize, const M: usize> {
    /// The wanted states, one more than there are inputs. They should be possible for the real system.
    pub wanted: Vec<SVector<f64, N>>,
    /// What an error of the state costs in each step.
    pub error: SMatrix<f64, N, N>,
    /// What it costs to change an input from one try to the next. Not to have one: so it does not
    /// bias the result, but only makes the learning careful.
    pub change: SMatrix<f64, M, M>,
    /// Length of a step in seconds, with a constant input.
    pub dt: f64,
}

impl<const N: usize, const M: usize> Rehearsal<N, M> {
    /// The inputs for the next try, from the inputs of the last one and the states that they really led to.
    ///
    /// `None` if the numbers make no sense, or `change` is not positive definite.
    ///
    /// # Panics
    ///
    /// If the number of states or inputs does not match [`wanted`](Self::wanted).
    pub fn improve(
        &self,
        model: &impl System<N, M>,
        states: &[SVector<f64, N>],
        inputs: &[SVector<f64, M>],
    ) -> Option<Vec<SVector<f64, M>>> {
        let last = inputs.len();
        assert!(
            states.len() == last + 1 && self.wanted.len() == last + 1,
            "one more state than inputs"
        );
        // How the model reacts close to what really happened.
        let slopes: Vec<_> = states
            .iter()
            .zip(inputs)
            .map(|(x, u)| {
                let step = |x: &SVector<Slope<f64, N>, N>| {
                    let u = u.map(Slope::from);
                    skeg::sim::rk4(|x| model.rates::<f64, _>(x, &u), x, self.dt)
                };
                let a = jacobian(&step(&varying(x)));
                let u = varying(u);
                let x = x.map(Slope::from);
                let b = jacobian(&skeg::sim::rk4(
                    |x| model.rates::<f64, Slope<f64, M>>(x, &u),
                    &x,
                    self.dt,
                ));
                (a, b)
            })
            .collect();
        // The change of the inputs is an LQR problem: δx[n+1] = A δx[n] + B δu[n], starting from 0, to bring x + δx to where it should be.
        let mut value = self.error;
        let mut slope = self.error * (states[last] - self.wanted[last]);
        let mut laws = Vec::with_capacity(last);
        for (k, (a, b)) in slopes.iter().enumerate().rev() {
            let root = (self.change + b.transpose() * value * b).cholesky()?;
            let gain = root.solve(&(b.transpose() * value * a));
            let push = root.solve(&(b.transpose() * slope));
            slope = a.transpose() * slope - gain.transpose() * (b.transpose() * slope)
                + self.error * (states[k] - self.wanted[k]);
            value = symmetric(self.error + a.transpose() * value * (a - b * gain));
            laws.push((gain, push));
        }
        let mut change = SVector::<f64, N>::zeros();
        let next: Vec<_> = laws
            .iter()
            .rev()
            .zip(&slopes)
            .zip(inputs)
            .map(|(((gain, push), (a, b)), u)| {
                let more = -(gain * change + push);
                change = a * change + b * more;
                u + more
            })
            .collect();
        next.iter().all(all_finite).then_some(next)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Vector1, Vector2, Vector3, Vector4};

    use super::*;
    use crate::systems::{Acrobot, CartPole, Pendulum};

    #[test]
    fn mechanisms_move_like_the_models() {
        let (q, v) = (Vector2::new(0.4, -1.1), Vector2::new(1.3, -2.0));
        let x = Vector4::new(q[0], q[1], v[0], v[1]);
        let arm = Acrobot::default();
        let a = TwoLinkForces.accelerations::<f64, f64>(
            &TwoLinkForces::parameters(&arm),
            &q,
            &v,
            &Vector2::new(0.0, 1.5),
        );
        let rates = arm.f(&x, &Vector1::new(1.5));
        assert!((a - Vector2::new(rates[2], rates[3])).amax() < 1e-12);

        let force = CartPoleForces::default();
        let lumped = Vector3::new(11.0, 0.5, 0.25);
        let a = force.accelerations::<f64, f64>(&lumped, &q, &v, &Vector2::new(1.5, 0.0));
        let rates = CartPole::default().f(&x, &Vector1::new(1.5));
        assert!((a - Vector2::new(rates[2], rates[3])).amax() < 1e-12);

        let (q, v) = (Vector1::new(0.4), Vector1::new(-2.0));
        let lumped = Vector3::new(0.25, 0.1, 4.905);
        let a = PendulumForces.accelerations::<f64, f64>(&lumped, &q, &v, &Vector1::new(1.5));
        let rates = Pendulum::default().f(&Vector2::new(0.4, -2.0), &Vector1::new(1.5));
        assert!((a[0] - rates[1]).abs() < 1e-12);
    }

    #[test]
    fn energy_shows_the_damping() {
        let truth = Vector3::new(0.25, 0.1, 4.905);
        let model = Pendulum::default();
        let dt = 0.002;
        let mut record = Record {
            dt,
            q: vec![],
            v: vec![],
            u: vec![],
        };
        let mut x = Vector2::new(2.0, 0.0);
        for k in 0..2000 {
            let u = Vector1::new((f64::from(k) * dt * 3.0).sin());
            record.q.push(Vector1::new(x[0]));
            record.v.push(Vector1::new(x[1]));
            record.u.push(u);
            x = model.step(&x, &u, dt);
        }
        let found = fit(&energy_rows(&PendulumForces, &record, 100)).unwrap();
        let gap = (found.parameters - truth).component_div(&truth).amax();
        assert!(gap < 1e-4, "{gap}: {}", found.parameters);
    }

    #[test]
    fn old_equations_count_less_and_less() {
        let memory = 10.0;
        let keep = 1.0 - 1.0 / memory;
        let (guess, doubt) = (Vector2::new(0.3, -0.2), Vector2::new(4.0, 9.0));
        let mut online = Recursive::new(guess, doubt, memory);
        // The same by definition: a sum of squares, in which everything old shrinks by `keep` each time.
        let mut square = SMatrix::<f64, 2, 2>::from_diagonal(&doubt.map(|d| 1.0 / d));
        let mut right = square * guess;
        for k in 0..40 {
            let row = RowSVector::<f64, 2>::new(1.0, (f64::from(k) * 0.7).sin());
            // The truth moves, so forgetting matters.
            let value = (row * Vector2::new(1.0 + 0.1 * f64::from(k), 2.0))[0];
            online.update(&row, value).unwrap();
            square = square * keep + row.transpose() * row;
            right = right * keep + row.transpose() * value;
        }
        let covariance = square.try_inverse().unwrap();
        assert!((online.parameters() - covariance * right).amax() < 1e-9);
        assert!((online.doubt() - covariance).amax() < 1e-9);
    }

    /// `Ṁ − 2 C` is antisymmetric, or [`Adaptive`] has no proof.
    fn check_whirl<const D: usize, const P: usize>(
        mechanism: &impl Forces<D, P>,
        parameters: SVector<f64, P>,
        q: SVector<f64, D>,
        v: SVector<f64, D>,
        s: SVector<f64, D>,
    ) {
        let none = SVector::<f64, D>::zeros();
        let force =
            |q: &_, v: &_, r: &_, a: &_| mechanism.regressor::<f64, f64>(q, v, r, a) * parameters;
        let mass = |q: &_| force(q, &none, &none, &s) - force(q, &none, &none, &none);
        let h = 1e-6;
        let faster = (mass(&(q + v * h)) - mass(&(q - v * h))) / (2.0 * h);
        // With v = 0 there is only friction left, which is not part of C.
        let whirl = force(&q, &v, &s, &none) - force(&q, &none, &s, &none);
        assert!((s.dot(&faster) - 2.0 * s.dot(&whirl)).abs() < 1e-8);
    }

    #[test]
    fn whirling_takes_no_power() {
        let (q, v) = (Vector2::new(0.4, -1.1), Vector2::new(1.3, -2.0));
        let s = Vector2::new(-0.6, 0.9);
        let arm = TwoLinkForces::parameters(&Acrobot::default());
        check_whirl(&TwoLinkForces, arm, q, v, s);
        let cart = Vector3::new(11.0, 0.5, 0.25);
        check_whirl(&CartPoleForces::default(), cart, q, v, s);
    }

    #[test]
    fn polynomials_have_exact_derivatives() {
        let at = |t: f64| Vector1::new(1.0 - 2.0 * t + 3.0 * t * t - t * t * t);
        let samples: Vec<_> = (0..20).map(|k| at(f64::from(k) * 0.1)).collect();
        let (x, v, a) = derivatives(&samples, 0.1, 3, 3);
        assert_eq!(x.len(), 14);
        let t = 0.5;
        assert!((x[2] - at(t)).amax() < 1e-12);
        assert!((v[2][0] - (-2.0 + 6.0 * t - 3.0 * t * t)).abs() < 1e-11);
        assert!((a[2][0] - (6.0 - 6.0 * t)).abs() < 1e-10);
    }

    #[test]
    fn rows_that_say_too_little_are_refused() {
        let row = RowSVector::<f64, 2>::new(1.0, 2.0);
        assert!(fit(&[(row, Vector1::new(1.0)); 5]).is_none());
        assert!(fit(&[(row, Vector1::new(1.0))]).is_none());
    }

    #[test]
    fn recursive_least_squares_agrees_with_all_at_once() {
        let truth = Vector2::new(2.0, -1.0);
        let mut online = Recursive::new(Vector2::zeros(), Vector2::repeat(1e8), 1e12);
        let rows: Vec<_> = (0..20)
            .map(|k| {
                let t = f64::from(k);
                let row = RowSVector::<f64, 2>::new(t.sin(), t.cos());
                let value = (row * truth)[0] + 0.1 * (3.0 * t).sin();
                online.update(&row, value).unwrap();
                (row, Vector1::new(value))
            })
            .collect();
        let whole = fit(&rows).unwrap().parameters;
        assert!((online.parameters() - whole).amax() < 1e-6);
        let before = online;
        assert!(online.update(&rows[0].0, f64::NAN).is_none());
        assert_eq!(online, before);
    }

    #[test]
    fn doubt_stays_limited_without_news() {
        let mut online = Recursive::new(Vector2::zeros(), Vector2::repeat(10.0_f32), 10.0);
        for _ in 0..10_000 {
            online
                .update(&RowSVector::<f32, 2>::new(1.0, 0.0), 1.0)
                .unwrap();
        }
        assert!(online.doubt().trace() <= 20.0);
        assert!((online.parameters()[0] - 1.0).abs() < 1e-4);
    }
}
