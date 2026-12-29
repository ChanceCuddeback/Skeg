//! Linear quadratic regulators (LQR): the best way to hold a linear system at zero.
//!
//! The system is `ẋ = A x + B u`, and what is to be small is `∫ xᵀQx + uᵀRu dt`. Then the best input is
//! `u = −K x`, and the cost that is still to come from a state is `xᵀSx`. Every function here returns `K`
//! and `S`, or says why there are none. (`S` is the solution of the algebraic Riccati equation.)
//!
//! | Problem | Function |
//! |---|---|
//! | continuous time | [`lqr`], [`lqr_with_cross`] |
//! | discrete time | [`dlqr`], [`dlqr_with_cross`], [`dlqr_discounted`] |
//! | a nonlinear system that is to stay where it is | [`stabilize`] |
//! | the state cannot leave a surface | [`lqr_on_manifold`], [`dlqr_on_manifold`] |
//! | `E ẋ = A x + B u` | [`lqr_implicit`] |
//! | the cost of any other gain | [`cost_of_gain`], [`dlqr_cost_of_gain`] |
//! | how `K` and `S` change with the system | [`lqr_slope`] |
//! | from continuous to discrete time without an error | [`sample`] |
//! | a finite number of steps, without a Riccati equation | [`least_squares`] |
//!
//! A regulator that changes over time is in [`tracking`](crate::tracking). For a gain that a chip computes by
//! itself, see [`skeg::design::lqr`].
//!
//! ```
//! use skeg_lab_optimal::{lqr::lqr, nalgebra::{Matrix1, Matrix2, Vector2}};
//!
//! // A brick on ice, which is pushed with a force.
//! let (gain, cost) = lqr(
//!     &Matrix2::new(0.0, 1.0, 0.0, 0.0),
//!     &Vector2::new(0.0, 1.0),
//!     &Matrix2::identity(),
//!     &Matrix1::new(1.0),
//! )?;
//! assert!((gain[0] - 1.0).abs() < 1e-12 && (gain[1] - 3.0_f64.sqrt()).abs() < 1e-12);
//! assert!((cost - Matrix2::new(3.0_f64.sqrt(), 1.0, 1.0, 3.0_f64.sqrt())).amax() < 1e-12);
//! # Ok::<(), skeg_lab_optimal::lqr::LqrError>(())
//! ```

use nalgebra::{DMatrix, Dyn, SMatrix, SVector, linalg::Cholesky};
use skeg_lab_control::{care, dlyap, lyap};
use skeg_lab_core::Mat;

use crate::System;

/// Why there is no regulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LqrError {
    /// `R` or `Q` cannot be a cost, or the whole cost is negative for some state and input.
    #[error(
        "Q must be symmetric, R symmetric and positive, and the whole cost not negative for any state and input"
    )]
    Cost,
    /// No gain makes the system settle, or the cost does not notice that it does not settle.
    #[error(
        "the inputs cannot stabilize the system, the cost does not see something that never settles, or the numbers are badly scaled"
    )]
    NoSolution,
    /// The state does not stay where it is with this input.
    #[error("the system does not rest at this state and input")]
    NotAtRest,
    /// A matrix that has to be inverted is singular.
    #[error("a matrix that has to be inverted is singular")]
    Singular,
}

/// A gain `K` and the cost-to-go `S`.
pub type Solution<const N: usize, const M: usize> = (SMatrix<f64, M, N>, SMatrix<f64, N, N>);

type Pair = (DMatrix<f64>, DMatrix<f64>);

/// The factor of `R`, and `A` and `Q` of the problem without `N`.
type WithoutCross = (Cholesky<f64, Dyn>, DMatrix<f64>, DMatrix<f64>);

/// The regulator for `ẋ = A x + B u` with the cost `∫ xᵀQx + uᵀRu dt`.
///
/// # Errors
///
/// [`LqrError::Cost`] or [`LqrError::NoSolution`].
#[doc(alias = "riccati")]
#[doc(alias = "care")]
pub fn lqr<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
) -> Result<Solution<N, M>, LqrError> {
    lqr_with_cross(a, b, q, r, &SMatrix::zeros())
}

/// [`lqr`] with a cost for state and input together: `∫ xᵀQx + uᵀRu + 2 xᵀNu dt`.
///
/// Such a cost comes from a cost on accelerations, or from [`sample`]. The whole cost must not be negative
/// for any state and input, or it is refused. It may be 0 for some.
///
/// # Errors
///
/// [`LqrError::Cost`] or [`LqrError::NoSolution`].
pub fn lqr_with_cross<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    n: &SMatrix<f64, N, M>,
) -> Result<Solution<N, M>, LqrError> {
    continuous(
        &dynamic(a),
        &dynamic(b),
        &dynamic(q),
        &dynamic(r),
        &dynamic(n),
    )
    .map(fixed)
}

/// The regulator for `x[k+1] = A x[k] + B u[k]` with the cost `Σ xᵀQx + uᵀRu`.
///
/// # Errors
///
/// [`LqrError::Cost`] or [`LqrError::NoSolution`].
#[doc(alias = "dare")]
pub fn dlqr<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
) -> Result<Solution<N, M>, LqrError> {
    dlqr_with_cross(a, b, q, r, &SMatrix::zeros())
}

/// [`dlqr`] with a cost for state and input together: `Σ xᵀQx + uᵀRu + 2 xᵀNu`.
///
/// # Errors
///
/// [`LqrError::Cost`] or [`LqrError::NoSolution`].
pub fn dlqr_with_cross<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    n: &SMatrix<f64, N, M>,
) -> Result<Solution<N, M>, LqrError> {
    discrete(
        &dynamic(a),
        &dynamic(b),
        &dynamic(q),
        &dynamic(r),
        &dynamic(n),
    )
    .map(fixed)
}

/// [`dlqr`] with a cost that counts less the later it comes: `Σ γᵏ (xᵀQx + uᵀRu)`, as in reinforcement learning.
///
/// With a small discount `γ`, the best input may let the state grow forever, as long as it grows more slowly
/// than `γ` forgets it.
///
/// # Errors
///
/// [`LqrError::Cost`] or [`LqrError::NoSolution`].
///
/// # Panics
///
/// If `discount` is not above 0 and at most 1.
pub fn dlqr_discounted<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    discount: f64,
) -> Result<Solution<N, M>, LqrError> {
    assert!(
        discount > 0.0 && discount <= 1.0,
        "the discount must be above 0 and at most 1"
    );
    // The same as no discount for the state `γ^(k/2) x[k]` and the input `γ^((k+1)/2) u[k]`.
    let root = discount.sqrt();
    let (gain, cost) = dlqr(&(a * root), b, q, &(r / discount))?;
    Ok((gain / root, cost))
}

/// Holds a nonlinear system at one state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Regulator<const N: usize, const M: usize> {
    /// Where it holds the system.
    pub state: SVector<f64, N>,
    /// The input that the system needs there.
    pub input: SVector<f64, M>,
    /// `K` of `u = input − K (x − state)`.
    pub gain: SMatrix<f64, M, N>,
    /// `S`. Close to `state`, the cost that is still to come is `(x − state)ᵀ S (x − state)`.
    pub cost: SMatrix<f64, N, N>,
}

impl<const N: usize, const M: usize> Regulator<N, M> {
    /// The input for a state. Nothing limits it, and angles are not wrapped.
    pub fn command(&self, x: &SVector<f64, N>) -> SVector<f64, M> {
        self.input - self.gain * (x - self.state)
    }

    /// The cost that is still to come, if the system were linear.
    pub fn cost_to_go(&self, x: &SVector<f64, N>) -> f64 {
        let off = x - self.state;
        off.dot(&(self.cost * off))
    }
}

/// How far a rate may be from 0 at a place of rest. The same as Drake's.
const AT_REST: f64 = 1e-6;

/// The regulator that keeps `system` at `state`, where it rests with `input`.
///
/// It is the [`lqr`] of the system that is linear and moves alike close to `state`. How far from there it
/// still works, it does not say. Simulate, or see [`region`](crate::region).
///
/// ```
/// use core::f64::consts::PI;
/// use skeg_lab_optimal::{System, lqr::stabilize, systems::Pendulum};
/// use skeg_lab_optimal::nalgebra::{Matrix1, Matrix2, Vector1, Vector2};
///
/// let pendulum = Pendulum::default();
/// let upright = Vector2::new(PI, 0.0);
/// let hold = stabilize(&pendulum, &upright, &Vector1::zeros(), &Matrix2::identity(), &Matrix1::new(1.0))?;
/// let states = pendulum.simulate(&Vector2::new(PI - 0.5, 0.0), 0.01, 500, |_, x| hold.command(x));
/// assert!((states[500] - upright).amax() < 1e-3);
/// # Ok::<(), skeg_lab_optimal::lqr::LqrError>(())
/// ```
///
/// # Errors
///
/// [`LqrError::NotAtRest`] if the state would change by more than 1e-6 per second, and the errors of [`lqr`].
pub fn stabilize<const N: usize, const M: usize>(
    system: &impl System<N, M>,
    state: &SVector<f64, N>,
    input: &SVector<f64, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
) -> Result<Regulator<N, M>, LqrError> {
    // Written so that NaN is an error, too.
    if !system
        .f(state, input)
        .iter()
        .all(|rate| rate.abs() <= AT_REST)
    {
        return Err(LqrError::NotAtRest);
    }
    let (a, b) = system.jacobians(state, input);
    let (gain, cost) = lqr(&a, &b, q, r)?;
    Ok(Regulator {
        state: *state,
        input: *input,
        gain,
        cost,
    })
}

/// The directions that the inputs can move the state in, sooner or later: orthogonal, and each of length 1.
///
/// If there are `N`, the system is controllable: some input brings it from any state to any other. It can
/// still be possible to stabilize a system with fewer, if the rest settles by itself. [`lqr`] finds that out.
///
/// (They span the columns of the controllability matrix `[B, AB, A²B, …]`. The powers of `A` themselves
/// would soon all point the same way.)
#[doc(alias = "controllability")]
pub fn reachable<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
) -> Vec<SVector<f64, N>> {
    // The part of a vector that is new must be more than the error of rounding.
    const NEW: f64 = 1e-10;
    let mut found: Vec<SVector<f64, N>> = Vec::with_capacity(N);
    let add = |found: &mut Vec<SVector<f64, N>>, v: SVector<f64, N>, size: f64| {
        let mut rest = v;
        // Twice, because the first pass leaves an error if little remains.
        for _ in 0..2 {
            for other in found.iter() {
                rest -= other * other.dot(&rest);
            }
        }
        if rest.norm() > NEW * size {
            found.push(rest.normalize());
        }
    };
    for column in b.column_iter() {
        add(&mut found, column.into_owned(), b.norm());
    }
    let mut next = 0;
    while next < found.len() && found.len() < N {
        let moved = a * found[next];
        add(&mut found, moved, a.norm());
        next += 1;
    }
    found
}

/// Directions that a constraint `F x = 0` leaves free, as the rows of a matrix: orthogonal, and each of length 1.
///
/// `F` may have rows that say the same twice.
pub fn tangent<const N: usize, const C: usize>(f: &SMatrix<f64, C, N>) -> DMatrix<f64> {
    // Eigenvectors rather than singular vectors: there are always `N` of them. Rows of length 1 first,
    // so that the units of one constraint do not hide another. Squares cost half of the digits, which
    // still leaves enough to tell a constraint from rounding.
    let mut scaled = *f;
    for mut row in scaled.row_iter_mut() {
        let length = row.norm();
        if length > 0.0 {
            row /= length;
        }
    }
    let eigen = dynamic(&(scaled.transpose() * scaled)).symmetric_eigen();
    let free: Vec<_> = (0..N)
        .filter(|&i| eigen.eigenvalues[i] < 1e-12 * N as f64)
        .map(|i| eigen.eigenvectors.column(i).transpose())
        .collect();
    if free.is_empty() {
        DMatrix::zeros(0, N)
    } else {
        DMatrix::from_rows(&free)
    }
}

/// [`lqr`] for a system that cannot leave `F x = 0`, such as a ball that rolls without slipping.
///
/// The ordinary [`lqr`] fails there: no input moves the state off the constraint, so the system is not
/// stabilizable. This one looks only at the directions that are left ([`tangent`]). For a constraint
/// `φ(x) = 0`, `F` is its Jacobian at the place of rest; it needs one row for `φ` and one for its rate.
///
/// `K` and `S` are for the whole state. Both ignore the part of it that is off the constraint.
///
/// # Errors
///
/// [`LqrError::Cost`] or [`LqrError::NoSolution`], also if the constraint leaves nothing free.
pub fn lqr_on_manifold<const N: usize, const M: usize, const C: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    f: &SMatrix<f64, C, N>,
) -> Result<Solution<N, M>, LqrError> {
    projected(a, b, q, r, f, continuous)
}

/// [`dlqr`] for a system that cannot leave `F x = 0`. See [`lqr_on_manifold`].
///
/// # Errors
///
/// [`LqrError::Cost`] or [`LqrError::NoSolution`], also if the constraint leaves nothing free.
pub fn dlqr_on_manifold<const N: usize, const M: usize, const C: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    f: &SMatrix<f64, C, N>,
) -> Result<Solution<N, M>, LqrError> {
    projected(a, b, q, r, f, discrete)
}

type Solver = fn(
    &DMatrix<f64>,
    &DMatrix<f64>,
    &DMatrix<f64>,
    &DMatrix<f64>,
    &DMatrix<f64>,
) -> Result<Pair, LqrError>;

fn projected<const N: usize, const M: usize, const C: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    f: &SMatrix<f64, C, N>,
    solver: Solver,
) -> Result<Solution<N, M>, LqrError> {
    let p = tangent(f);
    if p.nrows() == 0 {
        return Err(LqrError::NoSolution);
    }
    let (gain, cost) = solver(
        &(&p * dynamic(a) * p.transpose()),
        &(&p * dynamic(b)),
        &(&p * dynamic(q) * p.transpose()),
        &dynamic(r),
        &DMatrix::zeros(p.nrows(), M),
    )?;
    Ok(fixed((gain * &p, p.transpose() * cost * &p)))
}

/// [`lqr`] for `E ẋ = A x + B u`, the way that equations of motion come with a mass matrix.
///
/// The cost-to-go is `xᵀEᵀSEx` with the `S` that is returned.
///
/// # Errors
///
/// [`LqrError::Singular`] if `E` cannot be inverted: then some of the equations are not about rates at all,
/// and have to be solved first. Otherwise the errors of [`lqr`].
pub fn lqr_implicit<const N: usize, const M: usize>(
    e: &SMatrix<f64, N, N>,
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
) -> Result<Solution<N, M>, LqrError> {
    let lu = dynamic(e).lu();
    let (a, b) = (lu.solve(&dynamic(a)), lu.solve(&dynamic(b)));
    let (Some(a), Some(b)) = (a, b) else {
        return Err(LqrError::Singular);
    };
    let (gain, x) = continuous(&a, &b, &dynamic(q), &dynamic(r), &DMatrix::zeros(N, M))?;
    // S = E⁻ᵀ X E⁻¹.
    let lu = dynamic(e).transpose().lu();
    let half = lu.solve(&x).ok_or(LqrError::Singular)?;
    let cost = lu.solve(&half.transpose()).ok_or(LqrError::Singular)?;
    Ok(fixed((gain, symmetric(&cost))))
}

/// `S` such that `u = −K x` costs `xᵀSx` from `x` on, for any gain that stabilizes `ẋ = A x + B u`.
///
/// Its lowest value is the `S` of [`lqr`]. (This is the step that evaluates a policy in policy iteration, a
/// Lyapunov equation.)
///
/// # Errors
///
/// [`LqrError::NoSolution`] if the system does not settle with this gain.
pub fn cost_of_gain<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    gain: &SMatrix<f64, M, N>,
) -> Result<SMatrix<f64, N, N>, LqrError> {
    let closed = (a - b * gain).transpose();
    lyap_dyn(
        &dynamic(&closed),
        &dynamic(&(q + gain.transpose() * r * gain)),
    )
    .map(|s| shrink(&s))
}

/// [`cost_of_gain`] for `x[k+1] = A x[k] + B u[k]`.
///
/// # Errors
///
/// [`LqrError::NoSolution`] if the system does not settle with this gain.
pub fn dlqr_cost_of_gain<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    gain: &SMatrix<f64, M, N>,
) -> Result<SMatrix<f64, N, N>, LqrError> {
    let closed = (a - b * gain).transpose();
    dlyap_dyn(
        &dynamic(&closed),
        &dynamic(&(q + gain.transpose() * r * gain)),
    )
    .map(|s| shrink(&s))
}

/// How fast `K` and `S` of [`lqr`] change, when `A` and `B` change at the rates `da` and `db`.
///
/// With a regulator for one place of rest, this gives those of its neighbors without solving another Riccati
/// equation: `K + dK·p` and `S + dS·p` are off by the square of `p`. Matrices `da` and `db` come from comparing
/// [`System::jacobians`] at two places close by.
///
/// # Errors
///
/// [`LqrError::NoSolution`] if `solution` does not stabilize the system, and [`LqrError::Cost`] for a bad `R`.
pub fn lqr_slope<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    r: &SMatrix<f64, M, M>,
    (gain, cost): &Solution<N, M>,
    da: &SMatrix<f64, N, N>,
    db: &SMatrix<f64, N, M>,
) -> Result<Solution<N, M>, LqrError> {
    // The slope of the Riccati equation. That of K drops out, because K is already the best.
    let pushed = (da - db * gain).transpose() * cost;
    let closed = (a - b * gain).transpose();
    let slope: SMatrix<f64, N, N> = shrink(&lyap_dyn(
        &dynamic(&closed),
        &dynamic(&(pushed + pushed.transpose())),
    )?);
    let factor = cholesky(&dynamic(r))?;
    let gain = factor.solve(&dynamic(&(db.transpose() * cost + b.transpose() * slope)));
    Ok((shrink(&gain), slope))
}

/// A linear system and its cost in discrete time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampled<const N: usize, const M: usize> {
    /// `A` of `x[k+1] = A x[k] + B u[k]`.
    pub a: SMatrix<f64, N, N>,
    /// `B`.
    pub b: SMatrix<f64, N, M>,
    /// `Q` of the cost of one step, `xᵀQx + uᵀRu + 2 xᵀNu`.
    pub q: SMatrix<f64, N, N>,
    /// `R`.
    pub r: SMatrix<f64, M, M>,
    /// `N`.
    pub n: SMatrix<f64, N, M>,
}

impl<const N: usize, const M: usize> Sampled<N, M> {
    /// The best gain that acts only once per step, and its cost-to-go in continuous time.
    ///
    /// # Errors
    ///
    /// [`LqrError::Cost`] or [`LqrError::NoSolution`].
    pub fn lqr(&self) -> Result<Solution<N, M>, LqrError> {
        dlqr_with_cross(&self.a, &self.b, &self.q, &self.r, &self.n)
    }
}

/// What `ẋ = A x + B u` and `∫ xᵀQx + uᵀRu dt` do in steps of `dt` seconds with a constant input in each.
///
/// Exactly, including what the state costs between the samples. That needs a cost for state and input together,
/// even if there is none in continuous time.
///
/// # Panics
///
/// If `dt` is not above 0.
pub fn sample<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    dt: f64,
) -> Sampled<N, M> {
    assert!(dt > 0.0 && dt.is_finite(), "dt must be above 0");
    // The input is a part of the state that does not change.
    let size = N + M;
    let mut rates = DMatrix::zeros(size, size);
    rates.view_mut((0, 0), (N, N)).copy_from(a);
    rates.view_mut((0, N), (N, M)).copy_from(b);
    let mut density = DMatrix::zeros(size, size);
    density.view_mut((0, 0), (N, N)).copy_from(q);
    density.view_mut((N, N), (M, M)).copy_from(r);

    // Taylor series for a step that is short enough, then steps of twice the length until it is `dt`.
    let mut doublings = 0;
    let mut h = dt;
    while rates.norm() * h > 0.25 {
        h *= 0.5;
        doublings += 1;
    }
    let mut term = DMatrix::identity(size, size);
    let mut moved = term.clone();
    let mut cost_term = density * h;
    let mut cost = cost_term.clone();
    for k in 1..=14 {
        term = &rates * &term * (h / f64::from(k));
        moved += &term;
        let half = rates.transpose() * &cost_term * (h / f64::from(k + 1));
        cost_term = &half + half.transpose();
        cost += &cost_term;
    }
    for _ in 0..doublings {
        cost = &cost + moved.transpose() * &cost * &moved;
        moved = &moved * &moved;
    }
    Sampled {
        a: moved.fixed_view::<N, N>(0, 0).into_owned(),
        b: moved.fixed_view::<N, M>(0, N).into_owned(),
        q: cost.fixed_view::<N, N>(0, 0).into_owned(),
        r: cost.fixed_view::<M, M>(N, N).into_owned(),
        n: cost.fixed_view::<N, M>(0, N).into_owned(),
    }
}

/// The best inputs for a finite number of steps, as a linear function of the *first* state.
///
/// It minimizes `xᵀQ_f x` of the last state plus `Σ xᵀQx + uᵀRu` over `steps` steps, and returns `L` for each step
/// with `u[k] = −L[k] x[0]`. That is an ordinary least-squares problem: the states depend on each `L` in a straight line, but
/// on products of the feedback gains. So more goals and constraints can be added to it, which a Riccati equation has no
/// room for. Without them, use [`dlqr`] or [`tracking`](crate::tracking): the work here grows with the cube of `steps`.
///
/// (The inputs of all steps are found together, because each one matters more or less depending on the others. The notes print one
/// equation per step without these mixed terms. That is close, but not the best.)
///
/// [`feedback_gains`] turns the result into feedback.
///
/// # Errors
///
/// [`LqrError::Cost`] if the costs have no lowest value.
///
/// # Panics
///
/// If `steps` is 0.
pub fn least_squares<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    q: &SMatrix<f64, N, N>,
    r: &SMatrix<f64, M, M>,
    last: &SMatrix<f64, N, N>,
    steps: usize,
) -> Result<Vec<SMatrix<f64, M, N>>, LqrError> {
    assert!(steps > 0, "needs at least one step");
    // x[i+1] = free[i] x[0] + Σⱼ forced[i, j] u[j].
    let mut free = DMatrix::zeros(steps * N, N);
    let mut forced = DMatrix::zeros(steps * N, steps * M);
    let mut weighted_free = free.clone();
    let mut weighted_forced = forced.clone();
    let mut power = SMatrix::<f64, N, N>::identity();
    let mut response = Vec::with_capacity(steps);
    for i in 0..steps {
        response.push(power * b);
        power = a * power;
        let weight = if i + 1 == steps { last } else { q };
        free.fixed_view_mut::<N, N>(i * N, 0).copy_from(&power);
        weighted_free
            .fixed_view_mut::<N, N>(i * N, 0)
            .copy_from(&(weight * power));
        for j in 0..=i {
            let block = response[i - j];
            forced
                .fixed_view_mut::<N, M>(i * N, j * M)
                .copy_from(&block);
            weighted_forced
                .fixed_view_mut::<N, M>(i * N, j * M)
                .copy_from(&(weight * block));
        }
    }
    let mut normal = forced.transpose() * weighted_forced;
    for j in 0..steps {
        let mut block = normal.fixed_view_mut::<M, M>(j * M, j * M);
        block += r;
    }
    let all = cholesky(&symmetric(&normal))?.solve(&(forced.transpose() * weighted_free));
    Ok((0..steps)
        .map(|j| all.fixed_view::<M, N>(j * M, 0).into_owned())
        .collect())
}

/// The gains `K[k]` of `u[k] = −K[k] x[k]` that give the same inputs as `u[k] = −L[k] x[0]` of [`least_squares`].
///
/// # Errors
///
/// [`LqrError::Singular`] if two first states lead to the same state later. Then `x[k]` does not say enough.
pub fn feedback_gains<const N: usize, const M: usize>(
    a: &SMatrix<f64, N, N>,
    b: &SMatrix<f64, N, M>,
    from_first: &[SMatrix<f64, M, N>],
) -> Result<Vec<SMatrix<f64, M, N>>, LqrError> {
    // x[k] = moved x[0].
    let mut moved = SMatrix::<f64, N, N>::identity();
    from_first
        .iter()
        .map(|gain| {
            let solved = dynamic(&moved.transpose())
                .lu()
                .solve(&dynamic(&gain.transpose()))
                .ok_or(LqrError::Singular)?;
            moved = a * moved - b * gain;
            Ok(shrink(&solved.transpose()))
        })
        .collect()
}

/// `ẋ = A x + B u` with `Q`, `R` and `N`, for any size.
fn continuous(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    q: &DMatrix<f64>,
    r: &DMatrix<f64>,
    n: &DMatrix<f64>,
) -> Result<Pair, LqrError> {
    let (factor, a, q) = without_cross(a, b, q, r, n)?;
    let rough = care(
        to_faer(&a).as_ref(),
        to_faer(b).as_ref(),
        to_faer(&q).as_ref(),
        to_faer(r).as_ref(),
    )
    .map_err(|_| LqrError::NoSolution)?;
    let mut s = from_faer(&rough);
    // Newton's method takes away what rounding has left in the first answer. The Lyapunov equation in it
    // also refuses a gain that does not stabilize the system.
    for _ in 0..2 {
        let k = factor.solve(&(b.transpose() * &s));
        let left = a.transpose() * &s + &s * &a - &s * b * &k + &q;
        s += lyap_dyn(&(&a - b * &k).transpose(), &symmetric(&left))?;
        s = symmetric(&s);
    }
    let k = factor.solve(&(b.transpose() * &s + n.transpose()));
    finite((k, s))
}

/// `x[k+1] = A x[k] + B u[k]` with `Q`, `R` and `N`, for any size.
///
/// Each round doubles the number of steps that the answer looks ahead (the structure-preserving doubling
/// algorithm of Chu, Fan, Lin and Wang).
fn discrete(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    q: &DMatrix<f64>,
    r: &DMatrix<f64>,
    n: &DMatrix<f64>,
) -> Result<Pair, LqrError> {
    let size = a.nrows();
    let (factor, a, q) = without_cross(a, b, q, r, n)?;
    let mut moved = a.clone();
    let mut reach = symmetric(&(b * factor.solve(&b.transpose())));
    let mut s = q.clone();
    for _ in 0..60 {
        let mixed = (DMatrix::identity(size, size) + &reach * &s).lu();
        let (Some(first), Some(second)) = (mixed.solve(&moved), mixed.solve(&reach)) else {
            return Err(LqrError::NoSolution);
        };
        let step = symmetric(&(moved.transpose() * &s * &first));
        reach += symmetric(&(&moved * second * moved.transpose()));
        moved = &moved * first;
        s += &step;
        if step.norm() <= 1e-15 * s.norm() {
            break;
        }
    }
    let gain = |s: &DMatrix<f64>, n: &DMatrix<f64>, a: &DMatrix<f64>| {
        // `R` was fine, so if this is not, the sum has gone wrong.
        let total =
            cholesky(&symmetric(&(r + b.transpose() * s * b))).map_err(|_| LqrError::NoSolution)?;
        Ok(total.solve(&(b.transpose() * s * a + n.transpose())))
    };
    // One step of Newton's method against rounding, which also checks that the gain stabilizes the system.
    let none = DMatrix::zeros(size, b.ncols());
    let k = gain(&s, &none, &a)?;
    let closed = &a - b * &k;
    let left = &q + closed.transpose() * &s * &closed + k.transpose() * r * &k - &s;
    s += dlyap_dyn(&closed.transpose(), &symmetric(&left))?;
    // `B' S A` of the system without the cross term, and that term, make up the gain for the real one.
    let k = gain(&s, &none, &a)? + factor.solve(&n.transpose());
    finite((k, symmetric(&s)))
}

/// The same problem without `N`: for the input `u + R⁻¹Nᵀx`. Also the factor of `R`.
///
/// With the best input for this one step, the cost of a state is that of `Q − N R⁻¹ Nᵀ`. So the whole cost is
/// negative for some state and input exactly if that is negative in some direction.
fn without_cross(
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
    q: &DMatrix<f64>,
    r: &DMatrix<f64>,
    n: &DMatrix<f64>,
) -> Result<WithoutCross, LqrError> {
    if !is_symmetric(q) {
        return Err(LqrError::Cost);
    }
    if !(a.iter().chain(b).chain(n)).all(|v| v.is_finite()) {
        return Err(LqrError::NoSolution);
    }
    let factor = cholesky(r)?;
    let shift = factor.solve(&n.transpose());
    let left = symmetric(&(symmetric(q) - n * &shift));
    if is_negative(&left, ROUNDING * q.amax()) {
        return Err(LqrError::Cost);
    }
    Ok((factor, a - b * &shift, left))
}

/// How far a cost may be from symmetric or below 0, relative to its largest element. Rounding makes some costs
/// negative that are 0 in some directions, and more so if some inputs cost far less than others.
const ROUNDING: f64 = 1e-9;

/// Whether a symmetric matrix is below `-slack` in some direction.
fn is_negative(m: &DMatrix<f64>, slack: f64) -> bool {
    // A cost of 0 is not negative, but has no Cholesky factor.
    m.amax() > 0.0
        && (m + DMatrix::identity(m.nrows(), m.nrows()) * slack)
            .cholesky()
            .is_none()
}

fn is_symmetric(m: &DMatrix<f64>) -> bool {
    m.iter().all(|v| v.is_finite()) && (m - m.transpose()).amax() <= ROUNDING * m.amax()
}

fn cholesky(r: &DMatrix<f64>) -> Result<Cholesky<f64, Dyn>, LqrError> {
    if !is_symmetric(r) {
        return Err(LqrError::Cost);
    }
    r.clone().cholesky().ok_or(LqrError::Cost)
}

fn finite((k, s): Pair) -> Result<Pair, LqrError> {
    if k.iter().chain(&s).all(|v| v.is_finite()) {
        Ok((k, s))
    } else {
        Err(LqrError::NoSolution)
    }
}

fn symmetric(m: &DMatrix<f64>) -> DMatrix<f64> {
    (m + m.transpose()) * 0.5
}

/// `X` of `A X + X Aᵀ + Q = 0`.
fn lyap_dyn(a: &DMatrix<f64>, q: &DMatrix<f64>) -> Result<DMatrix<f64>, LqrError> {
    let x = lyap(to_faer(a).as_ref(), to_faer(q).as_ref()).map_err(|_| LqrError::NoSolution)?;
    Ok(from_faer(&x))
}

/// `X` of `A X Aᵀ − X + Q = 0`.
fn dlyap_dyn(a: &DMatrix<f64>, q: &DMatrix<f64>) -> Result<DMatrix<f64>, LqrError> {
    // Nothing to solve. The series would not notice that it is done.
    if q.amax() == 0.0 {
        return Ok(q.clone());
    }
    let x = dlyap(to_faer(a).as_ref(), to_faer(q).as_ref()).map_err(|_| LqrError::NoSolution)?;
    Ok(from_faer(&x))
}

fn to_faer(m: &DMatrix<f64>) -> Mat {
    Mat::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)])
}

fn from_faer(m: &Mat) -> DMatrix<f64> {
    DMatrix::from_fn(m.nrows(), m.ncols(), |i, j| m[(i, j)])
}

fn dynamic<const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> DMatrix<f64> {
    DMatrix::from_column_slice(R, C, m.as_slice())
}

fn shrink<const R: usize, const C: usize>(m: &DMatrix<f64>) -> SMatrix<f64, R, C> {
    SMatrix::from_column_slice(m.as_slice())
}

fn fixed<const N: usize, const M: usize>((k, s): Pair) -> Solution<N, M> {
    (shrink(&k), shrink(&s))
}
