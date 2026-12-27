//! Regions of attraction: from where does a controller bring the robot back?
//!
//! If `V(x)` is 0 at the goal and positive elsewhere, and falls along every motion inside `V(x) ≤ ρ`, then every
//! motion that starts in there ends at the goal (Lyapunov's direct method). [`largest_level`] finds the largest `ρ`
//! that sums of squares can prove, for a loop that is polynomial.
//!
//! ```
//! use skeg_lab_optimal::{nalgebra::matrix, region::{Dynamics, largest_level}, sos::Polynomial};
//!
//! // ẋ = −x + x³ ends at 0 from everywhere between −1 and 1. With V = x²:
//! let [x] = Polynomial::variables();
//! let system = Dynamics::smooth(vec![&x * -1.0 + x.power(3)]);
//! let region = largest_level(&Polynomial::quadratic(&matrix![1.0]), &system, 0)?;
//! assert!(region.level > 0.999 && region.level < 1.0);
//! assert!(region.contains(&[0.99].into()) && !region.contains(&[1.01].into()));
//! # Ok::<(), skeg_lab_optimal::region::NoRegion>(())
//! ```
//!
//! # From a model to polynomials
//!
//! * [`taylor`] expands any [`System`](crate::System) at a point. Then the proof is about the expansion.
//! * With `s = sin θ` and `c = 1 − cos θ` as variables, robots are polynomial without any error. The variables are
//!   tied by `s² + c² = 2c`, which goes into [`Dynamics::on`].
//! * [`Dynamics::saturated`] clips the inputs, with one piece per combination of limits.
//! * If the rates are only known from an equation `g(x, z) = 0` with `z` for some of them, as `M(q) q̈ + … = 0`, add `z` to the
//!   variables of a [`Program`] and `g` as an equality. [`global`] takes such equalities, too.
//!
//! # On the chip
//!
//! [`Region::ellipsoid`] gives the matrix `P` and the number `ρ`, and the test `xᵀ P x ≤ ρ` is all that has to run there.
//!
//! # What it cannot do
//!
//! * It proves things about the model. A robot that differs from it has no such guarantee.
//! * The region is a level set of `V`, so with a quadratic `V` it is an ellipsoid, however odd the true region is.
//! * Three to five states are practical. Sampling, with [`sampled_level`], works for more, but proves nothing.

mod barrier;
mod design;
mod linear;
mod taylor;

use nalgebra::DMatrix;
use rand::{Rng, RngExt};
use rand_distr::StandardNormal;
use skeg::nalgebra::{SMatrix, SVector};

pub use barrier::{Barrier, Global, barrier, fastest_growth, global};
pub use design::{Design, design};
pub use linear::{common_feedback, common_lyapunov, lyapunov_matrix};
pub use taylor::taylor;

use crate::{
    sdp::NoSolution,
    sos::{Affine, Certificate, Polynomial, Program, Solution, monomials},
};

/// Rates that hold in a part of the state space.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    /// How fast each variable changes.
    pub rates: Vec<Polynomial>,
    /// It holds where none of these is negative. Everywhere, if there are none.
    pub inside: Vec<Polynomial>,
}

/// A closed loop `ẋ = f(x)` in polynomials, with its goal at 0.
///
/// With several pieces, the rates must agree where two of them meet, and the pieces must cover everything.
#[derive(Clone, Debug, PartialEq)]
pub struct Dynamics {
    /// The pieces. The goal is strictly inside one of them.
    pub pieces: Vec<Piece>,
    /// What is always 0 along a motion, such as `s² + c² − 2c` for a sine and one minus a cosine.
    pub equal: Vec<Polynomial>,
}

impl Dynamics {
    /// The same rates everywhere.
    pub fn smooth(rates: Vec<Polynomial>) -> Self {
        let inside = Vec::new();
        Self {
            pieces: vec![Piece { rates, inside }],
            equal: Vec::new(),
        }
    }

    /// Only states where all of these are 0 count.
    #[must_use]
    pub fn on(mut self, equal: Vec<Polynomial>) -> Self {
        self.equal = equal;
        self
    }

    /// Closes the loop with `u = policy(x)`, clipped to `low ≤ u ≤ high`.
    ///
    /// `rates` are polynomials in the `N` states and then the `M` inputs, `policy` in the states.
    /// Each of the `M` inputs can be at one of its limits or in between, which gives `3ᴹ` pieces.
    ///
    /// # Panics
    ///
    /// If the numbers of variables do not fit, or 0 is not strictly between the limits.
    pub fn saturated<const N: usize, const M: usize>(
        rates: &[Polynomial],
        policy: &[Polynomial],
        low: &SVector<f64, M>,
        high: &SVector<f64, M>,
    ) -> Self {
        assert!(rates.len() == N && policy.len() == M, "wrong sizes");
        assert!(
            (0..M).all(|i| low[i] < 0.0 && high[i] > 0.0),
            "0 must be strictly between the limits"
        );
        let states = Polynomial::variables::<N>();
        let pieces = (0..3_usize.pow(M as u32)).map(|mut code| {
            let mut inside = Vec::new();
            let mut inputs = states.to_vec();
            for i in 0..M {
                let u = &policy[i];
                let below = Polynomial::constant(N, high[i]) - u;
                let above = u.clone() - low[i];
                let input = match code % 3 {
                    // One product instead of two limits: it is 0 at both.
                    0 => {
                        inside.push(above * below);
                        u.clone()
                    }
                    1 => {
                        inside.push(-above);
                        Polynomial::constant(N, low[i])
                    }
                    _ => {
                        inside.push(-below);
                        Polynomial::constant(N, high[i])
                    }
                };
                inputs.push(input);
                code /= 3;
            }
            let rates = rates.iter().map(|f| f.substitute(&inputs)).collect();
            Piece { rates, inside }
        });
        Self {
            pieces: pieces.collect(),
            equal: Vec::new(),
        }
    }

    /// Closes the loop with `u = policy(x)` without limits. See [`saturated`](Self::saturated).
    ///
    /// # Panics
    ///
    /// If the numbers of variables do not fit.
    pub fn closed<const N: usize>(rates: &[Polynomial], policy: &[Polynomial]) -> Self {
        let mut inputs = Polynomial::variables::<N>().to_vec();
        inputs.extend_from_slice(policy);
        Self::smooth(rates.iter().map(|f| f.substitute(&inputs)).collect())
    }

    /// How fast each variable changes at `x`.
    pub fn rates<const N: usize>(&self, x: &SVector<f64, N>) -> SVector<f64, N> {
        // Rounding can put a point next to a border outside of all pieces.
        let room = |p: &Piece| {
            let limits = p.inside.iter().map(|g| g.at(x.as_slice()));
            limits.fold(f64::INFINITY, f64::min)
        };
        let piece = self
            .pieces
            .iter()
            .max_by(|a, b| room(a).total_cmp(&room(b)));
        piece.map_or_else(SVector::zeros, |p| {
            SVector::from_fn(|i, _| p.rates[i].at(x.as_slice()))
        })
    }

    /// The same system in variables `z` with `x = T z`.
    fn stretched<const N: usize>(&self, t: &SMatrix<f64, N, N>, back: &SMatrix<f64, N, N>) -> Self {
        let x = linear_map(t);
        let change = |p: &Polynomial| p.substitute(&x).without_tiny(1e-14);
        let pieces = self.pieces.iter().map(|piece| {
            let rates: Vec<_> = piece.rates.iter().map(change).collect();
            let turned = (0..N).map(|i| {
                let parts = rates.iter().enumerate();
                let sum = parts.fold(Polynomial::zero(N), |sum, (j, r)| sum + r * back[(i, j)]);
                sum.without_tiny(1e-14)
            });
            Piece {
                rates: turned.collect(),
                // Scaled to size 1, which changes nothing about their signs.
                inside: piece.inside.iter().map(change).map(|g| unit(&g)).collect(),
            }
        });
        Self {
            pieces: pieces.collect(),
            equal: self.equal.iter().map(change).map(|g| unit(&g)).collect(),
        }
    }

    /// The piece that has 0 strictly inside.
    fn home<const N: usize>(&self) -> Option<&Piece> {
        let inside = |p: &&Piece| p.inside.iter().all(|g| g.at(&[0.0; N]) > 0.0);
        self.pieces.iter().find(inside)
    }

    /// Whether `V` falls near 0, for a `V` whose part of degree 2 is `p`.
    fn is_attractive<const N: usize>(&self, p: &SMatrix<f64, N, N>) -> bool {
        let Some(home) = self.home::<N>() else {
            return false;
        };
        let falling = -Polynomial::quadratic(p).along(&home.rates);
        let q = falling.quadratic_part::<N>();
        // Only along the surface that the equalities leave.
        let mut normal = SMatrix::<f64, N, N>::zeros();
        for h in &self.equal {
            let slope = SVector::<f64, N>::from_fn(|i, _| {
                let mut powers = [0; N];
                powers[i] = 1;
                h.coefficient(&powers)
            });
            normal += slope * slope.transpose();
        }
        // xᵀ (Q + w n nᵀ) x > 0 for a large w is the same as xᵀ Q x > 0 where nᵀ x = 0.
        let size = 1.0 + q.amax();
        let scale = if normal.amax() > 0.0 {
            1e8 * size / normal.amax()
        } else {
            0.0
        };
        let m = q + normal * scale - SMatrix::identity() * (1e-9 * size);
        m.cholesky().is_some() && falling.terms().all(|(m, _)| m.degree() >= 2)
    }
}

/// `x = T z` as polynomials in `z`.
fn linear_map<const N: usize>(t: &SMatrix<f64, N, N>) -> Vec<Polynomial> {
    let z = Polynomial::variables::<N>();
    let row = |i: usize| {
        let parts = z.iter().enumerate();
        parts.fold(Polynomial::zero(N), |sum, (j, z)| sum + z * t[(i, j)])
    };
    (0..N).map(row).collect()
}

/// `p` over its largest coefficient.
fn unit(p: &Polynomial) -> Polynomial {
    p * (1.0 / p.size().max(f64::MIN_POSITIVE))
}

/// `|x|²`.
fn square_sum(variables: usize) -> Polynomial {
    let squares = monomials(variables, 1..=1);
    squares
        .into_iter()
        .fold(Polynomial::zero(variables), |sum, m| {
            sum + Polynomial::from_terms(variables, [(m, 1.0)]).power(2)
        })
}

/// A set `V(x) ≤ ρ` from which every motion is proven to end at 0.
#[derive(Clone, Debug, PartialEq)]
pub struct Region<const N: usize> {
    /// `V`.
    pub v: Polynomial,
    /// `ρ`, for which the certificates hold.
    pub level: f64,
    /// The highest level that the solver believes in. Nothing is proven above [`level`](Self::level).
    pub highest: f64,
    /// The sums of squares behind it, in scaled variables.
    pub certificates: Vec<Certificate>,
}

impl<const N: usize> Region<N> {
    /// Whether `x` is inside.
    pub fn contains(&self, x: &SVector<f64, N>) -> bool {
        self.v.at(x.as_slice()) <= self.level
    }

    /// `(P, ρ)` of `xᵀ P x ≤ ρ`, if `V` is quadratic. This is what a chip needs to know.
    pub fn ellipsoid(&self) -> Option<(SMatrix<f64, N, N>, f64)> {
        let quadratic = self.v.terms().all(|(m, _)| m.degree() == 2);
        quadratic.then(|| (self.v.quadratic_part(), self.level))
    }

    /// Where the edge is in the direction of `d`: the smallest `r > 0` with `V(r d) = ρ`.
    pub fn edge(&self, d: &SVector<f64, N>) -> f64 {
        first_crossing(|r| self.v.at((d * r).as_slice()) - self.level).unwrap_or(f64::INFINITY)
    }
}

/// The smallest `r > 0` where `f`, which starts below 0, gets to 0. Looks at 40 lengths per factor of 10.
fn first_crossing(f: impl Fn(f64) -> f64) -> Option<f64> {
    let lengths = (0..=320).map(|k| 1e-4 * 10_f64.powf(f64::from(k) / 40.0));
    let mut low = 0.0;
    for mut high in lengths {
        if f(high) >= 0.0 {
            for _ in 0..50 {
                let middle = 0.5 * (low + high);
                if f(middle) >= 0.0 {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            return Some(high);
        }
        low = high;
    }
    None
}

/// Why there is no [`Region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NoRegion {
    /// `V` is not positive around 0, or does not fall there.
    #[error("this function does not show that the goal attracts anything")]
    NotAttractive,
    /// `V` seems to fall everywhere. See [`global`].
    #[error("found no edge: the whole space may be attracted")]
    NoEdge,
    /// The solver failed, or its answers did not survive the check. Another degree may help.
    #[error("no answer of the solver could be proven")]
    NotProven,
}

/// What a proof for a fixed `V` found.
struct Level {
    /// Proven, in units of the scaled `V`.
    proven: f64,
    highest: f64,
    /// One per piece, in scaled variables.
    multipliers: Vec<Polynomial>,
    certificates: Vec<Certificate>,
}

/// The conditions for all pieces: `|x|²ᵈ (V − ρ) − λ V̇ − Σ σᵢ gᵢ − Σ μⱼ hⱼ` is a sum of squares, with `gᵢ ≥ 0` inside the
/// piece and `hⱼ = 0` everywhere.
///
/// Where `V̇` is 0 inside the piece, all that is left says `V ≥ ρ`. So `V̇` has the same sign everywhere in `V < ρ`,
/// except at 0. That is why `λ` can have any sign.
fn require_fall(
    program: &mut Program,
    system: &Dynamics,
    v: &Affine,
    level: &Affine,
    degree: usize,
    multiplier: impl Fn(&mut Program, usize) -> MultiplierTimes,
) -> Vec<Affine> {
    let n = system.pieces[0].rates.len();
    let mut free = Vec::new();
    for (k, piece) in system.pieces.iter().enumerate() {
        let product = multiplier(program, k);
        let falling = (product.times)(&piece.rates);
        let power = product.degree.saturating_sub(degree).div_ceil(2).max(1);
        let weight = square_sum(n).power(power);
        let mut p = (v.clone() - level) * &weight - &falling;
        let total = 2 * power + degree;
        for g in &piece.inside {
            let room = (total - g.degree().min(total)) / 2;
            p = p - &(program.squares(&monomials(n, 0..=room)) * g);
        }
        for h in &system.equal {
            let room = total - h.degree().min(total);
            p = p - &(program.polynomial(&monomials(n, 0..=room)) * h);
        }
        program.require_squares(&p);
        free.extend(product.unknown);
    }
    free
}

/// Rates in, `λ V̇` out.
type LinearInRates = Box<dyn Fn(&[Polynomial]) -> Affine>;

/// `λ V̇`, where only one of the two is unknown.
struct MultiplierTimes {
    degree: usize,
    times: LinearInRates,
    unknown: Option<Affine>,
}

/// Fixes `V` and looks for the largest level.
fn program_for_level(
    system: &Dynamics,
    v: &Polynomial,
    degree: usize,
    fixed: Option<f64>,
) -> (Program, Affine, Vec<Affine>) {
    let n = v.dimension();
    let mut program = Program::new(n);
    let level = match fixed {
        Some(level) => Polynomial::constant(n, level).into(),
        None => program.number(),
    };
    let highest = |piece: &Piece| v.along(&piece.rates).degree();
    let falls: Vec<_> = system.pieces.iter().map(highest).collect();
    let multipliers = require_fall(
        &mut program,
        system,
        &v.clone().into(),
        &level,
        v.degree(),
        |program, k| {
            let lambda = program.polynomial(&monomials(n, 0..=degree));
            let (v, unknown) = (v.clone(), Some(lambda.clone()));
            MultiplierTimes {
                degree: degree + falls[k],
                times: Box::new(move |rates| &lambda * &v.along(rates)),
                unknown,
            }
        },
    );
    if fixed.is_none() {
        program.maximize(&level);
    }
    (program, level, multipliers)
}

/// The largest level of `v`, which should be about 1, and a proof for one slightly below.
fn prove_level(system: &Dynamics, v: &Polynomial, degree: usize) -> Result<Level, NoSolution> {
    let (program, level, _) = program_for_level(system, v, degree, None);
    let highest = program.solve()?.number(&level);
    if highest.is_nan() || highest <= 0.0 {
        return Err(NoSolution::Infeasible);
    }
    // At the highest level there is no room for rounding, so step back until there is.
    for back in [1e-4, 1e-3, 1e-2, 5e-2] {
        let level = highest * (1.0 - back);
        let (program, _, multipliers) = program_for_level(system, v, degree, Some(level));
        let Ok(solution) = program.solve_inside() else {
            continue;
        };
        if solution.is_proof() {
            return Ok(Level {
                proven: level,
                highest,
                multipliers: multipliers.iter().map(|m| solution.value(m)).collect(),
                certificates: solution.certificates().to_vec(),
            });
        }
    }
    Err(NoSolution::Stuck)
}

/// `T` and its inverse, such that `V(T z) = |z|²` up to higher powers.
fn stretch<const N: usize>(
    p: &SMatrix<f64, N, N>,
) -> Option<(SMatrix<f64, N, N>, SMatrix<f64, N, N>)> {
    // P = L Lᵀ and x = L⁻ᵀ z.
    let back = p.cholesky()?.l().transpose();
    Some((back.try_inverse()?, back))
}

/// `T` and its inverse, such that the edge `V(T z) = level` is about the unit sphere.
///
/// The part of degree 2 says little about the edge if `V` has higher powers, so then points on the edge decide.
fn frame<const N: usize>(
    v: &Polynomial,
    level: f64,
) -> Option<(SMatrix<f64, N, N>, SMatrix<f64, N, N>)> {
    let first = stretch(&(v.quadratic_part::<N>() / level))?;
    if v.degree() <= 2 {
        return Some(first);
    }
    let mut t = SMatrix::identity();
    for _ in 0..3 {
        let mut sum = SMatrix::<f64, N, N>::zeros();
        let edge = directions::<N>(100);
        for d in &edge {
            let d: SVector<f64, N> = t * d;
            let x = d * first_crossing(|r| v.at((d * r).as_slice()) - level)?;
            sum += x * x.transpose();
        }
        // On the unit sphere, the average of z zᵀ is 1/N.
        t = (sum * (N as f64 / edge.len() as f64)).cholesky()?.l();
    }
    Some((t, t.try_inverse()?))
}

/// The largest set `V(x) ≤ ρ` that is proven to end at 0, for a given `V`.
///
/// `multiplier` is the degree of the polynomial that limits the claim to the set. Start with 2, or 0 for a cubic system with
/// one state, and raise it by 2 until the level stays the same.
///
/// The condition is `|x|²ᵈ (V − ρ) − λ V̇` = a sum of squares, with an unknown polynomial `λ` (the
/// equality-constrained formulation), so `ρ` comes out of one convex program and not out of a search. Variables
/// are scaled so that `V` looks like `|x|²`. The result is proven for a `ρ` slightly below the best one, see [`Region`].
///
/// # Errors
///
/// [`NoRegion`] says why there is none.
///
/// # Panics
///
/// If `v` or the system do not have `N` variables.
pub fn largest_level<const N: usize>(
    v: &Polynomial,
    system: &Dynamics,
    multiplier: usize,
) -> Result<Region<N>, NoRegion> {
    let found = scaled_level::<N>(v, system, multiplier)?;
    Ok(Region {
        v: v.clone(),
        level: found.level.proven * found.scale,
        highest: found.level.highest * found.scale,
        certificates: found.level.certificates,
    })
}

struct Scaled<const N: usize> {
    /// With `V` in multiples of `scale`.
    level: Level,
    scale: f64,
    /// The system in the scaled variables.
    system: Dynamics,
    v: Polynomial,
    back: SMatrix<f64, N, N>,
}

fn scaled_level<const N: usize>(
    v: &Polynomial,
    system: &Dynamics,
    multiplier: usize,
) -> Result<Scaled<N>, NoRegion> {
    let p = v.quadratic_part::<N>();
    if p.cholesky().is_none() || v.terms().any(|(m, _)| m.degree() < 2) || !system.is_attractive(&p)
    {
        return Err(NoRegion::NotAttractive);
    }
    // The solver wants numbers around 1, so V is measured in multiples of a first guess. A wrong one shows.
    let guess = if system.equal.is_empty() {
        crossing_level::<N>(v, system).ok_or(NoRegion::NoEdge)?
    } else {
        1.0
    };
    let mut scales = vec![
        guess,
        guess * 0.1,
        guess * 10.0,
        guess * 0.01,
        guess * 100.0,
    ];
    let mut corrections = 3;
    let mut problem = NoRegion::NotProven;
    while !scales.is_empty() {
        let scale = scales.remove(0);
        let (t, back) = frame::<N>(v, scale).ok_or(NoRegion::NotAttractive)?;
        let system = system.stretched(&t, &back);
        let scaled = (v.substitute(&linear_map(&t)) * (1.0 / scale)).without_tiny(1e-14);
        match prove_level(&system, &scaled, multiplier) {
            Ok(level) => {
                if corrections > 0 && !(0.3..3.0).contains(&level.highest) {
                    corrections -= 1;
                    scales.insert(0, scale * level.highest);
                    continue;
                }
                return Ok(Scaled {
                    level,
                    scale,
                    system,
                    v: scaled,
                    back,
                });
            }
            Err(NoSolution::Unbounded) => problem = NoRegion::NoEdge,
            Err(_) => {}
        }
    }
    Err(problem)
}

/// A few directions that cover the sphere: in the plane evenly, otherwise along the axes and at random but always the
/// same. With `count = 0`, only the axes.
fn directions<const N: usize>(count: usize) -> Vec<SVector<f64, N>> {
    use rand::{SeedableRng, rngs::StdRng};
    if N == 2 && count > 0 {
        let angle = |k: usize| std::f64::consts::TAU * k as f64 / count as f64;
        let on_circle = |k| SVector::from_fn(|i, _| [angle(k).cos(), angle(k).sin()][i]);
        return (0..count).map(on_circle).collect();
    }
    let axes = (0..2 * N).map(|k| {
        let mut axis = SVector::zeros();
        axis[k / 2] = if k % 2 == 0 { 1.0 } else { -1.0 };
        axis
    });
    let mut rng = StdRng::seed_from_u64(0);
    let more = if N == 1 { 0 } else { count };
    axes.chain((0..more).map(|_| random_direction(&mut rng)))
        .collect()
}

fn random_direction<const N: usize>(rng: &mut impl Rng) -> SVector<f64, N> {
    loop {
        let d = SVector::<f64, N>::from_fn(|_, _| rng.sample(StandardNormal));
        if d.norm() > 1e-6 {
            return d.normalize();
        }
    }
}

/// A rough guess of the level: the smallest `V` where it stops falling, along a few directions.
fn crossing_level<const N: usize>(v: &Polynomial, system: &Dynamics) -> Option<f64> {
    let (t, _) = frame::<N>(v, 1.0)?;
    let slopes: Vec<_> = (0..N).map(|i| v.derivative(i)).collect();
    let mut lowest: Option<f64> = None;
    for d in directions::<N>(200) {
        let d = t * d;
        let change = |r: f64| {
            let x = d * r;
            let rates = system.rates(&x);
            (0..N).map(|i| slopes[i].at(x.as_slice()) * rates[i]).sum()
        };
        if let Some(r) = first_crossing(change) {
            let level = v.at((d * r).as_slice());
            lowest = Some(lowest.map_or(level, |l| l.min(level)));
        }
    }
    lowest.filter(|&l| l > 0.0)
}

/// Like [`largest_level`], but with a multiplier that is a sum of squares and a search over `ρ` by bisection:
/// `−V̇ + λ (V − ρ)` = a sum of squares (the S-procedure).
///
/// It takes about 15 programs instead of 2, and they are larger. Its advantages: each level that it accepts is
/// proven, it needs no strict fall at 0 to start with, and `λ` is what [`design`] needs.
///
/// # Errors
///
/// [`NoRegion`] says why there is none.
///
/// # Panics
///
/// If `v` or the system do not have `N` variables, or the degree of the multiplier is odd.
pub fn largest_level_by_search<const N: usize>(
    v: &Polynomial,
    system: &Dynamics,
    multiplier: usize,
) -> Result<Region<N>, NoRegion> {
    assert!(multiplier.is_multiple_of(2), "squares have an even degree");
    let p = v.quadratic_part::<N>();
    if p.cholesky().is_none() || v.terms().any(|(m, _)| m.degree() < 2) {
        return Err(NoRegion::NotAttractive);
    }
    let scale = if system.equal.is_empty() {
        crossing_level::<N>(v, system).ok_or(NoRegion::NoEdge)?
    } else {
        scaled_level::<N>(v, system, multiplier)?.scale
    };
    let (t, back) = frame::<N>(v, scale).ok_or(NoRegion::NotAttractive)?;
    let system = system.stretched(&t, &back);
    let scaled = (v.substitute(&linear_map(&t)) * (1.0 / scale)).without_tiny(1e-14);
    let prove = |level: f64| {
        let mut program = Program::new(N);
        for piece in &system.pieces {
            let fall = -scaled.along(&piece.rates);
            let lambda = program.squares(&monomials(N, 0..=multiplier / 2));
            let mut p = lambda * &(scaled.clone() - level) + &fall;
            let total = fall.degree().max(multiplier + scaled.degree());
            for g in &piece.inside {
                let room = (total - g.degree().min(total)) / 2;
                p = p - &(program.squares(&monomials(N, 0..=room)) * g);
            }
            for h in &system.equal {
                let room = total - h.degree().min(total);
                p = p - &(program.polynomial(&monomials(N, 0..=room)) * h);
            }
            program.require_squares(&p);
        }
        program.solve_inside().ok().filter(Solution::is_proof)
    };
    let (level, solution) = bisect(1.0, prove).ok_or(NoRegion::NotProven)?;
    Ok(Region {
        v: v.clone(),
        level: level * scale,
        highest: level * scale,
        certificates: solution.certificates().to_vec(),
    })
}

/// The largest number for which `prove` has an answer, to 4 digits, and that answer. `guess` is where to start.
fn bisect<T>(guess: f64, mut prove: impl FnMut(f64) -> Option<T>) -> Option<(f64, T)> {
    let mut best = None;
    let (mut low, mut high) = (0.0, guess * 1.05);
    // First double until it fails, or halve until it works.
    for _ in 0..12 {
        match prove(high) {
            Some(answer) => {
                best = Some((high, answer));
                low = high;
                high *= 2.0;
            }
            None if best.is_some() => break,
            None => {
                let middle = 0.5 * high;
                if let Some(answer) = prove(middle) {
                    best = Some((middle, answer));
                    low = middle;
                    break;
                }
                high = middle;
            }
        }
    }
    best.as_ref()?;
    while high - low > 1e-4 * high {
        let middle = 0.5 * (low + high);
        if let Some(answer) = prove(middle) {
            best = Some((middle, answer));
            low = middle;
        } else {
            high = middle;
        }
    }
    best
}

/// Makes a region larger by changing the shape of `V`, in turns with the multipliers (bilinear alternations).
///
/// It starts with [`largest_level`] for `v`. Then it fixes the multiplier `λ` and looks for the `V` of degree `degree` that is
/// lowest on the edge of the region so far, which pushes the edge outward, and so on, up to `rounds` times or until
/// the edge hardly moves. Returns all regions, from the first to the last, each of them proven.
///
/// The condition stays true from one half of a round to the next, so the average of `V` on the last edge never gets worse. But
/// this is a local search, and another `V` may be better. The new region need not contain the one before.
///
/// # Errors
///
/// [`NoRegion`] if not even the first `v` gives a region.
///
/// # Panics
///
/// If `degree` is odd or less than 2, or something does not have `N` variables.
pub fn grow<const N: usize>(
    v: &Polynomial,
    system: &Dynamics,
    degree: usize,
    multiplier: usize,
    rounds: usize,
) -> Result<Vec<Region<N>>, NoRegion> {
    assert!(
        degree >= 2 && degree.is_multiple_of(2),
        "V needs an even degree"
    );
    let region = |v: &Polynomial, found: &Scaled<N>| Region {
        v: v.clone(),
        level: found.level.proven * found.scale,
        highest: found.level.highest * found.scale,
        certificates: found.level.certificates.clone(),
    };
    let mut found = scaled_level::<N>(v, system, multiplier)?;
    let mut regions = vec![region(v, &found)];
    for _ in 0..rounds {
        // In scaled variables, with the edge at 1.
        let old = &found.v * (1.0 / found.level.proven);
        let points: Vec<SVector<f64, N>> = if degree == 2 && old.degree() == 2 {
            // The average over the axes is the trace.
            directions(0)
        } else {
            directions(60)
        };
        let points: Vec<_> = points
            .into_iter()
            .filter_map(|d| first_crossing(|r| old.at((d * r).as_slice()) - 1.0).map(|r| d * r))
            .collect();
        let mut program = Program::new(N);
        let next = program.squares(&monomials(N, 1..=degree / 2));
        let one = Affine::from(Polynomial::constant(N, 1.0));
        let multipliers = &found.level.multipliers;
        let falls = found.system.pieces.iter().zip(multipliers).map(|(p, m)| {
            let rates = p.rates.iter().map(Polynomial::degree).max().unwrap_or(0);
            m.degree() + degree - 1 + rates
        });
        let falls: Vec<_> = falls.collect();
        require_fall(&mut program, &found.system, &next, &one, degree, |_, k| {
            let (lambda, v) = (multipliers[k].clone(), next.clone());
            MultiplierTimes {
                degree: falls[k],
                times: Box::new(move |rates| v.along(rates) * &lambda),
                unknown: None,
            }
        });
        let sum = points
            .iter()
            .map(|x| next.at(x.as_slice()))
            .reduce(|a, b| a + b)
            .expect("there are directions");
        let average = sum * (1.0 / points.len() as f64);
        program.minimize(&average);
        let Ok(solution) = program.solve() else {
            break;
        };
        let gain = 1.0 - solution.number(&average);
        // The conditions are linear in V, and the old V has room in them, so a mixture has some, too. Then back to
        // the original variables.
        let v = (solution.value(&next) * 0.9 + &old * 0.1)
            .without_tiny(1e-9)
            .substitute(&linear_map(&found.back));
        let Ok(better) = scaled_level::<N>(&v, system, multiplier) else {
            break;
        };
        found = better;
        regions.push(region(&v, &found));
        if gain < 1e-4 {
            break;
        }
    }
    Ok(regions)
}

/// An estimate of the largest level by sampling, for any `ẋ = rates(x)` and `V = xᵀ P x`: the lowest `V` among
/// the points where `V` stops falling, or `farthest` if there is none below.
///
/// It looks along `count` directions, two thirds of them at random and the rest closer and closer to the worst one so far.
/// The true level is at most this value, so it is an upper limit for what [`largest_level`] can prove for the
/// same system. It is no proof: a narrow spot between two directions is missed.
///
/// # Panics
///
/// If `p` has an eigenvalue that is not positive.
pub fn sampled_level<const N: usize>(
    rates: impl Fn(&SVector<f64, N>) -> SVector<f64, N>,
    p: &SMatrix<f64, N, N>,
    farthest: f64,
    count: usize,
    rng: &mut impl Rng,
) -> f64 {
    const STEPS: u32 = 200;
    let (t, _) = stretch(p).expect("P must be positive definite");
    let rises = |x: &SVector<f64, N>| (p * x).dot(&rates(x)) >= 0.0;
    let mut lowest = farthest.sqrt();
    let mut worst: SVector<f64, N> = random_direction(rng);
    let first = count * 2 / 3;
    for k in 0..count {
        let direction: SVector<f64, N> = if k < first {
            random_direction(rng)
        } else {
            let spread = 0.3 * 1e-3_f64.powf((k - first) as f64 / (count - first) as f64);
            (worst + random_direction::<N>(rng) * spread).normalize()
        };
        let along: SVector<f64, N> = t * direction;
        let step = lowest / f64::from(STEPS);
        let Some(crossed) = (1..=STEPS).find(|&i| rises(&(along * (step * f64::from(i))))) else {
            continue;
        };
        let (mut low, mut high) = (step * f64::from(crossed - 1), step * f64::from(crossed));
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            if rises(&(along * middle)) {
                high = middle;
            } else {
                low = middle;
            }
        }
        if high < lowest {
            (lowest, worst) = (high, direction);
        }
    }
    lowest * lowest
}

/// The volume of `xᵀ P x ≤ level`, to compare regions.
///
/// # Panics
///
/// If the determinant of `p` is not positive.
pub fn volume<const N: usize>(p: &SMatrix<f64, N, N>, level: f64) -> f64 {
    let determinant = DMatrix::from_column_slice(N, N, p.as_slice()).determinant();
    assert!(determinant > 0.0, "P must be positive definite");
    // Volume of the unit ball from that two dimensions below.
    let mut ball = if N.is_multiple_of(2) { 1.0 } else { 2.0 };
    let mut n = if N.is_multiple_of(2) { 2 } else { 3 };
    while n <= N {
        ball *= std::f64::consts::TAU / n as f64;
        n += 2;
    }
    ball * level.powf(0.5 * N as f64) / determinant.sqrt()
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};
    use skeg::nalgebra::{matrix, vector};

    use super::*;

    fn cubic() -> Dynamics {
        let [x] = Polynomial::variables();
        Dynamics::smooth(vec![x.power(3) - x])
    }

    #[test]
    fn volumes_of_balls() {
        use std::f64::consts::PI;
        assert!((volume(&matrix![1.0], 4.0) - 4.0).abs() < 1e-12);
        assert!((volume(&SMatrix::<f64, 2, 2>::identity(), 4.0) - 4.0 * PI).abs() < 1e-12);
        let quarter = SMatrix::<f64, 3, 3>::identity() * 0.25;
        assert!((volume(&quarter, 1.0) - 32.0 / 3.0 * PI).abs() < 1e-12);
        assert!((volume(&SMatrix::<f64, 4, 4>::identity(), 1.0) - PI * PI / 2.0).abs() < 1e-12);
    }

    #[test]
    fn both_formulations_find_the_edge_of_the_cubic() {
        for scale in [1e-3, 1.0, 500.0] {
            let v = Polynomial::quadratic(&matrix![scale]);
            let region = largest_level::<1>(&v, &cubic(), 0).unwrap();
            assert!((region.highest / scale - 1.0).abs() < 1e-6, "{region:?}");
            assert!(region.level < scale && region.level > 0.999 * scale);
            let region = largest_level_by_search::<1>(&v, &cubic(), 2).unwrap();
            assert!(region.level < scale && region.level > 0.999 * scale);
        }
    }

    #[test]
    fn what_does_not_attract_has_no_region() {
        let [x] = Polynomial::variables();
        let v = &x * &x;
        let away = Dynamics::smooth(vec![x.clone()]);
        assert_eq!(
            largest_level::<1>(&v, &away, 0),
            Err(NoRegion::NotAttractive)
        );
        assert_eq!(
            largest_level::<1>(&-&v, &cubic(), 0),
            Err(NoRegion::NotAttractive)
        );
        let everywhere = Dynamics::smooth(vec![-x.clone() - x.power(3)]);
        assert_eq!(
            largest_level::<1>(&v, &everywhere, 0),
            Err(NoRegion::NoEdge)
        );
    }

    #[test]
    fn a_clipped_input_loses_against_gravity() {
        // ẋ = x + u with u = −2x between −1 and 1.5: x comes back between −1.5 and 1, so V = x² up to 1.
        let [x, u] = Polynomial::variables();
        let policy = Polynomial::variables::<1>()[0].clone() * -2.0;
        let system =
            Dynamics::saturated::<1, 1>(&[x + u], &[policy], &vector![-1.0], &vector![1.5]);
        assert_eq!(system.pieces.len(), 3);
        for x in [-3.0, -0.6, 0.2, 0.7, 5.0] {
            let u = f64::clamp(-2.0 * x, -1.0, 1.5);
            assert!((system.rates(&vector![x])[0] - (x + u)).abs() < 1e-12);
        }
        let v = Polynomial::quadratic(&matrix![1.0]);
        let region = largest_level::<1>(&v, &system, 2).unwrap();
        assert!((region.highest - 1.0).abs() < 1e-5, "{region:?}");
        let region = largest_level_by_search::<1>(&v, &system, 2).unwrap();
        assert!((region.level - 1.0).abs() < 1e-3, "{region:?}");
        let mut rng = StdRng::seed_from_u64(0);
        let sampled = sampled_level(|x| system.rates(x), &matrix![1.0], 100.0, 20, &mut rng);
        assert!((sampled - 1.0).abs() < 1e-9);
    }
}
