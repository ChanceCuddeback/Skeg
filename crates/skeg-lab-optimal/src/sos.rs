//! Polynomials that are sums of squares, and so never negative.
//!
//! Whether a polynomial of several variables is never negative is hard to decide. Whether it is a sum of
//! squares is a semidefinite program: `p(x) = m(x)ᵀ Q m(x)` with a list of monomials `m` and a matrix `Q`
//! without negative eigenvalues (the Gram matrix). A [`Program`] can have unknown coefficients in `p`, as long as they
//! enter linearly. That is how to search for Lyapunov functions, and for the multipliers that limit a
//! claim to a region (the S-procedure). [`region`](crate::region) does this for regions of attraction.
//!
//! ```
//! use skeg_lab_optimal::sos::{Polynomial, Program};
//!
//! // The lowest value of x⁴ − 4x² + y² + 5 is 1: the largest c for which p − c is a sum of squares.
//! let [x, y] = Polynomial::variables();
//! let p = &x.power(4) - &(&x * &x) * 4.0 + &y * &y + 5.0;
//! let mut program = Program::new(2);
//! let c = program.number();
//! program.require_squares(&(c.clone() * -1.0 + &p));
//! program.maximize(&c);
//! assert!((program.solve()?.number(&c) - 1.0).abs() < 1e-7);
//! # Ok::<(), skeg_lab_optimal::sdp::NoSolution>(())
//! ```
//!
//! # "Solved" is not a proof
//!
//! A solver meets its constraints up to a tolerance, and the best answer lies on the edge, where the smallest
//! eigenvalue of `Q` is 0 and may as well be −1e-9. So each [`Solution`] has a [`Certificate`] per
//! sum of squares, which moves `Q` until the products give `p` exactly and then checks its eigenvalues with a margin for
//! rounding. To get one that holds, step back a little from the best value, fix it, and let
//! [`Program::solve_inside`] look for the point with the largest smallest eigenvalue.
//!
//! # What it cannot do
//!
//! * Some polynomials are never negative and still no sum of squares, as Motzkin's `x⁴y² + x²y⁴ + 1 − 3x²y²`.
//!   So "no" means "not shown", not "wrong".
//! * The number of monomials grows quickly: degree 6 in 4 variables is routine, degree 8 in 6 is out of reach.
//! * Where `p` is 0, so is `Q` along `m(x)`, and nothing is left as a margin. Leave out the monomials that make
//!   it so ([`Program::require_squares_of`]).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    ops::{Add, Mul, Neg, RangeInclusive, Sub},
};

use nalgebra::{DMatrix, SMatrix};

use crate::sdp::{self, NoSolution, Sdp, Unknown, smallest_eigenvalue};

/// A product of powers of the variables, such as `x² y`.
///
/// Sorted by degree, and then with high powers of the first variables first.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Monomial(Vec<u8>);

impl Monomial {
    /// The product of the variables with these powers.
    pub fn new(powers: &[u8]) -> Self {
        Self(powers.to_vec())
    }

    /// The power of each variable.
    pub fn powers(&self) -> &[u8] {
        &self.0
    }

    /// The variables with an odd power, as bits. Their signs decide the sign of the monomial.
    fn parity(&self) -> u64 {
        let odd = self
            .0
            .iter()
            .enumerate()
            .filter(|(_, power)| *power % 2 == 1);
        odd.fold(0, |set, (i, _)| set ^ (1 << (i % 64)))
    }

    /// The sum of the powers.
    pub fn degree(&self) -> usize {
        self.0.iter().map(|&p| usize::from(p)).sum()
    }

    /// Its value at `x`.
    pub fn at(&self, x: &[f64]) -> f64 {
        let powers = self.0.iter().zip(x);
        powers.map(|(&p, x)| x.powi(i32::from(p))).product()
    }

    fn times(&self, other: &Self) -> Self {
        Self(self.0.iter().zip(&other.0).map(|(a, b)| a + b).collect())
    }
}

impl Ord for Monomial {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let by_degree = self.degree().cmp(&other.degree());
        by_degree.then_with(|| other.0.cmp(&self.0))
    }
}

impl PartialOrd for Monomial {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// All monomials of `variables` variables whose degree is in this range, sorted.
pub fn monomials(variables: usize, degrees: RangeInclusive<usize>) -> Vec<Monomial> {
    fn extend(powers: &mut Vec<u8>, left: usize, variables: usize, out: &mut Vec<Monomial>) {
        if powers.len() == variables {
            out.push(Monomial(powers.clone()));
            return;
        }
        for power in 0..=left {
            powers.push(power as u8);
            extend(powers, left - power, variables, out);
            powers.pop();
        }
    }
    let mut out = Vec::new();
    extend(&mut Vec::new(), *degrees.end(), variables, &mut out);
    out.retain(|m| degrees.contains(&m.degree()));
    out.sort();
    out
}

/// A polynomial of several variables with numbers as coefficients.
///
/// `+`, `−` and `×` work on values and references, and with plain numbers. All operands must have the
/// same number of variables. Printed with `{:.3}`, it reads like `1.000 x0² − 2.000 x0 x1`.
#[derive(Clone, Debug, PartialEq)]
pub struct Polynomial {
    variables: usize,
    /// No coefficient is 0.
    terms: BTreeMap<Monomial, f64>,
}

impl Polynomial {
    /// The polynomial that is 0 everywhere.
    pub fn zero(variables: usize) -> Self {
        Self {
            variables,
            terms: BTreeMap::new(),
        }
    }

    /// The same value everywhere.
    pub fn constant(variables: usize, value: f64) -> Self {
        Self::from_terms(variables, [(Monomial(vec![0; variables]), value)])
    }

    /// The sum of monomials times numbers.
    ///
    /// # Panics
    ///
    /// If a monomial has another number of variables.
    pub fn from_terms(variables: usize, terms: impl IntoIterator<Item = (Monomial, f64)>) -> Self {
        let mut sum = Self::zero(variables);
        for (monomial, value) in terms {
            assert_eq!(monomial.0.len(), variables, "wrong number of variables");
            sum.add_term(monomial, value);
        }
        sum
    }

    /// The variables `x₀, x₁, …` as polynomials.
    pub fn variables<const N: usize>() -> [Self; N] {
        std::array::from_fn(|i| {
            let mut powers = vec![0; N];
            powers[i] = 1;
            Self::from_terms(N, [(Monomial(powers), 1.0)])
        })
    }

    /// `xᵀ P x`.
    pub fn quadratic<const N: usize>(p: &SMatrix<f64, N, N>) -> Self {
        let x = Self::variables::<N>();
        let mut sum = Self::zero(N);
        for i in 0..N {
            for j in 0..N {
                sum = sum + &(&x[i] * &x[j]) * p[(i, j)];
            }
        }
        sum
    }

    /// The symmetric `P` whose `xᵀ P x` is the part of degree 2.
    ///
    /// # Panics
    ///
    /// If the number of variables is not `N`.
    pub fn quadratic_part<const N: usize>(&self) -> SMatrix<f64, N, N> {
        assert_eq!(self.variables, N, "wrong number of variables");
        SMatrix::from_fn(|i, j| {
            let mut powers = vec![0; N];
            powers[i] += 1;
            powers[j] += 1;
            self.coefficient(&powers) * if i == j { 1.0 } else { 0.5 }
        })
    }

    fn add_term(&mut self, monomial: Monomial, value: f64) {
        if value == 0.0 {
            return;
        }
        let entry = self.terms.entry(monomial);
        let sum = match entry {
            std::collections::btree_map::Entry::Vacant(e) => {
                e.insert(value);
                return;
            }
            std::collections::btree_map::Entry::Occupied(e) => e,
        };
        let total = sum.get() + value;
        if total == 0.0 {
            sum.remove();
        } else {
            *sum.into_mut() = total;
        }
    }

    /// Number of variables, whether they appear or not.
    pub fn dimension(&self) -> usize {
        self.variables
    }

    /// The monomials that appear, with their coefficients, sorted.
    pub fn terms(&self) -> impl Iterator<Item = (&Monomial, f64)> {
        self.terms.iter().map(|(m, &c)| (m, c))
    }

    /// The coefficient of the monomial with these powers.
    pub fn coefficient(&self, powers: &[u8]) -> f64 {
        self.terms
            .get(&Monomial::new(powers))
            .copied()
            .unwrap_or(0.0)
    }

    /// The highest degree of a monomial, or 0 if there is none.
    pub fn degree(&self) -> usize {
        self.terms.keys().map(Monomial::degree).max().unwrap_or(0)
    }

    /// The largest coefficient without its sign.
    pub fn size(&self) -> f64 {
        self.terms.values().fold(0.0, |a, c| c.abs().max(a))
    }

    /// Its value at `x`.
    ///
    /// # Panics
    ///
    /// If `x` has another number of variables.
    pub fn at(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.variables, "wrong number of variables");
        self.terms.iter().map(|(m, c)| c * m.at(x)).sum()
    }

    /// The product of `n` copies.
    #[must_use]
    pub fn power(&self, n: usize) -> Self {
        (0..n).fold(Self::constant(self.variables, 1.0), |p, _| &p * self)
    }

    /// The derivative with respect to variable `i`.
    #[must_use]
    pub fn derivative(&self, i: usize) -> Self {
        let mut sum = Self::zero(self.variables);
        for (monomial, value) in &self.terms {
            let power = monomial.0[i];
            if power > 0 {
                let mut lower = monomial.clone();
                lower.0[i] -= 1;
                sum.add_term(lower, value * f64::from(power));
            }
        }
        sum
    }

    /// How fast it changes while the variables change with these rates: `Σᵢ ∂p/∂xᵢ · ratesᵢ` (the Lie derivative).
    ///
    /// # Panics
    ///
    /// If there is not one rate for each variable.
    #[must_use]
    pub fn along(&self, rates: &[Self]) -> Self {
        assert_eq!(rates.len(), self.variables, "one rate per variable");
        let slopes = rates.iter().enumerate();
        slopes.fold(Self::zero(self.variables), |sum, (i, rate)| {
            sum + &self.derivative(i) * rate
        })
    }

    /// The polynomial with each variable replaced by a polynomial, which may have other variables.
    ///
    /// # Panics
    ///
    /// If there is not one replacement for each variable, or there is no variable.
    #[must_use]
    pub fn substitute(&self, replacements: &[Self]) -> Self {
        assert_eq!(replacements.len(), self.variables, "one for each variable");
        let variables = replacements[0].variables;
        // Powers are used many times.
        let powers: Vec<Vec<Self>> = replacements
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let highest = self.terms.keys().map(|m| m.0[i]).max().unwrap_or(0);
                let mut list = vec![Self::constant(variables, 1.0)];
                for k in 0..usize::from(highest) {
                    list.push(&list[k] * r);
                }
                list
            })
            .collect();
        let mut sum = Self::zero(variables);
        for (monomial, &value) in &self.terms {
            let mut product = Self::constant(variables, value);
            for (list, &power) in powers.iter().zip(&monomial.0) {
                if power > 0 {
                    product = &product * &list[usize::from(power)];
                }
            }
            sum = sum + product;
        }
        sum
    }

    /// Without the terms that are smaller than `relative` times the largest, which rounding leaves behind.
    #[must_use]
    pub fn without_tiny(mut self, relative: f64) -> Self {
        let limit = relative * self.size();
        self.terms.retain(|_, c| c.abs() > limit);
        self
    }

    /// Adds `factor` times the coefficients of `other` without their signs.
    fn add_sizes(&mut self, other: &Self, factor: f64) {
        for (monomial, value) in &other.terms {
            self.add_term(monomial.clone(), (value * factor).abs());
        }
    }
}

impl fmt::Display for Polynomial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.terms.is_empty() {
            return write!(f, "0");
        }
        for (k, (monomial, value)) in self.terms.iter().enumerate() {
            let sign = match (k, *value < 0.0) {
                (0, true) => "−",
                (0, false) => "",
                (_, true) => " − ",
                (_, false) => " + ",
            };
            write!(f, "{sign}")?;
            fmt::Display::fmt(&value.abs(), f)?;
            for (i, &power) in monomial.0.iter().enumerate() {
                match power {
                    0 => {}
                    1 => write!(f, " x{i}")?,
                    2 => write!(f, " x{i}²")?,
                    3 => write!(f, " x{i}³")?,
                    _ => write!(f, " x{i}^{power}")?,
                }
            }
        }
        Ok(())
    }
}

/// Implements an operator for all combinations of values and references from the one for two references.
macro_rules! operators {
    ($trait:ident, $method:ident, $left:ty, $right:ty) => {
        impl $trait<$right> for $left {
            type Output = $left;
            fn $method(self, other: $right) -> $left {
                (&self).$method(&other)
            }
        }
        impl $trait<&$right> for $left {
            type Output = $left;
            fn $method(self, other: &$right) -> $left {
                (&self).$method(other)
            }
        }
        impl $trait<$right> for &$left {
            type Output = $left;
            fn $method(self, other: $right) -> $left {
                self.$method(&other)
            }
        }
    };
}

impl Add for &Polynomial {
    type Output = Polynomial;

    fn add(self, other: Self) -> Polynomial {
        assert_eq!(self.variables, other.variables, "different variables");
        let mut sum = self.clone();
        for (monomial, &value) in &other.terms {
            sum.add_term(monomial.clone(), value);
        }
        sum
    }
}

impl Sub for &Polynomial {
    type Output = Polynomial;

    fn sub(self, other: Self) -> Polynomial {
        self + &-other
    }
}

impl Mul for &Polynomial {
    type Output = Polynomial;

    fn mul(self, other: Self) -> Polynomial {
        assert_eq!(self.variables, other.variables, "different variables");
        let mut sum = Polynomial::zero(self.variables);
        for (a, x) in &self.terms {
            for (b, y) in &other.terms {
                sum.add_term(a.times(b), x * y);
            }
        }
        sum
    }
}

operators!(Add, add, Polynomial, Polynomial);
operators!(Sub, sub, Polynomial, Polynomial);
operators!(Mul, mul, Polynomial, Polynomial);

impl Mul<f64> for &Polynomial {
    type Output = Polynomial;

    fn mul(self, factor: f64) -> Polynomial {
        let mut product = self.clone();
        product.terms.values_mut().for_each(|c| *c *= factor);
        product.terms.retain(|_, c| *c != 0.0);
        product
    }
}

impl Mul<f64> for Polynomial {
    type Output = Self;

    fn mul(self, factor: f64) -> Self {
        &self * factor
    }
}

impl Add<f64> for Polynomial {
    type Output = Self;

    fn add(mut self, value: f64) -> Self {
        self.add_term(Monomial(vec![0; self.variables]), value);
        self
    }
}

impl Sub<f64> for Polynomial {
    type Output = Self;

    fn sub(self, value: f64) -> Self {
        self + -value
    }
}

impl Neg for &Polynomial {
    type Output = Polynomial;

    fn neg(self) -> Polynomial {
        self * -1.0
    }
}

impl Neg for Polynomial {
    type Output = Self;

    fn neg(self) -> Self {
        &self * -1.0
    }
}

/// A polynomial with coefficients that depend linearly on the unknowns of a [`Program`].
///
/// It can be added to others and multiplied by known polynomials, but not by another one with unknowns:
/// that would not be linear. To search for both factors, fix one and solve for the other in turn.
#[derive(Clone, Debug, PartialEq)]
pub struct Affine {
    known: Polynomial,
    parts: BTreeMap<Unknown, Polynomial>,
}

impl From<Polynomial> for Affine {
    fn from(known: Polynomial) -> Self {
        Self {
            known,
            parts: BTreeMap::new(),
        }
    }
}

impl Affine {
    /// Applies a linear map from polynomials to polynomials, such as an integral.
    #[must_use]
    pub fn map(&self, linear: impl Fn(&Polynomial) -> Polynomial) -> Self {
        let parts = self.parts.iter().map(|(&u, p)| (u, linear(p)));
        Self {
            known: linear(&self.known),
            parts: parts.collect(),
        }
    }

    /// See [`Polynomial::derivative`].
    #[must_use]
    pub fn derivative(&self, i: usize) -> Self {
        self.map(|p| p.derivative(i))
    }

    /// See [`Polynomial::along`].
    #[must_use]
    pub fn along(&self, rates: &[Polynomial]) -> Self {
        self.map(|p| p.along(rates))
    }

    /// The value at `x`, which depends on the unknowns.
    #[must_use]
    pub fn at(&self, x: &[f64]) -> Self {
        self.map(|p| Polynomial::constant(p.variables, p.at(x)))
    }

    /// Every monomial that can appear.
    fn support(&self) -> BTreeSet<&Monomial> {
        let all = self.parts.values().chain([&self.known]);
        all.flat_map(|p| p.terms.keys()).collect()
    }

    /// The coefficient of the monomial with these powers.
    #[must_use]
    pub fn coefficient(&self, powers: &[u8]) -> Self {
        self.map(|p| Polynomial::constant(p.variables, p.coefficient(powers)))
    }
}

impl Add<&Self> for Affine {
    type Output = Self;

    fn add(mut self, other: &Self) -> Self {
        self.known = self.known + &other.known;
        for (unknown, part) in &other.parts {
            let sum = match self.parts.remove(unknown) {
                Some(mine) => mine + part,
                None => part.clone(),
            };
            self.parts.insert(*unknown, sum);
        }
        self
    }
}

impl Add for Affine {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self + &other
    }
}

impl Sub<&Self> for Affine {
    type Output = Self;

    fn sub(self, other: &Self) -> Self {
        self + &(other * -1.0)
    }
}

impl Sub for Affine {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self - &other
    }
}

impl Add<&Polynomial> for Affine {
    type Output = Self;

    fn add(mut self, other: &Polynomial) -> Self {
        self.known = self.known + other;
        self
    }
}

impl Sub<&Polynomial> for Affine {
    type Output = Self;

    fn sub(mut self, other: &Polynomial) -> Self {
        self.known = self.known - other;
        self
    }
}

impl Mul<&Polynomial> for &Affine {
    type Output = Affine;

    fn mul(self, other: &Polynomial) -> Affine {
        self.map(|p| p * other)
    }
}

impl Mul<f64> for &Affine {
    type Output = Affine;

    fn mul(self, factor: f64) -> Affine {
        self.map(|p| p * factor)
    }
}

impl Mul<&Polynomial> for Affine {
    type Output = Self;

    fn mul(self, other: &Polynomial) -> Self {
        &self * other
    }
}

impl Mul<f64> for Affine {
    type Output = Self;

    fn mul(self, factor: f64) -> Self {
        &self * factor
    }
}

/// A search for polynomials under the condition that some others are sums of squares.
#[derive(Clone, Debug)]
pub struct Program {
    variables: usize,
    free: usize,
    /// The monomials of each Gram matrix, and the polynomial that it stands for.
    squares: Vec<(Vec<Monomial>, Affine)>,
    /// What must be 0 for all values of the variables.
    zeros: Vec<Affine>,
    cost: Affine,
}

impl Program {
    /// A search over polynomials with this many variables.
    pub fn new(variables: usize) -> Self {
        Self {
            variables,
            free: 0,
            squares: Vec::new(),
            zeros: Vec::new(),
            cost: Polynomial::zero(variables).into(),
        }
    }

    /// An unknown number.
    pub fn number(&mut self) -> Affine {
        self.polynomial(&[Monomial(vec![0; self.variables])])
    }

    /// A sum of these monomials with unknown coefficients.
    pub fn polynomial(&mut self, monomials: &[Monomial]) -> Affine {
        let mut sum = Affine::from(Polynomial::zero(self.variables));
        for monomial in monomials {
            let part = Polynomial::from_terms(self.variables, [(monomial.clone(), 1.0)]);
            sum.parts.insert(Unknown::Free(self.free), part);
            self.free += 1;
        }
        sum
    }

    /// `m(x)ᵀ Q m(x)` with an unknown `Q` without negative eigenvalues: an unknown sum of squares of
    /// polynomials with the monomials `m`.
    pub fn squares(&mut self, m: &[Monomial]) -> Affine {
        let gram = self.gram(m);
        self.squares.push((m.to_vec(), gram.clone()));
        gram
    }

    /// `mᵀ Q m` for the next Gram matrix.
    fn gram(&self, m: &[Monomial]) -> Affine {
        let mut sum = Affine::from(Polynomial::zero(self.variables));
        for i in 0..m.len() {
            for j in i..m.len() {
                let value = if i == j { 1.0 } else { 2.0 };
                let term = [(m[i].times(&m[j]), value)];
                sum.parts.insert(
                    Unknown::Entry(self.squares.len(), i, j),
                    Polynomial::from_terms(self.variables, term),
                );
            }
        }
        sum
    }

    /// Asks that `p` is a sum of squares. The monomials for it are those of the right degree. Those that cannot be
    /// needed are sorted out before solving.
    pub fn require_squares(&mut self, p: &Affine) {
        let support = p.support();
        let degrees = || support.iter().map(|m| m.degree());
        let low = degrees().min().unwrap_or(0).div_ceil(2);
        let high = degrees().max().unwrap_or(0) / 2;
        let highest = |i: usize| support.iter().map(|m| m.0[i]).max().unwrap_or(0) / 2;
        let limits: Vec<_> = (0..self.variables).map(highest).collect();
        let mut m = if low <= high {
            monomials(self.variables, low..=high)
        } else {
            Vec::new()
        };
        m.retain(|m| m.0.iter().zip(&limits).all(|(p, limit)| p <= limit));
        self.require_squares_of(p, &m);
    }

    /// Asks that `p` is a sum of squares of polynomials with the monomials `m`.
    ///
    /// Use it if you know a point where `p` is 0: every monomial in `m` should be 0 there, too.
    pub fn require_squares_of(&mut self, p: &Affine, m: &[Monomial]) {
        let gram = self.gram(m);
        self.squares.push((m.to_vec(), p.clone()));
        self.zeros.push(p.clone() - &gram);
    }

    /// Asks that `p` is 0 for all values of the variables. For a condition on numbers, use [`Affine::at`] or
    /// [`Affine::coefficient`] first.
    pub fn require_zero(&mut self, p: &Affine) {
        self.zeros.push(p.clone());
    }

    /// Looks for the largest value of a number, instead of an earlier goal.
    ///
    /// # Panics
    ///
    /// If it depends on the variables.
    pub fn maximize(&mut self, number: &Affine) {
        assert!(
            number.support().iter().all(|m| m.degree() == 0),
            "needs a number"
        );
        self.cost = number * -1.0;
    }

    /// Looks for the smallest value of a number, instead of an earlier goal.
    ///
    /// # Panics
    ///
    /// If it depends on the variables.
    pub fn minimize(&mut self, number: &Affine) {
        self.maximize(&(number * -1.0));
    }

    /// Finds the best answer.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] says which kind of failure it is.
    pub fn solve(&self) -> Result<Solution, NoSolution> {
        self.run(false)
    }

    /// Ignores the goal and finds the answer whose Gram matrices have the largest smallest eigenvalue, up to 1. That is
    /// the one whose [`Certificate`]s have the most room for rounding.
    ///
    /// # Errors
    ///
    /// [`NoSolution`] says which kind of failure it is.
    pub fn solve_inside(&self) -> Result<Solution, NoSolution> {
        self.run(true)
    }

    fn run(&self, inside: bool) -> Result<Solution, NoSolution> {
        let reduced = Reduced::new(self)?;
        let mut sdp = Sdp::new();
        // For each row of a Gram matrix that is left, its block and its place there.
        let mut places: Vec<BTreeMap<usize, (usize, usize)>> = Vec::new();
        for blocks in &reduced.blocks {
            let mut place = BTreeMap::new();
            for rows in blocks {
                let block = sdp.block(rows.len());
                place.extend(rows.iter().enumerate().map(|(at, &i)| (i, (block, at))));
            }
            places.push(place);
        }
        let free: Vec<_> = reduced
            .free
            .iter()
            .map(|&used| used.then(|| sdp.free()))
            .collect();
        // With a margin, every Gram matrix is that of the solver plus `margin` times the identity.
        let margin = inside.then(|| {
            let (margin, rest) = (sdp.free(), sdp.block(1));
            sdp.equal(vec![(margin, 1.0), (Unknown::Entry(rest, 0, 0), 1.0)], 1.0);
            sdp.minimize(vec![(margin, -1.0)]);
            margin
        });
        let translate = |terms: &[(Unknown, f64)]| {
            let mut sum = sdp::Sum::new();
            let mut diagonal = 0.0;
            for &(unknown, factor) in terms {
                match unknown {
                    Unknown::Free(i) => sum.extend(free[i].map(|u| (u, factor))),
                    Unknown::Entry(k, i, j) => {
                        if let (Some(&(block, a)), Some(&(other, b))) =
                            (places[k].get(&i), places[k].get(&j))
                            && block == other
                        {
                            sum.push((Unknown::Entry(block, a, b), factor));
                            diagonal += if i == j { factor } else { 0.0 };
                        }
                    }
                }
            }
            if let Some(margin) = margin
                && diagonal != 0.0
            {
                sum.push((margin, diagonal));
            }
            sum
        };
        for (terms, right) in &reduced.rows {
            let sum = translate(terms);
            if !sum.is_empty() {
                sdp.equal(sum, *right);
            }
        }
        if !inside {
            let one = Monomial(vec![0; self.variables]);
            let cost = self.cost.parts.iter();
            let cost: Vec<_> = cost
                .filter_map(|(&u, p)| p.terms.get(&one).map(|&c| (u, c)))
                .collect();
            sdp.minimize(translate(&cost));
        }
        let solved = sdp.solve()?;

        let margin = margin.map_or(0.0, |m| solved.value(&[(m, 1.0)]));
        let kept: Vec<Vec<usize>> = places.iter().map(|p| p.keys().copied().collect()).collect();
        let grams = places
            .iter()
            .map(|place| {
                let all: Vec<_> = place.values().copied().collect();
                DMatrix::from_fn(all.len(), all.len(), |a, b| {
                    let ((block, i), (other, j)) = (all[a], all[b]);
                    let own = if a == b { margin } else { 0.0 };
                    own + if block == other {
                        solved.blocks[block][(i, j)]
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let free = free
            .iter()
            .map(|u| u.map_or(0.0, |u| solved.value(&[(u, 1.0)])));
        let mut solution = Solution {
            free: free.collect(),
            kept,
            grams,
            certificates: Vec::new(),
            solver: solved,
        };
        solution.certificates = self
            .squares
            .iter()
            .enumerate()
            .map(|(k, (m, p))| {
                let kept = &solution.kept[k];
                let basis: Vec<_> = kept.iter().map(|&i| m[i].clone()).collect();
                let (p, error) = solution.value_and_error(p);
                Certificate::with_error(p, basis, &solution.grams[k], &error)
            })
            .collect();
        Ok(solution)
    }
}

/// A [`Program`] as linear equations, without the unknowns that can only be 0.
///
/// If `x⁴` cannot appear in `p`, then `x²` cannot appear in the squares, because nothing could cancel its square.
/// Leaving it out makes the problem smaller, and gives it back the strict interior that the solver needs.
/// (Löfberg's diagonal inconsistency, which finds at least what the Newton polytope finds.)
///
/// It also uses mirror symmetry. If nothing changes when some variables change their sign, as for a pendulum with
/// `−x`, then the mean of an answer and its mirror image is an answer as well. In that one, all products of an even
/// and an odd monomial have the coefficient 0, so a Gram matrix falls apart into blocks. Two blocks of half the size take
/// a fraction of the time.
struct Reduced {
    /// The rows of each Gram matrix that are left, in blocks without a connection.
    blocks: Vec<Vec<Vec<usize>>>,
    /// Which free numbers are left.
    free: Vec<bool>,
    rows: Vec<(sdp::Sum, f64)>,
}

impl Reduced {
    fn new(program: &Program) -> Result<Self, NoSolution> {
        let mut rows = Vec::new();
        for zero in &program.zeros {
            let mut by_monomial: BTreeMap<&Monomial, (sdp::Sum, f64)> = BTreeMap::new();
            for (monomial, &value) in &zero.known.terms {
                by_monomial.entry(monomial).or_default().1 = -value;
            }
            for (&unknown, part) in &zero.parts {
                for (monomial, &value) in &part.terms {
                    by_monomial
                        .entry(monomial)
                        .or_default()
                        .0
                        .push((unknown, value));
                }
            }
            rows.extend(
                by_monomial
                    .into_iter()
                    .map(|(monomial, (terms, right))| (monomial.parity(), terms, right)),
            );
        }
        let mut kept: Vec<BTreeSet<usize>> = program
            .squares
            .iter()
            .map(|(m, _)| (0..m.len()).collect())
            .collect();
        let mut free = vec![true; program.free];
        loop {
            let mut changed = false;
            for (_, terms, right) in &mut rows {
                terms.retain(|&(unknown, factor)| {
                    factor != 0.0
                        && match unknown {
                            Unknown::Free(i) => free[i],
                            Unknown::Entry(k, i, j) => kept[k].contains(&i) && kept[k].contains(&j),
                        }
                });
                if *right != 0.0 {
                    if terms.is_empty() {
                        return Err(NoSolution::Infeasible);
                    }
                    continue;
                }
                let positive = |t: &(Unknown, f64)| t.1 > 0.0;
                let diagonal =
                    |t: &(Unknown, f64)| matches!(t.0, Unknown::Entry(_, i, j) if i == j);
                if let [(Unknown::Free(i), _)] = terms[..] {
                    free[i] = false;
                    changed = true;
                } else if !terms.is_empty()
                    && terms.iter().all(diagonal)
                    && (terms.iter().all(positive) || !terms.iter().any(positive))
                {
                    // A sum of numbers that are not negative is 0, so each of them is.
                    for (unknown, _) in terms {
                        if let Unknown::Entry(k, i, _) = *unknown {
                            kept[k].remove(&i);
                        }
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        rows.retain(|(_, terms, _)| !terms.is_empty());

        // Which products of variables tell apart what the problem treats differently.
        let parity = |k: usize, i: usize| program.squares[k].0[i].parity();
        let mut signs = Signs::default();
        let mut of_free: Vec<Option<u64>> = vec![None; program.free];
        for (row, terms, right) in &rows {
            if *right != 0.0 {
                signs.add(*row);
            }
            for &(unknown, _) in terms {
                signs.add(match unknown {
                    Unknown::Free(i) => row ^ *of_free[i].get_or_insert(*row),
                    Unknown::Entry(k, i, j) => row ^ parity(k, i) ^ parity(k, j),
                });
            }
        }
        let counts = |part: &Polynomial| part.terms.values().any(|&factor| factor != 0.0);
        for (&unknown, _) in program.cost.parts.iter().filter(|(_, part)| counts(part)) {
            signs.add(match unknown {
                Unknown::Free(i) => of_free[i].unwrap_or(0),
                Unknown::Entry(k, i, j) => parity(k, i) ^ parity(k, j),
            });
        }
        let blocks: Vec<Vec<Vec<usize>>> = kept
            .iter()
            .enumerate()
            .map(|(k, kept)| {
                let mut blocks: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
                for &i in kept {
                    blocks.entry(signs.rest(parity(k, i))).or_default().push(i);
                }
                blocks.into_values().collect()
            })
            .collect();
        for (free, parity) in free.iter_mut().zip(&of_free) {
            *free &= parity.is_none_or(|parity| signs.rest(parity) == 0);
        }
        let rows = rows
            .into_iter()
            .filter(|&(row, _, _)| signs.rest(row) == 0)
            .map(|(_, mut terms, right)| {
                terms.retain(|&(unknown, _)| match unknown {
                    Unknown::Free(_) => true,
                    Unknown::Entry(k, i, j) => signs.rest(parity(k, i) ^ parity(k, j)) == 0,
                });
                (terms, right)
            })
            .collect();
        Ok(Self { blocks, free, rows })
    }
}

/// Sets of variables, as bits. A mirror image that keeps the sign of the product of each set is a symmetry, and then it
/// also keeps that of all combinations.
#[derive(Default)]
struct Signs(Vec<u64>);

impl Signs {
    /// What no combination of the sets explains, the same for all that differ by one.
    fn rest(&self, set: u64) -> u64 {
        // The highest bit of each one is in none that came later, so one pass clears them all.
        self.0.iter().fold(set, |rest, &own| rest.min(rest ^ own))
    }

    fn add(&mut self, set: u64) {
        let rest = self.rest(set);
        if rest != 0 {
            self.0.push(rest);
        }
    }
}

/// The answer to a [`Program`].
#[derive(Clone, Debug)]
pub struct Solution {
    free: Vec<f64>,
    kept: Vec<Vec<usize>>,
    grams: Vec<DMatrix<f64>>,
    certificates: Vec<Certificate>,
    /// What the solver says about its precision.
    pub solver: sdp::Solution,
}

impl Solution {
    /// The polynomial with the unknowns filled in.
    pub fn value(&self, p: &Affine) -> Polynomial {
        self.value_and_error(p).0
    }

    /// The value of a polynomial that is only a number.
    pub fn number(&self, p: &Affine) -> f64 {
        self.value(p).coefficient(&vec![0; p.known.variables])
    }

    /// One certificate for each call of [`Program::squares`] and [`Program::require_squares`], in the same order.
    pub fn certificates(&self) -> &[Certificate] {
        &self.certificates
    }

    /// Whether all sums of squares are proven.
    pub fn is_proof(&self) -> bool {
        self.certificates.iter().all(Certificate::is_proof)
    }

    /// The polynomial, and how far rounding can have moved each of its coefficients.
    fn value_and_error(&self, p: &Affine) -> (Polynomial, Polynomial) {
        let mut sum = p.known.clone();
        let mut sizes = Polynomial::zero(p.known.variables);
        sizes.add_sizes(&p.known, 1.0);
        for (&unknown, part) in &p.parts {
            let value = match unknown {
                Unknown::Free(i) => self.free[i],
                Unknown::Entry(k, i, j) => {
                    let place = |i| self.kept[k].binary_search(&i).ok();
                    match (place(i), place(j)) {
                        (Some(a), Some(b)) => self.grams[k][(a, b)],
                        _ => 0.0,
                    }
                }
            };
            for (monomial, c) in &part.terms {
                sum.add_term(monomial.clone(), c * value);
            }
            sizes.add_sizes(part, value);
        }
        let error = (p.parts.len() + 8) as f64 * f64::EPSILON;
        (sum, sizes * error)
    }
}

/// Evidence that a polynomial is a sum of squares, checked after the solver and without trusting it.
///
/// The check: take the `Q` of the solver, spread the difference between `p` and `mᵀ Q m` over the entries of `Q`
/// that can take it up, and ask whether the result minus a small multiple of the identity still has a Cholesky factor.
/// The multiple covers the rounding in `p`, in this sum and in the factorization. The coefficients of the
/// polynomials that the problem was made of are taken as they are.
#[derive(Clone, Debug, PartialEq)]
pub struct Certificate {
    /// `p`.
    pub polynomial: Polynomial,
    /// `m`.
    pub monomials: Vec<Monomial>,
    /// `Q`, after the correction.
    pub gram: DMatrix<f64>,
    /// Largest coefficient of `p − mᵀ Q m` before the correction: how far off the solver was.
    pub residual: f64,
    /// The smallest eigenvalue of `Q` after the correction.
    pub smallest: f64,
    /// What it has to be above to be sure in spite of rounding. Infinite if `p` has a monomial that no
    /// product of two of `m` gives.
    pub needed: f64,
    proven: bool,
}

impl Certificate {
    /// Checks whether `gram` shows that `p` is a sum of squares.
    ///
    /// # Panics
    ///
    /// If `gram` does not have one row and one column for each monomial.
    pub fn new(p: Polynomial, monomials: Vec<Monomial>, gram: &DMatrix<f64>) -> Self {
        let nothing = Polynomial::zero(p.variables);
        Self::with_error(p, monomials, gram, &nothing)
    }

    fn with_error(
        p: Polynomial,
        monomials: Vec<Monomial>,
        gram: &DMatrix<f64>,
        error: &Polynomial,
    ) -> Self {
        let n = monomials.len();
        assert_eq!(gram.shape(), (n, n), "one row and column per monomial");
        let mut gram = (gram + gram.transpose()) * 0.5;
        let mut entries: BTreeMap<Monomial, Vec<(usize, usize)>> = BTreeMap::new();
        for i in 0..n {
            for j in 0..n {
                let product = monomials[i].times(&monomials[j]);
                entries.entry(product).or_default().push((i, j));
            }
        }
        let of = |p: &Polynomial, m: &Monomial| p.terms.get(m).copied().unwrap_or(0.0);

        // The nearest matrix with mᵀ Q m = p.
        let mut residual = 0.0_f64;
        for (monomial, places) in &entries {
            let sum: f64 = places.iter().map(|&place| gram[place]).sum();
            let missing = of(&p, monomial) - sum;
            residual = residual.max(missing.abs());
            for &place in places {
                gram[place] += missing / places.len() as f64;
            }
        }
        // How far the matrix that fits exactly can still be, in the Frobenius norm.
        let mut distance = 0.0;
        for (monomial, places) in &entries {
            let (mut sum, mut size) = (0.0, of(&p, monomial).abs());
            for &place in places {
                sum += gram[place];
                size += gram[place].abs();
            }
            let rounding = (places.len() + 2) as f64 * f64::EPSILON * size;
            let gap = (of(&p, monomial) - sum).abs() + rounding + of(error, monomial).abs();
            distance += gap * gap / places.len() as f64;
        }
        let trace: f64 = gram.trace();
        // The second part covers the Cholesky factorization (Rump, "Verification of positive definiteness").
        let mut needed = distance.sqrt() + 2.0 * (n + 2) as f64 * f64::EPSILON * trace;
        for (monomial, value) in &p.terms {
            if !entries.contains_key(monomial) {
                residual = residual.max(value.abs());
                if value.abs() > of(error, monomial).abs() {
                    needed = f64::INFINITY;
                }
            }
        }
        let shifted = &gram - DMatrix::identity(n, n) * needed;
        let proven = needed.is_finite() && (n == 0 || shifted.cholesky().is_some());
        Self {
            smallest: smallest_eigenvalue(&gram),
            polynomial: p,
            monomials,
            gram,
            residual,
            needed,
            proven,
        }
    }

    /// Whether the polynomial is a sum of squares for sure.
    pub fn is_proof(&self) -> bool {
        self.proven
    }

    /// The polynomials whose squares add up to `p`, or nothing if this is no proof.
    pub fn squares(&self) -> Vec<Polynomial> {
        let Some(factor) = self.gram.clone().cholesky().filter(|_| self.proven) else {
            return Vec::new();
        };
        let l = factor.l();
        let terms = |k: usize| {
            let column = l.column(k).into_owned();
            (0..self.monomials.len()).map(move |i| (self.monomials[i].clone(), column[i]))
        };
        (0..self.monomials.len())
            .map(|k| Polynomial::from_terms(self.polynomial.variables, terms(k)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::*;

    fn random(rng: &mut StdRng, variables: usize, degree: usize) -> Polynomial {
        let all = monomials(variables, 0..=degree);
        let terms = all.into_iter().map(|m| (m, rng.random_range(-1.0..1.0)));
        Polynomial::from_terms(variables, terms)
    }

    #[test]
    fn arithmetic_agrees_with_numbers() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..20 {
            let (p, q) = (random(&mut rng, 3, 3), random(&mut rng, 3, 2));
            let x: [f64; 3] = std::array::from_fn(|_| rng.random_range(-1.5..1.5));
            let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-11, "{a} {b}");
            close((&p * &q).at(&x), p.at(&x) * q.at(&x));
            close((&p + &q).at(&x), p.at(&x) + q.at(&x));
            close((&p - &q).at(&x), p.at(&x) - q.at(&x));
            close(p.power(3).at(&x), p.at(&x).powi(3));
            let inner: Vec<_> = (0..3).map(|_| random(&mut rng, 2, 2)).collect();
            let y = [x[0], x[1]];
            let z: Vec<_> = inner.iter().map(|p| p.at(&y)).collect();
            assert!((p.substitute(&inner).at(&y) - p.at(&z)).abs() < 1e-9 * (1.0 + p.at(&z).abs()));
            for i in 0..3 {
                let (mut up, mut down) = (x, x);
                up[i] += 1e-5;
                down[i] -= 1e-5;
                let slope = (p.at(&up) - p.at(&down)) / 2e-5;
                assert!((p.derivative(i).at(&x) - slope).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn monomials_are_counted_and_sorted() {
        // (n + d)! / n! d!
        assert_eq!(monomials(4, 0..=6).len(), 210);
        assert_eq!(monomials(3, 2..=2).len(), 6);
        let m = monomials(2, 0..=2);
        let powers: Vec<_> = m.iter().map(Monomial::powers).collect();
        assert_eq!(powers, [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]);
    }

    #[test]
    fn it_prints_like_on_paper() {
        let [x, y] = Polynomial::variables();
        let p = &x * &x * 2.0 - &x * &y.power(3) + -1.5;
        assert_eq!(format!("{p:.1}"), "−1.5 + 2.0 x0² − 1.0 x0 x1³");
    }

    #[test]
    fn a_sum_of_squares_is_found_and_multiplies_out() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..5 {
            // More squares than monomials, so that p is inside.
            let p = (0..9).fold(Polynomial::zero(2), |p, _| {
                p + random(&mut rng, 2, 2).power(2)
            });
            let mut program = Program::new(2);
            program.require_squares(&p.clone().into());
            let solution = program.solve_inside().unwrap();
            assert!(solution.is_proof(), "{:?}", solution.certificates());
            let sum = solution.certificates()[0]
                .squares()
                .iter()
                .fold(Polynomial::zero(2), |sum, q| sum + q.power(2));
            assert!((sum - &p).size() < 1e-13 * p.size());
        }
    }

    #[test]
    fn a_wrong_gram_matrix_is_no_proof() {
        let [x, y] = Polynomial::variables();
        let m = monomials(2, 1..=1);
        // x² + 2.2xy + y² is negative along (1, −1).
        let p = &x * &x + &(&x * &y) * 2.2 + &y * &y;
        let gram = DMatrix::identity(2, 2);
        assert!(!Certificate::new(p, m.clone(), &gram).is_proof());
        // Neither can products of x and y give x³.
        let p = &x * &x + &y * &y + x.power(3);
        assert!(!Certificate::new(p, m.clone(), &gram).is_proof());
        // On the edge, rounding decides, so it is not accepted.
        let p = (&x + &y).power(2);
        assert!(!Certificate::new(p.clone(), m.clone(), &gram).is_proof());
        let inside = p + &(&x * &x + &y * &y) * 1e-9;
        assert!(Certificate::new(inside, m, &gram).is_proof());
    }

    #[test]
    fn useless_monomials_are_left_out() {
        // Motzkin's polynomial: the Newton polytope leaves 1, xy, x²y and xy².
        let [x, y] = Polynomial::variables();
        let (x2, y2) = (&x * &x, &y * &y);
        let motzkin = &x2 * &y2 * (&x2 + &y2 - 3.0) + 1.0;
        let mut program = Program::new(2);
        program.require_squares(&motzkin.into());
        // They differ in which powers are odd, so symmetry leaves four blocks of one.
        let blocks = Reduced::new(&program).unwrap().blocks;
        assert_eq!(blocks[0].iter().map(Vec::len).collect::<Vec<_>>(), [1; 4]);
        // It is never negative, but no sum of squares.
        assert_eq!(program.solve().unwrap_err(), NoSolution::Infeasible);
    }

    #[test]
    fn mirror_images_split_the_gram_matrix() {
        // The lowest value of x⁴ + y⁴ + z⁴ − 2xy − 2z² is −1.5: xy = 1/2 and z² = 1.
        let [x, y, z] = Polynomial::variables();
        let p = x.power(4) + y.power(4) + z.power(4) - &x * &y * 2.0 - &z * &z * 2.0;
        let mut program = Program::new(3);
        let low = program.number();
        program.maximize(&low);
        program.require_squares(&(Affine::from(p) - &low));
        // Nothing changes with −z, or with −x and −y together: {1, x², xy, y², z²}, {x, y}, {xz, yz} and {z}.
        let mut sizes: Vec<_> = Reduced::new(&program).unwrap().blocks[0]
            .iter()
            .map(Vec::len)
            .collect();
        sizes.sort_unstable();
        assert_eq!(sizes, [1, 2, 2, 5]);
        let best = program.solve().unwrap();
        assert!((best.number(&low) + 1.5).abs() < 1e-7);

        // A single odd term is the end of that.
        let p = x.power(4) + y.power(4) + z.power(4) + &x + &y + &z;
        let mut program = Program::new(3);
        program.require_squares(&(Affine::from(p) + &Polynomial::constant(3, 5.0)));
        assert_eq!(Reduced::new(&program).unwrap().blocks[0].len(), 1);
    }

    #[test]
    fn unknown_coefficients_take_part_in_the_symmetry() {
        // q(x) = a + b x + c x² below 1 + x² everywhere, with the largest q(0) + q(1) + q(−1). Only b is odd, so it is 0.
        let [x] = Polynomial::variables();
        let mut program = Program::new(1);
        let q = program.polynomial(&monomials(1, 0..=2));
        program.require_squares(&(Affine::from(&x * &x + 1.0) - &q));
        let sum = q.at(&[0.0]) + &q.at(&[1.0]) + &q.at(&[-1.0]);
        program.maximize(&sum);
        let reduced = Reduced::new(&program).unwrap();
        assert_eq!(reduced.free, [true, false, true]);
        let best = program.solve().unwrap();
        assert!((best.number(&sum) - 5.0).abs() < 1e-6);

        // If q(1) alone counts, the mirror image has another cost, so b has to stay.
        program.maximize(&q.at(&[1.0]));
        assert_eq!(Reduced::new(&program).unwrap().free, [true; 3]);
        // The same if b has to be something.
        program.maximize(&sum);
        program.require_zero(&(q.coefficient(&[1]) - &Polynomial::constant(1, 0.5)));
        assert_eq!(Reduced::new(&program).unwrap().free, [true; 3]);
        assert!((program.solve().unwrap().number(&q.coefficient(&[1])) - 0.5).abs() < 1e-7);
    }

    #[test]
    fn combinations_of_sets_are_told_apart() {
        for sets in [
            [0b0011, 0b0010, 0b1010],
            [0b0001, 0b0111, 0b1100],
            [0b1111, 0b0101, 0b1010],
        ] {
            let mut signs = Signs::default();
            for set in sets {
                signs.add(set);
            }
            let all: BTreeSet<u64> = (0..8_usize)
                .map(|pick| {
                    (0..3)
                        .filter(|i| pick >> i & 1 == 1)
                        .fold(0, |sum, i| sum ^ sets[i])
                })
                .collect();
            for a in 0..16 {
                for b in 0..16 {
                    assert_eq!(
                        signs.rest(a) == signs.rest(b),
                        all.contains(&(a ^ b)),
                        "{sets:?} {a} {b}"
                    );
                }
            }
        }
    }
}
