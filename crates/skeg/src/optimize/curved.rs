use core::{
    fmt::Debug,
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

use nalgebra::{ComplexField, RealField, SMatrix, SVector};
use num_traits::{One, Zero};

use super::Number;
use crate::real::{Real, real};

/// A number that knows how it changes with a state and an input, and maybe how these slopes change in turn.
/// (With [`Bends`], it is known as a second-order dual number.)
///
/// Solvers use this one and not a [`Slope`](super::Slope), because one run of the model then tells everything
/// about a step. A `Slope` has one kind of input, so it would take one run for the state and one for the input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Curved<S, const N: usize, const M: usize, B> {
    pub value: S,
    pub x: SVector<S, N>,
    pub u: SVector<S, M>,
    pub bends: B,
}

/// One that knows only its slopes.
pub(super) type Sloped<S, const N: usize, const M: usize> = Curved<S, N, M, Straight>;

/// What a [`Curved`] knows about how its slopes change.
pub(super) trait Order<S, const N: usize, const M: usize>:
    Copy + Debug + PartialEq + 'static
{
    /// What [`Number::ORDER`] is with this.
    const ORDER: usize;

    /// For a number whose slopes never change.
    fn none() -> Self;

    /// Whether it knows that the number is a constant, and all slopes are 0.
    fn is_constant(&self) -> bool;

    /// From now on, the number is no constant.
    fn vary(&mut self);

    /// All of it times a factor.
    fn scale(&mut self, factor: S);

    fn add(&mut self, other: &Self);

    /// Turns this into `a` times itself plus `b` times `other`.
    fn mix(&mut self, other: &Self, a: S, b: S);

    /// Adds the slopes `(x, u)` times themselves and a factor.
    fn add_square(&mut self, slopes: (&SVector<S, N>, &SVector<S, M>), factor: S);

    /// Adds the slopes of one number times those of the other, both ways round.
    fn add_mixed(
        &mut self,
        a: (&SVector<S, N>, &SVector<S, M>),
        b: (&SVector<S, N>, &SVector<S, M>),
    );
}

/// Knows nothing about it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Straight;

impl<S: Real, const N: usize, const M: usize> Order<S, N, M> for Straight {
    const ORDER: usize = 1;

    fn none() -> Self {
        Self
    }

    // So few numbers are faster to compute than to ask about.
    fn is_constant(&self) -> bool {
        false
    }

    fn vary(&mut self) {}

    fn scale(&mut self, _: S) {}

    fn add(&mut self, _: &Self) {}

    fn mix(&mut self, _: &Self, _: S, _: S) {}

    fn add_square(&mut self, _: (&SVector<S, N>, &SVector<S, M>), _: S) {}

    fn add_mixed(
        &mut self,
        _: (&SVector<S, N>, &SVector<S, M>),
        _: (&SVector<S, N>, &SVector<S, M>),
    ) {
    }
}

/// The second derivatives.
///
/// Two of the matrices are symmetric. Here, only the numbers on and below their diagonals count, which saves
/// almost half of the work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Bends<S, const N: usize, const M: usize> {
    xx: SMatrix<S, N, N>,
    ux: SMatrix<S, M, N>,
    uu: SMatrix<S, M, M>,
    /// Costs are full of constants, which are nearly free if this says so.
    is_constant: bool,
}

impl<S: Real, const N: usize, const M: usize> Bends<S, N, M> {
    pub fn xx(&self) -> SMatrix<S, N, N> {
        whole(&self.xx)
    }

    pub const fn ux(&self) -> &SMatrix<S, M, N> {
        &self.ux
    }

    pub fn uu(&self) -> SMatrix<S, M, M> {
        whole(&self.uu)
    }
}

/// The matrix whose numbers above the diagonal are those below.
fn whole<S: Real, const D: usize>(lower: &SMatrix<S, D, D>) -> SMatrix<S, D, D> {
    SMatrix::from_fn(|i, j| lower[(i.max(j), i.min(j))])
}

/// Changes each number on or below the diagonal. `f` also gets its row and column.
fn each_lower<S: Real, const D: usize>(
    matrix: &mut SMatrix<S, D, D>,
    f: impl Fn(&mut S, usize, usize),
) {
    for column in 0..D {
        for row in column..D {
            f(&mut matrix[(row, column)], row, column);
        }
    }
}

impl<S: Real, const N: usize, const M: usize> Order<S, N, M> for Bends<S, N, M> {
    const ORDER: usize = 2;

    fn none() -> Self {
        Self {
            xx: SMatrix::zeros(),
            ux: SMatrix::zeros(),
            uu: SMatrix::zeros(),
            is_constant: true,
        }
    }

    fn is_constant(&self) -> bool {
        self.is_constant
    }

    fn vary(&mut self) {
        self.is_constant = false;
    }

    fn scale(&mut self, factor: S) {
        each_lower(&mut self.xx, |bend, _, _| *bend *= factor);
        self.ux *= factor;
        each_lower(&mut self.uu, |bend, _, _| *bend *= factor);
    }

    fn add(&mut self, other: &Self) {
        each_lower(&mut self.xx, |bend, i, j| *bend += other.xx[(i, j)]);
        self.ux += other.ux;
        each_lower(&mut self.uu, |bend, i, j| *bend += other.uu[(i, j)]);
    }

    fn mix(&mut self, other: &Self, a: S, b: S) {
        each_lower(&mut self.xx, |bend, i, j| {
            *bend = *bend * a + other.xx[(i, j)] * b;
        });
        for (bend, other) in self.ux.iter_mut().zip(other.ux.iter()) {
            *bend = *bend * a + *other * b;
        }
        each_lower(&mut self.uu, |bend, i, j| {
            *bend = *bend * a + other.uu[(i, j)] * b;
        });
    }

    fn add_square(&mut self, (x, u): (&SVector<S, N>, &SVector<S, M>), factor: S) {
        let (more_x, more_u) = (x * factor, u * factor);
        each_lower(&mut self.xx, |bend, i, j| *bend += more_x[i] * x[j]);
        for (mut column, x) in self.ux.column_iter_mut().zip(x.iter()) {
            column += more_u * *x;
        }
        each_lower(&mut self.uu, |bend, i, j| *bend += more_u[i] * u[j]);
    }

    fn add_mixed(
        &mut self,
        a: (&SVector<S, N>, &SVector<S, M>),
        b: (&SVector<S, N>, &SVector<S, M>),
    ) {
        each_lower(&mut self.xx, |bend, i, j| {
            *bend += a.0[i] * b.0[j] + b.0[i] * a.0[j];
        });
        for (j, mut column) in self.ux.column_iter_mut().enumerate() {
            column += a.1 * b.0[j] + b.1 * a.0[j];
        }
        each_lower(&mut self.uu, |bend, i, j| {
            *bend += a.1[i] * b.1[j] + b.1[i] * a.1[j];
        });
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Curved<S, N, M, B> {
    /// The numbers of a state, which each change with themselves only.
    pub fn states(values: &SVector<S, N>) -> SVector<Self, N> {
        SVector::from_fn(|i, _| {
            let mut number = Self::from(values[i]);
            number.x[i] = S::one();
            number.bends.vary();
            number
        })
    }

    /// The same for an input.
    pub fn inputs(values: &SVector<S, M>) -> SVector<Self, M> {
        SVector::from_fn(|i, _| {
            let mut number = Self::from(values[i]);
            number.u[i] = S::one();
            number.bends.vary();
            number
        })
    }

    /// The slopes are `a` times those of `self` plus `b` times those of `other`. The rest is that of `self`.
    fn mixed(mut self, other: &Self, a: S, b: S) -> Self {
        for (slope, other) in self.x.iter_mut().zip(other.x.iter()) {
            *slope = *slope * a + *other * b;
        }
        for (slope, other) in self.u.iter_mut().zip(other.u.iter()) {
            *slope = *slope * a + *other * b;
        }
        self
    }

    /// All slopes and bends times a factor.
    fn scaled(mut self, value: S, factor: S) -> Self {
        self.value = value;
        if !self.bends.is_constant() {
            self.x *= factor;
            self.u *= factor;
            self.bends.scale(factor);
        }
        self
    }

    /// A function of this number, with its slope and its bend there. (The chain rule.)
    fn chain(self, value: S, slope: S, bend: S) -> Self {
        let mut result = self.scaled(value, slope);
        if !self.bends.is_constant() {
            result.bends.add_square((&self.x, &self.u), bend);
        }
        result
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Number<S> for Curved<S, N, M, B> {
    const ORDER: usize = B::ORDER;

    fn value(self) -> S {
        self.value
    }

    fn constant(value: f64) -> Self {
        real::<S>(value).into()
    }

    fn sin_cos(self) -> (Self, Self) {
        let (sin, cos) = Number::<S>::sin_cos(self.value);
        (self.chain(sin, cos, -sin), self.chain(cos, -sin, -cos))
    }

    fn exp(self) -> Self {
        let exp = ComplexField::exp(self.value);
        self.chain(exp, exp, exp)
    }

    fn ln(self) -> Self {
        let inverse = S::one() / self.value;
        self.chain(ComplexField::ln(self.value), inverse, -inverse * inverse)
    }

    fn sqrt(self) -> Self {
        let sqrt = ComplexField::sqrt(self.value);
        let slope = real::<S>(0.5) / sqrt;
        self.chain(sqrt, slope, -slope * real(0.5) / self.value)
    }

    fn tanh(self) -> Self {
        let tanh = ComplexField::tanh(self.value);
        let slope = S::one() - tanh * tanh;
        self.chain(tanh, slope, -tanh * slope * real(2.0))
    }

    fn atan2(self, x: Self) -> Self {
        // Close to this point, the angle is that of a point next to the x axis, plus a constant.
        let square = self.value * self.value + x.value * x.value;
        let (cos, sin) = (x.value / square, self.value / square);
        let ahead = self * sin + x * cos;
        let aside = self * cos - x * sin;
        let slope = aside / ahead;
        let angle = RealField::atan2(self.value, x.value);
        // The slope is 0 here, and there the arc tangent has the slope 1 and no bend.
        slope.scaled(angle, S::one())
    }

    /// Costs are full of squares, and this takes half as long as a product.
    fn squared(self) -> Self {
        let two = real::<S>(2.0);
        self.chain(self.value * self.value, self.value * two, two)
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> From<S> for Curved<S, N, M, B> {
    fn from(value: S) -> Self {
        Self {
            value,
            x: SVector::zeros(),
            u: SVector::zeros(),
            bends: B::none(),
        }
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Zero for Curved<S, N, M, B> {
    fn zero() -> Self {
        S::zero().into()
    }

    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> One for Curved<S, N, M, B> {
    fn one() -> Self {
        S::one().into()
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Neg for Curved<S, N, M, B> {
    type Output = Self;

    fn neg(self) -> Self {
        self.scaled(-self.value, -S::one())
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Add for Curved<S, N, M, B> {
    type Output = Self;

    fn add(mut self, other: Self) -> Self {
        if self.bends.is_constant() {
            return other + self.value;
        }
        self.value += other.value;
        if !other.bends.is_constant() {
            self.x += other.x;
            self.u += other.u;
            self.bends.add(&other.bends);
        }
        self
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Sub for Curved<S, N, M, B> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Mul for Curved<S, N, M, B> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        if other.bends.is_constant() {
            return self * other.value;
        }
        if self.bends.is_constant() {
            return other * self.value;
        }
        let mut bends = self.bends;
        bends.mix(&other.bends, other.value, self.value);
        bends.add_mixed((&self.x, &self.u), (&other.x, &other.u));
        Self {
            value: self.value * other.value,
            bends,
            ..self.mixed(&other, other.value, self.value)
        }
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Div for Curved<S, N, M, B> {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        let inverse = S::one() / other.value;
        let square = inverse * inverse;
        self * other.chain(inverse, -square, square * inverse * real(2.0))
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Add<S> for Curved<S, N, M, B> {
    type Output = Self;

    fn add(mut self, other: S) -> Self {
        self.value += other;
        self
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Sub<S> for Curved<S, N, M, B> {
    type Output = Self;

    fn sub(mut self, other: S) -> Self {
        self.value -= other;
        self
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Mul<S> for Curved<S, N, M, B> {
    type Output = Self;

    fn mul(self, other: S) -> Self {
        self.scaled(self.value * other, other)
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> Div<S> for Curved<S, N, M, B> {
    type Output = Self;

    // One division and then products, because dividing is slow on small chips.
    fn div(self, other: S) -> Self {
        self * (S::one() / other)
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> AddAssign for Curved<S, N, M, B> {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> SubAssign for Curved<S, N, M, B> {
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> MulAssign for Curved<S, N, M, B> {
    fn mul_assign(&mut self, other: Self) {
        *self = *self * other;
    }
}

impl<S: Real, const N: usize, const M: usize, B: Order<S, N, M>> DivAssign for Curved<S, N, M, B> {
    fn div_assign(&mut self, other: Self) {
        *self = *self / other;
    }
}

/// The values, and how they change with the state and with the input. Each value has a row.
pub(super) fn slopes<S: Real, const R: usize, const N: usize, const M: usize>(
    values: &SVector<Sloped<S, N, M>, R>,
) -> (SVector<S, R>, SMatrix<S, R, N>, SMatrix<S, R, M>) {
    (
        values.map(|value| value.value),
        SMatrix::from_fn(|row, column| values[row].x[column]),
        SMatrix::from_fn(|row, column| values[row].u[column]),
    )
}

/// How a sum changes that counts each of `values` with its weight.
pub(super) fn weighted<S: Real, const R: usize, const N: usize, const M: usize>(
    values: &SVector<Sloped<S, N, M>, R>,
    weights: &SVector<S, R>,
) -> (SVector<S, N>, SVector<S, M>) {
    let mut sum = (SVector::zeros(), SVector::zeros());
    for (value, weight) in values.iter().zip(weights.iter()) {
        sum.0 += value.x * *weight;
        sum.1 += value.u * *weight;
    }
    sum
}

#[cfg(test)]
mod tests {
    use nalgebra::{Vector1, Vector2};

    use super::*;
    use crate::optimize::Slope;

    /// Each function once, with numbers that depend on everything.
    fn values<T: Number<f64>>(x: &Vector2<T>, u: &Vector1<T>) -> [T; 10] {
        let (a, b) = (x[0] * u[0] + x[1], x[1].squared() * u[0] + 2.0);
        [
            a.sin(),
            b.cos() * a,
            a.exp(),
            b.ln(),
            b.sqrt(),
            a.tanh(),
            // On both sides of the line where it jumps by a whole turn, and across the y axis.
            a.atan2(-b) + b.atan2(-a),
            a / b - T::constant(3.0) / a,
            (a - b) * 0.5 / 4.0 + b * b * b,
            // Constants on either side take a shorter way.
            T::constant(3.0) + T::constant(2.0) * a * T::one() - (T::one() - b * T::constant(0.7)),
        ]
    }

    type Known = Curved<f64, 2, 1, Bends<f64, 2, 1>>;

    /// The slopes are those of a [`Slope`], and the bends are how these change.
    #[test]
    fn slopes_and_bends_are_right() {
        let (x, u) = (Vector2::new(0.7, -1.1), Vector1::new(0.4));
        let slopes = |z: [f64; 3]| {
            let [a, b, c] = Slope::inputs(z);
            values(&Vector2::new(a, b), &Vector1::new(c))
        };
        let curved: [Known; 10] = values(&Curved::states(&x), &Curved::inputs(&u));
        let straight: [Sloped<f64, 2, 1>; 10] = values(&Curved::states(&x), &Curved::inputs(&u));
        let z = [x[0], x[1], u[0]];
        for (i, (ours, theirs)) in curved.iter().zip(slopes(z)).enumerate() {
            assert!((ours.value - theirs.value).abs() < 1e-14, "{i}");
            let slope = [ours.x[0], ours.x[1], ours.u[0]];
            assert_eq!(
                (ours.value, ours.x, ours.u),
                (straight[i].value, straight[i].x, straight[i].u)
            );
            let (xx, ux, uu) = (ours.bends.xx(), ours.bends.ux(), ours.bends.uu());
            let bend = [
                [xx[(0, 0)], xx[(0, 1)], ux[(0, 0)]],
                [xx[(1, 0)], xx[(1, 1)], ux[(0, 1)]],
                [ux[(0, 0)], ux[(0, 1)], uu[(0, 0)]],
            ];
            for (k, bend) in bend.iter().enumerate() {
                assert!((slope[k] - theirs.slopes[k]).abs() < 1e-13, "{i} {k}");
                let (mut less, mut more) = (z, z);
                less[k] -= 1e-5;
                more[k] += 1e-5;
                let changes = slopes(more)[i] - slopes(less)[i];
                for (bend, change) in bend.iter().zip(changes.slopes) {
                    assert!((bend - change / 2e-5).abs() < 1e-7, "{i} {k}");
                }
            }
        }
    }
}
