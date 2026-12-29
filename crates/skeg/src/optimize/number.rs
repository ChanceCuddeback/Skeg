use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use nalgebra::{ComplexField, RealField, SMatrix, SVector};
use num_traits::{NumCast, One, Zero, float::FloatCore};

use crate::real::{Real, real};

/// What a model computes with: an ordinary number, or one that knows its [slope](Slope).
///
/// Write models for any `T: Number<S>`, where `S` is `f32` or `f64`. A simulation then runs them with
/// `S`, and a solver finds out by itself how the result changes with each input.
///
/// ```
/// use skeg::{optimize::Number, real::Real};
///
/// /// How fast a pendulum of a given length speeds up.
/// fn acceleration<S: Real, T: Number<S>>(length: S, angle: T, push: T) -> T {
///     push - angle.sin() * T::constant(9.81) / length
/// }
/// assert_eq!(acceleration(1.0_f32, 0.0, 2.0), 2.0);
/// ```
///
/// Parameters of the model that never change can stay `S`, as the length here. That is faster.
///
/// There is no comparison on purpose. A model with an `if` in it can have a jump, and a solver that
/// relies on slopes gets lost there. Use [`value`](Self::value) if you need one, and make sure that both
/// sides meet.
pub trait Number<S>:
    nalgebra::Scalar
    + Copy
    + Zero
    + One
    + From<S>
    + Neg<Output = Self>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Add<S, Output = Self>
    + Sub<S, Output = Self>
    + Mul<S, Output = Self>
    + Div<S, Output = Self>
{
    /// How often it can be differentiated: 0 for a plain number, 1 if it knows its slope, and 2 if it also knows how that changes.
    ///
    /// A model that has a shortcut for slopes needs this, or it would be wrong for more. If in doubt, 2 is always right.
    const ORDER: usize = 2;

    /// The number without its slope.
    fn value(self) -> S;

    /// A number that never changes.
    #[must_use]
    fn constant(value: f64) -> Self;

    /// Sine and cosine at once, which is faster than one after the other. In rad.
    #[must_use]
    fn sin_cos(self) -> (Self, Self);

    /// `e` to the power of this.
    #[must_use]
    fn exp(self) -> Self;

    /// The natural logarithm. Only for numbers above 0.
    #[must_use]
    fn ln(self) -> Self;

    /// The square root. Only for numbers above 0, because the slope is infinite at 0.
    #[must_use]
    fn sqrt(self) -> Self;

    /// The hyperbolic tangent, for limits with smooth corners.
    #[must_use]
    fn tanh(self) -> Self;

    /// The angle in rad from the x axis to the point `(x, self)`, from -π to π.
    #[must_use]
    fn atan2(self, x: Self) -> Self;

    /// The sine, in rad.
    #[must_use]
    fn sin(self) -> Self {
        self.sin_cos().0
    }

    /// The cosine, in rad.
    #[must_use]
    fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// The square.
    #[must_use]
    fn squared(self) -> Self {
        self * self
    }
}

/// Sine and cosine, without `f64` if `S` is `f32`.
///
/// `libm` computes them in `f64` even for an `f32`. Most small chips do that in software, and a plan needs
/// thousands. This one is off by less than 1e-7, about the last digit of an `f32`.
fn sin_cos<S: Real>(angle: S) -> (S, S) {
    // Beyond this, or for NaN, there are not enough digits left for the short way.
    let is_small = FloatCore::abs(angle) <= real(1000.0);
    if <S as FloatCore>::epsilon() < real(1e-10) || !is_small {
        return ComplexField::sin_cos(angle);
    }
    // To the nearest quarter turn. What is left is at most an eighth of a turn.
    let half: S = real(if angle < S::zero() { -0.5 } else { 0.5 });
    let quarter = (angle * real(core::f64::consts::FRAC_2_PI) + half)
        .to_i32()
        .unwrap_or(0);
    let turned: S = NumCast::from(quarter).unwrap_or_else(S::zero);
    // A quarter turn in three parts, so that the first two products are exact.
    let x = angle
        - turned * real(1.570_312_5)
        - turned * real(4.837_512_969_970_703e-4)
        - turned * real(7.549_789_954_891_882e-8);

    // The polynomials that fit best, from the Cephes library by Stephen Moshier.
    let z = x * x;
    let sin = ((z * real(-1.951_529_589_1e-4) + real(8.332_160_873_6e-3)) * z
        + real(-1.666_665_461_1e-1))
        * z
        * x
        + x;
    let cos = ((z * real(2.443_315_711_809_948e-5) + real(-1.388_731_625_493_765e-3)) * z
        + real(4.166_664_568_298_827e-2))
        * z
        * z
        - z * real(0.5)
        + S::one();
    match quarter & 3 {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    }
}

impl<S: Real> Number<S> for S {
    const ORDER: usize = 0;

    fn value(self) -> S {
        self
    }

    fn constant(value: f64) -> Self {
        real(value)
    }

    fn sin_cos(self) -> (Self, Self) {
        sin_cos(self)
    }

    fn exp(self) -> Self {
        ComplexField::exp(self)
    }

    fn ln(self) -> Self {
        ComplexField::ln(self)
    }

    fn sqrt(self) -> Self {
        ComplexField::sqrt(self)
    }

    fn tanh(self) -> Self {
        ComplexField::tanh(self)
    }

    fn atan2(self, x: Self) -> Self {
        RealField::atan2(self, x)
    }
}

/// A number that knows how fast it changes with each of `D` inputs.
///
/// Every operation follows the rules for derivatives, so the slopes are exact and not an estimate from
/// small steps. (These are known as dual numbers, and the method as forward automatic
/// differentiation.) You only need this for a solver of your own.
///
/// ```
/// use skeg::optimize::{Number, Slope};
///
/// // f(x, y) = x² y at x = 3 and y = 5: the slopes are 2 x y and x².
/// let [x, y] = Slope::inputs([3.0, 5.0]);
/// let f = x * x * y;
/// assert_eq!((f.value, f.slopes), (45.0, [30.0, 9.0]));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slope<S, const D: usize> {
    /// The number itself.
    pub value: S,
    /// How fast it changes with each input.
    pub slopes: [S; D],
}

impl<S: Real, const D: usize> Slope<S, D> {
    /// One number for each input, which changes with that input only.
    #[must_use]
    pub fn inputs(values: [S; D]) -> [Self; D] {
        core::array::from_fn(|i| {
            let mut slopes = [S::zero(); D];
            slopes[i] = S::one();
            Self {
                value: values[i],
                slopes,
            }
        })
    }

    /// `value`, whose slope is `factor` times that of `self`. (The chain rule.)
    fn chain(self, value: S, factor: S) -> Self {
        Self {
            value,
            slopes: self.slopes.map(|slope| slope * factor),
        }
    }

    /// `value`, whose slope is `a` times that of `self` plus `b` times that of `other`.
    fn mix(self, other: Self, value: S, a: S, b: S) -> Self {
        let mut slopes = self.slopes;
        for (slope, other) in slopes.iter_mut().zip(other.slopes) {
            *slope = *slope * a + other * b;
        }
        Self { value, slopes }
    }
}

impl<S: Real, const D: usize> Number<S> for Slope<S, D> {
    const ORDER: usize = 1;

    fn value(self) -> S {
        self.value
    }

    fn constant(value: f64) -> Self {
        real::<S>(value).into()
    }

    fn sin_cos(self) -> (Self, Self) {
        let (sin, cos) = sin_cos(self.value);
        (self.chain(sin, cos), self.chain(cos, -sin))
    }

    fn exp(self) -> Self {
        let exp = ComplexField::exp(self.value);
        self.chain(exp, exp)
    }

    fn ln(self) -> Self {
        self.chain(ComplexField::ln(self.value), S::one() / self.value)
    }

    fn sqrt(self) -> Self {
        let sqrt = ComplexField::sqrt(self.value);
        self.chain(sqrt, real::<S>(0.5) / sqrt)
    }

    fn tanh(self) -> Self {
        let tanh = ComplexField::tanh(self.value);
        self.chain(tanh, S::one() - tanh * tanh)
    }

    fn atan2(self, x: Self) -> Self {
        let square = self.value * self.value + x.value * x.value;
        let angle = RealField::atan2(self.value, x.value);
        self.mix(x, angle, x.value / square, -self.value / square)
    }
}

impl<S: Real, const D: usize> From<S> for Slope<S, D> {
    fn from(value: S) -> Self {
        Self {
            value,
            slopes: [S::zero(); D],
        }
    }
}

impl<S: Real, const D: usize> Zero for Slope<S, D> {
    fn zero() -> Self {
        S::zero().into()
    }

    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }
}

impl<S: Real, const D: usize> One for Slope<S, D> {
    fn one() -> Self {
        S::one().into()
    }
}

impl<S: Real, const D: usize> Neg for Slope<S, D> {
    type Output = Self;

    fn neg(self) -> Self {
        self.chain(-self.value, -S::one())
    }
}

impl<S: Real, const D: usize> Add for Slope<S, D> {
    type Output = Self;

    fn add(mut self, other: Self) -> Self {
        self.value += other.value;
        for (slope, other) in self.slopes.iter_mut().zip(other.slopes) {
            *slope += other;
        }
        self
    }
}

impl<S: Real, const D: usize> Sub for Slope<S, D> {
    type Output = Self;

    fn sub(mut self, other: Self) -> Self {
        self.value -= other.value;
        for (slope, other) in self.slopes.iter_mut().zip(other.slopes) {
            *slope -= other;
        }
        self
    }
}

impl<S: Real, const D: usize> Mul for Slope<S, D> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        self.mix(other, self.value * other.value, other.value, self.value)
    }
}

impl<S: Real, const D: usize> Div for Slope<S, D> {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        let inverse = S::one() / other.value;
        let value = self.value * inverse;
        self.mix(other, value, inverse, -value * inverse)
    }
}

impl<S: Real, const D: usize> Add<S> for Slope<S, D> {
    type Output = Self;

    fn add(mut self, other: S) -> Self {
        self.value += other;
        self
    }
}

impl<S: Real, const D: usize> Sub<S> for Slope<S, D> {
    type Output = Self;

    fn sub(mut self, other: S) -> Self {
        self.value -= other;
        self
    }
}

impl<S: Real, const D: usize> Mul<S> for Slope<S, D> {
    type Output = Self;

    fn mul(self, other: S) -> Self {
        self.chain(self.value * other, other)
    }
}

impl<S: Real, const D: usize> Div<S> for Slope<S, D> {
    type Output = Self;

    // One division and then products, because dividing is slow on small chips.
    fn div(self, other: S) -> Self {
        self * (S::one() / other)
    }
}

impl<S: Real, const D: usize> AddAssign for Slope<S, D> {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl<S: Real, const D: usize> SubAssign for Slope<S, D> {
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

impl<S: Real, const D: usize> MulAssign for Slope<S, D> {
    fn mul_assign(&mut self, other: Self) {
        *self = *self * other;
    }
}

impl<S: Real, const D: usize> DivAssign for Slope<S, D> {
    fn div_assign(&mut self, other: Self) {
        *self = *self / other;
    }
}

/// Numbers that know how things change with each of them.
pub(crate) fn varying<S: Real, const D: usize>(values: &SVector<S, D>) -> SVector<Slope<S, D>, D> {
    SVector::from(Slope::inputs((*values).into()))
}

/// Adds the slopes of `values`, each times its weight.
pub(super) fn add<S: Real, const R: usize, const D: usize>(
    sum: &mut SVector<S, D>,
    values: &SVector<Slope<S, D>, R>,
    weights: &SVector<S, R>,
) {
    for (value, weight) in values.iter().zip(weights.iter()) {
        *sum += SVector::from(value.slopes) * *weight;
    }
}

/// The slopes as a matrix, with a row for each value.
pub(crate) fn jacobian<S: Real, const R: usize, const D: usize>(
    values: &SVector<Slope<S, D>, R>,
) -> SMatrix<S, R, D> {
    SMatrix::from_fn(|row, column| values[row].slopes[column])
}
