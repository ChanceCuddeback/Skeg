//! Second derivatives of a model, exact up to rounding.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use nalgebra::{SMatrix, SVector};
// The version that `skeg` uses, without a dependency of our own on `num-traits`.
use rand_distr::num_traits::{One, Zero};
use skeg::optimize::Number;

/// A number that knows how it changes with `P` inputs and with `Q` inputs, and how each of its first
/// slopes changes with each of the second inputs. (Those are known as hyper-dual numbers.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Twice<const P: usize, const Q: usize> {
    value: f64,
    by_p: [f64; P],
    by_q: [f64; Q],
    by_both: [[f64; Q]; P],
}

impl<const P: usize, const Q: usize> Twice<P, Q> {
    /// `f(self)`, where `f` has this value, slope and second derivative there.
    fn chain(self, value: f64, slope: f64, bend: f64) -> Self {
        Self {
            value,
            by_p: self.by_p.map(|p| p * slope),
            by_q: self.by_q.map(|q| q * slope),
            by_both: core::array::from_fn(|i| {
                core::array::from_fn(|j| {
                    self.by_both[i][j] * slope + self.by_p[i] * self.by_q[j] * bend
                })
            }),
        }
    }

    /// `a self + b other`.
    fn mix(self, other: Self, a: f64, b: f64) -> Self {
        Self {
            value: self.value * a + other.value * b,
            by_p: core::array::from_fn(|i| self.by_p[i] * a + other.by_p[i] * b),
            by_q: core::array::from_fn(|j| self.by_q[j] * a + other.by_q[j] * b),
            by_both: core::array::from_fn(|i| {
                core::array::from_fn(|j| self.by_both[i][j] * a + other.by_both[i][j] * b)
            }),
        }
    }
}

impl Twice<1, 1> {
    /// A value that changes over time: time is the first and the second input.
    pub(crate) fn in_time(value: f64, slope: f64, bend: f64) -> Self {
        Self {
            value,
            by_p: [slope],
            by_q: [slope],
            by_both: [[bend]],
        }
    }

    /// Value, slope and second derivative over time.
    pub(crate) fn time_derivatives(self) -> (f64, f64, f64) {
        (self.value, self.by_p[0], self.by_both[0][0])
    }
}

/// Inputs that count as the first ones, the second ones, or both.
pub(crate) fn seeds<const D: usize, const P: usize, const Q: usize>(
    values: &SVector<f64, D>,
    is_p: bool,
    is_q: bool,
) -> SVector<Twice<P, Q>, D> {
    SVector::from_fn(|i, _| {
        let mut seed = Twice::from(values[i]);
        if is_p {
            seed.by_p[i] = 1.0;
        }
        if is_q {
            seed.by_q[i] = 1.0;
        }
        seed
    })
}

/// The second derivatives of `weightsᵀ values`.
pub(crate) fn bend<const R: usize, const P: usize, const Q: usize>(
    values: &SVector<Twice<P, Q>, R>,
    weights: &SVector<f64, R>,
) -> SMatrix<f64, P, Q> {
    SMatrix::from_fn(|i, j| {
        values
            .iter()
            .zip(weights.iter())
            .map(|(value, weight)| value.by_both[i][j] * weight)
            .sum()
    })
}

impl<const P: usize, const Q: usize> Number<f64> for Twice<P, Q> {
    fn value(self) -> f64 {
        self.value
    }

    fn constant(value: f64) -> Self {
        value.into()
    }

    fn sin_cos(self) -> (Self, Self) {
        let (sin, cos) = self.value.sin_cos();
        (self.chain(sin, cos, -sin), self.chain(cos, -sin, -cos))
    }

    fn exp(self) -> Self {
        let exp = self.value.exp();
        self.chain(exp, exp, exp)
    }

    fn ln(self) -> Self {
        let inverse = 1.0 / self.value;
        self.chain(self.value.ln(), inverse, -inverse * inverse)
    }

    fn sqrt(self) -> Self {
        let sqrt = self.value.sqrt();
        self.chain(sqrt, 0.5 / sqrt, -0.25 / (sqrt * self.value))
    }

    fn tanh(self) -> Self {
        let tanh = self.value.tanh();
        let slope = 1.0 - tanh * tanh;
        self.chain(tanh, slope, -2.0 * tanh * slope)
    }

    fn atan2(self, x: Self) -> Self {
        // The slope of the angle is (x dy − y dx) / (x² + y²), whose own slope follows from the product rule.
        let square = self.value * self.value + x.value * x.value;
        let (a, b) = (x.value / square, -self.value / square);
        let mut angle = self.mix(x, a, b);
        angle.value = self.value.atan2(x.value);
        for i in 0..P {
            for j in 0..Q {
                let turn_p = a * self.by_p[i] + b * x.by_p[i];
                let turn_q = a * self.by_q[j] + b * x.by_q[j];
                let grow_p = (x.value * x.by_p[i] + self.value * self.by_p[i]) / square;
                let grow_q = (x.value * x.by_q[j] + self.value * self.by_q[j]) / square;
                angle.by_both[i][j] -= turn_p * grow_q + turn_q * grow_p;
            }
        }
        angle
    }
}

impl<const P: usize, const Q: usize> From<f64> for Twice<P, Q> {
    fn from(value: f64) -> Self {
        Self {
            value,
            by_p: [0.0; P],
            by_q: [0.0; Q],
            by_both: [[0.0; Q]; P],
        }
    }
}

impl<const P: usize, const Q: usize> Zero for Twice<P, Q> {
    fn zero() -> Self {
        0.0.into()
    }

    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }
}

impl<const P: usize, const Q: usize> One for Twice<P, Q> {
    fn one() -> Self {
        1.0.into()
    }
}

impl<const P: usize, const Q: usize> Neg for Twice<P, Q> {
    type Output = Self;

    fn neg(self) -> Self {
        self * -1.0
    }
}

impl<const P: usize, const Q: usize> Add for Twice<P, Q> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self.mix(other, 1.0, 1.0)
    }
}

impl<const P: usize, const Q: usize> Sub for Twice<P, Q> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.mix(other, 1.0, -1.0)
    }
}

impl<const P: usize, const Q: usize> Mul for Twice<P, Q> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        let mut product = self.mix(other, other.value, self.value);
        product.value = self.value * other.value;
        for i in 0..P {
            for j in 0..Q {
                product.by_both[i][j] +=
                    self.by_p[i] * other.by_q[j] + other.by_p[i] * self.by_q[j];
            }
        }
        product
    }
}

impl<const P: usize, const Q: usize> Div for Twice<P, Q> {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        let inverse = 1.0 / other.value;
        let square = inverse * inverse;
        self * other.chain(inverse, -square, 2.0 * square * inverse)
    }
}

impl<const P: usize, const Q: usize> Add<f64> for Twice<P, Q> {
    type Output = Self;

    fn add(mut self, other: f64) -> Self {
        self.value += other;
        self
    }
}

impl<const P: usize, const Q: usize> Sub<f64> for Twice<P, Q> {
    type Output = Self;

    fn sub(mut self, other: f64) -> Self {
        self.value -= other;
        self
    }
}

impl<const P: usize, const Q: usize> Mul<f64> for Twice<P, Q> {
    type Output = Self;

    fn mul(self, other: f64) -> Self {
        self.chain(self.value * other, other, 0.0)
    }
}

impl<const P: usize, const Q: usize> Div<f64> for Twice<P, Q> {
    type Output = Self;

    fn div(self, other: f64) -> Self {
        self.chain(self.value / other, 1.0 / other, 0.0)
    }
}

impl<const P: usize, const Q: usize> AddAssign for Twice<P, Q> {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl<const P: usize, const Q: usize> SubAssign for Twice<P, Q> {
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

impl<const P: usize, const Q: usize> MulAssign for Twice<P, Q> {
    fn mul_assign(&mut self, other: Self) {
        *self = *self * other;
    }
}

impl<const P: usize, const Q: usize> DivAssign for Twice<P, Q> {
    fn div_assign(&mut self, other: Self) {
        *self = *self / other;
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{Vector1, Vector2};
    use skeg::optimize::Slope;

    use super::*;

    /// Uses every operation.
    fn mess<T: Number<f64>>(x: T, y: T) -> T {
        let (sin, cos) = (x * y).sin_cos();
        let mut sum = (sin / (y * y + 1.0)).exp() - cos.tanh() * 2.0;
        sum += (x * x + 2.0).ln() * y.squared().sqrt() - (x - 0.5) / 3.0;
        sum -= (x + y * T::constant(2.0)).atan2(cos - 3.0);
        sum *= -x;
        sum /= y - 4.0;
        sum
    }

    #[test]
    fn second_derivatives_match_differences_of_the_first() {
        let at = Vector2::new(0.7, -1.3);
        let slopes = |v: Vector2<f64>| {
            let [x, y] = Slope::<f64, 2>::inputs(v.into());
            Vector2::from(mess(x, y).slopes)
        };
        let v = seeds::<2, 2, 2>(&at, true, true);
        let exact = bend(&Vector1::new(mess(v[0], v[1])), &Vector1::new(1.0));
        for j in 0..2 {
            let mut step = Vector2::zeros();
            step[j] = 1e-5;
            let small = (slopes(at + step) - slopes(at - step)) / 2e-5;
            assert!((small - exact.column(j)).amax() < 1e-8, "{small} {exact}");
        }
        assert!((mess(v[0], v[1]).value() - mess(at.x, at.y)).abs() < 1e-15);
    }
}
