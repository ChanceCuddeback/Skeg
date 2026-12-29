use num_traits::float::FloatCore;
use skeg::{
    manifold::{Manifold, Space},
    nalgebra::{
        Matrix3, Quaternion, SMatrix, SVector, Scalar, UnitQuaternion, Vector3, try_convert,
    },
    optimize::Number,
    real::{Real, real},
};

/// Where something is in a room, and how it is turned there.
///
/// It is a [`Manifold`], so filters and controllers of `skeg` can work with it. A step of one has 6 numbers: how it moves, **in the axes of
/// the room**, and how it turns, **about its own axes**, as an axis times an angle in rad. That is what a position sensor and a gyroscope see, and
/// how `MuJoCo` counts.
#[derive(Clone, Copy, Debug)]
pub struct Pose<S: Scalar> {
    /// In m.
    pub place: Vector3<S>,
    /// From its own axes to those of the room.
    pub turn: UnitQuaternion<S>,
}

impl<S: Real> PartialEq for Pose<S> {
    /// The same numbers. (`q` and `-q` are the same turn, and equal too.)
    fn eq(&self, other: &Self) -> bool {
        self.place == other.place && self.turn == other.turn
    }
}

impl<S: Real> Pose<S> {
    /// At the origin of the room, and not turned.
    #[must_use]
    pub fn origin() -> Self {
        Self {
            place: Vector3::zeros(),
            turn: UnitQuaternion::identity(),
        }
    }

    /// Where it is after so many seconds if it moves and turns like this all the time.
    #[must_use]
    pub fn moved(&self, moving: &Vector3<S>, turning: &Vector3<S>, seconds: S) -> Self {
        Self {
            place: self.place + moving * seconds,
            turn: self.turn * turned::<S, S>(&(turning * seconds)),
        }
    }

    /// The same in another precision.
    #[must_use]
    pub fn cast<T: Real>(&self) -> Pose<T> {
        let to = |x: S| real::<T>(try_convert(x).unwrap_or(f64::NAN));
        Pose {
            place: self.place.map(to),
            turn: UnitQuaternion::new_normalize(Quaternion::from(self.turn.coords.map(to))),
        }
    }
}

impl<T: Scalar + Copy> Pose<T> {
    /// From its own axes to those of the room.
    pub(crate) fn matrix<S: Real>(&self) -> Matrix3<T>
    where
        T: Number<S>,
    {
        let [x, y, z, w]: [T; 4] = self.turn.coords.into();
        let twice = |a: T, b: T| (a * b) + (a * b);
        let one = T::one();
        Matrix3::new(
            one - twice(y, y) - twice(z, z),
            twice(x, y) - twice(w, z),
            twice(x, z) + twice(w, y),
            twice(x, y) + twice(w, z),
            one - twice(x, x) - twice(z, z),
            twice(y, z) - twice(w, x),
            twice(x, z) - twice(w, y),
            twice(y, z) + twice(w, x),
            one - twice(x, x) - twice(y, y),
        )
    }
}

/// First `other`, then `turn`.
pub(crate) fn after<S: Real, T: Number<S>>(
    turn: &Quaternion<T>,
    other: &Quaternion<T>,
) -> Quaternion<T> {
    let ([b, c, d, a], [f, g, h, e]): ([T; 4], [T; 4]) = (turn.coords.into(), other.coords.into());
    Quaternion::new(
        a * e - b * f - c * g - d * h,
        a * f + b * e + c * h - d * g,
        a * g - b * h + c * e + d * f,
        a * h + b * g - c * f + d * e,
    )
}

/// Rounding lets the length drift away from 1.
pub(crate) fn whole_turn<S: Real, T: Number<S>>(turn: &Quaternion<T>) -> UnitQuaternion<T> {
    let square = turn
        .coords
        .iter()
        .fold(T::zero(), |sum, x| sum + x.squared());
    let share = T::one() / square.sqrt();
    UnitQuaternion::new_unchecked(Quaternion::from(turn.coords.map(|x| x * share)))
}

/// A turn about an axis by its length, in rad. (The exponential map.)
///
/// Like [`UnitQuaternion::from_scaled_axis`]. But that one takes sines in `f64` on a chip, even for `f32`.
pub(crate) fn turned<S: Real, T: Number<S>>(axis: &Vector3<T>) -> UnitQuaternion<T> {
    let half = axis.map(|x| x * real::<S>(0.5));
    let square = half[0].squared() + half[1].squared() + half[2].squared();
    let (share, cos) = if square.value() < real(1e-3) {
        // Most turns within a step are so small that a few terms are exact.
        let series = |terms: [f64; 4]| {
            let sum = terms
                .iter()
                .rev()
                .fold(T::zero(), |sum, term| sum * square + real::<S>(*term));
            T::one() - square * sum
        };
        (
            series([1.0 / 6.0, -1.0 / 120.0, 1.0 / 5040.0, 0.0]),
            series([0.5, -1.0 / 24.0, 1.0 / 720.0, -1.0 / 40320.0]),
        )
    } else {
        let angle = square.sqrt();
        let (sin, cos) = angle.sin_cos();
        (sin / angle, cos)
    };
    UnitQuaternion::new_unchecked(Quaternion::new(
        cos,
        half[0] * share,
        half[1] * share,
        half[2] * share,
    ))
}

/// The shortest turn that does the same, as an axis times an angle. (The logarithm.) It also has the right slopes at 0.
fn axis_of<S: Real, T: Number<S>>(turn: &Quaternion<T>) -> Vector3<T> {
    // `q` and `-q` are the same turn.
    let sign: S = if turn.coords[3].value() < S::zero() {
        -S::one()
    } else {
        S::one()
    };
    let [x, y, z, cos] = turn.coords.map(|x| x * sign).into();
    let square = x.squared() + y.squared() + z.squared();
    let share = if square.value() < real(1e-3) {
        // `2 asin(sin) / sin`
        [2.0, 1.0 / 3.0, 3.0 / 20.0, 5.0 / 56.0, 35.0 / 576.0]
            .iter()
            .rev()
            .fold(T::zero(), |sum, term| sum * square + real::<S>(*term))
    } else {
        let sin = square.sqrt();
        sin.atan2(cos) * real::<S>(2.0) / sin
    };
    Vector3::new(x * share, y * share, z * share)
}

/// How it moves, and how it turns.
fn parts<T: Scalar>(step: &SVector<T, 6>) -> [Vector3<T>; 2] {
    [0, 3].map(|first| step.fixed_rows::<3>(first).into_owned())
}

impl<S: Real> Manifold<S, 6> for Pose<S> {
    fn plus(&self, step: &SVector<S, 6>) -> Self {
        let [moving, turning] = parts(step);
        self.moved(&moving, &turning, S::one())
    }

    fn minus(&self, from: &Self) -> SVector<S, 6> {
        let moving = self.place - from.place;
        let between = from.turn.inverse() * self.turn;
        // The short way round. And nonsense has to stay nonsense.
        let turning = if between.coords.iter().all(|x| FloatCore::is_finite(*x)) {
            between.scaled_axis()
        } else {
            Vector3::repeat(<S as FloatCore>::nan())
        };
        SVector::from_fn(|i, _| if i < 3 { moving[i] } else { turning[i - 3] })
    }

    fn transport(&self, step: &SVector<S, 6>) -> SMatrix<S, 6, 6> {
        let [_, turning] = parts(step);
        let back = turned::<S, S>(&-turning).to_rotation_matrix();
        let mut matrix = SMatrix::<S, 6, 6>::identity();
        matrix.fixed_view_mut::<3, 3>(3, 3).copy_from(back.matrix());
        matrix
    }
}

impl<S: Real> Space<S, 6> for Pose<S> {
    type With<T: Number<S>> = Pose<T>;

    fn origin() -> Self {
        Self::origin()
    }

    fn moved<T: Number<S>>(&self, step: &SVector<T, 6>) -> Pose<T> {
        let [moving, turning] = parts(step);
        let own = Quaternion::from(self.turn.coords.map(Into::into));
        Pose {
            place: moving.zip_map(&self.place, |moving, place| moving + place),
            turn: UnitQuaternion::new_unchecked(after(&own, &turned::<S, T>(&turning))),
        }
    }

    fn step_to<T: Number<S>>(&self, to: &Pose<T>) -> SVector<T, 6> {
        let back = Quaternion::from(self.turn.conjugate().coords.map(Into::into));
        let turning = axis_of(&after(&back, &to.turn));
        SVector::from_fn(|i, _| {
            if i < 3 {
                to.place[i] - self.place[i]
            } else {
                turning[i - 3]
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_are_those_of_nalgebra() {
        for size in [0.0, 1e-9, 1e-3, 0.0632, 0.0633, 0.3, 3.0, 7.0] {
            let axis = Vector3::new(0.6, -0.48, 0.64) * size;
            let off = turned(&axis).coords - UnitQuaternion::from_scaled_axis(axis).coords;
            assert!(off.norm() < 3e-15, "{size}: {off}");
            let single = turned(&axis.cast::<f32>()).coords.cast::<f64>();
            // An angle of 7 rad has no more digits.
            assert!((single - turned(&axis).coords).norm() < 6e-7, "{size}");
        }
        assert!(
            turned(&Vector3::new(0.0, f64::NAN, 0.0))
                .coords
                .iter()
                .any(|x| x.is_nan())
        );
    }
}
