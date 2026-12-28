use num_traits::float::FloatCore;
use skeg::{
    manifold::Manifold,
    nalgebra::{
        Matrix3, Quaternion, SMatrix, SVector, Scalar, UnitQuaternion, Vector3, try_convert,
    },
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
            turn: self.turn * UnitQuaternion::from_scaled_axis(turning * seconds),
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

    pub(crate) fn matrix(&self) -> Matrix3<S> {
        self.turn.to_rotation_matrix().into_inner()
    }
}

/// How it moves, and how it turns.
fn parts<S: Real>(step: &SVector<S, 6>) -> [Vector3<S>; 2] {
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
        let back = UnitQuaternion::from_scaled_axis(-turning).to_rotation_matrix();
        let mut matrix = SMatrix::<S, 6, 6>::identity();
        matrix.fixed_view_mut::<3, 3>(3, 3).copy_from(back.matrix());
        matrix
    }
}
