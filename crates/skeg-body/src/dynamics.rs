//! What forces do.

use skeg::{
    nalgebra::{Matrix3, SVector, Vector3},
    optimize::Number,
    real::Real,
};

use crate::{
    Joint, Link, Tree,
    small::{back, cross, fixed, out},
};

/// Where the axes of a link are compared to those of its parent.
#[derive(Clone, Copy)]
pub(crate) struct Frame<T> {
    /// From the axes of the link to those of the parent.
    pub turn: Matrix3<T>,
    /// From the joint of the parent, in the axes of the parent.
    pub place: Vector3<T>,
}

impl<S: Real> Link<S> {
    pub(crate) fn frame<T: Number<S>>(&self, position: T) -> Frame<T> {
        let still = self.turn.matrix();
        let place = self.place.map(Into::into);
        match self.joint {
            Joint::Hinge => {
                let (sin, cos) = position.sin_cos();
                let turn = Matrix3::from_fn(|i, j| match j {
                    0 => cos * still[(i, 0)] + sin * still[(i, 1)],
                    1 => cos * still[(i, 1)] - sin * still[(i, 0)],
                    _ => still[(i, 2)].into(),
                });
                Frame { turn, place }
            }
            Joint::Slider => Frame {
                turn: still.map(Into::into),
                place: Vector3::from_fn(|i, _| position * still[(i, 2)] + self.place[i]),
            },
        }
    }
}

/// How a link moves, in its own axes.
#[derive(Clone, Copy)]
struct Motion<T> {
    /// How fast it turns, and how fast that changes.
    turning: Vector3<T>,
    turning_change: Vector3<T>,
    /// The acceleration of its joint. Gravity counts as one upwards.
    acceleration: Vector3<T>,
}

impl<S: Real, const N: usize> Tree<S, N> {
    /// What the joints have to do so that the robot accelerates like this, also against gravity. (Inverse dynamics, by the recursive
    /// Newton-Euler algorithm.)
    ///
    /// For links with several children, for hinges in N m and for sliders in N. There is no friction in it.
    pub fn torques<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
        speeds: &SVector<T, N>,
        accelerations: &SVector<T, N>,
    ) -> SVector<T, N> {
        let nothing = Vector3::<T>::zeros();
        // Seen from the ground, everything that is held up accelerates upwards.
        let base = Motion {
            turning: nothing,
            turning_change: nothing,
            acceleration: self.gravity.map(|g| (-g).into()),
        };
        let mut motions = [base; N];
        let mut frames = [Frame {
            turn: Matrix3::zeros(),
            place: nothing,
        }; N];
        // What each link needs from its joint: a force, and a moment about the joint.
        let mut needs = [(nothing, nothing); N];

        // From the base to the tips: how everything moves.
        for (i, link) in self.links.iter().enumerate() {
            let frame = link.frame(positions[i]);
            let before = link.parent.map_or(base, |parent| motions[parent]);
            let motion = moved(link.joint, &frame, &before, speeds[i], accelerations[i]);
            let center = link.center.map(Into::into);
            let turning_moment = fixed(&link.inertia, &motion.turning);
            let force = at(&motion, &center).map(|a| a * link.mass);
            let moment = fixed(&link.inertia, &motion.turning_change)
                + cross(&motion.turning, &turning_moment)
                + cross(&center, &force);
            (motions[i], frames[i], needs[i]) = (motion, frame, (force, moment));
        }

        // And back: each joint carries all that comes after it.
        let mut torques = SVector::zeros();
        for (i, link) in self.links.iter().enumerate().rev() {
            let (force, moment) = needs[i];
            let own = match link.joint {
                Joint::Hinge => moment[2],
                Joint::Slider => force[2],
            };
            torques[i] = own + accelerations[i] * link.rotor;
            if let Some(parent) = link.parent {
                let Frame { turn, place } = &frames[i];
                let force = out(turn, &force);
                needs[parent].0 += force;
                needs[parent].1 += out(turn, &moment) + cross(place, &force);
            }
        }
        torques
    }

    /// What the joints have to do to hold the robot still against gravity. A part of [`torques`](Self::torques).
    pub fn holding<T: Number<S>>(&self, positions: &SVector<T, N>) -> SVector<T, N> {
        self.torques(positions, &SVector::zeros(), &SVector::zeros())
    }
}

/// How a link moves if its parent moves like `before`.
fn moved<S: Real, T: Number<S>>(
    joint: Joint,
    frame: &Frame<T>,
    before: &Motion<T>,
    speed: T,
    acceleration: T,
) -> Motion<T> {
    let mut motion = Motion {
        turning: back(&frame.turn, &before.turning),
        turning_change: back(&frame.turn, &before.turning_change),
        acceleration: back(&frame.turn, &at(before, &frame.place)),
    };
    // What the joint adds along z. Its axis turns with the parent, and that is another acceleration.
    let [x, y, _] = motion.turning.into();
    match joint {
        Joint::Hinge => {
            motion.turning[2] += speed;
            motion.turning_change += Vector3::new(y * speed, -x * speed, acceleration);
        }
        Joint::Slider => {
            let twice = speed + speed;
            motion.acceleration += Vector3::new(y * twice, -x * twice, acceleration);
        }
    }
    motion
}

/// The acceleration of a point of a link.
fn at<S: Real, T: Number<S>>(motion: &Motion<T>, point: &Vector3<T>) -> Vector3<T> {
    let outwards = cross(&motion.turning, &cross(&motion.turning, point));
    motion.acceleration + cross(&motion.turning_change, point) + outwards
}
