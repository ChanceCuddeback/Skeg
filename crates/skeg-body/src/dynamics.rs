//! What forces do.

use skeg::{
    nalgebra::{Matrix3, SMatrix, SVector, Vector3},
    optimize::Number,
    real::{Real, real},
};

use crate::{
    Joint, Link, Tree, link,
    small::{Factors, back, cross, fixed, out, turned},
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
            torques[i] = along(link.joint, &force, &moment) + accelerations[i] * link.rotor;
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

    /// How heavy the robot is for its joints: the torques for accelerations `a` are `mass * a`, and some more that does not depend on `a`.
    /// Symmetric. (The mass matrix, by the composite rigid body algorithm.)
    pub fn mass<T: Number<S>>(&self, positions: &SVector<T, N>) -> SMatrix<T, N, N> {
        let mut frames = [Frame {
            turn: Matrix3::zeros(),
            place: Vector3::zeros(),
        }; N];
        let mut bodies = [Body {
            mass: S::zero(),
            moment: Vector3::zeros(),
            inertia: Matrix3::zeros(),
        }; N];
        for (i, link) in self.links.iter().enumerate() {
            frames[i] = link.frame(positions[i]);
            bodies[i] = Body {
                mass: link.mass,
                moment: link.center.map(|x| (x * link.mass).into()),
                inertia: (link.inertia + link::moved(link.mass, &link.center)).map(Into::into),
            };
        }
        let mut mass = SMatrix::zeros();
        for (i, link) in self.links.iter().enumerate().rev() {
            // Everything from this joint on is one body now. What does it take to accelerate that by 1?
            let body = bodies[i];
            let (mut force, mut moment) = body.needs(link.joint);
            mass[(i, i)] = along(link.joint, &force, &moment) + link.rotor;
            // Each joint before has to bear that.
            let mut child = i;
            while let Some(parent) = self.links[child].parent {
                let Frame { turn, place } = &frames[child];
                force = out(turn, &force);
                moment = out(turn, &moment) + cross(place, &force);
                let share = along(self.links[parent].joint, &force, &moment);
                (mass[(parent, i)], mass[(i, parent)]) = (share, share);
                child = parent;
            }
            if let Some(parent) = link.parent {
                bodies[parent].add(&body, &frames[i]);
            }
        }
        mass
    }

    /// How the joints speed up with these torques. (Forward dynamics.)
    ///
    /// If a joint can move without moving any mass, there is no answer, and the result is not finite. That is so for a link that is only a
    /// point on its own axis. A bit of [`rotor`](Link::rotor) helps, and every real joint has some.
    pub fn accelerations<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
        speeds: &SVector<T, N>,
        torques: &SVector<T, N>,
    ) -> SVector<T, N> {
        let rest = torques - self.torques(positions, speeds, &SVector::zeros());
        Factors::of(&self.mass(positions)).solve(&rest)
    }

    /// What torques do in this state, worked out once for many torques.
    pub fn response(&self, positions: &SVector<S, N>, speeds: &SVector<S, N>) -> Response<S, N> {
        Response {
            rest: self.torques::<S>(positions, speeds, &SVector::zeros()),
            mass: Factors::of(&self.mass::<S>(positions)),
        }
    }
}

/// How a robot answers to torques in one state. From [`Tree::response`].
///
/// If only the torques vary, this is many times faster than [`Tree::accelerations`], above all if they carry slopes. A
/// [`SafetyFilter`](skeg::safety::SafetyFilter) needs just that.
#[derive(Clone, Copy, Debug)]
pub struct Response<S, const N: usize> {
    /// What it takes to keep all speeds as they are.
    rest: SVector<S, N>,
    mass: Factors<S, N>,
}

impl<S: Real, const N: usize> Response<S, N> {
    /// The same as [`Tree::accelerations`].
    pub fn accelerations<T: Number<S>>(&self, torques: &SVector<T, N>) -> SVector<T, N> {
        self.mass
            .solve(&torques.zip_map(&self.rest, |torque, rest| torque - rest))
    }
}

/// Some links that do not move compared to each other, about the joint of the first one.
#[derive(Clone, Copy)]
struct Body<S, T> {
    mass: S,
    /// The mass times its center.
    moment: Vector3<T>,
    inertia: Matrix3<T>,
}

impl<S: Real, T: Number<S>> Body<S, T> {
    /// The force and the moment that accelerate it by 1 along or about its z axis.
    fn needs(&self, joint: Joint) -> (Vector3<T>, Vector3<T>) {
        let [x, y, _] = self.moment.into();
        match joint {
            Joint::Hinge => (
                Vector3::new(-y, x, T::zero()),
                self.inertia.column(2).into_owned(),
            ),
            Joint::Slider => (
                Vector3::new(T::zero(), T::zero(), self.mass.into()),
                Vector3::new(y, -x, T::zero()),
            ),
        }
    }

    /// Takes in a body with these axes.
    fn add(&mut self, other: &Self, frame: &Frame<T>) {
        let Frame { turn, place } = frame;
        let moment = out(turn, &other.moment);
        let mass = other.mass;
        let dot = |a: &Vector3<T>, b: &Vector3<T>| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        // The parallel axis theorem, for an inertia that is not about the center of mass.
        let far = dot(place, &moment) * real::<S>(2.0) + dot(place, place) * mass;
        self.inertia += turned(turn, &other.inertia);
        for i in 0..3 {
            self.inertia[(i, i)] += far;
            for j in 0..3 {
                self.inertia[(i, j)] -=
                    place[i] * moment[j] + moment[i] * place[j] + place[i] * place[j] * mass;
            }
        }
        self.moment += moment + place.map(|x| x * mass);
        self.mass += mass;
    }
}

/// What of a force and a moment a joint has to bear itself.
fn along<T: Copy>(joint: Joint, force: &Vector3<T>, moment: &Vector3<T>) -> T {
    match joint {
        Joint::Hinge => moment[2],
        Joint::Slider => force[2],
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
