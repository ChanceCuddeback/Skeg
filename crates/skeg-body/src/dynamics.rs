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
pub(crate) struct Motion<T> {
    /// How fast it turns, and how fast that changes.
    pub turning: Vector3<T>,
    pub turning_change: Vector3<T>,
    /// The acceleration of its joint. Gravity counts as one upwards.
    pub acceleration: Vector3<T>,
}

/// A force, and a moment about the joint, in the axes of a link.
#[derive(Clone, Copy)]
pub(crate) struct Load<T> {
    pub force: Vector3<T>,
    pub moment: Vector3<T>,
}

impl<T> Load<T> {
    /// What a body needs to move like this.
    pub(crate) fn of<S: Real>(
        (mass, center, inertia): (S, &Vector3<S>, &Matrix3<S>),
        motion: &Motion<T>,
    ) -> Self
    where
        T: Number<S>,
    {
        let center = center.map(Into::into);
        let force = at(motion, &center).map(|a| a * mass);
        let moment = fixed(inertia, &motion.turning_change)
            + cross(&motion.turning, &fixed(inertia, &motion.turning))
            + cross(&center, &force);
        Self { force, moment }
    }

    /// The same for the parent.
    pub(crate) fn seen_from_parent<S: Real>(&self, frame: &Frame<T>) -> Self
    where
        T: Number<S>,
    {
        let force = out(&frame.turn, &self.force);
        let moment = out(&frame.turn, &self.moment) + cross(&frame.place, &force);
        Self { force, moment }
    }

    /// What of it a joint has to bear itself.
    pub(crate) fn along(&self, joint: Joint) -> T
    where
        T: Copy,
    {
        match joint {
            Joint::Hinge => self.moment[2],
            Joint::Slider => self.force[2],
        }
    }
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
        let ground = Motion {
            turning: Vector3::zeros(),
            turning_change: Vector3::zeros(),
            // Seen from the ground, everything that is held up accelerates upwards.
            acceleration: self.gravity.map(|g| (-g).into()),
        };
        self.sweep(&ground, positions, speeds, accelerations).0
    }

    /// The same for a base that moves, and what that base has to bear of it.
    pub(crate) fn sweep<T: Number<S>>(
        &self,
        base: &Motion<T>,
        positions: &SVector<T, N>,
        speeds: &SVector<T, N>,
        accelerations: &SVector<T, N>,
    ) -> (SVector<T, N>, Load<T>) {
        let nothing = Vector3::<T>::zeros();
        let mut motions = [*base; N];
        let mut frames = [Frame {
            turn: Matrix3::zeros(),
            place: nothing,
        }; N];
        let mut on_base = Load {
            force: nothing,
            moment: nothing,
        };
        // What each link needs from its joint.
        let mut needs = [on_base; N];

        // From the base to the tips: how everything moves.
        for (i, link) in self.links.iter().enumerate() {
            let frame = link.frame(positions[i]);
            let before = link.parent.map_or(*base, |parent| motions[parent]);
            let motion = moved(link.joint, &frame, &before, speeds[i], accelerations[i]);
            let need = Load::of((link.mass, &link.center, &link.inertia), &motion);
            (motions[i], frames[i], needs[i]) = (motion, frame, need);
        }

        // And back: each joint carries all that comes after it.
        let mut torques = SVector::zeros();
        for (i, link) in self.links.iter().enumerate().rev() {
            torques[i] = needs[i].along(link.joint) + accelerations[i] * link.rotor;
            let need = needs[i].seen_from_parent(&frames[i]);
            let before = link
                .parent
                .map_or(&mut on_base, |parent| &mut needs[parent]);
            before.force += need.force;
            before.moment += need.moment;
        }
        (torques, on_base)
    }

    /// What the joints have to do to hold the robot still against gravity. A part of [`torques`](Self::torques).
    pub fn holding<T: Number<S>>(&self, positions: &SVector<T, N>) -> SVector<T, N> {
        self.torques(positions, &SVector::zeros(), &SVector::zeros())
    }

    /// How heavy the robot is for its joints: the torques for accelerations `a` are `mass * a`, and some more that does not depend on `a`.
    /// Symmetric. (The mass matrix, by the composite rigid body algorithm.)
    pub fn mass<T: Number<S>>(&self, positions: &SVector<T, N>) -> SMatrix<T, N, N> {
        self.compose(positions, |_, _, _| ())
    }

    /// The same, and shows what comes down to the base: for each joint, what it takes there to accelerate it by 1. If a joint is on the base
    /// itself, also everything that hangs on that joint as one body, and where that is.
    pub(crate) fn compose<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
        mut show: impl FnMut(usize, &Load<T>, Option<(&Body<S, T>, &Frame<T>)>),
    ) -> SMatrix<T, N, N> {
        let mut frames = [Frame {
            turn: Matrix3::zeros(),
            place: Vector3::zeros(),
        }; N];
        let mut bodies = [Body::nothing(); N];
        for (i, link) in self.links.iter().enumerate() {
            frames[i] = link.frame(positions[i]);
            bodies[i] = Body::of(link.mass, &link.center, &link.inertia);
        }
        let mut mass = SMatrix::zeros();
        for (i, link) in self.links.iter().enumerate().rev() {
            // Everything from this joint on is one body now. What does it take to accelerate that by 1?
            let body = bodies[i];
            let mut load = body.needs(link.joint);
            mass[(i, i)] = load.along(link.joint) + link.rotor;
            // Each joint before has to bear that.
            let mut child = i;
            while let Some(parent) = self.links[child].parent {
                load = load.seen_from_parent(&frames[child]);
                let share = load.along(self.links[parent].joint);
                (mass[(parent, i)], mass[(i, parent)]) = (share, share);
                child = parent;
            }
            let on_base = link.parent.is_none().then_some((&body, &frames[i]));
            show(i, &load.seen_from_parent(&frames[child]), on_base);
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
pub(crate) struct Body<S, T> {
    pub mass: S,
    /// The mass times its center.
    pub moment: Vector3<T>,
    pub inertia: Matrix3<T>,
}

impl<S: Real, T: Number<S>> Body<S, T> {
    fn nothing() -> Self {
        Self {
            mass: S::zero(),
            moment: Vector3::zeros(),
            inertia: Matrix3::zeros(),
        }
    }

    pub(crate) fn of(mass: S, center: &Vector3<S>, inertia: &Matrix3<S>) -> Self {
        Self {
            mass,
            moment: center.map(|x| (x * mass).into()),
            inertia: (inertia + link::moved(mass, center)).map(Into::into),
        }
    }

    /// The force and the moment that accelerate it by 1 along or about its z axis.
    fn needs(&self, joint: Joint) -> Load<T> {
        let ([x, y, _], zero) = (self.moment.into(), T::zero());
        match joint {
            Joint::Hinge => Load {
                force: Vector3::new(-y, x, zero),
                moment: self.inertia.column(2).into_owned(),
            },
            Joint::Slider => Load {
                force: Vector3::new(zero, zero, self.mass.into()),
                moment: Vector3::new(y, -x, zero),
            },
        }
    }

    /// Takes in a body with these axes.
    pub(crate) fn add(&mut self, other: &Self, frame: &Frame<T>) {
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
