//! Where things are.

use skeg::{
    nalgebra::{Matrix3, Rotation3, SMatrix, SVector, Vector3},
    optimize::Number,
    real::{Real, real},
};

use crate::{
    Joint, Joints, Tree,
    dynamics::Load,
    small::{back, cross, out, product},
};

/// Where a link is, in the axes of the base.
#[derive(Clone, Copy)]
struct Pose<T> {
    turn: Matrix3<T>,
    place: Vector3<T>,
}

impl<S: Real, const N: usize> Tree<S, N> {
    /// Where all links are.
    fn poses<T: Number<S>>(&self, positions: &SVector<T, N>) -> [Pose<T>; N] {
        let mut poses = [Pose {
            turn: Matrix3::zeros(),
            place: Vector3::zeros(),
        }; N];
        for (i, link) in self.links.iter().enumerate() {
            let frame = link.frame(positions[i]);
            poses[i] = link.parent.map_or(
                Pose {
                    turn: frame.turn,
                    place: frame.place,
                },
                |parent| {
                    let Pose { turn, place } = &poses[parent];
                    Pose {
                        turn: product(turn, &frame.turn),
                        place: out(turn, &frame.place) + place,
                    }
                },
            );
        }
        poses
    }

    /// A link and all that hold it, one after the other down to the base.
    fn down_from(&self, link: usize) -> impl Iterator<Item = usize> + '_ {
        core::iter::successors(Some(link), |link| self.links[*link].parent)
    }

    /// Where a point of a link is, in the axes of the base. `at` is where it is on the link: from its joint, in the axes of the link.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn point<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
        link: usize,
        at: &Vector3<S>,
    ) -> Vector3<T> {
        self.down_from(link).fold(at.map(Into::into), |point, i| {
            let frame = self.links[i].frame(positions[i]);
            out(&frame.turn, &point) + frame.place
        })
    }

    /// The same, and how fast it moves, both in the axes of the base.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn moving_point<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
        speeds: &SVector<T, N>,
        link: usize,
        at: &Vector3<S>,
    ) -> (Vector3<T>, Vector3<T>) {
        let start = (at.map(Into::into), Vector3::zeros());
        self.down_from(link).fold(start, |(point, speed), i| {
            let link = &self.links[i];
            let frame = link.frame(positions[i]);
            let [x, y, _]: [T; 3] = point.into();
            let own = match link.joint {
                Joint::Hinge => Vector3::new(-y * speeds[i], x * speeds[i], T::zero()),
                Joint::Slider => Vector3::new(T::zero(), T::zero(), speeds[i]),
            };
            (
                out(&frame.turn, &point) + frame.place,
                out(&frame.turn, &(speed + own)),
            )
        })
    }

    /// Where a point of a link is, how fast it moves, and how fast the link turns, all in the axes of the base.
    pub(crate) fn turning_point(
        &self,
        joints: &Joints<S, N>,
        link: usize,
        at: &Vector3<S>,
    ) -> [Vector3<S>; 3] {
        let start = [*at, Vector3::zeros(), Vector3::zeros()];
        self.down_from(link)
            .fold(start, |[place, speed, turning], i| {
                let link = &self.links[i];
                let frame = link.frame::<S>(joints.positions[i]);
                let own = Vector3::new(S::zero(), S::zero(), joints.speeds[i]);
                let (speed, turning) = match link.joint {
                    Joint::Hinge => (speed + own.cross(&place), turning + own),
                    Joint::Slider => (speed + own, turning),
                };
                [
                    frame.turn * place + frame.place,
                    frame.turn * speed,
                    frame.turn * turning,
                ]
            })
    }

    /// Where a point of a link is, how fast it moves, and how that changes, all in the axes of the base.
    pub(crate) fn speeding_point<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
        speeds: &SVector<T, N>,
        accelerations: &SVector<T, N>,
        link: usize,
        at: &Vector3<S>,
    ) -> [Vector3<T>; 3] {
        let start = [at.map(Into::into), Vector3::zeros(), Vector3::zeros()];
        self.down_from(link).fold(start, |point, i| {
            let link = &self.links[i];
            let frame = link.frame(positions[i]);
            let along = |x: T| Vector3::new(T::zero(), T::zero(), x);
            let (speed, change) = (along(speeds[i]), along(accelerations[i]));
            let [place, speed, change] = match link.joint {
                Joint::Hinge => carried(&point, &speed, &change),
                Joint::Slider => [point[0], point[1] + speed, point[2] + change],
            };
            [
                out(&frame.turn, &place) + frame.place,
                out(&frame.turn, &speed),
                out(&frame.turn, &change),
            ]
        })
    }

    /// How fast a link turns compared to the base, and how that changes, both in the axes of the base.
    pub(crate) fn turning(
        &self,
        positions: &SVector<S, N>,
        speeds: &SVector<S, N>,
        accelerations: &SVector<S, N>,
        link: usize,
    ) -> [Vector3<S>; 2] {
        let start = [Vector3::zeros(), Vector3::zeros()];
        self.down_from(link).fold(start, |[turning, change], i| {
            let link = &self.links[i];
            let turn = link.frame::<S>(positions[i]).turn;
            let (own, its) = match link.joint {
                Joint::Hinge => (speeds[i], accelerations[i]),
                Joint::Slider => (S::zero(), S::zero()),
            };
            let along = |x: S| Vector3::new(S::zero(), S::zero(), x);
            // What turns on something that turns gets carried round.
            let change = change + along(its) + along(own).cross(&turning);
            [turn * (turning + along(own)), turn * change]
        })
    }

    /// How a link is turned: from its own axes to those of the base.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn turn(&self, positions: &SVector<S, N>, link: usize) -> Rotation3<S> {
        let turn = self.down_from(link).fold(Matrix3::identity(), |turn, i| {
            self.links[i].frame::<S>(positions[i]).turn * turn
        });
        Rotation3::from_matrix_unchecked(turn)
    }

    /// Times the speeds of the joints, this is how fast a point of a link moves (the first 3 rows), and how fast the link turns (the
    /// last 3), both in the axes of the base.
    ///
    /// The other way round, its transpose times a force at that point and a moment is what they cost the joints.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn jacobian(
        &self,
        positions: &SVector<S, N>,
        link: usize,
        at: &Vector3<S>,
    ) -> SMatrix<S, 6, N> {
        let poses = self.poses::<S>(positions);
        let point = poses[link].turn * at + poses[link].place;
        let mut jacobian = SMatrix::<S, 6, N>::zeros();
        for i in self.down_from(link) {
            let axis = poses[i].turn.column(2).into_owned();
            let (moving, turning) = match self.links[i].joint {
                Joint::Hinge => (axis.cross(&(point - poses[i].place)), axis),
                Joint::Slider => (axis, Vector3::zeros()),
            };
            jacobian.fixed_view_mut::<3, 1>(0, i).copy_from(&moving);
            jacobian.fixed_view_mut::<3, 1>(3, i).copy_from(&turning);
        }
        jacobian
    }

    /// What a force at a point of a link does to the joints, and what the base has to bear of it. The force is in the axes of the base.
    pub(crate) fn pushed<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
        link: usize,
        at: &Vector3<S>,
        force: &Vector3<T>,
    ) -> (SVector<T, N>, Load<T>) {
        self.loaded(positions, link, |turn| {
            let force = back(turn, force);
            Load {
                force,
                moment: cross(&at.map(Into::into), &force),
            }
        })
    }

    /// The same for any load on a link. `load` gets how the link is turned, and says it in the axes of the link, about its joint.
    pub(crate) fn loaded<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
        link: usize,
        load: impl FnOnce(&Matrix3<T>) -> Load<T>,
    ) -> (SVector<T, N>, Load<T>) {
        let mut turn = Matrix3::<T>::identity();
        for i in self.down_from(link) {
            turn = product(&self.links[i].frame(positions[i]).turn, &turn);
        }
        let mut load = load(&turn);
        // Then each joint takes its part, down to the base.
        let mut joints = SVector::zeros();
        for i in self.down_from(link) {
            joints[i] = load.along(self.links[i].joint);
            load = load.seen_from_parent(&self.links[i].frame(positions[i]));
        }
        (joints, load)
    }

    /// Where a point of a link is, and how fast it moves for each joint, in the axes of the base. It only looks at the joints that hold the link.
    pub(crate) fn reach(
        &self,
        positions: &SVector<S, N>,
        link: usize,
        at: &Vector3<S>,
    ) -> (Vector3<S>, SMatrix<S, 3, N>) {
        let (mut point, mut moving) = (*at, SMatrix::<S, 3, N>::zeros());
        for i in self.down_from(link) {
            let own = match self.links[i].joint {
                Joint::Hinge => Vector3::new(-point.y, point.x, S::zero()),
                Joint::Slider => Vector3::z(),
            };
            moving.set_column(i, &own);
            let frame = self.links[i].frame::<S>(positions[i]);
            point = frame.turn * point + frame.place;
            // Those that came before are in these axes now, too.
            for j in self.down_from(link) {
                let turned = frame.turn * moving.column(j);
                moving.set_column(j, &turned);
                if j == i {
                    break;
                }
            }
        }
        (point, moving)
    }

    /// The center of mass of the whole robot, in the axes of the base. Not finite if it has no mass.
    pub fn center_of_mass<T: Number<S>>(&self, positions: &SVector<T, N>) -> Vector3<T> {
        let (sum, mass) = self.weighted_center(positions);
        sum.map(|x| x / mass)
    }

    /// The mass times its center, and the mass.
    pub(crate) fn weighted_center<T: Number<S>>(
        &self,
        positions: &SVector<T, N>,
    ) -> (Vector3<T>, S) {
        let (mut sum, mut mass) = (Vector3::<T>::zeros(), S::zero());
        for (link, pose) in self.links.iter().zip(self.poses(positions)) {
            let center = out(&pose.turn, &link.center.map(Into::into)) + pose.place;
            sum += center.map(|x| x * link.mass);
            mass += link.mass;
        }
        (sum, mass)
    }

    /// The energy of its motion, with that of the rotors, and that of its height, in J. The latter is 0 if the center of mass is where the base is.
    pub fn energy(&self, positions: &SVector<S, N>, speeds: &SVector<S, N>) -> [S; 2] {
        let mass = self
            .links
            .iter()
            .fold(S::zero(), |sum, link| sum + link.mass);
        let height = if mass > S::zero() {
            -self.center_of_mass::<S>(positions).dot(&self.gravity)
        } else {
            S::zero()
        };
        let moving = speeds.dot(&(self.mass::<S>(positions) * speeds)) * real(0.5);
        [moving, mass * height]
    }
}

/// Where a point is, how it moves and how that changes, if all of that happens on something that turns at this speed, which changes like that.
pub(crate) fn carried<S: Real, T: Number<S>>(
    [place, speed, acceleration]: &[Vector3<T>; 3],
    turning: &Vector3<T>,
    change: &Vector3<T>,
) -> [Vector3<T>; 3] {
    let around = cross(turning, place);
    // What moves outwards on something that turns gets faster twice: it comes to where all is faster, and its direction turns.
    let sideways = cross(turning, &(speed + speed + around));
    [
        *place,
        speed + around,
        acceleration + cross(change, place) + sideways,
    ]
}
