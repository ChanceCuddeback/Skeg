use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{Matrix3, Rotation3, Scalar, Vector3, convert, try_convert},
    real::{Real, all_finite, real},
};

/// How a link can move compared to the one before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Joint {
    /// It turns about its z axis. Its position is an angle in rad, and what drives it a torque in N m.
    Hinge,
    /// It moves along its z axis. Its position is a distance in m, and what drives it a force in N.
    Slider,
}

/// A rigid part of a robot, and the joint that holds it.
///
/// Its axes are those of the joint: they are at the joint, move with the link, and z is the axis of the joint.
///
/// Take the numbers from the maker, or from a URDF file, where they have the same meaning if each joint has the axis `0 0 1`: `place` and
/// `turn` are the `origin` of the joint, and `center` is that of the inertia. The crate `skeg-urdf` does that for any axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link<S: Scalar> {
    /// The link that holds it, by its place in the list. `None` for the base, which does not move.
    pub parent: Option<usize>,
    /// How it can move.
    pub joint: Joint,
    /// Where the joint is, in the axes of the parent, in m.
    pub place: Vector3<S>,
    /// How the axes of this link are turned compared to those of the parent if the joint is at 0.
    pub turn: Rotation3<S>,
    /// In kg.
    pub mass: S,
    /// The center of mass, from the joint, in m.
    pub center: Vector3<S>,
    /// About the center of mass, in kg m².
    pub inertia: Matrix3<S>,
    /// What the motor adds to the inertia of the joint: that of its rotor, times the square of the gear ratio. In kg m², or in kg for a
    /// slider. (Reflected or armature inertia.)
    ///
    /// Behind a large gear, that can be more than the whole link. Makers seldom publish it. It is easy to see in a measurement: the joint
    /// speeds up more slowly than it should.
    pub rotor: S,
}

impl<S: Real> Link<S> {
    /// The same link with something fixed to it, such as a gripper and what it holds. `center` is in the axes of the link, and
    /// `inertia` about that center.
    #[must_use]
    pub fn with_load(mut self, mass: S, center: &Vector3<S>, inertia: &Matrix3<S>) -> Self {
        let both = self.mass + mass;
        if both <= S::zero() {
            return self;
        }
        let middle = (self.center * self.mass + center * mass) / both;
        self.inertia +=
            inertia + moved(self.mass, &(self.center - middle)) + moved(mass, &(center - middle));
        self.mass = both;
        self.center = middle;
        self
    }

    /// The same in another precision.
    #[must_use]
    pub fn cast<T: Real>(&self) -> Link<T> {
        let number = |x: S| -> T { convert(try_convert::<S, f64>(x).unwrap_or(f64::NAN)) };
        Link {
            parent: self.parent,
            joint: self.joint,
            place: self.place.map(number),
            turn: Rotation3::from_matrix_unchecked(self.turn.matrix().map(number)),
            mass: number(self.mass),
            center: self.center.map(number),
            inertia: self.inertia.map(number),
            rotor: number(self.rotor),
        }
    }

    /// What is wrong with it if it is number `i` in a list.
    pub(crate) fn check(&self, i: usize) -> Result<(), BadTree> {
        if self.parent.is_some_and(|parent| parent >= i) {
            return Err(BadTree::NoParent(i));
        }
        let is_finite = all_finite(&self.place)
            && all_finite(self.turn.matrix())
            && all_finite(&self.center)
            && all_finite(&self.inertia)
            && FloatCore::is_finite(self.mass)
            && FloatCore::is_finite(self.rotor);
        if !is_finite {
            return Err(BadTree::NotFinite(i));
        }
        if self.mass < S::zero() || self.rotor < S::zero() {
            return Err(BadTree::Negative(i));
        }
        if is_of_a_body(&self.inertia) {
            Ok(())
        } else {
            Err(BadTree::Inertia(i))
        }
    }
}

/// Whether there can be a body with this inertia.
pub(crate) fn is_of_a_body<S: Real>(inertia: &Matrix3<S>) -> bool {
    // Data sheets are rounded, and so is `f32`.
    let small = inertia.amax() * real(1e-6);
    let is_symmetric = (inertia - inertia.transpose()).amax() <= small;
    // Mass that is far from one axis is far from at least one of the others. (The triangle inequality.)
    let sizes = inertia.symmetric_eigenvalues();
    is_symmetric && sizes.min() >= -small && sizes.sum() >= sizes.max() * real(2.0) - small
}

/// What a mass adds to an inertia if its center is this far away. (The parallel axis theorem.)
pub(crate) fn moved<S: Real>(mass: S, by: &Vector3<S>) -> Matrix3<S> {
    (Matrix3::from_diagonal_element(by.norm_squared()) - by * by.transpose()) * mass
}

/// Why a list of links is no robot. Each has the place of the link in the list.
#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BadTree {
    /// Parents have to come before their children.
    #[error("the parent of link {0} does not come before it")]
    NoParent(usize),
    /// There is a NaN or an infinity in it.
    #[error("a number of link {0} is not finite")]
    NotFinite(usize),
    /// Neither a mass nor the inertia of a rotor can be below 0.
    #[error("the mass or the rotor of link {0} is negative")]
    Negative(usize),
    /// It is not symmetric, or it says that there is mass that is far from one axis, but close to both others.
    #[error("no body has the inertia of link {0}")]
    Inertia(usize),
    /// Something of that is wrong with the free base, or it does not resist being moved or turned.
    #[error("no free base has this mass and this inertia")]
    Base,
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn ball() -> Link<f64> {
        Link {
            parent: None,
            joint: Joint::Hinge,
            place: Vector3::zeros(),
            turn: Rotation3::identity(),
            mass: 1.0,
            center: Vector3::new(0.1, 0.0, 0.0),
            inertia: Matrix3::from_diagonal_element(0.001),
            rotor: 0.0,
        }
    }

    #[test]
    fn what_no_body_has_is_refused() {
        assert_eq!(ball().check(0), Ok(()));
        for (mass, rotor) in [(-1.0, 0.0), (1.0, -1.0)] {
            let link = Link {
                mass,
                rotor,
                ..ball()
            };
            assert_eq!(link.check(0), Err(BadTree::Negative(0)));
        }
        let nan = f64::NAN;
        for link in [
            Link {
                mass: nan,
                ..ball()
            },
            Link {
                rotor: f64::INFINITY,
                ..ball()
            },
            Link {
                place: Vector3::new(0.0, nan, 0.0),
                ..ball()
            },
            Link {
                center: Vector3::new(0.0, 0.0, nan),
                ..ball()
            },
            Link {
                inertia: Matrix3::from_diagonal_element(nan),
                ..ball()
            },
            Link {
                turn: Rotation3::from_matrix_unchecked(Matrix3::from_element(nan)),
                ..ball()
            },
        ] {
            assert_eq!(link.check(0), Err(BadTree::NotFinite(0)), "{link:?}");
        }
        let with = |x, y, z| Link {
            inertia: Matrix3::from_diagonal(&Vector3::new(x, y, z)),
            ..ball()
        };
        let mut crooked = ball();
        crooked.inertia[(0, 1)] = 0.0001;
        for link in [
            with(-1.0, 1.0, 1.0),
            with(1.0, 1.0, 3.0),
            with(3.0, 1.0, 1.0),
            crooked,
        ] {
            assert_eq!(link.check(0), Err(BadTree::Inertia(0)), "{link:?}");
        }
        // A point, and a flat plate.
        for link in [with(0.0, 0.0, 0.0), with(1.0, 1.0, 2.0)] {
            assert_eq!(link.check(0), Ok(()));
            assert_eq!(link.cast::<f32>().check(0), Ok(()));
        }
    }

    #[test]
    fn a_load_is_like_one_heavier_body() {
        let own = Matrix3::from_diagonal_element(0.001);
        let both = ball().with_load(1.0, &Vector3::new(-0.1, 0.0, 0.0), &own);
        assert!((both.mass - 2.0).abs() < 1e-15 && both.center.amax() < 1e-15);
        let right = Matrix3::from_diagonal(&Vector3::new(0.002, 0.022, 0.022));
        assert!((both.inertia - right).amax() < 1e-15, "{}", both.inertia);
        // Nothing on nothing is nothing.
        let nothing = Link {
            mass: 0.0,
            ..ball()
        };
        assert_eq!(
            nothing.with_load(0.0, &Vector3::zeros(), &Matrix3::zeros()),
            nothing
        );
    }
}
