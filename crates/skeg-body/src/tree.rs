use skeg::{
    nalgebra::{SVector, Scalar, Vector3, try_convert},
    real::{Real, real},
};

use crate::link::{BadTree, Link};

/// Where the joints of a robot are, and how fast they move: in rad and rad/s, or in m and m/s for sliders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joints<S, const N: usize> {
    /// `q` in textbooks.
    pub positions: SVector<S, N>,
    /// `v` or `q̇` in textbooks.
    pub speeds: SVector<S, N>,
}

/// A robot with `N` joints on a base that does not move.
///
/// Links can have several children, but there are no closed loops.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tree<S: Scalar, const N: usize> {
    pub(crate) links: [Link<S>; N],
    pub(crate) gravity: Vector3<S>,
}

impl<S: Real, const N: usize> Tree<S, N> {
    /// The z axis of the base points up, and gravity is 9.81 m/s².
    ///
    /// # Errors
    ///
    /// If a link cannot be. See [`BadTree`].
    pub fn new(links: [Link<S>; N]) -> Result<Self, BadTree> {
        for (i, link) in links.iter().enumerate() {
            link.check(i)?;
        }
        Ok(Self {
            links,
            gravity: Vector3::new(S::zero(), S::zero(), real(-9.81)),
        })
    }

    /// Where things fall, in the axes of the base, in m/s². For a robot on a wall or on a ceiling, or on the moon.
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vector3<S>) -> Self {
        self.gravity = gravity;
        self
    }

    /// Where things fall, in the axes of the base, in m/s².
    pub const fn gravity(&self) -> &Vector3<S> {
        &self.gravity
    }

    /// Its links.
    pub const fn links(&self) -> &[Link<S>; N] {
        &self.links
    }

    /// The same in another precision, such as `f32` after a design in `f64`.
    #[must_use]
    pub fn cast<T: Real>(&self) -> Tree<T, N> {
        let to = |x: S| real::<T>(try_convert(x).unwrap_or(f64::NAN));
        Tree {
            links: core::array::from_fn(|i| self.links[i].cast()),
            gravity: self.gravity.map(to),
        }
    }
}

#[cfg(test)]
mod tests {
    use skeg::nalgebra::{Matrix3, Rotation3};

    use super::*;
    use crate::Joint;

    #[test]
    fn a_parent_has_to_come_first() {
        let link = |parent| Link {
            parent,
            joint: Joint::Slider,
            place: Vector3::zeros(),
            turn: Rotation3::identity(),
            mass: 1.0,
            center: Vector3::zeros(),
            inertia: Matrix3::zeros(),
            rotor: 0.0,
        };
        for parent in [1, 2] {
            let tree = Tree::<f64, 2>::new([link(None), link(Some(parent))]);
            assert_eq!(tree, Err(BadTree::NoParent(1)));
        }
        assert_eq!(Tree::new([link(Some(0))]), Err(BadTree::NoParent(0)));
        let tree = Tree::new([link(None), link(Some(0)), link(Some(0)), link(None)]).unwrap();
        assert_eq!(tree.links()[2].parent, Some(0));
        let gravity = tree.cast::<f32>().cast::<f64>().gravity;
        assert!((gravity[2] + 9.81).abs() < 1e-6 && gravity.xy().amax() < 1e-9);
    }
}
