use skeg::{
    Controller, Elapsed,
    nalgebra::{ComplexField, SVector, Scalar},
    real::{Real, all_finite, real},
};

use crate::{Joints, Tree};

/// Where the joints should be at a moment, how fast they should move then, and how that should change.
///
/// All three have to belong together: the speeds are how fast the positions change, and so on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wanted<S, const N: usize> {
    /// In rad, or in m for sliders.
    pub positions: SVector<S, N>,
    /// Per second.
    pub speeds: SVector<S, N>,
    /// Per second, twice.
    pub accelerations: SVector<S, N>,
}

/// Keeps a robot on a path, with its model. (Computed torque control, or inverse dynamics control.)
///
/// It works out the torques for the wanted accelerations, and adds a spring and a damper to those. If the model is right, each joint gets back
/// to the path as if it were alone: heavy or stretched out makes no difference.
///
/// The torques are all that the joints have to do, also against gravity. If a robot wants to hear something else, put a wrapper behind this,
/// such as `skeg_ur::Ur`.
///
/// # What it cannot do
///
/// - **It knows no limits.** If a path asks for more than the motors can do, the robot leaves it.
/// - **It does not learn.** An unknown load or friction leaves a constant error, which gets smaller with more stiffness.
/// - **It does not make a path.** The three parts of [`Wanted`] have to come from somewhere, without jumps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Follow<S: Scalar, const N: usize> {
    tree: Tree<S, N>,
    stiffness: SVector<S, N>,
    damping: SVector<S, N>,
}

impl<S: Real, const N: usize> Follow<S, N> {
    /// How hard each joint gets pulled back, in 1/s²: with 400, a small error is mostly gone after 0.2 s, because `√400` is 20 per second. The
    /// damping fits to that, so that nothing swings.
    ///
    /// Stay well below what the rate of the loop allows. The root should be at most a tenth of the number of steps per second.
    ///
    /// # Panics
    ///
    /// If a stiffness is negative or not finite.
    #[must_use]
    pub fn new(tree: Tree<S, N>, stiffness: SVector<S, N>) -> Self {
        assert!(
            all_finite(&stiffness) && stiffness.iter().all(|k| *k >= S::zero()),
            "a stiffness must be finite and not negative"
        );
        Self {
            tree,
            stiffness,
            damping: stiffness.map(|k| ComplexField::sqrt(k) * real(2.0)),
        }
    }

    /// The model.
    pub const fn tree(&self) -> &Tree<S, N> {
        &self.tree
    }

    /// The same, to change it, such as after the robot has picked something up.
    pub const fn tree_mut(&mut self) -> &mut Tree<S, N> {
        &mut self.tree
    }
}

/// It remembers nothing.
impl<S: Real, const N: usize> Controller for Follow<S, N> {
    type Scalar = S;
    type Input = (Joints<S, N>, Wanted<S, N>);
    /// All that each joint has to do, in N m, or in N for sliders.
    type Output = SVector<S, N>;
    type State = ();

    fn step(&mut self, (joints, wanted): &Self::Input, _: Elapsed<S>) -> Option<SVector<S, N>> {
        let away = wanted.positions - joints.positions;
        let slower = wanted.speeds - joints.speeds;
        let accelerations = wanted.accelerations
            + self.stiffness.component_mul(&away)
            + self.damping.component_mul(&slower);
        let torques = self
            .tree
            .torques(&joints.positions, &joints.speeds, &accelerations);
        // Every number of the input is in there somewhere, so nonsense shows.
        (all_finite(&accelerations) && all_finite(&torques)).then_some(torques)
    }

    fn state(&self) {}

    fn restore(&mut self, (): ()) {}
}
