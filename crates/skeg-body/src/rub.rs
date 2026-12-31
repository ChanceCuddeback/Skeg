use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{ComplexField, SVector},
    real::Real,
};

/// The friction in the joints of a robot, as far as the robot knows it. (Coulomb friction, and its compensation.)
///
/// Motors and gears rub, so less arrives at a joint than its motor gives. A robot can find out how much without help: it moves each joint slowly up and down, and half of what is between both torques is friction. Then it can add that to
/// what it asks of its motors, and take it off what its motors say. This is about the robot alone, and says nothing about its surroundings.
///
/// ```
/// use skeg::nalgebra::SVector;
/// use skeg_body::Rub;
///
/// // Two joints. A speed of 0.2 rad/s is clearly not noise.
/// let rub = Rub::new([1.7, 0.3], 0.2);
/// // The first one turns, the second one rests.
/// let takes = rub.takes(&SVector::from([5.0, 0.0]));
/// assert!((takes[0] - 1.7_f64).abs() < 1e-9 && takes[1] == 0.0);
/// // So its motor has to give more, if 10 N m should arrive.
/// assert!((10.0 + takes[0] - 11.7).abs() < 1e-9);
/// ```
///
/// # What it does not say
///
/// What a joint does that rests. It sticks, and the friction can be anything up to its limit, in both directions. So this says 0 there. It also leaves out that friction grows with the load, the speed or the cold.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(alias = "friction compensation")]
#[doc(alias = "stiction")]
pub struct Rub<S, const N: usize> {
    most: SVector<S, N>,
    slow: S,
}

impl<S: Real, const N: usize> Rub<S, N> {
    /// `most` is the friction of each joint that turns, in N m or N. Speeds much below `slow`, in rad/s or m/s, may be noise, so there it only counts partly. Otherwise, the motors would shake while a joint rests.
    ///
    /// # Panics
    ///
    /// If a friction is not finite or negative, or if `slow` is not finite and above 0.
    #[must_use]
    pub fn new(most: [S; N], slow: S) -> Self {
        assert!(
            most.iter()
                .all(|x| FloatCore::is_finite(*x) && *x >= S::zero()),
            "friction must be finite and not negative"
        );
        assert!(
            FloatCore::is_finite(slow) && slow > S::zero(),
            "a speed must be finite and above 0"
        );
        Self {
            most: most.into(),
            slow,
        }
    }

    /// One that rubs nowhere.
    #[must_use]
    pub fn none() -> Self {
        Self::new([S::zero(); N], S::one())
    }

    /// What friction takes from each motor at these speeds. It has the sign of the speed.
    #[must_use]
    pub fn takes(&self, speeds: &SVector<S, N>) -> SVector<S, N> {
        self.most.zip_map(speeds, |most, speed| {
            most * ComplexField::tanh(speed / self.slow)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_pushes_against_the_way_that_a_joint_turns() {
        let rub = Rub::new([2.0_f64, 0.5, 1.0], 0.1);
        let takes = rub.takes(&SVector::from([3.0, -3.0, 0.0]));
        assert!((takes - SVector::from([2.0, -0.5, 0.0])).norm() < 1e-12);
    }

    #[test]
    fn noise_does_not_shake_it() {
        let rub = Rub::new([2.0_f64], 0.2);
        // A joint that rests, and a sensor that says 0.02 rad/s.
        assert!(rub.takes(&SVector::from([0.02])).norm() < 0.21);
        assert!(rub.takes(&SVector::from([1.0])).norm() > 1.99);
    }

    /// A joint of 0.1 kg m² that should speed up by 10 rad/s², and sticks with up to 0.5 N m.
    fn turns(rub: &Rub<f64, 1>) -> f64 {
        let (inertia, step, mut speed) = (0.1, 1e-4, 0.0_f64);
        for _ in 0..5_000 {
            let gives = inertia * 10.0 + rub.takes(&SVector::from([speed]))[0];
            speed += step * (gives - 0.5 * (speed / 1e-3).tanh()) / inertia;
        }
        speed
    }

    #[test]
    fn a_joint_moves_as_it_should_if_the_robot_knows_its_friction() {
        // After 0.5 s, it should turn with 5 rad/s.
        assert!(turns(&Rub::none()) < 2.6);
        assert!((turns(&Rub::new([0.5], 0.2)) - 5.0).abs() < 0.3);
        // It does not run away if the robot is wrong by a fifth.
        assert!((turns(&Rub::new([0.6], 0.2)) - 5.0).abs() < 0.6);
    }

    #[test]
    #[should_panic(expected = "friction must be finite")]
    fn friction_is_not_negative() {
        let _ = Rub::new([-1.0_f64], 0.1);
    }
}
