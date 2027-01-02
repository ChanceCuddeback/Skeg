use num_traits::float::FloatCore;
use skeg::{
    nalgebra::try_convert,
    real::{Real, real},
};

/// What the motor of a joint can do. The faster it turns, the less is left. (A torque-speed curve.)
///
/// ```text
/// braking ─────────┐
/// pushing ───────┐  \
///                 \  \
///                  \   \
///                    \   \
/// 0 ─────────────┴──────┴──── speed
///              full   fastest
/// ```
///
/// All of that is at the joint, behind the gears: in N m and rad/s, or in N and m/s for sliders. It is the same in both directions.
///
/// ```
/// use skeg_body::Motor;
///
/// // One of those in a Go2 of Unitree, with the numbers of its maker.
/// let motor = Motor::<f64>::new(20.2, 23.4, 13.5, 30.0);
/// // It stands still, and can do all.
/// assert!((motor.does(18.0, 0.0) - 18.0).abs() < 1e-12);
/// // It turns fast, and only a part is left.
/// assert!((motor.does(18.0, 25.0) - 6.12).abs() < 0.01);
/// // Slowing down is easier.
/// assert!((motor.does(-18.0, 25.0) + 7.09).abs() < 0.01);
/// ```
///
/// # What it does not say
///
/// How hot it gets, what the battery does, and how long it takes until a torque is there.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(alias = "actuator")]
#[doc(alias = "torque-speed curve")]
pub struct Motor<S> {
    pushing: S,
    braking: S,
    full: S,
    fastest: S,
}

impl<S: Real> Motor<S> {
    /// `pushing` is the most that it can do in the direction in which it turns, and `braking` against that. It can do so up to the speed `full`. At `fastest`, nothing is left.
    ///
    /// If `full` and `fastest` are the same, it can do all until there. Both can be infinite.
    ///
    /// # Panics
    ///
    /// If a torque is not finite and above 0, if `full` is negative, or if `fastest` is not above 0 or below `full`.
    #[must_use]
    pub fn new(pushing: S, braking: S, full: S, fastest: S) -> Self {
        let is_fine = |x: S| FloatCore::is_finite(x) && x > S::zero();
        assert!(
            is_fine(pushing) && is_fine(braking),
            "a torque must be finite and above 0"
        );
        assert!(
            full >= S::zero() && fastest > S::zero() && full <= fastest,
            "speeds must be above 0, and the first one must not be above the second one"
        );
        Self {
            pushing,
            braking,
            full,
            fastest,
        }
    }

    /// One that does not exist: equally strong in both directions and at all speeds.
    ///
    /// # Panics
    ///
    /// If it is not finite and above 0.
    #[must_use]
    pub fn ideal(strongest: S) -> Self {
        let endless = <S as FloatCore>::infinity();
        Self::new(strongest, strongest, endless, endless)
    }

    /// The same motor with another gear behind it, that makes it so many times stronger and slower.
    ///
    /// # Panics
    ///
    /// If that is not finite and above 0.
    #[must_use]
    pub fn geared(self, ratio: S) -> Self {
        Self::new(
            self.pushing * ratio,
            self.braking * ratio,
            self.full / ratio,
            self.fastest / ratio,
        )
    }

    /// So many of them that turn the same joint together.
    ///
    /// # Panics
    ///
    /// If that is not finite and above 0.
    #[must_use]
    pub fn together(self, count: S) -> Self {
        Self::new(
            self.pushing * count,
            self.braking * count,
            self.full,
            self.fastest,
        )
    }

    /// The same in another precision.
    #[must_use]
    pub fn cast<T: Real>(&self) -> Motor<T> {
        let to = |x: S| real::<T>(try_convert(x).unwrap_or(f64::NAN));
        Motor {
            pushing: to(self.pushing),
            braking: to(self.braking),
            full: to(self.full),
            fastest: to(self.fastest),
        }
    }

    /// How hard it can push, how hard it can brake, up to which speed, and at which speed nothing is left, as in [`new`](Self::new).
    pub const fn numbers(&self) -> [S; 4] {
        [self.pushing, self.braking, self.full, self.fastest]
    }

    /// The lowest and the highest torque at this speed.
    pub fn range(&self, speed: S) -> [S; 2] {
        let left = self.left(FloatCore::abs(speed));
        let (pushing, braking) = (self.pushing * left, self.braking * left);
        if speed > S::zero() {
            [-braking, pushing]
        } else if speed < S::zero() {
            [-pushing, braking]
        } else {
            // It does not turn, so nobody can say what is with that and what is against it.
            [-braking, braking]
        }
    }

    /// What comes out if somebody asks for a torque while it turns at this speed.
    ///
    /// If the torque is not a number, that comes out, and not all that it can do. If the speed is not one, nothing comes out.
    pub fn does(&self, torque: S, speed: S) -> S {
        let [low, high] = self.range(speed);
        if torque < low {
            low
        } else if torque > high {
            high
        } else {
            torque
        }
    }

    /// The part of its strength that is left.
    fn left(&self, speed: S) -> S {
        if speed < self.full {
            S::one()
        } else if speed < self.fastest {
            (self.fastest - speed) / (self.fastest - self.full)
        } else {
            S::zero()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the code of Unitree says for its motor `Go2HV`: asked, speed, and what it does. `py/motor_reference.py` wrote that.
    const UNITREE: &str = include_str!("../tests/reference/motor.txt");

    #[test]
    fn it_is_the_motor_of_unitree() {
        let mut count = 0;
        for line in UNITREE.lines().filter(|line| !line.starts_with('#')) {
            let mut x = [0.0_f64; 7];
            for (x, word) in x.iter_mut().zip(line.split(' ')) {
                *x = word.parse().unwrap();
            }
            let [pushing, braking, full, fastest, asked, speed, right] = x;
            let motor = Motor::new(pushing, braking, full, fastest);
            let ours = motor.does(asked, speed);
            assert!((ours - right).abs() < 1e-12, "{line}: {ours}");
            count += 1;
        }
        assert!(count > 500, "{count}");
    }

    #[test]
    fn one_that_can_do_all_does_all() {
        let motor = Motor::ideal(5.0_f32);
        for speed in [-1e6, -1.0, 0.0, 1.0, 1e6] {
            assert!((motor.does(4.0, speed) - 4.0).abs() < 1e-6);
            assert!((motor.does(-9.0, speed) + 5.0).abs() < 1e-6);
        }
    }

    #[test]
    fn one_with_a_sudden_end_can_do_all_until_there() {
        let motor = Motor::new(5.0, 5.0, 10.0, 10.0);
        assert!((motor.does(9.0, 9.99) - 5.0_f64).abs() < 1e-15);
        assert!(motor.does(9.0, 10.0).abs() < 1e-15);
        assert!(motor.does(9.0, f64::INFINITY).abs() < 1e-15);
    }

    /// A gear neither makes power nor loses any here.
    #[test]
    fn a_gear_trades_speed_for_strength() {
        let (motor, ratio) = (Motor::new(20.2, 23.4, 13.5, 30.0), 1.9);
        let geared = motor.geared(ratio);
        for k in -40..40 {
            let speed = f64::from(k);
            let [low, high] = motor.range(speed);
            let [low_, high_] = geared.range(speed / ratio);
            assert!((low * ratio - low_).abs() < 1e-12 && (high * ratio - high_).abs() < 1e-12);
            let [low_, high_] = motor.together(2.0).range(speed);
            assert!((low * 2.0 - low_).abs() < 1e-12 && (high * 2.0 - high_).abs() < 1e-12);
        }
    }

    #[test]
    fn nonsense_does_not_make_it_push() {
        let motor = Motor::new(20.2, 23.4, 13.5, 30.0);
        assert!(motor.does(f64::NAN, 1.0).is_nan());
        assert!(motor.does(9.0, f64::NAN).abs() < 1e-15);
    }

    #[test]
    #[should_panic(expected = "a torque must be finite and above 0")]
    fn it_has_to_be_strong() {
        let _ = Motor::new(1.0, 0.0, 1.0, 2.0);
    }

    #[test]
    #[should_panic(expected = "the first one must not be above the second one")]
    fn it_cannot_be_weaker_before_it_is_strong() {
        let _ = Motor::new(1.0, 1.0, 3.0, 2.0);
    }
}
