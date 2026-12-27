//! Swing-up by energy shaping.
//!
//! An upright pendulum at rest has a certain energy, and a pendulum without friction that has this energy swings all the way
//! up by itself. So it is enough to control one number, the energy, and that only takes one motor: it adds energy
//! by pushing along with the motion, and takes it away by pushing against it.
//!
//! What all the laws here have in common is [`pump`]. The rest depends on the robot:
//!
//! - [`PendulumPump`]: a torque at the pivot, with a limit that may be far too small to lift the pendulum directly.
//! - [`CartPolePump`]: chooses the acceleration of the cart ([collocated](crate::partial_feedback::collocated) linearization). The
//!   pole then moves like a pendulum whose torque is that acceleration times the cosine of its angle.
//! - [`AcrobotPump`]: Spong's law. It keeps the elbow almost straight and pumps through it.
//!
//! None of them stays at the top, because the energy says nothing about where on its path the
//! robot is. Close to the top, hand over to an LQR: [`skeg::region::Switch`] does that. Each law here is a
//! [`Policy`], so it can be the last [`Stage`](skeg::region::Stage) of a list, with a region that is
//! [everywhere](skeg::region::Region::everywhere).
//!
//! They cannot start from hanging straight down at rest, where nothing moves that they could push along with.
//! A small nudge is enough.
//!
//! Only for the pendulum and the pole does the notes' argument show that the energy gets where it should. The other terms, which
//! center the cart or straighten the elbow, spoil the argument, and it takes simulations to find gains that work.

use nalgebra::{SVector, Vector1, Vector2, Vector4};
use skeg::Policy;

use crate::{
    partial_feedback::{Manipulator, collocated, split},
    systems::{Acrobot, CartPole, Pendulum},
};

/// The push that brings the energy to where it should be: `−gain · excess · speed`.
///
/// `excess` is the energy minus the wanted one, and `speed` is what the push works on, so that the energy changes with
/// `push · speed`. Then the excess never grows, and it shrinks whenever there is some speed. A limit on the
/// push does not change that, as only its sign matters.
pub fn pump(excess: f64, speed: f64, gain: f64) -> f64 {
    -gain * excess * speed
}

fn limited(u: f64, limit: f64) -> Option<Vector1<f64>> {
    // `clamp` keeps NaN.
    let u = u.clamp(-limit, limit);
    u.is_finite().then(|| Vector1::new(u))
}

/// Energy shaping for a [`Pendulum`] with a limited torque.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PendulumPump {
    /// The model. Only the ratio of length and gravity has to be right.
    pub pendulum: Pendulum,
    /// How much torque for each J of missing energy and each rad/s. In 1/(N m s) · s²: above 0.
    pub gain: f64,
    /// The largest torque in N m.
    pub limit: f64,
}

impl PendulumPump {
    /// The energy minus that at rest at the top.
    pub fn excess(&self, x: &Vector2<f64>) -> f64 {
        let Pendulum {
            mass,
            length,
            gravity,
            ..
        } = self.pendulum;
        self.pendulum.energy(x) - mass * gravity * length
    }
}

/// The age does not matter.
impl Policy for PendulumPump {
    type Scalar = f64;
    type State = Vector2<f64>;
    type Command = Vector1<f64>;

    fn command(&self, x: &Vector2<f64>, _: f64) -> Option<Vector1<f64>> {
        // Make up for friction, and then pump.
        let torque = self.pendulum.damping * x[1] + pump(self.excess(x), x[1], self.gain);
        limited(torque, self.limit)
    }
}

/// Energy shaping for the pole of a [`CartPole`], with springs and dampers that keep the cart near 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartPolePump {
    /// The model.
    pub robot: CartPole,
    /// How much acceleration of the cart for each J that the pole lacks, and each rad/s.
    pub gain: f64,
    /// How much acceleration for each m that the cart is off.
    pub position: f64,
    /// How much acceleration for each m/s of the cart.
    pub speed: f64,
    /// The largest force in N.
    pub limit: f64,
}

impl CartPolePump {
    /// The energy of the pole, as if its pivot did not move, minus that at rest at the top.
    pub fn excess(&self, x: &Vector4<f64>) -> f64 {
        let CartPole {
            pole,
            length,
            gravity,
            ..
        } = self.robot;
        let speed = length * x[3];
        pole * (0.5 * speed * speed - gravity * length * (1.0 + x[1].cos()))
    }

    /// The acceleration of the cart that it asks for.
    pub fn acceleration(&self, x: &Vector4<f64>) -> f64 {
        // The energy of the pole changes with −m l · ẍ · θ̇ cos θ.
        let pumped = -pump(self.excess(x), x[3] * x[1].cos(), self.gain);
        pumped - self.position * x[0] - self.speed * x[2]
    }
}

/// The age does not matter.
impl Policy for CartPolePump {
    type Scalar = f64;
    type State = Vector4<f64>;
    type Command = Vector1<f64>;

    fn command(&self, x: &Vector4<f64>, _: f64) -> Option<Vector1<f64>> {
        let (q, v) = split(x);
        let wanted = Vector1::new(self.acceleration(x));
        limited(collocated(&self.robot, &q, &v, &wanted)?[0], self.limit)
    }
}

/// Spong's swing-up of an [`Acrobot`], in the form that Drake has it.
///
/// A [collocated](crate::partial_feedback::collocated) law keeps the elbow almost straight, and a torque on top of that pumps
/// energy into it, through the speed of the elbow.
///
/// The notes pump with an acceleration of the elbow instead, along with the speed of the *shoulder*. Both are published, and
/// both work with gains of their own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcrobotPump {
    /// The model.
    pub robot: Acrobot,
    /// How much torque for each J that is missing, and each rad/s of the elbow.
    pub gain: f64,
    /// How much acceleration for each rad that the elbow is bent.
    pub position: f64,
    /// How much acceleration for each rad/s of the elbow.
    pub speed: f64,
    /// The largest torque in N m.
    pub limit: f64,
}

impl Default for AcrobotPump {
    /// Drake's gains, for Drake's acrobot. For other ones, they often do not work.
    fn default() -> Self {
        Self {
            robot: Acrobot::default(),
            gain: 5.0,
            position: 50.0,
            speed: 5.0,
            limit: 20.0,
        }
    }
}

impl AcrobotPump {
    /// The energy minus that at rest at the top.
    pub fn excess(&self, x: &Vector4<f64>) -> f64 {
        let (q, v) = split(x);
        let top = Vector2::new(core::f64::consts::PI, 0.0);
        self.robot.energy(&q, &v) - self.robot.potential(&top)
    }
}

/// The age does not matter. The elbow does not count whole turns as 0, so it unwinds. If it should not, give the
/// [region](skeg::region::Region) angles.
impl Policy for AcrobotPump {
    type Scalar = f64;
    type State = Vector4<f64>;
    type Command = Vector1<f64>;

    fn command(&self, x: &Vector4<f64>, _: f64) -> Option<Vector1<f64>> {
        let (q, v) = split(x);
        let wanted = SVector::<f64, 1>::new(-self.position * q[1] - self.speed * v[1]);
        let straighten = collocated(&self.robot, &q, &v, &wanted)?[0];
        limited(
            straighten + pump(self.excess(x), v[1], self.gain),
            self.limit,
        )
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;
    use crate::System;

    #[test]
    fn the_energy_at_the_top_is_the_goal() {
        let pendulum = PendulumPump {
            pendulum: Pendulum::default(),
            gain: 0.1,
            limit: 3.0,
        };
        assert!(pendulum.excess(&Vector2::new(PI, 0.0)).abs() < 1e-12);
        let cart = CartPolePump {
            robot: CartPole::default(),
            gain: 1.0,
            position: 1.0,
            speed: 1.0,
            limit: 100.0,
        };
        assert!(cart.excess(&Vector4::new(3.0, PI, 1.0, 0.0)).abs() < 1e-12);
        let acrobot = AcrobotPump::default();
        assert!(acrobot.excess(&Vector4::new(PI, 0.0, 0.0, 0.0)).abs() < 1e-12);
        assert_eq!(acrobot.command(&Vector4::repeat(f64::NAN), 0.0), None);
        assert_eq!(cart.command(&Vector4::repeat(f64::NAN), 0.0), None);
        assert_eq!(pendulum.command(&Vector2::repeat(f64::NAN), 0.0), None);
    }

    #[test]
    fn the_excess_of_a_pendulum_never_grows() {
        // From below and from above, with a third of the torque that could lift it directly.
        let pump = PendulumPump {
            pendulum: Pendulum::default(),
            gain: 1.0,
            limit: 1.6,
        };
        for start in [Vector2::new(0.1, 0.0), Vector2::new(0.0, 12.0)] {
            let mut before = pump.excess(&start).abs();
            let path = pump.pendulum.simulate(&start, 1e-3, 15_000, |t, x| {
                pump.command(x, t).expect("a finite state")
            });
            for x in &path {
                let now = pump.excess(x).abs();
                // The torque stays the same for 1 ms, so it can overshoot a little.
                assert!(now < before + 1e-4, "{now} after {before}");
                before = now;
            }
            assert!(before < 0.01, "{before}");
        }
    }
}
