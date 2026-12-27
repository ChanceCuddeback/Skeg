//! A glider that lands on a perch.
//!
//! A bird lands by pitching up until its wings stall, which brakes it within a body length. This is the model of a
//! small foam glider that does the same with nothing but an elevator. (It is the case study of the notes,
//! after Cory and Tedrake.) Both surfaces are flat plates: the air pushes each at a right angle to it, in
//! proportion to the speed and to the part of the speed that is at a right angle.

use skeg::{
    nalgebra::{SVector, Vector1, vector},
    optimize::Number,
    real::{Real, real},
};

use crate::System;

/// The glider in a vertical plane. State `(x, z, θ, φ, ẋ, ż, θ̇)`, input `φ̇`.
///
/// `z` is up, but a positive pitch `θ` points the nose *down*, and the elevator angle `φ` counts the same way,
/// relative to the body. The servo sets the speed of the elevator, not its torque.
///
/// ```
/// use skeg_lab_optimal::{System, glider::Glider, nalgebra::{SVector, Vector1}};
///
/// // Level flight at 7 m/s: without an angle of attack there is no lift.
/// let glider = Glider::default();
/// let level = SVector::from([0.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0]);
/// let falls = glider.f(&level, &Vector1::zeros())[5];
/// assert!((falls + 9.81).abs() < 1e-9);
/// // With the nose up by 0.1 rad there is.
/// let mut up = level;
/// up[2] = -0.1;
/// assert!(glider.f(&up, &Vector1::zeros())[5] > -9.81 + 5.0);
/// ```
///
/// # What it cannot do
///
/// The air stands still, and the flow follows the wing at once: there are no vortices and no ground effect.
/// The real elevator stops at [`elevator_limits`](Self::elevator_limits); the model does not know about that, so a plan has to.
///
/// # Where it differs from the notes
///
/// The numbers and the equations are those of the notes. The limits of the elevator there are -0.9473 and 0.4463 rad, though,
/// which seem to be meant for a pitch that is positive nose *up*. With the signs here, `φ > 0` lifts the nose, and 0.4463 rad
/// is not enough to stall in front of the perch, so these limits are mirrored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glider {
    /// Mass in kg.
    pub mass: f64,
    /// Inertia about the center of mass in kg m².
    pub inertia: f64,
    /// Area of the wing, with body and tail, in m².
    pub wing_area: f64,
    /// Area of the elevator in m².
    pub elevator_area: f64,
    /// From the center of mass back to the center of the wing in m.
    pub wing: f64,
    /// From the center of mass back to the hinge of the elevator in m.
    pub hinge: f64,
    /// From the hinge back to the center of the elevator in m.
    pub elevator: f64,
    /// Density of the air in kg/m³.
    pub air: f64,
    /// Gravity in m/s².
    pub gravity: f64,
    /// The lowest and the highest elevator angle in rad.
    pub elevator_limits: (f64, f64),
}

impl Default for Glider {
    /// Those of `GliderPlant` in the notes, except that the limits of the elevator are mirrored.
    fn default() -> Self {
        Self {
            mass: 0.08,
            inertia: 0.0015,
            wing_area: 0.0885,
            elevator_area: 0.0147,
            wing: 0.0,
            hinge: 0.27,
            elevator: 0.022,
            air: 1.204,
            gravity: 9.81,
            elevator_limits: (-0.4463, 0.9473),
        }
    }
}

impl Glider {
    /// How hard the air pushes a plate along its normal `(sin, cos)`, when its center moves at `(vx, vz)`.
    fn push<S: Real, T: Number<S>>(&self, area: f64, (sin, cos): (T, T), vx: T, vz: T) -> T {
        // The trace keeps the root smooth where the plate stands still. It is that of the notes.
        let speed = (vx * vx + vz * vz + T::constant(1e-10)).sqrt();
        -(sin * vx + cos * vz) * speed * real::<S>(self.air * area)
    }
}

impl System<7, 1> for Glider {
    fn rates<S: Real, T: Number<S>>(&self, x: &SVector<T, 7>, u: &Vector1<T>) -> SVector<T, 7> {
        let c = real::<S>;
        let [_, _, pitch, elevator, vx, vz, turn] = (*x).into();
        let (sin, cos) = pitch.sin_cos();
        let (sin_e, cos_e) = (pitch + elevator).sin_cos();
        let swing = (turn + u[0]) * c(self.elevator);

        let wing = self.push(
            self.wing_area,
            (sin, cos),
            vx + turn * sin * c(self.wing),
            vz + turn * cos * c(self.wing),
        );
        let tail = self.push(
            self.elevator_area,
            (sin_e, cos_e),
            vx + turn * sin * c(self.hinge) + swing * sin_e,
            vz + turn * cos * c(self.hinge) + swing * cos_e,
        );
        vector![
            vx,
            vz,
            turn,
            u[0],
            (wing * sin + tail * sin_e) / c(self.mass),
            (wing * cos + tail * cos_e) / c(self.mass) - c(self.gravity),
            (wing * c(self.wing) + tail * (elevator.cos() * c(self.hinge) + c(self.elevator)))
                / c(self.inertia)
        ]
    }
}
