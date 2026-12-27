//! A quadrotor in three dimensions, and the regulator that lets it hover.
//!
//! See [`PlanarQuadrotor`](crate::systems::PlanarQuadrotor) for the one that stays in a vertical plane.

use skeg::{
    nalgebra::{SMatrix, SVector, Vector3, Vector4},
    optimize::Number,
    real::{Real, real},
};

use crate::{
    System,
    lqr::{LqrError, Regulator, stabilize},
};

/// A flying cross with a rotor at the end of each arm. The inputs are the four thrusts in N.
///
/// The state is `(x, y, z, roll, pitch, yaw)` and its rates, `z` being up. The body turns by yaw about `z`, then by pitch about its new
/// `y` axis, then by roll about its new `x` axis. Rotor 0 is at the front (`+x` of the body), 1 on the left (`+y`), 2 at the back
/// and 3 on the right. Rotors 0 and 2 push the body to yaw one way, and 1 and 3 the other. There is no drag.
///
/// All states and equations are those of Drake's `QuadrotorPlant`. At a pitch of ±90° yaw and roll are the same turn, and the rates become
/// infinite.
///
/// ```
/// use skeg_lab_optimal::{System, quadrotor::Quadrotor};
/// use skeg_lab_optimal::nalgebra::{SMatrix, SVector, Vector3};
///
/// let quadrotor = Quadrotor::default();
/// let hold = quadrotor.hover_at(&Vector3::new(0.0, 0.0, 1.0), &SMatrix::identity(), &SMatrix::identity())?;
/// // Dropped on its side, 1 m lower.
/// let mut start = SVector::zeros();
/// start[3] = 1.2;
/// let states = quadrotor.simulate(&start, 0.005, 2000, |_, x| hold.command(x));
/// assert!((states[2000] - hold.state).amax() < 0.01);
/// # Ok::<(), skeg_lab_optimal::lqr::LqrError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quadrotor {
    /// Mass in kg.
    pub mass: f64,
    /// From the center to each rotor in m.
    pub arm: f64,
    /// Inertias about the axes of the body in kg m².
    pub inertia: [f64; 3],
    /// Torque about the axis of a rotor per thrust in m.
    pub drag: f64,
    /// Gravity in m/s².
    pub gravity: f64,
}

impl Default for Quadrotor {
    /// Those of Drake 1.60, which are those of a Skydio 2.
    fn default() -> Self {
        Self {
            mass: 0.775,
            arm: 0.15,
            inertia: [0.0015, 0.0025, 0.0035],
            drag: 0.0245,
            gravity: 9.81,
        }
    }
}

impl Quadrotor {
    /// The thrusts that keep it in place.
    pub fn hover(&self) -> Vector4<f64> {
        Vector4::repeat(0.25 * self.mass * self.gravity)
    }

    /// The regulator that keeps it at one place, level and facing along `x`.
    ///
    /// # Errors
    ///
    /// Those of [`lqr`](crate::lqr::lqr).
    pub fn hover_at(
        &self,
        place: &Vector3<f64>,
        q: &SMatrix<f64, 12, 12>,
        r: &SMatrix<f64, 4, 4>,
    ) -> Result<Regulator<12, 4>, LqrError> {
        let mut state = SVector::<f64, 12>::zeros();
        state.fixed_rows_mut::<3>(0).copy_from(place);
        stabilize(self, &state, &self.hover(), q, r)
    }
}

impl System<12, 4> for Quadrotor {
    fn rates<S: Real, T: Number<S>>(&self, x: &SVector<T, 12>, u: &Vector4<T>) -> SVector<T, 12> {
        let c = real::<S>;
        let ((sr, cr), (sp, cp), (sy, cy)) = (x[3].sin_cos(), x[4].sin_cos(), x[5].sin_cos());
        let (roll, pitch, yaw) = (x[9], x[10], x[11]);

        // The axis of the rotors, seen from the ground.
        let lift = (u[0] + u[1] + u[2] + u[3]) / c(self.mass);
        let up = [cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr];

        // How fast it turns about the axes of its body.
        let p = roll - yaw * sp;
        let q = pitch * cr + yaw * cp * sr;
        let r = yaw * cp * cr - pitch * sr;
        // Torque is what changes that, together with the inertias (Euler's equations).
        let [ix, iy, iz] = self.inertia;
        let dp = ((u[1] - u[3]) * c(self.arm) + q * r * c(iy - iz)) / c(ix);
        let dq = ((u[2] - u[0]) * c(self.arm) + r * p * c(iz - ix)) / c(iy);
        let dr = ((u[0] - u[1] + u[2] - u[3]) * c(self.drag) + p * q * c(ix - iy)) / c(iz);

        // The same for the angles: the rates of `p`, `q` and `r` above, solved for those of `roll`, `pitch` and `yaw`.
        let aside = dq + roll * (pitch * sr - yaw * cp * cr) + yaw * pitch * sp * sr;
        let down = dr + roll * (pitch * cr + yaw * cp * sr) + yaw * pitch * sp * cr;
        let turning = (aside * sr + down * cr) / cp;
        SVector::from([
            x[6],
            x[7],
            x[8],
            roll,
            pitch,
            yaw,
            lift * up[0],
            lift * up[1],
            lift * up[2] - c(self.gravity),
            dp + turning * sp + yaw * pitch * cp,
            aside * cr - down * sr,
            turning,
        ])
    }
}
