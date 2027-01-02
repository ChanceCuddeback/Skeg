//! Eyes for robots with legs, such as a lidar and a depth camera. This also runs on a chip.

use skeg::{
    nalgebra::{ComplexField, Matrix3, UnitQuaternion, Vector3},
    real::Real,
};
use skeg_body::{Floating, HeightMap, Pose, State};

/// 64 cells of 4 cm: 1.28 m to each side.
pub type Map = HeightMap<f32, 64>;

/// How far off the robot may be about what is up, together with how somebody mounted the eye, in rad.
const TILT: f32 = 0.01;

/// Something that sees how far away the ground is.
#[derive(Clone, Copy, Debug)]
pub struct Eye<S: Real> {
    /// The link that carries it, or `None` for the base.
    pub link: Option<usize>,
    /// Where it is on that link. It looks along its x axis, and z is up for it.
    pub pose: Pose<S>,
    /// How far off a distance may be, in m (one sigma), and how much more for the square of the distance, in 1/m.
    pub noise: [S; 2],
}

impl Eye<f64> {
    /// The same in `f32`.
    pub fn cast(&self) -> Eye<f32> {
        Eye {
            link: self.link,
            pose: self.pose.cast(),
            noise: self.noise.map(|x| x as f32),
        }
    }
}

impl Eye<f32> {
    /// Where it is in the room.
    pub fn place<const N: usize>(
        &self,
        robot: &Floating<f32, N>,
        state: &State<f32, N>,
    ) -> Pose<f32> {
        let at = |point: Vector3<f32>| {
            robot.point(
                state,
                self.link,
                &(self.pose.place + self.pose.turn * point),
            )
        };
        let place = at(Vector3::zeros());
        let axes = [Vector3::x(), Vector3::y(), Vector3::z()].map(|axis| at(axis) - place);
        Pose {
            place,
            turn: UnitQuaternion::from_matrix(&Matrix3::from_columns(&axes)),
        }
    }

    /// How far off the height of a point may be that it sees so far `away`, in the axes of the room.
    pub fn doubt(&self, away: &Vector3<f32>) -> f32 {
        let far = away.norm().max(1e-3);
        let along = (self.noise[0] + self.noise[1] * far * far) * away.z / far;
        // If it looks a bit too far up, everything seems higher, the more the farther it is.
        ComplexField::sqrt(along * along + TILT * TILT * away.xy().norm_squared())
    }
}
