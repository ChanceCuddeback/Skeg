//! The numbers of a UR5e.
//!
//! They are those of the maker, from `config/ur5e` of the
//! [Universal Robots ROS2 description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description). Each real arm is a
//! bit different: its controller knows how, from a calibration in the factory.
//!
//! The inertia of the motors is not among them, so [`rotor`](skeg_body::Link::rotor) is 0 here. The last wrist weighs next to
//! nothing without its motor, so accelerations of the wrist from this model are too large.

// The numbers in this file come with this license (BSD-3-Clause), which names no copyright holder:
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the copyright holder nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

use skeg::nalgebra::{Matrix3, Rotation3, Vector3};
use skeg_body::{Joint, Link};

/// The most that each joint can do, in N m.
pub const TORQUES: [f64; 6] = [150.0, 150.0, 150.0, 28.0, 28.0, 28.0];

/// How fast each joint can turn, in rad/s.
pub const SPEED: f64 = core::f64::consts::PI;

/// Shoulder, upper arm, forearm and the three wrists. A gripper or a load goes on the last one, with
/// [`with_load`](Link::with_load).
#[must_use]
pub fn links() -> [Link<f64>; 6] {
    use core::f64::consts::{FRAC_PI_2 as QUARTER, PI};
    let still = [0.0; 3];
    let bent = [QUARTER, 0.0, 0.0];
    // Place and turn of the joint; mass, its center, and how far its inertia is turned about x; and that: xx, xy, xz, yy, yz, zz.
    let rows = [
        (
            ([0.0, 0.0, 0.1625], still),
            (3.761, [0.0, -0.00193, -0.02561], QUARTER),
            [
                0.007_002_10,
                0.000_000_73,
                -0.000_010_53,
                0.006_480_91,
                0.000_499_94,
                0.006_572_86,
            ],
        ),
        (
            ([0.0, 0.0, 0.0], bent),
            (8.058, [-0.2125, 0.0, 0.11336], 0.0),
            [
                0.015_058_85,
                -0.000_054_00,
                0.000_005_63,
                0.333_880_86,
                -0.000_001_81,
                0.332_472_07,
            ],
        ),
        (
            ([-0.425, 0.0, 0.0], still),
            (2.846, [-0.2422, 0.0, 0.0265], 0.0),
            [
                0.003_996_32,
                -0.000_013_65,
                0.001_372_72,
                0.078_792_54,
                -0.000_006_60,
                0.078_485_10,
            ],
        ),
        (
            ([-0.3922, 0.0, 0.1333], still),
            (1.37, [0.0, -0.01634, -0.0018], QUARTER),
            [
                0.001_654_91,
                -0.000_002_82,
                -0.000_004_38,
                0.001_359_62,
                0.000_101_57,
                0.001_262_79,
            ],
        ),
        (
            ([0.0, -0.0997, 0.0], bent),
            (1.3, [0.0, 0.01634, -0.0018], -QUARTER),
            [
                0.001_356_17,
                -0.000_002_74,
                0.000_004_44,
                0.001_278_27,
                -0.000_050_48,
                0.000_966_14,
            ],
        ),
        (
            ([0.0, 0.0996, 0.0], [QUARTER, PI, PI]),
            (0.365, [0.0, 0.0, -0.001_159], 0.0),
            [
                0.000_186_94,
                0.000_000_06,
                -0.000_000_17,
                0.000_189_08,
                -0.000_000_92,
                0.000_257_56,
            ],
        ),
    ];
    core::array::from_fn(|i| {
        let ((place, [roll, pitch, yaw]), (mass, center, turned), [xx, xy, xz, yy, yz, zz]) =
            rows[i];
        let turned = Rotation3::from_euler_angles(turned, 0.0, 0.0);
        let inertia = Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz);
        Link {
            parent: i.checked_sub(1),
            joint: Joint::Hinge,
            place: Vector3::from(place),
            turn: Rotation3::from_euler_angles(roll, pitch, yaw),
            mass,
            center: Vector3::from(center),
            inertia: turned * inertia * turned.transpose(),
            rotor: 0.0,
        }
    })
}
