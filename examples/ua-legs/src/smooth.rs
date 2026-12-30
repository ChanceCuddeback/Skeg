//! Where the body of a robot would be if it did not sway. What its hands hold goes along with that.

use skeg::nalgebra::{UnitQuaternion, Vector2, Vector3};
use skeg_body::{Pose, Sought, Wish};

use crate::approach::around;

/// How fast it goes to where the body is, in 1/s. An error is mostly gone after 1.5 s. Hips sway about once per second, and it only takes over a fifth of that.
const FOLLOWS: f32 = 3.0;

/// Goes along with a body from above, as if a soft spring and a damper pulled it. It knows how fast the body wants to walk, so it does not stay behind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Smooth {
    /// Where it is, in the room.
    pub place: Vector2<f32>,
    /// Which way it looks, in rad.
    pub heading: f32,
    moving: Vector2<f32>,
    turning: f32,
}

impl Smooth {
    /// It begins where the body is, and stands.
    pub fn new(place: Vector2<f32>, heading: f32) -> Self {
        Self {
            place,
            heading,
            moving: Vector2::zeros(),
            turning: 0.0,
        }
    }

    /// Goes along with a body that is there and wants to walk like that, for so many `seconds`.
    pub fn follow(&mut self, seconds: f32, place: Vector2<f32>, heading: f32, wish: &Wish<f32>) {
        let faster = |off: f32, slower: f32| FOLLOWS * (FOLLOWS * off + 2.0 * slower);
        let wanted = (self.turn() * wish.moving.push(0.0)).xy();
        let (off, slower) = (place - self.place, wanted - self.moving);
        self.moving += off.zip_map(&slower, faster) * seconds;
        let off = around(heading - self.heading);
        self.turning += faster(off, wish.turning - self.turning) * seconds;
        self.place += self.moving * seconds;
        self.heading = around(self.heading + self.turning * seconds);
    }

    /// Stays where it is in the room, whatever the body does.
    pub fn stay(&mut self) {
        (self.moving, self.turning) = (Vector2::zeros(), 0.0);
    }

    /// Its axes: ahead, to the left and up.
    pub fn turn(&self) -> UnitQuaternion<f32> {
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), self.heading)
    }

    /// Where something is in the room, and how it moves there, if it goes along. `at` is in its axes, and up from `height`.
    pub fn carries(&self, at: &Pose<f32>, height: f32) -> Sought<f32> {
        let arm = self.turn() * at.place;
        let turning = Vector3::z() * self.turning;
        Sought {
            pose: Pose {
                place: self.place.push(height) + arm,
                turn: self.turn() * at.turn,
            },
            moving: self.moving.push(0.0) + turning.cross(&arm),
            turning: at.turn.inverse() * turning,
        }
    }
}
