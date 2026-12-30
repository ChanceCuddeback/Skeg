//! How a humanoid walks up to something on a table, to take it with its hands.

use skeg::nalgebra::{Vector2, Vector3};
use skeg_body::{Floating, Foot, Pose, State, Wish};

use crate::g1::{CORNERS, JOINTS, feet};

/// It first stops so much further back, and only goes closer if it stands straight in front of its goal.
const BEFORE: f32 = 0.28;
/// How long it takes to raise its hands, in s.
const RAISES: f32 = 2.5;
/// It sways while it stands. This is how long it takes the mean of where it is, in s.
const CALM: f32 = 0.5;

/// How far it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// It is on the way to the place in front of its goal, with its arms down.
    Far,
    /// It stands there and raises its hands.
    Raises,
    /// It goes closer.
    Near,
    /// It stands where it should.
    There,
}

/// Walks to a place and stops there: first a bit in front of it, and then slowly with raised hands. With these, it cannot go sideways as fast.
#[derive(Clone, Debug)]
pub struct Approach {
    soles: [Foot<f32>; CORNERS],
    /// How much further than its goal it has to walk, so that it stands there after that, in m.
    lead: Vector2<f32>,
    /// How far its goal is away on average, in m.
    still: Vector2<f32>,
    /// Since when it raises its hands and goes closer.
    near: Option<f32>,
    /// Since when it stands.
    since: Option<f32>,
}

impl Default for Approach {
    fn default() -> Self {
        Self::new()
    }
}

impl Approach {
    /// It begins far away.
    pub fn new() -> Self {
        Self {
            soles: feet(1.0),
            lead: Vector2::zeros(),
            still: Vector2::zeros(),
            near: None,
            since: None,
        }
    }

    /// Says how to walk so that the middle between its feet gets to `goal`, and how far it is. `seconds` is how long the last step took.
    pub fn step(
        &mut self,
        now: f32,
        seconds: f32,
        robot: &Floating<f32, JOINTS>,
        state: &State<f32, JOINTS>,
        goal: &Pose<f32>,
    ) -> (Wish<f32>, At) {
        let heading = |ahead: Vector3<f32>| ahead.y.atan2(ahead.x);
        let own = heading(state.pose.turn * Vector3::x());
        let wanted = goal.turn * Vector3::x();
        let place = goal.place - wanted * if self.near.is_some() { 0.0 } else { BEFORE };
        // Its pelvis goes back if its arms reach out, but its feet stay where they are.
        let soles = self.soles.iter();
        let middle = soles
            .map(|sole| robot.point(state, sole.link, &sole.at))
            .sum::<Vector3<f32>>()
            / CORNERS as f32;
        let way = (place - middle).xy();
        let missing = Vector2::new(
            own.cos() * way.x + own.sin() * way.y,
            own.cos() * way.y - own.sin() * way.x,
        );
        self.still += (missing - self.still) * (seconds / (CALM + seconds));
        let still = self.still;
        let missing = missing + self.lead;
        let turning = around(heading(wanted) - own);
        let mut wish = Wish {
            moving: Vector2::zeros(),
            turning: 0.0,
        };
        let raises = self.near.is_some_and(|then| now - then < RAISES);
        let at = match self.near {
            None => At::Far,
            Some(_) if raises => At::Raises,
            Some(_) => At::Near,
        };
        if self.since.is_none() && !raises {
            let most = if self.near.is_some() {
                [0.12, 0.08]
            } else {
                [0.25, 0.15]
            };
            wish.moving = Vector2::from_fn(|i, _| missing[i].clamp(-most[i], most[i]));
            wish.turning = (turning * 1.2).clamp(-0.4, 0.4);
            if missing.norm() < 0.04 && turning.abs() < 0.07 {
                self.since = Some(now);
            }
        }
        // Where it stands is not where it was while it walked. If that is too far off, it goes that much further.
        if self.since.is_some_and(|then| now - then > 1.2) {
            self.since = None;
            if still.x.abs() < 0.05 && still.y.abs() < 0.08 && turning.abs() < 0.1 {
                if self.near.is_some() {
                    return (wish, At::There);
                }
                (self.near, self.lead) = (Some(now), Vector2::zeros());
            } else {
                self.lead = (self.lead + still).map(|x| x.clamp(-0.15, 0.15));
                if still.y.abs() > 0.1 || turning.abs() > 0.15 {
                    self.near = None;
                }
            }
        }
        (wish, at)
    }
}

/// The same angle between −π and π.
pub fn around(angle: f32) -> f32 {
    angle.sin().atan2(angle.cos())
}
