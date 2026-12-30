//! A humanoid that goes on and on, and jumps onto what is in its way or down from it. It knows nothing about the course: all of that comes from its own eyes.

use skeg::nalgebra::{Vector2, Vector3};
use skeg_body::{Brink, Pose, Terrain, Wish, stride::Want};

/// How far ahead it looks for an edge, in m, and how often, in s.
const FAR: f64 = 1.0;
const EACH: f64 = 0.1;
/// How fast it goes, and how fast close to an edge, in m/s.
const FAST: f64 = 0.4;
const SLOW: f64 = 0.2;
/// It slows down so far from the end of the good ground, and jumps from there, in m.
const NEAR: f64 = 0.7;
const THERE: f64 = 0.2;
/// What is lower than that is no edge, and what is higher than that is too high for it, in m.
const LOW: f64 = 0.05;
const HIGH: f64 = 0.33;
/// If it cannot begin to jump for so long, it thinks again, in s.
const PATIENCE: f64 = 3.0;
/// Its moves for that, by their number in [`MOVES`](crate::g1::MOVES).
const UP: usize = 4;
const DOWN: usize = 7;

/// Decides whether to go on or to jump.
#[derive(Clone, Copy, Debug, Default)]
pub struct Explorer {
    /// The jump that it wants, since when, and whether it began.
    leap: Option<(usize, f64, bool)>,
    speed: f64,
    looked: Option<f64>,
}

impl Explorer {
    /// What it wants now. `leaps` says whether it is in the middle of a jump.
    pub fn wants(
        &mut self,
        now: f64,
        pose: &Pose<f64>,
        ground: &impl Terrain<f64>,
        leaps: bool,
    ) -> Want {
        self.leap = self
            .leap
            .and_then(|(what, since, began)| match (began, leaps) {
                (true, false) => None,
                (false, false) if now - since > PATIENCE => None,
                _ => Some((what, since, began || leaps)),
            });
        if self.leap.is_none() && self.looked.is_none_or(|then| now - then >= EACH) {
            self.looked = Some(now);
            self.look(now, pose, ground);
        }
        let (what, ahead) = self.leap.map_or((0, self.speed), |(what, ..)| (what, 0.0));
        Want {
            what,
            wish: Wish {
                moving: Vector2::new(ahead, 0.0),
                turning: 0.0,
            },
        }
    }

    fn look(&mut self, now: f64, pose: &Pose<f64>, ground: &impl Terrain<f64>) {
        let ahead = (pose.turn * Vector3::x()).xy();
        let way = ahead / ahead.norm().max(1e-6);
        let brink = Brink::ahead(ground, &pose.place.xy(), &way, FAR);
        self.speed = match brink {
            None => FAST,
            Some(Brink { ends, next: None }) if ends > THERE => SLOW,
            Some(Brink {
                next: Some([_, rises]),
                ..
            }) if rises.abs() < LOW => FAST,
            Some(Brink { ends, .. }) if ends > NEAR => FAST,
            Some(Brink { ends, .. }) if ends > THERE => SLOW,
            Some(Brink {
                next: Some([_, rises]),
                ..
            }) if rises.abs() < HIGH => {
                let what = if rises > 0.0 { UP } else { DOWN };
                self.leap = Some((what, now, false));
                0.0
            }
            // It cannot get there, or it does not know.
            Some(_) => 0.0,
        };
    }
}
