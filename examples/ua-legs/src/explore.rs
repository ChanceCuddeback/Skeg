//! A humanoid that goes on and on, and jumps onto what is in its way or down from it. It knows nothing about the course: all of that comes from its own eyes.

use skeg::nalgebra::{Vector2, Vector3};
use skeg_body::{Brink, Pose, Terrain, Wish, stride::Want};

/// How far ahead it looks for an edge, in m, and how often, in s.
const FAR: f64 = 1.0;
const BEHIND: f64 = 0.3;
/// It is past an edge if the good ground behind that begins no further ahead than this, in m.
const PASSED: f64 = 0.08;
const EACH: f64 = 0.1;
/// How fast it goes, and how fast close to an edge, in m/s.
const FAST: f64 = 0.4;
const SLOW: f64 = 0.2;
/// It slows down so far from the end of the good ground, in m.
const NEAR: f64 = 0.7;
/// It may be off by that, and by more if it stands already.
const OFF: [f64; 2] = [0.02, 0.045];
/// How fast it goes for each m that it is off, in 1/s, and at most back, in m/s.
const QUICK: f64 = 1.0;
const BACK: f64 = 0.12;
/// What is lower than that is no edge, in m.
const LOW: f64 = 0.05;
/// It stands still for so long before and after a jump, in s.
const CALM: f64 = 0.8;
/// If it cannot begin to jump for so long, it thinks again, in s.
const PATIENCE: f64 = 3.0;
/// Its moves for that, by their number in [`MOVES`](crate::g1::MOVES).
const UP: usize = 4;
const DOWN: usize = 7;

/// The next edge from there on. A map is never perfect: if the ground goes on at the same height after a bad place, that was no edge, and it looks further.
fn edge(ground: &impl Terrain<f64>, from: &Vector2<f64>, way: &Vector2<f64>) -> Option<Brink<f64>> {
    let mut past = 0.0;
    loop {
        let brink = Brink::ahead(ground, &(from + way * past), way, FAR + BEHIND - past)?;
        match brink.next {
            Some([next, rises]) if rises.abs() < LOW || past + next < BEHIND + PASSED => {
                past += next;
            }
            _ => {
                return Some(Brink {
                    ends: past + brink.ends,
                    ..brink
                });
            }
        }
    }
}

/// What a robot has to know about itself to jump over things.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// It jumps up and down from there: so far is it from its middle to the end of the good ground, in m. If it is closer to a box, its knees hit it when it goes down. From further away, its heels land on the edge.
    pub there: [f64; 2],
    /// How high it can jump up, and how deep down, in m.
    pub high: [f64; 2],
}

/// Decides whether to go on or to jump.
#[derive(Clone, Copy, Debug)]
pub struct Explorer {
    limits: Limits,
    /// The jump that it wants, since when, and whether it began.
    leap: Option<(usize, f64, bool)>,
    /// Since when it stands in front of an edge.
    stands: Option<f64>,
    speed: f64,
    looked: Option<f64>,
    /// When it was done with the last jump.
    landed: Option<f64>,
}

impl Explorer {
    /// It just stands there.
    pub const fn new(limits: Limits) -> Self {
        Self {
            limits,
            leap: None,
            stands: None,
            speed: 0.0,
            looked: None,
            landed: None,
        }
    }

    /// What it wants now. `leaps` says whether it is in the middle of a jump.
    pub fn wants(
        &mut self,
        now: f64,
        pose: &Pose<f64>,
        ground: &impl Terrain<f64>,
        leaps: bool,
    ) -> Want {
        if self.leap.is_some_and(|(.., began)| began && !leaps) {
            (self.landed, self.speed) = (Some(now), 0.0);
        }
        self.leap = self
            .leap
            .and_then(|(what, since, began)| match (began, leaps) {
                (true, false) => None,
                (false, false) if now - since > PATIENCE => None,
                _ => Some((what, since, began || leaps)),
            });
        // After a jump, it finds its balance first.
        let rests = self.landed.is_some_and(|then| now - then < CALM);
        if self.leap.is_none() && !rests && self.looked.is_none_or(|then| now - then >= EACH) {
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
        // If it stands too close, its middle is above the edge already. So it begins to look from behind itself.
        let brink = edge(ground, &(pose.place.xy() - way * BEHIND), &way).map(|brink| Brink {
            ends: brink.ends - BEHIND,
            ..brink
        });
        // Once it stands there, it does not go on because it swayed a bit.
        let off = OFF[usize::from(self.stands.is_some())];
        let down =
            usize::from(matches!(brink, Some(Brink { next: Some([_, rises]), .. }) if rises < 0.0));
        let (there, high) = (self.limits.there[down], self.limits.high[down]);
        let speed = match brink {
            None => FAST,
            Some(Brink { ends, next }) if ends > NEAR && next.is_some() => FAST,
            Some(Brink { ends, .. }) if (ends - there).abs() > off => {
                (QUICK * (ends - there)).clamp(-BACK, SLOW)
            }
            Some(_) => 0.0,
        };
        self.speed = speed;
        if speed != 0.0 {
            self.stands = None;
            return;
        }
        let since = *self.stands.get_or_insert(now);
        // If it does not know what comes, or if that is too high or too deep, it stays where it is.
        if let Some(Brink {
            next: Some([_, rises]),
            ..
        }) = brink
            && rises.abs() < high
            && now - since > CALM
        {
            self.stands = None;
            self.leap = Some((if rises > 0.0 { UP } else { DOWN }, now, false));
        }
    }
}
