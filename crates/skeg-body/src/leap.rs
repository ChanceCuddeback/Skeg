//! A jump as a sketch: when the robot is in the air, and how its center of mass should move and turn.

use skeg::nalgebra::{Vector2, Vector3};

/// A move that happens once: it goes down, pushes off with all feet, flies, lands on all of them, and comes to rest.
///
/// That is only a sketch. The planner in [`Stride`](crate::stride::Stride) knows what pushes a robot, and changes it as it needs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leap {
    /// How long it only leans over before it goes down, in s. While it goes down, its feet are light and cannot push it far.
    pub leans: f64,
    /// How long it goes down and pushes off, in s.
    pub gathers: f64,
    /// How long it flies, in s.
    pub flies: f64,
    /// How long it comes to rest, in s.
    pub settles: f64,
    /// Where it lands, ahead and to the left, in m.
    pub over: Vector2<f64>,
    /// How far from there it may land instead if the ground is no good there, in m.
    pub within: f64,
    /// How much it turns, about the axis along this vector, in rad. The axes are its own when it begins: a somersault ahead is 2π about y, and half a turn to the left is π about z.
    pub turns: Vector3<f64>,
    /// How much lower its center of mass is than usual when it leaves the ground and when it lands, in m. So its legs are not straight then. The straighter a leg is, the faster its knee has to turn to push on.
    pub low: [f64; 2],
    /// By which part its legs get shorter in the air, from 0 to 1.
    pub tucks: f64,
    /// For how long it gets faster in that direction and turns before it leaves the ground, and for how long it goes on after it lands, in s. When it lands, the ground stops it at once, so the second one should be short.
    pub eases: [f64; 2],
    /// How much it counts that it turns as planned, until it lands and then, compared to how it moves. In the air, nothing can change how it turns. But whoever lands has to stop the fall above all, and may lean over for that.
    pub calm: [f64; 2],
}

/// Where it should be at some time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Path {
    /// How much higher than usual its center of mass is, above the ground where it began, how fast it rises, and how that changes.
    pub above: f64,
    pub rising: f64,
    pub speeding: f64,
    /// Which part of the way and of the turn is over, and how much more per second.
    pub part: f64,
    pub pace: f64,
}

/// When it was where after it landed, and how fast it rose then.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Touch {
    pub time: f64,
    pub above: f64,
    pub rising: f64,
}

impl Leap {
    /// All of it, in s.
    pub(crate) fn seconds(&self) -> f64 {
        self.leans + self.gathers + self.flies + self.settles
    }

    /// When it leaves the ground, and when it is back, in s.
    pub(crate) fn air(&self) -> [f64; 2] {
        let off = self.leans + self.gathers;
        [off, off + self.flies]
    }

    /// `up` is how much higher the ground is where it lands.
    pub(crate) fn path(&self, time: f64, up: f64, gravity: f64) -> Path {
        let (gathers, flies) = (self.gathers, self.flies);
        let [dips, low] = self.low;
        let rises = up - low + dips;
        // How fast it has to leave to come down there.
        let leaves = rises / flies + gravity * flies / 2.0;
        let [off, on] = self.air();
        let (above, rising, speeding) = if time < self.leans {
            (0.0, 0.0, 0.0)
        } else if time < off {
            // Cubic curves that start or end at rest.
            let x = (time - self.leans) / gathers;
            (
                leaves * gathers * (x * x * x - x * x) - dips * x * x * (3.0 - 2.0 * x),
                leaves * (3.0 * x * x - 2.0 * x) - dips * 6.0 * x * (1.0 - x) / gathers,
                leaves * (6.0 * x - 2.0) / gathers
                    - dips * 6.0 * (1.0 - 2.0 * x) / (gathers * gathers),
            )
        } else if time < on {
            let t = time - off;
            (
                leaves * t - gravity * t * t / 2.0 - dips,
                leaves - gravity * t,
                -gravity,
            )
        } else {
            let lands = Touch {
                time: on,
                above: up - low,
                rising: leaves - gravity * flies,
            };
            self.rests(time, up, &lands)
        };
        // It gets as fast as it should while it still pushes, and slows down after it lands.
        let [before, after] = self.eases;
        let pace = 1.0 / (flies + f64::midpoint(before, after));
        let (from, to) = (off - before, on + after);
        let (part, pace) = if time < from {
            (0.0, 0.0)
        } else if time < off {
            let t = time - from;
            (pace * t * t / (2.0 * before), pace * t / before)
        } else if time < on {
            (pace * (before / 2.0 + time - off), pace)
        } else if time < to {
            let t = to - time;
            (1.0 - pace * t * t / (2.0 * after), pace * t / after)
        } else {
            (1.0, 0.0)
        };
        Path {
            above,
            rising,
            speeding,
            part,
            pace,
        }
    }

    /// Comes to rest from where it really is after it landed: how much higher than usual its center of mass is, how fast it rises, and how that changes.
    pub(crate) fn rests(&self, time: f64, up: f64, from: &Touch) -> (f64, f64, f64) {
        self.slows(
            time - from.time,
            from.time,
            up - from.above,
            from.rising,
            up,
        )
    }

    /// The same along any axis, if it has `low` to go to `up` and goes there with that speed, some time `since` it was `then`.
    pub(crate) fn slows(
        &self,
        since: f64,
        then: f64,
        low: f64,
        lands: f64,
        up: f64,
    ) -> (f64, f64, f64) {
        let settles = f64::max(self.seconds() - then, 0.1);
        let x = (since / settles).clamp(0.0, 1.0);
        let y = 1.0 - x;
        (
            up - low * y * y * (1.0 + 2.0 * x) + lands * settles * x * y * y,
            low * 6.0 * x * y / settles + lands * y * (1.0 - 3.0 * x),
            low * 6.0 * (1.0 - 2.0 * x) / (settles * settles) + lands * (6.0 * x - 4.0) / settles,
        )
    }

    /// How long its legs are, as a part of how long they are if it stands, for some part of the flight.
    pub(crate) fn legs(&self, part: f64, height: f64) -> f64 {
        let x = part.clamp(0.0, 1.0);
        let bump = 16.0 * (x * (1.0 - x)) * (x * (1.0 - x));
        let [dips, low] = self.low;
        1.0 - self.tucks * bump - (dips + (low - dips) * (x * x * (3.0 - 2.0 * x))) / height
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEAP: Leap = Leap {
        leans: 0.0,
        gathers: 0.5,
        flies: 0.4,
        settles: 0.6,
        over: Vector2::new(0.4, 0.0),
        within: 0.1,
        turns: Vector3::new(0.0, 0.0, 1.0),
        low: [0.03, 0.05],
        tucks: 0.3,
        eases: [0.15, 0.1],
        calm: [1.0, 1.0],
    };

    #[test]
    fn the_path_is_smooth_and_flies_like_a_stone() {
        let at = |time: f64| LEAP.path(time, 0.3, 9.81);
        let h = 1e-5;
        for k in 1..150 {
            let time = f64::from(k) * 0.01 + 0.0033;
            let [before, now, after] = [at(time - h), at(time), at(time + h)];
            assert!(((after.above - before.above) / (2.0 * h) - now.rising).abs() < 1e-3);
            assert!(((after.rising - before.rising) / (2.0 * h) - now.speeding).abs() < 1e-3);
            assert!(((after.part - before.part) / (2.0 * h) - now.pace).abs() < 1e-3);
            let flies = (0.5..0.9).contains(&time);
            assert!(!flies || (now.speeding + 9.81).abs() < 1e-9);
        }
        for border in [0.0, 0.35, 0.5, 0.9, 1.0, 1.5] {
            let (before, after) = (at(border - 1e-9), at(border + 1e-9));
            assert!((before.above - after.above).abs() < 1e-6, "{border}");
            assert!((before.rising - after.rising).abs() < 1e-6, "{border}");
            assert!((before.part - after.part).abs() < 1e-6, "{border}");
        }
        let (lands, rests) = (at(0.9), at(1.5));
        assert!((lands.above - 0.25).abs() < 1e-9);
        assert!((rests.above - 0.3).abs() < 1e-9 && rests.rising.abs() < 1e-9);
        assert!((rests.part - 1.0).abs() < 1e-9);
    }

    #[test]
    fn it_comes_to_rest_from_where_it_is() {
        let touch = Touch {
            time: 0.95,
            above: 0.12,
            rising: -1.4,
        };
        let at = |time: f64| LEAP.rests(time, 0.3, &touch);
        let (above, rising, _) = at(0.95);
        assert!((above - 0.12).abs() < 1e-9 && (rising + 1.4).abs() < 1e-9);
        let (above, rising, _) = at(1.5);
        assert!((above - 0.3).abs() < 1e-9 && rising.abs() < 1e-9);
        let h = 1e-5;
        for time in [1.0, 1.2, 1.4] {
            let [before, now, after] = [at(time - h), at(time), at(time + h)];
            assert!(((after.0 - before.0) / (2.0 * h) - now.1).abs() < 1e-3);
            assert!(((after.1 - before.1) / (2.0 * h) - now.2).abs() < 1e-3);
        }
    }

    #[test]
    fn it_leans_before_it_goes_down() {
        let leap = Leap { leans: 0.2, ..LEAP };
        let (first, later) = (leap.path(0.1, 0.3, 9.81), LEAP.path(0.3, 0.3, 9.81));
        assert!(first.above.abs() + first.rising.abs() + first.speeding.abs() < 1e-12);
        assert!((leap.path(0.5, 0.3, 9.81).above - later.above).abs() < 1e-12);
    }
}
