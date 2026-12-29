//! Keeps the parts of a robot apart, so that an arm does not hit a leg.

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::Vector3,
    real::{Real, real},
};

use crate::{Bound, Floating, State, Whole};

/// The shape of a part of a robot: everything that is close to a line. (A capsule, or a ball if both ends are the same.)
///
/// Take it as large as the part, or a bit larger. A wide part can have several.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limb<S> {
    /// The link that it is on, or `None` for the base.
    pub link: Option<usize>,
    /// Where the line begins and ends, in the axes of the link, in m.
    pub ends: [Vector3<S>; 2],
    /// How far from the line it reaches, in m.
    pub radius: S,
}

/// Which parts of a robot could hit each other, and how to keep them apart. (Self-collision avoidance.)
///
/// It turns that into [`Bound`]s, and [`WholeBody::step_within`](crate::WholeBody::step_within) keeps them: the closer two parts are, the slower they may come closer.
///
/// `L` is the number of limbs and `Q` that of pairs.
///
/// # What it does not do
///
/// - **It does not look ahead.** It brakes in time, but it does not plan a way around. An arm can wait in front of a leg.
/// - **It only knows the pairs that you list.** List those that can meet. Two links with a joint between them always touch, so leave them out.
/// - **It cannot do more than the motors.** If somebody bends an arm, or if the balance needs it more, parts may still touch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limbs<S, const L: usize, const Q: usize> {
    shapes: [Limb<S>; L],
    pairs: [[usize; 2]; Q],
    gap: S,
    brake: S,
}

/// Where two parts are closest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Near<S> {
    /// Which of the pairs.
    pub pair: usize,
    /// How far apart they are, in m. Below 0 if they are in each other.
    pub gap: S,
    /// How fast that grows, in m/s. Below 0 if they come closer.
    pub speed: S,
    /// Which way the first one is from the second one, in the axes of the room, with a length of 1.
    pub way: Vector3<S>,
    /// Where that is on the line of each limb, in the axes of its link.
    pub at: [Vector3<S>; 2],
}

impl<S: Real, const L: usize, const Q: usize> Limbs<S, L, Q> {
    /// Each pair is two numbers of limbs.
    ///
    /// They stay apart by `gap`, in m. Without any, small errors would let them touch. `brake` is how soon they slow down, in 1/s: from about `speed / brake` before that. With 20, two
    /// parts that come closer at 1 m/s begin 5 cm before.
    ///
    /// # Panics
    ///
    /// If a number is not finite or below 0, if `brake` is 0, or if a pair has a limb that does not exist, or twice the same.
    #[must_use]
    pub fn new(limbs: [Limb<S>; L], pairs: [[usize; 2]; Q], gap: S, brake: S) -> Self {
        let is_fine = |x: S| FloatCore::is_finite(x) && x >= S::zero();
        assert!(
            is_fine(gap) && is_fine(brake) && brake > S::zero(),
            "the gap and the brake must be finite, and the brake above 0"
        );
        assert!(
            limbs.iter().all(|limb| is_fine(limb.radius)
                && limb.ends.iter().flatten().all(|x| FloatCore::is_finite(*x))),
            "a limb must have a finite shape"
        );
        assert!(
            pairs.iter().all(|[a, b]| *a < L && *b < L && a != b),
            "a pair needs two limbs"
        );
        Self {
            shapes: limbs,
            pairs,
            gap,
            brake,
        }
    }

    /// The `P` pairs that matter most, and the most urgent first. `None` where there are not so many.
    ///
    /// That is not always the closest pair. If one comes closer fast, it has to brake earlier than another one that rests close by.
    ///
    /// # Panics
    ///
    /// If a limb is on a link that the robot does not have.
    #[must_use]
    pub fn urgent<const N: usize, const P: usize>(
        &self,
        robot: &Floating<S, N>,
        state: &State<S, N>,
    ) -> [Option<Near<S>>; P] {
        let lines = self.shapes.map(|limb| {
            limb.ends
                .map(|end| robot.moving_point(state, limb.link, &end))
        });
        let mut urgent = [None::<Near<S>>; P];
        // Where the brake has to begin to work, seen from there.
        let left = |near: &Near<S>| near.gap + near.speed * real(2.0) / self.brake;
        for (pair, [a, b]) in self.pairs.iter().enumerate() {
            let [first, second] = [a, b].map(|limb| &lines[*limb]);
            let [along, across] = closest(&first.map(|end| end.0), &second.map(|end| end.0));
            let on = |[from, to]: [Vector3<S>; 2], part: S| from + (to - from) * part;
            let away = on(first.map(|end| end.0), along) - on(second.map(|end| end.0), across);
            // Between its ends, a line moves in proportion.
            let leaves = on(first.map(|end| end.1), along) - on(second.map(|end| end.1), across);
            let far = away.norm();
            // If the lines cross, any way out will do.
            let way = if far > real(1e-6) {
                away / far
            } else {
                Vector3::z()
            };
            let (first, second) = (&self.shapes[*a], &self.shapes[*b]);
            let mut near = Near {
                pair,
                gap: far - first.radius - second.radius,
                speed: leaves.dot(&way),
                way,
                at: [on(first.ends, along), on(second.ends, across)],
            };
            // It takes the place of the first one that is less urgent, and that one moves on.
            for place in &mut urgent {
                match place {
                    Some(other) if left(other) <= left(&near) => {}
                    Some(other) => core::mem::swap(other, &mut near),
                    None => {
                        *place = Some(near);
                        break;
                    }
                }
            }
        }
        urgent
    }

    /// What keeps the `P` most urgent pairs apart. Take as many as may be close to each other at the same time.
    ///
    /// # Panics
    ///
    /// If a limb is on a link that the robot does not have.
    #[must_use]
    pub fn bounds<const N: usize, const P: usize>(
        &self,
        robot: &Floating<S, N>,
        state: &State<S, N>,
    ) -> [Option<Bound<S, N>>; P] {
        self.urgent::<N, P>(robot, state).map(|near| {
            let near = near?;
            let Near {
                pair,
                gap,
                speed,
                way,
                at,
            } = near;
            let [first, second] = self.pairs[pair].map(|limb| self.shapes[limb].link);
            let still = Whole::zeros();
            let anyway = robot.speeding_point(state, &still, first, &at[0])
                - robot.speeding_point(state, &still, second, &at[1]);
            // As long as a spring and a damper that end at the gap would let it. (An exponential control barrier function.)
            // If they also move across, that usually takes them apart a bit more, so that is not in here.
            let least = -speed * self.brake * real(2.0)
                - (gap - self.gap) * self.brake * self.brake
                - anyway.dot(&way);
            Some(Bound {
                along: self.opens(robot, state, &near),
                least,
            })
        })
    }

    /// The same for a [`Posture`](crate::Posture): how far the robot has to move at least so that the `P` closest pairs are apart.
    ///
    /// # Panics
    ///
    /// If a limb is on a link that the robot does not have.
    #[must_use]
    pub fn gaps<const N: usize, const P: usize>(
        &self,
        robot: &Floating<S, N>,
        state: &State<S, N>,
    ) -> [Option<Bound<S, N>>; P] {
        // If nothing moves, the closest ones are the most urgent.
        let still = State {
            speeds: Whole::zeros(),
            ..*state
        };
        self.urgent::<N, P>(robot, &still).map(|near| {
            near.map(|near| Bound {
                along: self.opens(robot, &still, &near),
                least: self.gap - near.gap,
            })
        })
    }

    /// How each motion changes the gap between two parts.
    fn opens<const N: usize>(
        &self,
        robot: &Floating<S, N>,
        state: &State<S, N>,
        near: &Near<S>,
    ) -> Whole<S, N> {
        let [first, second] = self.pairs[near.pair].map(|limb| self.shapes[limb].link);
        // If one is pulled away and the other one the opposite way, that says it.
        let pulled = robot.push(state, first, &near.at[0], &near.way)
            + robot.push(state, second, &near.at[1], &-near.way);
        Whole {
            // Both parts move with the base, so that never changes the gap.
            moving: Vector3::zeros(),
            turning: Vector3::zeros(),
            ..pulled
        }
    }
}

/// Where two lines are closest: which part of the way from the first to the second end, for each of them.
fn closest<S: Real>(first: &[Vector3<S>; 2], second: &[Vector3<S>; 2]) -> [S; 2] {
    let (a, b) = (first[1] - first[0], second[1] - second[0]);
    let between = first[0] - second[0];
    let (aa, bb, ab) = (a.norm_squared(), b.norm_squared(), a.dot(&b));
    let (a_away, b_away) = (a.dot(&between), b.dot(&between));
    let limited = |x: S| FloatCore::max(FloatCore::min(x, S::one()), S::zero());
    // `min_positive` only matters for a ball. There, any part is right.
    let over = |x: S, size: S| x / FloatCore::max(size, S::min_positive_value());
    // First as if they had no ends. If they are parallel, all places are as good.
    let cross = aa * bb - ab * ab;
    let free = if cross > aa * bb * real(1e-6) {
        limited((ab * b_away - bb * a_away) / cross)
    } else {
        real(0.5)
    };
    // Then the best place on each for that on the other one. It does not get better after that.
    let on_second = limited(over(ab * free + b_away, bb));
    let on_first = limited(over(ab * on_second - a_away, aa));
    [on_first, on_second]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_other_places_are_closer() {
        let at = |x: f64, y: f64, z: f64| Vector3::new(x, y, z);
        let line = [at(0.0, 0.0, 0.0), at(1.0, 0.0, 0.0)];
        let others = [
            // Across it, next to its ends, and skew.
            [at(0.3, -1.0, 0.5), at(0.3, 1.0, 0.5)],
            [at(1.5, -1.0, 0.5), at(1.5, 1.0, 0.5)],
            [at(-0.2, 0.3, 0.1), at(-1.0, 2.0, 0.4)],
            [at(0.2, 0.3, -0.1), at(1.7, 0.2, 0.9)],
            // In its direction: beside it, only partly, and in a row with it.
            [at(0.2, 0.4, 0.0), at(0.8, 0.4, 0.0)],
            [at(2.5, 0.4, 0.0), at(0.9, 0.4, 0.0)],
            [at(1.5, 0.0, 0.0), at(2.5, 0.0, 0.0)],
            // Through it, a ball, and a ball at the same place.
            [at(0.5, -1.0, 0.0), at(0.5, 1.0, 0.0)],
            [at(0.6, 0.2, 0.0), at(0.6, 0.2, 0.0)],
            [at(1.0, 0.0, 0.0), at(1.0, 0.0, 0.0)],
        ];
        let far = |first: &[Vector3<f64>; 2], second: &[Vector3<f64>; 2], [a, b]: [f64; 2]| {
            (first[0].lerp(&first[1], a) - second[0].lerp(&second[1], b)).norm()
        };
        for other in &others {
            for (first, second) in [(&line, other), (other, &line), (other, other)] {
                let found = far(first, second, closest(first, second));
                let least = (0..=100 * 100)
                    .map(|k| [f64::from(k / 101) / 100.0, f64::from(k % 101) / 100.0])
                    .map(|parts| far(first, second, parts.map(|part| part.min(1.0))))
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    found <= least + 1e-12,
                    "{found} is not {least} for {first:?} and {second:?}"
                );
            }
        }
    }
}
