//! Where the next few feet should land, all at once.

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{ComplexField, Rotation2, SMatrix, SVector, Vector2, Vector3},
    optimize::squares::Squares,
    real::{Real, real},
};

/// How many steps it looks ahead.
///
/// What is wrong at the end of a step is about 3 times as wrong one step later, so what happens after three steps hardly matters for the next one.
pub const STEPS: usize = 3;
const UNKNOWNS: usize = 2 * STEPS;
const DEMANDS: usize = 2 * STEPS + 2;
/// Pairs of feet that could be in each other's way in one step. If there are more, those that are closest count.
pub const PAIRS: usize = 4;
/// Limits for one step: how far legs reach along two axes and between them, and those pairs.
const EACH: usize = 4 + PAIRS;
const LIMITS: usize = STEPS * EACH;

/// How much worse it is to be off by 1 m at the end, where it would fall over, than to step 1 m from where it usually does. Twice as much counts four times.
const LAST: f64 = 10.0;
/// Legs do not get longer, and cannot go through each other, whatever happens. That is worth more than being off by several m at the end.
const SOLID: f64 = 10.0 * LAST * LAST;

/// How something falls over that a point carries, at a constant height above the ground. (The linear inverted pendulum.)
///
/// It may also move along a slope. If its height above the slope stays the same, all of this is still true for how it moves as seen from above.
#[derive(Clone, Copy, Debug)]
pub struct Falling<S> {
    /// `√(g / height)`, in 1/s.
    pub rate: S,
}

impl<S: Real> Falling<S> {
    /// How much further away the point of rest is a bit later, if the point that carries it stays.
    pub fn growth(&self, seconds: S) -> S {
        ComplexField::exp(self.rate * seconds)
    }

    /// Where the point that carries it would have to be so that it comes to rest above it, all from where the point is now.
    pub fn rest(&self, away: &Vector3<S>, speed: &Vector3<S>) -> Vector3<S> {
        away + speed / self.rate
    }

    /// How far to step short of the point of rest to move at this speed on average, with steps that take so long.
    ///
    /// One step later, this distance has grown by the factor [`growth`](Self::growth). To repeat, the next step has to take away as much as it has grown, and that is
    /// how far it goes in a step.
    pub fn short(&self, speed: &Vector3<S>, seconds: S) -> Vector3<S> {
        speed * (seconds / (self.growth(seconds) - S::one()))
    }
}

/// Two feet that must not come too close: one of the group that steps, and one of another group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair<S> {
    pub other: usize,
    /// From the other foot to this one, as seen by the robot, with a length of 1.
    pub side: Vector2<S>,
    /// How far the middle of this group has to be from that of the other one in that direction, in m. Below 0 if it can be on the other side.
    pub least: S,
}

/// What a plan has to know. All places are seen from above, in the axes of the room, and `F` is the most groups that there can be.
#[derive(Clone, Copy, Debug)]
pub struct Situation<'a, S: Real, const F: usize> {
    /// Where the center of mass is, and where it would come to rest.
    pub center: Vector2<S>,
    pub rest: Vector2<S>,
    pub fall: Falling<S>,
    /// Which group lands next, in how many seconds, and how long each step after that takes.
    pub group: usize,
    pub left: S,
    pub seconds: S,
    /// How many groups there are, and how many feet are in each one.
    pub count: usize,
    pub sizes: &'a [S; F],
    /// Where the middle of each group is.
    pub places: &'a [Vector2<S>; F],
    /// Where it usually is, from the center of mass, as seen by the robot.
    pub homes: &'a [Vector2<S>; F],
    /// How the robot is turned when the first ones land, in rad, and how fast that changes.
    pub heading: S,
    pub turning: S,
    /// How fast it should go, as seen by the robot.
    pub moving: Vector2<S>,
    /// How far legs reach ahead and to the side.
    pub reach: [S; 2],
    pub pairs: &'a [[Option<Pair<S>>; PAIRS]; F],
}

/// What to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Planned<S> {
    /// Where the middle of each of the next groups should land.
    pub places: [Vector2<S>; STEPS],
    /// How far it is from where it should be after that, in m, so that it could go on forever.
    pub off: S,
    /// How far all of it is from what it usually does, in m.
    pub effort: S,
}

/// Some fixed place and a part of each step: a number in proportion to the unknowns, for both axes.
#[derive(Clone, Copy)]
struct Sum<S: Real> {
    fixed: Vector2<S>,
    parts: SVector<S, STEPS>,
}

impl<S: Real> Sum<S> {
    fn at(fixed: Vector2<S>) -> Self {
        Self {
            fixed,
            parts: SVector::zeros(),
        }
    }

    /// Where this step lands.
    fn step(i: usize) -> Self {
        Self {
            fixed: Vector2::zeros(),
            parts: SVector::ith(i, S::one()),
        }
    }

    /// This, and so many times the other one.
    fn and(self, times: S, other: &Self) -> Self {
        Self {
            fixed: self.fixed + other.fixed * times,
            parts: self.parts + other.parts * times,
        }
    }

    fn times(self, times: S) -> Self {
        Self {
            fixed: self.fixed * times,
            parts: self.parts * times,
        }
    }

    /// How far it is along some direction: what each unknown does to that, and what is there anyway.
    fn along(&self, way: &Vector2<S>) -> (SVector<S, UNKNOWNS>, S) {
        let each = SVector::from_fn(|i, _| self.parts[i / 2] * way[i % 2]);
        (each, self.fixed.dot(way))
    }

    fn value(&self, x: &SVector<S, UNKNOWNS>) -> Vector2<S> {
        (0..STEPS).fold(self.fixed, |sum, i| {
            sum + Vector2::new(x[2 * i], x[2 * i + 1]) * self.parts[i]
        })
    }
}

impl<S: Real, const F: usize> Situation<'_, S, F> {
    /// The middle of the feet that carry it while this group is in the air.
    fn carrier(&self, places: &[Sum<S>; F], group: usize) -> Sum<S> {
        let (mut sum, mut count) = (Sum::at(Vector2::zeros()), S::zero());
        for other in (0..self.count).filter(|other| *other != group) {
            sum = sum.and(self.sizes[other], &places[other]);
            count += self.sizes[other];
        }
        sum.times(S::one() / count)
    }

    /// How the center of mass and the point of rest move on in one step.
    fn later(&self, [center, rest]: [Sum<S>; 2], carrier: &Sum<S>, growth: S) -> [Sum<S>; 2] {
        // One part of the way to the feet grows, and the other one shrinks.
        let away = rest.and(-S::one(), carrier);
        let calms = center.times(real(2.0)).and(-S::one(), &rest);
        let calms = calms.and(-S::one(), carrier);
        let half = real::<S>(0.5);
        [
            carrier.and(half * growth, &away).and(half / growth, &calms),
            carrier.and(growth, &away),
        ]
    }

    /// The best steps. `None` if a number makes no sense.
    pub fn solve(&self) -> Option<Planned<S>> {
        // How it is turned while each of the next feet stand.
        let more = Rotation2::new(self.turning * self.seconds);
        let mut turned = Rotation2::new(self.heading);
        let next = |group: usize| (group + 1) % self.count;
        let one = S::one();
        let mut problem = Squares {
            effect: SMatrix::<S, DEMANDS, UNKNOWNS>::zeros(),
            demand: SVector::zeros(),
            // Only so that there is always an answer. The usual steps say what each one should be.
            pull: SVector::repeat(real(1e-3)),
            preferred: SVector::zeros(),
            limited: SMatrix::<S, UNKNOWNS, LIMITS>::zeros(),
            low: SVector::repeat(-<S as FloatCore>::infinity()),
            high: SVector::repeat(<S as FloatCore>::infinity()),
            prices: SVector::repeat(real(SOLID)),
        };
        let mut places = self.places.map(Sum::at);
        let mut group = self.group;
        let mut carrier = self.carrier(&places, group);
        let mut body = self.later(
            [Sum::at(self.center), Sum::at(self.rest)],
            &carrier,
            self.fall.growth(self.left),
        );
        let growth = self.fall.growth(self.seconds);
        let mut wanted = [(Sum::at(Vector2::zeros()), one); STEPS + 1];
        for i in 0..STEPS {
            if i > 0 {
                turned = more * turned;
            }
            let lands = Sum::step(i);
            // As far from the others as usual, and a bit further ahead for each step since they landed.
            let (mut home, mut since, mut count) = (Vector2::zeros(), S::zero(), S::zero());
            for other in (0..self.count).filter(|other| *other != group) {
                let steps = (group + self.count - other) % self.count;
                home += self.homes[other] * self.sizes[other];
                since += real::<S>(steps as f64) * self.sizes[other];
                count += self.sizes[other];
            }
            let usual = turned
                * (self.homes[group] - home / count + self.moving * (self.seconds * since / count));
            wanted[i] = (lands.and(-one, &carrier).and(-one, &Sum::at(usual)), one);

            let mut limits = Limits {
                problem: &mut problem,
                next: i * EACH,
            };
            // Legs reach to an ellipse around where the feet usually are.
            let far = lands
                .and(-one, &body[0])
                .and(-one, &Sum::at(turned * self.homes[group]));
            let [ahead, aside] = self.reach;
            let diagonal = real::<S>(core::f64::consts::FRAC_1_SQRT_2);
            for (x, y) in [
                (one, S::zero()),
                (S::zero(), one),
                (diagonal, diagonal),
                (diagonal, -diagonal),
            ] {
                let way = turned * Vector2::new(x / ahead, y / aside);
                limits.keep(&far, &way, [-one, one]);
            }
            for pair in &self.pairs[group] {
                if let Some(pair) = pair {
                    let gap = lands.and(-one, &places[pair.other]);
                    let ways = [pair.least, <S as FloatCore>::infinity()];
                    limits.keep(&gap, &(turned * pair.side), ways);
                } else {
                    limits.next += 1;
                }
            }

            places[group] = lands;
            group = next(group);
            carrier = self.carrier(&places, group);
            if i + 1 < STEPS {
                body = self.later(body, &carrier, growth);
            }
        }

        // From then on, each group goes on in the same way forever. The point of rest has to be where it stays close to all of these steps: their middle, where each next one counts less by
        // the factor by which it grows.
        let goes = turned * self.moving * (self.seconds * real::<S>(self.count as f64));
        let mut ends = Sum::at(Vector2::zeros());
        let mut share = one;
        for _ in 0..self.count {
            ends = ends.and((one - one / growth) * share, &carrier);
            places[group] = places[group].and(one, &Sum::at(goes));
            group = next(group);
            carrier = self.carrier(&places, group);
            share /= growth;
        }
        let ends = ends
            .times(one / (one - share))
            .and(share / (one - share), &Sum::at(goes));
        let off = body[1].and(-one, &ends);
        wanted[STEPS] = (off, real(LAST));

        for (i, (sum, weight)) in wanted.iter().enumerate() {
            for (j, way) in [Vector2::x(), Vector2::y()].iter().enumerate() {
                let (each, anyway) = sum.along(way);
                problem
                    .effect
                    .set_row(2 * i + j, &(each * *weight).transpose());
                problem.demand[2 * i + j] = -anyway * *weight;
            }
        }
        let x = problem.solve_in_place()?.x;
        let effort = wanted
            .iter()
            .map(|(sum, weight)| (sum.value(&x) * *weight).norm_squared())
            .fold(S::zero(), |sum, x| sum + x);
        Some(Planned {
            places: core::array::from_fn(|i| Vector2::new(x[2 * i], x[2 * i + 1])),
            off: off.value(&x).norm(),
            effort: ComplexField::sqrt(effort),
        })
    }
}

/// Writes one limit after the other.
struct Limits<'a, S: Real> {
    problem: &'a mut Squares<S, UNKNOWNS, DEMANDS, LIMITS>,
    next: usize,
}

impl<S: Real> Limits<'_, S> {
    /// The sum has to stay between these along some way.
    fn keep(&mut self, sum: &Sum<S>, way: &Vector2<S>, [low, high]: [S; 2]) {
        let (each, anyway) = sum.along(way);
        self.problem.limited.set_column(self.next, &each);
        self.problem.low[self.next] = low - anyway;
        self.problem.high[self.next] = high - anyway;
        self.next += 1;
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use core::array::from_fn;
    use std::{collections::HashMap, vec::Vec};

    use super::*;

    const CASES: usize = 60;

    /// The largest error of where to step, of what is off at the end and of the effort, compared to `py/steps_reference.py`: `SciPy` and Clarabel.
    fn largest_error<S: Real>() -> f64 {
        let text = include_str!("../tests/reference/steps.txt");
        let lines = text.lines().filter(|line| !line.starts_with('#'));
        let answers: HashMap<&str, Vec<f64>> = lines
            .map(|line| {
                let (name, values) = line.split_once(" = ").unwrap();
                let values = values.split(' ').map(|x| x.parse().unwrap());
                (name, values.collect())
            })
            .collect();
        let mut worst = 0.0_f64;
        for case in 0..CASES {
            let of = |name: &str, i: usize| {
                let values = &answers[name];
                values[case * (values.len() / CASES) + i]
            };
            let one = |name: &str| real::<S>(of(name, 0));
            let two =
                |name: &str, i: usize| Vector2::from_fn(|j, _| real::<S>(of(name, 2 * i + j)));
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "they count something"
            )]
            let whole = |x: f64| x as usize;
            let rate = one("rate");
            let pairs: [[Option<Pair<S>>; PAIRS]; 4] = from_fn(|group| {
                from_fn(|pair| {
                    let its = |i| of("pairs", 4 * (PAIRS * group + pair) + i);
                    let angle = its(2);
                    (its(0) > 0.0).then(|| Pair {
                        other: whole(its(1)),
                        side: Vector2::new(real(angle.cos()), real(angle.sin())),
                        least: real(its(3)),
                    })
                })
            });
            // Digits should not go to where the room begins, so that is where the robot is.
            let origin = two("center", 0);
            let planned = Situation::<S, 4> {
                center: Vector2::zeros(),
                rest: two("rest", 0) - origin,
                fall: Falling { rate },
                group: whole(of("group", 0)),
                left: one("left"),
                seconds: one("seconds"),
                count: whole(of("count", 0)),
                sizes: &from_fn(|i| real(of("sizes", i))),
                places: &from_fn(|i| two("places", i) - origin),
                homes: &from_fn(|i| two("homes", i)),
                heading: one("heading"),
                turning: one("turning"),
                moving: two("moving", 0),
                reach: from_fn(|i| real(of("reach", i))),
                pairs: &pairs,
            }
            .solve()
            .unwrap();
            let mut check = |x: S, expected: S| {
                let off = nalgebra_f64(x - expected).abs();
                worst = if off.is_nan() {
                    f64::NAN
                } else {
                    worst.max(off)
                };
            };
            for (i, place) in planned.places.iter().enumerate() {
                let expected = two("steps", i) - origin;
                check(place.x, expected.x);
                check(place.y, expected.y);
            }
            check(planned.off, one("off"));
            check(planned.effort, one("effort"));
        }
        worst
    }

    fn nalgebra_f64<S: Real>(x: S) -> f64 {
        x.to_f64().unwrap()
    }

    /// A humanoid that walks ahead on level ground, with its feet 24 cm apart, and what it would do if it only thought about one step. `off` is how far it is from where it should be.
    fn one_and_three_steps(moving: Vector2<f64>, off: Vector2<f64>) -> [Vector2<f64>; 2] {
        let (fall, seconds, left) = (Falling { rate: 3.8 }, 0.3, 0.2);
        let homes = [Vector2::new(0.0, 0.12), Vector2::new(0.0, -0.12)];
        let growth = fall.growth(seconds);
        let short = |moving: Vector2<f64>| fall.short(&moving.push(0.0), seconds).xy();
        // The first foot stands, and the second one lands. The point of rest is this far from the feet that stand, when a step begins.
        let sway = |group: usize| (homes[group] - homes[1 - group]) / (growth + 1.0);
        let stands = Vector2::new(0.3, 0.12);
        let start = stands + short(moving) + sway(1);
        let rest = stands + (start - stands) * fall.growth(seconds - left) + off;
        let planned = Situation {
            center: rest - Vector2::new(0.05, 0.02),
            rest,
            fall,
            group: 1,
            left,
            seconds,
            count: 2,
            sizes: &[4.0, 4.0],
            places: &[stands, Vector2::new(0.2, -0.1)],
            homes: &homes,
            heading: 0.0,
            turning: 0.0,
            moving,
            reach: [1.0; 2],
            pairs: &[[None; PAIRS]; 2],
        }
        .solve()
        .unwrap();
        assert!(planned.off < 0.01 * (off.norm() + 1e-3), "{planned:?}");
        // The capture point, a bit short of it to go on, and a bit to the outside to sway.
        let lands = stands + (rest - stands) * fall.growth(left);
        [lands - short(moving) - sway(0), planned.places[0]]
    }

    #[test]
    fn without_trouble_it_does_what_one_step_would_do() {
        let moving = Vector2::new(0.4, 0.05);
        let [one, three] = one_and_three_steps(moving, Vector2::zeros());
        assert!((one - three).norm() < 1e-5, "{one} {three}");
        // After a shove, the next steps help a bit. But if they wait, there is more to do, so the first one does most of it.
        let off = Vector2::new(0.05, -0.03);
        let [far, less] = one_and_three_steps(moving, off).map(|place| place - one);
        let part = less.dot(&far) / far.norm_squared();
        std::println!("{part:.3} of what one step alone would do");
        assert!(part > 0.85 && part < 0.95 && (less - far * part).norm() < 1e-6);
    }

    /// Along a slope, the push has to go through the center of mass, and keep it at the same height above the slope. That is all that `Falling` knows.
    #[test]
    fn it_falls_along_a_slope_as_on_level_ground() {
        let (slope, height, gravity) = (Vector3::new(0.3, -0.1, 0.0), 0.65, 9.81);
        let fall = Falling {
            rate: (gravity / height).sqrt(),
        };
        let speeding = |place: &Vector3<f64>| {
            // From the foot at the origin. So far up that the acceleration is along the slope.
            let up = gravity / (place.z - slope.dot(place));
            place * up - Vector3::z() * gravity
        };
        let (mut place, mut speed) = (
            Vector3::new(0.05, -0.02, height + slope.x * 0.05 + slope.y * -0.02),
            Vector3::new(0.3, 0.2, 0.3 * slope.x + 0.2 * slope.y),
        );
        let rest = fall.rest(&place, &speed).xy();
        let dt = 1e-4;
        for _ in 0..3000 {
            speed += speeding(&place) * (dt / 2.0);
            place += speed * dt;
            speed += speeding(&place) * (dt / 2.0);
        }
        assert!((place.z - slope.dot(&place) - height).abs() < 1e-6);
        let after = fall.rest(&place, &speed).xy();
        assert!((after - rest * fall.growth(0.3)).norm() < 1e-6);
    }

    #[test]
    fn it_steps_where_clarabel_says() {
        let (long, short) = (largest_error::<f64>(), largest_error::<f32>());
        std::println!("off by {long:e}, and by {short:e} in f32");
        assert!(long < 1e-5 && short < 1e-2);
    }
}
