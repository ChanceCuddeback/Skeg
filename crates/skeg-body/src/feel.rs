//! What the ground is like, from nothing but the feet that stand on it.

use num_traits::float::FloatCore;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Matrix3, Vector2, Vector3},
    real::{Real, all_finite, real},
};

use crate::{Floating, Foot, Spot, State, Terrain, Whole, small::Factors};

/// What a [`Feel`] has to know in each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trodden<S: Real, const N: usize, const F: usize> {
    /// Where the robot is, and how it moves.
    pub state: State<S, N>,
    /// Which feet touch the ground.
    pub touching: [bool; F],
    /// Which feet should stand, such as those that do in the last [`Aim`](crate::Aim).
    pub planned: [bool; F],
    /// How the ground pushes each foot, in the axes of the room, in N. What it should do is good enough: [`Effort::pushes`](crate::Effort::pushes) of the last step.
    pub pushes: [Vector3<S>; F],
    /// How the robot should have sped up since the last step: [`Effort::accelerations`](crate::Effort::accelerations).
    pub speeding: Whole<S, N>,
}

/// What a [`Feel`] says about all of the ground around. Ask it for a [`Spot`] to know how high and how steep it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Footing<S> {
    /// How much a foot can surely push sideways for each N against the ground. For [`WholeBody::believe`](crate::WholeBody::believe).
    pub friction: S,
    /// How far a foot sinks in after it touches the ground, on average, in m.
    pub sink: S,
    /// By how much that differs from step to step, in m (one sigma).
    pub uneven: S,
}

/// What somebody knows about the ground before a robot walks on it, and about how well the robot feels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Guess<S> {
    /// The friction that it believes in at first, and the most that it ever believes in.
    pub friction: S,
    /// If a foot that stands seems to be faster than this for some time, it slides, in m/s. More than what noise and errors of a [`Sense`](crate::Sense) look like, so 0.1 is good.
    pub slip: S,
    /// How far off the height of a point on a foot is, in m, from errors in the angles of the joints and from small stones.
    pub noise: S,
    /// How steep ground usually is, in m per m (one sigma). As long as it does not feel much, it believes in less than that.
    pub steep: S,
    /// How much the slope changes on 1 m of the way, in m per m (one sigma). On 4 m, it is twice as much.
    pub bends: S,
}

/// Over which time it takes the mean of how high a foot stands, in s. A foot that comes down on a slope needs about that long until it is flat.
const SETTLES: f64 = 0.05;
/// Over which time it takes the mean of how fast a foot slides, in s.
const BLINK: f64 = 0.02;
/// How long it takes it amiss that a foot slid, in s.
const FORGETS: f64 = 0.05;
/// A foot that carries less than this part of the robot says nothing about friction.
const LIGHT: f64 = 0.1;
/// If a foot slides, this part of what it pushed sideways may be fine.
const SAFE: f64 = 0.8;
/// By which part it believes in more after 1 s in which its feet did all that they may, and held.
const BOLDER: f64 = 0.1;
/// After so much time on the ground, a foot does not sink in any more, in s.
const SUNK: f64 = 0.1;
/// How much each step counts for how soft the ground is.
const LEARN: f64 = 0.3;
/// If it is less sure than this about the height of a place, it says that it does not know it, in m.
const UNSURE: f64 = 0.05;

/// The plane of the ground near a place: how high it is there, and how steep along x and y. Not as these numbers, but as how sure they are (their information matrix), and that times them. So
/// it can also say that it knows only some of it: a single point says how high the ground is, but not how steep.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plane<S: Real> {
    /// Heights count from here.
    place: Vector3<S>,
    sure: Matrix3<S>,
    sum: Vector3<S>,
}

impl<S: Real> Plane<S> {
    fn nothing(place: Vector3<S>) -> Self {
        Self {
            place,
            sure: Matrix3::zeros(),
            sum: Vector3::zeros(),
        }
    }

    /// What it says about another place, and less surely the farther that is. The slope changes at random on the way, and the height with it (an integrated random walk). `bends` is as in [`Guess`].
    fn at(&self, place: &Vector3<S>, bends: S) -> Self {
        let way = place - self.place;
        let far = way.xy().norm();
        // From there to here: the height changes with the slope.
        let mut back = Matrix3::identity();
        (back[(0, 1)], back[(0, 2)]) = (-way.x, -way.y);
        let sum = self.sum - self.sure.column(0) * way.z;
        let (sure, sum) = (back.tr_mul(&self.sure) * back, back.tr_mul(&sum));
        // How much changes on the way.
        let more = bends * bends;
        let mut change = Matrix3::from_diagonal_element(more * far);
        change[(0, 0)] = more * far * far * far / real(3.0);
        for (i, part) in [(1, way.x), (2, way.y)] {
            change[(0, i)] = more * far * part / real(2.0);
            change[(i, 0)] = change[(0, i)];
        }
        let less = (Matrix3::identity() + sure * change)
            .try_inverse()
            .unwrap_or_else(Matrix3::zeros);
        Self {
            place: *place,
            sure: less * sure,
            sum: less * sum,
        }
    }
}

/// What it remembers about a foot. All points of a flat foot share the one of the first point.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sole<S: Real> {
    /// The ground below it, or where it stood last. `None` if it never did.
    plane: Option<Plane<S>>,
    /// For how long it has been standing, in s. `None` if it does not.
    since: Option<S>,
    /// How fast it slides, as a mean over a short time.
    slides: Vector3<S>,
    /// How fast it should be if the ground did what it should, and how much faster it is, as a mean over a short time.
    should: Vector3<S>,
    faster: Vector3<S>,
    /// How much it pushes sideways for each N against the ground, as a mean over the same time.
    pushes: S,
    /// How much deeper it is than when it came down, and the deepest that it was, in m.
    deep: [S; 2],
}

/// What a [`Feel`] remembers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeelState<S: Real, const F: usize> {
    soles: [Sole<S>; F],
    footing: Footing<S>,
}

/// Feels with its feet how steep, how slippery and how soft the ground is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feel<S: Real, const N: usize, const F: usize> {
    robot: Floating<S, N>,
    feet: [Foot<S>; F],
    guess: Guess<S>,
    memory: FeelState<S, F>,
}

impl<S: Real, const N: usize, const F: usize> Feel<S, N, F> {
    /// # Panics
    ///
    /// If a number of the guess is not finite and above 0.
    #[must_use]
    pub fn new(robot: Floating<S, N>, feet: [Foot<S>; F], guess: Guess<S>) -> Self {
        let Guess {
            friction,
            slip,
            noise,
            steep,
            bends,
        } = guess;
        assert!(
            [friction, slip, noise, steep, bends]
                .iter()
                .all(|x| FloatCore::is_finite(*x) && *x > S::zero()),
            "a guess must be finite and above 0"
        );
        let zero = S::zero();
        let sole = Sole {
            plane: None,
            since: None,
            slides: Vector3::zeros(),
            should: Vector3::zeros(),
            faster: Vector3::zeros(),
            pushes: zero,
            deep: [zero; 2],
        };
        Self {
            robot,
            feet,
            guess,
            memory: FeelState {
                soles: [sole; F],
                footing: Footing {
                    friction,
                    sink: zero,
                    uneven: zero,
                },
            },
        }
    }

    /// Whether a point is the first one of its foot.
    fn is_first(&self, f: usize) -> bool {
        (0..f).all(|g| self.feet[g].link != self.feet[f].link)
    }
}

impl<S: Real, const F: usize> FeelState<S, F> {
    /// All feet together, each less the farther away it stands.
    fn spot(&self, place: &Vector2<S>, guess: &Guess<S>) -> Option<Spot<S>> {
        let known = || self.soles.iter().filter_map(|sole| sole.plane.as_ref());
        let level = known().next()?.place.z;
        let place = Vector3::new(place.x, place.y, level);
        // It may be steep, but that is not usual.
        let usual = S::one() / (guess.steep * guess.steep);
        let mut sure = Matrix3::from_diagonal(&Vector3::new(S::zero(), usual, usual));
        let mut sum = Vector3::zeros();
        for plane in known() {
            let plane = plane.at(&place, guess.bends);
            sure += plane.sure;
            sum += plane.sum;
        }
        let factors = Factors::of::<S>(&sure);
        let found = factors.solve(&sum);
        let unsure = factors.solve::<S>(&Vector3::x()).x;
        let is_known = unsure < real(UNSURE * UNSURE) && all_finite(&found);
        is_known.then(|| Spot {
            height: level + found.x,
            up: Vector3::new(-found.y, -found.z, S::one()).normalize(),
        })
    }
}

impl<S: Real, const N: usize, const F: usize> Terrain<S> for Feel<S, N, F> {
    fn spot(&self, place: &Vector2<S>) -> Option<Spot<S>> {
        self.memory.spot(place, &self.guess)
    }
}

impl<S: Real, const N: usize, const F: usize> Controller for Feel<S, N, F> {
    type Scalar = S;
    type Input = Trodden<S, N, F>;
    type Output = Footing<S>;
    type State = FeelState<S, F>;

    /// `None` if a number makes no sense.
    fn step(&mut self, trodden: &Trodden<S, N, F>, time: Elapsed<S>) -> Option<Footing<S>> {
        let Trodden {
            state,
            touching,
            planned,
            pushes,
            speeding,
        } = trodden;
        let points = self
            .feet
            .map(|foot| self.robot.moving_point(state, foot.link, &foot.at));
        let is_fine = points
            .iter()
            .all(|(place, speed)| all_finite(place) && all_finite(speed))
            && pushes.iter().all(all_finite);
        if !time.is_valid() || !is_fine {
            return None;
        }
        let (dt, guess) = (time.since_last, &self.guess);
        let part = |seconds: f64| dt / (real::<S>(seconds) + dt);
        let weight = self.robot.total_mass() * self.robot.tree().gravity().norm();
        let mut memory = self.memory;
        let (mut slid, mut held) = (None::<S>, false);
        for f in (0..F).filter(|f| self.is_first(*f)) {
            let on = || {
                (0..F).filter(|g| {
                    self.feet[*g].link == self.feet[f].link && planned[*g] && touching[*g]
                })
            };
            let sole = &mut memory.soles[f];
            if !planned[f] {
                sole.since = None;
            }
            let count = on().count();
            if count == 0 {
                continue;
            }
            // Where it stands. That stays the same, so that heights add up.
            if sole.since.is_none() {
                let middle = on().fold(Vector3::zeros(), |sum, g| sum + points[g].0)
                    / real::<S>(count as f64);
                sole.plane = Some(sole.plane.map_or_else(
                    || Plane::nothing(middle),
                    |plane| plane.at(&middle, guess.bends),
                ));
                (sole.slides, sole.pushes) = (Vector3::zeros(), S::zero());
                sole.deep = [S::zero(); 2];
            }
            let Some(plane) = sole.plane.as_mut() else {
                continue;
            };
            let before = sole.since.unwrap_or_else(S::zero);
            sole.since = Some(before + dt);

            // How the ground lies below its points. In snow, each of them may be deeper than the others.
            let sink = memory.footing.sink;
            let sure = S::one() / (guess.noise * guess.noise + sink * sink);
            let (mut all, mut sum) = (Matrix3::zeros(), Vector3::zeros());
            for g in on() {
                let away = points[g].0 - plane.place;
                let row = Vector3::new(S::one(), away.x, away.y);
                all += row * row.transpose() * sure;
                sum += row * (away.z * sure);
            }
            let share = part(SETTLES);
            plane.sure += (all - plane.sure) * share;
            plane.sum += (sum - plane.sum) * share;
            let place = plane.place.xy();
            let up = memory
                .spot(&place, guess)
                .map_or_else(Vector3::z, |spot| spot.up);

            // How it moves where it carries most. If it tips, it turns about that place.
            let sole = &mut memory.soles[f];
            let load = |g: usize| FloatCore::max(pushes[g].dot(&up), S::zero());
            let carries = on().fold(S::zero(), |sum, g| sum + load(g));
            if carries < weight * real(LIGHT) {
                continue;
            }
            let push = on().fold(Vector3::zeros(), |sum, g| sum + pushes[g]);
            let mean = |sum: Vector3<S>| sum / real::<S>(count as f64);
            let speed = mean(on().fold(Vector3::zeros(), |sum, g| sum + points[g].1));
            let at = mean(on().fold(Vector3::zeros(), |sum, g| sum + self.feet[g].at));
            let change = self
                .robot
                .speeding_point(state, speeding, self.feet[f].link, &at);
            if before == S::zero() {
                sole.should = speed;
            }
            let sinks = speed.dot(&up);
            sole.deep[0] -= sinks * dt;
            sole.deep[1] = FloatCore::max(sole.deep[1], sole.deep[0]);
            if before < real(SUNK) && before + dt >= real(SUNK) {
                let off = sole.deep[1] - memory.footing.sink;
                memory.footing.sink += off * real(LEARN);
                let spread = memory.footing.uneven * memory.footing.uneven;
                memory.footing.uneven = skeg::nalgebra::ComplexField::sqrt(
                    (spread + off * off * real(LEARN)) * real(1.0 - LEARN),
                );
            }
            let share = part(BLINK);
            let level = |x: Vector3<S>| x - up * x.dot(&up);
            sole.should += change * dt;
            let off = speed - sole.should;
            sole.should += off * part(FORGETS);
            sole.faster += (level(off) - sole.faster) * share;
            sole.slides += (level(speed) - sole.slides) * share;
            let aside = level(push).norm() / carries;
            sole.pushes += (aside - sole.pushes) * share;
            let fast = sole.slides.norm();
            if fast > guess.slip && sole.faster.dot(&sole.slides) > guess.slip * fast {
                slid = Some(slid.map_or(sole.pushes, |slid| FloatCore::min(slid, sole.pushes)));
                // From here on, it has to show that this is still too much.
                sole.should = speed;
                sole.faster = Vector3::zeros();
            } else if fast < guess.slip * real(0.5) {
                // Along the corners of the cone, it may push 1.4 times as much as along its sides.
                held |= sole.pushes > memory.footing.friction * real(0.7);
            }
        }
        let friction = &mut memory.footing.friction;
        if let Some(slid) = slid {
            *friction = FloatCore::min(*friction, slid * real(SAFE));
        } else if held {
            *friction += *friction * real::<S>(BOLDER) * dt;
        }
        *friction = FloatCore::min(*friction, guess.friction);
        self.memory = memory;
        Some(memory.footing)
    }

    fn state(&self) -> FeelState<S, F> {
        self.memory
    }

    fn restore(&mut self, state: FeelState<S, F>) {
        self.memory = state;
    }
}
