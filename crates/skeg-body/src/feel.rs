//! What the ground is like, from nothing but the feet that stand on it.

use core::array::from_fn;

use num_traits::float::FloatCore;
use skeg::{
    Controller, Elapsed,
    nalgebra::{ComplexField, Matrix3, UnitQuaternion, Vector2, Vector3},
    real::{Real, all_finite, real},
};

use crate::{Effort, Floating, Foot, Spot, State, Terrain, Whole, small::Factors};

/// What a [`Feel`] has to know in each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trodden<S: Real, const N: usize, const F: usize> {
    /// Where the robot is, and how it moves.
    pub state: State<S, N>,
    /// Which feet touch the ground.
    pub touching: [bool; F],
    /// Which feet should stand, such as those that do in the last [`Aim`](crate::Aim).
    pub planned: [bool; F],
    /// What the robot did in the last step. `None` in the first one.
    pub effort: Option<Effort<S, N, F>>,
    /// How the ground really pushed each foot since then, in the axes of the room, in N: from sensors, or from a [`Touch`](crate::Touch). That tells it in the axes of the base.
    pub pushes: [Vector3<S>; F],
    /// By how much somebody corrected the speed of the robot since then, because its feet should not move: [`Sense::corrected`](crate::Sense::corrected). Otherwise, a foot that slides
    /// would look as if the robot moved instead. 0 if somebody else tells the state.
    pub corrected: Vector3<S>,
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

/// How long a foot that comes down needs until it is at rest and flat, in s. The mean height of a foot is over that time, and what it does before says nothing about friction.
const SETTLES: f64 = 0.05;
/// How long a foot sinks in, in s.
const SINKS: f64 = 0.1;
/// How much each step counts for how soft the ground is.
const LEARN: f64 = 0.3;
/// If it is less sure than this about the height of a place, it says that it does not know it, in m.
const UNSURE: f64 = 0.05;
/// Over which time it takes the mean of how the ground pushes, in s.
const BLINK: f64 = 0.02;
/// A foot that carries less than this part of the robot says nothing about friction.
const LIGHT: f64 = 0.1;
/// If a foot slides, the ground pushes it sideways by more than this part of its load less than it should. Otherwise, that is only noise.
const MISSING: f64 = 0.05;
/// If feet use more than this part of the friction that it believes in, there may be more.
const USED: f64 = 0.9;
/// By which part it believes in more after 1 s of that.
const BOLDER: f64 = 0.1;

/// The plane of the ground near a place: how high it is there, and how steep along x and y. Not as these three numbers, but as how sure they are, and that times them. (The information form of a
/// Kalman filter.) So it can also know only some of it: a single point says how high the ground is, but not how steep.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plane<S: Real> {
    /// Heights count from here.
    place: Vector3<S>,
    sure: Matrix3<S>,
    sum: Vector3<S>,
}

impl<S: Real> Plane<S> {
    fn unknown(place: Vector3<S>) -> Self {
        Self {
            place,
            sure: Matrix3::zeros(),
            sum: Vector3::zeros(),
        }
    }

    /// One more place on it, and how sure its height is.
    fn add(&mut self, place: &Vector3<S>, sure: S) {
        let away = place - self.place;
        let row = Vector3::new(S::one(), away.x, away.y);
        self.sure += row * row.transpose() * sure;
        self.sum += row * (away.z * sure);
    }

    /// What it says about another place, and less surely the farther that is. On the way there, the slope changes at random, and the height with it. (An integrated random walk.) `bends` is as in
    /// [`Guess`].
    fn at(&self, place: &Vector3<S>, bends: S) -> Self {
        let way = place - self.place;
        let far = way.xy().norm();
        let mut back = Matrix3::identity();
        (back[(0, 1)], back[(0, 2)]) = (-way.x, -way.y);
        let sum = self.sum - self.sure.column(0) * way.z;
        let (sure, sum) = (back.tr_mul(&self.sure) * back, back.tr_mul(&sum));
        // How much height and slope change on the way.
        let more = bends * bends * far;
        let mut change = Matrix3::from_diagonal_element(more);
        change[(0, 0)] = more * far * far / real(3.0);
        for (i, part) in [(1, way.x), (2, way.y)] {
            change[(0, i)] = more * part / real(2.0);
            change[(i, 0)] = change[(0, i)];
        }
        // `(sure⁻¹ + change)⁻¹`, also if there is no `sure⁻¹`.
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

/// What it remembers about a foot. All points of a flat foot share the one of the first of them.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sole<S: Real> {
    /// The ground below it, or where it stood last. `None` if it never did.
    plane: Option<Plane<S>>,
    /// For how long it has been standing, in s. `None` if it does not.
    since: Option<S>,
    /// How far it has sunk in, in m.
    deep: S,
    /// How the ground should push it along the ground, and how it does, as means over a short time.
    wants: Vector3<S>,
    gets: Vector3<S>,
    /// How much the ground pushes against it, and along the ground in any direction, as means over the same time.
    loads: [S; 2],
    /// How fast it would be if the ground pushed as it should, and how much faster it is along the ground, as a mean over the same time.
    should: Vector3<S>,
    faster: Vector3<S>,
}

/// What a [`Feel`] remembers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeelState<S: Real, const F: usize> {
    soles: [Sole<S>; F],
    /// How much deeper each point is than when its foot came down, and the deepest that it was, in m.
    deep: [[S; 2]; F],
    footing: Footing<S>,
}

/// Feels with its feet how steep, how slippery and how soft the ground is.
///
/// # How it works
///
/// - **How steep.** Where feet stand, there is ground. A flat foot has several points, so it shows a whole plane alone. The tip of a leg does not, so it remembers where each foot stood last. A
///   foot that is far away counts less, because the slope may change on the way. So with one foot on a ramp and one on the floor, it knows both. It is a [`Terrain`] for
///   [`Walk::step_on`](crate::Walk::step_on), and knows about 1 m around its feet.
/// - **How slippery.** The ground pushes a foot that holds as it should, and that proves that there is this much friction. If it pushes less, and the foot moves the other way, that foot slides. Then,
///   the ground pushes just as much as friction allows, so it only has to look how much that is. It believes that at once. While feet use about all of the friction that it believes in and do not slide,
///   it slowly believes in more.
/// - **How soft.** All points of a foot go down after it touched the ground. If only some do, it was not flat yet.
///
/// Call it once in each step, after [`Sense`](crate::Sense) and [`Touch`](crate::Touch), and before `Walk`. Then tell
/// [`WholeBody::believe`](crate::WholeBody::believe) the friction.
///
/// # What it cannot know
///
/// - **How slippery the ground is before it uses that.** A robot that stands still does not push sideways, so it notices ice with its first step.
/// - **What is in front of it.** It expects that the ground goes on as below its feet.
/// - **Which of them stands on ice.** The friction is one number for all feet, that of the worst.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feel<S: Real, const N: usize, const F: usize> {
    robot: Floating<S, N>,
    feet: [Foot<S>; F],
    guess: Guess<S>,
    radius: S,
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
            deep: zero,
            wants: Vector3::zeros(),
            gets: Vector3::zeros(),
            loads: [zero; 2],
            should: Vector3::zeros(),
            faster: Vector3::zeros(),
        };
        Self {
            robot,
            feet,
            guess,
            radius: zero,
            memory: FeelState {
                soles: [sole; F],
                deep: [[zero; 2]; F],
                footing: Footing {
                    friction,
                    sink: zero,
                    uneven: zero,
                },
            },
        }
    }

    /// If the feet are balls, this is their radius, in m, as for [`Sense::with_round_feet`](crate::Sense::with_round_feet). Heights are still those of their middles, as for `Walk`.
    ///
    /// # Panics
    ///
    /// If the radius is not finite, or negative.
    #[must_use]
    pub fn with_round_feet(mut self, radius: S) -> Self {
        assert!(
            FloatCore::is_finite(radius) && radius >= S::zero(),
            "the radius must be finite and not negative"
        );
        self.radius = radius;
        self
    }

    /// What it felt last.
    pub const fn footing(&self) -> Footing<S> {
        self.memory.footing
    }

    /// How far a foot has sunk in, from how deep all of its points are.
    fn sunk(&self, deep: &[[S; 2]; F], own: &[bool; F]) -> S {
        let (mut least, mut all, mut count) = (<S as FloatCore>::infinity(), S::zero(), S::zero());
        for ([_, deepest], _) in deep.iter().zip(own).filter(|(_, own)| **own) {
            least = FloatCore::min(least, *deepest);
            all += *deepest;
            count += S::one();
        }
        // If a foot comes down on its heel and then turns until it is flat, its tip goes down, but its heel does not. So the ground gives way only if all of them go down by more than noise.
        let least = least * least;
        all / count * least / (least + self.guess.noise * self.guess.noise)
    }

    /// Whether a foot holds or slides, and how much the ground pushes it sideways for each N against the ground. `None` if that says nothing.
    fn grips(&self, sole: &Sole<S>) -> Option<Grip<S>> {
        let weight = self.robot.total_mass() * self.robot.tree().gravity().norm();
        let [load, any] = sole.loads;
        let settled = sole.since.is_some_and(|since| since > real(SETTLES));
        if !settled || load <= weight * real(LIGHT) {
            return None;
        }
        let wants = sole.wants.norm();
        let is_missing = wants - any > load * real(MISSING);
        let is_faster = -sole.faster.dot(&sole.wants) > self.guess.slip * wants;
        Some(if is_missing && is_faster {
            // It may slide in a circle, so this counts in any direction.
            Grip::Slides(any / load)
        } else {
            // Here, noise would add up without its direction.
            Grip::Holds(sole.gets.norm() / load)
        })
    }
}

/// See [`Feel::grips`].
enum Grip<S> {
    Slides(S),
    Holds(S),
}

impl<S: Real> Footing<S> {
    /// One more step in which a foot sank in.
    fn learn(&mut self, deep: S) {
        // (An exponential mean, and its variance.)
        let learn: S = real(LEARN);
        let off = deep - self.sink;
        self.sink += off * learn;
        let spread = self.uneven * self.uneven + off * off * learn;
        self.uneven = ComplexField::sqrt(spread * (S::one() - learn));
    }

    /// All feet together: the least that a foot had that slid, and the most that one had that held.
    fn believe(&mut self, slid: Option<S>, held: S, most: S, seconds: S) {
        let friction = &mut self.friction;
        if let Some(slid) = slid {
            *friction = FloatCore::min(*friction, slid);
        } else if held > *friction * real(USED) {
            // What it proved at once, and a bit more.
            let proven = (held - *friction) * part(SETTLES, seconds);
            *friction += FloatCore::max(proven, *friction * real::<S>(BOLDER) * seconds);
        }
        *friction = FloatCore::min(*friction, most);
    }
}

/// How much the last `step` counts for a mean over so many seconds.
fn part<S: Real>(seconds: f64, step: S) -> S {
    step / (real::<S>(seconds) + step)
}

impl<S: Real, const F: usize> FeelState<S, F> {
    /// All feet together, each less the farther away it stands.
    fn spot(&self, place: &Vector2<S>, guess: &Guess<S>) -> Option<Spot<S>> {
        let known = || self.soles.iter().filter_map(|sole| sole.plane.as_ref());
        let level = known().next()?.place.z;
        let mut all = Plane::unknown(Vector3::new(place.x, place.y, level));
        // It may be steep, but that is not usual.
        let usual = S::one() / (guess.steep * guess.steep);
        (all.sure[(1, 1)], all.sure[(2, 2)]) = (usual, usual);
        for plane in known() {
            let plane = plane.at(&all.place, guess.bends);
            all.sure += plane.sure;
            all.sum += plane.sum;
        }
        let factors = Factors::of::<S>(&all.sure);
        let found = factors.solve(&all.sum);
        let unsure = factors.solve::<S>(&Vector3::x()).x;
        let is_known = unsure < real(UNSURE * UNSURE) && all_finite(&found);
        is_known.then(|| Spot {
            // The feet that say this have sunk in, and the next one has not.
            height: level + found.x + self.footing.sink,
            up: Vector3::new(-found.y, -found.z, S::one()).normalize(),
        })
    }
}

/// The height is where a foot touches the ground first. In snow, it goes on down from there.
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
            effort,
            pushes,
            corrected,
        } = trodden;
        let (wanted, speeding) = effort.as_ref().map_or_else(
            || (*pushes, Whole::zeros()),
            |effort| (effort.pushes, effort.accelerations),
        );
        let points = self
            .feet
            .map(|foot| self.robot.moving_point(state, foot.link, &foot.at));
        let is_fine = points
            .iter()
            .flat_map(|(place, speed)| [place, speed])
            .chain(pushes)
            .chain(&wanted)
            .chain([corrected, &speeding.moving, &speeding.turning])
            .all(all_finite)
            && all_finite(&speeding.joints);
        if !time.is_valid() || !is_fine {
            return None;
        }
        let (dt, guess) = (time.since_last, &self.guess);
        let mut memory = self.memory;
        let (mut slid, mut held) = (None::<S>, S::zero());
        for f in 0..F {
            let link = self.feet[f].link;
            if (0..f).any(|g| self.feet[g].link == link) {
                continue;
            }
            // Its points, and those that are on the ground.
            let own: [bool; F] = from_fn(|g| self.feet[g].link == link);
            let on: [bool; F] = from_fn(|g| own[g] && planned[g] && touching[g]);
            let count = on.iter().filter(|on| **on).count();
            let sum = |of: &dyn Fn(usize) -> Vector3<S>| {
                let all = (0..F).filter(|g| on[*g]);
                all.fold(Vector3::zeros(), |sum, g| sum + of(g))
            };
            let many = real::<S>(count as f64);

            let sole = &mut memory.soles[f];
            if !planned[f] {
                sole.since = None;
            }
            // It may lose the ground for a moment after it came down.
            if count == 0 && sole.since.is_none() {
                continue;
            }
            let middle = sum(&|g| points[g].0) / many;
            let before = sole.since.unwrap_or_else(|| {
                // It comes down. What it knew about its last place says something about this one, too.
                let plane = sole.plane.unwrap_or_else(|| Plane::unknown(middle));
                *sole = Sole {
                    plane: Some(plane.at(&middle, guess.bends)),
                    since: None,
                    deep: S::zero(),
                    wants: Vector3::zeros(),
                    gets: Vector3::zeros(),
                    loads: [S::zero(); 2],
                    should: Vector3::zeros(),
                    faster: Vector3::zeros(),
                };
                for (deep, _) in memory.deep.iter_mut().zip(&own).filter(|(_, own)| **own) {
                    *deep = [S::zero(); 2];
                }
                S::zero()
            });
            let since = before + dt;
            sole.since = Some(since);

            // How the ground lies below its points. If they sink in, they do that together, and the foot tilts. So all of them do not say more than one.
            let Footing { sink, uneven, .. } = memory.footing;
            let sink = FloatCore::max(sink.hypot(uneven), sole.deep);
            let sure = S::one() / (guess.noise * guess.noise + sink * sink * many);
            let Some(plane) = sole.plane.as_mut() else {
                continue;
            };
            let mut now = Plane::unknown(plane.place);
            for ((place, _), _) in points.iter().zip(&on).filter(|(_, on)| **on) {
                now.add(place, sure);
            }
            let share = if count > 0 {
                part(SETTLES, dt)
            } else {
                S::zero()
            };
            plane.sure += (now.sure - plane.sure) * share;
            plane.sum += (now.sum - plane.sum) * share;
            let place = plane.place.xy();
            let up = memory
                .spot(&place, guess)
                .map_or_else(Vector3::z, |spot| spot.up);
            let level = |x: Vector3<S>| x - up * x.dot(&up);

            for (([deep, deepest], (_, speed)), _) in memory
                .deep
                .iter_mut()
                .zip(&points)
                .zip(&own)
                .filter(|(_, own)| **own)
            {
                *deep -= speed.dot(&up) * dt;
                *deepest = FloatCore::max(*deepest, *deep);
            }
            if count == 0 {
                continue;
            }
            let deep = self.sunk(&memory.deep, &own);
            if before < real(SINKS) && since >= real(SINKS) {
                memory.footing.learn(deep);
            }

            // How its middle moves, and how it should. That does not move along the ground if it tips, and it is where it touches the ground, so it does not if it rolls.
            let turn = link.map_or(state.pose.turn, |link| {
                let own = self.robot.tree().turn(&state.positions, link);
                state.pose.turn * UnitQuaternion::from_rotation_matrix(&own)
            });
            let at = sum(&|g| self.feet[g].at) / many - turn.inverse() * up * self.radius;
            let (_, speed) = self.robot.moving_point(state, link, &at);
            let change = self.robot.speeding_point(state, &speeding, link, &at) * dt + corrected;
            let sole = &mut memory.soles[f];
            sole.deep = deep;
            if before == S::zero() {
                sole.should = speed - change;
            }
            sole.should += change;
            let off = speed - sole.should;
            // It does not take it amiss for long.
            sole.should += off * share;
            let share = part(BLINK, dt);
            sole.faster += (level(off) - sole.faster) * share;

            // How the ground pushes it, and how it should.
            let push = sum(&|g| pushes[g]);
            let gets = level(push);
            sole.wants += (level(sum(&|g| wanted[g])) - sole.wants) * share;
            sole.gets += (gets - sole.gets) * share;
            for (mean, new) in sole.loads.iter_mut().zip([push.dot(&up), gets.norm()]) {
                *mean += (new - *mean) * share;
            }
            match self.grips(sole) {
                Some(Grip::Slides(gets)) => {
                    slid = Some(slid.map_or(gets, |slid| FloatCore::min(slid, gets)));
                    // From here on, it has to show that this is still too much.
                    (sole.should, sole.faster) = (speed, Vector3::zeros());
                }
                Some(Grip::Holds(gets)) => held = FloatCore::max(held, gets),
                None => {}
            }
        }
        memory.footing.believe(slid, held, guess.friction, dt);
        let Footing {
            friction,
            sink,
            uneven,
        } = memory.footing;
        let is_fine = [friction, sink, uneven]
            .iter()
            .all(|x| FloatCore::is_finite(*x))
            && memory.soles.iter().all(|sole| {
                all_finite(&sole.wants)
                    && all_finite(&sole.gets)
                    && all_finite(&sole.should)
                    && sole
                        .plane
                        .iter()
                        .all(|plane| all_finite(&plane.sure) && all_finite(&plane.sum))
            });
        is_fine.then(|| {
            self.memory = memory;
            memory.footing
        })
    }

    fn state(&self) -> FeelState<S, F> {
        self.memory
    }

    fn restore(&mut self, state: FeelState<S, F>) {
        self.memory = state;
    }
}
