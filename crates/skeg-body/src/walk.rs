//! When to take a step, and where to.

use num_traits::float::FloatCore;
use skeg::{
    Controller, Elapsed,
    manifold::Manifold,
    nalgebra::{ComplexField, RealField, SVector, Scalar, UnitQuaternion, Vector2, Vector3},
    real::{Real, all_finite, real},
};

use crate::{Aim, Floating, Foot, Pose, State, Step, Whole};

/// A foot in the air gets no less time than this for the rest of its way, in s. Otherwise, it would have to be infinitely fast at the end.
const LEAST: f64 = 0.03;
/// How fast a foot goes on down if the ground is not where it should be, in m/s.
const SEEK: f64 = 0.3;
/// How much of an error of the speed over one step counts for the next ones.
const LEARN: f64 = 0.2;
/// The most that it corrects the speed by, in m/s.
const TRIM: f64 = 0.3;
/// An error of the speed that is larger than this counts only like this, in m/s.
const UNUSUAL: f64 = 0.1;

/// How a robot walks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gait<S, const F: usize> {
    /// Which feet step together: all with the same number do, and the numbers take turns, starting with 0. For a trot, `[0, 1, 1, 0]`.
    ///
    /// The others carry the robot in the meantime, so their middle should be below its center of mass.
    pub groups: [usize; F],
    /// How long a foot is in the air, in s.
    pub seconds: S,
    /// How high it goes, in m.
    pub lift: S,
    /// The farthest that a foot goes from below its hip, in m. (From where it is if the robot stands, to be exact.)
    pub reach: S,
    /// How far feet stay away from each other, in m. A foot also stays on its side of the others, so legs do not cross.
    pub apart: S,
    /// It takes no step while the point where it would come to rest is as close as this to the middle of its feet, in m. Less than from there to the
    /// closest line between two feet.
    pub calm: S,
    /// How hard its body gets pulled to where it should be, in 1/s². With 100, a small error is mostly gone after 0.4 s.
    pub stiffness: S,
}

/// How somebody wants it to move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wish<S> {
    /// Ahead and to the left, as seen by the robot, in m/s.
    pub moving: Vector2<S>,
    /// To the left, in rad/s.
    pub turning: S,
}

/// What a [`Walk`] has to know in each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen<S: Real, const N: usize, const F: usize> {
    /// Where the robot is, and how it moves.
    pub state: State<S, N>,
    /// Which feet touch the ground.
    pub touching: [bool; F],
    /// What somebody wants.
    pub wish: Wish<S>,
}

/// What a [`Walk`] remembers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WalkState<S, const F: usize> {
    /// Which feet are in the air or were at last, by their number in [`Gait::groups`].
    pub group: usize,
    /// For how long they have been, in s. `None` if it stands.
    pub since: Option<S>,
    /// Which of them are back on the ground.
    pub landed: [bool; F],
    /// Where it should look: 0 is along the x axis of the room, and more is to the left, in rad. `None` at first.
    pub heading: Option<S>,
    /// Where the center of mass was when this step began.
    pub from: Vector3<S>,
    /// How much faster it has to aim to be as fast as it should, in m/s. The ground is never quite what it expects.
    pub trim: Vector3<S>,
}

/// Decides when a robot takes a step and where to, so that it goes where you want and does not fall over. It says how everything should speed up,
/// and [`WholeBody`](crate::WholeBody) finds the torques for that.
///
/// # How it works
///
/// A robot on its feet is like a stick on a finger: it falls away from the point that carries it, and faster and faster. From how far its center of mass is
/// away and how fast it moves, one can say where that point would have to be so that it just comes to rest above it. (The capture point, `x + v / √(g / h)`:
/// Pratt and others, 2006.)
///
/// - While that point is close to the middle of its feet, it stands.
/// - If not, or if you want it to go somewhere, it lifts a group of feet, and puts them down around the point where it would come to rest *then*. So after a
///   shove, one step is enough if the legs are long enough.
/// - To go somewhere, it steps a bit short of that point, so that it goes on falling just as fast as you want.
///
/// # What it cannot do
///
/// - **Rough ground.** It expects the ground at the height of the feet that stand. A few cm more or less are fine, because a foot waits until it touches the
///   ground.
/// - **Running.** Some feet are always on the ground.
/// - **Legs side by side.** The middle of the feet that carry it has to be below its center of mass, as in a trot. A robot with two legs has to sway, and it does not
///   know how.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walk<S: Scalar, const N: usize, const F: usize> {
    robot: Floating<S, N>,
    feet: [Foot<S>; F],
    gait: Gait<S, F>,
    /// How it stands.
    joints: SVector<S, N>,
    /// How high its base is above its feet then.
    height: S,
    /// Where its feet are then, from its center of mass, with x ahead.
    homes: [Vector3<S>; F],
    memory: WalkState<S, F>,
}

impl<S: Real, const N: usize, const F: usize> Walk<S, N, F> {
    /// `standing` is how it stands at rest: upright, and with all feet on the ground.
    ///
    /// # Panics
    ///
    /// If a number of the gait is not finite and above 0.
    #[must_use]
    pub fn new(
        robot: Floating<S, N>,
        feet: [Foot<S>; F],
        gait: Gait<S, F>,
        standing: &State<S, N>,
    ) -> Self {
        let Gait {
            groups: _,
            seconds,
            lift,
            reach,
            apart,
            calm,
            stiffness,
        } = gait;
        assert!(
            [seconds, lift, reach, apart, calm, stiffness]
                .iter()
                .all(|x| FloatCore::is_finite(*x) && *x > S::zero()),
            "the numbers of a gait must be finite and above 0"
        );
        let center = robot.center_of_mass(standing);
        let places = feet.map(|foot| robot.point(standing, foot.link, &foot.at));
        let level = middle(&places, |_| true).z;
        let back = about_z(-heading(&standing.pose));
        Self {
            robot,
            feet,
            gait,
            joints: standing.positions,
            height: standing.pose.place.z - level,
            homes: places.map(|place| back * (place - center)),
            memory: WalkState {
                group: 0,
                since: None,
                landed: [true; F],
                heading: None,
                from: Vector3::zeros(),
                trim: Vector3::zeros(),
            },
        }
    }

    /// How it walks.
    pub const fn gait(&self) -> &Gait<S, F> {
        &self.gait
    }

    /// The group after this one.
    fn next(&self, group: usize) -> usize {
        let last = self.gait.groups.iter().max().map_or(0, |last| *last);
        if group < last { group + 1 } else { 0 }
    }
}

impl<S: Real, const N: usize, const F: usize> Controller for Walk<S, N, F> {
    type Scalar = S;
    type Input = Seen<S, N, F>;
    type Output = Aim<S, N, F>;
    type State = WalkState<S, F>;

    fn step(&mut self, seen: &Seen<S, N, F>, time: Elapsed<S>) -> Option<Aim<S, N, F>> {
        let Seen {
            state,
            touching,
            wish,
        } = seen;
        if !time.is_valid() {
            return None;
        }
        let mut memory = self.memory;
        let robot = &self.robot;
        let feet = self
            .feet
            .map(|foot| robot.moving_point(state, foot.link, &foot.at));
        let center = robot.center_of_mass(state);
        let speed = robot.momentum(state)[0] / robot.total_mass();
        let gravity = robot.tree().gravity().norm();

        let ahead =
            memory.heading.unwrap_or_else(|| heading(&state.pose)) + wish.turning * time.since_last;
        memory.heading = Some(ahead);
        let turn = about_z(ahead);
        let moving = turn * Vector3::new(wish.moving.x, wish.moving.y, S::zero());
        let goes = moving.norm() > S::zero() || wish.turning != S::zero();

        // Those in the air come down.
        if let Some(since) = memory.since.as_mut() {
            *since += time.since_last;
            // At first, they may still touch the ground.
            if *since > self.gait.seconds * real(0.5) {
                for (landed, touches) in memory.landed.iter_mut().zip(touching) {
                    *landed |= touches;
                }
            }
        }
        let carries = |memory: &WalkState<S, F>, f: usize| {
            memory.since.is_none() || self.gait.groups[f] != memory.group
        };
        let places = feet.map(|(place, _)| place);
        let falling = |support: &Vector3<S>| {
            let height = FloatCore::max(center.z - support.z, self.height * real(0.3));
            Falling {
                rate: ComplexField::sqrt(gravity / height),
            }
        };
        // The next ones go, or it stands still.
        // It keeps the beat: feet that land early wait, so that it is where it expected to be.
        let has_landed = memory.landed.iter().all(|landed| *landed)
            && memory.since.is_none_or(|since| since >= self.gait.seconds);
        if has_landed {
            let all = middle(&places, |_| true);
            let rest = falling(&all).rest(&(center - all), &speed);
            let is_calm = level(&rest).norm() < self.gait.calm;
            let is_home = (0..F).all(|f| {
                let off = places[f] - all - turn * (self.homes[f] - middle(&self.homes, |_| true));
                level(&off).norm() < self.gait.calm
            });
            if goes || !is_calm || !is_home {
                if memory.since.is_some() {
                    memory.group = self.next(memory.group);
                }
                if let Some(since) = memory.since {
                    let went: Vector3<S> = level(&(center - memory.from)) / since;
                    // While it gets faster or somebody pushes it, a lot is missing, and that says little about the ground.
                    let missing = no_longer(&(moving - went), real(UNUSUAL));
                    memory.trim =
                        no_longer(&(memory.trim + missing * real::<S>(LEARN)), real(TRIM));
                } else {
                    memory.trim = Vector3::zeros();
                }
                memory.from = center;
                memory.since = Some(S::zero());
                memory.landed = self.gait.groups.map(|group| group != memory.group);
            } else if memory.since.is_some() {
                memory.group = self.next(memory.group);
                memory.since = None;
            }
        }

        let support = middle(&places, |f| carries(&memory, f));
        let fall = falling(&support);
        let away = level(&(center - support));
        let mut steps = [Step::Stands(Vector3::z()); F];
        let (spring, damper) = (
            self.gait.stiffness,
            ComplexField::sqrt(self.gait.stiffness) * real(2.0),
        );
        let mut pull = away * (fall.rate * fall.rate);
        if let Some(since) = memory.since {
            let left = FloatCore::max(self.gait.seconds - since, S::zero());
            // Where it would come to rest when they land, and a bit short of that.
            let rest = fall.after(&fall.rest(&away, &level(&speed)), left);
            let goal = support + rest - fall.short(&(moving + memory.trim), self.gait.seconds);
            let below = center + speed * left;
            let group = middle(&self.homes, |f| self.gait.groups[f] == memory.group);
            let turned = about_z(ahead + wish.turning * (left + self.gait.seconds * real(0.5)));
            for (f, step) in steps.iter_mut().enumerate() {
                if memory.landed[f] {
                    continue;
                }
                let home = turned * self.homes[f];
                let mut goal = goal + turned * (self.homes[f] - group);
                // Not farther than the leg reaches.
                let far = no_longer(&level(&(goal - below - home)), self.gait.reach);
                goal = below + home + far;
                // And not onto another foot, or beyond it.
                for other in (0..F).filter(|other| carries(&memory, *other)) {
                    let side = turned * level(&(self.homes[f] - self.homes[other])).normalize();
                    let gap = (goal - places[other]).dot(&side);
                    goal += side * FloatCore::max(self.gait.apart - gap, S::zero());
                }
                goal.z = support.z;
                *step = Step::Swings(self.swing(&feet[f], &goal, since));
            }
        } else {
            // It stands, so its feet can pull it back to their middle.
            pull = away * -spring - level(&speed) * damper;
        }

        // A foot that lost the ground, such as at an edge, cannot push. It goes on down until there is some again.
        for ((step, touches), (_, speed)) in steps.iter_mut().zip(touching).zip(&feet) {
            if matches!(step, Step::Stands(_)) && !touches {
                let down = Vector3::z() * -real::<S>(SEEK);
                *step = Step::Swings((down - speed) / real::<S>(LEAST));
            }
        }

        let upright = Pose {
            place: state.pose.place,
            turn: UnitQuaternion::from_scaled_axis(Vector3::z() * ahead),
        };
        let off = upright.minus(&state.pose);
        let speeds = &state.speeds;
        // About its own axes.
        let wanted = state.pose.turn.inverse() * (Vector3::z() * wish.turning);
        let up =
            (self.height - (state.pose.place.z - support.z)) * spring - speeds.moving.z * damper;
        let aim = Aim {
            accelerations: Whole {
                moving: Vector3::new(pull.x, pull.y, up),
                turning: off.fixed_rows::<3>(3) * spring + (wanted - speeds.turning) * damper,
                joints: (self.joints - state.positions) * spring - speeds.joints * damper,
            },
            feet: steps,
        };
        let is_fine = all_finite(&aim.accelerations.moving)
            && all_finite(&aim.accelerations.turning)
            && all_finite(&aim.accelerations.joints)
            && steps
                .iter()
                .all(|(Step::Stands(x) | Step::Swings(x))| all_finite(x));
        is_fine.then(|| {
            self.memory = memory;
            aim
        })
    }

    fn state(&self) -> WalkState<S, F> {
        self.memory
    }

    fn restore(&mut self, state: WalkState<S, F>) {
        self.memory = state;
    }
}

impl<S: Real, const N: usize, const F: usize> Walk<S, N, F> {
    /// How a foot speeds up on its way to a goal on the ground.
    ///
    /// In each direction, that is what brings it there in time and at rest with the least effort, from wherever it is. So it needs no path that it has to stay on, and
    /// the goal may move.
    fn swing(
        &self,
        (place, speed): &(Vector3<S>, Vector3<S>),
        goal: &Vector3<S>,
        since: S,
    ) -> Vector3<S> {
        let least = real(LEAST);
        let gentle = |goal: S, place: S, speed: S, left: S| {
            let left = FloatCore::max(left, least);
            ((goal - place) * real(6.0) / left - speed * real(4.0)) / left
        };
        let left = self.gait.seconds - since;
        let half = self.gait.seconds * real(0.5);
        let up = if since < half {
            gentle(goal.z + self.gait.lift, place.z, speed.z, left - half)
        } else if left > S::zero() {
            gentle(goal.z, place.z, speed.z, left)
        } else {
            // There should be some ground here.
            (-real::<S>(SEEK) - speed.z) / least
        };
        Vector3::new(
            gentle(goal.x, place.x, speed.x, left),
            gentle(goal.y, place.y, speed.y, left),
            up,
        )
    }
}

/// How something falls over that a point carries, at a constant height. (The linear inverted pendulum.)
#[derive(Clone, Copy)]
struct Falling<S> {
    /// `√(g / height)`, in 1/s.
    rate: S,
}

impl<S: Real> Falling<S> {
    /// Where that point would have to be so that it comes to rest above it, all from where the point is now.
    fn rest(&self, away: &Vector3<S>, speed: &Vector3<S>) -> Vector3<S> {
        away + speed / self.rate
    }

    /// The same a bit later, if the point stays.
    fn after(&self, rest: &Vector3<S>, seconds: S) -> Vector3<S> {
        rest * ComplexField::exp(self.rate * seconds)
    }

    /// How far to step short of the point of rest to move at this speed on average, with steps that take so long.
    ///
    /// One step later, this distance has grown by the factor in [`after`](Self::after). To repeat, the next step has to take away as much as it has grown, and that is
    /// how far it goes in a step.
    fn short(&self, speed: &Vector3<S>, seconds: S) -> Vector3<S> {
        speed * (seconds / (ComplexField::exp(self.rate * seconds) - S::one()))
    }
}

/// The middle of some of them.
fn middle<S: Real, const F: usize>(
    places: &[Vector3<S>; F],
    counts: impl Fn(usize) -> bool,
) -> Vector3<S> {
    let (mut sum, mut count) = (Vector3::zeros(), S::zero());
    for (_, place) in places.iter().enumerate().filter(|(f, _)| counts(*f)) {
        sum += place;
        count += S::one();
    }
    sum / count
}

/// The same direction, but not longer than this.
fn no_longer<S: Real>(x: &Vector3<S>, most: S) -> Vector3<S> {
    x * (most / FloatCore::max(x.norm(), most))
}

fn level<S: Real>(x: &Vector3<S>) -> Vector3<S> {
    Vector3::new(x.x, x.y, S::zero())
}

/// Where its x axis points, seen from above.
fn heading<S: Real>(pose: &Pose<S>) -> S {
    let ahead = pose.turn * Vector3::x();
    RealField::atan2(ahead.y, ahead.x)
}

fn about_z<S: Real>(angle: S) -> UnitQuaternion<S> {
    UnitQuaternion::from_scaled_axis(Vector3::z() * angle)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mass on a stick without mass, that may put its lower end somewhere else after each step.
    fn walk(
        mut away: Vector3<f64>,
        mut speed: Vector3<f64>,
        wish: Vector3<f64>,
        steps: usize,
    ) -> (Vector3<f64>, Vector3<f64>, Vector3<f64>) {
        let (fall, seconds, parts) = (Falling { rate: 5.5 }, 0.2, 2000);
        let mut went = Vector3::zeros();
        for _ in 0..steps {
            let goal = fall.after(&fall.rest(&away, &speed), seconds) - fall.short(&wish, seconds);
            let before = away;
            let dt = seconds / f64::from(parts);
            for _ in 0..parts {
                // (Leapfrog.)
                speed += away * (5.5 * 5.5 * dt / 2.0);
                away += speed * dt;
                speed += away * (5.5 * 5.5 * dt / 2.0);
            }
            went += away - before;
            away -= goal;
        }
        (away, speed, went)
    }

    #[test]
    fn one_step_catches_a_shove() {
        // It needs one step, and then it comes to rest above that foot.
        let (away, speed, _) = walk(
            Vector3::new(0.01, 0.0, 0.0),
            Vector3::new(0.6, -0.3, 0.0),
            Vector3::zeros(),
            1,
        );
        let fall = Falling { rate: 5.5 };
        assert!(fall.rest(&away, &speed).norm() < 1e-6 && speed.norm() > 0.1);
        let (away, speed, _) = walk(
            Vector3::new(0.01, 0.0, 0.0),
            Vector3::new(0.6, -0.3, 0.0),
            Vector3::zeros(),
            12,
        );
        assert!(away.norm() < 1e-4 && speed.norm() < 1e-4, "{away} {speed}");
    }

    #[test]
    fn it_falls_as_fast_as_it_should() {
        let wish = Vector3::new(0.5, -0.2, 0.0);
        let (_, _, before) = walk(Vector3::zeros(), Vector3::zeros(), wish, 10);
        let (_, _, after) = walk(Vector3::zeros(), Vector3::zeros(), wish, 15);
        assert!(((after - before) - wish).norm() < 1e-4, "{before} {after}");
    }
}
