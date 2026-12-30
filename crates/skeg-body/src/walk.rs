//! When to take a step, and where to.

use num_traits::float::FloatCore;
use skeg::{
    Controller, Elapsed,
    manifold::Manifold,
    nalgebra::{ComplexField, RealField, SVector, Scalar, UnitQuaternion, Vector2, Vector3},
    real::{Real, all_finite, real},
};

use crate::{
    Aim, Floating, Foot, Pose, Spot, State, Step, Terrain, Unknown, Whole,
    pose::turned,
    steps::{
        Choices, Exact, Falling, PAIRS, PIECES, Pair, Planned, Planner, Region, STEPS, Situation,
    },
};

/// A foot in the air gets no less time than this for the rest of its way, in s. Otherwise, it would have to be infinitely fast at the end.
const LEAST: f64 = 0.03;
/// By which part of its time a step gets shorter at once if it has to.
const HURRY: f64 = 0.1;
/// A foot that should stand looks for the ground after so much time without it, in s. A sensor may miss a moment.
const LOST: f64 = 0.02;
/// How fast a foot goes on down if the ground is not where it should be, in m/s.
const SEEK: f64 = 0.3;
/// How much of an error of the speed over one step counts for the next ones.
const LEARN: f64 = 0.2;
/// The most that it corrects the speed by, in m/s.
const TRIM: f64 = 0.3;
/// An error of the speed that is larger than this counts only like this, in m/s.
const UNUSUAL: f64 = 0.1;

/// It lifts a foot by all of its lift in the middle of a step, and keeps this part of it until it is over an edge.
const CLOSE: f64 = 0.33;
/// At how many places it looks at the ground between a foot and its goal, minus 1.
const LOOKS: usize = 8;
/// How far around a piece of ground its height still counts, in m.
const STRIP: f64 = 0.025;
/// If a piece of ground is that much above a part of a foot, it does not stand on that, in m.
const OTHER: f64 = 0.03;
/// Less than that above a straight line is not an edge, but a slope that somebody does not know exactly, in m.
const BUMP: f64 = 0.01;

/// How far inside of a piece of ground a whole foot has to be, in m, and how far it should be. A robot does not know quite where it is, and does not hit a place exactly.
const MARGIN: f64 = 0.01;
const FAR: f64 = 0.04;
/// How much longer than usual a step may take if that helps to reach a good place.
const LONGER: f64 = 1.4;
/// So shortly before a foot lands, it does not change its mind any more, in s.
const DECIDED: f64 = 0.05;
/// What it costs to land on another piece of ground than it was about to, as a square of m of a longer step.
const SWITCH: f64 = 0.01;

/// How a robot walks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gait<S, const F: usize> {
    /// Which feet step together: all with the same number do, and the numbers take turns, starting with 0. For a trot, `[0, 1, 1, 0]`.
    ///
    /// The others carry the robot in the meantime. If their middle is not below its center of mass, as with two legs, the robot sways from side to side. Points of a flat foot are on the same
    /// link, and have to be in the same group.
    pub groups: [usize; F],
    /// How long a foot is in the air, in s.
    pub seconds: S,
    /// How long it is at least, in s. If it falls so fast that the next step would have to be too long, it takes it earlier. The same as `seconds` if it should always keep the beat.
    pub hurry: S,
    /// How high it goes, in m.
    pub lift: S,
    /// The farthest that a foot goes from below its hip, ahead and to the side, in m. (From where it is if the robot stands, to be exact.) A flat foot reaches less far to the side, because
    /// its ankle has to stay flat.
    pub reach: [S; 2],
    /// How far feet stay away from each other, in m. A foot also stays on its side of the others, so legs do not cross. For a flat foot, its middle counts.
    pub apart: S,
    /// It takes no step while the point where it would come to rest is as close as this to the middle of its feet, in m. Less than from there to the
    /// closest line between two feet.
    pub calm: S,
    /// How hard its body gets pulled to where it should be, in 1/s². With 100, a small error is mostly gone after 0.4 s.
    pub stiffness: S,
}

/// What it does while all feet stand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stance {
    /// It rests. It takes a step if it has to.
    Rests,
    /// It has just taken its last step, and comes to rest.
    Settles,
    /// It shifts its weight to some feet, so that it can lift the others.
    Leans,
}

/// How somebody wants it to move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wish<S> {
    /// Ahead and to the left, as seen by the robot, in m/s.
    pub moving: Vector2<S>,
    /// To the left, in rad/s.
    pub turning: S,
}

/// Something heavy that a robot carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Load<S> {
    /// How heavy it is, in kg.
    pub mass: S,
    /// Where its center of mass is, in the room.
    pub place: Vector3<S>,
    /// How fast that moves.
    pub moving: Vector3<S>,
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
    /// What it does if it stands.
    pub stance: Stance,
    /// How long this step takes, in s.
    pub seconds: S,
    /// Which of them are back on the ground.
    pub landed: [bool; F],
    /// For how long each foot has not touched the ground, in s.
    pub lost: [S; F],
    /// Where it should look: 0 is along the x axis of the room, and more is to the left, in rad. `None` at first.
    pub heading: Option<S>,
    /// Where the center of mass was when this step began.
    pub from: Vector3<S>,
    /// How much faster it has to aim to be as fast as it should, in m/s, with x ahead. The ground is never quite what it expects.
    pub trim: Vector3<S>,
    /// Where the feet in the air are about to land, if a [`Planner`] said so.
    pub kept: Option<Kept<S>>,
    /// How much lower it goes on stairs, in m, so that its legs are long enough.
    pub crouch: S,
}

/// What a [`Planner`] said last.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kept<S> {
    /// Where the middle of the feet should land, and where the robot will come to rest then.
    pub place: Vector2<S>,
    pub rest: Vector2<S>,
    /// The ground there, if it is one foot and it has to land on one piece of ground.
    pub spot: Option<Spot<S>>,
    /// How long they need to go up and down if something is in their way, in s.
    pub falls: S,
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
/// - If its legs are side by side, it steps a bit to the outside of that point, so that it falls back to the other foot. How far follows from where the feet of all groups are, so
///   that works for any [`Gait`], whether it is a trot, a pace, or two legs.
/// - With [`with_plan`](Self::with_plan), it looks for the best next three steps together instead (model predictive control). As long as nothing is in the way, that is almost the same.
///   But if a leg cannot reach far enough, or would hit the other one, the steps after that make up for it.
/// - It pushes with the part of its feet that is closest to where it would like to push. A flat foot can shift that a bit, and the tip of a leg cannot.
///
/// # What it cannot do
///
/// - **Ground that nobody told it about.** Then, it expects the ground at the height of the feet that stand. A few cm more or less are fine, because a foot waits until it touches the
///   ground. If a [`Terrain`] knows more, use [`step_on`](Self::step_on): the body goes along the slope, and feet turn with the ground and go over edges.
/// - **Choosing good places.** It steps onto the edge of a stair or into a hole if that is where it has to step.
/// - **Running.** Some feet are always on the ground.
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
    /// What it carries.
    load: Option<Load<S>>,
    /// What it has to know about the groups to plan several steps.
    plan: Option<Groups<S, F>>,
    memory: WalkState<S, F>,
}

/// The groups of a gait, for a plan.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Groups<S: Scalar, const F: usize> {
    /// How many points are in each one.
    sizes: [S; F],
    /// Where the middle of each is if the robot stands, from its center of mass, with x ahead.
    homes: [Vector2<S>; F],
    /// Which feet could hit each other.
    pairs: [[Option<Pair<S>>; PAIRS]; F],
}

impl<S: Real, const N: usize, const F: usize> Walk<S, N, F> {
    /// `standing` is how it stands at rest: upright, and with all feet on the ground.
    ///
    /// # Panics
    ///
    /// If a number of the gait is not finite and above 0, if `hurry` is more than `seconds`, if there is only one group of feet, if a number between two groups is missing, or if points of one link are in different groups.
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
            hurry,
            lift,
            reach,
            apart,
            calm,
            stiffness,
        } = gait;
        assert!(
            [
                seconds, hurry, lift, reach[0], reach[1], apart, calm, stiffness
            ]
            .iter()
            .all(|x| FloatCore::is_finite(*x) && *x > S::zero())
                && hurry <= seconds,
            "the numbers of a gait must be finite and above 0"
        );
        let groups = gait.groups;
        let count = groups.iter().max().map_or(0, |last| last + 1);
        assert!(
            count > 1 && (0..count).all(|group| groups.contains(&group)),
            "some feet have to stand while others step"
        );
        let same_link = |a: usize, b: usize| feet[a].link == feet[b].link;
        assert!(
            (0..F).all(|a| (0..F).all(|b| !same_link(a, b) || groups[a] == groups[b])),
            "points of one link step together"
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
            load: None,
            plan: None,
            memory: WalkState {
                group: 0,
                since: None,
                stance: Stance::Rests,
                seconds,
                landed: [true; F],
                lost: [S::zero(); F],
                heading: None,
                from: Vector3::zeros(),
                trim: Vector3::zeros(),
                kept: None,
                crouch: S::zero(),
            },
        }
    }

    /// It carries that from now on, until somebody says something else. So it leans back a bit if that is in front of it, and steps to where it does not fall over with it.
    ///
    /// Tell it again in each step, because a load moves. It ignores a load that makes no sense.
    pub fn carry(&mut self, load: Option<Load<S>>) {
        self.load = load.filter(|load| {
            FloatCore::is_finite(load.mass)
                && load.mass > S::zero()
                && all_finite(&load.place)
                && all_finite(&load.moving)
        });
    }

    /// It plans its next three steps together, instead of only the next one. That helps a humanoid a bit after hard shoves. On a small chip, a step takes 1.5 times as long, and up to twice as long at worst.
    #[must_use]
    pub fn with_plan(mut self) -> Self {
        self.plan = Some(self.known_groups());
        self
    }

    /// What a plan has to know about the groups.
    fn known_groups(&self) -> Groups<S, F> {
        let groups = &self.gait.groups;
        let mut sizes = [S::zero(); F];
        for group in groups {
            sizes[*group] += S::one();
        }
        let homes = self.middles(&self.homes);
        let mut pairs = [[None; PAIRS]; F];
        // Each link once. All of its points move together.
        let is_first = |f: usize| !(0..f).any(|other| self.is_together(f, other));
        for f in (0..F).filter(|f| is_first(*f)) {
            for other in (0..F).filter(|other| is_first(*other) && groups[*other] != groups[f]) {
                let way = (self.foot(&self.homes, f) - self.foot(&self.homes, other)).xy();
                let side = way.normalize();
                let usual = (homes[groups[f]] - homes[groups[other]]).dot(&side);
                let room = way.norm() - self.gait.apart;
                let mut pair = Some((
                    Pair {
                        other: groups[other],
                        side,
                        least: usual - room,
                    },
                    room,
                ));
                // Those that have the least room come first, and the last ones drop out.
                for place in &mut pairs[groups[f]] {
                    let is_closer = match (&pair, &place) {
                        (Some((_, room)), Some((_, its))) => room < its,
                        (Some(_), None) => true,
                        _ => false,
                    };
                    if is_closer {
                        core::mem::swap(&mut pair, place);
                    }
                }
            }
        }
        Groups {
            sizes,
            homes,
            pairs: pairs.map(|its| its.map(|pair| pair.map(|(pair, _)| pair))),
        }
    }

    /// Where the middle of each group is.
    fn middles(&self, places: &[Vector3<S>; F]) -> [Vector2<S>; F] {
        let count = self.count();
        core::array::from_fn(|group| {
            if group < count {
                middle(places, |f| self.gait.groups[f] == group).xy()
            } else {
                Vector2::zeros()
            }
        })
    }

    /// The next steps.
    fn ahead(
        &self,
        now: &Now<S, F>,
        groups: &Groups<S, F>,
        group: usize,
        left: S,
    ) -> Option<Planned<S>> {
        Situation {
            center: now.center.xy(),
            rest: now.rest.xy(),
            fall: now.fall,
            group,
            left,
            seconds: self.gait.seconds,
            count: self.count(),
            sizes: &groups.sizes,
            places: &self.middles(&now.places),
            homes: &groups.homes,
            heading: now.heading,
            turning: now.turning,
            moving: now.own.xy(),
            reach: self.gait.reach,
            pairs: &groups.pairs,
            time: None,
            ankle: [S::zero(); 2],
        }
        .solve()
    }

    /// Lets somebody choose where the feet of a group land, which have been in the air for `since` s.
    fn choose(
        &self,
        planner: &mut impl Planner<S, F>,
        ground: &impl Terrain<S>,
        now: &Now<S, F>,
        since: S,
        memory: &WalkState<S, F>,
    ) -> Option<(Planned<S>, Kept<S>)> {
        let groups = self.known_groups();
        let (group, seconds) = (memory.group, self.gait.seconds);
        // It starts from the usual time again and again, and not from what it chose last. Otherwise, a bit shorter each time would cost nothing.
        let left = FloatCore::max(seconds - since, real(DECIDED));
        let least = FloatCore::max(self.gait.hurry - since, self.needs(now, memory));
        let mut situation = Situation {
            center: now.center.xy(),
            rest: now.rest.xy(),
            fall: now.fall,
            group,
            left,
            seconds,
            count: self.count(),
            sizes: &groups.sizes,
            places: &self.middles(&now.places),
            homes: &groups.homes,
            heading: now.heading,
            turning: now.turning,
            moving: now.own.xy(),
            reach: self.gait.reach,
            pairs: &groups.pairs,
            // A gait that cannot hurry, such as a trot, does not get longer steps either.
            time: (self.gait.hurry < seconds)
                .then(|| [least, FloatCore::max(least, seconds * real(LONGER) - since)]),
            ankle: self.ankle(|f| self.gait.groups[f] != group),
        };
        // Numbers near 0 keep more digits.
        let origin = situation.center;
        let places = situation.places.map(|place| place - origin);
        situation.rest -= origin;
        situation.center = Vector2::zeros();
        situation.places = &places;
        let expected = situation.solve()?;
        let mut choices = Choices {
            regions: [[None; PIECES]; STEPS],
            kept: memory.kept.map(|kept| kept.place - origin),
            switch: real(SWITCH),
        };
        let mut its = group;
        for (i, regions) in choices.regions.iter_mut().enumerate() {
            let heading = now.heading + now.turning * seconds * real(i as f64);
            *regions = self.regions(ground, its, heading, &(expected.places[i] + origin));
            for region in regions.iter_mut().flatten() {
                region.shift(&-origin);
            }
            its = self.next(its);
        }
        let (mut planned, region) = planner.plan(&situation, &choices)?;
        let spot = region.filter(|_| self.is_one(group)).map(|region| Spot {
            // A map may be off as a whole.
            height: region.height(&planned.places[0])
                + self.drift(ground, &now.places, |f| self.gait.groups[f] != group),
            up: region.up,
        });
        planned.rest += origin;
        for place in &mut planned.places {
            *place += origin;
        }
        let kept = Kept {
            place: planned.places[0],
            rest: planned.rest,
            spot,
            falls: memory.kept.map_or_else(S::zero, |kept| kept.falls),
        };
        let is_fine =
            FloatCore::is_finite(planned.left) && all_finite(&kept.place) && all_finite(&kept.rest);
        is_fine.then_some((planned, kept))
    }

    /// How long the feet in the air need at least for the rest of their way, in s.
    ///
    fn needs(&self, now: &Now<S, F>, memory: &WalkState<S, F>) -> S {
        let its = middle(&now.places, |f| self.gait.groups[f] == memory.group);
        let Some(kept) = memory.kept else {
            return S::zero();
        };
        let ground = kept.spot.map_or_else(
            || middle(&now.places, |f| self.gait.groups[f] != memory.group).z,
            |spot| spot.height,
        );
        let way = kept.place.push(ground) - its;
        if kept.falls > S::zero() {
            // First up, then across, and then down. It would like more time for that, but it also falls over while it takes it.
            self.takes(level(&way).norm()) + kept.falls * self.gait.hurry / self.gait.seconds
        } else {
            self.takes(way.norm())
        }
    }

    /// The least time for so many m from rest to rest, in s. For the longest step, that is the shortest time for one. As fast as a foot speeds up then, a part of the way takes the root of that
    /// part of the time.
    fn takes(&self, way: S) -> S {
        self.pace() * ComplexField::sqrt(way)
    }

    /// The same for 1 m.
    fn pace(&self) -> S {
        let longest = FloatCore::max(self.gait.reach[0], self.gait.reach[1]) * real(2.0);
        self.gait.hurry / ComplexField::sqrt(longest)
    }

    /// Where the middle of a group can land so that each of its feet is on some piece of ground, those that are closest to a place.
    fn regions(
        &self,
        ground: &impl Terrain<S>,
        group: usize,
        heading: S,
        place: &Vector2<S>,
    ) -> [Option<Region<S>>; PIECES] {
        let in_group = |f: &usize| self.gait.groups[*f] == group;
        let middle_of_group = middle(&self.homes, |f| in_group(&f)).xy();
        let turned = about_z(heading);
        let within = FloatCore::max(self.gait.reach[0], self.gait.reach[1]) * real(2.0);
        let mut found = [None; PIECES];
        let mut is_first = true;
        for f in (0..F).filter(in_group) {
            // Each foot once.
            if (0..f).any(|other| self.is_together(f, other)) {
                continue;
            }
            let home = self.foot(&self.homes, f).xy();
            // From the middle of the group to this foot.
            let away = (turned * (home - middle_of_group).push(S::zero())).xy();
            let points = (0..F)
                .filter(|other| self.is_together(f, *other))
                .map(|other| self.homes[other].xy() - home);
            let before = found;
            found = [None; PIECES];
            ground.regions(&(place + away), within, &mut |region| {
                // Far from its edges if there is room for that.
                let far = region.for_foot(&points, heading, real(FAR));
                let mut region = if far.closest(place).is_some() {
                    far
                } else {
                    region.for_foot(&points, heading, real(MARGIN))
                };
                region.shift(&-away);
                if is_first {
                    closest(&mut found, region, place);
                } else {
                    for other in before.iter().flatten() {
                        if let Some(both) = region.and(other) {
                            closest(&mut found, both, place);
                        }
                    }
                }
            });
            is_first = false;
        }
        found
    }

    /// Whether all points of a group are on the same foot.
    fn is_one(&self, group: usize) -> bool {
        let mut its = (0..F).filter(|f| self.gait.groups[*f] == group);
        its.next()
            .is_none_or(|first| its.all(|f| self.is_together(first, f)))
    }

    /// How far from their middle the feet that stand can push, ahead and to the side. Only a single flat foot counts here.
    fn ankle(&self, stands: impl Fn(usize) -> bool) -> [S; 2] {
        let mut its = (0..F).filter(|f| stands(*f));
        let Some(first) = its.next() else {
            return [S::zero(); 2];
        };
        if !its.all(|f| self.is_together(first, f)) {
            return [S::zero(); 2];
        }
        let middle = self.foot(&self.homes, first);
        let far = |axis: usize| {
            (0..F)
                .filter(|f| self.is_together(first, *f))
                .map(|f| FloatCore::abs(self.homes[f][axis] - middle[axis]))
                .fold(S::zero(), FloatCore::max)
        };
        [far(0), far(1)]
    }

    /// How it walks.
    pub const fn gait(&self) -> &Gait<S, F> {
        &self.gait
    }

    fn count(&self) -> usize {
        self.gait.groups.iter().max().map_or(0, |last| last + 1)
    }

    /// The group after this one.
    fn next(&self, group: usize) -> usize {
        (group + 1) % self.count()
    }

    /// The middle of the feet that carry it while this group is in the air, if they are where they should be. From the center of mass, with x ahead.
    fn carrier(&self, group: usize) -> Vector3<S> {
        level(&middle(&self.homes, |f| self.gait.groups[f] != group))
    }

    /// How far the point of rest is from the feet that carry it when this group lifts off, if it steps in place. That is also from the center of mass, with x ahead.
    ///
    /// If a step takes this away from the feet by some `d`, that grows by the factor `growth` until the next one, and then the feet move on by some `s`: `d' = growth * d - s`. The only
    /// way that repeats is the sum of all future steps, each divided by how much it will have grown until then.
    fn sway(&self, group: usize, growth: S) -> Vector3<S> {
        let count = self.count();
        let (mut sum, mut share) = (Vector3::zeros(), S::one());
        for step in group..group + count {
            share /= growth;
            sum += (self.carrier((step + 1) % count) - self.carrier(step % count)) * share;
        }
        sum / (S::one() - share)
    }

    /// Where the feet of a group should land.
    fn landing(&self, now: &Now<S, F>, group: usize, left: S) -> Landing<S, F> {
        if let Some(groups) = &self.plan
            && let Some(planned) = self.ahead(now, groups, group, left)
        {
            let support = middle(&now.places, |f| self.gait.groups[f] != group);
            let place = planned.places[0].push(support.z);
            let its = middle(&self.homes, |f| self.gait.groups[f] == group);
            return Landing {
                goals: self
                    .homes
                    .map(|home| place + now.turned * level(&(home - its))),
                // What is left after all steps, not after the first one: often, the next ones can still do what this one cannot.
                miss: planned.off,
            };
        }
        let Now {
            fall,
            places,
            turned,
            moving,
            ..
        } = now;
        let (groups, seconds) = (&self.gait.groups, self.gait.seconds);
        let support = middle(places, |f| groups[f] != group);
        let growth = fall.growth(seconds);
        let next = self.next(group);
        // Where it would come to rest when they land, and a bit short of that. That is where the middle of the next feet to carry it should be.
        let rest = support + (now.rest - support) * fall.growth(left);
        let goal = rest - fall.short(moving, seconds) - turned * self.sway(next, growth);
        // The feet are around the center of the robot. If there are more than two groups, it goes on while they stand, so each lands further ahead.
        let more = real::<S>((self.count() - 2) as f64 * 0.5);
        let goal = goal - turned * self.carrier(next) + moving * (seconds * more);
        let below = level(&(now.center + now.speed * left));
        // Not farther than the legs reach.
        let far = level(&goal) - below;
        let [ahead, aside] = self.gait.reach;
        let seen = turned.inverse() * far;
        let part = Vector2::new(seen.x / ahead, seen.y / aside).norm();
        let reached = far / FloatCore::max(part, S::one());
        let mut miss = (far - reached).norm();
        let mut goals = self.homes.map(|home| {
            let place = below + reached + turned * home;
            Vector3::new(place.x, place.y, support.z)
        });
        for f in (0..F).filter(|f| groups[*f] == group) {
            // Each link once. All of its points move together.
            if (0..f).any(|other| self.is_together(f, other)) {
                continue;
            }
            let (home, mut goal) = (self.foot(&self.homes, f), self.foot(&goals, f));
            // And not onto another foot, or beyond it.
            let before = goal;
            for other in (0..F).filter(|other| groups[*other] != group) {
                let side = turned * level(&(home - self.foot(&self.homes, other))).normalize();
                let gap = (goal - self.foot(places, other)).dot(&side);
                goal += side * FloatCore::max(self.gait.apart - gap, S::zero());
            }
            let shift = goal - before;
            miss = FloatCore::max(miss, shift.norm());
            for (other, goal) in goals.iter_mut().enumerate() {
                if self.is_together(f, other) {
                    *goal += shift;
                }
            }
        }
        Landing { goals, miss }
    }

    /// How much higher the feet that stand are than somebody says who knows the pieces of ground. A corner of a foot may be beyond an edge, but its middle is not.
    fn drift(
        &self,
        ground: &impl Terrain<S>,
        places: &[Vector3<S>; F],
        counts: impl Fn(usize) -> bool,
    ) -> S {
        let middles: [_; F] = core::array::from_fn(|f| self.foot(places, f));
        offset(&Flat(ground), &middles, counts)
    }

    /// Whether two points are on the same foot.
    fn is_together(&self, a: usize, b: usize) -> bool {
        self.feet[a].link == self.feet[b].link
    }

    /// The middle of the foot that has this point.
    fn foot(&self, places: &[Vector3<S>; F], point: usize) -> Vector3<S> {
        middle(places, |f| self.is_together(point, f))
    }
}

/// Where feet should land.
struct Landing<S, const F: usize> {
    /// For each one, if it is one of those that step.
    goals: [Vector3<S>; F],
    /// How far that is from where they would have to, in m. 0 if they can get there.
    miss: S,
}

/// Where a robot is and how it falls, seen from above.
struct Now<S, const F: usize> {
    /// Its center of mass, and how fast that moves.
    center: Vector3<S>,
    speed: Vector3<S>,
    /// Where it would come to rest.
    rest: Vector3<S>,
    fall: Falling<S>,
    places: [Vector3<S>; F],
    /// From x ahead to the axes of the room, when the feet land.
    turned: UnitQuaternion<S>,
    /// How fast it should go.
    moving: Vector3<S>,
    /// The same as seen by the robot, how far it will have turned to the left, and how fast it turns.
    own: Vector3<S>,
    heading: S,
    turning: S,
}

impl<S: Real, const N: usize, const F: usize> Controller for Walk<S, N, F> {
    type Scalar = S;
    type Input = Seen<S, N, F>;
    type Output = Aim<S, N, F>;
    type State = WalkState<S, F>;

    /// On ground that nobody knows. See [`step_on`](Self::step_on).
    fn step(&mut self, seen: &Seen<S, N, F>, time: Elapsed<S>) -> Option<Aim<S, N, F>> {
        self.step_on(seen, &Unknown, time)
    }

    fn state(&self) -> WalkState<S, F> {
        self.memory
    }

    fn restore(&mut self, state: WalkState<S, F>) {
        self.memory = state;
    }
}

impl<S: Real, const N: usize, const F: usize> Walk<S, N, F> {
    /// The same as [`Controller::step`], but it knows something about the ground. `None` if a number makes no sense.
    pub fn step_on(
        &mut self,
        seen: &Seen<S, N, F>,
        ground: &impl Terrain<S>,
        time: Elapsed<S>,
    ) -> Option<Aim<S, N, F>> {
        self.go(seen, ground, None::<&mut Exact>, time)
    }

    /// The same as [`step_on`](Self::step_on), but somebody chooses where to step, so that feet land on flat pieces of ground and not on edges. The ground has to know its
    /// [`regions`](Terrain::regions). It also plans when to step, and how to push with flat feet on the way.
    pub fn step_by(
        &mut self,
        seen: &Seen<S, N, F>,
        ground: &impl Terrain<S>,
        planner: &mut impl Planner<S, F>,
        time: Elapsed<S>,
    ) -> Option<Aim<S, N, F>> {
        self.go(seen, ground, Some(planner), time)
    }

    fn go(
        &mut self,
        seen: &Seen<S, N, F>,
        ground: &impl Terrain<S>,
        planner: Option<&mut impl Planner<S, F>>,
        time: Elapsed<S>,
    ) -> Option<Aim<S, N, F>> {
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
        let mut center = robot.center_of_mass(state);
        let mut speed = robot.momentum(state)[0] / robot.total_mass();
        if let Some(load) = self.load {
            // Both together are what must not fall over.
            let part = load.mass / (load.mass + robot.total_mass());
            center += (load.place - center) * part;
            speed += (load.moving - speed) * part;
        }
        let gravity = robot.tree().gravity().norm();

        let ahead =
            memory.heading.unwrap_or_else(|| heading(&state.pose)) + wish.turning * time.since_last;
        memory.heading = Some(ahead);
        let turn = about_z(ahead);
        // As the robot sees it. In a curve, the room turns away below that.
        let own = Vector3::new(wish.moving.x, wish.moving.y, S::zero());
        let moving = turn * own;
        let goes = own.norm() > S::zero() || wish.turning != S::zero();

        let places = feet.map(|(place, _)| place);
        // Those in the air come down.
        if let Some(since) = memory.since.as_mut() {
            *since += time.since_last;
            // At first, they may still touch the ground.
            if *since > memory.seconds * real(0.5) {
                let has_time = *since < memory.seconds;
                for f in 0..F {
                    // The toes may scrape over the edge of a stair on the way. If a foot is free again and there is still time, it goes on.
                    let is_free = has_time
                        && self.gait.groups[f] == memory.group
                        && !(0..F).any(|other| self.is_together(f, other) && touching[other]);
                    memory.landed[f] = touching[f] || memory.landed[f] && !is_free;
                }
            }
        }
        let (seconds, groups) = (self.gait.seconds, &self.gait.groups);
        let carries = |memory: &WalkState<S, F>, f: usize| {
            memory.since.is_none() || groups[f] != memory.group
        };
        let rises = |memory: &WalkState<S, F>| {
            let spot = memory.kept?.spot?;
            Some(rise(
                &middle(&places, |f| carries(memory, f)),
                &memory.kept?.place.push(spot.height),
            ))
        };
        let slope = rises(&memory).unwrap_or_else(|| self.slope(ground, &center, &turn));
        // How far the center is above the ground, along the slope.
        let above = |support: &Vector3<S>| center.z - support.z - slope.dot(&(center - support));
        let now = |memory: &WalkState<S, F>, later: S| {
            let support = middle(&places, |f| carries(memory, f));
            let height = FloatCore::max(above(&support), self.height * real(0.3));
            let fall = Falling {
                rate: ComplexField::sqrt(gravity / height),
            };
            let heading = ahead + wish.turning * (later + seconds * real(0.5));
            let turned = about_z(heading);
            Now {
                center,
                speed: level(&speed),
                rest: level(&fall.rest(&center, &speed)),
                fall,
                places,
                turned,
                moving: turned * (own + memory.trim),
                own: own + memory.trim,
                heading,
                turning: wish.turning,
            }
        };
        // The next ones go, or it stands still.
        // It keeps the beat: feet that land early wait, so that it is where it expected to be.
        // A flat foot has landed if it touches the ground with some of its points for a while. On rough ground, the others may never do.
        let is_late = memory
            .since
            .is_none_or(|since| since >= memory.seconds * real(1.25));
        let has_landed = memory.since.is_none_or(|since| since >= memory.seconds)
            && (0..F).all(|f| {
                memory.landed[f]
                    || is_late && (0..F).any(|g| self.is_together(f, g) && memory.landed[g])
            });
        // Where it leans to, if it stands.
        let all = middle(&places, |_| true);
        let mut goal = level(&all);
        if has_landed {
            let now = now(&memory, seconds);
            let growth = now.fall.growth(seconds);
            let next = if memory.since.is_some() {
                self.next(memory.group)
            } else {
                memory.group
            };
            let is_close = |x: Vector3<S>| level(&x).norm() < self.gait.calm;
            let is_home = (0..F).all(|f| {
                is_close(places[f] - all - turn * (self.homes[f] - middle(&self.homes, |_| true)))
            });
            // It may still sway from the last step.
            let usual = turn
                * (self.carrier(next) + self.sway(next, growth)
                    - level(&middle(&self.homes, |_| true)));
            let is_between = (within(&places, &now.rest, |_| true) - now.rest).norm() < real(1e-3);
            let is_calm = is_close(now.rest - goal);
            let is_usual = is_close(now.rest - goal - usual);
            let can_wait = match memory.stance {
                Stance::Settles => is_between,
                _ => false,
            };
            let stays =
                !goes && is_home && (is_calm || can_wait || memory.since.is_some() && is_usual);
            if stays {
                memory.stance = if is_calm {
                    Stance::Rests
                } else {
                    Stance::Settles
                };
                memory.group = next;
                memory.since = None;
            } else {
                // From rest, any group may go first.
                let mut group = next;
                let mut miss = self.landing(&now, next, seconds).miss;
                if memory.since.is_none() {
                    for other in 0..self.count() {
                        let its = self.landing(&now, other, seconds).miss;
                        if its < miss - self.gait.calm {
                            (group, miss) = (other, its);
                        }
                    }
                }
                if memory.stance == Stance::Leans {
                    group = memory.group;
                }
                // If it sways while it walks, it has to begin with that.
                let sway = turn * self.sway(group, growth);
                let start = level(&middle(&places, |f| groups[f] != group))
                    + sway
                    + now.fall.short(&moving, seconds);
                let can_lean = memory.since.is_none()
                    && !is_close(sway)
                    && !is_close(now.rest - start)
                    && is_between;
                if can_lean {
                    memory.group = group;
                    memory.stance = Stance::Leans;
                    goal = start;
                } else {
                    if let Some(since) = memory.since {
                        let went: Vector3<S> = level(&(center - memory.from)) / since;
                        // While it gets faster or somebody pushes it, a lot is missing, and that says little about the ground.
                        let then = about_z(ahead - wish.turning * since * real::<S>(0.5));
                        let missing = no_longer(&(own - then.inverse() * went), real(UNUSUAL));
                        memory.trim =
                            no_longer(&(memory.trim + missing * real::<S>(LEARN)), real(TRIM));
                    } else {
                        memory.trim = Vector3::zeros();
                    }
                    memory.group = group;
                    memory.stance = Stance::Settles;
                    memory.from = center;
                    memory.seconds = seconds;
                    memory.since = Some(S::zero());
                    memory.landed = groups.map(|its| its != group);
                    memory.kept = None;
                }
            }
        }

        let mut steps = places.map(|place| {
            let up = ground
                .spot(&place.xy())
                .map_or_else(Vector3::z, |spot| spot.up);
            Step::Stands(up)
        });
        let left =
            |memory: &WalkState<S, F>, since: S| FloatCore::max(memory.seconds - since, S::zero());
        // Where the feet in the air should land. If a step would be too long, it has to come earlier. But not at once, because a foot needs some time to get there.
        let mut landing = None;
        if let (Some(planner), Some(since)) = (planner, memory.since) {
            let left = left(&memory, since);
            if left > real(DECIDED) {
                let its = self.choose(planner, ground, &now(&memory, left), since, &memory);
                if let Some((planned, kept)) = its {
                    memory.seconds = since + planned.left;
                    memory.kept = Some(kept);
                }
            }
        }
        while let Some(since) = memory.since {
            if memory.kept.is_some() {
                break;
            }
            let left = left(&memory, since);
            let its = self.landing(&now(&memory, left), memory.group, left);
            let sooner = memory.seconds - seconds * real(HURRY);
            if its.miss <= self.gait.calm
                || sooner <= FloatCore::max(self.gait.hurry, since + seconds * real(HURRY))
            {
                landing = Some(its);
                break;
            }
            memory.seconds = sooner;
        }
        let left = memory.since.map_or(seconds, |since| left(&memory, since));
        let now = now(&memory, left);
        let support = middle(&places, |f| carries(&memory, f));
        if let (Some(since), Some(kept)) = (memory.since, memory.kept) {
            // It knows the pieces of ground, and those have sharp edges.
            let ground = &Flat(ground);
            let off = self.drift(ground, &places, |f| carries(&memory, f));
            let height = |place: &Vector3<S>| Some(ground.spot(&place.xy())?.height + off);
            let its = middle(&self.homes, |f| groups[f] == memory.group);
            let goals = self
                .homes
                .map(|home| kept.place.push(support.z) + now.turned * level(&(home - its)));
            let goals = match kept.spot {
                // One foot lies flat on that piece of ground.
                Some(Spot { height, up }) => goals.map(|goal| {
                    let away = goal.xy() - kept.place;
                    kept.place.push(height) + away.push(-away.dot(&up.xy()) / up.z)
                }),
                None => self.laid(&goals, ground, height),
            };
            let falls = self.send(&mut steps, &feet, &goals, (ground, off), since, &memory);
            memory.kept = Some(Kept { falls, ..kept });
            // Where it will be at rest when they land says where that has to be now.
            goal = level(&support)
                + (kept.rest.push(S::zero()) - level(&support))
                    / now
                        .fall
                        .growth(FloatCore::max(memory.seconds - since, S::zero()));
        } else if let (Some(since), Some(Landing { goals, .. })) = (memory.since, landing) {
            // It does not ask for `Terrain::safe` places here. A foot that moves to the next stair at the last moment brings the robot out of balance, so the choice belongs into a plan: `step_by`.
            let off = offset(ground, &places, |f| carries(&memory, f));
            let height = |place: &Vector3<S>| Some(ground.spot(&place.xy())?.height + off);
            let goals = self.laid(&goals, ground, height);
            self.send(&mut steps, &feet, &goals, (ground, off), since, &memory);
            // When this step began, this is where the point of rest should have been, and so it should be here now.
            let growth = now.fall.growth(seconds);
            let start = turn * self.sway(memory.group, growth)
                + now.fall.short(&(turn * (own + memory.trim)), seconds);
            goal = level(&support) + start * now.fall.growth(FloatCore::min(since, seconds));
        }
        // It moves the point of rest to the goal by pushing beyond it, as far as its feet allow.
        let quick = ComplexField::sqrt(self.gait.stiffness);
        let mut push = now.rest - level(&support);
        push += (now.rest - goal) * (quick / now.fall.rate);
        if memory.since.is_some() {
            // The point of rest goes away from the feet anyway, as it should.
            push = (now.rest - goal) * (S::one() + quick / now.fall.rate);
        }
        let push = within(&places, &(level(&support) + push), |f| carries(&memory, f));
        let pull = (level(&center) - push) * (now.fall.rate * now.fall.rate);
        let (spring, damper) = (self.gait.stiffness, quick * real(2.0));

        // A foot that lost the ground, such as at an edge, cannot push. It goes on down until there is some again.
        // One corner of a flat foot may well be in the air, or just not carry anything.
        for f in 0..F {
            let touches = (0..F).any(|other| self.is_together(f, other) && touching[other]);
            memory.lost[f] = if touches {
                S::zero()
            } else {
                memory.lost[f] + time.since_last
            };
            if memory.lost[f] >= real(LOST) && matches!(steps[f], Step::Stands(_)) {
                let down = Vector3::z() * -real::<S>(SEEK);
                steps[f] = Step::Swings((down - feet[f].1) / real::<S>(LEAST));
            }
        }

        let upright = Pose {
            place: state.pose.place,
            turn: turned(&(Vector3::z() * ahead)),
        };
        let off = upright.minus(&state.pose);
        let speeds = &state.speeds;
        // About its own axes.
        let wanted = state.pose.turn.inverse() * (Vector3::z() * wish.turning);
        // If its feet are far to one side, its legs would have to be longer, so it goes down a bit, as on an arc.
        let stretch = (0..F)
            .filter(|f| carries(&memory, *f))
            .map(|f| level(&(places[f] - center - turn * self.homes[f])).norm_squared())
            .fold(S::zero(), FloatCore::max);
        // The same for a leg that is on another stair than the next one: both are longest when the base is between them.
        let rises_by = |memory: &WalkState<S, F>| Some(memory.kept?.spot?.height - support.z);
        let crouch = rises_by(&memory).map_or_else(S::zero, |by| FloatCore::abs(by)) * real(0.5);
        let part = FloatCore::min(time.since_last / (seconds * real(0.5)), S::one());
        memory.crouch += (crouch - memory.crouch) * part;
        let height = self.height - stretch / (self.height * real(2.0)) - memory.crouch;
        // The base goes along the slope, at the same height above it. If it knows where it steps, that goes from foot to foot, so that it does not have to jump onto a stair.
        let slope = rises(&memory).unwrap_or(slope);
        let level_there = support.z + slope.dot(&(state.pose.place - support));
        let up = slope.dot(&pull)
            + (height - (state.pose.place.z - level_there)) * spring
            + (slope.dot(&speeds.moving) - speeds.moving.z) * damper;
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

    /// How much the ground rises along both axes of the room, over as much of it as its legs reach. So steps of a stair are a slope. 0 where nobody knows.
    fn slope(
        &self,
        ground: &impl Terrain<S>,
        center: &Vector3<S>,
        turn: &UnitQuaternion<S>,
    ) -> Vector3<S> {
        let mut slope = Vector3::zeros();
        for (axis, reach) in [Vector3::x(), Vector3::y()]
            .into_iter()
            .zip(self.gait.reach)
        {
            let way = turn * axis;
            let height = |far: S| Some(ground.spot(&(center + way * far).xy())?.height);
            if let (Some(front), Some(back)) = (height(reach), height(-reach)) {
                slope += way * ((front - back) / (reach * real(2.0)));
            }
        }
        slope
    }

    /// The feet in the air go to their goals, over what is in their way.
    fn send(
        &self,
        steps: &mut [Step<S>; F],
        feet: &[(Vector3<S>, Vector3<S>); F],
        goals: &[Vector3<S>; F],
        (ground, off): (&impl Terrain<S>, S),
        since: S,
        memory: &WalkState<S, F>,
    ) -> S {
        let height = |place: &Vector3<S>| Some(ground.spot(&place.xy())?.height + off);
        let mut most = S::zero();
        for (f, step) in steps.iter_mut().enumerate() {
            if !memory.landed[f] {
                let edge = (0..F)
                    .filter(|other| self.is_together(f, *other))
                    .filter_map(|other| edge(height, &feet[other].0, &goals[other]))
                    .reduce(FloatCore::max);
                // If somebody chose its place, a foot takes its time for a stair, and the plan knows about that. Otherwise, it has to be there in time.
                let pace = memory.kept.map(|_| self.pace());
                // Not faster than usual. The feet that stand would lose their weight.
                let falls = edge.map(|edge| {
                    if pace.is_none() {
                        return S::zero();
                    }
                    let low = FloatCore::max(edge, goals[f].z) + self.gait.lift * real::<S>(CLOSE);
                    self.takes(low - goals[f].z) * self.gait.seconds / self.gait.hurry
                });
                // If a part of it is below some ground, it goes up first. Otherwise, its toe gets stuck at the next stair.
                let under = (0..F)
                    .filter(|other| pace.is_some() && self.is_together(f, *other))
                    .filter_map(|other| under(ground, off, &feet[other].0))
                    .reduce(FloatCore::max);
                let rises = under.map_or_else(S::zero, |high| {
                    self.takes(high) * self.gait.seconds / self.gait.hurry
                });
                most = FloatCore::max(most, falls.unwrap_or_else(S::zero) + rises);
                let times = [since, memory.seconds];
                *step = Step::Swings(swing(
                    &feet[f],
                    &goals[f],
                    under.is_some(),
                    edge.zip(falls),
                    self.gait.lift,
                    pace,
                    times,
                ));
            }
        }
        most
    }

    /// Lays each foot onto the ground, where somebody knows it. A flat foot turns with the ground in its middle, and rests on what is highest below it. So it stays flat on the edge of a stair.
    fn laid(
        &self,
        goals: &[Vector3<S>; F],
        ground: &impl Terrain<S>,
        height: impl Fn(&Vector3<S>) -> Option<S>,
    ) -> [Vector3<S>; F] {
        core::array::from_fn(|f| {
            let middle = self.foot(goals, f);
            let up = ground
                .spot(&middle.xy())
                .map_or_else(Vector3::z, |spot| spot.up);
            // How high each point is above the middle, if the foot lies on the ground.
            let above = |point: &Vector3<S>| -level(&(point - middle)).dot(&up) / up.z;
            let highest = (0..F)
                .filter(|other| self.is_together(f, *other))
                .filter_map(|other| Some(height(&goals[other])? - above(&goals[other])))
                .reduce(FloatCore::max);
            let mut goal = goals[f];
            goal.z = highest.map_or(goal.z, |highest| highest + above(&goal));
            goal
        })
    }
}

/// Keeps those that are closest to a place, if there is any place in them.
fn closest<S: Real>(
    found: &mut [Option<Region<S>>; PIECES],
    region: Region<S>,
    place: &Vector2<S>,
) {
    let far = |region: &Option<Region<S>>| {
        let its = region.and_then(|region| region.closest(place));
        its.map_or_else(<S as FloatCore>::infinity, |its| {
            (its - place).norm_squared()
        })
    };
    let mut region = Some(region);
    for its in found {
        if far(&region) < far(its) {
            core::mem::swap(its, &mut region);
        }
    }
}

/// How a foot speeds up on its way to a goal on the ground.
///
/// In each direction, that is what brings it there in time and at rest with the least effort, from wherever it is. So it needs no path that it has to stay on, and
/// the goal may move. If something is in its way, `edge` says how high that is, and how long it takes to come down behind it.
/// If it `waits`, it only goes up.
/// If there is a `pace`, it never goes 1 m faster than in so many s, and shorter ways as much slower as if it always sped up in the same way. So it may land late.
pub(crate) fn swing<S: Real>(
    (place, speed): &(Vector3<S>, Vector3<S>),
    goal: &Vector3<S>,
    waits: bool,
    edge: Option<(S, S)>,
    lift: S,
    pace: Option<S>,
    [since, seconds]: [S; 2],
) -> Vector3<S> {
    let least = real(LEAST);
    let gentle = |goal: S, place: S, speed: S, left: S| {
        let left = FloatCore::max(left, least);
        ((goal - place) * real(6.0) / left - speed * real(4.0)) / left
    };
    // The least time for so many m.
    let takes = |far: S| pace.map_or_else(S::zero, |pace| pace * ComplexField::sqrt(far));
    let is_blocked = edge.is_some();
    let close = if pace.is_some() {
        lift * real(CLOSE)
    } else {
        lift
    };
    let left = seconds - since;
    let half = seconds * real(0.5);
    // Over what is in its way, and not down before it is beyond that. So it has to get there earlier, because it needs some time to come down.
    let (edge, falls) = edge.map_or_else(
        || (goal.z, S::zero()),
        |(edge, falls)| (FloatCore::max(edge, goal.z), falls),
    );
    let across = left - falls;
    let far = Vector2::new(goal.x - place.x, goal.y - place.y).norm();
    // If it is late, it lands late.
    let across = FloatCore::max(across, takes(far));
    let up = if since < half {
        gentle(edge + lift, place.z, speed.z, left - half)
    } else if is_blocked && across > least {
        gentle(edge + close, place.z, speed.z, across)
    } else if left > S::zero() || pace.is_some() && place.z > goal.z + real(BUMP) {
        let far = FloatCore::max(place.z - goal.z, S::zero());
        let left = FloatCore::max(left, takes(far));
        gentle(goal.z, place.z, speed.z, left)
    } else {
        // There should be some ground here. If there is, it presses harder and harder, until somebody notices.
        (-real::<S>(SEEK) * (S::one() - left / least) - speed.z) / least
    };
    // Close to an edge, that is 4 cm from here.
    let (goal, across) = if waits {
        (place, takes(real(0.04)))
    } else {
        (goal, across)
    };
    Vector3::new(
        gentle(goal.x, place.x, speed.x, across),
        gentle(goal.y, place.y, speed.y, across),
        up,
    )
}

/// How much higher a part of a foot has to go until it is above all pieces of ground there, except for the one that it stands on. `None` if it is. All pieces are higher by `off` than somebody says.
///
/// A foot that stands close to the next stair may be a bit below it already, as far as the robot knows.
fn under<S: Real>(ground: &impl Terrain<S>, off: S, place: &Vector3<S>) -> Option<S> {
    let mut most = None;
    ground.regions(&place.xy(), S::zero(), &mut |region| {
        let above = region.height(&place.xy()) + off + real(BUMP) - place.z;
        let is_other = above > real(OTHER) || most.is_some();
        if region.beyond(&place.xy()) <= S::zero() && is_other && above > S::zero() {
            most = Some(most.map_or(above, |most| FloatCore::max(most, above)));
        }
    });
    most
}

/// How much a straight line from one place to another rises along both axes of the room.
fn rise<S: Real>(from: &Vector3<S>, to: &Vector3<S>) -> Vector3<S> {
    let way = to - from;
    let far = level(&way).norm_squared();
    if far > S::zero() {
        level(&way) * (way.z / far)
    } else {
        Vector3::zeros()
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

/// How high the ground is where it is in the way of a foot, if somebody knows: between the foot and its goal, and higher than a slope from one to the other, such as the edge of a stair.
fn edge<S: Real>(
    height: impl Fn(&Vector3<S>) -> Option<S>,
    from: &Vector3<S>,
    to: &Vector3<S>,
) -> Option<S> {
    let begins = height(from)?;
    (1..LOOKS)
        .filter_map(|i| {
            let part = real::<S>(i as f64 / LOOKS as f64);
            let its = height(&(from + (to - from) * part))?;
            (its > begins + (to.z - begins) * part + real(BUMP)).then_some(its)
        })
        .reduce(FloatCore::max)
}

/// The same ground, but its flat pieces say how high it is, and the highest one counts. Elsewhere, somebody may only know a plane that is close to several stairs. Between two pieces, there is often a
/// strip that belongs to neither of them, so they are a bit larger here.
struct Flat<'a, T>(&'a T);

impl<S: Real, T: Terrain<S>> Terrain<S> for Flat<'_, T> {
    fn regions(&self, place: &Vector2<S>, within: S, tell: &mut dyn FnMut(Region<S>)) {
        self.0.regions(place, within, tell);
    }

    fn spot(&self, place: &Vector2<S>) -> Option<Spot<S>> {
        let mut highest: Option<Spot<S>> = None;
        self.0.regions(place, real(STRIP), &mut |region| {
            let height = region.height(place);
            if region.beyond(place) <= real(STRIP) && highest.is_none_or(|its| height > its.height)
            {
                highest = Some(Spot {
                    height,
                    up: region.up,
                });
            }
        });
        highest.or_else(|| self.0.spot(place))
    }
}

/// How much higher the feet that stand are than somebody says. What nobody knows does not count.
///
/// A map may be off as a whole, or the ground gives way below the feet. Then the next place is off as much.
fn offset<S: Real, const F: usize>(
    ground: &impl Terrain<S>,
    places: &[Vector3<S>; F],
    counts: impl Fn(usize) -> bool,
) -> S {
    let (mut sum, mut count) = (S::zero(), S::zero());
    for (_, place) in places.iter().enumerate().filter(|(f, _)| counts(*f)) {
        if let Some(spot) = ground.spot(&place.xy()) {
            sum += place.z - spot.height;
            count += S::one();
        }
    }
    sum / FloatCore::max(count, S::one())
}

/// The point closest to this one that is between some places, all seen from above. (A projection onto their convex hull.)
fn within<S: Real, const F: usize>(
    places: &[Vector3<S>; F],
    point: &Vector3<S>,
    counts: impl Fn(usize) -> bool,
) -> Vector3<S> {
    let point = level(point);
    let all = || (0..F).filter(|f| counts(*f));
    let (mut best, mut least) = (point, <S as FloatCore>::infinity());
    for a in all() {
        for b in all().filter(|b| *b <= a) {
            // The border is made of lines between two of the places. All other such lines are inside, so if the point is outside, they are not closer.
            let (from, way) = (level(&places[a]), level(&(places[b] - places[a])));
            let length = FloatCore::max(way.norm_squared(), S::min_positive_value());
            let part = way.dot(&(point - from)) / length;
            let close = from + way * FloatCore::max(FloatCore::min(part, S::one()), S::zero());
            let off = (point - close).norm_squared();
            if off < least {
                (best, least) = (close, off);
            }
        }
    }
    // It is outside if, seen from there, all places are on the other side.
    let way = point - best;
    if all().all(|f| way.dot(&(level(&places[f]) - best)) <= way.norm_squared() * real(1e-3)) {
        best
    } else {
        point
    }
}

/// The same direction, but not longer than this.
fn no_longer<S: Real>(x: &Vector3<S>, most: S) -> Vector3<S> {
    x * (most / FloatCore::max(x.norm(), most))
}

fn level<S: Real>(x: &Vector3<S>) -> Vector3<S> {
    Vector3::new(x.x, x.y, S::zero())
}

/// Where its x axis points, seen from above.
pub(crate) fn heading<S: Real>(pose: &Pose<S>) -> S {
    let ahead = pose.turn * Vector3::x();
    RealField::atan2(ahead.y, ahead.x)
}

fn about_z<S: Real>(angle: S) -> UnitQuaternion<S> {
    turned(&(Vector3::z() * angle))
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
            let goal = fall.rest(&away, &speed) * fall.growth(seconds) - fall.short(&wish, seconds);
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

    /// Lets a foot go by 0.3 m in 0.3 s over some ground, with 5 cm to spare. Says how close to the ground it came on the way, from 2 cm after the start to 2 cm before the end, and where it ended.
    /// If it `takes` its time, somebody planned the step.
    fn swung(height: impl Fn(f64) -> f64, takes: bool) -> (f64, Vector3<f64>) {
        let goal = Vector3::new(0.3, 0.0, height(0.3));
        let (mut place, mut speed) = (Vector3::new(0.0, 0.0, height(0.0)), Vector3::zeros());
        let (dt, mut least) = (0.001, f64::INFINITY);
        for i in 0..300 {
            let edge = edge(|place| Some(height(place.x)), &place, &goal);
            let time = f64::from(i) * dt;
            let pace = 0.15 / 0.6_f64.sqrt();
            let falls = |edge: f64| pace * (edge.max(goal.z) + 0.02 - goal.z).sqrt();
            let edge = edge.map(|edge| (edge, if takes { falls(edge) } else { 0.0 }));
            let pace = takes.then_some(pace);
            speed += swing(&(place, speed), &goal, false, edge, 0.05, pace, [time, 0.3]) * dt;
            place += speed * dt;
            if place.x > 0.02 && place.x < 0.28 {
                least = least.min(place.z - height(place.x));
            }
        }
        (least, place)
    }

    #[test]
    fn a_foot_clears_edges() {
        // Level ground, slopes, and stairs up and down with their edges somewhere on the way.
        for takes in [false, true] {
            for steep in [0.0, 0.2, -0.2] {
                let (least, end) = swung(|x| x * steep, takes);
                assert!(least > 0.0 && (end.z - 0.3 * steep).abs() < 0.005, "{end}");
            }
            for (rise, at) in [(0.1, 0.15), (0.1, 0.2), (-0.1, 0.1), (-0.1, 0.24)] {
                let (least, end) = swung(|x| if x > at { rise } else { 0.0 }, takes);
                assert!(least > 0.0, "{rise} m at {at} m: {least} m");
                assert!(
                    (end.x - 0.3).abs() < 0.005 && (end.z - rise).abs() < 0.02,
                    "{end}"
                );
            }
        }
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
    fn a_push_stays_between_the_feet() {
        let at = |x: f64, y: f64| Vector3::new(x, y, 0.3);
        // A square, and a point in its middle that is never the closest one.
        let square = [
            at(1.0, 1.0),
            at(-1.0, 1.0),
            at(0.1, 0.0),
            at(1.0, -1.0),
            at(-1.0, -1.0),
        ];
        for (point, close) in [
            ([0.5, -0.2], [0.5, -0.2]),
            ([3.0, 0.4], [1.0, 0.4]),
            ([-2.0, 5.0], [-1.0, 1.0]),
        ] {
            let found = within(&square, &at(point[0], point[1]), |_| true);
            assert!(
                (found - Vector3::new(close[0], close[1], 0.0)).norm() < 1e-12,
                "{found}"
            );
        }
        // Only two of them, so there is only a line, and only one.
        let found = within(&square, &at(3.0, 1.0), |f| f == 0 || f == 4);
        assert!(
            (found - Vector3::new(1.0, 1.0, 0.0)).norm() < 1e-12,
            "{found}"
        );
        let found = within(&square, &at(1.0, 0.0), |f| f == 0 || f == 4);
        assert!(
            (found - Vector3::new(0.5, 0.5, 0.0)).norm() < 1e-12,
            "{found}"
        );
        let found = within(&square, &at(3.0, 2.0), |f| f == 3);
        assert!(
            (found - Vector3::new(1.0, -1.0, 0.0)).norm() < 1e-12,
            "{found}"
        );
    }

    #[test]
    fn it_falls_as_fast_as_it_should() {
        let wish = Vector3::new(0.5, -0.2, 0.0);
        let (_, _, before) = walk(Vector3::zeros(), Vector3::zeros(), wish, 10);
        let (_, _, after) = walk(Vector3::zeros(), Vector3::zeros(), wish, 15);
        assert!(((after - before) - wish).norm() < 1e-4, "{before} {after}");
    }
}
