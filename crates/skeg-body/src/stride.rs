//! Goes from one kind of move to the next, such as from standing to walking to jumping, and looks ahead across the change.

use skeg::{
    Elapsed,
    manifold::Pair,
    nalgebra::{ComplexField, Matrix3, SVector, UnitQuaternion, Vector2, Vector3},
    real::{Real, all_finite, real},
};

use crate::{
    Aim, Floating, Foot, Leap, Pose, Pull, Seen, Spot, State, Step, Terrain, Whole, Wish,
    foresight::{Beat, Foresight, Lump, Outlook},
    leap::Touch,
    walk::{heading, swing},
};

/// A foot that should stand looks for the ground after so much time without it, in s, first while it lands and then when it has stood already. After a shove, a robot may not feel its feet for a
/// moment. If it stopped pushing then, it would fall.
const LOST: [f64; 2] = [0.02, 0.08];
/// How fast it goes on down then, in m/s.
const SEEK: f64 = 0.3;
/// In how many parts it looks at each step of the plan, to see how long feet stand in it.
const PARTS: usize = 8;
/// A foot that touches the ground this much earlier than it should has landed, as a part of its time in the air.
const EARLY: f64 = 0.4;
/// But only if the ground has stopped it: it is not faster than this, in m/s. A robot that swings its leg hard may feel something that is not there.
const STOPPED: f64 = 0.4;
/// How far its feet may be from where they belong if it stops walking, in m.
const TIDY: f64 = 0.05;
/// How slow it has to be for that, in m/s.
const SLOW: f64 = 0.15;
/// A foot in the air never speeds up more than this, in m/s².
const HASTY: f64 = 60.0;
/// The same for a leap, where all feet are in the air at the same time and do not push the robot around.
const QUICK: f64 = 200.0;
/// So long after it lands, the shock is over, in s.
const SHOCK: f64 = 0.03;
/// How quickly it learns that it is always too fast or too slow, in 1/s, and the most that it corrects that by, in m/s. The model of the plan is never quite right.
const LEARN: f64 = 1.0;
const TRIM: f64 = 0.3;
/// It only learns that if somebody wanted the same speed for so long, in s, and what the same is, in m/s.
const SETTLED: f64 = 1.0;
const SAME: f64 = 0.03;
/// An error of the speed that is larger than this counts only like this, in m/s. It is from a start or a shove.
const UNUSUAL: f64 = 0.1;
/// How much higher or lower than its other foot the next step may be, in m.
const STEP: f64 = 0.08;
/// It looks for a better place for a foot on so many circles, so far from each other, in m, and in so many directions.
const AWAY: u32 = 10;
const RING: f64 = 0.02;
const WAYS: u32 = 12;
/// How many rounds it thinks about each plan while it goes, and while it leaps. Everything changes so fast then that one is not enough.
const ROUNDS: [u32; 2] = [1, 5];
/// It shifts its weight for so long before it lifts the first foot, in s.
const LEANS: f64 = 0.12;

/// When which sole is on the ground: one kind of move, that goes on and on. (A gait.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rhythm<const G: usize> {
    /// How long it takes until everything repeats, in s.
    pub seconds: f64,
    /// When each sole lands, as a part of that.
    pub lands: [f64; G],
    /// How long each sole stays on the ground, as a part of that. With 1, it always stands.
    pub stays: f64,
    /// How high a sole goes, in m.
    pub lift: f64,
}

impl<const G: usize> Rhythm<G> {
    /// Whether the same soles are on the ground in both, so that a robot can go over from one to the other.
    fn fits(&self, other: &Self, phase: f64) -> bool {
        (0..G).all(|g| self.stands(g, phase) == other.stands(g, phase))
    }

    /// All soles stay on the ground.
    pub const STANDS: Self = Self {
        seconds: 1.0,
        lands: [0.0; G],
        stays: 1.0,
        lift: 0.0,
    };

    /// How long ago this sole landed, as a part of the whole. If that is more than it stays, the sole is in the air.
    fn since(&self, sole: usize, phase: f64) -> f64 {
        fraction(phase - self.lands[sole])
    }

    fn stands(&self, sole: usize, phase: f64) -> bool {
        self.stays >= 1.0 || self.since(sole, phase) < self.stays
    }

    /// Which part of the time any sole is on the ground.
    fn grounded(&self) -> f64 {
        const LOOKS: usize = 200;
        let any = (0..LOOKS)
            .filter(|k| {
                let phase = (*k as f64 + 0.5) / LOOKS as f64;
                (0..G).any(|g| self.stands(g, phase))
            })
            .count();
        any as f64 / LOOKS as f64
    }
}

/// One kind of move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Move<const G: usize> {
    /// It goes on and on, such as a walk.
    Goes(Rhythm<G>),
    /// It happens once, and again if somebody still wants it when the robot stands. It begins as soon as the robot stands still.
    Leaps(Leap),
}

impl<const G: usize> Move<G> {
    /// All of it, in s.
    fn seconds(&self) -> f64 {
        match self {
            Self::Goes(rhythm) => rhythm.seconds,
            Self::Leaps(leap) => leap.seconds(),
        }
    }

    /// Whether a sole should be on the ground.
    fn stands(&self, sole: usize, phase: f64) -> bool {
        match self {
            Self::Goes(rhythm) => rhythm.stands(sole, phase),
            Self::Leaps(leap) => {
                let ([off, on], time) = (leap.air(), phase * leap.seconds());
                time < off || time >= on
            }
        }
    }

    /// For how long a sole has been in the air, and how long it will be in all, in s.
    fn flown(&self, sole: usize, phase: f64) -> [f64; 2] {
        match self {
            Self::Goes(rhythm) => [
                (rhythm.since(sole, phase) - rhythm.stays) * rhythm.seconds,
                (1.0 - rhythm.stays) * rhythm.seconds,
            ],
            Self::Leaps(leap) => [phase * leap.seconds() - leap.air()[0], leap.flies],
        }
    }

    /// How hard the ground pushes while there is any, as a part of the weight.
    fn push(&self) -> f64 {
        match self {
            Self::Goes(rhythm) => 1.0 / rhythm.grounded(),
            Self::Leaps(_) => 1.0,
        }
    }

    /// The time goes on. A leap ends.
    fn later(&self, phase: f64, seconds: f64) -> Option<f64> {
        let next = phase + seconds / self.seconds();
        match self {
            Self::Goes(_) => Some(fraction(next)),
            Self::Leaps(_) => (next < 1.0).then_some(next),
        }
    }

    /// Whether the robot can go over from this to another one now.
    fn fits(&self, other: &Self, phase: f64) -> bool {
        match (self, other) {
            (Self::Goes(own), Self::Goes(other)) => own.fits(other, phase),
            _ => false,
        }
    }
}

/// What a robot should be like at one moment of a leap.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pictured {
    /// How high its center of mass is, how fast it rises, and how hard all of the ground pushes, as a part of the weight.
    height: f64,
    rising: f64,
    push: f64,
    /// Over the ground, in the room.
    over: Vector2<f64>,
    moving: Vector2<f64>,
    heading: f64,
    turn: UnitQuaternion<f64>,
    /// About its own axes, in rad/s.
    spins: Vector3<f64>,
}

/// Where a leap began, and where it goes.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
struct Began<const G: usize> {
    /// Where its center of mass is above usually, how high the ground is there and where it lands, and which way it looks.
    middle: Vector2<f64>,
    /// And where it really is.
    center: Vector2<f64>,
    level: f64,
    lands: f64,
    /// How far it goes over the ground, in the axes of the room.
    way: Vector2<f64>,
    heading: f64,
    /// When it felt the ground again, and what it was like shortly after that.
    touched: Option<(f64, Touch)>,
    /// Where its center of mass was then, how fast it went over the ground, and where it has to be to stand on its feet.
    comes: [Vector2<f64>; 3],
}

/// What somebody wants the robot to do at some time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Want {
    /// Which of the moves, by its number.
    pub what: usize,
    /// Where it should go.
    pub wish: Wish<f64>,
}

/// What it remembers.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Memory<const G: usize> {
    /// Which move it does. `None` if it stands.
    what: Option<usize>,
    phase: f64,
    /// How fast it goes through that now, as a part of the usual. The planner decides.
    rate: f64,
    /// Which soles are back on the ground earlier than they should.
    early: [bool; G],
    /// How long each one has not touched the ground.
    lost: [f64; G],
    /// Which have touched it since they should.
    stood: [bool; G],
    /// Where it should look, in rad.
    heading: Option<f64>,
    /// How much faster it has to aim to be as fast as it should, in m/s, with x ahead.
    trim: Vector2<f64>,
    /// How fast somebody wants it to go, and for how long that has been about the same, in s.
    wished: (Vector2<f64>, f64),
    /// How old the plan is, in s. `None` if there is none.
    age: Option<f64>,
    /// Where the plan wants each sole to land.
    goals: [Vector2<f64>; G],
    /// Where a sole in the air has to land instead, because there is no good ground at its goal.
    holds: [Option<Vector2<f64>>; G],
    /// How high the ground is below it.
    level: f64,
    /// The last leap.
    began: Option<Began<G>>,
}

/// What to do now. From [`Stride::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Go<const N: usize, const F: usize> {
    /// For a [`WholeBody`](crate::WholeBody) that moves the center of mass along all axes, see [`with_center`](crate::WholeBody::with_center).
    pub aim: Aim<f64, N, F>,
    /// How the ground should turn the whole robot about its center of mass, along the axes of the room, in N m.
    pub turning: Vector3<f64>,
    /// Whether no foot should be on the ground.
    pub flies: bool,
    /// If it is in the middle of a leap: how much it counts now that it turns as planned, from [`Leap::calm`].
    pub leaps: Option<f64>,
}

impl<const N: usize, const F: usize> Go<N, F> {
    /// Both goals in another precision, such as for a controller in `f32`.
    pub fn cast<T: Real>(&self) -> (Aim<T, N, F>, Vector3<T>) {
        let to = |x: &Vector3<f64>| x.map(real::<T>);
        let aim = Aim {
            accelerations: self.aim.accelerations.cast(),
            feet: self.aim.feet.map(|step| match step {
                Step::Stands(up) => Step::Stands(to(&up)),
                Step::Swings(way) => Step::Swings(to(&way)),
            }),
        };
        (aim, to(&self.turning))
    }

    /// The same goal for how the whole robot turns, to give to [`WholeBody::step_towards`](crate::WholeBody::step_towards). `weights` says how much that counts for each axis.
    pub fn pulls(
        &self,
        robot: &Floating<f64, N>,
        state: &State<f64, N>,
        weights: &[f64; 3],
    ) -> [Option<Pull<f64, N>>; 3] {
        let (turns, anyway) = robot.center_turns(state);
        core::array::from_fn(|axis| {
            (weights[axis] > 0.0).then(|| Pull {
                along: turns[axis],
                by: self.turning[axis] - anyway[axis],
                weight: weights[axis] / robot.total_mass(),
            })
        })
    }
}

/// Moves a robot with a list of moves and a look ahead.
///
/// `N` is the number of joints, `F` that of the points of its feet, `G` that of the soles, `H` how many steps it plans ahead, and `W` the number of moves. The others follow: `K = 2 * G + 6`,
/// `D = K + 6` and `M = 8 * G + 1`.
#[derive(Clone, Debug)]
pub struct Stride<
    const N: usize,
    const F: usize,
    const G: usize,
    const K: usize,
    const D: usize,
    const M: usize,
    const H: usize,
    const W: usize,
> {
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    /// Which sole each point belongs to.
    groups: [usize; F],
    moves: [Move<G>; W],
    /// How hard the ground pushes in each of them while there is any, as a part of the weight.
    pushes: [f64; W],
    /// How it stands.
    joints: SVector<f64, N>,
    /// Where each point is, from the middle of its sole, with x ahead.
    corners: [Vector2<f64>; F],
    /// How hard its base and its joints get pulled to where they belong, in 1/s².
    stiffness: f64,
    /// How long a plan is good for, in s.
    fresh: f64,
    planner: Foresight<G, K, D, M, H>,
    memory: Memory<G>,
}

impl<
    const N: usize,
    const F: usize,
    const G: usize,
    const K: usize,
    const D: usize,
    const M: usize,
    const H: usize,
    const W: usize,
> Stride<N, F, G, K, D, M, H, W>
{
    /// `standing` is how it stands at rest: upright, and with all feet on the ground. `ahead` is how far it looks, in s.
    /// The first move has to be one that goes on and on. The robot also uses it to catch itself.
    ///
    /// # Panics
    ///
    /// If the first move is a leap, if a sole has no points, or if the robot is not one that can stand.
    #[must_use]
    pub fn new(
        robot: Floating<f64, N>,
        feet: [Foot<f64>; F],
        groups: [usize; F],
        moves: [Move<G>; W],
        standing: &State<f64, N>,
        ahead: f64,
    ) -> Self {
        assert!(
            (0..G).all(|g| groups.contains(&g)) && groups.iter().all(|g| *g < G),
            "each sole needs some points"
        );
        assert!(
            matches!(moves.first(), Some(Move::Goes(_))),
            "it needs a way to walk"
        );
        let back = about_z(-heading(&standing.pose));
        let center = robot.center_of_mass(standing);
        let places = feet.map(|foot| back * (robot.point(standing, foot.link, &foot.at) - center));
        let middles = middles(&groups, &places);
        let corners = core::array::from_fn(|f| (places[f] - middles[groups[f]]).xy());
        let half = |axis: usize| corners.iter().map(|x| x[axis]).fold(0.0, f64::max);
        let lump = Lump {
            mass: robot.total_mass(),
            inertia: inertia(&robot, standing).0,
            sole: [half(0), half(1)],
            homes: middles.map(|x| x.xy()),
            height: -middles.iter().map(|x| x.z).sum::<f64>() / G as f64,
            gravity: 9.81,
        };
        Self {
            robot,
            feet,
            groups,
            moves,
            pushes: moves.map(|x| x.push()),
            joints: standing.positions,
            corners,
            stiffness: 100.0,
            fresh: 0.009,
            planner: Foresight::new(lump, ahead / H as f64, 1),
            memory: Memory {
                what: None,
                phase: 0.0,
                rate: 1.0,
                early: [false; G],
                lost: [0.0; G],
                stood: [true; G],
                heading: None,
                trim: Vector2::zeros(),
                wished: (Vector2::zeros(), 0.0),
                age: None,
                goals: [Vector2::zeros(); G],
                holds: [None; G],
                level: 0.0,
                began: None,
            },
        }
    }

    /// Where the last plan wants each sole to land, in the axes of the room.
    pub const fn goals(&self) -> [Vector2<f64>; G] {
        self.memory.goals
    }

    /// The planner, such as to tell it how slippery the ground is.
    pub const fn planner_mut(&mut self) -> &mut Foresight<G, K, D, M, H> {
        &mut self.planner
    }

    /// Whether it does one of its moves, and which one. `None` if it stands.
    pub const fn does(&self) -> Option<usize> {
        self.memory.what
    }

    /// What to do now. `wants` says what somebody wants so many seconds from now. If nobody knows, that is the same as now. The wish in `seen` does not count.
    ///
    /// `None` if a number makes no sense.
    pub fn step(
        &mut self,
        seen: &Seen<f64, N, F>,
        wants: impl Fn(f64) -> Want,
        ground: &impl Terrain<f64>,
        time: Elapsed<f64>,
    ) -> Option<Go<N, F>> {
        let (state, dt) = (&seen.state, time.since_last);
        let feet = self
            .feet
            .map(|foot| self.robot.moving_point(state, foot.link, &foot.at));
        let soles = middles(&self.groups, &feet.map(|(place, _)| place));
        let touching: [bool; G] =
            core::array::from_fn(|g| (0..F).any(|f| self.groups[f] == g && seen.touching[f]));
        let mass = self.robot.total_mass();
        let center = self.robot.center_of_mass(state);
        let [moving, turning] = self.robot.momentum(state).map(|x| x / mass);
        let now = wants(0.0);

        // Where it should look.
        let looks = heading(&state.pose);
        let mut goal = self.memory.heading.unwrap_or(looks) + now.wish.turning * dt;
        // If something turned it a lot, that is where it looks now.
        goal = looks + turned_by(goal - looks).clamp(-0.4, 0.4);
        if let Some((leap, _)) = self.leaps() {
            // Somersaults and turns in the air are what it wants.
            goal = self.pictured(&leap, self.memory.phase).heading;
        }
        self.memory.heading = Some(goal);
        // While it gets faster or slower, it is not as fast as it should be, and that says nothing about the plan.
        let (wished, since) = self.memory.wished;
        self.memory.wished = if (now.wish.moving - wished).norm() > SAME {
            (now.wish.moving, 0.0)
        } else {
            (wished, since + dt)
        };
        let is_steady = self.memory.wished.1 > SETTLED;
        self.memory.trim = if self.memory.what.is_none() || self.leaps().is_some() {
            Vector2::zeros()
        } else if is_steady {
            let slow = now.wish.moving - (about_z(-goal) * moving).xy();
            let slow = slow.map(|x| x.clamp(-UNUSUAL, UNUSUAL));
            (self.memory.trim + slow * (LEARN * dt)).map(|x| x.clamp(-TRIM, TRIM))
        } else if since > 0.0 && self.memory.wished.1 <= 0.0 {
            Vector2::zeros()
        } else {
            self.memory.trim
        };

        self.choose(&now, &center, &moving, &soles, looks, ground);
        let speeds = middles(&self.groups, &feet.map(|(_, speed)| speed));
        self.go_on(&touching, &speeds, dt);
        self.touch(&touching, &soles, &center, &moving);
        let stands: [bool; G] = core::array::from_fn(|g| self.stands(g));
        let pictured = self
            .leaps()
            .map(|(leap, _)| (leap, self.pictured(&leap, self.memory.phase)));

        // How high the ground is below the feet that stand.
        let mut level = (0.0, 0.0);
        for g in (0..G).filter(|g| stands[*g] && touching[*g]) {
            level = (level.0 + soles[g].z, level.1 + 1.0);
        }
        let level = if level.1 > 0.0 {
            level.0 / level.1
        } else {
            self.memory.level
        };
        self.memory.level = level;

        // Whoever knows the ground may be off as a whole. The feet that stand know better.
        let mut off = (0.0, 0.0);
        for g in (0..G).filter(|g| stands[*g] && touching[*g]) {
            if let Some(spot) = ground.spot(&soles[g].xy()) {
                off = (off.0 + soles[g].z - spot.height, off.1 + 1.0);
            }
        }
        let off = off.0 / f64::max(off.1, 1.0);
        // How high the ground is there for whoever knows it.
        let known = level - off;
        // At an edge, what is below a foot is something between both sides, and that is nowhere. So only places count where one could stand.
        let height = |place: &Vector2<f64>| {
            let spot = ground.spot(place);
            let is_step = |spot: &Spot<f64>| {
                (spot.height - known).abs() < STEP && ground.safe(place, 0.0).is_some()
            };
            spot.filter(is_step).map_or(level, |spot| spot.height + off)
        };

        let mut rest = SVector::<f64, K>::zeros();
        for i in 0..3 {
            rest[i] = moving[i];
            rest[3 + i] = turning[i];
        }
        for g in 0..G {
            rest[6 + 2 * g] = soles[g].x;
            rest[7 + 2 * g] = soles[g].y;
        }
        // Its trunk and its arms may be turned while its base is not. What counts is how it is turned on average, compared to how it stands. (A whole-body orientation, from the centroidal momentum
        // matrix.) Otherwise, it would correct its base by bending its waist more and more.
        let (inertia, turns) = inertia(&self.robot, state);
        let off = state.positions - self.joints;
        let bent = Vector3::from_iterator(turns.iter().map(|x| x.joints.dot(&off)));
        let bent = inertia.try_inverse()? * (state.pose.turn.inverse() * bent);
        // The planner needs a turn whose first number is not below 0, seen from where it should look.
        let own = state.pose.turn * UnitQuaternion::from_scaled_axis(bent);
        let upright = self.leaps().map_or_else(
            || about_z(goal),
            |(leap, _)| self.pictured(&leap, self.memory.phase).turn,
        );
        let own = near(own, &upright);
        let from: Outlook<K> = Pair(
            Pose {
                place: center,
                turn: own,
            },
            rest,
        );
        if !(all_finite(&rest) && all_finite(&center) && all_finite(&own.coords)) {
            return None;
        }

        // The time of the plan, which is slower or faster than the real one.
        let age = self.memory.age.map(|age| age + dt * self.memory.rate);
        if age.is_none_or(|age| age >= self.fresh) {
            let missing =
                core::array::from_fn(|g| stands[g] && !touching[g] && !self.memory.stood[g]);
            self.look_ahead(
                &wants,
                &missing,
                (level, &height),
                &center,
                (goal, upright),
                inertia,
            );
            self.planner.think(ROUNDS[usize::from(pictured.is_some())]);
            self.planner
                .step(&from, Elapsed::seconds(age.unwrap_or(0.0)))?;
            self.memory.age = Some(0.0);
            let outlook = self.planner.outlook(&from);
            for g in 0..G {
                // It lands at the end of the first step in which it stands for a while.
                let beats = &self.planner.ahead().beats;
                let lands = (0..H).find(|k| beats[*k].stands[g] > 0.0).unwrap_or(H - 1);
                let Pair(_, rest) = &outlook[lands];
                let goal = Vector2::new(rest[6 + 2 * g], rest[7 + 2 * g]);
                self.memory.goals[g] = goal;
                // While a foot swings, it does not change its mind again.
                let hold = self.memory.holds[g].or_else(|| Self::foothold(&goal, ground, known));
                self.memory.holds[g] = hold.filter(|_| !stands[g] && pictured.is_none());
            }
        } else {
            self.memory.age = age;
        }

        // What the ground should do now.
        let input = self
            .planner
            .command(&from, self.memory.age.unwrap_or(0.0))?;
        self.memory.rate = if self.memory.what.is_some() {
            1.0 / (1.0 + input[M - 1])
        } else {
            1.0
        };
        let count = stands.iter().filter(|x| **x).count();
        let push = pictured.map_or_else(|| self.push(), |(_, pictured)| pictured.push);
        let share = push / count.max(1) as f64;
        let beat = Beat {
            stands: stands.map(|x| if x { 1.0 } else { 0.0 }),
            shares: stands.map(|x| if x { share } else { 0.0 }),
            ..self.planner.ahead().beats[0]
        };
        let pushes = self.planner.ahead().pushes(&beat, &from, input.as_slice());

        let steps = core::array::from_fn(|f| {
            pictured.filter(|_| !stands[self.groups[f]]).map_or_else(
                || self.foot(f, &feet[f], &stands, height, looks, ground),
                |(leap, pictured)| self.tucked(f, &feet[f], &leap, &pictured, (&center, &moving)),
            )
        });
        let speeds = &state.speeds;
        let (spring, damper) = (self.stiffness, 2.0 * ComplexField::sqrt(self.stiffness));
        let upright = Pose {
            place: state.pose.place,
            turn: upright,
        };
        let off = skeg::manifold::Manifold::minus(&upright, &state.pose);
        let wanted = pictured.map_or_else(
            || state.pose.turn.inverse() * (Vector3::z() * now.wish.turning),
            |(_, pictured)| pictured.spins,
        );
        let aim = Aim {
            accelerations: Whole {
                moving: pushes.moving,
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
        is_fine.then_some(Go {
            aim,
            turning: pushes.turning * mass,
            flies: count == 0,
            leaps: self.leaps().map(|(leap, _)| {
                leap.calm[usize::from(self.memory.phase * leap.seconds() >= leap.air()[1])]
            }),
        })
    }

    /// Whether a sole should stand, but there is no ground.
    fn is_lost(&self, sole: usize) -> bool {
        self.memory.lost[sole] >= LOST[usize::from(self.memory.stood[sole])]
    }

    fn does_now(&self) -> Move<G> {
        self.memory
            .what
            .map_or(Move::Goes(Rhythm::STANDS), |what| self.moves[what])
    }

    /// The leap that it does now.
    fn leaps(&self) -> Option<(Leap, Began<G>)> {
        match self.does_now() {
            Move::Leaps(leap) => Some((leap, self.memory.began?)),
            Move::Goes(_) => None,
        }
    }

    /// The first move that goes on and on, if somebody wants a leap.
    fn walk(&self, what: usize) -> usize {
        match self.moves[what] {
            Move::Goes(_) => what,
            Move::Leaps(_) => 0,
        }
    }

    /// Where a leap goes if it begins now. `None` as long as it does not know the ground there, or if that is no place for its feet.
    fn begin(
        leap: &Leap,
        soles: &[Vector3<f64>; G],
        center: Vector2<f64>,
        heading: f64,
        ground: &impl Terrain<f64>,
    ) -> Option<Began<G>> {
        let middle = soles.iter().sum::<Vector3<f64>>() / G as f64;
        let to = middle.xy() + (about_z(heading) * leap.over.push(0.0)).xy();
        let spot = |place: &Vector2<f64>| Some(ground.spot(place)?.height);
        // Its feet know how high the ground is here, and its eyes how much higher it is there.
        let off: Vector2<f64> = soles
            .iter()
            .filter_map(|sole| Some(sole.z - spot(&sole.xy())?))
            .fold(Vector2::zeros(), |sum, off| sum + Vector2::new(off, 1.0));
        let (to, lands) = if off.y > 0.0 {
            // It lands straight ahead, or it waits until it knows more. To the side, it would have to catch itself, and much less far is still on this side of an edge.
            let to = if let Some(ahead) = (to - middle.xy()).try_normalize(1e-3) {
                let (more, less) = ((leap.within / RING) as u32, 2);
                (0..=more)
                    .map(f64::from)
                    .chain((1..=less).map(|k| -f64::from(k)))
                    .map(|k| to + ahead * (RING * k))
                    .find(|place| ground.safe(place, 0.0).is_some())?
            } else {
                ground.safe(&to, leap.within)?
            };
            (to, spot(&to)? + off.x / off.y)
        } else {
            // Whoever sees nothing believes that it goes on like below the feet.
            (to, middle.z)
        };
        Some(Began {
            middle: middle.xy(),
            center,
            level: middle.z,
            lands,
            way: to - middle.xy(),
            heading,
            touched: None,
            comes: [Vector2::zeros(); 3],
        })
    }

    /// What it should be like at some time of a leap.
    fn pictured(&self, leap: &Leap, phase: f64) -> Pictured {
        let lump = &self.planner.ahead().lump;
        let began = self.memory.began.unwrap_or_default();
        Self::picture(leap, &began, phase, lump.gravity, lump.height)
    }

    fn picture(leap: &Leap, began: &Began<G>, phase: f64, gravity: f64, height: f64) -> Pictured {
        let (time, up) = (phase * leap.seconds(), began.lands - began.level);
        let mut path = leap.path(time, up, gravity);
        if let Some((_, touch)) = began.touched {
            (path.above, path.rising, path.speeding) = leap.rests(time, up, &touch);
        }
        let way = began.way;
        let (mut over, mut moving) = (began.center + way * path.part, way * path.pace);
        if let Some((_, touch)) = began.touched {
            let [from, speed, to] = began.comes;
            for i in 0..2 {
                (over[i], moving[i], _) = leap.slows(
                    time - touch.time,
                    touch.time,
                    to[i] - from[i],
                    speed[i],
                    to[i],
                );
            }
        }
        Pictured {
            height: began.level + height + path.above,
            rising: path.rising,
            push: f64::max(1.0 + path.speeding / gravity, 0.1),
            over,
            moving,
            heading: began.heading + leap.turns.z * path.part,
            turn: about_z(began.heading) * UnitQuaternion::from_scaled_axis(leap.turns * path.part),
            spins: leap.turns * path.pace,
        }
    }

    fn push(&self) -> f64 {
        self.memory.what.map_or(1.0, |what| self.pushes[what])
    }

    fn stands(&self, sole: usize) -> bool {
        self.memory.early[sole] || self.does_now().stands(sole, self.memory.phase)
    }

    /// Starts to move, goes over to another move, or stops.
    fn choose(
        &mut self,
        now: &Want,
        center: &Vector3<f64>,
        moving: &Vector3<f64>,
        soles: &[Vector3<f64>; G],
        looks: f64,
        ground: &impl Terrain<f64>,
    ) {
        if self.leaps().is_some() {
            return;
        }
        let ahead = self.planner.ahead();
        let lump = ahead.lump;
        let middle = soles.iter().sum::<Vector3<f64>>() / G as f64;
        // Where it would come to rest. (The capture point.)
        let rate = ComplexField::sqrt(lump.gravity / lump.height);
        let rest = about_z(-looks) * (center + moving / rate - middle);
        // Before a leap, it stops.
        let leap = match self.moves[now.what] {
            Move::Leaps(leap) => Some(leap),
            Move::Goes(_) => None,
        };
        let is_still =
            leap.is_some() || now.wish.moving.norm() < 1e-3 && now.wish.turning.abs() < 1e-3;
        let Some(what) = self.memory.what else {
            let is_calm = rest.x.abs() < lump.sole[0].max(0.03) && rest.y.abs() < 0.05;
            if is_still && is_calm {
                if let Some(leap) = leap.filter(|_| moving.norm() < SLOW)
                    && let Some(began) = Self::begin(&leap, soles, center.xy(), looks, ground)
                {
                    self.memory.began = Some(began);
                    (self.memory.what, self.memory.phase) = (Some(now.what), 0.0);
                }
                return;
            }
            let walk = self.walk(now.what);
            let Move::Goes(rhythm) = self.moves[walk] else {
                return;
            };
            // The first foot to lift is the one that carries less.
            let lifts = (0..G)
                .max_by(|a, b| {
                    let far = |g: usize| (soles[g] - center - moving / rate).xy().norm();
                    far(*a).total_cmp(&far(*b))
                })
                .unwrap_or(0);
            self.memory.what = Some(walk);
            // All feet stay on the ground until then, even if others would be in the air at that time of the move.
            self.memory.early = [true; G];
            self.memory.phase = fraction(
                rhythm.lands[lifts] + rhythm.stays - LEANS.min(rhythm.stays) / rhythm.seconds,
            );
            return;
        };
        let away = |g: usize| {
            let there = about_z(looks) * lump.homes[g].push(0.0);
            let mean = lump.homes.iter().sum::<Vector2<f64>>() / G as f64;
            let mean = about_z(looks) * mean.push(0.0);
            (soles[g] - middle - (there - mean)).xy().norm()
        };
        let all_stand = (0..G).all(|g| self.stands(g));
        if is_still
            && all_stand
            && (0..G).all(|g| away(g) < TIDY)
            && moving.xy().norm() < SLOW
            && rest.x.abs() < 0.5 * lump.sole[0].max(0.05)
            && rest.y.abs() < 0.04
        {
            self.memory.what = None;
            self.memory.early = [false; G];
        } else if self.moves[what].fits(&self.moves[self.walk(now.what)], self.memory.phase) {
            self.memory.what = Some(self.walk(now.what));
        }
    }

    /// The time goes on.
    fn go_on(&mut self, touching: &[bool; G], speeds: &[Vector3<f64>; G], dt: f64) {
        let does = self.does_now();
        let next = does.later(self.memory.phase, dt * self.memory.rate);
        let is_late = |g: usize| self.memory.lost[g] > 0.0 && !self.memory.stood[g];
        // Somebody has to stand. If a foot is late, the others wait for it, but only if there is always one on the ground. A leap waits for the ground itself.
        let waits = match does {
            Move::Goes(rhythm) => {
                let phase = next.unwrap_or(0.0);
                rhythm.stays * G as f64 >= 1.0
                    && (0..G).any(is_late)
                    && (0..G).any(|g| touching[g] && self.stands(g) && !rhythm.stands(g, phase))
            }
            Move::Leaps(_) => (0..G).all(is_late),
        };
        if self.memory.what.is_some() && !waits {
            if let Some(next) = next {
                self.memory.phase = next;
            } else {
                // The leap is over.
                (self.memory.what, self.memory.phase) = (None, 0.0);
                self.memory.early = [false; G];
            }
        }
        let does = self.does_now();
        for g in 0..G {
            let planned = does.stands(g, self.memory.phase);
            if planned {
                self.memory.early[g] = false;
            } else {
                let [since, all] = does.flown(g, self.memory.phase);
                let part = since / all;
                if touching[g] && speeds[g].norm() < STOPPED && part > 1.0 - EARLY {
                    self.memory.early[g] = true;
                }
            }
            self.memory.stood[g] = self.stands(g) && (touching[g] || self.memory.stood[g]);
            // While it gathers for a leap, its feet are light for a moment, but they are still there.
            let gathers = matches!(does, Move::Leaps(leap) if self.memory.phase * leap.seconds() < leap.air()[0]);
            self.memory.lost[g] = if touching[g] || !self.stands(g) || gathers {
                0.0
            } else {
                self.memory.lost[g] + dt
            };
        }
        // Whoever lands early in a leap has to push at once, so the time jumps there.
        if let Move::Leaps(leap) = does
            && self.memory.early.contains(&true)
        {
            self.memory.phase = leap.air()[1] / leap.seconds();
            self.memory.early = [false; G];
        }
    }

    /// When it lands, the ground stops a part of its body at once. So it comes to rest from there, and not from where the sketch would be. Whoever sticks to that would push less because it falls less.
    fn touch(
        &mut self,
        touching: &[bool; G],
        soles: &[Vector3<f64>; G],
        center: &Vector3<f64>,
        moving: &Vector3<f64>,
    ) {
        let Some((leap, mut began)) = self.leaps() else {
            return;
        };
        let time = self.memory.phase * leap.seconds();
        let first = began.touched.map_or(time, |(first, _)| first);
        if time < leap.air()[1] || !touching.contains(&true) || time - first > SHOCK {
            return;
        }
        let count = touching.iter().filter(|x| **x).count() as f64;
        let sum: f64 = (0..G).filter(|g| touching[*g]).map(|g| soles[g].z).sum();
        began.lands = sum / count;
        let touch = Touch {
            time,
            above: center.z - began.level - self.planner.ahead().lump.height,
            rising: moving.z,
        };
        began.touched = Some((first, touch));
        let homes = self.planner.ahead().lump.homes;
        let faces = about_z(began.heading + leap.turns.z);
        let above: Vector2<f64> = (0..G)
            .filter(|g| touching[*g])
            .map(|g| soles[g].xy() - (faces * homes[g].push(0.0)).xy())
            .sum();
        began.comes = [center.xy(), moving.xy(), above / count];
        self.memory.began = Some(began);
    }

    /// The closest place to this one where a sole can stand, if it cannot stand at the place itself, such as on the edge of a box. `None` if it can, if nobody knows, or if there is none.
    ///
    /// What is much higher or lower than the `level` of the others is no place for a step.
    fn foothold(
        goal: &Vector2<f64>,
        ground: &impl Terrain<f64>,
        level: f64,
    ) -> Option<Vector2<f64>> {
        ground.spot(goal)?;
        let good = |place: &Vector2<f64>| {
            ground.safe(place, 0.0).is_some()
                && ground
                    .spot(place)
                    .is_some_and(|spot| (spot.height - level).abs() < STEP)
        };
        if good(goal) {
            return None;
        }
        (1..=AWAY)
            .flat_map(|ring| (0..WAYS).map(move |way| (ring, way)))
            .map(|(ring, way)| {
                let angle = core::f64::consts::TAU * f64::from(way) / f64::from(WAYS);
                goal + about_z(angle).transform_vector(&Vector3::x()).xy()
                    * (f64::from(ring) * RING)
            })
            .find(good)
    }

    /// Tells the planner what should happen from now on.
    fn look_ahead(
        &mut self,
        wants: &impl Fn(f64) -> Want,
        missing: &[bool; G],
        (level, height): (f64, impl Fn(&Vector2<f64>) -> f64),
        center: &Vector3<f64>,
        (heading, mut upright): (f64, UnitQuaternion<f64>),
        inertia: Matrix3<f64>,
    ) {
        let (what, mut phase) = (self.memory.what, self.memory.phase);
        let mut early = self.memory.early;
        let mut heading = heading;
        let seconds = self.planner.ahead().seconds;
        let part = seconds / PARTS as f64;
        let lump = self.planner.ahead().lump;
        let mut place = center.xy();
        let mut now = what;
        // If it leaps: where to. After that, its soles are there.
        let began = self.memory.began;
        let mut landed = false;
        // Which soles have landed on the places that they had to look for.
        let (mut found, mut holds) = ([false; G], self.memory.holds);
        // One more than there are steps, for how it should be at the end.
        for k in 0..=H {
            let want = wants(k as f64 * seconds);
            let does = |now: Option<usize>| {
                now.map_or(Move::Goes(Rhythm::STANDS), |what| self.moves[what])
            };
            let mut beat = Beat::stands(0.0);
            (beat.stands, beat.shares) = ([0.0; G], [0.0; G]);
            beat.bends = now.is_some();
            // What it should be like when this step begins.
            let leap = match does(now) {
                Move::Leaps(leap) => began.map(|began| {
                    let pictured = Self::picture(&leap, &began, phase, lump.gravity, lump.height);
                    (leap, began, pictured)
                }),
                Move::Goes(_) => None,
            };
            for i in 0..PARTS {
                let doing = does(now);
                let push = match (doing, began) {
                    (Move::Leaps(leap), Some(began)) => {
                        Self::picture(&leap, &began, phase, lump.gravity, lump.height).push
                    }
                    _ => now.map_or(1.0, |what| self.pushes[what]),
                };
                let down: [bool; G] = core::array::from_fn(|g| {
                    let planned = doing.stands(g, phase);
                    if planned {
                        early[g] = false;
                    }
                    // A foot that has not found the ground yet does not carry anything right now.
                    let is_lost = k == 0 && missing[g] && i < PARTS / 2;
                    (planned || early[g]) && !is_lost
                });
                let count = down.iter().filter(|x| **x).count();
                for g in (0..G).filter(|g| down[*g]) {
                    beat.stands[g] += 1.0 / PARTS as f64;
                    beat.shares[g] += push / (count * PARTS) as f64;
                }
                if let Some(next) = doing.later(phase, part) {
                    phase = next;
                } else {
                    (now, phase) = (None, 0.0);
                }
                if leap.is_none() {
                    heading += want.wish.turning * part;
                }
                // It goes over to the next move as soon as that has the same feet on the ground.
                let next = self.walk(want.what);
                if now.is_some_and(|what| self.moves[what].fits(&self.moves[next], phase)) {
                    now = Some(next);
                }
            }
            if let Some((leap, began, pictured)) = leap {
                (heading, upright) = (pictured.heading, near(pictured.turn, &upright));
                (beat.moving, beat.rising, beat.height) =
                    (pictured.moving, pictured.rising, pictured.height);
                beat.over = Some(pictured.over);
                let turning = self.planner.ahead().lump.inertia * pictured.spins / lump.mass;
                beat.turning = pictured.turn * turning;
                // If it lands in this step or has landed before it.
                landed |= now.is_none() || phase * leap.seconds() >= leap.air()[1];
                beat.grounds = [if landed { began.lands } else { began.level }; G];
                if landed {
                    let to = began.middle + began.way;
                    let mean = lump.homes.iter().sum::<Vector2<f64>>() / G as f64;
                    let faces = about_z(began.heading + leap.turns.z);
                    beat.places = lump
                        .homes
                        .map(|home| Some(to + (faces * (home - mean).push(0.0)).xy()));
                }
                place = began.middle + began.way;
            } else {
                upright = near(about_z(heading), &upright);
                beat.moving =
                    (about_z(heading) * (want.wish.moving + self.memory.trim).push(0.0)).xy();
                // Its center of mass goes along the ground.
                place += beat.moving * seconds;
                let floor = if landed {
                    began.map_or(level, |began| began.lands)
                } else {
                    height(&place)
                };
                beat.height = floor + lump.height;
                beat.grounds = [if landed { floor } else { level }; G];
                for g in 0..G {
                    if beat.stands[g] > 0.0 {
                        beat.places[g] = holds[g];
                        found[g] = true;
                    } else if found[g] {
                        // After that, it lifts again.
                        holds[g] = None;
                    }
                }
            }
            (beat.heading, beat.turn) = (heading, upright);
            let ahead = self.planner.ahead_mut();
            if k < H {
                ahead.beats[k] = beat;
            } else {
                ahead.end = beat;
            }
        }
        self.planner.ahead_mut().turns_like(inertia);
    }

    /// A foot that leaps stays below the body, and its leg gets shorter for a while. When it lands, it is where the plan wants it.
    fn tucked(
        &self,
        f: usize,
        foot: &(Vector3<f64>, Vector3<f64>),
        leap: &Leap,
        pictured: &Pictured,
        (center, moving): (&Vector3<f64>, &Vector3<f64>),
    ) -> Step<f64> {
        let g = self.groups[f];
        let lump = &self.planner.ahead().lump;
        let (since, all) = (
            self.memory.phase * leap.seconds() - leap.air()[0],
            leap.flies,
        );
        // Where the plan wants it, compared to where it would land below the body.
        let there = center.xy() + moving.xy() * f64::max(all - since, 0.0);
        let faces = about_z(
            pictured.heading
                + leap.turns.z * (1.0 - since / all).clamp(0.0, 1.0) * leap.flies
                    / (leap.flies + f64::midpoint(leap.eases[0], leap.eases[1])),
        );
        let missed = self.memory.goals[g] - there - (faces * lump.homes[g].push(0.0)).xy();
        // Where it is from the center of mass.
        let at = |since: f64| {
            let pictured = self.pictured(leap, (leap.air()[0] + since) / leap.seconds());
            let long = leap.legs(since / all, lump.height) * lump.height;
            let own = (lump.homes[g] + self.corners[f]).push(-long);
            let x = (since / all).clamp(0.0, 1.0);
            let aside = missed * (x * x * (3.0 - 2.0 * x));
            pictured.turn * own + aside.push(0.0)
        };
        let h = 1e-3;
        let [before, now, after] = [since - h, since, since + h].map(at);
        let (speed, speeding) = (
            (after - before) / (2.0 * h),
            (after - now * 2.0 + before) / (h * h),
        );
        let quick = 25.0;
        let way = speeding - Vector3::z() * lump.gravity
            + (center + now - foot.0) * (quick * quick)
            + (moving + speed - foot.1) * (2.0 * quick);
        Step::Swings(way * (QUICK / way.norm().max(QUICK)))
    }

    fn foot(
        &self,
        f: usize,
        foot: &(Vector3<f64>, Vector3<f64>),
        stands: &[bool; G],
        height: impl Fn(&Vector2<f64>) -> f64,
        looks: f64,
        ground: &impl Terrain<f64>,
    ) -> Step<f64> {
        let g = self.groups[f];
        if stands[g] {
            if self.is_lost(g) {
                return Step::Swings((-Vector3::z() * SEEK - foot.1) / 0.03);
            }
            let up = ground
                .spot(&foot.0.xy())
                .filter(|_| ground.safe(&foot.0.xy(), 0.0).is_some())
                .map_or_else(Vector3::z, |spot| spot.up);
            return Step::Stands(up);
        }
        let does = self.does_now();
        let lift = match does {
            Move::Goes(rhythm) => rhythm.lift,
            Move::Leaps(_) => 0.0,
        };
        // It turns with the robot until it lands.
        let turning = self.memory.heading.unwrap_or(looks);
        let goal = self.memory.goals[g] + (about_z(turning) * self.corners[f].push(0.0)).xy();
        let height = height(&goal);
        let way = swing(
            foot,
            &goal.push(height),
            false,
            None,
            lift,
            None,
            does.flown(g, self.memory.phase)
                .map(|x| x / self.memory.rate),
        );
        // Late changes of mind would throw the leg around.
        Step::Swings(way * (HASTY / way.norm().max(HASTY)))
    }
}

/// How hard it is to turn a robot about its center of mass, along the axes of its base, if no joint moves. And how much it turns in the room for each way in which it can move.
fn inertia<const N: usize>(
    robot: &Floating<f64, N>,
    state: &State<f64, N>,
) -> (Matrix3<f64>, [Whole<f64, N>; 3]) {
    let (turns, _) = robot.center_turns(state);
    let room = Matrix3::from_rows(&turns.each_ref().map(|x| x.turning.transpose()));
    let own = state.pose.turn.to_rotation_matrix().inverse() * room;
    ((own + own.transpose()) * 0.5, turns)
}

fn middles<const F: usize, const G: usize>(
    groups: &[usize; F],
    places: &[Vector3<f64>; F],
) -> [Vector3<f64>; G] {
    core::array::from_fn(|g| {
        let (mut sum, mut count) = (Vector3::zeros(), 0.0);
        for (_, place) in groups.iter().zip(places).filter(|(group, _)| **group == g) {
            sum += place;
            count += 1.0;
        }
        sum / count
    })
}

/// The same turn, with the sign of its numbers that is closer to another one.
fn near(turn: UnitQuaternion<f64>, to: &UnitQuaternion<f64>) -> UnitQuaternion<f64> {
    if turn.coords.dot(&to.coords) < 0.0 {
        UnitQuaternion::new_unchecked(-turn.into_inner())
    } else {
        turn
    }
}

fn about_z(angle: f64) -> UnitQuaternion<f64> {
    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle)
}

/// The rest after all whole numbers, from 0 to 1.
fn fraction(x: f64) -> f64 {
    x - ComplexField::floor(x)
}

/// The same angle, the short way.
fn turned_by(angle: f64) -> f64 {
    use core::f64::consts::{PI, TAU};
    fraction((angle + PI) / TAU) * TAU - PI
}
