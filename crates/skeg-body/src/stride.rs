//! Goes from one kind of move to the next, such as from standing to walking to running, and looks ahead across the change.

use skeg::{
    Elapsed,
    manifold::Pair,
    nalgebra::{ComplexField, Matrix3, SVector, UnitQuaternion, Vector2, Vector3},
    real::{Real, all_finite, real},
};

use crate::{
    Aim, Floating, Foot, Pose, Pull, Seen, State, Step, Terrain, Whole, Wish,
    foresight::{Beat, Foresight, Lump, Outlook},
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
/// How quickly it learns that it is always too fast or too slow, in 1/s, and the most that it corrects that by, in m/s. The model of the plan is never quite right.
const LEARN: f64 = 1.0;
const TRIM: f64 = 0.3;
/// An error of the speed that is larger than this counts only like this, in m/s. It is from a start or a shove.
const UNUSUAL: f64 = 0.1;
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
    /// How old the plan is, in s. `None` if there is none.
    age: Option<f64>,
    /// Where the plan wants each sole to land.
    goals: [Vector2<f64>; G],
}

/// What to do now. From [`Stride::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Go<const N: usize, const F: usize> {
    /// For a [`WholeBody`](crate::WholeBody) that moves the center of mass along all axes, see [`with_center`](crate::WholeBody::with_center).
    pub aim: Aim<f64, N, F>,
    /// How the ground should turn the whole robot about its center of mass, along the axes of the room, in N m.
    pub turning: Vector3<f64>,
    /// Which soles should be on the ground, as a part of the feet.
    pub flies: bool,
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
    moves: [Rhythm<G>; W],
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
    ///
    /// # Panics
    ///
    /// If a sole has no points, or if the robot is not one that can stand.
    #[must_use]
    pub fn new(
        robot: Floating<f64, N>,
        feet: [Foot<f64>; F],
        groups: [usize; F],
        moves: [Rhythm<G>; W],
        standing: &State<f64, N>,
        ahead: f64,
    ) -> Self {
        assert!(
            (0..G).all(|g| groups.contains(&g)) && groups.iter().all(|g| *g < G),
            "each sole needs some points"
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
            pushes: moves.map(|x| 1.0 / x.grounded()),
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
                age: None,
                goals: [Vector2::zeros(); G],
            },
        }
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
        self.memory.heading = Some(goal);
        self.memory.trim = if self.memory.what.is_some() {
            let slow = now.wish.moving - (about_z(-goal) * moving).xy();
            let slow = slow.map(|x| x.clamp(-UNUSUAL, UNUSUAL));
            (self.memory.trim + slow * (LEARN * dt)).map(|x| x.clamp(-TRIM, TRIM))
        } else {
            Vector2::zeros()
        };

        self.choose(&now, &center, &moving, &soles, looks);
        let speeds = middles(&self.groups, &feet.map(|(_, speed)| speed));
        self.go_on(&touching, &speeds, dt);
        let stands: [bool; G] = core::array::from_fn(|g| self.stands(g));

        // How high the ground is below the feet that stand.
        let mut level = (0.0, 0.0);
        for g in (0..G).filter(|g| stands[*g] && touching[*g]) {
            level = (level.0 + soles[g].z, level.1 + 1.0);
        }
        let level = if level.1 > 0.0 {
            level.0 / level.1
        } else {
            self.planner.ahead().ground
        };

        // Whoever knows the ground may be off as a whole. The feet that stand know better.
        let mut off = (0.0, 0.0);
        for g in (0..G).filter(|g| stands[*g] && touching[*g]) {
            if let Some(spot) = ground.spot(&soles[g].xy()) {
                off = (off.0 + soles[g].z - spot.height, off.1 + 1.0);
            }
        }
        let off = off.0 / f64::max(off.1, 1.0);
        let height =
            |place: &Vector2<f64>| ground.spot(place).map_or(level, |spot| spot.height + off);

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
        let own = if (about_z(goal).inverse() * own).w < 0.0 {
            UnitQuaternion::new_unchecked(-own.into_inner())
        } else {
            own
        };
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
            self.look_ahead(&wants, &missing, (level, &height), &center, goal, inertia);
            self.planner
                .step(&from, Elapsed::seconds(age.unwrap_or(0.0)))?;
            self.memory.age = Some(0.0);
            let outlook = self.planner.outlook(&from);
            for g in 0..G {
                // It lands at the end of the first step in which it stands for a while.
                let beats = &self.planner.ahead().beats;
                let lands = (0..H).find(|k| beats[*k].stands[g] > 0.0).unwrap_or(H - 1);
                let Pair(_, rest) = &outlook[lands];
                self.memory.goals[g] = Vector2::new(rest[6 + 2 * g], rest[7 + 2 * g]);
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
        let share = self.push() / count.max(1) as f64;
        let beat = Beat {
            stands: stands.map(|x| if x { 1.0 } else { 0.0 }),
            shares: stands.map(|x| if x { share } else { 0.0 }),
            ..self.planner.ahead().beats[0]
        };
        let pushes = self.planner.ahead().pushes(&beat, &from, input.as_slice());

        let steps =
            core::array::from_fn(|f| self.foot(f, &feet[f], &stands, height, looks, ground));
        let speeds = &state.speeds;
        let (spring, damper) = (self.stiffness, 2.0 * ComplexField::sqrt(self.stiffness));
        let upright = Pose {
            place: state.pose.place,
            turn: about_z(goal),
        };
        let off = skeg::manifold::Manifold::minus(&upright, &state.pose);
        let wanted = state.pose.turn.inverse() * (Vector3::z() * now.wish.turning);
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
        })
    }

    /// Whether a sole should stand, but there is no ground.
    fn is_lost(&self, sole: usize) -> bool {
        self.memory.lost[sole] >= LOST[usize::from(self.memory.stood[sole])]
    }

    fn rhythm(&self) -> Rhythm<G> {
        self.memory
            .what
            .map_or(Rhythm::STANDS, |what| self.moves[what])
    }

    fn push(&self) -> f64 {
        self.memory.what.map_or(1.0, |what| self.pushes[what])
    }

    fn stands(&self, sole: usize) -> bool {
        self.memory.early[sole] || self.rhythm().stands(sole, self.memory.phase)
    }

    /// Starts to move, goes over to another move, or stops.
    fn choose(
        &mut self,
        now: &Want,
        center: &Vector3<f64>,
        moving: &Vector3<f64>,
        soles: &[Vector3<f64>; G],
        looks: f64,
    ) {
        let ahead = self.planner.ahead();
        let lump = ahead.lump;
        let middle = soles.iter().sum::<Vector3<f64>>() / G as f64;
        // Where it would come to rest. (The capture point.)
        let rate = ComplexField::sqrt(lump.gravity / lump.height);
        let rest = about_z(-looks) * (center + moving / rate - middle);
        let is_still = now.wish.moving.norm() < 1e-3 && now.wish.turning.abs() < 1e-3;
        let Some(what) = self.memory.what else {
            let is_calm = rest.x.abs() < lump.sole[0].max(0.03) && rest.y.abs() < 0.05;
            if is_still && is_calm {
                return;
            }
            // The first foot to lift is the one that carries less.
            let rhythm = self.moves[now.what];
            let lifts = (0..G)
                .max_by(|a, b| {
                    let far = |g: usize| (soles[g] - center - moving / rate).xy().norm();
                    far(*a).total_cmp(&far(*b))
                })
                .unwrap_or(0);
            self.memory.what = Some(now.what);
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
        } else if self.moves[what].fits(&self.moves[now.what], self.memory.phase) {
            self.memory.what = Some(now.what);
        }
    }

    /// The time goes on.
    fn go_on(&mut self, touching: &[bool; G], speeds: &[Vector3<f64>; G], dt: f64) {
        let rhythm = self.rhythm();
        let next = fraction(self.memory.phase + dt * self.memory.rate / rhythm.seconds);
        // Somebody has to stand. If a foot is late, the others wait for it, but only if there is always one on the ground.
        let stays_down = rhythm.stays * G as f64 >= 1.0;
        let waits = stays_down
            && (0..G).any(|g| self.memory.lost[g] > 0.0 && !self.memory.stood[g])
            && (0..G).any(|g| touching[g] && self.stands(g) && !rhythm.stands(g, next));
        if self.memory.what.is_some() && !waits {
            self.memory.phase = next;
        }
        for g in 0..G {
            let planned = rhythm.stands(g, self.memory.phase);
            if planned {
                self.memory.early[g] = false;
            } else {
                let part =
                    (rhythm.since(g, self.memory.phase) - rhythm.stays) / (1.0 - rhythm.stays);
                if touching[g] && speeds[g].norm() < STOPPED && part > 1.0 - EARLY {
                    self.memory.early[g] = true;
                }
            }
            self.memory.stood[g] = self.stands(g) && (touching[g] || self.memory.stood[g]);
            self.memory.lost[g] = if touching[g] || !self.stands(g) {
                0.0
            } else {
                self.memory.lost[g] + dt
            };
        }
    }

    /// Tells the planner what should happen from now on.
    fn look_ahead(
        &mut self,
        wants: &impl Fn(f64) -> Want,
        missing: &[bool; G],
        (level, height): (f64, impl Fn(&Vector2<f64>) -> f64),
        center: &Vector3<f64>,
        heading: f64,
        inertia: Matrix3<f64>,
    ) {
        let (what, mut phase) = (self.memory.what, self.memory.phase);
        let mut early = self.memory.early;
        let mut heading = heading;
        let seconds = self.planner.ahead().seconds;
        let part = seconds / PARTS as f64;
        let above = self.planner.ahead().lump.height;
        let mut place = center.xy();
        let mut now = what;
        for k in 0..H {
            let want = wants(k as f64 * seconds);
            let mut beat = Beat {
                stands: [0.0; G],
                shares: [0.0; G],
                moving: Vector2::zeros(),
                heading: 0.0,
                height: 0.0,
                bends: now.is_some(),
            };
            for i in 0..PARTS {
                let rhythm = now.map_or(Rhythm::STANDS, |what| self.moves[what]);
                let push = now.map_or(1.0, |what| self.pushes[what]);
                let down: [bool; G] = core::array::from_fn(|g| {
                    let planned = rhythm.stands(g, phase);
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
                phase = fraction(phase + part / rhythm.seconds);
                heading += want.wish.turning * part;
                // It goes over to the next move as soon as that has the same feet on the ground.
                if now.is_some_and(|what| self.moves[what].fits(&self.moves[want.what], phase)) {
                    now = Some(want.what);
                }
            }
            beat.moving = (about_z(heading) * (want.wish.moving + self.memory.trim).push(0.0)).xy();
            // Its center of mass goes along the ground.
            place += beat.moving * seconds;
            beat.height = height(&place) + above;
            beat.heading = heading;
            self.planner.ahead_mut().beats[k] = beat;
        }
        let ahead = self.planner.ahead_mut();
        ahead.ground = level;
        ahead.turns_like(inertia);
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
                .map_or_else(Vector3::z, |spot| spot.up);
            return Step::Stands(up);
        }
        let rhythm = self.rhythm();
        let seconds = (1.0 - rhythm.stays) * rhythm.seconds;
        let since = (rhythm.since(g, self.memory.phase) - rhythm.stays) * rhythm.seconds;
        // It turns with the robot until it lands.
        let turning = self.memory.heading.unwrap_or(looks);
        let goal = self.memory.goals[g] + (about_z(turning) * self.corners[f].push(0.0)).xy();
        let height = height(&goal);
        let way = swing(
            foot,
            &goal.push(height),
            false,
            None,
            rhythm.lift,
            None,
            [since, seconds].map(|x| x / self.memory.rate),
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
