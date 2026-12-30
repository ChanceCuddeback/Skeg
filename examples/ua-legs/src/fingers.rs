//! A humanoid that looks for something on a table, walks to it, picks it up with the fingers of its right hand and walks away with it.
//!
//! Nobody tells it what that is, where, how large, how heavy or how slippery. It believes only this: it stands upright on something flat, and it fits into a hand.

use skeg::{
    manifold::Manifold,
    nalgebra::{SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{
    Aim, Effort, Floating, Joints, Limb, Limbs, Pose, Pull, Reach, Sought, State, Wish,
};

use crate::{
    approach::{Approach, At},
    g1::{self, CORNERS, Control, JOINTS, NEAR, PARTS, Part, standing},
    g1_links::{LIMBS, PAIRS},
    smooth::Smooth,
};

/// How many joints its right hand has: three in the thumb, two in the lower and two in the upper finger.
pub const FINGERS: usize = 7;
/// The last link of its right arm.
const LINK: usize = 28;
/// The palm without its fingers: its mass, its center, and its inertia. (From `py/mujoco_fingers.py --shapes`, like the next one.)
const PALM: (f64, [f64; 3], [f64; 6]) = (
    0.457_415,
    [0.088_551, -0.002_122, -0.000_375],
    [3.25e-4, 2.765e-5, 8.342e-6, 1.059e-3, -1.635e-7, 8.953e-4],
);
/// The same with open fingers.
const HAND: (f64, [f64; 3], [f64; 6]) = (
    0.781_123,
    [0.098_834, 0.004_431, -0.000_089],
    [8.132e-4, 2.663e-4, 6.149e-6, 2.198e-3, 3.977e-7, 2.225e-3],
);
/// Where the middle of a thin thing is if it touches the palm between the thumb and the fingers, in m. It is thicker by its radius to the left.
const POCKET: [f32; 3] = [0.125, 0.017, 0.0];
/// Which way each joint closes, and how hard it pulls then, in N m. The thumb has to stand up to two fingers, and it can do 1.4.
const CLOSES: [f32; FINGERS] = [0.0, -0.6, -0.6, 0.55, 0.55, 0.55, 0.55];
/// If the four joints of both fingers are bent by more than that together, there is nothing in the hand, in rad. (Without anything, they get to 6.6.)
const EMPTY: f32 = 5.6;
/// Once they have something, its fingers stay where they are, with so much for each rad that they are off, in N m. If they only pulled, the thumb would give way to the two fingers bit by bit.
const HOLDS: f32 = 8.0;
/// If both fingers are bent by so much more than that together, the thing has slipped away, in rad.
const SLIPS: f32 = 0.5;
/// What pulls its hand away from its goal all the time, such as a weight or friction, it learns within about so many s. It never aims further beyond the goal than so much, in m and in rad.
const LEARNS: f32 = 0.4;
const BEYOND: [f32; 2] = [0.05, 0.6];
/// How fast its hand goes, and how fast it goes sideways to the thing, in m/s.
const REACHES: f32 = 0.25;
const SIDEWAYS: f32 = 0.08;
/// How fast it turns, in rad/s.
const TURNS: f32 = 1.0;
/// How far in front of the middle between its feet the thing should be, and how far to the right, in m.
const PLACE: [f32; 2] = [0.4, 0.17];
/// How far to the right of the thing its palm passes, in m.
const PASSES: f32 = 0.08;
/// How close its palm goes to the thing, in m. If that is much more, its fingers do not get around it. If it is less, the palm may push something slim over, because the camera is off by some mm.
const CLOSE: f32 = 0.01;
/// It stands still if its body has been slower than that, in m/s, for so long, in s. While it still steps, it is about ten times as fast.
const STILL: (f32, f32) = (0.05, 0.5);
/// How long its fingers close before it lifts, in s.
const GRIPS: f32 = 1.2;
/// How high it lifts the thing, in m, and how fast, in m/s.
const LIFTS: [f32; 2] = [0.12, 0.08];
/// How long it takes its hand to follow if its body goes up or down, in s.
const RISES: f32 = 0.7;
/// How much it counts that it does not turn as a whole on the way, compared to [`g1::calm`].
const CALM: f32 = 0.5;
/// How fast it changes its pace, in m/s² and rad/s².
const SPEEDS_UP: f32 = 0.25;

fn with_hand((mass, center, inertia): (f64, [f64; 3], [f64; 6])) -> Floating<f64, JOINTS> {
    let mut parts = PARTS;
    parts[LINK] = Part {
        mass,
        center,
        inertia,
        ..parts[LINK]
    };
    g1::robot_of(&parts)
}

/// The humanoid with fingers on its right hand, as if these were one part with its palm.
pub fn robot() -> Floating<f64, JOINTS> {
    with_hand(HAND)
}

/// The same without fingers, for a simulation that adds them.
pub fn without_fingers() -> Floating<f64, JOINTS> {
    with_hand(PALM)
}

/// Its hands, a bit larger than they are, so that it does not take them for something on the table.
pub fn hands() -> [Limb<f64>; 3] {
    let limb = |link, ends: [[f64; 3]; 2], radius| Limb {
        link: Some(link),
        ends: ends.map(Vector3::from),
        radius,
    };
    [
        limb(21, [[0.06, -0.01, 0.01], [0.15, -0.01, 0.01]], 0.06),
        limb(LINK, [[0.06, 0.0, 0.0], [0.2, 0.0, 0.0]], 0.06),
        limb(LINK, [[0.065, 0.03, 0.0], [0.065, 0.1, 0.0]], 0.035),
    ]
}

/// The place between its thumb and its fingers.
fn pocket() -> Reach<f32> {
    Reach {
        link: Some(LINK),
        at: Pose {
            place: Vector3::from(POCKET),
            turn: UnitQuaternion::identity(),
        },
        weights: [5.0, 0.5],
    }
}

/// Something on a table, as the camera sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thing {
    /// Its middle, in the room.
    pub place: Vector3<f32>,
    /// Half of how wide it is, and how high it is, in m.
    pub size: Vector2<f32>,
}

impl Thing {
    /// Finds what stands on the most usual height among some points. `None` if there is nothing, or something that does not fit into a hand.
    pub fn find(points: &[Vector3<f32>]) -> Option<Self> {
        /// How many points have to be on the table, and how many on the thing.
        const MANY: [usize; 2] = [100, 12];
        /// Points at about the same height, and points that are surely above the table, in m.
        const SAME: f32 = 0.012;
        const ABOVE: f32 = 0.035;
        /// Half of the width of the widest thing that fits into its hand, in m.
        const WIDE: f32 = 0.045;
        let mut heights: Vec<f32> = points.iter().map(|point| point.z).collect();
        heights.sort_by(f32::total_cmp);
        let close = |z: f32| {
            heights.partition_point(|x| *x <= z + SAME) - heights.partition_point(|x| *x < z - SAME)
        };
        let table = *heights.iter().max_by_key(|z| close(**z))?;
        if close(table) < MANY[0] {
            return None;
        }
        // Nearly the lowest and nearly the highest of some numbers.
        let extent = |mut x: Vec<f32>| {
            x.sort_by(f32::total_cmp);
            let at = |part: f32| x[((x.len() - 1) as f32 * part).round() as usize];
            [at(0.03), at(0.97)]
        };
        let on_it: Vec<_> = points.iter().filter(|p| p.z > table + ABOVE).collect();
        if on_it.len() < MANY[1] {
            return None;
        }
        let top = extent(on_it.iter().map(|p| p.z).collect())[1];
        // From the front, only one side of it is there to see. But its top is all there.
        let top_points: Vec<_> = on_it.iter().filter(|p| p.z > top - 0.015).collect();
        let [x, y] = [0, 1].map(|axis| extent(top_points.iter().map(|p| p[axis]).collect()));
        let middle = |[low, high]: [f32; 2]| f32::midpoint(low, high);
        let half = ((x[1] - x[0]) + (y[1] - y[0])) / 4.0;
        // What is too wide for a hand is something else too, such as its own arm next to the thing.
        if half > WIDE {
            return None;
        }
        let height = top - table;
        Some(Self {
            place: Vector3::new(middle(x), middle(y), table + height / 2.0),
            size: Vector2::new(half, height),
        })
    }
}

/// What it does now. Times are in s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Doing {
    /// It stands and looks around.
    Looks {
        /// Since when.
        since: f32,
    },
    /// It walks there.
    Goes,
    /// It waits until its body stands still, with its hand next to the table.
    Waits {
        /// Since when its body stands still.
        since: f32,
    },
    /// Its hand goes past the right side of the thing.
    Passes {
        /// Since when.
        since: f32,
    },
    /// Its hand goes to the left until the thing is between its thumb and its fingers.
    Meets {
        /// Since when.
        since: f32,
    },
    /// Its fingers close.
    Grips {
        /// Since when.
        since: f32,
    },
    /// Its hand goes up.
    Lifts {
        /// How far up, in m.
        by: f32,
    },
    /// It walks away with the thing.
    Leaves {
        /// Since when.
        since: f32,
    },
    /// There is nothing in its hand. It steps back and begins again.
    Misses {
        /// Since when.
        since: f32,
    },
}

/// Looks for something, walks to it, picks it up and walks away with it.
#[derive(Clone, Debug)]
pub struct Picker {
    robot: Floating<f32, JOINTS>,
    /// What it does.
    pub doing: Doing,
    /// The thing as it saw it last.
    pub seen: Option<Thing>,
    looked: f32,
    approach: Approach,
    /// Its pelvis without its swaying, since it raised its hand.
    smooth: Option<Smooth>,
    /// Where its hand should be, in the axes of that, and up from where the pelvis is if it stands.
    goal: Option<Pose<f32>>,
    sought: Option<Sought<f32>>,
    /// How far it aims beyond its goal: along the axes of the room, and about those of its hand.
    beyond: [Vector3<f32>; 2],
    /// How fast it walks ahead and turns with the thing.
    pace: [f32; 2],
    /// For how long its hand has been empty, in s.
    empty: f32,
    /// How much its fingers pull, from 0 to 1.
    pulls: f32,
    /// How they were bent when they had the thing.
    held: Option<SVector<f32, FINGERS>>,
    /// For how long it walks on with the thing after it has turned around, in s.
    walks: f32,
    /// How high its pelvis is if it stands.
    height: f32,
}

impl Default for Picker {
    fn default() -> Self {
        Self::new()
    }
}

impl Picker {
    /// It has seen nothing yet.
    pub fn new() -> Self {
        Self {
            robot: robot().cast(),
            doing: Doing::Looks { since: 0.0 },
            seen: None,
            looked: 0.0,
            approach: Approach::new(),
            smooth: None,
            goal: None,
            sought: None,
            beyond: [Vector3::zeros(); 2],
            pace: [0.0; 2],
            empty: 0.0,
            pulls: 0.0,
            held: None,
            walks: 5.0,
            height: standing::<f32>().pose.place.z,
        }
    }

    /// The same, but it walks on for so many `seconds` with the thing.
    #[must_use]
    pub const fn walks_on(mut self, seconds: f32) -> Self {
        self.walks = seconds;
        self
    }

    /// Says where it wants to walk, from what the camera saw lately and from how far its fingers are bent. `seconds` is how long the last step took.
    pub fn step<'a>(
        &mut self,
        now: f32,
        seconds: f32,
        state: &State<f32, JOINTS>,
        points: impl Iterator<Item = &'a (f32, Vector3<f32>)>,
        fingers: &Joints<f32, FINGERS>,
    ) -> Wish<f32> {
        let ahead = state.pose.turn * Vector3::x();
        let heading = ahead.y.atan2(ahead.x);
        let place = state.pose.place.xy();
        let smooth = self.smooth.unwrap_or_else(|| Smooth::new(place, heading));
        let (own, base) = (smooth.turn(), smooth.place.push(self.height));
        if matches!(self.doing, Doing::Looks { .. } | Doing::Goes) && now - self.looked > 0.1 {
            self.looked = now;
            let feet = state.pose.place.z - self.height;
            let points: Vec<_> = points
                .map(|(_, point)| *point)
                .filter(|p| p.z > feet + 0.4 && (p - state.pose.place).xy().norm() < 1.8)
                .collect();
            if let Some(new) = Thing::find(&points) {
                // One look alone is a bit off.
                self.seen = Some(self.seen.map_or(new, |old| Thing {
                    place: old.place + (new.place - old.place) * 0.2,
                    size: old.size + (new.size - old.size) * 0.2,
                }));
            }
        }
        let mut wish = Wish {
            moving: Vector2::zeros(),
            turning: 0.0,
        };
        let Some(seen) = self.seen else {
            return wish;
        };
        // Its fingers go around the thing at the middle of its height, but they need some room above the table.
        let half = seen.size.y / 2.0;
        let up = (0.06 - half).max(0.0);
        // Where its pocket should be if the thing is so far to the left of its palm.
        let beside = |away: f32| {
            let thing = own.inverse() * (seen.place - base);
            thing + Vector3::new(0.0, -(seen.size.x + away), up)
        };
        let closes = matches!(
            self.doing,
            Doing::Grips { .. } | Doing::Lifts { .. } | Doing::Leaves { .. }
        );
        let wanted = if closes { 1.0 } else { 0.0 };
        gently(&mut self.pulls, wanted, 3.0 * seconds);
        let (mut goal, mut fast) = (None, REACHES);
        let before = self.goal;
        match &mut self.doing {
            Doing::Looks { since } => {
                if now - *since > 1.5 {
                    self.doing = Doing::Goes;
                }
            }
            Doing::Goes => {
                // It comes from where it stands, as the thing looks the same from everywhere.
                let to = Pose {
                    place: seen.place - Vector3::new(PLACE[0], -PLACE[1], 0.0),
                    turn: UnitQuaternion::identity(),
                };
                let at;
                (wish, at) = self.approach.step(now, seconds, &self.robot, state, &to);
                let side = -PLACE[1] - seen.size.x - PASSES;
                let height = seen.place.z + up - base.z;
                goal = match at {
                    At::Far => None,
                    At::Raises => Some(Vector3::new(0.12, side, height + 0.05)),
                    At::Near | At::There => Some(Vector3::new(0.2, side, height + 0.02)),
                };
                if goal.is_none() {
                    self.goal = None;
                }
                if at == At::There {
                    self.doing = Doing::Waits { since: now };
                }
            }
            Doing::Waits { since } => {
                if state.speeds.moving.norm() > STILL.0 {
                    *since = now;
                }
                if now - *since > STILL.1 {
                    self.doing = Doing::Passes { since: now };
                }
            }
            Doing::Passes { since } => {
                goal = Some(beside(PASSES));
                if now - *since > 2.5 {
                    self.doing = Doing::Meets { since: now };
                }
            }
            Doing::Meets { since } => {
                (goal, fast) = (Some(beside(CLOSE)), SIDEWAYS);
                if now - *since > 0.7 + (PASSES - CLOSE) / SIDEWAYS {
                    self.doing = Doing::Grips { since: now };
                }
            }
            Doing::Grips { since } => {
                if now - *since > GRIPS {
                    self.held = Some(fingers.positions);
                    self.doing = Doing::Lifts { by: 0.0 };
                }
            }
            Doing::Lifts { by } => {
                *by += LIFTS[1] * seconds;
                if let Some(goal) = &mut self.goal {
                    goal.place.z += LIFTS[1] * seconds;
                }
                if *by >= LIFTS[0] {
                    self.doing = Doing::Leaves { since: now };
                }
            }
            Doing::Leaves { since } => {
                // Up a ramp, its hand goes up, too.
                self.height += (state.pose.place.z - self.height) * (seconds / RISES).min(1.0);
                let (ahead, turning) = match now - *since {
                    t if t < 0.5 => (0.0, 0.0),
                    t if t < 4.0 => (-0.2, 0.0),
                    t if t < 8.0 => (0.0, 0.4),
                    t if t < 8.0 + self.walks => (0.25, 0.0),
                    _ => (0.0, 0.0),
                };
                gently(&mut self.pace[0], ahead, SPEEDS_UP * seconds);
                gently(&mut self.pace[1], turning, SPEEDS_UP * seconds);
                wish = Wish {
                    moving: Vector2::new(self.pace[0], 0.0),
                    turning: self.pace[1],
                };
            }
            Doing::Misses { since } => {
                self.pace = [0.0; 2];
                if now - *since < 2.0 {
                    wish.moving.x = -0.15;
                } else {
                    self.goal = None;
                }
                if now - *since > 3.0 {
                    (self.seen, self.approach) = (None, Approach::new());
                    self.height = standing::<f32>().pose.place.z;
                    self.doing = Doing::Looks { since: now };
                }
            }
        }
        // Fingers that close all the way have nothing between them.
        let bent = |positions: &SVector<f32, FINGERS>| positions.fixed_rows::<4>(3).sum();
        let most = |held| (bent(held) + SLIPS).min(EMPTY);
        let is_empty = self.held.as_ref().map(most) < Some(bent(&fingers.positions));
        if matches!(self.doing, Doing::Lifts { .. } | Doing::Leaves { .. }) && is_empty {
            self.empty += seconds;
            if self.empty > 0.2 {
                self.held = None;
                self.doing = Doing::Misses { since: now };
            }
        } else {
            self.empty = 0.0;
        }
        if let Some(wanted) = goal {
            let start = pocket().pose(&self.robot, state);
            let now = self.goal.get_or_insert_with(|| Pose {
                place: own.inverse() * (start.place - base),
                turn: own.inverse() * start.turn,
            });
            let way = wanted - now.place;
            now.place += way * (fast * seconds / way.norm().max(1e-6)).min(1.0);
            let part = (TURNS * seconds / now.turn.angle().max(1e-6)).min(1.0);
            now.turn *= now.turn.inverse().powf(part);
        }
        // As long as the thing is on the table, its hand stays where it is in the room, however its body sways. Then it goes along with its body, but not with each step.
        self.smooth = self.goal.map(|_| {
            let mut smooth = smooth;
            match self.doing {
                Doing::Waits { .. }
                | Doing::Passes { .. }
                | Doing::Meets { .. }
                | Doing::Grips { .. }
                | Doing::Lifts { .. } => smooth.stay(),
                _ => smooth.follow(seconds, place, heading, &wish),
            }
            smooth
        });
        let here = pocket().pose(&self.robot, state);
        let goal = self.smooth.zip(self.goal);
        self.sought = goal.map(|(smooth, goal)| {
            let mut sought = smooth.carries(&goal, self.height);
            // How its goal moves counts, too. Otherwise, the hand stays behind, learns to aim beyond the goal, and goes too far when the goal stops.
            if let Some(before) = before.filter(|_| seconds > 0.0) {
                sought.moving += smooth.turn() * (goal.place - before.place) / seconds;
            }
            let missing = sought.pose.minus(&here);
            for (i, (beyond, most)) in self.beyond.iter_mut().zip(BEYOND).enumerate() {
                *beyond += missing.fixed_rows::<3>(3 * i) * (seconds / LEARNS);
                *beyond = beyond.cap_magnitude(most);
            }
            sought.pose.place += self.beyond[0];
            sought.pose.turn *= UnitQuaternion::from_scaled_axis(self.beyond[1]);
            sought
        });
        if self.sought.is_none() {
            self.beyond = [Vector3::zeros(); 2];
        }
        wish
    }

    /// What the motors of its fingers should do, in N m. If they are open, they stay straight. If they close, they pull a bit all the time, so they go around whatever is there. Then they stay like that.
    pub fn grip(&self, fingers: &Joints<f32, FINGERS>) -> SVector<f32, FINGERS> {
        let Joints { positions, speeds } = fingers;
        SVector::from_fn(|i, _| {
            let opens = -3.0 * positions[i];
            let part = if CLOSES[i] == 0.0 { 0.0 } else { self.pulls };
            let stays = self
                .held
                .map_or(0.0, |held| HOLDS * (held[i] - positions[i]));
            opens * (1.0 - part) + (CLOSES[i] + stays) * part - 0.05 * speeds[i]
        })
    }

    /// What its other motors have to do, without hitting itself.
    pub fn effort(
        &self,
        control: &Control<f32>,
        limbs: &Limbs<f32, { LIMBS.len() }, { PAIRS.len() }>,
        state: &State<f32, JOINTS>,
        aim: &Aim<f32, JOINTS, CORNERS>,
    ) -> Option<Effort<f32, JOINTS, CORNERS>> {
        let pulls = self.sought.map_or([None; 6], |sought| {
            pocket().pulls(&self.robot, state, &sought, 150.0)
        });
        let bounds = limbs.bounds::<JOINTS, NEAR>(&self.robot, state);
        if !matches!(self.doing, Doing::Leaves { .. }) {
            return control.step_towards::<6, 36, NEAR, { 98 + NEAR }>(state, aim, &pulls, &bounds);
        }
        // On the way, it should not turn as a whole. That counts half as much as without anything in its hand. Otherwise, its arms fight against that.
        let calm = g1::calm(&self.robot, state).map(|pull| {
            pull.map(|pull| Pull {
                weight: pull.weight * CALM,
                ..pull
            })
        });
        let all = core::array::from_fn(|i| if i < 6 { pulls[i] } else { calm[i - 6] });
        control.step_towards::<9, 39, NEAR, { 98 + NEAR }>(state, aim, &all, &bounds)
    }
}

/// Changes a number, but not by more than that.
fn gently(now: &mut f32, wanted: f32, most: f32) {
    *now += (wanted - *now).clamp(-most, most);
}
