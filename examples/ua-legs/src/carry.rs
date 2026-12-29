//! A humanoid that looks for a box on a table, walks to it, lifts it between its hands and walks away with it.
//!
//! Nobody tells it where the box is, how large, how heavy or how slippery. It believes only this: there is a box with a flat top on something flat, it is the highest thing in front, and it fits between two hands.

use std::array::from_fn;

use skeg::{
    Elapsed,
    nalgebra::{Matrix, Rotation2, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{
    Aim, Effort, Foot, Limb, Limbs, Load, Noise, Pose, Reach, Sought, State, Touch, Whole, Wish,
};

use crate::{
    g1::{CORNERS, Control, JOINTS, NEAR, feet, inertial, robot, standing},
    g1_links::{LIMBS, PAIRS},
};

/// What it feels: the four corners of each foot, and both palms.
pub const FELT: usize = CORNERS + 2;
/// The middle of the palm of its right hand on the last link of that arm, in m. (From the shape of the rubber hand in `MuJoCo` Menagerie.) The left one is the mirror image.
const PALM: [f64; 3] = [0.11, 0.045, 0.01];
/// How far the front of the box should be from the middle between its feet, in m. (Its pelvis goes back if its arms reach out, but its feet stay where they are.)
const AHEAD: f32 = 0.19;
/// It first stops so much further back, and only goes closer if it stands straight in front of the box.
const BEFORE: f32 = 0.28;
/// How long it takes to raise its hands, in s.
const RAISES: f32 = 2.5;
/// How far its hands stay away from the box before they close, in m.
const APART: f32 = 0.07;
/// How fast its hands go, and how fast they close, in m/s.
const REACHES: f32 = 0.3;
const CLOSES: f32 = 0.08;
/// How fast they turn, in rad/s.
const TURNS: f32 = 1.0;
/// A palm that feels so much touches something, in N.
const TOUCHES: f32 = 6.0;
/// How hard it presses at first, and at most, in N, and how fast that grows, in N/s.
const PRESSES: [f32; 2] = [40.0, 50.0];
const HARDER: f32 = 40.0;
/// It believes that the box is as slippery as that.
const FRICTION: f32 = 0.3;
/// How high it lifts the box, in m, and how fast, in m/s.
const LIFTS: [f32; 2] = [0.12, 0.08];
/// How far the box stays in front of the middle of its pelvis, in m.
const CHEST: f32 = 0.2;
/// How fast it changes its pace with the box, in m/s² and rad/s².
const SPEEDS_UP: f32 = 0.25;
/// How long it takes the mean of what its hands feel, in s.
const MEAN: f32 = 0.1;
/// How long it takes the mean of what they carry, in s.
const CALM: f32 = 0.5;

/// Feels what pushes its feet and its palms.
///
/// It expects each push in the middle of a palm. If something presses 2 cm beside that, the push seems to be off by up to half.
pub fn touch() -> Touch<f32, JOINTS, FELT, { 3 * FELT }> {
    let soles = feet::<f32>(1.0);
    let points = from_fn(|f| {
        if f < CORNERS {
            soles[f]
        } else {
            let palm = palm(f - CORNERS);
            Foot {
                link: palm.link,
                at: palm.at.place,
                friction: 1.0,
                strongest: 400.0,
            }
        }
    });
    let noise = Noise {
        speeds: 0.05,
        torques: 1.0,
    };
    Touch::new(robot().cast(), points, inertial(), noise, 40.0, 0.008).without_loads()
}

/// The middle of the palm of its left (0) or right hand (1). Its fingers point along x, and its thumb up.
pub fn palm(side: usize) -> Reach<f32> {
    let [ahead, left, up] = PALM.map(|x| x as f32);
    Reach {
        link: Some(21 + 7 * side),
        at: Pose {
            place: Vector3::new(ahead, if side == 0 { -left } else { left }, up),
            turn: UnitQuaternion::identity(),
        },
        weights: [5.0, 0.5],
    }
}

/// Its hands, a bit larger than they are, so that it does not take them for a part of the box.
pub fn hands() -> [Limb<f64>; 2] {
    from_fn(|side| {
        let left = if side == 0 { -0.01 } else { 0.01 };
        Limb {
            link: Some(21 + 7 * side),
            ends: [0.06, 0.15].map(|ahead| Vector3::new(ahead, left, 0.01)),
            radius: 0.06,
        }
    })
}

/// A box that it saw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crate {
    /// Its middle, in the room.
    pub place: Vector3<f32>,
    /// Where it looks from above, closest to where the robot does, in rad.
    pub heading: f32,
    /// How long it is away from the robot, how wide and how high, in m.
    pub size: Vector3<f32>,
}

impl Crate {
    /// Finds the highest flat thing among some points and what is below it. `heading` is where the robot looks. `None` if there is nothing like that.
    pub fn find(points: &[Vector3<f32>], heading: f32) -> Option<Self> {
        /// How many points have to be at about the same height, and what about the same is, in m.
        const MANY: usize = 40;
        const SAME: f32 = 0.012;
        let mut heights: Vec<f32> = points.iter().map(|point| point.z).collect();
        heights.sort_by(f32::total_cmp);
        let close = |z: f32| {
            heights.partition_point(|x| *x <= z + SAME) - heights.partition_point(|x| *x < z - SAME)
        };
        // That is where it begins from above. The most points are a bit below.
        let edge = *heights.iter().rev().find(|z| close(**z) >= MANY)?;
        let top = *heights
            .iter()
            .filter(|z| (edge - **z).abs() < 2.0 * SAME)
            .max_by_key(|z| close(**z))?;
        let on_top: Vec<Vector2<f32>> = points
            .iter()
            .filter(|point| (point.z - top).abs() < 1.5 * SAME)
            .map(Matrix::xy)
            .collect();
        // The smallest rectangle around nearly all of them.
        let extent = |x: &mut Vec<f32>| {
            const CUT: f32 = 0.02;
            x.sort_by(f32::total_cmp);
            let at = |part: f32| x[((x.len() - 1) as f32 * part).round() as usize];
            let (low, high) = (at(CUT), at(1.0 - CUT));
            (f32::midpoint(low, high), (high - low) / (1.0 - 2.0 * CUT))
        };
        let (_, turn, middle, size) = (-45..45)
            .map(|degrees| {
                let turn = heading + (degrees as f32).to_radians();
                let back = Rotation2::new(-turn);
                let own: Vec<_> = on_top.iter().map(|point| back * point).collect();
                let [along, aside] =
                    [0, 1].map(|axis| extent(&mut own.iter().map(|point| point[axis]).collect()));
                let middle = Vector2::new(along.0, aside.0);
                let size = Vector2::new(along.1, aside.1);
                (size.x * size.y, turn, middle, size)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))?;
        let middle = Rotation2::new(turn) * middle;
        // What it stands on is the most usual height around it, below its top.
        let near: Vec<f32> = points
            .iter()
            .filter(|point| (point.xy() - middle).norm() < size.norm() / 2.0 + 0.3)
            .map(|point| point.z)
            .filter(|z| *z < top - 0.05)
            .collect();
        let below = near
            .iter()
            .map(|z| (near.iter().filter(|x| (*x - z).abs() < SAME).count(), *z))
            .max_by_key(|(count, _)| *count)
            .filter(|(count, _)| *count >= MANY / 2)?
            .1;
        let height = top - below;
        Some(Self {
            place: middle.push(below + height / 2.0),
            heading: turn,
            size: size.push(height),
        })
    }

    /// Its own axes: away from the robot, to the left and up.
    fn turn(&self) -> UnitQuaternion<f32> {
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), self.heading)
    }
}

/// What it does now. Times are in s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Doing {
    /// It stands and looks for the box.
    Looks {
        /// Since when.
        since: f32,
    },
    /// It walks to the box. `since` is when it got there.
    Goes {
        /// Since when it is there.
        since: Option<f32>,
    },
    /// Its hands go to both sides of the box, and it stands.
    Reaches {
        /// Since when.
        since: f32,
    },
    /// Its hands go towards each other until both feel the box, so far, in m.
    Closes {
        /// How far they have gone, in m.
        by: f32,
    },
    /// It presses harder and harder, and then goes up, so far, in m.
    Lifts {
        /// How far up, in m.
        by: f32,
    },
    /// It walks away with the box.
    Leaves {
        /// Since when.
        since: f32,
    },
    /// It lost the box, steps back and begins again.
    Loses {
        /// Since when.
        since: f32,
    },
}

/// What a hand should do: where it goes, and how the box should push it, in N, in the room.
#[derive(Clone, Copy, Debug)]
struct Task {
    sought: Sought<f32>,
    push: Vector3<f32>,
}

/// Looks for a box, walks to it, lifts it and walks away with it.
#[derive(Clone, Debug)]
pub struct Carrier {
    robot: skeg_body::Floating<f32, JOINTS>,
    soles: [Foot<f32>; CORNERS],
    /// What it does.
    pub doing: Doing,
    /// The box as it saw it last.
    pub seen: Option<Crate>,
    looked: f32,
    /// Where each hand should be, in the axes of its pelvis from above, and up from where the pelvis is if it stands.
    goals: Option<[Vector3<f32>; 2]>,
    /// How its hands should be turned, as seen from above.
    turn: f32,
    /// How each hand is turned on the way there, in the same axes as `goals`.
    turns: [UnitQuaternion<f32>; 2],
    /// What pushes each hand, on average.
    felt: [Vector3<f32>; 2],
    /// How much more pulls a hand up than down, on a slower average of both, in N.
    weigh: f32,
    /// How far its palms were apart when it had the box.
    wide: Option<f32>,
    /// How hard it presses, in N.
    pub presses: f32,
    tasks: [Option<Task>; 2],
    /// How much further than its goal it has to walk, so that it stands there after that, in m.
    lead: Vector2<f32>,
    /// How far its goal is away on average, in m.
    still: Vector2<f32>,
    /// Since when it raises its hands and goes closer, because it stood straight in front of the box.
    near: Option<f32>,
    /// For how long nothing has pressed back, in s.
    empty: f32,
    /// How fast it walks ahead and turns with the box.
    pace: [f32; 2],
    /// How high its pelvis is if it stands.
    height: f32,
}

impl Default for Carrier {
    fn default() -> Self {
        Self::new()
    }
}

impl Carrier {
    /// It has seen nothing yet.
    pub fn new() -> Self {
        Self {
            robot: robot().cast(),
            soles: feet(1.0),
            doing: Doing::Looks { since: 0.0 },
            seen: None,
            looked: 0.0,
            goals: None,
            turn: 0.0,
            turns: [UnitQuaternion::identity(); 2],
            felt: [Vector3::zeros(); 2],
            weigh: 0.0,
            wide: None,
            presses: 0.0,
            tasks: [None; 2],
            lead: Vector2::zeros(),
            still: Vector2::zeros(),
            near: None,
            empty: 0.0,
            pace: [0.0; 2],
            height: standing::<f32>().pose.place.z,
        }
    }

    /// Says where it wants to walk, from what the camera saw lately and from what pushes its palms, in N, both in the room.
    pub fn step<'a>(
        &mut self,
        now: f32,
        state: &State<f32, JOINTS>,
        points: impl Iterator<Item = &'a (f32, Vector3<f32>)>,
        grips: &[Vector3<f32>],
        time: Elapsed<f32>,
    ) -> Wish<f32> {
        let seconds = time.since_last;
        let ahead = state.pose.turn * Vector3::x();
        let heading = ahead.y.atan2(ahead.x);
        let own = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), heading);
        let base = state.pose.place.xy().push(self.height);
        for (side, push) in grips.iter().enumerate() {
            self.felt[side] += (push - self.felt[side]) * (seconds / (MEAN + seconds));
        }
        // Each hand carries half. If each made up for what it feels itself, the one that feels more would push more, and turn the box.
        let half = f32::midpoint(self.felt[0].z, self.felt[1].z);
        self.weigh += (half - self.weigh) * (seconds / (CALM + seconds));
        if matches!(self.doing, Doing::Looks { .. } | Doing::Goes { .. }) && now - self.looked > 0.1
        {
            self.looked = now;
            let feet = state.pose.place.z - self.height;
            let points: Vec<_> = points
                .map(|(_, point)| *point)
                .filter(|point| {
                    point.z > feet + 0.3 && (point - state.pose.place).xy().norm() < 1.8
                })
                .collect();
            if let Some(new) = Crate::find(&points, heading) {
                // One look alone is a bit off.
                self.seen = Some(self.seen.map_or(new, |old| {
                    let part = 0.3;
                    Crate {
                        place: old.place + (new.place - old.place) * part,
                        heading: old.heading + around(new.heading - old.heading) * part,
                        size: old.size + (new.size - old.size) * part,
                    }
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
        // From the box outwards, for the left and the right hand.
        let sides = [1.0, -1.0].map(|side| seen.turn() * Vector3::y() * side);
        let apart = |more: f32| sides.map(|side| seen.place + side * (seen.size.y / 2.0 + more));
        // In the axes of the pelvis.
        let to_own = |place: Vector3<f32>| own.inverse() * (place - base);
        // The heavier it feels the box, the harder it presses.
        if matches!(self.doing, Doing::Lifts { .. } | Doing::Leaves { .. }) {
            let needed = (-self.weigh / FRICTION * 1.3).clamp(PRESSES[0], PRESSES[1]);
            self.presses += (needed - self.presses).min(HARDER * seconds);
        }
        let mut goals = None;
        match &mut self.doing {
            Doing::Looks { since } => {
                if now - *since > 1.5 {
                    self.doing = Doing::Goes { since: None };
                }
            }
            Doing::Goes { since } => {
                let far =
                    AHEAD + seen.size.x / 2.0 + if self.near.is_some() { 0.0 } else { BEFORE };
                let goal = seen.place - seen.turn() * Vector3::x() * far;
                let middle = self
                    .soles
                    .iter()
                    .map(|sole| self.robot.point(state, sole.link, &sole.at))
                    .sum::<Vector3<f32>>()
                    / CORNERS as f32;
                let missing = (own.inverse() * (goal - middle)).xy();
                // It sways while it stands.
                self.still += (missing - self.still) * (seconds / (CALM + seconds));
                let still = self.still;
                let missing = missing + self.lead;
                let turning = around(seen.heading - heading);
                let raises = self.near.is_some_and(|then| now - then < RAISES);
                if since.is_none() && !raises {
                    // With raised hands, it cannot go sideways as fast.
                    let most = if self.near.is_some() {
                        [0.12, 0.08]
                    } else {
                        [0.25, 0.15]
                    };
                    wish.moving = Vector2::from_fn(|i, _| missing[i].clamp(-most[i], most[i]));
                    wish.turning = (turning * 1.2).clamp(-0.4, 0.4);
                    if missing.norm() < 0.04 && turning.abs() < 0.07 {
                        *since = Some(now);
                    }
                }
                // Its hands are above the table before it gets there, and wide enough.
                let side = seen.size.y / 2.0 + 0.14;
                let up = seen.place.z - base.z + 0.03;
                let ahead = if raises { 0.2 } else { 0.3 };
                goals = self
                    .near
                    .map(|_| [1.0, -1.0].map(|left| Vector3::new(ahead, left * side, up)));
                if goals.is_none() {
                    self.goals = None;
                }
                self.turn = 0.0;
                // Where it stands is not where it was while it walked. If that is too far off, it goes that much further.
                if since.is_some_and(|then| now - then > 1.2) {
                    if still.x.abs() < 0.05 && still.y.abs() < 0.08 && turning.abs() < 0.1 {
                        if self.near.is_some() {
                            self.doing = Doing::Reaches { since: now };
                        } else {
                            (self.near, self.lead, *since) = (Some(now), Vector2::zeros(), None);
                        }
                    } else {
                        self.lead = (self.lead + still).map(|x| x.clamp(-0.15, 0.15));
                        if still.y.abs() > 0.1 || turning.abs() > 0.15 {
                            self.near = None;
                        }
                        *since = None;
                    }
                }
            }
            Doing::Reaches { since } => {
                goals = Some(apart(APART).map(to_own));
                self.turn = around(seen.heading - heading);
                if now - *since > 2.0 {
                    self.doing = Doing::Closes { by: 0.0 };
                }
            }
            Doing::Closes { by } => {
                *by += CLOSES * seconds;
                goals = Some(apart(APART - *by).map(to_own));
                self.turn = around(seen.heading - heading);
                let touches = (0..2).all(|side| self.felt[side].dot(&sides[side]) > TOUCHES);
                if touches || *by > APART + 0.06 {
                    self.doing = Doing::Lifts { by: 0.0 };
                    self.presses = TOUCHES;
                }
            }
            Doing::Lifts { by } => {
                if self.presses >= PRESSES[0] {
                    *by += LIFTS[1] * seconds;
                }
                if let Some(goals) = &mut self.goals
                    && self.presses >= PRESSES[0]
                {
                    for goal in goals {
                        goal.z += LIFTS[1] * seconds;
                        // Close to its chest, the box is easier to carry.
                        if goal.x > CHEST + seen.size.x / 2.0 {
                            goal.x -= LIFTS[1] * seconds;
                        }
                    }
                }
                if *by >= LIFTS[0] {
                    self.doing = Doing::Leaves { since: now };
                }
            }
            Doing::Leaves { since } => {
                let (ahead, turning) = match now - *since {
                    t if t < 0.5 => (0.0, 0.0),
                    t if t < 4.0 => (-0.2, 0.0),
                    t if t < 8.0 => (0.0, 0.4),
                    t if t < 13.0 => (0.25, 0.0),
                    _ => (0.0, 0.0),
                };
                // Slowly, so that the box does not swing.
                let gently = |now: &mut f32, wanted: f32| {
                    *now += (wanted - *now).clamp(-SPEEDS_UP * seconds, SPEEDS_UP * seconds);
                };
                gently(&mut self.pace[0], ahead);
                gently(&mut self.pace[1], turning);
                wish = Wish {
                    moving: Vector2::new(self.pace[0], 0.0),
                    turning: self.pace[1],
                };
            }
            Doing::Loses { since } => {
                self.goals = None;
                if now - *since < 2.0 {
                    wish.moving.x = -0.15;
                } else if now - *since > 3.0 {
                    (self.seen, self.near, self.lead) = (None, None, Vector2::zeros());
                    self.doing = Doing::Looks { since: now };
                }
            }
        }
        if let Some(wanted) = goals {
            let start = [0, 1].map(|side| palm(side).pose(&self.robot, state));
            if self.goals.is_none() {
                self.turns = start.map(|pose| own.inverse() * pose.turn);
            }
            let turn = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), self.turn);
            for now in &mut self.turns {
                let part = (TURNS * seconds / now.angle_to(&turn).max(1e-6)).min(1.0);
                *now *= (now.inverse() * turn).powf(part);
            }
            let goals = self
                .goals
                .get_or_insert_with(|| start.map(|pose| to_own(pose.place)));
            for (goal, wanted) in goals.iter_mut().zip(wanted) {
                let way = wanted - *goal;
                *goal += way * (REACHES * seconds / way.norm().max(1e-6)).min(1.0);
            }
        }
        let across =
            (own * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), self.turn)) * Vector3::y();
        // Whatever it presses should press back.
        let is_empty = (0..2).any(|side| {
            let out = across * if side == 0 { 1.0 } else { -1.0 };
            self.felt[side].dot(&out) < self.presses * 0.3
        });
        if matches!(self.doing, Doing::Lifts { .. } | Doing::Leaves { .. })
            && self.presses >= PRESSES[0]
        {
            self.empty = (self.empty + if is_empty { seconds } else { -seconds }).max(0.0);
            if self.empty > 0.4 {
                (self.empty, self.presses) = (0.0, 0.0);
                self.doing = Doing::Loses { since: now };
            }
        }
        let palms = [0, 1].map(|side| palm(side).pose(&self.robot, state).place);
        let holds = matches!(self.doing, Doing::Lifts { .. } | Doing::Leaves { .. });
        // Once it presses, they stay as far apart as they are then.
        if !holds {
            self.wide = None;
        } else if self.wide.is_none() && self.presses >= PRESSES[0] {
            self.wide = Some((palms[0] - palms[1]).dot(&across));
        }
        self.tasks = self.tasks(state, &own, &base);
        wish
    }

    /// What its hands should do now.
    fn tasks(
        &self,
        state: &State<f32, JOINTS>,
        own: &UnitQuaternion<f32>,
        base: &Vector3<f32>,
    ) -> [Option<Task>; 2] {
        let Some(goals) = self.goals else {
            return [None; 2];
        };
        let turn = own * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), self.turn);
        let across = turn * Vector3::y();
        let holds = matches!(self.doing, Doing::Lifts { .. } | Doing::Leaves { .. });
        let places = [0, 1].map(|side| palm(side).pose(&self.robot, state).place);
        let goals = goals.map(|goal| base + own * goal);
        // Between both hands, only the middle has a place. How far they are apart is up to the box.
        let off = (goals[0] + goals[1] - places[0] - places[1]).dot(&across) / 2.0;
        // It presses along the line between its palms. If it pressed to the side and one hand were higher, that would turn the box even more.
        let line = (places[0] - places[1]).normalize();
        from_fn(|side| {
            let mut place = goals[side];
            let mut push = Vector3::zeros();
            if holds {
                let out = across * if side == 0 { 1.0 } else { -1.0 };
                let apart = (places[0] - places[1]).dot(&across);
                let wider = self.wide.map_or(0.0, |wide| wide - apart);
                place += across * ((places[side] - place).dot(&across) + off) + out * (wider / 2.0);
                push = Vector3::z() * self.weigh
                    + line
                        * if side == 0 {
                            self.presses
                        } else {
                            -self.presses
                        };
            }
            Some(Task {
                sought: Sought {
                    pose: Pose {
                        place,
                        turn: own * self.turns[side],
                    },
                    moving: state.speeds.moving.xy().push(0.0),
                    turning: Vector3::zeros(),
                },
                push,
            })
        })
    }

    /// What it carries, as its hands feel it.
    pub fn load(&self, state: &State<f32, JOINTS>) -> Option<Load<f32>> {
        matches!(self.doing, Doing::Lifts { .. } | Doing::Leaves { .. }).then(|| {
            let palms = [0, 1].map(palm);
            let middle = |of: [Vector3<f32>; 2]| (of[0] + of[1]) / 2.0;
            Load {
                mass: -2.0 * self.weigh / self.robot.tree().gravity().norm(),
                place: middle(palms.map(|palm| palm.pose(&self.robot, state).place)),
                moving: middle(palms.map(|palm| palm.speeds(&self.robot, state)[0])),
            }
        })
    }

    /// What its motors have to do for that, without hitting itself.
    pub fn effort(
        &self,
        mut control: Control<f32>,
        limbs: &Limbs<f32, { LIMBS.len() }, { PAIRS.len() }>,
        state: &State<f32, JOINTS>,
        aim: &Aim<f32, JOINTS, CORNERS>,
    ) -> Option<Effort<f32, JOINTS, CORNERS>> {
        let mut others = Whole::zeros();
        let mut pulls = [None; 12];
        for (side, task) in self.tasks.iter().enumerate() {
            let Some(Task { sought, push }) = task else {
                continue;
            };
            let palm = palm(side);
            others = others + self.robot.push(state, palm.link, &palm.at.place, push);
            pulls[6 * side..][..6].copy_from_slice(&palm.pulls(&self.robot, state, sought, 150.0));
        }
        control.reckon(&others);
        let bounds = limbs.bounds::<JOINTS, NEAR>(&self.robot, state);
        control.step_towards::<12, 42, NEAR, { 98 + NEAR }>(state, aim, &pulls, &bounds)
    }
}

/// The same angle between −π and π.
fn around(angle: f32) -> f32 {
    angle.sin().atan2(angle.cos())
}
