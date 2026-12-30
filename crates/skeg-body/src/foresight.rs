//! Looks about a second ahead, and decides how the ground should push a robot, where its feet should land, and how its body should turn.

use skeg::{
    Controller, Elapsed, Policy,
    manifold::{Pair, Space},
    nalgebra::{Matrix3, Quaternion, SVector, UnitQuaternion, Vector2, Vector3, Vector6},
    optimize::{
        AnyTask, Decision, Number,
        ilqr::Ilqr,
        sets::{Range, Set},
    },
};

use crate::Pose;

/// What works for a humanoid.
const TASTES: Tastes = Tastes {
    moving: [0.5, 1.0],
    over: 20.0,
    height: 200.0,
    turn: 4.0,
    turning: 8.0,
    feet: 2.0,
    places: 50.0,
    lean: 0.1,
    push: 0.05,
    shift: 0.05,
    swing: 0.002,
    haste: 2.0,
    end: 10.0,
};

/// How many inputs each sole has in the plan.
pub const PER_SOLE: usize = 8;
/// The most that the ground pushes a sole up beyond its share, as a part of that.
const HARDER: f64 = 1.5;
/// By which part it can make a step of the plan shorter, and by which longer.
const HASTE: [f64; 2] = [0.45, 0.3];
/// The fastest that a foot moves over the ground, in m/s.
const FASTEST: f64 = 4.0;

/// A robot as this sees it: one stiff body on soles that have no mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lump<const G: usize> {
    /// How heavy it is, in kg.
    pub mass: f64,
    /// How hard it is to turn it about its center of mass, along the axes of its base, in kg m².
    pub inertia: Matrix3<f64>,
    /// Half of the length and half of the width of a sole, in m. 0 for feet that are points.
    pub sole: [f64; 2],
    /// Where the middle of each sole is if it stands, as seen from below its center of mass, with x ahead.
    pub homes: [Vector2<f64>; G],
    /// How high its center of mass is above the ground if it stands, in m.
    pub height: f64,
    /// How fast things fall, in m/s².
    pub gravity: f64,
}

/// What should happen in one step of the plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beat<const G: usize> {
    /// Which part of the time each sole is on the ground, from 0 to 1.
    pub stands: [f64; G],
    /// How hard the ground usually pushes each sole up, as a part of the weight of the robot, and on average over the step. If it stands on both feet, that is 0.5 for each. If it flies half of the
    /// time, the ground has to push twice as much in the other half.
    pub shares: [f64; G],
    /// How fast it should go, along the axes of the room, in m/s.
    pub moving: Vector2<f64>,
    /// Where its center of mass should be, along the axes of the room, if that matters.
    pub over: Option<Vector2<f64>>,
    /// How fast it should go up, in m/s.
    pub rising: f64,
    /// Which way its soles should point, in rad.
    pub heading: f64,
    /// How it should be turned. After a somersault, that is not the same as before: the numbers have the other sign. So it has to change smoothly from step to step.
    pub turn: UnitQuaternion<f64>,
    /// How much it should turn about its center of mass for each kg, along the axes of the room, in m²/s.
    pub turning: Vector3<f64>,
    /// How high its center of mass should be, in m, along the axes of the room.
    pub height: f64,
    /// How high the ground is below each sole, in m.
    pub grounds: [f64; G],
    /// Where each sole has to be, if that matters, such as on a box. Otherwise, the planner decides.
    pub places: [Option<Vector2<f64>>; G],
    /// Whether the planner may make this step shorter or longer, so that feet land earlier or later.
    pub bends: bool,
}

impl<const G: usize> Beat<G> {
    /// It rests on all soles, with its center of mass at this height above a floor at 0.
    pub fn stands(height: f64) -> Self {
        Self {
            stands: [1.0; G],
            shares: [1.0 / G as f64; G],
            moving: Vector2::zeros(),
            over: None,
            rising: 0.0,
            heading: 0.0,
            turn: UnitQuaternion::identity(),
            turning: Vector3::zeros(),
            height,
            grounds: [0.0; G],
            places: [None; G],
            bends: false,
        }
    }

    /// It looks that way, and is upright.
    #[must_use]
    pub fn looking(mut self, heading: f64) -> Self {
        self.heading = heading;
        self.turn = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), heading);
        self
    }
}

/// How bad it is to be off by 1 for one step. Twice as much counts four times.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tastes {
    /// For how fast the center of mass moves over the ground, in m/s, and for how fast it moves up.
    pub moving: [f64; 2],
    /// For how far its center of mass is from where it should be over the ground, if that matters, in m.
    pub over: f64,
    /// For its height, in m.
    pub height: f64,
    /// For how it is turned, in rad.
    pub turn: f64,
    /// For how much it turns about its center of mass, in m²/s.
    pub turning: f64,
    /// For how far soles are from where they belong, in m.
    pub feet: f64,
    /// For soles that have to be at some place, also in m.
    pub places: f64,
    /// For pushes that do not point at the center of mass, as a part of the friction.
    pub lean: f64,
    /// For pushing harder or less than usual, as a part of that.
    pub push: f64,
    /// For pushes that are not below the middle of a sole, as a part of how far they can be, and for twisting it.
    pub shift: f64,
    /// For how fast a foot moves in the air, in m/s.
    pub swing: f64,
    /// For steps of the plan that take longer or shorter, as a part of their time.
    pub haste: f64,
    /// How much more the end of the plan counts than any other step.
    pub end: f64,
}

/// Where the robot is in the plan.
///
/// The first part is its center of mass, and how it is turned. The second is how fast that center moves, in m/s, how much it turns about it, in m²/s (the angular momentum for each kg), and
/// where the middle of each sole is, in m.
pub type Outlook<const K: usize> = Pair<Pose<f64>, 6, SVector<f64, K>, K>;

/// The task of the planner. `G` is the number of soles, `K` is `2 * G + 6`, and `H` the number of steps.
#[derive(Clone, Copy, Debug)]
pub struct Ahead<const G: usize, const K: usize, const H: usize> {
    /// The robot.
    pub lump: Lump<G>,
    /// How slippery the ground is.
    pub friction: f64,
    /// How long a step is, in s.
    pub seconds: f64,
    /// What should happen when.
    pub beats: [Beat<G>; H],
    /// And how it should be after the last step.
    pub end: Beat<G>,
    /// What matters how much.
    pub tastes: Tastes,
    /// The inverse of the inertia for each kg.
    lazy: Matrix3<f64>,
}

/// How the ground pushes the robot, from [`Ahead::pushes`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pushes<T> {
    /// How that speeds up its center of mass, with gravity, in m/s².
    pub moving: Vector3<T>,
    /// How that changes how much it turns, in m²/s².
    pub turning: Vector3<T>,
}

impl<const G: usize, const K: usize, const H: usize> Ahead<G, K, H> {
    /// How hard it is to turn the robot about its center of mass now, along the axes of its base, in kg m². That changes as its joints move. It ignores numbers that no robot has.
    pub fn turns_like(&mut self, inertia: Matrix3<f64>) {
        if let Some(lazy) = (inertia / self.lump.mass).try_inverse() {
            self.lump.inertia = inertia;
            self.lazy = lazy;
        }
    }

    /// Adds up how the ground pushes with these inputs, if the soles are where they are in `state`.
    pub fn pushes<T: Number<f64>>(
        &self,
        beat: &Beat<G>,
        state: &Pair<Pose<T>, 6, SVector<T, K>, K>,
        input: &[T],
    ) -> Pushes<T> {
        let Pair(pose, rest) = state;
        let gravity = self.lump.gravity;
        let (sin, cos) = beat.heading.sin_cos();
        let shares = &beat.shares;
        let side = self.friction * core::f64::consts::FRAC_1_SQRT_2;
        let mut moving = Vector3::new(T::zero(), T::zero(), T::from(-gravity));
        let mut turning = Vector3::from_element(T::zero());
        for g in 0..G {
            if shares[g] <= 0.0 {
                continue;
            }
            let u = &input[PER_SOLE * g..];
            let up = (u[2] + 1.0) * (shares[g] * gravity);
            // It pushes somewhere below the sole.
            let [long, wide] = self.lump.sole;
            let at = [u[3] * long, u[4] * wide];
            let away = Vector3::new(
                rest[6 + 2 * g] + at[0] * cos - at[1] * sin - pose.place.x,
                rest[7 + 2 * g] + at[0] * sin + at[1] * cos - pose.place.y,
                -pose.place.z + beat.grounds[g],
            );
            // Without any input, it pushes towards the center of mass, so that the robot does not turn. But never so far to the side that the sole would slide.
            let lean = |i: usize| (away[i] / (away[2] * side) + u[i]).tanh() * side * up;
            let push = Vector3::new(lean(0), lean(1), up);
            for i in 0..3 {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                moving[i] += push[i];
                turning[i] += away[j] * push[k] - away[k] * push[j];
            }
            // It can also twist the sole a bit, before that slides.
            turning[2] += u[5] * up * (self.friction * 0.5 * long);
        }
        Pushes { moving, turning }
    }

    /// How fast it turns, in rad/s about its own axes, if it turns that much in the room.
    fn spin<T: Number<f64>>(&self, turn: &UnitQuaternion<T>, turning: &[T; 3]) -> Vector3<T> {
        let own = rotated(turn, turning, true);
        Vector3::from_fn(|i, _| (0..3).fold(T::zero(), |sum, j| sum + own[j] * self.lazy[(i, j)]))
    }

    fn off<T: Number<f64>>(
        &self,
        beat: &Beat<G>,
        Pair(pose, rest): &Pair<Pose<T>, 6, SVector<T, K>, K>,
        end: f64,
    ) -> T {
        let square = |x: T| x.squared();
        let speed = square(rest[0] - beat.moving.x) + square(rest[1] - beat.moving.y);
        let height = square(pose.place.z - beat.height);
        let away = beat.over.map_or_else(T::zero, |over| {
            square(pose.place.x - over.x) + square(pose.place.y - over.y)
        });
        // The cosine of half the angle. It is -1 after a full turn, which should not look like none. So it needs a start above 0.
        let turns = pose.turn.coords.iter().zip(beat.turn.coords.iter());
        let alike = turns.fold(T::zero(), |sum, (own, wanted)| sum + *own * *wanted);
        let spins = (0..3).fold(T::zero(), |sum, i| {
            sum + square(rest[3 + i] - beat.turning[i])
        });
        // Its feet stay near the places below its hips. While one is on the ground, that moves over it, so on average, this is right.
        let (sin, cos) = beat.heading.sin_cos();
        let (mut feet, mut missed) = (T::zero(), T::zero());
        for (g, home) in self.lump.homes.iter().enumerate() {
            let there = [home.x * cos - home.y * sin, home.x * sin + home.y * cos];
            for i in 0..2 {
                let sole = rest[6 + 2 * g + i];
                if let Some(place) = beat.places[g] {
                    missed += square(sole - place[i]);
                } else {
                    feet += square(sole - pose.place[i] - there[i]);
                }
            }
        }
        let Tastes {
            moving,
            over,
            height: high,
            turn,
            turning,
            feet: far,
            places,
            ..
        } = self.tastes;
        (speed * moving[0]
            + square(rest[2] - beat.rising) * moving[1]
            + height * high
            + away * over
            // For small angles, this is the square of the angle.
            + (T::one() - alike) * (8.0 * turn)
            + spins * turning
            + feet * far
            + missed * places)
            * end
    }
}

/// Turns something into the room, or back.
fn rotated<T: Number<f64>>(turn: &UnitQuaternion<T>, x: &[T; 3], back: bool) -> [T; 3] {
    let axis = if back { -T::one() } else { T::one() };
    let q = [
        turn.coords.x * axis,
        turn.coords.y * axis,
        turn.coords.z * axis,
    ];
    let cross = |a: &[T; 3], b: &[T; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let once = cross(&q, x);
    let twice = cross(&q, &once);
    core::array::from_fn(|i| x[i] + (once[i] * turn.coords.w + twice[i]) * 2.0)
}

/// `D` is `K + 6`, and `M` is `8 * G + 1`.
impl<const G: usize, const K: usize, const H: usize, const D: usize, const M: usize>
    AnyTask<f64, D, M> for Ahead<G, K, H>
{
    type State = Outlook<K>;

    fn next<T: Number<f64>>(
        &self,
        step: usize,
        state: &Pair<Pose<T>, 6, SVector<T, K>, K>,
        input: &SVector<T, M>,
    ) -> Pair<Pose<T>, 6, SVector<T, K>, K> {
        const { assert!(D == K + 6 && K == 2 * G + 6 && M == PER_SOLE * G + 1) };
        let beat = &self.beats[step.min(H - 1)];
        // The last input says how much longer this step takes.
        let bends = if beat.bends { 1.0 } else { 0.0 };
        let h = (input[PER_SOLE * G] * bends + 1.0) * self.seconds;
        let Pair(pose, rest) = state;
        let pushes = self.pushes(beat, state, input.as_slice());
        let mut next = *rest;
        let mut place = pose.place;
        for i in 0..3 {
            place[i] += (rest[i] + pushes.moving[i] * h * 0.5) * h;
            next[i] += pushes.moving[i] * h;
            next[3 + i] += pushes.turning[i] * h;
        }
        for g in 0..G {
            for i in 0..2 {
                next[6 + 2 * g + i] += input[PER_SOLE * g + 6 + i] * h * (1.0 - beat.stands[g]);
            }
        }
        // On average, it turns as in the middle of the step.
        let middle = core::array::from_fn(|i| (rest[3 + i] + next[3 + i]) * 0.5);
        let spin = self.spin(&pose.turn, &middle);
        let still = Pose {
            place: Vector3::zeros(),
            turn: UnitQuaternion::identity(),
        };
        let by = Space::<f64, 6>::moved(
            &still,
            &Vector6::from_fn(|i, _| if i < 3 { T::zero() } else { spin[i - 3] * h }),
        )
        .turn;
        let (a, b) = (&pose.turn.coords, &by.coords);
        let turn = Quaternion::new(
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        );
        Pair(
            Pose {
                place,
                turn: UnitQuaternion::new_unchecked(turn),
            },
            next,
        )
    }

    fn cost<T: Number<f64>>(
        &self,
        step: usize,
        state: &Pair<Pose<T>, 6, SVector<T, K>, K>,
        input: &SVector<T, M>,
    ) -> T {
        let beat = &self.beats[step.min(H - 1)];
        let mut sum =
            self.off(beat, state, 1.0) + input[PER_SOLE * G].squared() * self.tastes.haste;
        for g in 0..G {
            let u = |i: usize| input[PER_SOLE * g + i];
            sum += u(2).squared() * self.tastes.push
                + (u(0).squared() + u(1).squared()) * self.tastes.lean
                + (u(3).squared() + u(4).squared() + u(5).squared()) * self.tastes.shift
                + (u(6).squared() + u(7).squared()) * self.tastes.swing;
        }
        sum
    }

    fn final_cost<T: Number<f64>>(&self, state: &Pair<Pose<T>, 6, SVector<T, K>, K>) -> T {
        self.off(&self.end, state, self.tastes.end)
    }

    fn allowed(&self) -> impl Set<f64, M> {
        let ends = |i: usize| match i % PER_SOLE {
            _ if i == PER_SOLE * G => [-HASTE[0], HASTE[1]],
            0 | 1 => [-3.0, 3.0],
            2 => [-1.0, HARDER],
            6 | 7 => [-FASTEST, FASTEST],
            _ => [-1.0, 1.0],
        };
        Range::new(
            SVector::from_fn(|i, _| ends(i)[0]),
            SVector::from_fn(|i, _| ends(i)[1]),
        )
    }
}

/// Plans with the momentum of the whole robot, again and again. (Model predictive control with centroidal dynamics.)
///
/// That is the middle one of three layers, as in the hydraulic Atlas by Boston Dynamics: somebody says which feet should be on the ground when, such as from a list of moves. This decides how hard
/// and where the ground pushes, where the feet land, and how the body turns. And a [`WholeBody`](crate::WholeBody) finds the torques for that.
///
/// `G` is the number of soles, `H` the number of steps, and the others follow: `K = 2 * G + 6`, `D = K + 6` and `M = 8 * G + 1`.
#[derive(Clone, Debug)]
pub struct Foresight<const G: usize, const K: usize, const D: usize, const M: usize, const H: usize>
{
    planner: Ilqr<f64, Ahead<G, K, H>, D, M, H>,
    last: Option<Decision<f64, M>>,
}

impl<const G: usize, const K: usize, const D: usize, const M: usize, const H: usize>
    Foresight<G, K, D, M, H>
{
    /// It plans in steps of so many `seconds`, and thinks about each plan for so many `rounds`.
    ///
    /// # Panics
    ///
    /// If `seconds` or the mass is not above 0, or if the robot can be turned about some axis without any effort.
    pub fn new(lump: Lump<G>, seconds: f64, rounds: u32) -> Self {
        let lazy = (lump.inertia / lump.mass)
            .try_inverse()
            .expect("a robot that is hard to turn");
        let beat = Beat::stands(lump.height);
        let ahead = Ahead {
            lump,
            friction: 0.4,
            seconds,
            beats: [beat; H],
            end: beat,
            tastes: TASTES,
            lazy,
        };
        Self {
            planner: Ilqr::new(ahead, seconds).with_iterations(rounds),
            last: None,
        }
    }

    /// From now on, it thinks about each plan for so many rounds.
    pub const fn think(&mut self, rounds: u32) {
        self.planner.set_iterations(rounds);
    }

    /// What it plans with, to change what should happen.
    pub const fn ahead_mut(&mut self) -> &mut Ahead<G, K, H> {
        self.planner.task_mut()
    }

    /// What it plans with.
    pub const fn ahead(&self) -> &Ahead<G, K, H> {
        self.planner.task()
    }

    /// Plans again from here. `None` if a number makes no sense.
    pub fn step(&mut self, from: &Outlook<K>, time: Elapsed<f64>) -> Option<Decision<f64, M>> {
        self.last = self.planner.step(from, time);
        self.last
    }

    /// The inputs so many steps ahead, as the last plan says. `state` is where it is now, if `step` is 0.
    pub fn command(&self, state: &Outlook<K>, part: f64) -> Option<SVector<f64, M>> {
        self.planner.plan().command(state, part)
    }

    /// Starts the next plan from these inputs, one column for each step.
    pub fn suggest(&mut self, inputs: skeg::nalgebra::SMatrix<f64, M, H>) {
        self.planner.suggest(inputs);
    }

    /// All inputs of the last plan, one column for each step.
    pub fn inputs(&self) -> skeg::nalgebra::SMatrix<f64, M, H> {
        *self.planner.plan().inputs()
    }

    /// Where it will be after each step.
    pub fn outlook(&self, from: &Outlook<K>) -> [Outlook<K>; H] {
        let plan = self.planner.plan();
        let mut state = *from;
        core::array::from_fn(|k| {
            let input = plan.inputs().column(k).into_owned();
            state = AnyTask::<f64, D, M>::next(self.ahead(), k, &state, &input);
            state
        })
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::println;

    use super::*;

    const STEPS: usize = 20;
    const SECONDS: f64 = 0.04;
    type Two = Foresight<2, 10, 16, 17, STEPS>;

    fn lump() -> Lump<2> {
        Lump {
            mass: 35.0,
            inertia: Matrix3::from_diagonal(&Vector3::new(3.0, 2.6, 0.5)),
            sole: [0.08, 0.02],
            homes: [Vector2::new(0.0, 0.12), Vector2::new(0.0, -0.12)],
            height: 0.68,
            gravity: 9.81,
        }
    }

    fn standing() -> Outlook<10> {
        let mut rest = SVector::zeros();
        rest[7] = 0.12;
        rest[9] = -0.12;
        Pair(
            Pose {
                place: Vector3::z() * 0.68,
                turn: UnitQuaternion::identity(),
            },
            rest,
        )
    }

    /// Feet that take turns, from the first beat on.
    fn walking(planner: &mut Two, each: usize, moving: Vector2<f64>) {
        for (k, beat) in planner.ahead_mut().beats.iter_mut().enumerate() {
            let left = (k / each).is_multiple_of(2);
            beat.stands = if left { [1.0, 0.0] } else { [0.0, 1.0] };
            beat.shares = beat.stands;
            beat.moving = moving;
            beat.bends = true;
        }
    }

    #[test]
    fn the_ground_carries_the_weight() {
        let mut planner = Two::new(lump(), SECONDS, 20);
        let start = standing();
        let decision = planner.step(&start, Elapsed::seconds(0.0)).unwrap();
        let u = decision.input;
        let pushes = planner
            .ahead()
            .pushes(&planner.ahead().beats[0], &start, u.as_slice());
        assert!(pushes.moving.norm() < 1e-3, "{pushes:?}");
        assert!(pushes.turning.norm() < 1e-3, "{pushes:?}");
        assert!(u.amax() < 1e-3);
    }

    #[test]
    fn it_flies_like_a_ball() {
        let mut planner = Two::new(lump(), SECONDS, 20);
        for beat in &mut planner.ahead_mut().beats[..5] {
            beat.stands = [0.0; 2];
            beat.shares = [0.0; 2];
        }
        let mut start = standing();
        start.1[0] = 1.0;
        start.1[2] = 1.5;
        start.1[4] = 0.05;
        planner.step(&start, Elapsed::seconds(0.0)).unwrap();
        let outlook = planner.outlook(&start);
        for (k, Pair(pose, rest)) in outlook[..5].iter().enumerate() {
            let t = (k + 1) as f64 * SECONDS;
            let there = Vector3::new(t, 0.0, 0.68 + 1.5 * t - 4.905 * t * t);
            assert!((pose.place - there).norm() < 1e-9);
            assert!((rest[4] - 0.05).abs() < 1e-12);
        }
    }

    #[test]
    fn it_steps_where_it_falls() {
        let land = |push: Vector2<f64>| {
            let mut planner = Two::new(lump(), SECONDS, 60);
            walking(&mut planner, 5, Vector2::zeros());
            let mut start = standing();
            // Like a robot, it has a plan when the shove comes.
            planner.step(&start, Elapsed::seconds(0.0)).unwrap();
            start.1[0] = push.x;
            start.1[1] = push.y;
            let decision = planner.step(&start, Elapsed::seconds(0.0)).unwrap();
            let outlook = planner.outlook(&start);
            println!("{:?} {}", decision.status, decision.passes);
            for (k, Pair(pose, rest)) in outlook.iter().enumerate() {
                println!(
                    "{k:3} com {:.2} {:.2} {:.2} t {:.2} roll {:.2} v {:.2} {:.2} L {:.3} feet {:.2} {:.2} / {:.2} {:.2}",
                    pose.place.x,
                    pose.place.y,
                    pose.place.z,
                    planner.planner.plan().inputs()[(16, k)],
                    pose.turn.i * 2.0,
                    rest[0],
                    rest[1],
                    rest[3],
                    rest[6],
                    rest[7],
                    rest[8],
                    rest[9]
                );
            }
            Vector2::new(outlook[4].1[8], outlook[4].1[9])
        };
        let usual = land(Vector2::zeros());
        let ahead = land(Vector2::new(0.6, 0.0));
        let right = land(Vector2::new(0.0, -0.3));
        println!("{usual} {ahead} {right}");
        assert!(ahead.x > usual.x + 0.1);
        assert!(right.y < usual.y - 0.05);
    }

    #[test]
    #[ignore = "it only measures time"]
    fn time() {
        let mut planner = Two::new(lump(), SECONDS, 1);
        let start = standing();
        for k in 0..200 {
            if k == 100 {
                walking(&mut planner, 8, Vector2::new(0.5, 0.0));
            }
            let now = std::time::Instant::now();
            planner.step(&start, Elapsed::seconds(0.01)).unwrap();
            if k % 40 == 39 {
                println!("{:?}", now.elapsed());
            }
        }
    }
}
