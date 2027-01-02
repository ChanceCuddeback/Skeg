use std::ops::Range;

use anyhow::Context as _;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::iter::{
    IndexedParallelIterator as _, IntoParallelRefMutIterator as _, ParallelIterator as _,
};
use skeg::nalgebra::{Quaternion, UnitQuaternion, Vector3};

use crate::{
    Batch, Engine, Ground, Machine, Moved, Mujoco, Worlds,
    sight::{Asks, At, Eye, Sight},
};

/// How a robot should walk: ahead and to the left in m/s, and how fast it should turn to the left in rad/s. All of that as the robot itself sees it.
pub type Told = [f32; 3];

/// How often somebody tells each robot to walk in another way, in s.
const CHANGES: f32 = 5.0;
/// How long a try lasts, in s.
const LONG: f32 = 20.0;
/// How often somebody shoves each robot on average, in s, and how much faster it is then in each direction, in m/s.
const SHOVES: (f32, f32) = (8.0, 0.6);
/// How much an answer of 1 moves the goal of a joint, in rad: of a leg, and of an arm. Arms are light, and when they try things, they should not throw the robot over.
const FAR: [f32; 2] = [0.25, 0.12];
/// How wrong its sensors are, at most: how it turns in rad/s, which way is up, its joints in rad, and how fast they turn in rad/s.
const WRONG: [f32; 4] = [0.2, 0.05, 0.01, 1.5];
/// A foot that pushes harder than that touches the ground, in N.
const TOUCHES: f32 = 5.0;
/// What is different in each world.
const VARIES: &str = r#"{"friction": [0.4, 1.2], "mass": [0.9, 1.1], "load": [0.0, LOAD], "rubs": [0.5, 2.0], "strong": [0.9, 1.1], "hard": [0.006, 0.02]}"#;

/// The teacher knows how high the ground is so far ahead of the robot and to its left, in m.
const LOOKS: ([f32; 6], [f32; 3]) = ([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6], [-0.25, 0.0, 0.25]);
/// Who walks at least so well to the end, from 0 to 1, goes on to harder ground.
const GOOD: f32 = 0.5;

/// What is different for robots with four legs and with two.
#[derive(Clone, Debug)]
struct Manner {
    /// How it should walk, in the directions of [`Told`].
    wishes: [Range<f32>; 3],
    /// The joints that it learns to move, legs first. The others stay where they are, like the wrists of a humanoid.
    moves: Vec<usize>,
    /// So many points next to each other belong to one foot.
    points: usize,
    /// So far from its middle, its feet may be, in m.
    reach: f32,
    /// What the strongest torque of its hips is, compared with a Go2. Effort counts compared with that. Otherwise, a heavy robot would only learn to save it.
    strong: f32,
    /// How long two steps take, in s. Then, it has a clock, and its feet should stand one after the other. Without that, it finds its own rhythm.
    beat: Option<f32>,
}

/// So much of a beat, each foot should stand.
const STANDS: f32 = 0.55;
/// How high the middle of a foot should be while it swings, in m.
const LIFTS: f32 = 0.08;
/// Where the corners of a flat foot are, so far ahead of its middle and to the left, in m.
const UNDER: [[f32; 2]; 4] = [[0.08, 0.03], [0.08, -0.03], [-0.08, 0.03], [-0.08, -0.03]];
/// The same around a foot that is a ball.
const BELOW: [[f32; 2]; 4] = [[0.05, 0.0], [-0.05, 0.0], [0.0, 0.05], [0.0, -0.05]];
/// What a foot in the air can get caught on: below it, and ahead of it.
const AHEAD: [[f32; 2]; 4] = [[0.0, 0.0], [0.08, 0.0], [0.14, 0.0], [0.2, 0.0]];

/// On ground that goes up and down by the second number of m or more, it lifts its feet higher by that part, if it sees that. Below the first one, it does nothing about it.
const HIGHER: (f32, [f32; 2]) = (0.7, [0.04, 0.12]);

/// A leg with six joints lifts its foot like that (a reference motion): hip, knee and ankle, and how far each bends, in rad. To find that by chance takes them very long.
const BENDS: [(usize, f32); 3] = [(0, -0.3), (3, 0.6), (4, -0.3)];

/// What a G1 moves of its arms: each shoulder ahead and to the side, and each elbow.
const ARMS: [usize; 6] = [15, 16, 18, 22, 23, 25];
/// Its arms swing by themselves, each against the leg on its side: its two shoulders, and how far they swing for each m/s that it should go ahead, in rad. It learns to do more or less of that.
const SWINGS: ([usize; 2], f32) = ([15, 22], 0.3);

impl Manner {
    /// What fits to this robot.
    fn of(machine: &Machine) -> Self {
        // Flat feet have a point in each corner. Balls are only one.
        let points = 6 * machine.feet / (machine.feels - machine.feet);
        if points == 4 {
            Self {
                wishes: [-0.5..1.0, -0.3..0.3, -0.8..0.8],
                moves: (0..12).chain(ARMS).collect(),
                points,
                reach: 0.3,
                strong: 1.0,
                beat: Some(0.8),
            }
        } else {
            Self {
                wishes: [-1.0..1.0, -0.5..0.5, -1.0..1.0],
                moves: (0..machine.motors).collect(),
                points,
                // A robot is about as wide and long as it is high.
                reach: 0.3_f32.max(machine.stands[2]),
                strong: machine.strongest[0] / 23.4,
                beat: None,
            }
        }
    }

    /// The most that a robot carries without knowing, in kg. The real `ANYmal` of `docs/real/ANYMAL.md` had 8 kg on its back.
    fn load(robot: &str) -> f32 {
        if robot == "anymal" { 8.0 } else { 2.0 }
    }
}

/// What nobody can ask the simulation for, because only the lesson knows it.
#[derive(Clone, Debug)]
struct Pupil {
    told: Told,
    /// Its answers in the last step, and in the one before.
    did: [Vec<f32>; 2],
    /// How fast its joints turned in the step before.
    turned: Vec<f32>,
    /// For how long each foot has been in the air, in s.
    airs: Vec<f32>,
    /// How old its try is, in steps.
    age: u32,
    /// Where in its beat it began, from 0 to 1.
    began: f32,
    /// On which part of the ground it began. The second number is its grade.
    part: [usize; 2],
    /// How fast it turned to the left lately, on average over about a step, in rad/s. The trunk of somebody with two legs turns left and right with each step, and that is not where they go.
    turns: f32,
    /// How well it went where it was told so far: the sum of a number from 0 to 1 for each step.
    went: f32,
}

/// Robots with legs that should walk as somebody tells them.
///
/// **What a robot sees** is only what its own sensors say: how it turns, which way is up, and its joints. And what it was told, and what it did last. All of that is a bit wrong, each time in another way. It does not know how fast it walks, as no
/// sensor says that.
///
/// **No two worlds are the same.** The floor is more or less slippery and soft, each part of the robot is heavier or lighter than it should be, its motors are stronger or weaker, and its joints rub more or less. Somebody shoves it from
/// time to time.
///
/// **On rough ground,** everybody begins on easy parts. Who walks well to the end goes on to a harder one, and who falls, to an easier one. (A curriculum.) Without eyes, they do not see the ground, and have to feel it.
#[derive(Debug)]
pub struct Walk {
    robots: Mujoco,
    manner: Manner,
    ground: Option<Ground>,
    /// What each of them sees with its eyes, and what those are. Nobody sees anything without them.
    sights: Vec<Sight>,
    eyes: Vec<Eye>,
    asks: Asks,
    /// Its eyes are shut: it only sees that nobody knows how high the ground is.
    is_shut: bool,
    moved: Moved,
    pupils: Vec<Pupil>,
    rng: StdRng,
    /// If it is there, all robots do that, and nobody shoves them.
    always: Option<Told>,
}

impl Walk {
    /// So many of the robots in `examples/train/robots`. Without `ground`, it is level.
    ///
    /// # Errors
    ///
    /// As for [`Mujoco::new`].
    pub fn new(
        robot: &str,
        count: usize,
        engine: &Engine,
        ground: Option<Ground>,
        seed: u64,
    ) -> anyhow::Result<Self> {
        let varies = VARIES.replace("LOAD", &format!("{:?}", Manner::load(robot)));
        let robots = Mujoco::new(robot, count, engine, &varies, ground.as_ref(), seed)?;
        let manner = Manner::of(robots.machine());
        let (motors, feet) = (manner.moves.len(), robots.machine().feet / manner.points);
        let pupil = Pupil {
            told: [0.0; 3],
            did: [vec![0.0; motors], vec![0.0; motors]],
            turned: vec![0.0; robots.machine().motors],
            airs: vec![0.0; feet],
            age: 0,
            began: 0.0,
            part: [0; 2],
            went: 0.0,
            turns: 0.0,
        };
        let mut rng = StdRng::seed_from_u64(seed);
        let mut pupils = vec![pupil; count];
        if let Some(ground) = &ground {
            let [kinds, grades] = ground.parts();
            for pupil in &mut pupils {
                let easy = grades.div_ceil(4);
                pupil.part = [rng.random_range(0..kinds), rng.random_range(0..easy)];
            }
        }
        Ok(Self {
            robots,
            manner,
            ground,
            sights: Vec::new(),
            eyes: Vec::new(),
            asks: Asks::TWO,
            is_shut: false,
            moved: Moved::default(),
            pupils,
            rng,
            always: None,
        })
    }

    /// Opens the eyes of each robot: lidars and depth cameras, as many as it has. They remember what they saw, because most eyes do not see what is next to the feet.
    ///
    /// # Errors
    ///
    /// If this robot has none.
    pub fn with_eyes(mut self) -> anyhow::Result<Self> {
        let eyes = self.machine().eyes.iter();
        let eyes: Option<Vec<_>> = eyes.map(|(sort, at)| Eye::read(sort, at)).collect();
        self.eyes = eyes.context("it has an eye that nobody knows")?;
        anyhow::ensure!(!self.eyes.is_empty(), "nobody knows where its eyes are");
        if self.manner.beat.is_none() {
            self.asks = Asks::FOUR;
        }
        self.sights = (0..self.count())
            .map(|_| Sight::new(self.asks, self.rng.random()))
            .collect();
        Ok(self)
    }

    /// From now on, they see nothing any more. To find out how much they need that.
    pub fn shut_eyes(&mut self) {
        self.is_shut = true;
    }

    /// Where the base of a robot is.
    fn place(&self, i: usize) -> At {
        let place = self.of(i).0;
        let [w, x, y, z] = turn(place);
        At {
            place: Vector3::new(place[0], place[1], place[2]),
            turn: UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z)),
        }
    }

    /// All of them look where they are after a step.
    fn watch(&mut self) {
        if self.sights.is_empty() {
            return;
        }
        let all: Vec<_> = (0..self.sights.len())
            .map(|i| {
                let soles = self.soles(i).into_iter().zip(self.touches(i));
                let soles = soles.map(|(at, stands)| (Vector3::new(at[0], at[1], at[2]), stands));
                (self.place(i), soles.collect::<Vec<_>>())
            })
            .collect();
        let (eyes, step) = (&self.eyes, self.robots.machine().step);
        let ground = self.ground.as_ref();
        self.sights
            .par_iter_mut()
            .zip(all)
            .for_each(|(sight, (at, soles))| {
                // Who is nowhere any more starts again anyway.
                if at
                    .place
                    .iter()
                    .chain(at.turn.coords.iter())
                    .all(|x| x.is_finite())
                {
                    sight.step(at, eyes, &soles, ground, step);
                }
            });
    }

    /// The same, or as fast as these robots learn to be if that is less.
    #[must_use]
    pub fn can(&self, told: Told) -> Told {
        let wishes = &self.manner.wishes;
        core::array::from_fn(|j| told[j].clamp(wishes[j].start, wishes[j].end))
    }

    /// From now on, all robots should walk like that, and nobody shoves them. For an exam.
    pub fn tell(&mut self, told: Told) {
        self.always = Some(told);
    }

    /// From now on, they begin on all grades of the ground, and not only on easy ones. For robots that can walk already.
    pub fn spread(&mut self) {
        if let Some(ground) = &self.ground {
            for pupil in &mut self.pupils {
                pupil.part[1] = self.rng.random_range(0..ground.parts()[1]);
            }
        }
    }

    /// How many numbers a robot sees without its eyes.
    fn feels(&self) -> usize {
        9 + 3 * self.manner.moves.len() + if self.manner.beat.is_some() { 2 } else { 0 }
    }

    /// On which grade of the ground they are on average. 0 is the easiest.
    #[must_use]
    pub fn grade(&self) -> f32 {
        let grades = self.pupils.iter().map(|pupil| pupil.part[1]);
        grades.sum::<usize>() as f32 / self.count() as f32
    }

    /// How high the ground is there, in m.
    fn high(&self, at: [f32; 2]) -> f32 {
        self.ground.as_ref().map_or(0.0, |ground| ground.at(at))
    }

    /// The lowest and the highest ground at some places around a foot, in m. They are so far ahead and to the left, as the robot with this place looks.
    fn around(&self, place: &[f32], foot: &[f32], places: &[[f32; 2]]) -> [f32; 2] {
        let ahead = heads(turn(place));
        let heights = places.iter().map(|[x, y]| {
            self.high([
                foot[0] + x * ahead[0] - y * ahead[1],
                foot[1] + x * ahead[1] + y * ahead[0],
            ])
        });
        heights.fold([f32::MAX, f32::MIN], |[low, high], x| {
            [low.min(x), high.max(x)]
        })
    }

    /// What a robot sees of the ground around it, as points in the room, in m. Nothing without eyes. To show it to somebody.
    #[must_use]
    pub fn sights(&self, i: usize) -> Vec<[f32; 3]> {
        let Some(sight) = self.sights.get(i) else {
            return Vec::new();
        };
        let (at, usual, mut seen) = (self.place(i), self.machine().stands[2], Vec::new());
        sight.sees(usual, &mut seen);
        let points = self.asks.places(&at).zip(seen);
        points
            .map(|(place, high)| [place.x, place.y, high + at.place.z - usual])
            .collect()
    }

    /// How many joints of a robot turn faster now than their real motors can.
    #[must_use]
    pub fn hasty(&self, i: usize) -> usize {
        let turns = self.of(i).1[6..].iter();
        let fastest = &self.machine().fastest;
        turns
            .zip(fastest)
            .filter(|(turn, most)| turn.abs() > **most)
            .count()
    }

    /// How many flat feet of a robot stand now, and how many of them on an edge: the ground below them is more than 3 cm higher in one corner than in another. On hills of 15°, that is nearly always so.
    #[must_use]
    pub fn edges(&self, i: usize) -> [usize; 2] {
        let place = self.of(i).0;
        if self.manner.points == 1 {
            return [self.touches(i).iter().filter(|stands| **stands).count(), 0];
        }
        let soles = self.soles(i);
        let stand = soles
            .iter()
            .zip(self.touches(i))
            .filter(|(_, stands)| *stands);
        stand.fold([0, 0], |[all, edges], (sole, _)| {
            let [low, high] = self.around(place, sole, &UNDER);
            [all + 1, edges + usize::from(high - low > 0.03)]
        })
    }

    /// How high the base of a robot is above the ground around it, in m.
    fn above(&self, i: usize) -> f32 {
        let place = self.of(i).0;
        if self.ground.is_none() {
            return place[2];
        }
        let around = [[0.0, 0.0], [0.2, 0.0], [-0.2, 0.0], [0.0, 0.2], [0.0, -0.2]];
        let high = around.map(|[x, y]| self.high([place[0] + x, place[1] + y]));
        place[2] - high.iter().sum::<f32>() / high.len() as f32
    }

    /// On which part of the ground a robot begins next, after it went to the end or fell.
    fn goes_on(&mut self, i: usize, fell: bool) {
        let Some(ground) = &self.ground else { return };
        let ([kinds, grades], pupil) = (ground.parts(), &mut self.pupils[i]);
        let grade = &mut pupil.part[1];
        if fell {
            *grade = grade.saturating_sub(1);
        } else if pupil.went > GOOD * pupil.age.max(1) as f32 {
            *grade += 1;
            if *grade == grades {
                // Who can do all of it should not forget the rest.
                *grade = self.rng.random_range(0..grades);
            }
        }
        pupil.part[0] = self.rng.random_range(0..kinds);
    }

    /// Where the robots are.
    #[must_use]
    pub fn moved(&self) -> &Moved {
        &self.moved
    }

    /// What kind of robot it is.
    #[must_use]
    pub fn machine(&self) -> &Machine {
        self.robots.machine()
    }

    /// How fast a robot really moves ahead and to the left, in m/s, and how fast it turns to the left, in rad/s.
    #[must_use]
    pub fn goes(&self, i: usize) -> Told {
        let (place, speed) = self.of(i);
        let [x, y, _] = back(turn(place), [speed[0], speed[1], speed[2]]);
        [x, y, speed[5]]
    }

    /// Where a robot is, and how it moves.
    fn of(&self, i: usize) -> (&[f32], &[f32]) {
        let Machine { places, speeds, .. } = *self.robots.machine();
        (
            &self.moved.places[i * places..][..places],
            &self.moved.speeds[i * speeds..][..speeds],
        )
    }

    fn wish(manner: &Manner, rng: &mut StdRng) -> Told {
        // Some should learn to stand still.
        if rng.random_bool(0.1) {
            [0.0; 3]
        } else {
            manner.wishes.clone().map(|range| rng.random_range(range))
        }
    }

    /// Puts some robots back on their feet, each a bit different.
    fn begin(&mut self, which: &[usize]) -> anyhow::Result<()> {
        let machine = self.robots.machine().clone();
        let (mut places, mut speeds) = (Vec::new(), Vec::new());
        for i in which {
            let heading = self.rng.random_range(-3.1..3.1_f32) / 2.0;
            let mut place = machine.stands.clone();
            (place[0], place[1]) = (0.0, 0.0);
            if let Some(ground) = &self.ground {
                let middle = ground.middle(self.pupils[*i].part);
                let [x, y] = middle.map(|x| x + self.rng.random_range(-0.5..0.5));
                // So high that no foot is in the ground.
                let far = (self.manner.reach / 0.1).round() as i8;
                let around = (-far..=far).flat_map(|a| (-far..=far).map(move |b| [a, b]));
                let high = around
                    .map(|[a, b]| ground.at([x + 0.1 * f32::from(a), y + 0.1 * f32::from(b)]))
                    .fold(f32::MIN, f32::max);
                (place[0], place[1]) = (x, y);
                place[2] += high;
            }
            place[2] += 0.02;
            place[3..7].copy_from_slice(&[heading.cos(), 0.0, 0.0, heading.sin()]);
            for joint in &mut place[7..] {
                *joint *= self.rng.random_range(0.9..1.1);
            }
            let speed = (0..machine.speeds).map(|k| {
                let most = if k < 6 { 0.3 } else { 0.0 };
                most * self.rng.random_range(-1.0..1.0_f32)
            });
            speeds.extend(speed);
            places.extend(place);
            let pupil = &mut self.pupils[*i];
            pupil.told = self
                .always
                .unwrap_or_else(|| Self::wish(&self.manner, &mut self.rng));
            pupil.age = 0;
            pupil.went = 0.0;
            pupil.turns = 0.0;
            pupil.began = self.rng.random();
            pupil.airs.fill(0.0);
            pupil.turned.fill(0.0);
            for did in &mut pupil.did {
                did.fill(0.0);
            }
        }
        // So that nobody looks at where they were before.
        let (q, v, f) = (machine.places, machine.speeds, machine.feels);
        for (k, i) in which.iter().enumerate() {
            self.moved.places[i * q..][..q].copy_from_slice(&places[k * q..][..q]);
            self.moved.speeds[i * v..][..v].copy_from_slice(&speeds[k * v..][..v]);
            self.moved.feet[i * f..][..f].fill(0.0);
            let at = self.place(*i);
            if let Some(sight) = self.sights.get_mut(*i) {
                sight.begin(at);
            }
        }
        self.robots.put(which, &places, &speeds)
    }

    /// How far the joints of a leg bend at this time of its beat, see [`BENDS`]: all the way in the middle of its swing, and not at all while it stands.
    fn bends(leg: usize, beat: f32, lifts: f32) -> [(usize, f32); 3] {
        let swings = (beat - STANDS).max(0.0) / (1.0 - STANDS);
        let part = (core::f32::consts::PI * swings).sin();
        BENDS.map(|(k, most)| (6 * leg + k, part * most * lifts))
    }

    /// How much higher than usual a robot lifts its feet, because it sees rough ground. 1 if it sees nothing like that.
    fn lifts(&self, i: usize) -> f32 {
        let Some(sight) = self.sights.get(i).filter(|_| !self.is_shut) else {
            return 1.0;
        };
        let rough = sight.rough(self.robots.machine().stands[2]);
        // So much, it also sees on level ground.
        1.0 + HIGHER.0 * ((rough - HIGHER.1[0]) / (HIGHER.1[1] - HIGHER.1[0])).clamp(0.0, 1.0)
    }

    /// Whether it is told to go anywhere.
    fn walks(&self, i: usize) -> bool {
        self.pupils[i].told.iter().any(|x| x.abs() > 0.1)
    }

    /// For each foot: where the lowest point of its middle is, and how that moves, in the axes of the room.
    fn soles(&self, i: usize) -> Vec<[f32; 6]> {
        let Machine {
            feet, feels, ball, ..
        } = *self.robots.machine();
        let (soles, _) = self.moved.feet[i * feels..][feet..feels].as_chunks::<6>();
        soles
            .iter()
            .map(|[x, y, z, v @ ..]| [*x, *y, z - ball, v[0], v[1], v[2]])
            .collect()
    }

    /// Which feet touch the ground.
    fn touches(&self, i: usize) -> Vec<bool> {
        let Machine { feet, feels, .. } = *self.robots.machine();
        self.moved.feet[i * feels..][..feet]
            .chunks(self.manner.points)
            .map(|points| points.iter().sum::<f32>() > TOUCHES)
            .collect()
    }

    /// Where each foot is in its beat, from 0 to 1. Nothing if it has no clock.
    fn beats(&self, i: usize) -> Option<[f32; 2]> {
        let pupil = &self.pupils[i];
        let time = pupil.age as f32 * self.robots.machine().step;
        let first = (pupil.began + time / self.manner.beat?).fract();
        Some([first, (first + 0.5).fract()])
    }

    /// What a robot sees, and what its teacher knows.
    fn look(&mut self, i: usize, seen: &mut Vec<f32>, known: &mut Vec<f32>) {
        let moves = &self.manner.moves;
        let (place, speed) = self.of(i);
        let pupil = &self.pupils[i];
        let (down, going) = (back(turn(place), [0.0, 0.0, -1.0]), self.goes(i));
        let stands = &self.robots.machine().stands[7..];
        let begun = known.len();
        known.extend(&speed[3..6]);
        known.extend(down);
        known.extend(pupil.told);
        known.extend(moves.iter().map(|k| place[7 + k] - stands[*k]));
        known.extend(moves.iter().map(|k| speed[6 + k]));
        known.extend(&pupil.did[0]);
        if let Some([first, _]) = self.beats(i) {
            let angle = core::f32::consts::TAU * first;
            known.extend([angle.sin(), angle.cos()]);
        }
        let all = known[begun..].to_vec();
        // And only the teacher knows these.
        known.extend([going[0], going[1], speed[2], self.above(i)]);
        known.extend(self.touches(i).into_iter().map(f32::from));
        known.extend(&pupil.airs);
        if self.ground.is_some() {
            // How high the ground is around it, compared with where it would be if the robot just stood.
            let (ahead, usual) = (heads(turn(place)), self.robots.machine().stands[2]);
            for x in LOOKS.0 {
                known.extend(LOOKS.1.map(|y| {
                    let at = [
                        place[0] + x * ahead[0] - y * ahead[1],
                        place[1] + x * ahead[1] + y * ahead[0],
                    ];
                    self.high(at) - (place[2] - usual)
                }));
            }
        }

        let (rng, moves) = (&mut self.rng, self.manner.moves.len());
        seen.extend(all.iter().enumerate().map(|(k, x)| {
            let wrong = match k {
                0..3 => WRONG[0],
                3..6 => WRONG[1],
                6..9 => 0.0,
                k if k < 9 + moves => WRONG[2],
                k if k < 9 + 2 * moves => WRONG[3],
                _ => 0.0,
            };
            x + wrong * rng.random_range(-1.0..1.0)
        }));
        if let Some(sight) = self.sights.get(i) {
            if self.is_shut {
                seen.extend(vec![0.0; self.asks.count()]);
            } else {
                sight.sees(self.robots.machine().stands[2], seen);
            }
        }
    }

    /// How good the last step of a robot was. `goals` is where its joints should be.
    fn reward(&mut self, i: usize, goals: &[f32]) -> f32 {
        let machine = self.robots.machine();
        let (step, moves) = (machine.step, &self.manner.moves);
        let (place, speed) = self.of(i);
        let (going, down) = (self.goes(i), back(turn(place), [0.0, 0.0, -1.0]));
        let square = |x: f32| x * x;
        let squares = |x: &mut dyn Iterator<Item = f32>| x.map(square).sum::<f32>();
        let pupil = &self.pupils[i];
        let told = pupil.told;
        let wrong = square(going[0] - told[0]) + square(going[1] - told[1]);
        let walks = self.walks(i);

        // Only of the joints that it learns to move. The others follow the rest of it.
        let (joints, turns) = (&place[7..], &speed[6..]);
        let torques = squares(&mut moves.iter().map(|&k| {
            let most = machine.strongest[k];
            (machine.pulls[k] * (goals[k] - joints[k]) - machine.damps[k] * turns[k])
                .clamp(-most, most)
        }));
        let jerks = squares(&mut moves.iter().map(|&k| (turns[k] - pupil.turned[k]) / step));
        // No real motor turns faster than it can. Close to that, it already costs a bit.
        let hasty: f32 = moves
            .iter()
            .map(|&k| ((turns[k].abs() / machine.fastest[k] - 0.8) / 0.2).clamp(0.0, 2.0))
            .sum();
        let [did, before] = &pupil.did;
        let changes = squares(&mut did.iter().zip(before).map(|(a, b)| a - b));
        // As if all had twelve joints. Otherwise, who has more to move only gets punished at first, and never learns anything.
        let spins = squares(&mut moves.iter().map(|&k| turns[k]));
        let [torques, jerks, changes, spins] =
            [torques, jerks, changes, spins].map(|x| x * 12.0 / moves.len() as f32);
        let touches = self.touches(i);
        // What everybody should do: go where it is told, and that calmly.
        let follows = (-wrong / 0.25).exp();
        let lately = self.manner.beat.map_or(going[2], |beat| {
            pupil.turns + (going[2] - pupil.turns) * step / (0.5 * beat)
        });
        let turning = (-square(lately - told[2]) / 0.25).exp();
        let rocks = square(speed[3]) + square(speed[4]);
        let leans = square(down[0]) + square(down[1]);
        // Where each sole is, and how it moves.
        let soles = self.soles(i);
        let good = if let Some(beats) = self.beats(i) {
            let (mut steps, lifts) = (0.0, self.lifts(i));
            let pushes: Vec<f32> = self.moved.feet[i * machine.feels..][..machine.feet]
                .chunks(self.manner.points)
                .map(|points| points.iter().sum())
                .collect();
            let all = pushes.iter().sum::<f32>().max(TOUCHES);
            let feet = soles.iter().zip(&touches).zip(&pushes).zip(beats);
            for (leg, (((sole, touches), push), beat)) in feet.enumerate() {
                if *touches {
                    // It slips.
                    steps -= 0.2 * squares(&mut sole[3..].iter().copied());
                    // It stands on an edge, or on two stones.
                    let heights = self.around(place, sole, &UNDER);
                    steps -= 1.0 * ((heights[1] - heights[0]) / LIFTS).min(1.0);
                }
                // Who should stand still keeps both feet down.
                if beat < STANDS || !walks {
                    steps += if *touches { 0.2 } else { 0.0 };
                } else {
                    // Lifting a foot takes two things, and each little bit of them counts: first, no weight on it, and then, it goes up. With only the second, they stand there forever.
                    steps += 0.2 * (1.0 - 2.0 * push / all).clamp(0.0, 1.0);
                    // What counts is the highest ground below it and a bit further on. Else, its toes get caught there.
                    let high = sole[2] - self.around(place, sole, &AHEAD)[1];
                    steps += 0.3 * (high / LIFTS).clamp(0.0, 1.0);
                    // And it bends about as it should.
                    let off = Self::bends(leg, beat, lifts)
                        .map(|(k, bends)| joints[k] - machine.stands[7 + k] - bends);
                    steps += 0.6 * (-2.0 * squares(&mut off.into_iter()).sqrt()).exp();
                }
            }
            // Hips that roll or turn make it walk with its legs apart.
            let apart = squares(&mut [1, 2, 7, 8].into_iter().map(|k| joints[k]));
            // Nobody says that its arms should swing. They should only not be anywhere.
            let arms = ARMS.into_iter().map(|k| joints[k] - machine.stands[7 + k]);
            let arms = squares(&mut arms.into_iter());
            1.0 * follows + 0.8 * turning + 0.15 + steps
                - 0.3 * square(going[2] - lately)
                - 2.0 * square(speed[2])
                - 0.05 * rocks
                - 1.0 * leans
                - 10.0 * square(self.above(i) - machine.stands[2])
                - 1e-3 * spins
                - 1.0 * apart
                - 0.2 * arms
                - 2e-5 * torques
                - 0.2 * hasty
                - 2.5e-7 * jerks
                - 0.01 * changes
        } else {
            let stands = &machine.stands[7..];
            let bent: f32 = joints.iter().zip(stands).map(|(a, b)| (a - b).abs()).sum();
            // A foot that comes down after a while did a real step. Short ones are worse than none.
            let strides: f32 = touches
                .iter()
                .zip(&pupil.airs)
                .filter(|(touches, air)| **touches && **air > 0.0)
                .map(|(_, air)| air.min(0.5) - 0.25)
                .sum();
            // A foot that swings low gets caught, and one on an edge slips off.
            let mut risks = 0.0;
            if self.ground.is_some() {
                for (sole, touches) in soles.iter().zip(&touches) {
                    if *touches {
                        let [low, high] = self.around(place, sole, &BELOW);
                        risks += ((high - low - 0.03) / LIFTS).clamp(0.0, 1.0);
                    } else {
                        let high = sole[2] - self.around(place, sole, &AHEAD)[1];
                        let fast = sole[3].hypot(sole[4]).min(1.0);
                        risks += fast * (1.0 - high / LIFTS).clamp(0.0, 1.0);
                    }
                }
            }
            1.5 * follows + 0.75 * turning
                - 0.25 * risks
                - 2.0 * square(speed[2])
                - 0.05 * rocks
                - 2.5 * leans
                - 2e-4 * torques / square(self.manner.strong)
                - 0.2 * hasty
                - 2.5e-7 * jerks
                - 0.01 * changes
                - if walks { 0.1 } else { 0.5 } * bent
                // This one comes once for each stride, and not all the time.
                + if walks { 2.0 * strides / step * 0.1 } else { 0.0 }
        };

        let turns = turns.to_vec();
        let pupil = &mut self.pupils[i];
        pupil.turned = turns;
        pupil.went += follows;
        pupil.turns = lately;
        for (air, touches) in pupil.airs.iter_mut().zip(touches) {
            *air = if touches { 0.0 } else { *air + step };
        }
        // Never below 0: otherwise, falling down early would be better than a bad walk.
        good.max(0.0) * step
    }

    /// Whether it fell, or is nowhere any more.
    fn fell(&self, i: usize) -> bool {
        let (place, speed) = self.of(i);
        let is_fine = place.iter().chain(speed).all(|x| x.is_finite());
        !is_fine
            || back(turn(place), [0.0, 0.0, -1.0])[2] > -0.5
            || self.above(i) < 0.5 * self.machine().stands[2]
    }
}

/// How the base is turned: w, x, y and z.
fn turn(place: &[f32]) -> [f32; 4] {
    [place[3], place[4], place[5], place[6]]
}

/// Where somebody looks who is turned like that, seen from above.
fn heads([w, x, y, z]: [f32; 4]) -> [f32; 2] {
    let [a, b] = [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)];
    let long = a.hypot(b).max(1e-6);
    [a / long, b / long]
}

/// A direction of the room, as somebody sees it who is turned like that.
fn back([w, x, y, z]: [f32; 4], [a, b, c]: [f32; 3]) -> [f32; 3] {
    // The rows of the matrix are the columns of the one that turns from the robot to the room.
    [
        (1.0 - 2.0 * (y * y + z * z)) * a + 2.0 * (x * y + w * z) * b + 2.0 * (x * z - w * y) * c,
        2.0 * (x * y - w * z) * a + (1.0 - 2.0 * (x * x + z * z)) * b + 2.0 * (y * z + w * x) * c,
        2.0 * (x * z + w * y) * a + 2.0 * (y * z - w * x) * b + (1.0 - 2.0 * (x * x + y * y)) * c,
    ]
}

impl Worlds for Walk {
    fn count(&self) -> usize {
        self.robots.count()
    }

    fn sees(&self) -> usize {
        self.feels()
            + if self.sights.is_empty() {
                0
            } else {
                self.asks.count()
            }
    }

    fn knows(&self) -> usize {
        let grounds = if self.ground.is_some() {
            LOOKS.0.len() * LOOKS.1.len()
        } else {
            0
        };
        self.feels() + 4 + 2 * self.robots.machine().feet / self.manner.points + grounds
    }

    fn does(&self) -> usize {
        self.manner.moves.len()
    }

    fn start(&mut self) -> anyhow::Result<[Vec<f32>; 2]> {
        let (machine, count) = (self.robots.machine().clone(), self.count());
        self.moved = Moved {
            places: vec![0.0; count * machine.places],
            speeds: vec![0.0; count * machine.speeds],
            feet: vec![0.0; count * machine.feels],
        };
        self.begin(&(0..count).collect::<Vec<_>>())?;
        let (mut seen, mut known) = (Vec::new(), Vec::new());
        for i in 0..count {
            if self.always.is_none() {
                // Not all tries end at the same time.
                self.pupils[i].age = self.rng.random_range(0..(LONG / machine.step) as u32);
            }
            self.look(i, &mut seen, &mut known);
        }
        Ok([seen, known])
    }

    fn step(&mut self, actions: &[f32], out: &mut Batch) -> anyhow::Result<()> {
        let machine = self.robots.machine().clone();
        let (count, motors, v) = (self.count(), machine.motors, machine.speeds);
        let moves = self.manner.moves.len();
        let mut goals = machine.stands[7..].repeat(count);
        for (i, (goals, actions)) in goals
            .chunks_mut(motors)
            .zip(actions.chunks(moves))
            .enumerate()
        {
            if let Some(beats) = self.beats(i).filter(|_| self.walks(i)) {
                let lifts = self.lifts(i);
                // It marches on the spot by itself. It learns what it takes not to fall then, and to get anywhere.
                for (leg, beat) in beats.into_iter().enumerate() {
                    for (k, bends) in Self::bends(leg, beat, lifts) {
                        goals[k] += bends;
                    }
                    // That foot comes down at the start of its beat, ahead of it, and the arm is behind it then.
                    let swings = (core::f32::consts::TAU * beat).cos();
                    goals[SWINGS.0[leg]] += SWINGS.1 * self.pupils[i].told[0] * swings;
                }
            }
            for (k, action) in self.manner.moves.iter().zip(actions) {
                let far = FAR[usize::from(*k >= 12)];
                goals[*k] += far * action.clamp(-10.0, 10.0);
            }
        }
        self.robots.step(&goals, &mut self.moved)?;
        self.watch();

        *out = Batch::default();
        let (mut again, mut shoved) = (Vec::new(), Vec::new());
        let mut ignored = Vec::new();
        for i in 0..count {
            let fell = self.fell(i);
            let place = self.of(i).0;
            // At the end of the world, its try just ends.
            let left = self
                .ground
                .as_ref()
                .is_some_and(|ground| !fell && !ground.has([place[0], place[1]]));
            let pupil = &mut self.pupils[i];
            pupil.age += 1;
            pupil.did.swap(0, 1);
            pupil.did[0].copy_from_slice(&actions[i * moves..][..moves]);
            let cut = pupil.age as f32 * machine.step >= LONG || left;
            if fell {
                // Where it is may be no number, and nothing comes after this anyway.
                out.rewards.push(0.0);
                out.last.extend(std::iter::repeat_n(0.0, self.knows()));
            } else {
                let reward = self.reward(i, &goals[i * motors..][..motors]);
                out.rewards.push(reward);
                ignored.clear();
                self.look(i, &mut ignored, &mut out.last);
            }
            out.ended.push(fell);
            out.cut.push(cut && !fell);
            if fell || cut {
                if self.always.is_none() {
                    self.goes_on(i, fell);
                }
                again.push(i);
            } else if self.always.is_none() {
                let changes = (CHANGES / machine.step) as u32;
                if self.pupils[i].age.is_multiple_of(changes) {
                    self.pupils[i].told = Self::wish(&self.manner, &mut self.rng);
                }
                if self.rng.random_bool(f64::from(machine.step / SHOVES.0)) {
                    for k in 0..2 {
                        self.moved.speeds[i * v + k] += self.rng.random_range(-SHOVES.1..SHOVES.1);
                    }
                    shoved.push(i);
                }
            }
        }
        let (mut places, mut speeds) = (Vec::new(), Vec::new());
        for i in &shoved {
            let (place, speed) = self.of(*i);
            places.extend(place);
            speeds.extend(speed);
        }
        self.robots.put(&shoved, &places, &speeds)?;
        self.begin(&again)?;
        for i in 0..count {
            self.look(i, &mut out.seen, &mut out.known);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directions_turn_back() {
        // Turned to the left by 90°: what is ahead of it in the room is on its right.
        let half = core::f32::consts::FRAC_1_SQRT_2;
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(near(
            back([half, 0.0, 0.0, half], [1.0, 0.0, 0.0]),
            [0.0, -1.0, 0.0]
        ));
        // Its nose up by 90° (about y, and the other way round): down is behind it.
        assert!(near(
            back([half, 0.0, -half, 0.0], [0.0, 0.0, -1.0]),
            [-1.0, 0.0, 0.0]
        ));
        // On its left side.
        assert!(near(
            back([half, -half, 0.0, 0.0], [0.0, 0.0, -1.0]),
            [0.0, 1.0, 0.0]
        ));
    }
}
