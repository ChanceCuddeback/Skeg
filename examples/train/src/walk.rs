use std::ops::Range;

use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{Batch, Engine, Machine, Moved, Mujoco, Worlds};

/// How a robot should walk: ahead and to the left in m/s, and how fast it should turn to the left in rad/s. All of that as the robot itself sees it.
pub type Told = [f32; 3];

/// How often somebody tells each robot to walk in another way, in s.
const CHANGES: f32 = 5.0;
/// How long a try lasts, in s.
const LONG: f32 = 20.0;
/// How often somebody shoves each robot on average, in s, and how much faster it is then in each direction, in m/s.
const SHOVES: (f32, f32) = (8.0, 0.6);
/// How much an answer of 1 moves the goal of a joint, in rad.
const FAR: f32 = 0.25;
/// How wrong its sensors are, at most: how it turns in rad/s, which way is up, its joints in rad, and how fast they turn in rad/s.
const WRONG: [f32; 4] = [0.2, 0.05, 0.01, 1.5];
/// A foot that pushes harder than that touches the ground, in N.
const TOUCHES: f32 = 5.0;
/// What is different in each world.
const VARIES: &str = r#"{"friction": [0.4, 1.2], "mass": [0.9, 1.1], "load": [0.0, 2.0], "rubs": [0.5, 2.0], "strong": [0.9, 1.1], "hard": [0.006, 0.02]}"#;

/// What is different for robots with four legs and with two.
#[derive(Clone, Debug)]
struct Manner {
    /// How it should walk, in the directions of [`Told`].
    wishes: [Range<f32>; 3],
    /// It learns to move its first joints, so many of them. The others stay where they are, like the arms of a humanoid.
    moves: usize,
    /// So many points next to each other belong to one foot.
    points: usize,
    /// How long two steps take, in s. Then, it has a clock, and its feet should stand one after the other. Without that, it finds its own rhythm.
    beat: Option<f32>,
}

/// So much of a beat, each foot should stand.
const STANDS: f32 = 0.55;
/// How high the middle of a foot should be while it swings, in m.
const LIFTS: f32 = 0.08;

/// A leg with six joints lifts its foot like that (a reference motion): hip, knee and ankle, and how far each bends, in rad. To find that by chance takes them very long.
const BENDS: [(usize, f32); 3] = [(0, -0.3), (3, 0.6), (4, -0.3)];

impl Manner {
    /// What fits to this robot.
    fn of(machine: &Machine) -> Self {
        if machine.feels > machine.feet {
            Self {
                wishes: [-0.5..1.0, -0.3..0.3, -0.8..0.8],
                moves: 12,
                points: 4,
                beat: Some(0.8),
            }
        } else {
            Self {
                wishes: [-1.0..1.0, -0.5..0.5, -1.0..1.0],
                moves: machine.motors,
                points: 1,
                beat: None,
            }
        }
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
}

/// Robots with legs that should walk as somebody tells them.
///
/// **What a robot sees** is only what its own sensors say: how it turns, which way is up, and its joints. And what it was told, and what it did last. All of that is a bit wrong, each time in another way. It does not know how fast it walks, as no
/// sensor says that.
///
/// **No two worlds are the same.** The floor is more or less slippery and soft, each part of the robot is heavier or lighter than it should be, its motors are stronger or weaker, and its joints rub more or less. Somebody shoves it from
/// time to time.
#[derive(Debug)]
pub struct Walk {
    robots: Mujoco,
    manner: Manner,
    moved: Moved,
    pupils: Vec<Pupil>,
    rng: StdRng,
    /// If it is there, all robots do that, and nobody shoves them.
    always: Option<Told>,
}

impl Walk {
    /// So many of the robots in `examples/train/robots`.
    ///
    /// # Errors
    ///
    /// As for [`Mujoco::new`].
    pub fn new(robot: &str, count: usize, engine: &Engine, seed: u64) -> anyhow::Result<Self> {
        let robots = Mujoco::new(robot, count, engine, VARIES, seed)?;
        let manner = Manner::of(robots.machine());
        let (motors, feet) = (manner.moves, robots.machine().feet / manner.points);
        let pupil = Pupil {
            told: [0.0; 3],
            did: [vec![0.0; motors], vec![0.0; motors]],
            turned: vec![0.0; robots.machine().motors],
            airs: vec![0.0; feet],
            age: 0,
            began: 0.0,
        };
        Ok(Self {
            robots,
            manner,
            moved: Moved::default(),
            pupils: vec![pupil; count],
            rng: StdRng::seed_from_u64(seed),
            always: None,
        })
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
        }
        self.robots.put(which, &places, &speeds)
    }

    /// How far the joints of a leg bend at this time of its beat, see [`BENDS`]: all the way in the middle of its swing, and not at all while it stands.
    fn bends(leg: usize, beat: f32) -> [(usize, f32); 3] {
        let swings = (beat - STANDS).max(0.0) / (1.0 - STANDS);
        let part = (core::f32::consts::PI * swings).sin();
        BENDS.map(|(k, most)| (6 * leg + k, part * most))
    }

    /// Whether it is told to go anywhere.
    fn walks(&self, i: usize) -> bool {
        self.pupils[i].told.iter().any(|x| x.abs() > 0.1)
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
        let moves = self.manner.moves;
        let (place, speed) = self.of(i);
        let pupil = &self.pupils[i];
        let (down, going) = (back(turn(place), [0.0, 0.0, -1.0]), self.goes(i));
        let stands = &self.robots.machine().stands[7..];
        let begun = known.len();
        known.extend(&speed[3..6]);
        known.extend(down);
        known.extend(pupil.told);
        let bent = place[7..].iter().zip(stands).map(|(q, stands)| q - stands);
        known.extend(bent.take(moves));
        known.extend(&speed[6..][..moves]);
        known.extend(&pupil.did[0]);
        if let Some([first, _]) = self.beats(i) {
            let angle = core::f32::consts::TAU * first;
            known.extend([angle.sin(), angle.cos()]);
        }
        let all = known[begun..].to_vec();
        // And only the teacher knows these.
        known.extend([going[0], going[1], speed[2], place[2]]);
        known.extend(self.touches(i).into_iter().map(f32::from));
        known.extend(&pupil.airs);

        let rng = &mut self.rng;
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
    }

    /// How good the last step of a robot was. `goals` is where its joints should be.
    fn reward(&mut self, i: usize, goals: &[f32]) -> f32 {
        let machine = self.robots.machine();
        let (step, moves) = (machine.step, self.manner.moves);
        let (place, speed) = self.of(i);
        let (going, down) = (self.goes(i), back(turn(place), [0.0, 0.0, -1.0]));
        let square = |x: f32| x * x;
        let squares = |x: &mut dyn Iterator<Item = f32>| x.map(square).sum::<f32>();
        let pupil = &self.pupils[i];
        let told = pupil.told;
        let wrong = square(going[0] - told[0]) + square(going[1] - told[1]);
        let walks = self.walks(i);

        // Only of the joints that it learns to move. The others follow the rest of it.
        let (joints, turns) = (&place[7..][..moves], &speed[6..]);
        let torques = squares(&mut (0..moves).map(|k| {
            let most = machine.strongest[k];
            (machine.pulls[k] * (goals[k] - joints[k]) - machine.damps[k] * turns[k])
                .clamp(-most, most)
        }));
        let jerks = squares(&mut (0..moves).map(|k| (turns[k] - pupil.turned[k]) / step));
        let [did, before] = &pupil.did;
        let changes = squares(&mut did.iter().zip(before).map(|(a, b)| a - b));
        let touches = self.touches(i);
        // What everybody should do: go where it is told, and that calmly.
        let follows = (-wrong / 0.25).exp();
        let turning = (-square(going[2] - told[2]) / 0.25).exp();
        let rocks = square(speed[3]) + square(speed[4]);
        let leans = square(down[0]) + square(down[1]);
        let good = if let Some(beats) = self.beats(i) {
            // Where each sole is, and how it moves.
            let soles = &self.moved.feet[i * machine.feels + machine.feet..];
            let (soles, _) = soles.as_chunks::<6>();
            let mut steps = 0.0;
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
                }
                // Who should stand still keeps both feet down.
                if beat < STANDS || !walks {
                    steps += if *touches { 0.2 } else { 0.0 };
                } else {
                    // Lifting a foot takes two things, and each little bit of them counts: first, no weight on it, and then, it goes up. With only the second, they stand there forever.
                    steps += 0.2 * (1.0 - 2.0 * push / all).clamp(0.0, 1.0);
                    steps += 0.3 * (sole[2] / LIFTS).clamp(0.0, 1.0);
                    // And it bends about as it should.
                    let off = Self::bends(leg, beat)
                        .map(|(k, bends)| joints[k] - machine.stands[7 + k] - bends);
                    steps += 0.6 * (-2.0 * squares(&mut off.into_iter()).sqrt()).exp();
                }
            }
            // Hips that roll or turn make it walk with its legs apart.
            let apart = squares(&mut [1, 2, 7, 8].into_iter().map(|k| joints[k]));
            1.0 * follows + 0.5 * turning + 0.15 + steps
                - 2.0 * square(speed[2])
                - 0.05 * rocks
                - 1.0 * leans
                - 10.0 * square(place[2] - machine.stands[2])
                - 1e-3 * squares(&mut turns[..moves].iter().copied())
                - 1.0 * apart
                - 2e-5 * torques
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
            1.5 * follows + 0.75 * turning
                - 2.0 * square(speed[2])
                - 0.05 * rocks
                - 2.5 * leans
                - 2e-4 * torques
                - 2.5e-7 * jerks
                - 0.01 * changes
                - if walks { 0.1 } else { 0.5 } * bent
                // This one comes once for each stride, and not all the time.
                + if walks { 2.0 * strides / step * 0.1 } else { 0.0 }
        };

        let turns = turns.to_vec();
        let pupil = &mut self.pupils[i];
        pupil.turned = turns;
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
            || place[2] < 0.5 * self.machine().stands[2]
    }
}

/// How the base is turned: w, x, y and z.
fn turn(place: &[f32]) -> [f32; 4] {
    [place[3], place[4], place[5], place[6]]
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
        9 + 3 * self.manner.moves + if self.manner.beat.is_some() { 2 } else { 0 }
    }

    fn knows(&self) -> usize {
        self.sees() + 4 + 2 * self.robots.machine().feet / self.manner.points
    }

    fn does(&self) -> usize {
        self.manner.moves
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
        let moves = self.manner.moves;
        let mut goals = machine.stands[7..].repeat(count);
        for (i, (goals, actions)) in goals
            .chunks_mut(motors)
            .zip(actions.chunks(moves))
            .enumerate()
        {
            if let Some(beats) = self.beats(i).filter(|_| self.walks(i)) {
                // It marches on the spot by itself. It learns what it takes not to fall then, and to get anywhere.
                for (leg, beat) in beats.into_iter().enumerate() {
                    for (k, bends) in Self::bends(leg, beat) {
                        goals[k] += bends;
                    }
                }
            }
            for (goal, action) in goals.iter_mut().zip(actions) {
                *goal += FAR * action.clamp(-10.0, 10.0);
            }
        }
        self.robots.step(&goals, &mut self.moved)?;

        *out = Batch::default();
        let (mut again, mut shoved) = (Vec::new(), Vec::new());
        let mut ignored = Vec::new();
        for i in 0..count {
            let fell = self.fell(i);
            let pupil = &mut self.pupils[i];
            pupil.age += 1;
            pupil.did.swap(0, 1);
            pupil.did[0].copy_from_slice(&actions[i * moves..][..moves]);
            let cut = pupil.age as f32 * machine.step >= LONG;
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
