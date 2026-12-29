//! The controllers of robots with legs, for a simulation by somebody else.
//!
//! `py/mujoco_legs.py` starts this, and simulates the robot in `MuJoCo`. First, this writes down the robot: its links, its base, and where its feet are.
//! Then it reads one line for each step: the time, where everything is, how it moves, which feet touch the ground, and what a gyroscope and an accelerometer say. It answers with the torques
//! of the motors, what it wants the ground to do to each foot, whether that was the best that there is, and where it thinks that it is and how fast it moves.
//!
//! The first argument is what to do: `stand` or `trot` for the robot with four legs, and `walk` for the humanoid. The second one is the friction that it believes in. If there is a third one,
//! `alone`, it does not look at where it is and how it moves, but works that out from its gyroscope, its accelerometer, its joints and its feet. With `numb`, it does not even have switches in its
//! feet, and works out which of them stand from what its motors have to do. With `sees`, it is alone but has eyes, and keeps a map of the ground. `sees-only` is the same, but its feet do not
//! correct the map. Then, there are more kinds of lines, see [`Watch::listen`], and it also writes down its eyes. The map does not change how it walks.
//! With `knows:10`, it is `alone`, but somebody told it that the ground goes up by 10° after the first 0.4 m. With `plans:10`, it also plans three steps ahead instead of one.

use std::io::{BufRead, Write, stdin, stdout};

use anyhow::Context;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Quaternion, SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{
    Aim, Effort, Felt, Floating, Foot, Joints, Pose, Seen, Sense, Spot, State, Step, Strained,
    Terrain, Touch, Touched, Unknown, Walk, Whole, Wish,
};
use ua_legs::{
    eye::{Eye, Map},
    four_legs, g1,
    sight::Watch,
};

fn write(name: &str, numbers: impl IntoIterator<Item = f64>) {
    let numbers: Vec<String> = numbers.into_iter().map(|x| format!("{x:?}")).collect();
    println!("{name} {}", numbers.join(" "));
}

/// What the simulation has to know about a robot.
struct Machine<const N: usize, const F: usize> {
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    /// Of the balls that are its feet. 0 if they have flat soles, with a point at each corner.
    radius: f64,
    ends: [[f64; 2]; N],
    start: State<f64, N>,
    /// Where its gyroscope and its accelerometer are on the base.
    sensor: [f64; 3],
    /// Friction in each joint, in N m. The controller does not know about it.
    sticky: f64,
    eyes: [Eye<f64>; 2],
}

impl<const N: usize, const F: usize> Machine<N, F> {
    fn describe(&self) {
        let links = self.robot.tree().links().iter().flat_map(|link| {
            let mut row = vec![link.parent.map_or(-1.0, |parent| parent as f64), 0.0];
            row.extend(link.place.iter());
            row.extend(link.turn.matrix().transpose().iter());
            row.push(link.mass);
            row.extend(link.center.iter());
            row.extend([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].map(|at| link.inertia[at]));
            row.push(link.rotor);
            row
        });
        write("links", links);
        let base = self.robot.base();
        let inertia = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].map(|at| base.inertia[at]);
        write(
            "base",
            [base.mass]
                .into_iter()
                .chain(base.center.iter().copied())
                .chain(inertia),
        );
        let feet = self.feet.iter().flat_map(|foot| {
            let link = foot.link.map_or(-1.0, |link| link as f64);
            [link, foot.at.x, foot.at.y, foot.at.z]
        });
        write("feet", feet);
        write("ends", self.ends.into_iter().flatten());
        let start = &self.start;
        write(
            "start",
            start
                .pose
                .place
                .iter()
                .chain(start.positions.iter())
                .copied(),
        );
        write(
            "more",
            [self.radius, self.sticky].into_iter().chain(self.sensor),
        );
    }

    /// Whoever sees also says where its eyes are: for each, its link, its place there, and its turn, row by row.
    fn watch(&self, map: Map, feels: bool) -> Watch<N, F> {
        let feet = self.feet.map(|foot| Foot {
            link: foot.link,
            at: foot.at.cast(),
            friction: foot.friction as f32,
            strongest: foot.strongest as f32,
        });
        let radius = self.radius as f32;
        Watch::new(&self.robot, feet, radius, &self.eyes, map, feels)
    }

    fn describe_eyes(&self) {
        let eyes = self.eyes.iter().flat_map(|eye| {
            let mut row = vec![eye.link.map_or(-1.0, |link| link as f64)];
            row.extend(eye.pose.place.iter());
            row.extend(
                eye.pose
                    .turn
                    .to_rotation_matrix()
                    .matrix()
                    .transpose()
                    .iter(),
            );
            row
        });
        write("eyes", eyes);
    }

    /// `aim` says what to do at a time, and `effort` finds the torques for that.
    fn run<const U: usize>(
        &self,
        mut sense: Option<Sense<f32, N, F>>,
        mut touch: Option<Touch<f32, N, F, U>>,
        mut watch: Option<Watch<N, F>>,
        mut aim: impl FnMut(f32, State<f32, N>, [bool; F], Elapsed<f32>) -> Option<Aim<f32, N, F>>,
        effort: impl Fn(&State<f32, N>, &Aim<f32, N, F>) -> Option<Effort<f32, N, F>>,
    ) -> anyhow::Result<()> {
        self.describe();
        if watch.is_some() {
            self.describe_eyes();
        }
        let mut last = None;
        let (mut torques, mut planned) = (SVector::zeros(), [true; F]);
        for line in stdin().lock().lines() {
            let line = line?;
            let is_other = watch
                .as_mut()
                .map_or(Ok(false), |watch| watch.listen(&line))?;
            if is_other {
                stdout().flush()?;
                continue;
            }
            let numbers: Result<Vec<f32>, _> = line.split_whitespace().map(str::parse).collect();
            let x = numbers.context("a number is not a number")?;
            let size = 1 + 7 + N + 6 + N + F + 6;
            anyhow::ensure!(x.len() == size, "{size} numbers for each step");
            let vector = |i: usize| Vector3::new(x[i], x[i + 1], x[i + 2]);
            let turn = Quaternion::new(x[4], x[5], x[6], x[7]);
            let mut state = State {
                pose: Pose {
                    place: vector(1),
                    turn: UnitQuaternion::new_normalize(turn),
                },
                positions: SVector::from_column_slice(&x[8..8 + N]),
                speeds: Whole {
                    moving: vector(8 + N),
                    turning: vector(11 + N),
                    joints: SVector::from_column_slice(&x[14 + N..14 + 2 * N]),
                },
            };
            let mut touching = core::array::from_fn(|f| x[14 + 2 * N + f] > 0.5);
            let time = Elapsed::seconds(x[0] - last.replace(x[0]).unwrap_or(x[0]));
            if let Some(sense) = sense.as_mut() {
                let mut felt = Felt {
                    turning: vector(14 + 2 * N + F),
                    acceleration: vector(17 + 2 * N + F),
                    joints: Joints {
                        positions: state.positions,
                        speeds: state.speeds.joints,
                    },
                    standing: touching,
                };
                if let Some(touch) = touch.as_mut() {
                    let Touched { standing, .. } = touch
                        .step(
                            &Strained {
                                felt,
                                torques,
                                planned,
                            },
                            time,
                        )
                        .context("it feels nonsense")?;
                    (felt.standing, touching) = (standing, standing);
                }
                state = sense.step(&felt, time).context("it feels nonsense")?;
            }
            if let Some(watch) = watch.as_mut() {
                watch
                    .step(x[0], &state, &touching)
                    .context("it is nowhere")?;
            }
            let aim = aim(x[0], state, touching, time).context("it makes no sense")?;
            let effort = effort(&state, &aim).context("a state that makes no sense")?;
            torques = effort.torques;
            planned = aim.feet.map(|step| matches!(step, Step::Stands(_)));
            let pushes = effort.pushes.iter().flat_map(|push| push.iter().copied());
            let turn = state.pose.turn;
            let answer = effort
                .torques
                .iter()
                .copied()
                .chain(pushes)
                .chain([if effort.is_best { 1.0 } else { 0.0 }])
                .chain(state.pose.place.iter().copied())
                .chain([turn.w, turn.i, turn.j, turn.k])
                .chain(state.speeds.moving.iter().copied())
                .chain(touching.map(|touches| if touches { 1.0 } else { 0.0 }));
            write("do", answer.map(f64::from));
            stdout().flush()?;
        }
        Ok(())
    }
}

/// Ground that goes up after the first 0.4 m by so much for each m.
struct Slope(f32);

impl Terrain<f32> for Slope {
    fn spot(&self, place: &Vector2<f32>) -> Option<Spot<f32>> {
        let far = place.x - 0.4;
        let rise = if far > 0.0 { self.0 } else { 0.0 };
        Some(Spot {
            height: rise * far,
            up: Vector3::new(-rise, 0.0, 1.0).normalize(),
        })
    }
}

/// Walks where somebody wants it to go.
fn walks<const N: usize, const F: usize>(
    mut walk: Walk<f32, N, F>,
    slope: Option<Slope>,
    wish: impl Fn(f32) -> Wish<f32>,
) -> impl FnMut(f32, State<f32, N>, [bool; F], Elapsed<f32>) -> Option<Aim<f32, N, F>> {
    move |now, state, touching, time| {
        let seen = Seen {
            state,
            touching,
            wish: wish(now),
        };
        match &slope {
            Some(slope) => walk.step_on(&seen, slope, time),
            None => walk.step_on(&seen, &Unknown, time),
        }
    }
}

fn planning<const N: usize, const F: usize>(walk: Walk<f32, N, F>, plans: bool) -> Walk<f32, N, F> {
    if plans { walk.with_plan() } else { walk }
}

fn main() -> anyhow::Result<()> {
    let mut arguments = std::env::args().skip(1);
    let what = arguments.next().context("what should it do?")?;
    let friction = arguments.next().map_or(Ok(0.3), |x| x.parse())?;
    let how = arguments.next().unwrap_or_default();
    // Somebody told it how steep the ground is, in degrees.
    let (how, slope) = match how.split_once(':') {
        Some((how, slope)) => (how, Some(Slope(slope.parse::<f32>()?.to_radians().tan()))),
        None => (how.as_str(), None),
    };
    let plans = how == "plans";
    // It does not care whether its limbs hit each other.
    let is_careless = arguments.next().is_some_and(|how| how == "careless");
    // Without switches in its feet, it also has to work out which of them stand.
    let (sees, is_numb) = (how == "sees" || how == "sees-only", how == "numb");
    let (is_alone, feels) = (
        ["alone", "numb", "knows", "plans"].contains(&how) || sees,
        how == "sees",
    );
    if what == "walk" {
        let robot = Machine {
            robot: g1::robot(),
            feet: g1::feet(1.0),
            radius: 0.0,
            ends: g1::PARTS.map(|part| part.ends),
            start: g1::standing(),
            sensor: g1::SENSOR,
            sticky: 0.3,
            eyes: g1::eyes(),
        };
        let (control, limbs) = (g1::control::<f32>(friction), g1::limbs());
        return robot.run(
            is_alone.then(g1::sense),
            is_numb.then(g1::touch),
            sees.then(|| robot.watch(g1::map(), feels)),
            walks(planning(g1::walk(), plans), slope, g1::stroll),
            |state, aim| {
                if is_careless {
                    control.step(state, aim)
                } else {
                    g1::effort(&control, &limbs, state, aim)
                }
            },
        );
    }
    let robot = Machine {
        robot: four_legs::robot(),
        feet: four_legs::feet(1.0),
        radius: 0.02,
        ends: core::array::from_fn(|i| four_legs::ENDS[i % 3]),
        start: four_legs::standing(),
        sensor: [0.02, 0.0, 0.03],
        sticky: 0.0,
        eyes: four_legs::eyes(),
    };
    let control = four_legs::control::<f32>(friction);
    let effort = |state: &_, aim: &_| control.step(state, aim);
    let (sense, touch) = (
        is_alone.then(four_legs::sense),
        is_numb.then(four_legs::touch),
    );
    let watch = sees.then(|| robot.watch(four_legs::map(), feels));
    if what == "trot" {
        robot.run(
            sense,
            touch,
            watch,
            walks(planning(four_legs::walk(), plans), slope, four_legs::stroll),
            effort,
        )
    } else {
        let story = |now, state, _, _| Some(four_legs::story(now, &state));
        robot.run(sense, touch, watch, story, effort)
    }
}
