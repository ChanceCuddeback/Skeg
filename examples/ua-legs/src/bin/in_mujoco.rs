//! The controllers of robots with legs, for a simulation by somebody else.
//!
//! `py/mujoco_legs.py` starts this, and simulates the robot in `MuJoCo`. First, this writes down the robot: its links, its base, and where its feet are.
//! Then it reads one line for each step: the time, where everything is, how it moves, which feet touch the ground, and what a gyroscope and an accelerometer say. It answers with the torques
//! of the motors, what it wants the ground to do to each foot, whether that was the best that there is, and where it thinks that it is and how fast it moves.
//!
//! The first argument is what to do: `stand` or `trot` for the robot with four legs, and `walk` for the humanoid. The second one is the friction that it believes in. If there is a third one,
//! `alone`, it does not look at where it is and how it moves, but works that out from its gyroscope, its accelerometer, its joints and its feet. With `numb`, it does not even have switches in its
//! feet, and works out which of them stand from what its motors have to do. With `feels`, it is `alone`, but it feels with its feet how steep and how slippery the ground is. Then, the friction is
//! only what it believes at first. At the end of each answer, it also says what it feels.

use std::io::{BufRead, Write, stdin, stdout};

use anyhow::Context;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Quaternion, SVector, UnitQuaternion, Vector3},
};
use skeg_body::{
    Aim, Effort, Feel, Felt, Floating, Foot, Footing, Joints, Pose, Seen, Sense, State, Step,
    Strained, Terrain, Touch, Trodden, Walk, Whole, WholeBody, Wish,
};
use ua_legs::{four_legs, g1};

fn write(name: &str, numbers: impl IntoIterator<Item = f64>) {
    let numbers: Vec<String> = numbers.into_iter().map(|x| format!("{x:?}")).collect();
    println!("{name} {}", numbers.join(" "));
}

/// Says what to do at a time, from where the robot is, which feet touch the ground, and what they feel.
trait Plan<const N: usize, const F: usize>:
    FnMut(
    f32,
    State<f32, N>,
    [bool; F],
    Option<&Feel<f32, N, F>>,
    Elapsed<f32>,
) -> Option<Aim<f32, N, F>>
{
}

impl<const N: usize, const F: usize, T> Plan<N, F> for T where
    T: FnMut(
        f32,
        State<f32, N>,
        [bool; F],
        Option<&Feel<f32, N, F>>,
        Elapsed<f32>,
    ) -> Option<Aim<f32, N, F>>
{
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

    /// `aim` says what to do at a time, and `effort` finds the torques for that.
    fn run<const U: usize>(
        &self,
        mut sense: Option<Sense<f32, N, F>>,
        mut touch: Option<Touch<f32, N, F, U>>,
        mut feel: Option<Feel<f32, N, F>>,
        mut aim: impl Plan<N, F>,
        effort: impl Fn(&State<f32, N>, &Aim<f32, N, F>, Option<f32>) -> Option<Effort<f32, N, F>>,
    ) -> anyhow::Result<()> {
        self.describe();
        let mut last = None;
        let (mut torques, mut planned) = (SVector::zeros(), [true; F]);
        let (mut last_effort, mut pushes) = (None, [Vector3::zeros(); F]);
        for line in stdin().lock().lines() {
            let numbers: Result<Vec<f32>, _> = line?.split_whitespace().map(str::parse).collect();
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
                    let touched = touch
                        .step(
                            &Strained {
                                felt,
                                torques,
                                planned,
                            },
                            time,
                        )
                        .context("it feels nonsense")?;
                    pushes = touched.pushes;
                    // Somebody who feels the ground also has switches in the feet.
                    if feel.is_none() {
                        (felt.standing, touching) = (touched.standing, touched.standing);
                    }
                }
                state = sense.step(&felt, time).context("it feels nonsense")?;
                pushes = pushes.map(|push| state.pose.turn * push);
            }
            // What the ground did when it wanted to push like in the last step.
            let mut footing = None;
            if let Some(feel) = feel.as_mut() {
                let trodden = Trodden {
                    state,
                    touching,
                    planned,
                    effort: last_effort,
                    pushes,
                    corrected: sense.as_ref().map_or_else(Vector3::zeros, Sense::corrected),
                };
                footing = Some(feel.step(&trodden, time).context("it feels nonsense")?);
            }
            let friction = footing.map(|footing| footing.friction);
            let aim =
                aim(x[0], state, touching, feel.as_ref(), time).context("it makes no sense")?;
            let effort = effort(&state, &aim, friction).context("a state that makes no sense")?;
            last_effort = Some(effort);
            torques = effort.torques;
            planned = aim.feet.map(|step| matches!(step, Step::Stands(_)));
            let answers = effort.pushes.iter().flat_map(|push| push.iter().copied());
            let turn = state.pose.turn;
            let answer = effort
                .torques
                .iter()
                .copied()
                .chain(answers)
                .chain([if effort.is_best { 1.0 } else { 0.0 }])
                .chain(state.pose.place.iter().copied())
                .chain([turn.w, turn.i, turn.j, turn.k])
                .chain(state.speeds.moving.iter().copied())
                .chain(touching.map(|touches| if touches { 1.0 } else { 0.0 }));
            // Nobody has to read these: how slippery and how soft the ground is, and which way it pushes where the robot is.
            let feels = feel.iter().zip(footing).flat_map(|(feel, footing)| {
                let spot = feel.spot(&state.pose.place.xy());
                let up = spot.map_or_else(Vector3::zeros, |spot| spot.up);
                let Footing {
                    friction,
                    sink,
                    uneven,
                } = footing;
                [friction, sink, uneven, up.x, up.y, up.z]
            });
            write("do", answer.chain(feels).map(f64::from));
            stdout().flush()?;
        }
        Ok(())
    }
}

/// Walks where somebody wants it to go.
fn walks<const N: usize, const F: usize>(
    mut walk: Walk<f32, N, F>,
    wish: impl Fn(f32) -> Wish<f32>,
) -> impl Plan<N, F> {
    move |now, state, touching, feel, time| {
        let seen = Seen {
            state,
            touching,
            wish: wish(now),
        };
        match feel {
            Some(feel) => walk.step_on(&seen, feel, time),
            None => walk.step(&seen, time),
        }
    }
}

/// The same controller on ground that is as slippery as that, if somebody knows.
fn believing<const N: usize, const F: usize, const U: usize, const K: usize, const C: usize>(
    control: &WholeBody<f32, N, F, U, K, C>,
    friction: Option<f32>,
) -> WholeBody<f32, N, F, U, K, C> {
    let mut control = *control;
    if let Some(friction) = friction {
        control.believe(&[friction; F]);
    }
    control
}

fn main() -> anyhow::Result<()> {
    let mut arguments = std::env::args().skip(1);
    let what = arguments.next().context("what should it do?")?;
    let friction = arguments.next().map_or(Ok(0.3), |x| x.parse())?;
    let how = arguments.next().unwrap_or_default();
    // It does not care whether its limbs hit each other.
    let is_careless = arguments.next().is_some_and(|how| how == "careless");
    // Without switches in its feet, it also has to work out which of them stand.
    let (is_numb, feels) = (how == "numb", how == "feels");
    let is_alone = how == "alone" || is_numb || feels;
    if what == "walk" {
        let robot = Machine {
            robot: g1::robot(),
            feet: g1::feet(1.0),
            radius: 0.0,
            ends: g1::PARTS.map(|part| part.ends),
            start: g1::standing(),
            sensor: g1::SENSOR,
            sticky: 0.3,
        };
        let (control, limbs) = (g1::control::<f32>(friction), g1::limbs());
        return robot.run(
            is_alone.then(g1::sense),
            (is_numb || feels).then(g1::touch),
            feels.then(|| g1::feel(friction)),
            walks(g1::walk(), g1::stroll),
            |state, aim, friction| {
                let control = believing(&control, friction);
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
    };
    let control = four_legs::control::<f32>(friction);
    let effort = |state: &_, aim: &_, friction| believing(&control, friction).step(state, aim);
    let feel = feels.then(|| four_legs::feel(friction));
    let (sense, touch) = (
        is_alone.then(four_legs::sense),
        (is_numb || feels).then(four_legs::touch),
    );
    if what == "trot" {
        robot.run(
            sense,
            touch,
            feel,
            walks(four_legs::walk(), four_legs::stroll),
            effort,
        )
    } else {
        let story = |now, state, _, _: Option<&_>, _| Some(four_legs::story(now, &state));
        robot.run(sense, touch, feel, story, effort)
    }
}
