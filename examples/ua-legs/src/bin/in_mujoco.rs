//! The controllers of robots with legs, for a simulation by somebody else.
//!
//! `py/mujoco_legs.py` starts this, and simulates the robot in `MuJoCo`. First, this writes down the robot: its links, its base, and where its feet are.
//! Then it reads one line for each step: the time, where everything is, how it moves, which feet touch the ground, and what a gyroscope and an accelerometer say. It answers with the torques
//! of the motors, what it wants the ground to do to each foot, whether that was the best that there is, and where it thinks that it is and how fast it moves.
//!
//! The first argument is what to do: `stand`, `trot` or `leap` for the robot with four legs, and `walk`, `reach` or `jump` for the humanoid. The second one is the friction that it believes in. If there is a third one,
//! `alone`, it does not look at where it is and how it moves, but works that out from its gyroscope, its accelerometer, its joints and its feet. With `numb`, it does not even have switches in its
//! feet, and works out which of them stand from what its motors have to do.

use std::io::{BufRead, Write, stdin, stdout};

use anyhow::Context;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Quaternion, SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{
    Aim, Effort, Felt, Floating, Foot, Joints, Pose, Seen, Sense, State, Step, Strained, Touch,
    Touched, Walk, Whole, Wish,
};
use ua_legs::{four_legs, g1, jump::Planned};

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
        mut aim: impl FnMut(f32, State<f32, N>, [bool; F], Elapsed<f32>) -> Option<Aim<f32, N, F>>,
        effort: impl Fn(f32, &State<f32, N>, &Aim<f32, N, F>) -> Option<Effort<f32, N, F>>,
    ) -> anyhow::Result<()> {
        self.describe();
        let mut last = None;
        let (mut torques, mut planned) = (SVector::zeros(), [true; F]);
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
            let aim = aim(x[0], state, touching, time).context("it makes no sense")?;
            let effort = effort(x[0], &state, &aim).context("a state that makes no sense")?;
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

/// Walks where somebody wants it to go.
fn walks<const N: usize, const F: usize>(
    mut walk: Walk<f32, N, F>,
    wish: impl Fn(f32) -> Wish<f32>,
) -> impl FnMut(f32, State<f32, N>, [bool; F], Elapsed<f32>) -> Option<Aim<f32, N, F>> {
    move |now, state, touching, time| {
        let seen = Seen {
            state,
            touching,
            wish: wish(now),
        };
        walk.step(&seen, time)
    }
}

/// It stands for a while before it jumps, in s.
const WAITS: f64 = 0.5;

/// Nobody wants it to go anywhere.
const STAYS: Wish<f32> = Wish {
    moving: Vector2::new(0.0, 0.0),
    turning: 0.0,
};

/// A jump that the example `jump` has planned.
fn planned<const N: usize>(who: &str) -> anyhow::Result<Planned<f32, N>> {
    let plan = Planned::read(include_str!("../../tests/reference/jump.txt"), who);
    Ok(plan.context("nobody planned that")?.cast())
}

fn main() -> anyhow::Result<()> {
    let mut arguments = std::env::args().skip(1);
    let what = arguments.next().context("what should it do?")?;
    let friction = arguments.next().map_or(Ok(0.3), |x| x.parse())?;
    let how = arguments.next().unwrap_or_default();
    // It does not care whether its limbs hit each other.
    let is_careless = arguments.next().is_some_and(|how| how == "careless");
    // Without switches in its feet, it also has to work out which of them stand.
    let (is_alone, is_numb) = (how == "alone" || how == "numb", how == "numb");
    if ["walk", "reach", "jump"].contains(&what.as_str()) {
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
        if what == "jump" {
            let (robot_, feet) = (g1::robot().cast(), g1::feet(1.0));
            let plan = planned("humanoid")?;
            let control = g1::follower::<f32>(friction);
            return robot.run(
                is_alone.then(g1::sense),
                is_numb.then(g1::touch),
                |now, state, _, _| {
                    Some(plan.follow(&robot_, &feet, f64::from(now) - WAITS, &state))
                },
                |_, state, aim| g1::effort(&control, &limbs, state, aim),
            );
        }
        if what == "reach" {
            return robot.run(
                is_alone.then(g1::sense),
                is_numb.then(g1::touch),
                walks(g1::walk(), |_| STAYS),
                |now, state, aim| {
                    let pulls = g1::hand(1).pulls(control.robot(), state, &g1::circle(now), 200.0);
                    g1::effort_towards(&control, &limbs, state, aim, &pulls)
                },
            );
        }
        return robot.run(
            is_alone.then(g1::sense),
            is_numb.then(g1::touch),
            walks(g1::walk(), g1::stroll),
            |_, state, aim| {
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
    let effort = |_, state: &_, aim: &_| control.step(state, aim);
    let (sense, touch) = (
        is_alone.then(four_legs::sense),
        is_numb.then(four_legs::touch),
    );
    if what == "leap" {
        let (robot_, feet) = (four_legs::robot().cast(), four_legs::feet(1.0));
        let plan = planned("legs")?;
        let control = control.with_center([true; 3]);
        robot.run(
            sense,
            touch,
            |now, state, _, _| Some(plan.follow(&robot_, &feet, f64::from(now) - WAITS, &state)),
            |_, state, aim| control.step(state, aim),
        )
    } else if what == "trot" {
        robot.run(
            sense,
            touch,
            walks(four_legs::walk(), four_legs::stroll),
            effort,
        )
    } else {
        let story = |now, state, _, _| Some(four_legs::story(now, &state));
        robot.run(sense, touch, story, effort)
    }
}
