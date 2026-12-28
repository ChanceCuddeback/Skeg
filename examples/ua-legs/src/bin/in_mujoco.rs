//! The controller of a robot with four legs, for a simulation by somebody else.
//!
//! `py/mujoco_legs.py` starts this, and simulates the robot in `MuJoCo`. First, this writes down the robot: its links, its base, and where its feet are.
//! Then it reads one line for each step: the time, where everything is, how it moves, and which feet touch the ground. It answers with the torques of the motors, what it wants
//! the ground to do to each foot, whether that was the best that there is, and where it thinks that it is and how fast it moves.
//!
//! The first argument is what to do, `stand` or `trot`, and the second one the friction that it believes in. If there is a third one, `alone`, it does not look at where it is and how it
//! moves, but works that out from its gyroscope, its accelerometer, its joints and its feet.

use std::io::{BufRead, Write, stdin, stdout};

use anyhow::Context;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Quaternion, SVector, UnitQuaternion, Vector3},
};
use skeg_body::{Felt, Joints, Pose, Seen, State, Whole};
use ua_legs::four_legs::{self, story, stroll};

fn write(name: &str, numbers: impl IntoIterator<Item = f64>) {
    let numbers: Vec<String> = numbers.into_iter().map(|x| format!("{x:?}")).collect();
    println!("{name} {}", numbers.join(" "));
}

fn describe() {
    let robot = four_legs::robot();
    let links = robot.tree().links().iter().flat_map(|link| {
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
    let base = robot.base();
    let inertia = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)].map(|at| base.inertia[at]);
    write(
        "base",
        [base.mass]
            .into_iter()
            .chain(base.center.iter().copied())
            .chain(inertia),
    );
    let feet = four_legs::feet::<f64>(1.0);
    let feet = feet.iter().flat_map(|foot| {
        let link = foot.link.map_or(-1.0, |link| link as f64);
        [link, foot.at.x, foot.at.y, foot.at.z]
    });
    write("feet", feet);
    write(
        "ends",
        (0..four_legs::JOINTS).flat_map(|i| four_legs::ENDS[i % 3]),
    );
    let start = four_legs::standing::<f64>();
    write(
        "start",
        start
            .pose
            .place
            .iter()
            .chain(start.positions.iter())
            .copied(),
    );
}

fn main() -> anyhow::Result<()> {
    let mut arguments = std::env::args().skip(1);
    let trots = arguments.next().is_some_and(|what| what == "trot");
    let friction = arguments.next().map_or(Ok(0.3), |x| x.parse())?;
    let is_alone = arguments.next().is_some_and(|how| how == "alone");
    describe();
    let control = four_legs::control::<f32>(friction);
    let mut walk = four_legs::walk::<f32>();
    let mut sense = four_legs::sense::<f32>();
    let mut last = None;
    for line in stdin().lock().lines() {
        let numbers: Result<Vec<f32>, _> = line?.split_whitespace().map(str::parse).collect();
        let x = numbers.context("a number is not a number")?;
        anyhow::ensure!(
            x.len() == 1 + 7 + 12 + 18 + 4 + 6,
            "48 numbers for each step"
        );
        let vector = |i: usize| Vector3::new(x[i], x[i + 1], x[i + 2]);
        let turn = Quaternion::new(x[4], x[5], x[6], x[7]);
        let mut state = State {
            pose: Pose {
                place: vector(1),
                turn: UnitQuaternion::new_normalize(turn),
            },
            positions: SVector::from_column_slice(&x[8..20]),
            speeds: Whole {
                moving: vector(20),
                turning: vector(23),
                joints: SVector::from_column_slice(&x[26..38]),
            },
        };
        let touching = core::array::from_fn(|f| x[38 + f] > 0.5);
        let time = Elapsed::seconds(x[0] - last.replace(x[0]).unwrap_or(x[0]));
        if is_alone {
            let felt = Felt {
                turning: vector(42),
                acceleration: vector(45),
                joints: Joints {
                    positions: state.positions,
                    speeds: state.speeds.joints,
                },
                standing: touching,
            };
            state = sense.step(&felt, time).context("it feels nonsense")?;
        }
        let aim = if trots {
            let seen = Seen {
                state,
                touching,
                wish: stroll(x[0]),
            };
            walk.step(&seen, time).context("it makes no sense")?
        } else {
            story(x[0], &state)
        };
        let effort = control
            .step(&state, &aim)
            .context("a state that makes no sense")?;
        let pushes = effort.pushes.iter().flat_map(|push| push.iter().copied());
        let answer = effort
            .torques
            .iter()
            .copied()
            .chain(pushes)
            .chain([if effort.is_best { 1.0 } else { 0.0 }])
            .chain(state.pose.place.iter().copied())
            .chain([
                state.pose.turn.w,
                state.pose.turn.i,
                state.pose.turn.j,
                state.pose.turn.k,
            ])
            .chain(state.speeds.moving.iter().copied());
        write("do", answer.map(f64::from));
        stdout().flush()?;
    }
    Ok(())
}
