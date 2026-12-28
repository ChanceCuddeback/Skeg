//! A UR5e on a satellite. Whenever the arm moves, the satellite moves too.
//!
//! The satellite is a cube of 0.8 m with 100 kg, and floats freely. Nothing pushes it, and it has no thrusters or wheels. In all runs, a controller
//! says 500 times per second in `f32` how the joints should speed up, and [`Floating::torques`] says what the motors have to do for that.
//!
//! * Left: the hand should get to a place in the room within 4 s. An arm that thinks that it is bolted to the ground misses it, because the satellite
//!   gives way. If each step counts how the satellite will answer, the hand gets there. (The generalized Jacobian of Umetani and Yoshida, 1989.)
//! * Right: the shoulder and the elbow go round in a loop, five times. After each round, the arm is exactly as it was, but the satellite has turned a
//!   bit more. Cats that fall do the same to land on their feet. All the time, robot and satellite together do not turn at all: their momentum
//!   stays 0. (That the angular momentum stays 0 is a nonholonomic constraint.)
//!
//! Run: `cargo run --release -p ua-arm --bin in_space`

use core::f64::consts::TAU;

use skeg::nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use skeg_body::{Base, Floating, Pose, State, Whole};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_ur::ur5e;

type Six = SVector<f64, 6>;
type Satellite = Floating<f64, 6>;

const STEP: f64 = 0.002;
/// How fast joints close in on where they should be, in 1/s.
const PULL: f64 = 20.0;
/// The last link, whose origin is the hand.
const HAND: Option<usize> = Some(5);

fn satellite() -> anyhow::Result<Satellite> {
    let base = Base {
        mass: 100.0,
        center: Vector3::zeros(),
        inertia: Matrix3::from_diagonal_element(100.0 * 0.8 * 0.8 / 6.0),
    };
    let mut links = ur5e::links();
    // The arm stands on top of it.
    links[0].place += Vector3::new(0.0, 0.0, 0.4);
    Ok(Floating::new(base, links)?.with_gravity(Vector3::zeros()))
}

/// From 0 to 1 in so many seconds, and how fast. It starts and ends at rest.
fn smooth(time: f64, seconds: f64) -> [f64; 2] {
    let part = (time / seconds).clamp(0.0, 1.0);
    [
        part.powi(3) * (10.0 - 15.0 * part + 6.0 * part * part),
        30.0 * (part * (1.0 - part)).powi(2) / seconds,
    ]
}

fn hand(robot: &Satellite, state: &State<f64, 6>) -> Vector3<f64> {
    robot.point(state, HAND, &Vector3::zeros())
}

/// Runs for some seconds. `wanted` says how the joints should speed up. Gives the state at each step.
fn run(
    robot: &Satellite,
    start: State<f64, 6>,
    seconds: f64,
    mut wanted: impl FnMut(f64, &State<f64, 6>) -> Six,
) -> Vec<State<f64, 6>> {
    let on_chip = robot.cast::<f32>();
    let mut state = start;
    let steps = (seconds / STEP).round() as u32;
    let mut states = vec![state];
    for k in 0..steps {
        let joints = wanted(f64::from(k) * STEP, &state);
        // Nothing pushes the satellite.
        let (torques, _) = on_chip.torques(&state.cast(), &joints.cast(), &[Vector3::zeros(); 2]);
        let forces = Whole {
            joints: torques.cast(),
            ..Whole::zeros()
        };
        for _ in 0..4 {
            state = robot.step(&state, &forces, STEP / 4.0);
        }
        states.push(state);
    }
    states
}

/// How fast the hand moves for each joint that turns, if the satellite gives way or if it is held.
fn hand_per_joint(robot: &Satellite, state: &State<f64, 6>, gives_way: bool) -> SMatrix<f64, 3, 6> {
    let (base, joints) = robot.jacobian(state, HAND, &Vector3::zeros());
    let all = if gives_way {
        // The momentum stays 0, so this is how the base moves for each joint.
        let mass = robot.mass(state);
        let answer = mass.base.cholesky().expect("a base has a mass");
        joints - base * answer.solve(&mass.coupling)
    } else {
        joints
    };
    all.fixed_rows::<3>(0).into_owned()
}

/// Joint speeds for a speed of the hand. Of all that fit, the slowest.
fn slowest(per_joint: &SMatrix<f64, 3, 6>, speed: &Vector3<f64>) -> Six {
    let square = per_joint * per_joint.transpose();
    let inverse = square.try_inverse().expect("the arm is not stretched out");
    per_joint.tr_mul(&(inverse * speed))
}

fn main() -> anyhow::Result<()> {
    let robot = satellite()?;
    let start = State {
        pose: Pose::origin(),
        positions: Six::from([0.0, -1.2, 1.6, -2.0, -1.6, 0.0]),
        speeds: Whole::zeros(),
    };
    let from = hand(&robot, &start);
    let goal = from + Vector3::new(0.15, 0.6, -0.1);

    let mut distances = LinePlot::new()
        .title("The hand reaches for something")
        .x_label("time / s")
        .y_label("distance left / m")
        .y_range(0.0, 0.8);
    for (i, (name, knows)) in [
        ("thinks that it is bolted down", false),
        ("knows that it floats", true),
    ]
    .into_iter()
    .enumerate()
    {
        let states = run(&robot, start, 5.0, |time, state| {
            let [part, speed] = smooth(time, 4.0);
            // One that thinks that it is bolted down never looks where the satellite is.
            let seen = State {
                pose: if knows { state.pose } else { start.pose },
                ..*state
            };
            let off = from + (goal - from) * part - hand(&robot, &seen);
            let speed = (goal - from) * speed + off * PULL / 4.0;
            let speeds = slowest(&hand_per_joint(&robot, &seen, knows), &speed);
            (speeds - state.speeds.joints) * PULL
        });
        let left: Vec<f64> = states
            .iter()
            .map(|state| (goal - hand(&robot, state)).norm())
            .collect();
        println!(
            "The arm that {name} misses by {:.2} mm.",
            1000.0 * left[left.len() - 1]
        );
        let times: Vec<f64> = (0..left.len()).map(|k| k as f64 * STEP).collect();
        distances = distances.series(Series::line(&times, &left).color(PALETTE[i]).label(name));
    }

    let (rounds, seconds) = (5.0, 4.0);
    let states = run(&robot, start, rounds * seconds, |time, state| {
        let loops = |time: f64| {
            // Only the first and the last round start and end at rest.
            let angle = TAU * rounds * smooth(time, rounds * seconds)[0];
            let mut positions = start.positions;
            positions[0] += 0.8 * angle.sin();
            positions[2] += 0.8 * (1.0 - angle.cos());
            positions
        };
        let small = 1e-3;
        let (before, now, after) = (loops(time - small), loops(time), loops(time + small));
        (after - now * 2.0 + before) / (small * small)
            + ((after - before) / (2.0 * small) - state.speeds.joints) * (2.0 * PULL)
            + (now - state.positions) * PULL.powi(2)
    });
    let times: Vec<f64> = (0..states.len()).map(|k| k as f64 * STEP).collect();
    let mut turns = LinePlot::new()
        .title("The arm goes round five times")
        .x_label("time / s")
        .y_label("how far the satellite has turned / degrees")
        .y_range(-40.0, 15.0);
    for (i, name) in ["about x", "about y", "about z (up)"]
        .into_iter()
        .enumerate()
    {
        let angles: Vec<f64> = states
            .iter()
            .map(|state| state.pose.turn.scaled_axis()[i].to_degrees())
            .collect();
        turns = turns.series(Series::line(&times, &angles).color(PALETTE[i]).label(name));
    }
    let end = &states[states.len() - 1];
    let most = states
        .iter()
        .map(|state| {
            let [moving, turning] = robot.momentum(state);
            moving.norm().max(turning.norm())
        })
        .fold(0.0, f64::max);
    println!(
        "After {rounds} rounds, the arm is back to {:.1e} rad, and the satellite has turned by {:.1} degrees.",
        (end.positions - start.positions).amax(),
        end.pose.turn.angle().to_degrees()
    );
    println!("Together, their momentum was at most {most:.1e} kg m/s and kg m²/s.");

    let path = skeg_lab_examples::output_path("ua-arm", "in_space.png");
    Figure::new(1, 2)
        .panel_size(640, 560)
        .panel(distances)
        .panel(turns)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
