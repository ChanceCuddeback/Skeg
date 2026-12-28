//! What a robot feels with its motors, compared to what the floor really does.

mod floor;

use floor::{STEP, World};
use skeg::{
    Controller, Elapsed,
    nalgebra::{SVector, Vector2, Vector3},
};
use skeg_body::{
    Felt, Floating, Foot, Joints, Pose, Seen, State, Step, Strained, Touch, Touched, Walk,
    WholeBody, Wish,
};
use ua_legs::{four_legs, g1};

/// Without noise. How far the force on all points of a link is off on average, in N, and how often it is wrong about which feet stand.
fn compare<
    const N: usize,
    const F: usize,
    const U: usize,
    const K: usize,
    const C: usize,
    const T: usize,
>(
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    start: State<f64, N>,
    control: &WholeBody<f32, N, F, U, K, C>,
    (mut walk, mut touch): (Walk<f32, N, F>, Touch<f32, N, F, T>),
    sensor: &Pose<f64>,
) -> [f64; 2] {
    let mut world = World::new(robot, feet, start);
    let mut last = world.state;
    let (mut torques, mut planned) = (SVector::<f32, N>::zeros(), [true; F]);
    let (mut off, mut wrong, mut count) = (0.0, 0.0, 0.0);
    for k in 0..(4.0 / STEP) as usize {
        let state = world.state;
        let speed = |state: &State<f64, N>| {
            state.speeds.moving + state.pose.turn * state.speeds.turning.cross(&sensor.place)
        };
        // Both sensors tell the mean over the last step.
        let change = (speed(&state) - speed(&last)) / STEP + Vector3::z() * 9.81;
        let felt = Felt {
            turning: ((state.speeds.turning + last.speeds.turning) / 2.0).cast(),
            acceleration: (state.pose.turn.inverse() * change).cast(),
            joints: Joints {
                positions: state.positions.cast(),
                speeds: state.speeds.joints.cast(),
            },
            standing: [false; F],
        };
        last = state;
        let strained = Strained {
            felt,
            torques,
            planned,
        };
        let step = Elapsed::seconds(STEP as f32);
        let Touched { pushes, standing } = touch.step(&strained, step).unwrap();
        let really = world.pushes();
        if k > 500 {
            for (f, foot) in feet.iter().enumerate() {
                let together = || (0..F).filter(|g| feet[*g].link == foot.link);
                let feels = together()
                    .map(|g| pushes[g].cast::<f64>())
                    .sum::<Vector3<f64>>();
                let is = together().map(|g| really[g]).sum::<Vector3<f64>>();
                off += (state.pose.turn * feels - is).norm();
                wrong += f64::from(u8::from(standing[f] != (is.z > 1.0)));
                count += 1.0;
            }
        }
        let seen = Seen {
            state: state.cast::<f32>(),
            touching: standing,
            wish: Wish {
                moving: Vector2::new(if k > 500 { 0.3 } else { 0.0 }, 0.0),
                turning: 0.0,
            },
        };
        let aim = walk.step(&seen, step).unwrap();
        planned = aim.feet.map(|step| matches!(step, Step::Stands(_)));
        torques = control.step(&seen.state, &aim).unwrap().torques;
        world.step(&torques, &Vector3::zeros());
    }
    assert!(world.state.pose.place.z > 0.8 * start.pose.place.z);
    [off / count, wrong / count]
}

#[test]
fn it_feels_what_the_floor_does() {
    let sensor = Pose {
        place: Vector3::new(0.02, 0.0, 0.03),
        ..Pose::origin()
    };
    let [off, wrong] = compare(
        four_legs::robot(),
        four_legs::feet(1.0),
        four_legs::standing(),
        &four_legs::control(0.4),
        (four_legs::walk(), four_legs::touch()),
        &sensor,
    );
    println!(
        "four legs: off by {off:.1} N of 118, wrong in {:.1} %",
        100.0 * wrong
    );
    assert!(off < 5.0 && wrong < 0.05);

    let sensor = Pose {
        place: g1::SENSOR.into(),
        ..Pose::origin()
    };
    let [off, wrong] = compare(
        g1::robot(),
        g1::feet(1.0),
        g1::standing(),
        &g1::control(0.4),
        (g1::walk(), g1::touch()),
        &sensor,
    );
    println!(
        "humanoid: off by {off:.1} N of 327, wrong in {:.1} %",
        100.0 * wrong
    );
    assert!(off < 25.0 && wrong < 0.05);
}

#[test]
fn nonsense_changes_nothing() {
    let mut touch = four_legs::touch::<f64>();
    let fine = Strained {
        felt: Felt {
            turning: Vector3::zeros(),
            acceleration: Vector3::z() * 9.81,
            joints: Joints {
                positions: four_legs::standing().positions,
                speeds: SVector::zeros(),
            },
            standing: [false; 4],
        },
        torques: SVector::zeros(),
        planned: [true; 4],
    };
    let step = Elapsed::seconds(STEP);
    touch.step(&fine, step).unwrap();
    let before = touch.state();
    for nonsense in [f64::NAN, f64::INFINITY] {
        for part in 0..5 {
            let mut wrong = fine;
            match part {
                0 => wrong.felt.turning.x = nonsense,
                1 => wrong.felt.acceleration.y = nonsense,
                2 => wrong.felt.joints.positions[4] = nonsense,
                3 => wrong.felt.joints.speeds[7] = nonsense,
                _ => wrong.torques[3] = nonsense,
            }
            assert_eq!(touch.step(&wrong, step), None);
        }
    }
    assert_eq!(touch.step(&fine, Elapsed::seconds(-1.0)), None);
    assert_eq!(touch.state(), before);
    // What it remembers is all that matters.
    let next = touch.step(&fine, step);
    touch.restore(before);
    assert_eq!(touch.step(&fine, step), next);
}

/// If it falls freely, it feels nothing. If it stands on the ground without moving, it feels its weight, whichever way it is turned.
#[test]
fn it_feels_its_weight() {
    let robot = four_legs::robot();
    let state = four_legs::standing::<f64>();
    let feet = four_legs::feet::<f64>(1.0);
    // Each foot carries the same, which its motors have to hold.
    let weight = robot.total_mass() * 9.81;
    let share = Vector3::z() * weight / 4.0;
    let mut torques = robot.forces(&state, &skeg_body::Whole::zeros()).joints;
    for foot in &feet {
        torques -= robot.push(&state, foot.link, &foot.at, &share).joints;
    }
    let felt = |acceleration: f64| Felt {
        turning: Vector3::zeros(),
        acceleration: Vector3::z() * acceleration,
        joints: Joints {
            positions: state.positions,
            speeds: SVector::zeros(),
        },
        standing: [false; 4],
    };
    let mut touch = four_legs::touch::<f64>();
    let stands = Strained {
        felt: felt(9.81),
        torques,
        planned: [false; 4],
    };
    let Touched { pushes, standing } = touch.step(&stands, Elapsed::seconds(0.0)).unwrap();
    // Its center is a bit in front of its middle, so not all of that fits.
    let all = pushes.iter().sum::<Vector3<f64>>();
    assert!(
        (all - Vector3::z() * weight).norm() < 0.02 * weight,
        "{all}"
    );
    assert_eq!(standing, [true; 4]);
    let mut touch = four_legs::touch::<f64>();
    let falls = Strained {
        felt: felt(0.0),
        torques: SVector::zeros(),
        planned: [true; 4],
    };
    let Touched { pushes, standing } = touch.step(&falls, Elapsed::seconds(0.0)).unwrap();
    assert!(pushes.iter().all(|push| push.norm() < 1e-9));
    assert_eq!(standing, [false; 4]);
}
