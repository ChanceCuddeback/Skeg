//! The motors of a real G1, from recordings by NVIDIA, and what we say about them in `g1.rs`. (`py/g1_motors_real.py`, `docs/real/G1.md`)

use std::process::{Command, Stdio};

use skeg::nalgebra::{SVector, Vector3};
use skeg_body::{Floating, State, Whole};
use ua_legs::g1::{self, JOINTS, PARTS};

fn numbers(name: &str) -> Vec<f64> {
    let line = include_str!("reference/g1_motors.txt")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    line.split(' ').map(|x| x.parse().unwrap()).collect()
}

/// Between two numbers of a recording, in s.
const EVERY: f64 = 0.02;
const STEP: f64 = 0.001;

/// What `robot` needs in this joint to hold its own weight, and how much inertia the joint has. Its pelvis stands still and is upright.
fn load(robot: &Floating<f64, JOINTS>, state: &State<f64, JOINTS>, joint: usize) -> [f64; 2] {
    let rest = Whole::zeros();
    let mut speeds_up = Whole::zeros();
    speeds_up.joints[joint] = 1.0;
    let holds = robot.forces(state, &rest).joints[joint];
    [holds, robot.forces(state, &speeds_up).joints[joint] - holds]
}

/// How far a joint of the right leg is from where the real one was, in mrad, if it gets the same commands. (Root mean square.) All other joints stay where they are.
fn off(robot: &Floating<f64, JOINTS>, joint: usize, sticky: f64) -> f64 {
    // Which gains the real robot used: they are in the SDK of Unitree, and the recordings say the same.
    const GAINS: [[f64; 2]; 6] = [
        [60.0, 1.0],
        [60.0, 1.0],
        [60.0, 1.0],
        [100.0, 2.0],
        [40.0, 1.0],
        [40.0, 1.0],
    ];
    let name = PARTS[6 + joint].name.trim_start_matches("right ");
    let name = name.replace(' ', "_");
    let of = |what: &str| numbers(&format!("{name}.{what}"));
    let (others, asked, real) = (of("others"), of("asked"), of("real"));
    let mut state = State {
        positions: SVector::zeros(),
        ..g1::standing::<f64>()
    };
    for (i, place) in others.iter().enumerate() {
        state.positions[6 + i] = *place;
    }
    let ([stiff, damps], at) = (GAINS[joint], 6 + joint);
    let (mut place, mut speed, mut sum) = (real[0], 0.0_f64, 0.0);
    let each = (EVERY / STEP) as usize;
    for (k, real) in real.iter().enumerate() {
        sum += (place - real).powi(2);
        state.positions[at] = place;
        let [holds, inertia] = load(robot, &state, at);
        let next = asked[(k + 1).min(asked.len() - 1)];
        for i in 0..each {
            let goal = asked[k] + (next - asked[k]) * i as f64 / each as f64;
            let torque = stiff * (goal - place) - damps * speed - holds;
            // Friction stops it if it can, and otherwise only slows it down.
            let free = speed + torque / inertia * STEP;
            let most = sticky / inertia * STEP;
            speed = free - free.clamp(-most, most);
            place += speed * STEP;
        }
    }
    1e3 * (sum / real.len() as f64).sqrt()
}

/// Nobody fitted these recordings. The friction that we measured in others explains them much better than what our simulation had before: 0.3 N m and 0.01 kg m² for all joints.
#[test]
fn joints_move_like_those_of_a_real_robot() {
    let (robot, sticky) = (g1::robot(), g1::sticky());
    for joint in 0..6 {
        let now = off(&robot, joint, sticky[6 + joint]);
        let before = off(&robot, joint, 0.3);
        let twice = off(&robot, joint, 2.0 * sticky[6 + joint]);
        println!(
            "{}: off by {now:.1} mrad, by {before:.1} before, and by {twice:.1} with twice as much",
            PARTS[6 + joint].name
        );
        // The pelvis of the real robot moves with its hips, but not here. So the hips that swing its whole leg say less.
        if joint > 1 {
            assert!(now < 8.0, "{now}");
        }
        // It rolls its ankles with 0.31 N m, so nothing changed there.
        if (2..5).contains(&joint) {
            assert!(now < 0.75 * before && now < 0.75 * twice);
        }
    }
}

/// Both legs and both arms have the same motors.
#[test]
fn left_is_like_right() {
    let (sticky, rotors) = (g1::sticky(), g1::rotors());
    for (i, part) in PARTS.iter().enumerate() {
        let Some(name) = part.name.strip_prefix("left ") else {
            continue;
        };
        let right = format!("right {name}");
        let other = PARTS.iter().position(|part| part.name == right).unwrap();
        assert!((sticky[i] - sticky[other]).abs() < 1e-12, "{name}");
        assert!((rotors[i] - rotors[other]).abs() < 1e-12, "{name}");
    }
    let of = |name: &str| PARTS.iter().position(|part| part.name == name).unwrap();
    // A knee has more gears than a hip that swings, and an ankle two small motors.
    assert!((rotors[of("left knee")] - 0.025_101_925).abs() < 1e-12);
    assert!((rotors[of("left hip pitch")] - 0.010_177_52).abs() < 1e-12);
    assert!((rotors[of("left ankle roll")] - 0.007_219_45).abs() < 1e-12);
    for [pitch, roll] in g1::SHARED {
        let (pitch, roll) = (PARTS[pitch].name, PARTS[roll].name);
        assert_eq!(pitch.replace("pitch", "roll"), roll);
    }
}

/// The battery is in the chest: above the waist, and neither ahead nor to the side.
#[test]
fn its_battery_is_in_its_chest() {
    let (with, without) = (g1::robot(), g1::without_battery(&PARTS));
    let more = with.total_mass() - without.total_mass();
    assert!((more - 2.496).abs() < 1e-9 && (with.total_mass() - 35.837).abs() < 1e-3);
    // Leaning over does not change where it is in the chest.
    let mut state = g1::standing::<f64>();
    let chest = |state: &State<f64, JOINTS>| {
        let moment = with.center_of_mass(state) * with.total_mass()
            - without.center_of_mass(state) * without.total_mass();
        moment / more - with.point(state, Some(14), &Vector3::zeros())
    };
    let at = chest(&state);
    println!("the battery is at {at} from the waist");
    assert!((at - Vector3::new(0.0, 0.0, 0.17)).norm() < 1e-6, "{at}");
    state.positions[14] = 0.5;
    let at = chest(&state);
    assert!(at.x > 0.05 && at.z < 0.16, "{at}");
}

/// A controller that does not know about the battery still has to carry it. So the simulation always hears about the whole robot, and about its friction.
#[test]
fn the_simulation_knows_the_whole_robot() {
    for how in ["", "ahead+unweighed"] {
        let program = Command::new(env!("CARGO_BIN_EXE_in_mujoco"))
            .args(["walk", "0.4", how])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let text = String::from_utf8(program.stdout).unwrap();
        let row = |name: &str| -> Vec<f64> {
            let line = text.lines().find_map(|line| line.strip_prefix(name));
            let words = line.unwrap().split_whitespace();
            words.map(|x| x.parse().unwrap()).collect()
        };
        let (links, base, more) = (row("links "), row("base "), row("more "));
        let mass: f64 = base[0] + links.iter().skip(14).step_by(25).sum::<f64>();
        assert!((mass - g1::robot().total_mass()).abs() < 1e-9, "{how}");
        let known = &more[2 + 3 + 4 * JOINTS..];
        assert_eq!(known[..JOINTS], g1::sticky());
        assert_eq!(known[JOINTS..], [4.0, 5.0, 10.0, 11.0, 14.0, 13.0]);
    }
}
