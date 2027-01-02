//! Plans of the whole body, postures, and what came of them in `MuJoCo`. (`py/mujoco_legs.py`)

use skeg::{
    manifold::Space,
    nalgebra::{Quaternion, SVector, UnitQuaternion, Vector3},
};
use skeg_body::{Foot, Limbs, Pose, State, Whole};
use ua_legs::{
    four_legs, g1, go2,
    jump::{Jump, Planned, STEP, find},
};

fn numbers(name: &str, size: usize) -> Vec<Vec<f64>> {
    let text = include_str!("reference/whole.txt");
    let start = format!("{name} = ");
    let line = text.lines().find_map(|line| line.strip_prefix(&start));
    let numbers: Vec<f64> = line
        .unwrap()
        .split(' ')
        .map(|x| x.parse().unwrap())
        .collect();
    numbers.chunks_exact(size).map(<[f64]>::to_vec).collect()
}

/// What the robot does in its plan is possible: nothing pushes it in the air, nothing pulls it down, no foot slides, and no joint leaves its range.
fn plan_is_possible<const N: usize, const F: usize, const R: usize>(
    jump: &Jump<N, F, R>,
    plan: &Planned<f64, N>,
) {
    let robot = &jump.robot;
    let (mass, gravity) = (robot.total_mass(), robot.tree().gravity());
    let feet = |state: &State<f64, N>| {
        jump.feet
            .map(|foot| robot.point(state, foot.link, &foot.at))
    };
    assert_eq!(plan.states.len(), plan.torques.len() + 1);
    for (k, pair) in plan.states.windows(2).enumerate() {
        let [before, after] = [&pair[0], &pair[1]];
        let change = robot.momentum(after)[0] - robot.momentum(before)[0];
        let push = change / (STEP * mass) - gravity;
        if jump.flies(k) {
            assert!(push.norm() < 0.02 * 9.81, "{k}: {push}");
            assert!(feet(after).iter().all(|foot| foot.z > -0.01), "{k}");
        } else {
            // In the last step before it leaves, limbs move so fast that the simulation is a bit off.
            assert!(push.z > -0.05 * 9.81, "{k}: {push}");
            assert!(push.xy().norm() < 0.45 * push.z + 0.5, "{k}: {push}");
            let slides = feet(before).into_iter().zip(feet(after));
            assert!(
                slides.map(|(a, b)| (a - b).norm()).fold(0.0, f64::max) < 0.012,
                "{k}"
            );
        }
        let [low, high] = &jump.ends;
        let q = &after.positions;
        assert!((0..N).all(|i| low[i] - 0.01 < q[i] && q[i] < high[i] + 0.01));
        let torques = plan.torques[k].component_div(&jump.strongest);
        assert!(torques.amax() < 1.0 + 1e-6);
        for (i, motor) in jump.motors.iter().flatten().enumerate() {
            let (asked, speed) = (plan.torques[k][i], before.speeds.joints[i]);
            let off = (motor.does(asked, speed) - asked).abs();
            assert!(off < 1e-3, "{k}: motor {i} at {speed} rad/s misses {off}");
        }
    }
    let end = plan.states.last().unwrap();
    let off = (end.pose.place - jump.goal.pose.place).amax();
    assert!(off < 0.02, "{off}");
}

#[test]
fn both_plans_are_possible() {
    let text = include_str!("reference/jump.txt");
    let plan = Planned::read(text, "legs").unwrap();
    plan_is_possible(&four_legs::jump(0.3, 0.4), &plan);
    let plan = Planned::read(text, "humanoid").unwrap();
    plan_is_possible(&g1::jump(0.3, 0.4), &plan);
    // Writing it down again changes nothing.
    let again = Planned::<f64, 29>::read(&plan.write("x"), "x").unwrap();
    let step: SVector<f64, 70> = plan.states[30].step_to(&again.states[30]);
    assert!(step.amax() < 1e-8);
}

/// All jumps of the Go2 are possible, too. Those that know its motors never ask them for more than they have, and the others do from some height on.
#[test]
fn plans_of_the_go2_are_possible() {
    let text = include_str!("reference/go2_jump.txt");
    let names: Vec<&str> = text
        .lines()
        .filter_map(|line| line.split_once(".air = ").map(|(name, _)| name))
        .collect();
    let knowing = names.iter().filter(|name| name.ends_with("knows"));
    assert_eq!((names.len(), knowing.count()), (11, 3));
    for name in names {
        let parts = name.strip_prefix("go2.").unwrap().rsplit_once('.');
        let (flight, who) = parts.unwrap();
        let plan = Planned::read(text, name).unwrap();
        let jump = go2::jump(0.3, flight.parse().unwrap(), 0.4, who == "knows");
        plan_is_possible(&jump, &plan);
        let motors = go2::motors();
        let steps = plan.states.iter().zip(&plan.torques);
        let missing = steps.map(|(state, asked)| {
            let speeds = &state.speeds.joints;
            let gives = SVector::<f64, 12>::from_fn(|i, _| motors[i].does(asked[i], speeds[i]));
            (gives - asked).amax()
        });
        let missing = missing.fold(0.0, f64::max);
        println!("{name} asks for up to {missing:.1} N m too much");
        // Most jumps need no more than there is.
        let is_hard = who == "naive" && flight > "0.36";
        assert_eq!(missing > 0.5, is_hard, "{name}: {missing}");
    }
}

/// The planner finds a small hop by itself. (The long ones take minutes.)
#[test]
fn a_hop_can_be_planned() {
    let plans = std::thread::Builder::new().stack_size(1 << 30).spawn(|| {
        let mut jump = four_legs::jump(0.1, 0.4);
        // A shorter plan, so that a test has time for it.
        (jump.air, jump.flight) = ([8, 13], 0.1);
        let control = four_legs::control::<f64>(0.4).with_center([true; 3]);
        let found =
            find::<_, _, _, 36, 44, 24>(&jump, |state, aim| control.step(state, aim), |_, _| {});
        plan_is_possible(&jump, &Planned::new(&*found.unwrap()));
    });
    plans.unwrap().join().unwrap();
}

/// How far a robot got in `MuJoCo`, for how long it was in the air in s, and how it stands after that.
fn flew(name: &str, joints: usize, feet: usize) -> (f64, f64, Vec<f64>) {
    let (seen, places) = (
        numbers(&format!("{name}.seen"), 7 + joints),
        numbers(&format!("{name}.feet"), 3 * feet),
    );
    let ahead = |row: &[f64]| row.iter().step_by(3).sum::<f64>() / feet as f64;
    let pushes = numbers(&format!("{name}.pushes"), 3 * feet);
    let up = |row: &Vec<f64>| row.iter().skip(2).step_by(3).sum::<f64>();
    let air = pushes.iter().filter(|row| up(row) < 1.0).count() as f64 * 0.02;
    let far = ahead(places.last().unwrap()) - ahead(&places[0]);
    (far, air, seen.last().unwrap().clone())
}

#[test]
fn both_robots_jump_in_mujoco() {
    let (far, air, end) = flew("leap", 12, 4);
    assert!(far > 0.25 && air > 0.18, "{far} {air}");
    assert!((end[2] - 0.32).abs() < 0.02);
    let (far, air, end) = flew("jump", 29, 8);
    assert!(far > 0.25 && air > 0.18, "{far} {air}");
    // It stands again. Since it has a battery that its plan does not know, and joints that stick, it leans over by 8° and not by 2°.
    assert!((end[2] - 0.758).abs() < 0.01 && end[3] > 0.997);
}

/// Its hand draws a circle in the room, although somebody shoves it and it has to take steps.
#[test]
fn a_hand_draws_a_circle() {
    let robot = g1::robot();
    let time = numbers("reach.time", 1).concat();
    let mut worst = [0.0_f64; 2];
    for (time, x) in time.iter().zip(numbers("reach.seen", 36)) {
        let state = State {
            pose: Pose {
                place: Vector3::from_column_slice(&x[..3]),
                turn: UnitQuaternion::new_normalize(Quaternion::new(x[3], x[4], x[5], x[6])),
            },
            positions: SVector::from_column_slice(&x[7..]),
            speeds: Whole::zeros(),
        };
        let off = g1::hand::<f64>(1).pose(&robot, &state).place - g1::circle(*time).pose.place;
        // For a second after each shove, it has better things to do.
        let is_shoved = [5.0, 8.0]
            .iter()
            .any(|at| (0.0..1.0).contains(&(time - at)));
        let worst = &mut worst[usize::from(is_shoved)];
        *worst = worst.max(off.norm());
    }
    println!(
        "off by {:.1} mm, and by {:.1} mm after shoves",
        1e3 * worst[0],
        1e3 * worst[1]
    );
    // It does not see the room, and what it believes about its own place drifts by about 2 cm. And its joints stick like those of a real one: with 0.3 N m in each, this was 23 mm, and now it is 35.
    assert!(worst[0] < 0.04 && worst[1] < 0.03, "{worst:?}");
}

/// It gets to places that need all of its body, also down to the ground, and it stands safely there.
#[test]
fn a_humanoid_reaches_for_something() {
    let robot = g1::robot();
    let stands = g1::standing::<f64>();
    let limbs: Limbs<f64, _, _> = g1::limbs();
    let corners = |state: &State<f64, 29>| {
        g1::feet::<f64>(1.0).map(|foot: Foot<f64>| robot.point(state, foot.link, &foot.at))
    };
    for goal in g1::PLACES {
        let found = g1::reaching(1, goal.into(), &stands).unwrap();
        assert!(found.is_settled, "{goal:?}");
        let hand = g1::hand::<f64>(1).pose(&robot, &found.state).place;
        let off = (hand - Vector3::from(goal)).norm();
        assert!(off < 0.002, "{goal:?}: {off}");
        for (foot, place) in corners(&found.state).iter().zip(corners(&stands)) {
            assert!((foot - place).norm() < 1e-3, "{goal:?}");
        }
        let gap = limbs.urgent::<29, 1>(&robot, &found.state)[0].unwrap().gap;
        assert!(gap > 0.005 - 1e-4, "{goal:?}: {gap}");
        let center = robot.center_of_mass(&found.state);
        // 2 cm inside of its soles.
        assert!((-0.045 + 0.0199..=0.135).contains(&center.x) && center.y.abs() < 0.13);
        assert!(found.broken < 1e-4);
        let q = found.state.positions;
        assert!((0..29).all(|i| {
            let [low, high] = g1::PARTS[i].ends;
            low - 1e-9 <= q[i] && q[i] <= high + 1e-9
        }));
    }
}
