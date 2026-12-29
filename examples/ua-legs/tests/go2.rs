//! The Go2 of Unitree stands, trots and takes shoves, with the same controllers as the made-up robot in `trot.rs`: on a simple floor of springs, and in `MuJoCo`, which does not run here.
//!
//! Its motors get weaker the faster they turn, as those of the real one. The controller does not know that.

mod floor;
mod sensors;

use floor::{STEP, World};
use sensors::Sensors;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Quaternion, Rotation2, SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{Seen, State, Wish};
use ua_legs::go2::{control, ends, feet, motors, robot, sense, sensor, standing, walk};

const NOWHERE: Wish<f32> = Wish {
    moving: Vector2::new(0.0, 0.0),
    turning: 0.0,
};

/// Nobody pushes it.
const NOBODY: (f64, Vector3<f64>) = (0.0, Vector3::new(0.0, 0.0, 0.0));

/// The state after each step, and in how many of them a foot was in the air. It must not fall. `shove` is when, and a force on its body that lasts for 0.1 s.
///
/// If it is `alone`, it only has its own sensors, whose errors depend on that number.
fn run(
    seconds: f64,
    wish: Wish<f32>,
    shove: (f64, Vector3<f64>),
    alone: Option<u64>,
) -> (Vec<State<f64, 12>>, usize) {
    let start = standing::<f64>();
    let mut world = World::new(robot(), feet(1.0), start).with_motors(motors());
    let (control, mut walk) = (control::<f32>(0.3), walk::<f32>());
    let mut sensors = alone.map(|seed| Sensors::new(seed, sense(), sensor().place, &start));
    let (mut states, mut in_air) = (Vec::new(), 0);
    for k in 0..(seconds / STEP) as u32 {
        let time = f64::from(k) * STEP;
        let touching = world.touching();
        // Somebody sets it down at first.
        in_air += usize::from(k > 50 && touching.contains(&false));
        let state = sensors.as_mut().map_or_else(
            || world.state.cast(),
            |sensors| sensors.thinks(&world.state, touching),
        );
        let seen = Seen {
            state,
            touching,
            wish: if time < 0.3 { NOWHERE } else { wish },
        };
        let aim = walk.step(&seen, Elapsed::seconds(STEP as f32)).unwrap();
        let effort = control.step(&state, &aim).unwrap();
        let is_shoved = time >= shove.0 && time < shove.0 + 0.1;
        let push = if is_shoved { shove.1 } else { Vector3::zeros() };
        world.step(&effort.torques, &push);
        let pose = world.state.pose;
        assert!(
            pose.place.z > 0.8 * start.pose.place.z && (pose.turn * Vector3::z()).z > 0.9,
            "it fell after {time} s: {pose:?}"
        );
        states.push(world.state);
    }
    (states, in_air)
}

/// How fast it goes, ahead and to the left, and how fast it turns, over the last four whole steps of both pairs of legs.
fn pace(states: &[State<f64, 12>]) -> (Vector2<f64>, f64) {
    const COUNT: usize = 640;
    let (from, to) = (
        &states[states.len() - 1 - COUNT].pose,
        &states[states.len() - 1].pose,
    );
    let seconds = COUNT as f64 * STEP;
    let turned = (from.turn.inverse() * to.turn).scaled_axis().z;
    // Seen from the middle of the way.
    let way = from.turn.inverse() * (to.place - from.place) / seconds;
    (Rotation2::new(-turned / 2.0) * way.xy(), turned / seconds)
}

#[test]
fn it_stands_as_it_should() {
    let (robot, state) = (robot(), standing::<f64>());
    assert!((robot.total_mass() - 16.087).abs() < 1e-3);
    // As high as two legs of 21.3 cm that are bent by 0.8 rad.
    let height = 2.0 * 0.213 * 0.8_f64.cos();
    assert!((state.pose.place.z - height).abs() < 1e-6);
    let places = feet::<f64>(1.0).map(|foot| robot.point(&state, foot.link, &foot.at));
    for (place, (x, y)) in places.iter().zip([(1, 1), (1, -1), (-1, 1), (-1, -1)]) {
        // Below its hips: 19.34 cm ahead or behind, and 14.2 cm to the side.
        let right = Vector3::new(0.1934 * f64::from(x), 0.142 * f64::from(y), 0.0);
        assert!((place - right).amax() < 1e-6, "{place}");
    }
    let center = robot.center_of_mass(&state);
    assert!(center.x.abs() < 0.03 && center.y.abs() < 0.01, "{center}");
    for (at, [low, high]) in state.positions.iter().zip(ends()) {
        assert!(low + 0.5 < *at && *at < high - 0.5);
    }
}

#[test]
fn it_only_steps_if_it_has_to() {
    let small = (0.5, Vector3::new(0.0, 25.0, 0.0));
    let (states, in_air) = run(1.5, NOWHERE, small, None);
    assert_eq!(in_air, 0);
    let last = states.last().unwrap();
    assert!((last.pose.place - standing::<f64>().pose.place).amax() < 0.02);

    let large = (0.5, Vector3::new(0.0, 150.0, 0.0));
    let (states, in_air) = run(3.0, NOWHERE, large, None);
    assert!(in_air > 50);
    // It went along, and stands again as before.
    let last = states.last().unwrap();
    assert!(last.pose.place.y > 0.1 && last.speeds.moving.norm() < 0.02);
    let positions = last.positions - standing::<f64>().positions;
    assert!(positions.amax() < 0.3, "{positions}");
}

#[test]
fn it_goes_where_it_should() {
    for (ahead, left, turning) in [(0.5, 0.0, 0.0), (0.0, 0.3, 0.0), (0.4, -0.1, 0.5)] {
        let wish = Wish {
            moving: Vector2::new(ahead, left),
            turning,
        };
        let (states, _) = run(5.0, wish, NOBODY, None);
        let (moving, turned) = pace(&states);
        println!("{moving} m/s, {turned:.3} rad/s");
        assert!((moving - wish.moving.cast()).norm() < 0.05, "{moving}");
        assert!((turned - f64::from(turning)).abs() < 0.03, "{turned}");
    }
}

const AHEAD: Wish<f32> = Wish {
    moving: Vector2::new(0.5, 0.0),
    turning: 0.0,
};

#[test]
fn shoves_do_not_stop_it() {
    for (at, x, y) in [(1.5, -150.0, 0.0), (1.55, 0.0, 150.0), (1.6, 110.0, -110.0)] {
        let (states, _) = run(4.5, AHEAD, (at, Vector3::new(x, y, 0.0)), None);
        let (moving, _) = pace(&states);
        assert!((moving.x - 0.5).abs() < 0.1, "{moving} after {x} {y}");
    }
}

/// Nobody tells it where it is and how it moves.
#[test]
fn it_walks_with_its_own_sensors() {
    for (seed, x, y) in [(1, -120.0, 0.0), (2, 0.0, 120.0), (3, 90.0, -90.0)] {
        let shove = (1.5, Vector3::new(x, y, 0.0));
        let (states, _) = run(4.5, AHEAD, shove, Some(seed));
        let (moving, _) = pace(&states);
        assert!((moving.x - 0.5).abs() < 0.1, "{moving} after {x} {y}");
    }
}

/// What `py/mujoco_legs.py` wrote down, with so many numbers in each row.
fn recorded<const K: usize>(name: &str) -> Vec<SVector<f64, K>> {
    let text = include_str!("reference/go2.txt");
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    let numbers: Vec<f64> = line.split(' ').map(|x| x.parse().unwrap()).collect();
    numbers
        .chunks_exact(K)
        .map(SVector::from_column_slice)
        .collect()
}

/// It stands for 3 s, and then it goes ahead, to the left and round a curve. In `MuJoCo`, it has friction in its joints that it does not know about.
#[test]
fn it_strolls_in_mujoco() {
    let times = recorded::<1>("strolls.time");
    let (poses, torques) = (
        recorded::<7>("strolls.pose"),
        recorded::<12>("strolls.torques"),
    );
    assert!(times.last().unwrap()[0] > 13.4);
    let at = |time: f64| times.iter().position(|t| t[0] >= time).unwrap();
    let speed = |from, to| {
        let (from, to) = (at(from), at(to));
        let way = poses[to].fixed_rows::<2>(0) - poses[from].fixed_rows::<2>(0);
        way / (times[to][0] - times[from][0])
    };
    assert!(speed(1.0, 2.9).norm() < 1e-3);
    let ahead = speed(4.08, 5.68);
    assert!((ahead - Vector2::new(0.5, 0.0)).norm() < 0.05, "{ahead}");
    // It cannot see the room, so by then it does not know exactly where ahead was.
    let left = speed(6.72, 7.68);
    assert!((left - Vector2::new(0.0, 0.3)).norm() < 0.08, "{left}");

    // Its motors can do nearly all that the controller asks for.
    let (mut weak, mut count) = (0, 0);
    for (turning, torques) in recorded::<12>("strolls.turning").iter().zip(&torques) {
        for (i, motor) in motors().iter().enumerate() {
            weak += usize::from((motor.does(torques[i], turning[i]) - torques[i]).abs() > 1e-3);
            count += 1;
        }
    }
    println!("a motor was too weak in {weak} of {count} cases");
    assert!(weak * 100 < count, "{weak} of {count}");
}

/// `Motor` and the simulation in Python are written twice, so they have to say the same.
#[test]
fn motors_in_mujoco_are_the_same() {
    let (speeds, asked, gives) = (
        recorded::<12>("alone.turning"),
        recorded::<12>("alone.torques"),
        recorded::<12>("alone.gives"),
    );
    let (mut off, mut weak) = (0.0_f64, 0);
    for ((speeds, asked), gives) in speeds.iter().zip(&asked).zip(&gives) {
        for (i, motor) in motors().iter().enumerate() {
            off = off.max((motor.does(asked[i], speeds[i]) - gives[i]).abs());
            weak += usize::from((asked[i] - gives[i]).abs() > 1e-3);
        }
    }
    println!("off by {off:.1e} N m, and a motor was too weak {weak} times");
    // The numbers in the file have 7 digits.
    assert!(off < 1e-4, "{off}");
    assert!(weak > 0, "nothing was hard for it");
}

/// It only has its own sensors, with noise and a delay, and 2 kg on its back that nobody told it about. There are plates on the ground, and it takes four shoves of 150 N.
#[test]
fn it_survives_a_lot_in_mujoco() {
    let (times, poses) = (recorded::<1>("alone.time"), recorded::<7>("alone.pose"));
    assert!(times.last().unwrap()[0] > 13.4);
    for (time, pose) in times.iter().zip(&poses) {
        let turn = Quaternion::new(pose[3], pose[4], pose[5], pose[6]);
        let up = UnitQuaternion::new_normalize(turn) * Vector3::z();
        assert!(pose[2] > 0.25 && up.z > 0.95, "after {} s", time[0]);
    }
    let (moving, thinks) = (
        recorded::<3>("alone.moving"),
        recorded::<10>("alone.thinks"),
    );
    let off = moving
        .iter()
        .zip(&thinks)
        .map(|(is, thinks)| (is - thinks.fixed_rows::<3>(7)).norm_squared())
        .sum::<f64>();
    let off = (off / moving.len() as f64).sqrt();
    println!("it is wrong about its speed by {off:.3} m/s");
    assert!(off < 0.05, "{off}");
    let last = poses.last().unwrap();
    assert!(last[0] > 1.0 && last[1] > 1.0, "{last}");
}

/// The same jump twice, with real motors. If the controller knows them, it never asks for more than they have, and gets higher.
#[test]
fn it_jumps_higher_if_it_knows_its_motors() {
    let [naive, knows] = ["naive", "knows"].map(|name| {
        let poses = recorded::<7>(&format!("{name}.pose"));
        let (asked, gives) = (
            recorded::<12>(&format!("{name}.torques")),
            recorded::<12>(&format!("{name}.gives")),
        );
        let off = asked.iter().zip(&gives).map(|(a, b)| (a - b).amax());
        let highest = poses.iter().map(|pose| pose[2]).fold(0.0, f64::max);
        let end = poses.last().unwrap()[2];
        // It stands again, both times 2.5 cm lower than before, because its feet land a bit further apart.
        assert!((end - poses[0][2]).abs() < 0.03, "{name}: {end}");
        (highest - poses[0][2], off.fold(0.0, f64::max))
    });
    println!("it rises by {:.3} m, or by {:.3} m", naive.0, knows.0);
    println!("and misses up to {:.1} or {:.1e} N m", naive.1, knows.1);
    assert!(knows.0 > 1.08 * naive.0);
    // It does not know exactly how fast its joints turn.
    assert!(naive.1 > 5.0 && knows.1 < 1.0);
}
