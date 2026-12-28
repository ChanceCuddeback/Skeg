//! `Walk` never heard of a trot or of a humanoid. So the same code has to work for any gait, on the simple floor of springs.

mod floor;

use floor::{STEP, World};
use skeg::{
    Controller, Elapsed,
    nalgebra::{UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{Floating, Foot, Gait, Seen, State, Walk, WholeBody, Wish};
use ua_legs::{four_legs, g1};

/// How it moves on average, ahead and to the left, and how fast it turns, after some time to start. It must not fall.
fn walks<const N: usize, const F: usize, const U: usize, const K: usize, const C: usize>(
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    start: State<f64, N>,
    control: &WholeBody<f32, N, F, U, K, C>,
    mut walk: Walk<f32, N, F>,
    wish: Wish<f32>,
) -> [f64; 3] {
    let mut world = World::new(robot, feet, start);
    // Whole steps of all groups.
    let count = walk.gait().groups.iter().max().unwrap() + 1;
    let round = f64::from(walk.gait().seconds) * count as f64;
    let (from, rounds) = (3.0, (3.0 / round).ceil());
    let mut before = world.state;
    for k in 0..((from + rounds * round) / STEP) as usize {
        let time = k as f64 * STEP;
        if time <= from {
            before = world.state;
        }
        let seen = Seen {
            state: world.state.cast::<f32>(),
            touching: world.touching(),
            wish: if time < 0.3 {
                Wish {
                    moving: Vector2::zeros(),
                    turning: 0.0,
                }
            } else {
                wish
            },
        };
        let aim = walk.step(&seen, Elapsed::seconds(STEP as f32)).unwrap();
        let effort = control.step(&seen.state, &aim).unwrap();
        world.step(&effort.torques, &Vector3::zeros());
        let pose = &world.state.pose;
        assert!(
            pose.place.z > 0.8 * start.pose.place.z && (pose.turn * Vector3::z()).z > 0.95,
            "it fell after {time} s: {pose:?}"
        );
    }
    let (before, after) = (before.pose, world.state.pose);
    let seconds = rounds * round;
    let turned = (before.turn.inverse() * after.turn).scaled_axis().z;
    // Seen from the middle of the way.
    let half = before.turn * UnitQuaternion::from_scaled_axis(Vector3::z() * turned / 2.0);
    let way = half.inverse() * (after.place - before.place) / seconds;
    [way.x, way.y, turned / seconds]
}

/// `inwards` is how far the hips turn the legs below the body, in rad.
fn on_four_legs(groups: [usize; 4], seconds: f32, inwards: f64, wish: Wish<f32>) -> [f64; 3] {
    let mut standing = four_legs::standing::<f64>();
    for leg in 0..4 {
        standing.positions[3 * leg] = if leg % 2 == 0 { -inwards } else { inwards };
    }
    let lowest = four_legs::feet::<f64>(1.0)
        .map(|foot| four_legs::robot().point(&standing, foot.link, &foot.at).z)
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    standing.pose.place.z -= lowest;
    let gait = Gait {
        groups,
        seconds,
        hurry: seconds,
        ..*four_legs::walk::<f32>().gait()
    };
    let feet = four_legs::feet::<f32>(1.0);
    let walk = Walk::new(four_legs::robot().cast(), feet, gait, &standing.cast());
    walks(
        four_legs::robot(),
        four_legs::feet(1.0),
        standing,
        &four_legs::control(0.4),
        walk,
        wish,
    )
}

const AHEAD: Wish<f32> = Wish {
    moving: Vector2::new(0.3, 0.0),
    turning: 0.0,
};

#[test]
fn a_trot_a_pace_and_a_walk_go_ahead() {
    // Feet: left front, right front, left rear, right rear.
    for (name, groups, seconds, inwards) in [
        ("trot", [0, 1, 1, 0], 0.16, 0.0),
        // Both legs of one side, so it sways like something with two legs. Its feet have to be further inwards for that, or it would need too much friction.
        ("pace", [0, 1, 0, 1], 0.16, 0.2),
        // One leg at a time.
        ("walk", [1, 3, 0, 2], 0.16, 0.0),
    ] {
        let [ahead, left, turning] = on_four_legs(groups, seconds, inwards, AHEAD);
        println!("{name}: {ahead:.3} m/s ahead, {left:.3} to the left, {turning:.3} rad/s");
        assert!((ahead - 0.3).abs() < 0.05 && left.abs() < 0.05 && turning.abs() < 0.05);
    }
}

#[test]
fn a_humanoid_goes_where_it_should() {
    for (ahead, left, turning) in [(0.4, 0.0, 0.0), (0.0, 0.15, 0.0), (0.3, 0.0, 0.4)] {
        let wish = Wish {
            moving: Vector2::new(ahead, left),
            turning,
        };
        let goes = walks(
            g1::robot(),
            g1::feet(1.0),
            g1::standing(),
            &g1::control(0.4),
            g1::walk(),
            wish,
        );
        println!("{goes:.3?} instead of {:?}", [ahead, left, turning]);
        let off = [ahead, left, turning].map(f64::from);
        assert!(goes.iter().zip(off).all(|(x, y)| (x - y).abs() < 0.05));
    }
}
