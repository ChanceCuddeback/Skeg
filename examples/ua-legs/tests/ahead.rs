//! One robot with two legs and one with four go where they should with a look ahead, on the simple floor of springs. They only know what their sensors say.

mod floor;
mod sensors;

use floor::{STEP, World};
use sensors::Sensors;
use skeg::{
    Elapsed,
    nalgebra::{Vector2, Vector3},
};
use skeg_body::{
    Seen, State, Unknown, Wish,
    stride::{Rhythm, Stride, Want},
};
use ua_legs::{four_legs, g1};

const STAYS: Wish<f64> = Wish {
    moving: Vector2::new(0.0, 0.0),
    turning: 0.0,
};

/// A humanoid does that for some time, and somebody pushes it from 3 s to 3.1 s. What comes back is where it is in each step, and whether any foot touches the ground.
fn humanoid(
    seconds: f64,
    push: Vector3<f64>,
    wants: impl Fn(f64) -> Want,
) -> Vec<(State<f64, 29>, bool)> {
    let start = g1::standing::<f64>();
    let mut world = World::new(g1::robot(), g1::feet(0.6), start);
    let mut sensors = Sensors::new(3, g1::sense(), g1::SENSOR.into(), &start);
    let mut strides = Box::new(g1::strides(&g1::robot(), 0.4));
    let (control, limbs) = (g1::strider(&g1::control(0.4)), g1::limbs());
    (0..(seconds / STEP) as u32)
        .map(|k| {
            let time = f64::from(k) * STEP;
            let touching = world.touching();
            let state = sensors.thinks(&world.state, touching);
            let seen = Seen {
                state: state.cast(),
                touching,
                wish: STAYS,
            };
            let go = strides
                .step(
                    &seen,
                    |later| wants(time + later),
                    &Unknown,
                    Elapsed::seconds(STEP),
                )
                .unwrap();
            let (aim, turning) = go.cast();
            let effort = g1::effort_ahead(&control, &limbs, &state, &aim, &turning).unwrap();
            let is_pushed = (3.0..3.1).contains(&time);
            world.step(
                &effort.torques,
                &if is_pushed { push } else { Vector3::zeros() },
            );
            assert!(world.state.pose.place.z > 0.6, "it falls at {time:.2} s");
            (world.state, touching.contains(&true))
        })
        .collect()
}

fn walks(moving: Vector2<f64>, turning: f64) -> Want {
    Want {
        what: 0,
        wish: Wish { moving, turning },
    }
}

/// How far it goes from one time to another.
fn way<const N: usize>(run: &[(State<f64, N>, bool)], from: f64, to: f64) -> Vector3<f64> {
    let at = |time: f64| run[(time / STEP) as usize - 1].0.pose.place;
    at(to) - at(from)
}

#[test]
fn it_goes_where_it_should_and_stops() {
    let run = humanoid(8.0, Vector3::zeros(), |time| {
        let moves = (1.0..5.0).contains(&time);
        walks(Vector2::new(if moves { 0.4 } else { 0.0 }, 0.0), 0.0)
    });
    let (far, rest) = (way(&run, 2.5, 4.5), way(&run, 7.0, 8.0));
    println!("{far} {rest}");
    assert!((far.x - 0.8).abs() < 0.1, "{far}");
    assert!(rest.norm() < 0.02, "{rest}");
}

#[test]
fn it_jogs_and_flies_in_between() {
    let run = humanoid(8.0, Vector3::zeros(), |time| Want {
        what: usize::from((3.0..6.0).contains(&time)),
        ..walks(
            Vector2::new(
                match time {
                    t if t < 1.0 || t > 7.0 => 0.0,
                    t if t < 3.0 || t > 6.0 => 0.5,
                    _ => 1.0,
                },
                0.0,
            ),
            0.0,
        )
    });
    let flies = |from: f64, to: f64| {
        let part = &run[(from / STEP) as usize..(to / STEP) as usize];
        part.iter().filter(|(_, touches)| !touches).count() as f64 / part.len() as f64
    };
    let far = way(&run, 4.0, 6.0);
    println!("{far} {} {}", flies(1.5, 3.0), flies(4.0, 6.0));
    assert!((far.x - 2.0).abs() < 0.4, "{far}");
    assert!(flies(4.0, 6.0) > 0.03);
    assert!(flies(1.5, 3.0) < 0.01);
}

#[test]
fn a_shove_makes_it_step() {
    for push in [
        Vector3::new(250.0, 0.0, 0.0),
        Vector3::new(0.0, 250.0, 0.0),
        Vector3::new(-250.0, 0.0, 0.0),
    ] {
        let run = humanoid(7.0, push, |_| walks(Vector2::zeros(), 0.0));
        let (shoved, rest) = (way(&run, 3.0, 7.0), way(&run, 6.5, 7.0));
        println!("{shoved} {rest}");
        assert!(shoved.norm() > 0.05, "{shoved}");
        assert!(rest.norm() < 0.05, "{rest}");
    }
}

#[test]
fn four_legs_trot_with_the_same_code() {
    // Its plans have 33 inputs, and the matrices for that do not fit on the stack of a test.
    let thread = std::thread::Builder::new().stack_size(1 << 26);
    thread.spawn(trot).unwrap().join().unwrap();
}

fn trot() {
    let (robot, start) = (four_legs::robot(), four_legs::standing::<f64>());
    let trot = Rhythm {
        seconds: 0.5,
        lands: [0.0, 0.5, 0.5, 0.0],
        stays: 0.55,
        lift: 0.05,
    };
    let mut strides = Box::new(Stride::<12, 4, 4, 14, 20, 33, 16, 1>::new(
        robot,
        four_legs::feet(1.0),
        [0, 1, 2, 3],
        [trot],
        &start,
        0.6,
    ));
    let control = four_legs::control::<f64>(0.4).with_center([true; 3]);
    let mut world = World::new(robot, four_legs::feet(0.6), start);
    let mut run = Vec::new();
    for k in 0..(6.0 / STEP) as u32 {
        let time = f64::from(k) * STEP;
        let seen = Seen {
            state: world.state,
            touching: world.touching(),
            wish: STAYS,
        };
        let wants = |later: f64| {
            let moves = (1.0..5.0).contains(&(time + later));
            walks(Vector2::new(if moves { 0.5 } else { 0.0 }, 0.0), 0.0)
        };
        let go = strides
            .step(&seen, wants, &Unknown, Elapsed::seconds(STEP))
            .unwrap();
        let pulls = go.pulls(&robot, &world.state, &[2.0, 2.0, 0.0]);
        let effort = control
            .step_towards::<3, 21, 0, 44>(&world.state, &go.aim, &pulls, &[])
            .unwrap();
        world.step(&effort.torques.cast(), &Vector3::zeros());
        run.push((world.state, true));
    }
    let far = way(&run, 2.5, 4.5);
    println!("{far} {}", world.state.pose.place);
    assert!((far.x - 1.0).abs() < 0.2, "{far}");
    assert!(world.state.pose.place.z > 0.8 * start.pose.place.z);
}
