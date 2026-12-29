//! All robots here with the motors that they really have, which get weaker the faster they turn. Nothing in here knows a particular robot, so another one only needs a line in each test.

mod floor;

use floor::{STEP, World};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Vector2, Vector3},
};
use skeg_body::{Aim, Effort, Floating, Foot, Motor, Seen, State, Walk, Wish};
use ua_legs::{four_legs, g1, go2};

/// What a robot is, and how it stands and walks.
struct Robot<const N: usize, const F: usize> {
    body: Floating<f64, N>,
    feet: [Foot<f64>; F],
    start: State<f64, N>,
    walk: Walk<f32, N, F>,
}

impl<const N: usize, const F: usize> Robot<N, F> {
    /// How fast it goes ahead in the last second if it should go with 0.3 m/s, and somebody pushes it for 0.1 s on the way. `None` if it falls.
    fn goes(
        &self,
        motors: [Motor<f64>; N],
        push: Vector3<f64>,
        effort: impl Fn(&State<f32, N>, &Aim<f32, N, F>) -> Option<Effort<f32, N, F>>,
    ) -> Option<f64> {
        let mut world = World::new(self.body, self.feet, self.start).with_motors(motors);
        let (mut walk, mut before) = (self.walk, 0.0);
        for k in 0..(5.0 / STEP) as u32 {
            let time = f64::from(k) * STEP;
            let seen = Seen {
                state: world.state.cast::<f32>(),
                touching: world.touching(),
                wish: Wish {
                    moving: Vector2::new(if time < 0.3 { 0.0 } else { 0.3 }, 0.0),
                    turning: 0.0,
                },
            };
            let aim = walk.step(&seen, Elapsed::seconds(STEP as f32))?;
            let is_pushed = (2.0..2.1).contains(&time);
            world.step(
                &effort(&seen.state, &aim)?.torques,
                &if is_pushed { push } else { Vector3::zeros() },
            );
            let place = world.state.pose.place;
            if place.z < 0.75 * self.start.pose.place.z {
                return None;
            }
            if time < 4.0 {
                before = place.x;
            }
        }
        Some(world.state.pose.place.x - before)
    }
}

fn made_up() -> Robot<12, 4> {
    Robot {
        body: four_legs::robot(),
        feet: four_legs::feet(1.0),
        start: four_legs::standing(),
        walk: four_legs::walk(),
    }
}

fn dog() -> Robot<12, 4> {
    Robot {
        body: go2::robot(),
        feet: go2::feet(1.0),
        start: go2::standing(),
        walk: go2::walk(),
    }
}

fn humanoid() -> Robot<29, 8> {
    Robot {
        body: g1::robot(),
        feet: g1::feet(1.0),
        start: g1::standing(),
        walk: g1::walk(),
    }
}

#[test]
fn robots_walk_and_take_shoves_with_real_motors() {
    let check = |name: &str, ahead: Option<f64>| {
        let ahead = ahead.unwrap_or_else(|| panic!("{name} fell"));
        println!("{name}: {ahead:.3} m/s");
        assert!((ahead - 0.3).abs() < 0.1, "{name}: {ahead}");
    };
    let limbs = g1::limbs();
    for push in [
        Vector3::zeros(),
        Vector3::y() * 120.0,
        Vector3::x() * -120.0,
    ] {
        let control = four_legs::control(0.3);
        let step = |state: &_, aim: &_| control.step(state, aim);
        check("made up", made_up().goes(four_legs::motors(), push, step));
        let control = go2::control(0.3);
        let step = |state: &_, aim: &_| control.step(state, aim);
        check("Go2", dog().goes(go2::motors(), push, step));
        let control = g1::control(0.4);
        let step = |state: &_, aim: &_| g1::effort(&control, &limbs, state, aim);
        check("G1", humanoid().goes(g1::motors(), push, step));
    }
}

/// Else, the test above would say nothing.
#[test]
fn a_robot_with_motors_that_are_too_weak_falls() {
    let control = go2::control(0.3);
    let step = |state: &_, aim: &_| control.step(state, aim);
    let weak = go2::motors().map(|motor| motor.together(0.2));
    assert_eq!(dog().goes(weak, Vector3::zeros(), step), None);
    // They are strong enough, but too slow.
    let slow = [Motor::new(50.0, 50.0, 1.0, 3.0); 12];
    assert_eq!(dog().goes(slow, Vector3::zeros(), step), None);
}

/// What the controller believes comes from another source than the motors: the description of the robot. So if a joint had the wrong motor, this would show it.
#[test]
fn each_joint_has_the_motor_that_belongs_there() {
    let check = |name: &str, strongest: &[f64], motors: &[Motor<f64>]| {
        assert_eq!(strongest.len(), motors.len());
        for (i, (believed, motor)) in strongest.iter().zip(motors).enumerate() {
            let [pushing, braking, ..] = motor.numbers();
            assert!(
                pushing <= believed * 1.001 && *believed < 1.3 * pushing && braking > pushing,
                "joint {i} of {name} should do {believed} N m: {motor:?}"
            );
        }
    };
    let believed = *go2::control::<f64>(0.3).strongest();
    check("Go2", believed.as_slice(), &go2::motors());
    let believed = *four_legs::control::<f64>(0.3).strongest();
    check(
        "the made-up robot",
        believed.as_slice(),
        &four_legs::motors(),
    );
    let believed = *g1::control::<f64>(0.4).strongest();
    check("G1", believed.as_slice(), &g1::motors());
}
