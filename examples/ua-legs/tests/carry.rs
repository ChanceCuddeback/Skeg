//! A humanoid that carries a box: what it sees, what its hands feel, and how that changes what it does.

use skeg::{
    Controller, Elapsed,
    nalgebra::{Rotation2, SVector, Vector2, Vector3},
};
use skeg_body::{Aim, Felt, Joints, Load, Seen, Step, Strained, Touch, Touched, Whole, Wish};
use ua_legs::{
    carry::{self, Crate, FELT},
    g1,
};

/// About ±1, always the same.
fn shaky(k: usize) -> f32 {
    ((k as f32 * 12.9898).sin() * 43_758.547).fract()
}

/// What a camera would see of a table at a height, and of a box on it if there is one, from above and from the front.
fn sights(high: f32, thing: Option<&Crate>) -> Vec<Vector3<f32>> {
    let mut points = vec![];
    let turn = thing.map_or(0.0, |thing| thing.heading);
    let back = Rotation2::new(-turn);
    for i in 0..60 {
        for j in 0..100 {
            let place = Vector2::new(0.6 + i as f32 * 0.01, j as f32 * 0.01 - 0.5);
            let is_below = thing.is_some_and(|thing| {
                let own = back * (place - thing.place.xy());
                own.x.abs() < thing.size.x / 2.0 && own.y.abs() < thing.size.y / 2.0
            });
            let up = thing
                .filter(|_| is_below)
                .map_or(high, |thing| high + thing.size.z);
            points.push(place.push(up));
        }
    }
    if let Some(thing) = thing {
        for i in 0..=20 {
            for j in 0..=20 {
                let own = Vector2::new(-thing.size.x, (i as f32 / 10.0 - 1.0) * thing.size.y) / 2.0;
                let place = thing.place.xy() + Rotation2::new(turn) * own;
                points.push(place.push(high + thing.size.z * j as f32 / 20.0));
            }
        }
    }
    for (k, point) in points.iter_mut().enumerate() {
        *point += Vector3::from_fn(|i, _| 0.003 * shaky(3 * k + i));
    }
    points
}

#[test]
fn it_finds_a_box_on_a_table() {
    for (high, heading, size) in [
        (0.7, 0.0, [0.2, 0.3, 0.2]),
        (0.65, 0.25, [0.15, 0.35, 0.25]),
        (0.85, -0.2, [0.28, 0.2, 0.14]),
    ] {
        let size = Vector3::from(size);
        let thing = Crate {
            place: Vector3::new(0.85, 0.05, high + size.z / 2.0),
            heading,
            size,
        };
        let seen = Crate::find(&sights(high, Some(&thing)), 0.0).unwrap();
        assert!((seen.place - thing.place).norm() < 0.012, "{seen:?}");
        assert!((seen.heading - heading).abs() < 0.06, "{seen:?}");
        assert!((seen.size - size).amax() < 0.025, "{seen:?}");
    }
    // An empty table is not a box.
    assert_eq!(Crate::find(&sights(0.7, None), 0.0), None);
    assert_eq!(Crate::find(&[], 0.0), None);
}

/// It stands still for some seconds, while something presses both hands, `off` from the middle of its palms, in m. This is what it feels at the end.
fn feels(
    mut touch: Touch<f32, 29, FELT, 30>,
    presses: &[Vector3<f64>; 2],
    off: f64,
) -> Touched<f32, FELT> {
    let robot = g1::robot();
    let state = g1::standing();
    let hands = [0, 1].map(carry::palm);
    let mut others = Whole::zeros();
    for (hand, press) in hands.iter().zip(presses) {
        let at = hand.at.place.cast() + Vector3::x() * off;
        others = others + robot.push(&state, hand.link, &at, press);
    }
    let still = Aim {
        accelerations: Whole::zeros(),
        feet: [Step::Stands(Vector3::z()); 8],
    };
    let mut control = g1::control::<f64>(0.6);
    control.reckon(&others);
    let torques = control.step(&state, &still).unwrap().torques;
    let felt = Felt {
        turning: Vector3::zeros(),
        acceleration: Vector3::new(0.0, 0.0, 9.81),
        joints: Joints {
            positions: state.positions.cast(),
            speeds: SVector::zeros(),
        },
        standing: [false; FELT],
    };
    let strained = Strained {
        felt,
        torques: torques.cast(),
        planned: [true; FELT],
    };
    let mut last = None;
    for _ in 0..2500 {
        last = touch.step(&strained, Elapsed::seconds(0.002));
    }
    last.unwrap()
}

/// The box presses its hands apart, and pulls them down.
const PRESSES: [Vector3<f64>; 2] = [
    Vector3::new(0.0, 40.0, -10.0),
    Vector3::new(0.0, -40.0, -10.0),
];

#[test]
fn its_hands_feel_what_they_hold() {
    let weight = g1::robot().total_mass() * 9.81 + 20.0;
    for off in [0.0, 0.02] {
        let Touched { pushes, .. } = feels(carry::touch(), &PRESSES, off);
        let feet: Vector3<f32> = pushes[..FELT - 2].iter().sum();
        // Real wrists have light motors, so a push beside a palm seems to pull it down, and its feet seem to carry that: 10 % too much. With heavier motors, it was 5 %.
        let most = if off == 0.0 { 0.01 } else { 0.12 };
        assert!(
            (f64::from(feet.z) - weight).abs() < most * weight,
            "{off}: {feet}"
        );
        for (felt, press) in pushes[FELT - 2..].iter().zip(&PRESSES) {
            // A push that is not at the palm feels a bit different, but not much.
            let most = if off == 0.0 { 2.0 } else { 20.0 };
            let missing = (felt.cast::<f64>() - press).norm();
            assert!(missing < most, "{off}: {felt} instead of {press}");
        }
    }
}

/// If something presses against its hands, it needs other torques and pushes of the ground to stay where it is, and those have to be in balance.
#[test]
fn it_reckons_with_what_pushes_it() {
    let (robot, state) = (g1::robot(), g1::standing());
    let mut control = g1::control::<f64>(0.6);
    let still = Aim {
        accelerations: Whole::zeros(),
        feet: [Step::Stands(Vector3::z()); 8],
    };
    let hands = [0, 1].map(carry::palm);
    let others = hands
        .iter()
        .zip(&PRESSES)
        .fold(Whole::zeros(), |sum, (hand, press)| {
            sum + robot.push(&state, hand.link, &hand.at.place.cast(), press)
        });
    let before = control.step(&state, &still).unwrap();
    control.reckon(&others);
    let effort = control.step(&state, &still).unwrap();
    // All forces together speed it up as it says, and that is nearly not at all.
    assert!(effort.accelerations.moving.amax() < 0.2);
    let mut left = robot.forces(&state, &effort.accelerations);
    left.moving -= others.moving;
    left.turning -= others.turning;
    left.joints -= others.joints + effort.torques;
    for (foot, push) in g1::feet::<f64>(0.6).iter().zip(&effort.pushes) {
        let pushed = robot.push(&state, foot.link, &foot.at, push);
        left.moving -= pushed.moving;
        left.turning -= pushed.turning;
        left.joints -= pushed.joints;
    }
    assert!(left.moving.amax() < 1e-6, "{}", left.moving);
    assert!(left.turning.amax() < 1e-6, "{}", left.turning);
    assert!(left.joints.amax() < 1e-6, "{}", left.joints);
    // What makes no sense changes nothing.
    control.reckon(&Whole {
        moving: Vector3::new(f64::NAN, 0.0, 0.0),
        ..others
    });
    assert_eq!(control.step(&state, &still).unwrap(), effort);
    control.reckon(&Whole::zeros());
    assert_eq!(control.step(&state, &still).unwrap(), before);
}

#[test]
fn it_leans_back_if_it_carries_something() {
    let (robot, state) = (g1::robot(), g1::standing());
    let aim = |load: Option<Load<f64>>| {
        let mut walk = g1::walk::<f64>();
        walk.carry(load);
        let seen = Seen {
            state,
            touching: [true; 8],
            wish: Wish {
                moving: Vector2::zeros(),
                turning: 0.0,
            },
        };
        walk.step(&seen, Elapsed::seconds(0.002)).unwrap()
    };
    let load = |ahead: f64, mass: f64| Load {
        mass,
        place: robot.center_of_mass(&state) + Vector3::x() * ahead,
        moving: Vector3::zeros(),
    };
    let ahead = |load| aim(load).accelerations.moving.x;
    let without = ahead(None);
    // At its own center of mass, a load changes nothing.
    assert!((ahead(Some(load(0.0, 3.0))) - without).abs() < 1e-6);
    // In front of it, it does, and the more the heavier it is.
    let [light, heavy] = [1.5, 3.0].map(|mass| ahead(Some(load(0.4, mass))) - without);
    assert!(light < -0.5 && heavy < 1.5 * light, "{light} {heavy}");
    // If it moves ahead, that has to be stopped, too.
    let moves = Load {
        moving: Vector3::x() * 0.5,
        ..load(0.0, 3.0)
    };
    assert!(ahead(Some(moves)) - without < -0.1);
    // What makes no sense counts as nothing.
    for mass in [0.0, -1.0, f64::NAN] {
        assert_eq!(aim(Some(load(0.4, mass))), aim(None));
    }
}
