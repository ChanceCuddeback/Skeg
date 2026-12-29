//! Robots that feel the ground with their feet, on the simple floor of springs. They get to know nothing about it.

mod floor;

use floor::{FIRM, Ground, STEP, World};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Vector2, Vector3},
};
use skeg_body::{
    Aim, Effort, Feel, Floating, Foot, Footing, Seen, State, Step, Terrain, Trodden, Walk, Wish,
};
use ua_legs::{four_legs, g1};

/// What they believe at first.
const FRICTION: f64 = 0.4;

/// What it felt, and how far it was off.
#[derive(Clone, Copy, Debug)]
struct Felt {
    /// The least friction that it believed in, and what it believed at the end.
    least: f64,
    footing: Footing<f32>,
    /// How steep the ground seemed below it, on average after it walked for a while, and how much that changed, in degrees.
    slope: f64,
    shakes: f64,
}

/// It walks ahead for 5 s, and somebody pushes it. `None` if it falls.
fn walks<const N: usize, const F: usize>(
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    start: State<f64, N>,
    ground: Ground,
    push: Vector3<f64>,
    (mut walk, mut feel): (Walk<f32, N, F>, Feel<f32, N, F>),
    act: impl Fn(&State<f32, N>, &Aim<f32, N, F>, f32) -> Option<Effort<f32, N, F>>,
) -> Option<Felt> {
    let mut world = World::on(ground, robot, feet, start);
    let time = Elapsed::seconds(STEP as f32);
    let (mut planned, mut effort) = ([true; F], None);
    let (mut least, mut slopes) = (f64::INFINITY, vec![]);
    for k in 0..(5.0 / STEP) as usize {
        let now = k as f64 * STEP;
        let (state, touching) = (world.state.cast::<f32>(), world.touching());
        let footing = feel
            .step(
                &Trodden {
                    state,
                    touching,
                    planned,
                    effort,
                    pushes: world.pushes().map(Vector3::cast),
                    corrected: Vector3::zeros(),
                },
                time,
            )
            .unwrap();
        least = least.min(f64::from(footing.friction));
        let below = state.pose.place.xy();
        if now > 3.0 {
            let up = feel.spot(&below).unwrap().up;
            slopes.push(f64::from(-up.x / up.z).atan().to_degrees());
        }
        let seen = Seen {
            state,
            touching,
            wish: Wish {
                moving: Vector2::new(if now < 0.3 { 0.0 } else { 0.3 }, 0.0),
                turning: 0.0,
            },
        };
        let aim = walk.step_on(&seen, &feel, time).unwrap();
        planned = aim.feet.map(|step| matches!(step, Step::Stands(_)));
        let done = act(&state, &aim, footing.friction).unwrap();
        effort = Some(done);
        let is_pushed = now > 2.5 && now < 2.6;
        world.step(&done.torques, &(push * f64::from(u8::from(is_pushed))));
        let pose = &world.state.pose;
        let is_up = pose.place.z - ground.height(pose.place.x) > 0.75 * start.pose.place.z
            && (pose.turn * Vector3::z()).z > 0.8;
        if !is_up {
            println!("it fell after {now} s on {ground:?}");
            return None;
        }
    }
    let slope = slopes.iter().sum::<f64>() / slopes.len() as f64;
    let shakes = slopes.iter().map(|x| (x - slope).powi(2)).sum::<f64>() / slopes.len() as f64;
    let felt = Felt {
        least,
        footing: feel.footing(),
        slope,
        shakes: shakes.sqrt(),
    };
    println!("{ground:?}: {felt:.3?}");
    Some(felt)
}

fn humanoid(ground: Ground, push: Vector3<f64>) -> Option<Felt> {
    let (control, limbs) = (g1::control::<f32>(FRICTION), g1::limbs());
    walks(
        g1::robot(),
        g1::feet(1.0),
        g1::standing(),
        ground,
        push,
        (g1::walk(), g1::feel(FRICTION)),
        |state, aim, friction| {
            let mut control = control;
            control.believe(&[friction; 8]);
            g1::effort(&control, &limbs, state, aim)
        },
    )
}

fn on_four_legs(ground: Ground, push: Vector3<f64>) -> Option<Felt> {
    let control = four_legs::control::<f32>(FRICTION);
    // The feet of this one have no size on the simple floor.
    let feel = four_legs::feel(FRICTION).with_round_feet(0.0);
    walks(
        four_legs::robot(),
        four_legs::feet(1.0),
        four_legs::standing(),
        ground,
        push,
        (four_legs::walk(), feel),
        |state, aim, friction| {
            let mut control = control;
            control.believe(&[friction; 4]);
            control.step(state, aim)
        },
    )
}

/// On a usual floor, it finds nothing special, also if somebody pushes it.
#[test]
fn a_usual_floor_is_no_ice() {
    for push in [0.0, 150.0] {
        let push = Vector3::new(0.6, 0.8, 0.0) * push;
        for felt in [
            humanoid(FIRM, push).unwrap(),
            on_four_legs(FIRM, push * 0.5).unwrap(),
        ] {
            assert!(felt.least > 0.2 && felt.footing.friction > 0.3, "{felt:?}");
            assert!(felt.slope.abs() < 1.0 && felt.shakes < 1.5);
        }
    }
}

#[test]
fn they_feel_ice() {
    for friction in [0.15, 0.2] {
        let ground = Ground { friction, ..FIRM };
        for felt in [
            humanoid(ground, Vector3::zeros()).unwrap(),
            on_four_legs(ground, Vector3::zeros()).unwrap(),
        ] {
            let believes = f64::from(felt.footing.friction);
            assert!(
                believes > 0.5 * friction && believes < 1.4 * friction,
                "{felt:?}"
            );
        }
    }
}

/// Steeper than what `Walk` manages if it expects a floor.
#[test]
fn they_feel_slopes() {
    for slope in [8.0, -8.0] {
        let ground = Ground { slope, ..FIRM };
        for (felt, off) in [
            // Its corners sink into these springs by up to 1 cm, so its feet are not flat.
            (humanoid(ground, Vector3::zeros()).unwrap(), 3.0),
            (on_four_legs(ground, Vector3::zeros()).unwrap(), 0.5),
        ] {
            assert!((felt.slope - slope).abs() < off, "{felt:?}");
            assert!(felt.footing.friction > 0.3);
        }
    }
}

/// It takes springs like that for snow, too, so this only says that it is not blind. The snow is a bit different each time, and the humanoid stumbles there in about 1 of 12 cases. In which ones depends on rounding,
/// so on another computer, these are others.
#[test]
fn they_feel_snow() {
    let snow = |k: u32| Ground {
        friction: 0.35 + 0.01 * f64::from(k),
        sink: 0.008 + 0.004 * (f64::from(k) * 0.618).fract(),
        ..FIRM
    };
    let mut felt: Vec<_> = (0..10)
        .filter_map(|k| humanoid(snow(k), Vector3::zeros()))
        .collect();
    assert!(felt.len() > 5, "{} of 10", felt.len());
    felt.push(on_four_legs(snow(5), Vector3::zeros()).unwrap());
    for felt in felt {
        let sink = felt.footing.sink;
        assert!(sink > 0.004 && sink < 0.04, "{felt:?}");
        assert!(felt.slope.abs() < 2.0);
    }
}
