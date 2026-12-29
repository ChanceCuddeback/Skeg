//! What feet say about the ground, where the truth is known exactly.

mod common;

use core::array::from_fn;

use common::{Answers, vector};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Matrix3, Rotation3, SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{
    Base, Effort, Feel, Floating, Foot, Footing, Guess, Joint, Link, Pose, Spot, State, Terrain,
    Trodden, Whole,
};

const STEP: f64 = 0.002;
/// Of the base. The legs weigh almost nothing.
const MASS: f64 = 30.0;
const WEIGHT: f64 = MASS * 9.81;
const GUESS: Guess<f64> = Guess {
    friction: 0.4,
    slip: 0.1,
    noise: 0.003,
    steep: 0.1,
    bends: 0.1,
};

/// Its feet are points of its base or of `N` links that turn about its origin, so they can be anywhere.
fn feel<const N: usize, const F: usize>(
    links: [Option<usize>; F],
    points: [Vector3<f64>; F],
    guess: Guess<f64>,
) -> Feel<f64, N, F> {
    let base = Base {
        mass: MASS,
        center: Vector3::zeros(),
        inertia: Matrix3::identity(),
    };
    let leg = Link {
        parent: None,
        joint: Joint::Hinge,
        place: Vector3::zeros(),
        turn: Rotation3::from_euler_angles(0.0, 1.0, 0.0),
        mass: 1e-6,
        center: Vector3::zeros(),
        inertia: Matrix3::identity() * 1e-6,
        rotor: 0.0,
    };
    let feet = from_fn(|f| Foot {
        link: links[f],
        // In the axes of the link.
        at: links[f].map_or(points[f], |_| leg.turn.inverse() * points[f]),
        friction: 1.0,
        strongest: 1000.0,
    });
    Feel::new(Floating::new(base, [leg; N]).unwrap(), feet, guess)
}

/// All feet stand, and nothing moves. They carry the same.
fn standing<const N: usize, const F: usize>() -> Trodden<f64, N, F> {
    Trodden {
        state: State {
            pose: Pose::origin(),
            positions: SVector::zeros(),
            speeds: Whole::zeros(),
        },
        touching: [true; F],
        planned: [true; F],
        effort: None,
        pushes: [Vector3::z() * WEIGHT / F as f64; F],
        corrected: Vector3::zeros(),
    }
}

/// What the robot wanted, if the base should not speed up.
fn wants<const N: usize, const F: usize>(pushes: [Vector3<f64>; F]) -> Effort<f64, N, F> {
    Effort {
        torques: SVector::zeros(),
        pushes,
        accelerations: Whole::zeros(),
        is_best: true,
        rounds: 0,
    }
}

fn tilt(spot: &Spot<f64>) -> [f64; 2] {
    [-spot.up.x / spot.up.z, -spot.up.y / spot.up.z]
}

#[test]
fn it_finds_the_same_plane_as_numpy() {
    const CASES: usize = 40;
    let answers = Answers::read(include_str!("reference/feel.txt"));
    let mut known = 0;
    for case in 0..CASES {
        let get = |name: &str| answers.case(&format!("plane.{name}"), case, CASES);
        let points = get("points");
        let points: [Vector3<f64>; 9] = from_fn(|i| vector(&points[3 * i..3 * i + 3]));
        let links = [
            None,
            None,
            None,
            None,
            Some(0),
            Some(0),
            Some(0),
            Some(1),
            Some(2),
        ];
        let &[noise, steep, bends] = get("guess") else {
            panic!("3 numbers")
        };
        let guess = Guess {
            noise,
            steep,
            bends,
            ..GUESS
        };
        let mut feel = feel::<3, 9>(links, points, guess);
        for _ in 0..100 {
            feel.step(&standing(), Elapsed::seconds(0.1)).unwrap();
        }
        let place: Vector2<f64> = vector(get("place"));
        let &[height, along, across, unsure] = get("ground") else {
            panic!("4 numbers")
        };
        let spot = feel.spot(&place);
        assert_eq!(spot.is_some(), unsure < 0.05, "off by {unsure} m");
        if let Some(spot) = spot {
            known += 1;
            assert!((spot.height - height).abs() < 1e-9 && (spot.up.norm() - 1.0).abs() < 1e-12);
            let [x, y] = tilt(&spot);
            assert!(
                (x - along).abs() < 1e-8 && (y - across).abs() < 1e-8,
                "{x} {y}"
            );
        }
    }
    println!("{known} of {CASES} places are close enough");
    assert!(known > 10 && known < CASES);
}

const FLAT: [[f64; 2]; 4] = [[-0.08, 0.03], [-0.08, -0.03], [0.08, 0.03], [0.08, -0.03]];

/// One foot is flat on the floor, and the other one on a ramp that begins between them.
#[test]
fn it_knows_a_ramp_that_begins_between_its_feet() {
    for slope in [-0.17, 0.17] {
        let ground = |x: f64| slope * f64::max(x - 0.2, 0.0);
        let points = from_fn(|f| {
            let [x, y] = FLAT[f % 4];
            let (x, y) = if f < 4 {
                (x, y - 0.1)
            } else {
                (x + 0.4, y + 0.1)
            };
            Vector3::new(x, y, ground(x) - 0.7)
        });
        let links = from_fn(|f| (f >= 4).then_some(0));
        let mut feel = feel::<1, 8>(links, points, GUESS);
        for _ in 0..200 {
            feel.step(&standing(), Elapsed::seconds(STEP)).unwrap();
        }
        // It mixes them a bit, because ground usually bends less. Below each foot, and one step ahead of and behind them.
        for (x, steep) in [(0.0, 0.0), (0.4, slope), (0.7, slope), (-0.3, 0.0)] {
            let spot = feel.spot(&Vector2::new(x, 0.0)).unwrap();
            let [along, across] = tilt(&spot);
            println!("{x}: {along:.3}, {across:.3}, {:.3}", spot.height);
            assert!((along - steep).abs() < 0.05 && across.abs() < 0.03);
            assert!((spot.height + 0.7 - ground(x)).abs() < 0.015);
        }
        assert_eq!(feel.spot(&Vector2::new(3.0, 0.0)), None);
    }
}

/// Two tips of legs only show a line. After it steps with the other two, it knows the plane, because it remembers where the first ones stood.
#[test]
fn tips_of_legs_remember_the_ground() {
    let points = [[0.2, 0.1], [0.2, -0.1], [-0.2, 0.1], [-0.2, -0.1]]
        .map(|[x, y]| Vector3::new(x, y, 0.1 * x - 0.08 * y - 0.3));
    let links = [None, Some(0), Some(1), Some(2)];
    let mut feel = feel::<3, 4>(links, points, GUESS);
    let place = Vector2::zeros();
    let mut found = [[0.0; 2]; 2];
    for (found, steps) in found.iter_mut().zip([[0, 3], [1, 2]]) {
        for _ in 0..150 {
            let mut now = standing();
            now.planned = from_fn(|f| steps.contains(&f));
            feel.step(&now, Elapsed::seconds(STEP)).unwrap();
        }
        *found = tilt(&feel.spot(&place).unwrap());
    }
    println!("{found:.3?}");
    // On the line between two of them, the ground goes up by 0.024 in 0.45 m. It takes the least slope that explains it.
    let least = Vector2::new(0.4, 0.2) * 0.024 / 0.2;
    assert!((Vector2::from(found[0]) - least).norm() < 0.02);
    assert!((Vector2::from(found[1]) - Vector2::new(0.1, -0.08)).norm() < 0.025);
}

/// A block of 30 kg on the ground that somebody wants to push sideways with a part `wanted` of its weight, where friction can only hold `friction`. Returns what it believes after each step.
fn block(wanted: f64, friction: f64, seconds: f64, is_told: bool) -> Vec<f64> {
    let way = Vector3::new(0.6, -0.8, 0.0);
    let mut feel = feel::<0, 1>([None], [Vector3::zeros()], GUESS);
    let mut speed = Vector3::<f64>::zeros();
    let push = |part: f64| [(Vector3::z() + way * part) * WEIGHT];
    (0..(seconds / STEP) as usize)
        .map(|_| {
            // What pushes against it is as much as it wants, so it should stay where it is.
            let gets = wanted.min(friction);
            let change = way * (gets - wanted) * 9.81 * STEP;
            speed += change;
            let mut now = standing();
            now.effort = Some(wants(push(wanted)));
            now.pushes = push(gets);
            if is_told {
                now.state.speeds.moving = speed;
            } else {
                // Somebody thinks that it stands, and corrects its speed all the time.
                now.corrected = -change;
            }
            feel.step(&now, Elapsed::seconds(STEP)).unwrap().friction
        })
        .collect()
}

#[test]
fn it_feels_how_slippery_it_is() {
    for is_told in [true, false] {
        for friction in [0.01, 0.05, 0.1] {
            let felt = block(0.35, friction, 1.0, is_told);
            let notices = felt.iter().position(|x| *x < GUESS.friction).unwrap() as f64 * STEP;
            println!("{friction}: {:.4} after {notices:.3} s", felt[499]);
            assert!((felt[499] - friction).abs() < 1e-3);
            // A foot has 0.05 s to come to rest. After that, it only has to be faster by 0.1 m/s. It is lazy, so that takes a while for the last one.
            assert!((0.05..0.25).contains(&notices));
        }
        // It holds, or it wants a bit more than it gets, as motors with friction do.
        for friction in [0.31, 0.27] {
            let felt = block(0.3, friction, 1.0, is_told);
            assert!(felt.iter().all(|x| *x == GUESS.friction));
        }
    }
}

/// Something pushes against it that it does not know, but it does not slide. Or it slides, but not because friction is missing.
#[test]
fn only_a_foot_that_slides_shows_ice() {
    let push = |part: f64| [Vector3::new(part, 0.0, 1.0) * WEIGHT];
    // It gets less and stays, it gets what it wants and moves, and it gets less and moves, but only while it comes down.
    for (gets, change, until) in [(0.1, 0.0, 500), (0.3, 4.0, 500), (0.1, 10.0, 18)] {
        let mut feel = feel::<0, 1>([None], [Vector3::zeros()], GUESS);
        for k in 0..500 {
            let mut now = standing();
            now.effort = Some(wants(push(0.3)));
            now.pushes = push(if k < until { gets } else { 0.3 });
            now.state.speeds.moving.x = if k < until {
                -change * STEP * f64::from(k)
            } else {
                0.0
            };
            let Footing { friction, .. } = feel.step(&now, Elapsed::seconds(STEP)).unwrap();
            assert!(friction == GUESS.friction, "{change}");
        }
    }
    // The same on a foot that carries almost nothing, and on one that is in the air.
    for (load, planned) in [(0.05, true), (1.0, false)] {
        let mut feel = feel::<0, 1>([None], [Vector3::zeros()], GUESS);
        for k in 0..500 {
            let mut now = standing();
            now.planned = [planned];
            now.effort = Some(wants(push(0.3).map(|push| push * load)));
            now.pushes = push(0.1).map(|push| push * load);
            now.state.speeds.moving.x = -2.0 * f64::from(k) * STEP;
            let Footing { friction, .. } = feel.step(&now, Elapsed::seconds(STEP)).unwrap();
            assert!(friction == GUESS.friction, "{load}");
        }
    }
}

/// After ice, it believes at once in what holds, and then slowly in more.
#[test]
fn it_dares_more_if_its_feet_hold() {
    let mut feel = feel::<0, 1>([None], [Vector3::zeros()], GUESS);
    let push = |part: f64| [Vector3::new(part, 0.0, 1.0) * WEIGHT];
    let mut hold = |part: f64, gets: f64, speed: f64, seconds: f64| {
        let mut friction = 0.0;
        for k in 1..=(seconds / STEP) as usize {
            let mut now = standing();
            now.effort = Some(wants(push(part)));
            now.pushes = push(gets);
            now.state.speeds.moving.x = -speed * k as f64 * STEP;
            friction = feel.step(&now, Elapsed::seconds(STEP)).unwrap().friction;
        }
        friction
    };
    let ice = hold(0.3, 0.1, 5.0, 0.5);
    assert!((ice - 0.1).abs() < 1e-3);
    // Less than it knows says nothing new.
    assert!((hold(0.05, 0.05, 0.0, 1.0) - ice).abs() < 1e-3);
    // This proves more.
    let proven = hold(0.2, 0.2, 0.0, 0.5);
    assert!((proven - 0.2).abs() < 0.005, "{proven}");
    // It wants all that it believes in, and gets it: 10 % more after each second, until it uses less than 0.9 of that.
    let more = hold(0.2, 0.2, 0.0, 0.5);
    assert!((more / proven - 1.05).abs() < 0.01, "{more}");
    let most = hold(0.2, 0.2, 0.0, 10.0);
    assert!((most - 0.2 / 0.9).abs() < 0.002, "{most}");
    // Never in more than it was told.
    assert!((hold(0.6, 0.6, 0.0, 3.0) - GUESS.friction).abs() < 1e-12);
}

/// Once it knows, the robot pushes less. That says nothing new about the ice.
#[test]
fn it_notices_a_slide_once() {
    let mut feel = feel::<0, 1>([None], [Vector3::zeros()], GUESS);
    let push = |part: f64| [Vector3::new(part, 0.0, 1.0) * WEIGHT];
    let (mut speed, mut friction) = (0.0, GUESS.friction);
    for _ in 0..200 {
        let knows = friction < GUESS.friction;
        let (wanted, gets) = if knows { (0.02, 0.02) } else { (0.35, 0.1) };
        speed -= if knows { 0.0 } else { 4.0 * STEP };
        let mut now = standing();
        now.effort = Some(wants(push(wanted)));
        now.pushes = push(gets);
        now.state.speeds.moving.x = speed;
        friction = feel.step(&now, Elapsed::seconds(STEP)).unwrap().friction;
    }
    assert!((friction - 0.1).abs() < 0.01, "{friction}");
}

/// What it knew about the last place helps at once with the next one.
#[test]
fn a_foot_brings_along_what_it_knows() {
    let points = FLAT.map(|[x, y]| Vector3::new(x, y, 0.15 * x));
    let mut feel = feel::<0, 4>([None; 4], points, GUESS);
    let mut now = standing();
    for k in 0..152 {
        now.planned = [k != 150; 4];
        let there = if k > 150 { 0.3 } else { 0.0 };
        now.state.pose.place = Vector3::new(there, 0.0, 0.15 * there);
        feel.step(&now, Elapsed::seconds(STEP)).unwrap();
    }
    let [along, _] = tilt(&feel.spot(&Vector2::new(0.3, 0.0)).unwrap());
    assert!((along - 0.15).abs() < 0.02, "{along}");
}

/// A ball rolls, so its middle moves although it holds.
#[test]
fn a_ball_that_rolls_does_not_slide() {
    for (radius, slides) in [(0.05, false), (0.0, true)] {
        let mut feel = feel::<0, 1>([None], [Vector3::zeros()], GUESS);
        if radius > 0.0 {
            feel = feel.with_round_feet(radius);
        }
        let mut friction = 1.0;
        for k in 0..200 {
            let mut now = standing();
            let turning = -100.0 * f64::from(k) * STEP;
            now.state.pose.turn = UnitQuaternion::from_euler_angles(0.0, 0.0, 2.0);
            now.state.speeds.turning = now.state.pose.turn.inverse() * Vector3::y() * turning;
            now.state.speeds.moving.x = 0.05 * turning;
            now.effort = Some(wants([Vector3::new(0.3, 0.0, 1.0) * WEIGHT]));
            now.pushes = [Vector3::new(0.1, 0.0, 1.0) * WEIGHT];
            friction = feel.step(&now, Elapsed::seconds(STEP)).unwrap().friction;
        }
        assert_eq!(friction < GUESS.friction, slides);
    }
}

/// A foot with four corners comes down some times. In snow, all of them go down. On a ramp, it turns about its heel until it is flat.
#[test]
fn it_feels_how_far_it_sinks_in() {
    let points = FLAT.map(|[x, y]| Vector3::new(x, y, 0.0));
    let deep = |deep: [f64; 2], steps: usize| {
        let mut feel = feel::<0, 4>([None; 4], points, GUESS);
        let mut footing = feel.state();
        for step in 0..steps {
            let deep = deep[step % 2];
            for k in 0..150 {
                let mut now = standing();
                now.planned = [k < 100; 4];
                // It takes 0.04 s for that.
                if k < 20 {
                    now.state.speeds.moving.z = -deep / 0.04;
                }
                now.state.pose.place.z = -deep * f64::min(f64::from(k) / 20.0, 1.0);
                feel.step(&now, Elapsed::seconds(STEP)).unwrap();
            }
            footing = feel.state();
        }
        (feel, footing).0
    };
    // It looks at how certainly that is not only noise.
    let sure = |deep: f64| deep.powi(3) / (deep * deep + GUESS.noise * GUESS.noise);
    let Footing { sink, uneven, .. } = deep([0.02; 2], 20).footing();
    assert!((sink - sure(0.02)).abs() < 1e-4 && uneven < 2e-3, "{sink}");
    let Footing { sink, uneven, .. } = deep([0.03, 0.01], 40).footing();
    let (middle, half) = (
        f64::midpoint(sure(0.03), sure(0.01)),
        (sure(0.03) - sure(0.01)) / 2.0,
    );
    println!("{sink} ± {uneven}");
    assert!((sink - middle).abs() < 0.3 * half && (uneven / half - 1.0).abs() < 0.15);

    // If a foot tilts in snow, that is not the slope of the ground.
    let tilted = |down: f64| {
        let points = FLAT.map(|[x, y]| Vector3::new(x, y, 0.1 * x));
        let mut feel = feel::<0, 4>([None; 4], points, GUESS);
        for k in 0..100 {
            let mut now = standing();
            now.state.speeds.moving.z = if k < 20 { -down / 0.04 } else { 0.0 };
            now.state.pose.place.z = -down * f64::min(f64::from(k) / 20.0, 1.0);
            feel.step(&now, Elapsed::seconds(STEP)).unwrap();
        }
        tilt(&feel.spot(&Vector2::zeros()).unwrap())[0]
    };
    assert!(tilted(0.0) > 0.09 && tilted(0.02) < 0.05);

    // The next foot touches the snow above the hole of this one.
    let feel = deep([0.02; 2], 21);
    let spot = feel.spot(&Vector2::new(0.1, 0.0)).unwrap();
    assert!((spot.height - (-0.02 + feel.footing().sink)).abs() < 1e-3);
}

#[test]
fn a_foot_that_turns_flat_does_not_sink_in() {
    let points = FLAT.map(|[x, y]| Vector3::new(x, y, 0.0));
    let mut feel = feel::<0, 4>([None; 4], points, GUESS);
    let heel = Vector3::new(-0.08, 0.0, 0.0);
    for _ in 0..5 {
        for k in 0..150 {
            let mut now = standing();
            now.planned = [k < 100; 4];
            // Its toes go down by 3 cm in 0.04 s.
            let steep = 0.19 * f64::max(1.0 - f64::from(k) / 20.0, 0.0);
            let turning = Vector3::y() * if k < 20 { 0.19 / 0.04 } else { 0.0 };
            now.state.pose.turn = UnitQuaternion::from_euler_angles(0.0, -steep, 0.0);
            now.state.pose.place = heel - now.state.pose.turn * heel;
            now.state.speeds.turning = turning;
            now.state.speeds.moving = -turning.cross(&(now.state.pose.turn * heel));
            feel.step(&now, Elapsed::seconds(STEP)).unwrap();
        }
    }
    let Footing { sink, uneven, .. } = feel.footing();
    println!("{sink} ± {uneven}");
    assert!(sink < 5e-4 && uneven < 5e-4);
    // At the end of each step, it was flat.
    let spot = feel.spot(&Vector2::zeros()).unwrap();
    assert!(tilt(&spot)[0].abs() < 0.03, "{spot:?}");
}

#[test]
fn nonsense_changes_nothing() {
    let points = FLAT.map(|[x, y]| Vector3::new(x, y, 0.0));
    let mut feel = feel::<1, 4>([None, None, Some(0), Some(0)], points, GUESS);
    assert_eq!(feel.spot(&Vector2::zeros()), None);
    let mut fine = standing();
    fine.effort = Some(wants([Vector3::z() * 50.0; 4]));
    let step = Elapsed::seconds(STEP);
    for _ in 0..50 {
        feel.step(&fine, step).unwrap();
    }
    let before = feel.state();
    for nonsense in [f64::NAN, f64::INFINITY] {
        for part in 0..8 {
            let mut wrong = fine;
            let effort = wrong.effort.as_mut().unwrap();
            match part {
                0 => wrong.state.positions[0] = nonsense,
                1 => wrong.state.speeds.moving.y = nonsense,
                2 => wrong.pushes[3].z = nonsense,
                3 => wrong.corrected.x = nonsense,
                4 => effort.pushes[2].x = nonsense,
                5 => effort.accelerations.moving.x = nonsense,
                6 => effort.accelerations.turning.x = nonsense,
                _ => effort.accelerations.joints[0] = nonsense,
            }
            assert_eq!(feel.step(&wrong, step), None, "{part}");
        }
        assert_eq!(feel.spot(&Vector2::new(nonsense, 0.0)), None);
    }
    let mut huge = fine;
    huge.pushes[0].x = f64::MAX;
    huge.pushes[1].x = f64::MAX;
    assert_eq!(feel.step(&huge, step), None);
    assert_eq!(feel.step(&fine, Elapsed::seconds(-1.0)), None);
    assert_eq!(feel.state(), before);
    // What it remembers is all that matters.
    fine.state.speeds.moving.z = -0.1;
    let next = feel.step(&fine, step);
    let after = feel.state();
    feel.restore(before);
    assert_eq!(feel.step(&fine, step), next);
    assert_eq!(feel.state(), after);
}
