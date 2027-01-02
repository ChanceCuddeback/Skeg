//! `Walk` never heard of a trot or of a humanoid. So the same code has to work for any gait, on the simple floor of springs.

mod floor;

use core::f64::consts::PI;

use floor::{FIRM, Ground, STEP, World};
use skeg::{
    Controller, Elapsed,
    nalgebra::{UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{Aim, Effort, Floating, Foot, Gait, Seen, State, Walk, Wish};
use ua_legs::{four_legs, g1};

/// What the motors of the humanoid do if it believes in this friction. Its parts must not be deeper in each other than `most`, in m. Its shapes for that are a bit larger than its parts.
fn humanoid(
    friction: f64,
    most: f32,
) -> impl Fn(&State<f32, 29>, &Aim<f32, 29, 8>) -> Option<Effort<f32, 29, 8>> + Copy {
    move |state, aim| {
        let (control, limbs) = (g1::control(friction), g1::limbs());
        let near = limbs.urgent::<29, 90>(control.robot(), state);
        let least = near
            .iter()
            .flatten()
            .map(|near| near.gap)
            .fold(f32::INFINITY, f32::min);
        assert!(least > -most, "it hits itself: {least} m");
        g1::effort(&control, &limbs, state, aim)
    }
}

/// What happens to a robot while it walks.
#[derive(Clone, Copy)]
struct Trouble {
    /// Somebody pushes it like this, from 3 s to 3.1 s.
    push: Vector3<f64>,
    /// The first point of its feet never tells that it touches the ground.
    is_numb: bool,
    ground: Ground,
}

const NONE: Trouble = Trouble {
    push: Vector3::new(0.0, 0.0, 0.0),
    is_numb: false,
    ground: FIRM,
};

/// How it moves on average, ahead and to the left, how fast it turns, and how far ahead of home its feet are, after some time to start. It must not fall.
fn walks<const N: usize, const F: usize>(
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    start: State<f64, N>,
    effort: impl Fn(&State<f32, N>, &Aim<f32, N, F>) -> Option<Effort<f32, N, F>>,
    mut walk: Walk<f32, N, F>,
    wish: Wish<f32>,
    trouble: Trouble,
) -> [f64; 4] {
    let mut world = World::on(trouble.ground, robot, feet, start);
    // Whole steps of all groups.
    let count = walk.gait().groups.iter().max().unwrap() + 1;
    let round = f64::from(walk.gait().seconds) * count as f64;
    let (from, rounds) = (3.0, (3.0 / round).ceil());
    let mut before = world.state;
    let ahead = |world: &World<N, F>| {
        let pose = &world.state.pose;
        world
            .places()
            .iter()
            .map(|place| (pose.turn.inverse() * (place - pose.place)).x)
            .sum::<f64>()
            / F as f64
    };
    let home = ahead(&world);
    let (mut far, mut steps) = (0.0, 0.0);
    for k in 0..((from + rounds * round) / STEP) as usize {
        let time = k as f64 * STEP;
        if time <= from {
            before = world.state;
        } else {
            far += ahead(&world) - home;
            steps += 1.0;
        }
        let mut touching = world.touching();
        touching[0] &= !trouble.is_numb;
        let seen = Seen {
            state: world.state.cast::<f32>(),
            touching,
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
        let effort = effort(&seen.state, &aim).unwrap();
        let is_pushed = time > from && time < from + 0.1;
        world.step(
            &effort.torques,
            &if is_pushed {
                trouble.push
            } else {
                Vector3::zeros()
            },
        );
        let pose = &world.state.pose;
        assert!(
            pose.place.z - trouble.ground.height(pose.place.x) > 0.75 * start.pose.place.z
                && (pose.turn * Vector3::z()).z > 0.8,
            "it fell after {time} s: {pose:?}"
        );
    }
    let (before, after) = (before.pose, world.state.pose);
    let seconds = rounds * round;
    let turned = (before.turn.inverse() * after.turn).scaled_axis().z;
    // Seen from the middle of the way.
    let half = before.turn * UnitQuaternion::from_scaled_axis(Vector3::z() * turned / 2.0);
    let way = half.inverse() * (after.place - before.place) / seconds;
    [way.x, way.y, turned / seconds, far / steps]
}

/// `inwards` is how far the hips turn the legs below the body, in rad. If it `plans`, it thinks about three steps at a time.
fn on_four_legs(
    plans: bool,
    groups: [usize; 4],
    seconds: f32,
    inwards: f64,
    wish: Wish<f32>,
    friction: f64,
    trouble: Trouble,
) -> [f64; 4] {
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
    let mut walk = Walk::new(four_legs::robot().cast(), feet, gait, &standing.cast());
    if plans {
        walk = walk.with_plan();
    }
    let control = four_legs::control(friction);
    walks(
        four_legs::robot(),
        four_legs::feet(1.0),
        standing,
        |state, aim| control.step(state, aim),
        walk,
        wish,
        trouble,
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
        for plans in [false, true] {
            let [ahead, left, turning, far] =
                on_four_legs(plans, groups, seconds, inwards, AHEAD, 0.4, NONE);
            println!(
                "{name}, plans: {plans}: {ahead:.3} m/s ahead, {left:.3} to the left, {turning:.3} rad/s, feet {far:.3} m ahead"
            );
            assert!(far.abs() < 0.02);
            assert!((ahead - 0.3).abs() < 0.05 && left.abs() < 0.05 && turning.abs() < 0.05);
        }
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
            humanoid(0.4, 0.002),
            g1::walk(),
            wish,
            NONE,
        );
        println!("{goes:.3?} instead of {:?}", [ahead, left, turning]);
        let off = [ahead, left, turning].map(f64::from);
        assert!(goes.iter().zip(off).all(|(x, y)| (x - y).abs() < 0.05));
    }
}

/// Somebody pushes it from all sides while it walks. Some of that needs early steps, wide ones, or all of its soles.
#[test]
fn a_humanoid_catches_itself() {
    for i in 0..12 {
        let way = f64::from(i) * PI / 6.0;
        let trouble = Trouble {
            push: Vector3::new(way.cos(), way.sin(), 0.0) * 180.0,
            ..NONE
        };
        println!("pushed towards {way:.2} rad");
        walks(
            g1::robot(),
            g1::feet(1.0),
            g1::standing(),
            humanoid(0.4, 0.002),
            g1::walk(),
            AHEAD,
            trouble,
        );
    }
}

/// On rough ground, a corner of a foot may never touch it.
#[test]
fn a_corner_in_the_air_does_not_stop_it() {
    let trouble = Trouble {
        is_numb: true,
        ..NONE
    };
    let [ahead, ..] = walks(
        g1::robot(),
        g1::feet(1.0),
        g1::standing(),
        humanoid(0.4, 0.002),
        g1::walk(),
        AHEAD,
        trouble,
    );
    println!("{ahead:.3} m/s");
    assert!(ahead > 0.2);
}

/// What robots walk on outside, and how careful they are: the friction that they believe in.
///
/// These are the ones that they have to manage, straight ahead. `py/mujoco_legs.py --terrain` also shows where they fall.
const TERRAINS: [(&str, Ground, f64); 7] = [
    ("5° up", Ground { slope: 5.0, ..FIRM }, 0.4),
    (
        "5° down",
        Ground {
            slope: -5.0,
            ..FIRM
        },
        0.4,
    ),
    (
        "wet",
        Ground {
            friction: 0.3,
            ..FIRM
        },
        0.4,
    ),
    (
        "ice",
        Ground {
            friction: 0.15,
            ..FIRM
        },
        0.1,
    ),
    (
        "snow, 1 cm deep",
        Ground {
            friction: 0.4,
            sink: 0.01,
            ..FIRM
        },
        0.4,
    ),
    (
        "packed snow",
        Ground {
            friction: 0.2,
            sink: 0.01,
            ..FIRM
        },
        0.14,
    ),
    (
        "packed snow, 3° up",
        Ground {
            friction: 0.2,
            sink: 0.01,
            slope: 3.0,
            ..FIRM
        },
        0.14,
    ),
];

/// How many of these a humanoid only gets over most of the time. They are the last ones.
const SHAKY: usize = 2;

/// How fast the humanoid goes ahead, and to the left. It starts almost as it stands: each `nudge` turns its joints by up to 1e-5 rad in another way.
fn outside(ground: Ground, friction: f64, nudge: u32) -> [f64; 2] {
    let mut start = g1::standing::<f64>();
    for (i, x) in start.positions.iter_mut().enumerate() {
        *x += 1e-5 * (f64::from(nudge) * (i as f64 + 1.7)).sin();
    }
    let [ahead, left, ..] = walks(
        g1::robot(),
        g1::feet(1.0),
        start,
        // Arms swing faster if it stumbles.
        humanoid(friction, 0.01),
        g1::walk(),
        AHEAD,
        Trouble { ground, ..NONE },
    );
    [ahead, left]
}

#[test]
fn a_humanoid_walks_outside() {
    for (name, ground, friction) in TERRAINS.into_iter().take(TERRAINS.len() - SHAKY) {
        let [ahead, left] = outside(ground, friction, 0);
        println!("{name}: {ahead:.3} m/s ahead, {left:.3} to the left");
        assert!((ahead - 0.3).abs() < 0.1);
    }
}

/// On packed snow, it stumbles, and whether it catches itself depends on the last digits. So a single walk says nothing, but many do.
///
/// This is the usual walk, which does not look ahead. It gets there in about 1 of 3 walks. Without the weight of its battery, it was 7 of 10. If that gets better, ask for more here.
#[test]
fn a_humanoid_sometimes_gets_over_packed_snow() {
    const WALKS: u32 = 24;
    let mut good = 0;
    for (name, ground, friction) in TERRAINS.into_iter().skip(TERRAINS.len() - SHAKY) {
        // One that falls, or hits itself, panics.
        let its = std::thread::scope(|scope| {
            let walks: Vec<_> = (0..WALKS)
                .map(|nudge| scope.spawn(move || outside(ground, friction, nudge)))
                .collect();
            walks
                .into_iter()
                .filter_map(|walk| walk.join().ok())
                // It may stagger to the side, but it goes on.
                .filter(|[ahead, _]| (ahead - 0.3).abs() < 0.1)
                .count()
        });
        println!("{name}: {its} of {WALKS} walks");
        good += its;
    }
    let all = SHAKY * WALKS as usize;
    assert!(5 * good > all, "only {good} of {all} walks");
}

#[test]
fn a_trot_goes_outside() {
    for (name, ground, friction) in TERRAINS {
        let trouble = Trouble { ground, ..NONE };
        let [ahead, left, ..] =
            on_four_legs(false, [0, 1, 1, 0], 0.16, 0.0, AHEAD, friction, trouble);
        println!("{name}: {ahead:.3} m/s ahead, {left:.3} to the left");
        assert!((ahead - 0.3).abs() < 0.1 && left.abs() < 0.1);
    }
}
