//! The robot with four legs takes steps, on a simple floor of springs. (`MuJoCo` has a better one, but that does not run here.)

use skeg::{
    Controller, Elapsed,
    nalgebra::{SVector, Vector2, Vector3},
};
use skeg_body::{Effort, Seen, State, Whole, Wish};
use ua_legs::four_legs::{control, feet, robot, standing, walk};

const STEP: f64 = 0.002;
const PARTS: u32 = 4;

/// What the floor does to a foot: a spring and a damper up, and friction that holds it as long as it can.
fn floor(place: &Vector3<f64>, speed: &Vector3<f64>) -> Vector3<f64> {
    if place.z >= 0.0 {
        return Vector3::zeros();
    }
    let up = (-place.z * 2e4 - speed.z * 200.0).max(0.0);
    let hold = Vector3::new(-speed.x, -speed.y, 0.0) * 1e3;
    let most = 0.6 * up;
    hold * (most / hold.norm().max(most).max(1e-9)) + Vector3::z() * up
}

struct Run {
    states: Vec<State<f64, 12>>,
    /// How many steps it took with any foot in the air.
    in_air: usize,
}

/// `shove` is when, and a force on its body that lasts for 0.1 s.
fn run(seconds: f64, wish: impl Fn(f64) -> Wish<f64>, shove: (f64, Vector3<f64>)) -> Run {
    let (robot, feet) = (robot(), feet::<f64>(1.0));
    let (control, mut walk) = (control::<f32>(0.3), walk::<f32>());
    let mut state = standing::<f64>();
    let mut all = Run {
        states: Vec::new(),
        in_air: 0,
    };
    for k in 0..(seconds / STEP) as u32 {
        let time = f64::from(k) * STEP;
        let pushes = |state: &State<f64, 12>| {
            feet.map(|foot| {
                let (place, speed) = robot.moving_point(state, foot.link, &foot.at);
                floor(&place, &speed)
            })
        };
        let touching = pushes(&state).map(|push| push.z > 1.0);
        all.in_air += usize::from(k > 50 && touching.contains(&false));
        let Wish { moving, turning } = wish(time);
        let seen = Seen {
            state: state.cast::<f32>(),
            touching,
            wish: Wish {
                moving: moving.cast(),
                turning: turning as f32,
            },
        };
        let aim = walk.step(&seen, Elapsed::seconds(STEP as f32)).unwrap();
        let Effort { torques, .. } = control.step(&seen.state, &aim).unwrap();
        for _ in 0..PARTS {
            let mut forces = Whole {
                joints: torques.cast::<f64>(),
                ..Whole::zeros()
            };
            for (foot, push) in feet.iter().zip(pushes(&state)) {
                forces = forces + robot.push(&state, foot.link, &foot.at, &push);
            }
            if time >= shove.0 && time < shove.0 + 0.1 {
                forces.moving += shove.1;
            }
            state = robot.step(&state, &forces, STEP / f64::from(PARTS));
        }
        all.states.push(state);
        assert!(
            state.pose.place.z > 0.25 && (state.pose.turn * Vector3::z()).z > 0.9,
            "it fell after {time} s"
        );
    }
    all
}

const NOWHERE: Wish<f64> = Wish {
    moving: Vector2::new(0.0, 0.0),
    turning: 0.0,
};

fn speed(state: &State<f64, 12>) -> f64 {
    state.speeds.moving.norm()
}

#[test]
fn it_only_steps_if_it_has_to() {
    let quiet = run(1.0, |_| NOWHERE, (0.5, Vector3::new(0.0, 25.0, 0.0)));
    assert_eq!(quiet.in_air, 0);
    // This one is too much for feet that stay where they are.
    let hit = run(3.0, |_| NOWHERE, (0.5, Vector3::new(0.0, 150.0, 0.0)));
    assert!(hit.in_air > 50);
    // It went along, and stands again.
    let last = hit.states.last().unwrap();
    assert!(
        last.pose.place.y > 0.2 && speed(last) < 0.02,
        "{:?}",
        last.pose
    );
    let positions = last.positions - standing::<f64>().positions;
    assert!(positions.amax() < 0.3, "{positions}");
}

#[test]
fn it_goes_where_it_should() {
    let wish = Wish {
        moving: Vector2::new(0.4, -0.1),
        turning: 0.5,
    };
    let done = run(
        5.0,
        |time| if time < 0.3 { NOWHERE } else { wish },
        (9.0, Vector3::zeros()),
    );
    // Over the last whole steps.
    let (from, to) = (
        &done.states[done.states.len() - 641],
        done.states.last().unwrap(),
    );
    let seconds = 640.0 * STEP;
    // Along a circle, seen from the middle of that part of the way.
    let turned = (from.pose.turn.inverse() * to.pose.turn).scaled_axis().z;
    assert!((turned / seconds - 0.5).abs() < 0.03, "{turned}");
    let way = from.pose.turn.inverse() * (to.pose.place - from.pose.place);
    let way = skeg::nalgebra::Rotation2::new(-turned / 2.0) * Vector2::new(way.x, way.y);
    let way = way / seconds * ((turned / 2.0) / (turned / 2.0).sin());
    assert!((way - wish.moving).norm() < 0.05, "{way}");
}

#[test]
fn shoves_do_not_stop_it() {
    let wish = Wish {
        moving: Vector2::new(0.5, 0.0),
        turning: 0.0,
    };
    for (at, x, y) in [(1.5, -120.0, 0.0), (1.55, 0.0, 120.0), (1.6, 90.0, -90.0)] {
        let done = run(4.0, |_| wish, (at, Vector3::new(x, y, 0.0)));
        let (from, to) = (
            &done.states[done.states.len() - 321],
            done.states.last().unwrap(),
        );
        let ahead = (to.pose.place.x - from.pose.place.x) / (320.0 * STEP);
        assert!((ahead - 0.5).abs() < 0.1, "{ahead} after {x} {y}");
    }
}

#[test]
fn nonsense_changes_nothing() {
    let mut walk = walk::<f32>();
    let state = standing::<f32>();
    let seen = Seen {
        state,
        touching: [true; 4],
        wish: Wish {
            moving: Vector2::new(0.5, 0.0),
            turning: 0.0,
        },
    };
    walk.step(&seen, Elapsed::START).unwrap();
    let before = walk.state();
    let step = Elapsed::seconds(0.002);
    for nonsense in [f32::NAN, f32::INFINITY] {
        let mut wrong = seen;
        wrong.state.pose.place.x = nonsense;
        assert_eq!(walk.step(&wrong, step), None);
        let mut wrong = seen;
        wrong.state.speeds.joints = SVector::repeat(nonsense);
        assert_eq!(walk.step(&wrong, step), None);
        let mut wrong = seen;
        wrong.wish.moving.y = nonsense;
        assert_eq!(walk.step(&wrong, step), None);
        let mut wrong = seen;
        wrong.wish.turning = nonsense;
        assert_eq!(walk.step(&wrong, step), None);
        assert_eq!(walk.step(&seen, Elapsed::seconds(nonsense)), None);
    }
    assert_eq!(walk.step(&seen, Elapsed::seconds(-1.0)), None);
    assert_eq!(walk.state(), before);
    // What it remembers is all that matters.
    let next = walk.step(&seen, step);
    walk.restore(before);
    assert_eq!(walk.step(&seen, step), next);
}

/// `MuJoCo` made it hard: noise, a delay, 2 kg that nobody told it about, plates on the ground, and four shoves of 150 N. (`py/mujoco_legs.py`)
#[test]
fn it_walks_in_mujoco() {
    let numbers = |name: &str| -> Vec<f64> {
        let text = include_str!("reference/trot.txt");
        let line = text
            .lines()
            .find_map(|line| line.strip_prefix(&format!("{name} = ")))
            .unwrap();
        line.split(' ').map(|x| x.parse().unwrap()).collect()
    };
    let (times, poses) = (numbers("hard.time"), numbers("hard.pose"));
    assert!(*times.last().unwrap() > 13.4);
    // It never fell, and it got somewhere.
    assert!(
        poses
            .chunks_exact(7)
            .all(|pose| pose[2] > 0.29 && pose[3].hypot(pose[6]) > 0.98)
    );
    let last = &poses[poses.len() - 7..];
    assert!(last[0] > 1.0 && last[1] > 1.0, "{last:?}");
}
