//! Temporary: why does it fall?
mod floor;
use floor::{FIRM, Ground, STEP, World};
use skeg::{
    Elapsed,
    nalgebra::{Vector2, Vector3},
};
use skeg_body::{Seen, State, Step, Unknown, Walk, Wish};
use ua_legs::g1;

fn var(name: &str, or: f64) -> f64 {
    std::env::var(name).map_or(or, |x| x.parse().unwrap())
}

#[test]
fn why() {
    let ground = Ground {
        slope: var("SLOPE", 10.0),
        friction: var("FRICTION", 0.6), stairs: [var("RISE", 0.0), var("DEEP", 10.0)],
        ..FIRM
    };
    let believes = var("BELIEVES", 0.4);
    let knows = var("KNOWS", 1.0);
    let wish = Wish {
        moving: Vector2::new(var("AHEAD", 0.3) as f32, var("LEFT", 0.0) as f32),
        turning: var("TURN", 0.0) as f32,
    };
    let (control, limbs) = (g1::control::<f32>(believes), g1::limbs::<f32>());
    let mut start: State<f64, 29> = g1::standing();
    let mut walk: Walk<f32, 29, 8> = g1::walk();
    if var("PLAN", 0.0) > 0.0 {
        walk = walk.with_plan();
    }
    let control = if var("ANKLE", 0.0) > 0.0 {
        let mut ends = g1::PARTS.map(|part| part.ends);
        for i in [5, 11] {
            ends[i] = [-var("ANKLE", 0.0), var("ANKLE", 0.0)];
        }
        control.with_ends(
            skeg::nalgebra::SVector::from_fn(|i, _| ends[i][0] as f32),
            skeg::nalgebra::SVector::from_fn(|i, _| ends[i][1] as f32),
        )
    } else {
        control
    };
    let (push, way, from) = (var("PUSH", 0.0), var("WAY", 0.0), var("FROM", 5.0));
    // Somewhere on the slope if it starts there.
    let heading = var("HEADING", 0.0);
    let ahead = var("AT", 0.0);
    start.pose.place.x += ahead;
    start.pose.place.z += ground.height(ahead);
    start.pose.turn = skeg::nalgebra::UnitQuaternion::from_scaled_axis(Vector3::z() * heading);
    let mut world = World::on(ground, g1::robot(), g1::feet(1.0), start);
    let loud = var("LOUD", 0.0) > 0.0;
    let mut slid = 0.0_f64;
    let mut was: Option<([Vector3<f64>; 8], [bool; 8])> = None;
    for k in 0..(var("SECONDS", 12.0) / STEP) as usize {
        let time = k as f64 * STEP;
        let touching = world.touching();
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
        let before = walk_state(&walk);
        let aim = if knows > 0.0 {
            walk.step_on(&seen, &ground, Elapsed::seconds(STEP as f32))
        } else {
            walk.step_on(&seen, &Unknown, Elapsed::seconds(STEP as f32))
        }
        .unwrap();
        let effort = g1::effort(&control, &limbs, &seen.state, &aim).unwrap();
        let places = world.places();
        if let Some((old, both)) = &was {
            for f in 0..8 {
                if both[f] && touching[f] {
                    slid += (places[f] - old[f]).norm() / 8.0;
                }
            }
        }
        was = Some((places, touching));
        let center = world.state_center();
        let pushes = world.pushes();
        let after = walk_state(&walk);
        if loud
            && (before.group != after.group
                || before.since.is_none() != after.since.is_none()
                || k % 25 == 0)
        {
            let up = Vector3::new(
                -ground.slope.to_radians().sin(),
                0.0,
                ground.slope.to_radians().cos(),
            );
            let sum: Vector3<f64> = pushes.iter().sum();
            let normal = sum.dot(&up);
            let need = (sum - up * normal).norm() / normal.max(1.0);
            let planned: Vector3<f32> = effort.pushes.iter().sum();
            let total = 33.34;
            let got = planned / total;
            let turn = &world.state.pose.turn;
            let feet = [0, 4].map(|a| (a..a + 4).map(|f| places[f]).sum::<Vector3<f64>>() / 4.0);
            let clear = [0, 4].map(|a| {
                (a..a + 4)
                    .map(|f| places[f].z - ground.height(places[f].x))
                    .fold(f64::INFINITY, f64::min)
            });
            let own = |x: Vector3<f64>| turn.inverse() * x;
            println!(
                "{time:.2} {} since {:.2?}/{:.2} at {:.2} {:.2} base-over-ground {:.3} com-over {:.3} friction used {need:.2} want ({:.1} {:.1} {:.1}) got ({:.1} {:.1} {:.1}) feet L ({:.2} {:.2}) {:.3} R ({:.2} {:.2}) {:.3} rounds {} slid {slid:.3} trim {:.2} {:.2} tilt {:.2}",
                if touching.iter().take(4).any(|x| *x) {
                    if touching.iter().skip(4).any(|x| *x) {
                        "LR"
                    } else {
                        "L "
                    }
                } else if touching.iter().skip(4).any(|x| *x) {
                    " R"
                } else {
                    "--"
                },
                after.since,
                after.seconds,
                center.x,
                center.y,
                world.state.pose.place.z - ground.height(world.state.pose.place.x),
                center.z - ground.height(center.x),
                aim.accelerations.moving.x,
                aim.accelerations.moving.y,
                aim.accelerations.moving.z,
                got.x,
                got.y,
                got.z - 9.81,
                own(feet[0] - center).x,
                own(feet[0] - center).y,
                clear[0],
                own(feet[1] - center).x,
                own(feet[1] - center).y,
                clear[1],
                effort.rounds,
                after.trim.x,
                after.trim.y,
                (turn * Vector3::z()).z.acos()
            );
        }
        let _ = matches!(aim.feet[0], Step::Stands(_));
        let is_pushed = time >= from && time < from + 0.1;
        world.step(
            &effort.torques,
            &if is_pushed {
                Vector3::new(way.cos(), way.sin(), 0.0) * push
            } else {
                Vector3::zeros()
            },
        );
        let pose = &world.state.pose;
        if pose.place.z - ground.height(pose.place.x) < 0.75 * g1::standing::<f64>().pose.place.z
            || (pose.turn * Vector3::z()).z < 0.8
        {
            println!(
                "FELL after {time:.2} s at {:.2} {:.2}, slid {slid:.3}",
                pose.place.x, pose.place.y
            );
            return;
        }
    }
    println!(
        "fine at {:.2} {:.2}, slid {slid:.3}",
        world.state.pose.place.x, world.state.pose.place.y
    );
}

fn walk_state(walk: &Walk<f32, 29, 8>) -> skeg_body::WalkState<f32, 8> {
    skeg::Controller::state(walk)
}
