//! The robot with four legs takes steps, on a simple floor of springs. (`MuJoCo` has a better one, but that does not run here.)

mod floor;

use floor::{STEP, World};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Quaternion, SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{Effort, Felt, Joints, Seen, Sense, Sight, State, Step, Wish};
use ua_legs::four_legs::{control, feet, robot, sense, standing, walk};

struct Run {
    states: Vec<State<f64, 12>>,
    /// How many steps it took with any foot in the air.
    in_air: usize,
    /// How close a left foot came to a right one, to the side.
    narrowest: f64,
    /// What it thought where it is and how it moves, if it had to work that out itself.
    thought: Vec<State<f64, 12>>,
}

/// The sensors of the robot, with noise and with errors that stay the same.
struct Sensors {
    random: u64,
    sense: Sense<f32, 12, 4>,
    turning_offset: Vector3<f64>,
    acceleration_offset: Vector3<f64>,
    joint_offsets: SVector<f64, 12>,
    /// The state one step ago.
    last: State<f64, 12>,
    /// Whether a camera tells it 10 times per second where it is and which way it looks. That has noise, too.
    is_seen: bool,
    steps: u32,
}

impl Sensors {
    fn new(seed: u64, state: &State<f64, 12>) -> Self {
        let mut sensors = Self {
            random: seed,
            // The feet of this simulation are points.
            sense: sense::<f32>().with_round_feet(0.0),
            turning_offset: Vector3::zeros(),
            acceleration_offset: Vector3::zeros(),
            joint_offsets: SVector::zeros(),
            last: *state,
            is_seen: false,
            steps: 0,
        };
        sensors.turning_offset = sensors.noise(0.01);
        sensors.acceleration_offset = sensors.noise(0.05);
        sensors.joint_offsets = sensors.noise(0.005);
        sensors
    }

    /// About normal, with this sigma.
    fn noise<const K: usize>(&mut self, sigma: f64) -> SVector<f64, K> {
        SVector::from_fn(|_, _| {
            let sum: f64 = (0..12)
                .map(|_| {
                    self.random = self.random.wrapping_mul(6_364_136_223_846_793_005) + 1;
                    (self.random >> 11) as f64 / (1_u64 << 53) as f64
                })
                .sum();
            sigma * (sum - 6.0)
        })
    }

    /// What it thinks that its state is.
    fn thinks(&mut self, state: &State<f64, 12>, standing: [bool; 4]) -> State<f32, 12> {
        let arm = Vector3::new(0.02, 0.0, 0.03);
        let speed = |state: &State<f64, 12>| {
            state.speeds.moving + state.pose.turn * state.speeds.turning.cross(&arm)
        };
        // Both sensors tell the mean over the last step.
        let change = (speed(state) - speed(&self.last)) / STEP + Vector3::z() * 9.81;
        let turning = (state.speeds.turning + self.last.speeds.turning) / 2.0;
        let felt = Felt {
            turning: turning + self.turning_offset + self.noise(5e-4 / STEP.sqrt()),
            acceleration: state.pose.turn.inverse() * change
                + self.acceleration_offset
                + self.noise(3e-3 / STEP.sqrt()),
            joints: Joints {
                positions: state.positions + self.joint_offsets + self.noise(0.001),
                speeds: state.speeds.joints + self.noise(0.05),
            },
            standing,
        };
        self.last = *state;
        let felt = Felt {
            turning: felt.turning.cast(),
            acceleration: felt.acceleration.cast(),
            joints: Joints {
                positions: felt.joints.positions.cast(),
                speeds: felt.joints.speeds.cast(),
            },
            standing,
        };
        self.steps += 1;
        if self.is_seen && self.steps.is_multiple_of(50) {
            let ahead = state.pose.turn * Vector3::x();
            let heading = ahead.y.atan2(ahead.x) + self.noise::<1>(0.05).x;
            let sight = Sight {
                place: Some(((state.pose.place + self.noise(0.03)).cast(), 0.03)),
                heading: Some((heading as f32, 0.05)),
            };
            assert!(self.sense.see(&sight));
        }
        self.sense
            .step(&felt, Elapsed::seconds(STEP as f32))
            .unwrap()
    }
}

/// `shove` is when, and a force on its body that lasts for 0.1 s.
fn run(seconds: f64, wish: impl Fn(f64) -> Wish<f64>, shove: (f64, Vector3<f64>)) -> Run {
    run_from(&standing(), seconds, wish, shove, None)
}

fn run_from(
    start: &State<f64, 12>,
    seconds: f64,
    wish: impl Fn(f64) -> Wish<f64>,
    shove: (f64, Vector3<f64>),
    mut sensors: Option<Sensors>,
) -> Run {
    let mut world = World::new(robot(), feet(1.0), *start);
    let (control, mut walk) = (control::<f32>(0.3), walk::<f32>());
    let mut all = Run {
        states: Vec::new(),
        in_air: 0,
        narrowest: f64::INFINITY,
        thought: Vec::new(),
    };
    for k in 0..(seconds / STEP) as u32 {
        let time = f64::from(k) * STEP;
        let touching = world.touching();
        all.in_air += usize::from(k > 50 && touching.contains(&false));
        let Wish { moving, turning } = wish(time);
        let seen = Seen {
            state: sensors.as_mut().map_or_else(
                || world.state.cast(),
                |sensors| sensors.thinks(&world.state, touching),
            ),
            touching,
            wish: Wish {
                moving: moving.cast(),
                turning: turning as f32,
            },
        };
        let aim = walk.step(&seen, Elapsed::seconds(STEP as f32)).unwrap();
        let Effort { torques, .. } = control.step(&seen.state, &aim).unwrap();
        let is_shoved = time >= shove.0 && time < shove.0 + 0.1;
        world.step(
            &torques,
            &if is_shoved { shove.1 } else { Vector3::zeros() },
        );
        let state = world.state;
        all.thought.push(seen.state.cast());
        all.states.push(state);
        // Left feet stay to the left of right ones.
        let sides = world
            .places()
            .map(|place| (state.pose.turn.inverse() * (place - state.pose.place)).y);
        all.narrowest = all
            .narrowest
            .min(sides[0] - sides[1])
            .min(sides[2] - sides[3]);
        assert!(
            state.pose.place.z > 0.25 && (state.pose.turn * Vector3::z()).z > 0.9,
            "it fell after {time} s"
        );
    }
    all
}

const NOWHERE_AT_ALL: Wish<f32> = Wish {
    moving: Vector2::new(0.0, 0.0),
    turning: 0.0,
};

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
fn legs_do_not_cross() {
    // (More than that is too much on this floor. In `MuJoCo`, it can take 210 N.)
    for force in [90.0, 105.0, 120.0, 135.0, 150.0] {
        let hit = run(2.0, |_| NOWHERE, (0.5, Vector3::new(0.0, force, 0.0)));
        assert!(hit.narrowest > 0.03, "{force} N: {}", hit.narrowest);
    }
}

/// Somebody put one foot too far ahead.
#[test]
fn feet_go_home() {
    let mut state = standing::<f64>();
    state.positions[1] += 0.45;
    state.positions[2] -= 0.1;
    let off = |state: &State<f64, 12>| (state.positions - standing::<f64>().positions).amax();
    let done = run_from(&state, 2.0, |_| NOWHERE, (9.0, Vector3::zeros()), None);
    let last = done.states.last().unwrap();
    assert!(off(last) < 0.2 && speed(last) < 0.02, "{}", last.positions);
}

#[test]
fn a_foot_without_ground_looks_for_it() {
    let mut walk = walk::<f32>();
    let seen = Seen {
        state: standing::<f32>(),
        touching: [true, true, false, true],
        wish: NOWHERE_AT_ALL,
    };
    // A sensor may miss a moment.
    let aim = walk.step(&seen, Elapsed::START).unwrap();
    assert!(aim.feet.iter().all(|step| matches!(step, Step::Stands(_))));
    let aim = walk.step(&seen, Elapsed::seconds(0.025)).unwrap();
    for (foot, step) in aim.feet.iter().enumerate() {
        match step {
            Step::Swings(change) => {
                assert!(foot == 2 && change.z < -1.0 && change.xy().amax() < 1e-3);
            }
            Step::Stands(_) => assert!(foot != 2),
        }
    }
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

/// Nobody tells it where it is and how it moves. It only has a gyroscope, an accelerometer, its joints and its feet.
#[test]
fn it_walks_with_its_own_sensors() {
    let wish = Wish {
        moving: Vector2::new(0.5, 0.0),
        turning: 0.0,
    };
    for (seed, x, y) in [(1, -120.0, 0.0), (2, 0.0, 120.0), (3, 90.0, -90.0)] {
        let sensors = Sensors::new(seed, &standing());
        let shove = (1.5, Vector3::new(x, y, 0.0));
        let done = run_from(&standing(), 4.0, |_| wish, shove, Some(sensors));
        // What it thought was about the state before the step.
        let pairs = || done.states.iter().zip(&done.thought[1..]);
        let count = (done.states.len() - 1) as f64;
        let mean = |off: fn(&State<f64, 12>, &State<f64, 12>) -> f64| {
            (pairs()
                .map(|(is, thinks)| off(is, thinks).powi(2))
                .sum::<f64>()
                / count)
                .sqrt()
        };
        let speed = mean(|is, thinks| (is.speeds.moving - thinks.speeds.moving).norm());
        let up = mean(|is, thinks| {
            let up = |state: &State<f64, 12>| state.pose.turn.inverse() * Vector3::z();
            up(is).angle(&up(thinks))
        });
        let (is, thinks) = pairs().next_back().unwrap();
        let place = (is.pose.place - thinks.pose.place).xy().norm();
        println!(
            "off by {speed:.3} m/s, {up:.4} rad, and {place:.3} m after {:.1} m",
            is.pose.place.x
        );
        assert!(speed < 0.04 && up < 0.03 && place < 0.05);
        let from = &done.states[done.states.len() - 321];
        let ahead = (is.pose.place.x - from.pose.place.x) / (320.0 * STEP);
        assert!((ahead - 0.5).abs() < 0.1, "{ahead} after {x} {y}");
    }
}

/// Somebody put it down 1 m away from where it thinks that it is, and it looks somewhere else. A camera tells it while it walks.
#[test]
fn it_finds_out_where_it_really_is() {
    let mut start = standing::<f64>();
    start.pose.place += Vector3::new(1.0, -0.5, 0.0);
    start.pose.turn = UnitQuaternion::from_scaled_axis(Vector3::z() * 0.6);
    let mut sensors = Sensors::new(4, &start);
    sensors.is_seen = true;
    let wish = Wish {
        moving: Vector2::new(0.4, 0.0),
        turning: 0.0,
    };
    let done = run_from(
        &start,
        8.0,
        |_| wish,
        (9.0, Vector3::zeros()),
        Some(sensors),
    );
    let (is, thinks) = (
        done.states[done.states.len() - 2],
        done.thought.last().unwrap(),
    );
    let off = (is.pose.place - thinks.pose.place).norm();
    let turned = (is.pose.turn.inverse() * thinks.pose.turn).angle();
    println!("off by {off:.3} m and {turned:.3} rad");
    assert!(off < 0.05 && turned < 0.05);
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

fn numbers(name: &str) -> Vec<f64> {
    let text = include_str!("reference/trot.txt");
    let line = text
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name} = ")))
        .unwrap();
    line.split(' ').map(|x| x.parse().unwrap()).collect()
}

/// `MuJoCo` made it hard: noise, a delay, 2 kg that nobody told it about, plates on the ground, and four shoves of 150 N. (`py/mujoco_legs.py`)
#[test]
fn it_walks_in_mujoco() {
    let (times, poses) = (numbers("hard.time"), numbers("hard.pose"));
    assert!(*times.last().unwrap() > 13.4);
    // It never fell, and it got somewhere. The last shove was a close call: it went down to 23 cm.
    assert!(
        poses
            .chunks_exact(7)
            .all(|pose| pose[2] > 0.2 && pose[3].hypot(pose[6]) > 0.98)
    );
    let last = &poses[poses.len() - 7..];
    assert!(last[0] > 1.0 && last[1] > 1.0, "{last:?}");
}

/// The same, and it only has its own sensors.
#[test]
fn it_knows_how_it_moves_in_mujoco() {
    let (poses, moving, thinks) = (
        numbers("alone.pose"),
        numbers("alone.moving"),
        numbers("alone.thinks"),
    );
    assert!(*numbers("alone.time").last().unwrap() > 13.4);
    let turn = |x: &[f64]| UnitQuaternion::new_normalize(Quaternion::new(x[0], x[1], x[2], x[3]));
    let (mut speed, mut worst, mut up, mut count) = (0.0, 0.0_f64, 0.0, 0.0);
    for ((pose, moving), thinks) in poses
        .chunks_exact(7)
        .zip(moving.chunks_exact(3))
        .zip(thinks.chunks_exact(10))
    {
        assert!(pose[2] > 0.29);
        let off = (Vector3::from_row_slice(moving) - Vector3::from_row_slice(&thinks[7..])).norm();
        let ups = [&pose[3..], &thinks[3..7]].map(|x| turn(x).inverse() * Vector3::z());
        speed += off * off;
        worst = worst.max(off);
        up += ups[0].angle(&ups[1]);
        count += 1.0;
    }
    let (speed, up) = ((speed / count).sqrt(), up / count);
    let (last, thought) = (&poses[poses.len() - 7..], &thinks[thinks.len() - 10..]);
    let place = (last[0] - thought[0]).hypot(last[1] - thought[1]);
    println!("off by {speed:.3} m/s, at most {worst:.3} m/s, {up:.4} rad, and {place:.3} m");
    assert!(speed < 0.025 && worst < 0.1 && up < 0.015 && place < 0.15);
    // It got somewhere.
    assert!(last[0] > 1.0 && last[1] > 1.0, "{last:?}");
}
