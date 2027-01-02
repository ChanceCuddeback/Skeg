//! What a robot feels with its motors, compared to what the floor really does.

mod floor;

use floor::{STEP, World};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Matrix3, SMatrix, SVector, UnitQuaternion, Vector2, Vector3},
};
use skeg_body::{
    Felt, Floating, Foot, Inertial, Joints, Noise, Pose, Seen, State, Step, Strained, Touch,
    Touched, Walk, Whole, WholeBody, Wish,
};
use ua_legs::{four_legs, g1};

const NOISE: Noise<f64> = Noise {
    speeds: 0.05,
    torques: 0.3,
};

/// About normal, with this sigma.
struct Random(u64);

impl Random {
    fn normal(&mut self, sigma: f64) -> f64 {
        let mut some = || {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005) + 1;
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        };
        sigma * ((0..12).map(|_| some()).sum::<f64>() - 6.0)
    }
}

/// How far the force on all points of a link is off on average, in N, how often it is wrong about which feet stand, and in how many swings it thinks that the foot stands while it is still in the air. There is
/// `noise` in all sensors, or in none.
fn compare<
    const N: usize,
    const F: usize,
    const U: usize,
    const K: usize,
    const C: usize,
    const T: usize,
>(
    robot: Floating<f64, N>,
    feet: [Foot<f64>; F],
    start: State<f64, N>,
    control: &WholeBody<f32, N, F, U, K, C>,
    (mut walk, mut touch): (Walk<f32, N, F>, Touch<f32, N, F, T>),
    sensor: &Pose<f64>,
    noise: f64,
) -> [f64; 3] {
    let mut random = Random(5);
    // How long each foot was in the air, and whether it felt something after the first bit of that.
    let (mut air, mut early) = ([(0, false); F], 0);
    let mut world = World::new(robot, feet, start);
    let mut last = world.state;
    let (mut torques, mut planned) = (SVector::<f32, N>::zeros(), [true; F]);
    let (mut off, mut wrong, mut count) = (0.0, 0.0, 0.0);
    for k in 0..(4.0 / STEP) as usize {
        let state = world.state;
        let speed = |state: &State<f64, N>| {
            state.speeds.moving + state.pose.turn * state.speeds.turning.cross(&sensor.place)
        };
        // Both sensors tell the mean over the last step.
        let change = (speed(&state) - speed(&last)) / STEP + Vector3::z() * 9.81;
        let felt = Felt {
            turning: ((state.speeds.turning + last.speeds.turning) / 2.0)
                .map(|x| (x + random.normal(0.011 * noise)) as f32),
            acceleration: (state.pose.turn.inverse() * change)
                .map(|x| (x + random.normal(0.07 * noise)) as f32),
            joints: Joints {
                positions: state
                    .positions
                    .map(|x| (x + random.normal(0.001 * noise)) as f32),
                speeds: (state.speeds.joints).map(|x| (x + random.normal(0.05 * noise)) as f32),
            },
            standing: [false; F],
        };
        last = state;
        let strained = Strained {
            felt,
            torques: torques.map(|x| x + random.normal(0.3 * noise) as f32),
            planned,
        };
        let step = Elapsed::seconds(STEP as f32);
        let Touched { pushes, standing } = touch.step(&strained, step).unwrap();
        let really = world.pushes();
        if k > 500 {
            for (f, foot) in feet.iter().enumerate() {
                let together = || (0..F).filter(|g| feet[*g].link == foot.link);
                let feels = together()
                    .map(|g| pushes[g].cast::<f64>())
                    .sum::<Vector3<f64>>();
                let is = together().map(|g| really[g]).sum::<Vector3<f64>>();
                off += (state.pose.turn * feels - is).norm();
                wrong += f64::from(u8::from(standing[f] != (is.z > 1.0)));
                count += 1.0;
                let (steps, felt) = &mut air[f];
                if is.z > 1.0 {
                    early += u32::from(*steps > 30 && *felt);
                    (*steps, *felt) = (0, false);
                } else {
                    *steps += 1;
                    *felt |= *steps > 30 && standing[f];
                }
            }
        }
        let seen = Seen {
            state: state.cast::<f32>(),
            touching: standing,
            wish: Wish {
                moving: Vector2::new(if k > 500 { 0.3 } else { 0.0 }, 0.0),
                turning: 0.0,
            },
        };
        let aim = walk.step(&seen, step).unwrap();
        planned = aim.feet.map(|step| matches!(step, Step::Stands(_)));
        torques = control.step(&seen.state, &aim).unwrap().torques;
        world.step(&torques, &Vector3::zeros());
    }
    assert!(world.state.pose.place.z > 0.8 * start.pose.place.z);
    [off / count, wrong / count, f64::from(early)]
}

#[test]
fn it_feels_what_the_floor_does() {
    let sensor = Pose {
        place: Vector3::new(0.02, 0.0, 0.03),
        ..Pose::origin()
    };
    for noise in [0.0, 1.0] {
        let [off, wrong, early] = compare(
            four_legs::robot(),
            four_legs::feet(1.0),
            four_legs::standing(),
            &four_legs::control(0.4),
            (four_legs::walk(), four_legs::touch()),
            &sensor,
            noise,
        );
        println!(
            "four legs: off by {off:.1} N of 118, wrong in {:.1} %, {early} early",
            100.0 * wrong
        );
        assert!(off < 5.0 && wrong < 0.06 && early < 1.0);
    }

    let sensor = Pose {
        place: g1::SENSOR.into(),
        ..Pose::origin()
    };
    for noise in [0.0, 1.0] {
        let [off, wrong, early] = compare(
            g1::robot(),
            g1::feet(1.0),
            g1::standing(),
            &g1::control(0.4),
            (g1::walk(), g1::touch()),
            &sensor,
            noise,
        );
        println!(
            "humanoid: off by {off:.1} N of 327, wrong in {:.1} %, {early} early",
            100.0 * wrong
        );
        assert!(off < 25.0 && wrong < 0.05 && early < 1.0);
    }
}

#[test]
fn nonsense_changes_nothing() {
    let mut touch = four_legs::touch::<f64>();
    let fine = Strained {
        felt: Felt {
            turning: Vector3::zeros(),
            acceleration: Vector3::z() * 9.81,
            joints: Joints {
                positions: four_legs::standing().positions,
                speeds: SVector::zeros(),
            },
            standing: [false; 4],
        },
        torques: SVector::zeros(),
        planned: [true; 4],
    };
    let step = Elapsed::seconds(STEP);
    touch.step(&fine, step).unwrap();
    let before = touch.state();
    for nonsense in [f64::NAN, f64::INFINITY] {
        for part in 0..5 {
            let mut wrong = fine;
            match part {
                0 => wrong.felt.turning.x = nonsense,
                1 => wrong.felt.acceleration.y = nonsense,
                2 => wrong.felt.joints.positions[4] = nonsense,
                3 => wrong.felt.joints.speeds[7] = nonsense,
                _ => wrong.torques[3] = nonsense,
            }
            assert_eq!(touch.step(&wrong, step), None);
        }
    }
    assert_eq!(touch.step(&fine, Elapsed::seconds(-1.0)), None);
    assert_eq!(touch.state(), before);
    // What it remembers is all that matters.
    let next = touch.step(&fine, step);
    touch.restore(before);
    assert_eq!(touch.step(&fine, step), next);
}

/// If it falls freely, it feels nothing. If it stands on the ground without moving, it feels its weight, whichever way it is turned.
#[test]
fn it_feels_its_weight() {
    let robot = four_legs::robot();
    let state = four_legs::standing::<f64>();
    let feet = four_legs::feet::<f64>(1.0);
    // Each foot carries the same, which its motors have to hold.
    let weight = robot.total_mass() * 9.81;
    let share = Vector3::z() * weight / 4.0;
    let mut torques = robot.forces(&state, &Whole::zeros()).joints;
    for foot in &feet {
        torques -= robot.push(&state, foot.link, &foot.at, &share).joints;
    }
    let felt = |acceleration: f64| Felt {
        turning: Vector3::zeros(),
        acceleration: Vector3::z() * acceleration,
        joints: Joints {
            positions: state.positions,
            speeds: SVector::zeros(),
        },
        standing: [false; 4],
    };
    let mut touch = four_legs::touch::<f64>();
    let stands = Strained {
        felt: felt(9.81),
        torques,
        planned: [false; 4],
    };
    let Touched { pushes, standing } = touch.step(&stands, Elapsed::seconds(0.0)).unwrap();
    // Its center is a bit in front of its middle, so not all of that fits.
    let all = pushes.iter().sum::<Vector3<f64>>();
    assert!(
        (all - Vector3::z() * weight).norm() < 0.02 * weight,
        "{all}"
    );
    assert_eq!(standing, [true; 4]);
    let mut touch = four_legs::touch::<f64>();
    let falls = Strained {
        felt: felt(0.0),
        torques: SVector::zeros(),
        planned: [true; 4],
    };
    let Touched { pushes, standing } = touch.step(&falls, Elapsed::seconds(0.0)).unwrap();
    assert!(pushes.iter().all(|push| push.norm() < 1e-9));
    assert_eq!(standing, [false; 4]);
}

/// The same answer in the way of a textbook, with one large matrix for how all errors come together. (Generalized least squares, with a prior.)
#[test]
fn it_weighs_everything_as_a_textbook_does() {
    const ALL: usize = 6 + 12;
    type Square = SMatrix<f64, ALL, ALL>;
    let robot = four_legs::robot();
    let feet = four_legs::feet::<f64>(1.0);
    let (state, sensor) = (four_legs::standing::<f64>(), four_legs::inertial::<f64>());
    let row = |x: &Whole<f64, 12>| {
        SVector::<f64, ALL>::from_fn(|i, _| match i {
            0..3 => x.moving[i],
            3..6 => x.turning[i - 3],
            _ => x.joints[i - 6],
        })
    };
    let mass = robot.mass(&state);
    let mass = Square::from_fn(|i, j| match (i < 6, j < 6) {
        (true, true) => mass.base[(i, j)],
        (true, false) => mass.coupling[(i, j - 6)],
        (false, true) => mass.coupling[(j, i - 6)],
        (false, false) => mass.joints[(i - 6, j - 6)],
    });
    // How far off each acceleration may be after 5 ms, squared. A speed counts twice in that.
    let seconds = 0.005;
    let shakes = SVector::<f64, ALL>::from_fn(|i, _| match i {
        0..3 => sensor.acceleration_noise.powi(2) / seconds,
        3..6 => 2.0 * sensor.turning_noise.powi(2) / seconds.powi(3),
        _ => 2.0 * (NOISE.speeds / seconds).powi(2),
    });
    let doubt = mass * Square::from_diagonal(&shakes) * mass.transpose()
        + Square::identity() * NOISE.torques.powi(2);
    let mut random = Random(11);
    for _ in 0..20 {
        let acceleration = Vector3::z() * 9.81 + Vector3::from_fn(|_, _| random.normal(3.0));
        let torques = SVector::<f64, 12>::from_fn(|_, _| random.normal(5.0));
        let speeding = Whole {
            moving: acceleration - Vector3::z() * 9.81,
            ..Whole::zeros()
        };
        let motors = Whole {
            joints: torques,
            ..Whole::zeros()
        };
        let missing = row(&robot.forces(&state, &speeding)) - row(&motors);
        let ways = SMatrix::<f64, ALL, 12>::from_columns(&core::array::from_fn::<_, 12, _>(|k| {
            let Foot { link, at, .. } = feet[k / 3];
            row(&robot.push(&state, link, &at, &Vector3::ith(k % 3, 1.0)))
        }));
        let weights = doubt.try_inverse().unwrap();
        let weight = robot.total_mass() * 9.81;
        let normal =
            ways.transpose() * weights * ways + SMatrix::<f64, 12, 12>::identity() / weight.powi(2);
        let right = normal.try_inverse().unwrap() * ways.transpose() * weights * missing;

        let mut touch =
            Touch::<f64, 12, 4, 12>::new(robot, feet, sensor_at_the_origin(), NOISE, 8.0, seconds);
        let strained = Strained {
            felt: Felt {
                turning: Vector3::zeros(),
                acceleration,
                joints: Joints {
                    positions: state.positions,
                    speeds: SVector::zeros(),
                },
                standing: [false; 4],
            },
            torques,
            planned: [true; 4],
        };
        let Touched { pushes, .. } = touch.step(&strained, Elapsed::seconds(0.0)).unwrap();
        for (k, right) in right.iter().enumerate() {
            let ours = pushes[k / 3][k % 3];
            assert!(
                (ours - right).abs() < 1e-6 * weight,
                "{ours} instead of {right}"
            );
        }
    }
}

fn sensor_at_the_origin() -> Inertial<f64> {
    Inertial {
        pose: Pose::origin(),
        ..four_legs::inertial()
    }
}

/// Somebody puts 2 kg on its back, a bit to the left. At first, that looks as if its feet pushed more than they should have to, and after some seconds, it knows about it.
#[test]
fn it_learns_what_it_carries() {
    let robot = four_legs::robot();
    let state = four_legs::standing::<f64>();
    let feet = four_legs::feet::<f64>(1.0);
    let (load, at) = (Vector3::z() * -20.0, Vector3::new(0.0, 0.05, 0.1));
    let on_base = robot.push(&state, None, &at, &load);
    // Three feet stand, and each carries what it has to.
    let stands = [0, 1, 2];
    let mut square = Matrix3::zeros();
    let moments = robot.forces(&state, &Whole::zeros());
    for (i, f) in stands.into_iter().enumerate() {
        let push = robot.push(&state, feet[f].link, &feet[f].at, &Vector3::z());
        square.set_column(i, &Vector3::new(1.0, push.turning.x, push.turning.y));
    }
    let shares = square
        .lu()
        .solve(&Vector3::new(
            moments.moving.z - on_base.moving.z,
            moments.turning.x - on_base.turning.x,
            moments.turning.y - on_base.turning.y,
        ))
        .unwrap();
    let mut torques = moments.joints;
    for (f, share) in stands.into_iter().zip(shares.iter()) {
        let push = Vector3::z() * *share;
        torques -= robot.push(&state, feet[f].link, &feet[f].at, &push).joints;
    }
    let strained = Strained {
        felt: Felt {
            turning: Vector3::zeros(),
            acceleration: Vector3::z() * 9.81,
            joints: Joints {
                positions: state.positions,
                speeds: SVector::zeros(),
            },
            standing: [false; 4],
        },
        torques,
        planned: [true, true, true, false],
    };
    let mut touch = four_legs::touch::<f64>();
    let off = |touched: &Touched<f64, 4>| {
        stands
            .into_iter()
            .zip(shares.iter())
            .map(|(f, share)| (touched.pushes[f].z - share).abs())
            .fold(touched.pushes[3].norm(), f64::max)
    };
    let first = off(&touch.step(&strained, Elapsed::seconds(0.0)).unwrap());
    let mut last = 0.0;
    for _ in 0..5000 {
        last = off(&touch.step(&strained, Elapsed::seconds(STEP)).unwrap());
    }
    println!("off by {first:.1} N at first, and by {last:.2} N later");
    assert!(first > 3.0 && last < 0.5, "{first} {last}");
}

/// Some pushes at all feet while the robot moves in any way. It feels these, but for less than 1 N.
#[test]
fn it_finds_any_pushes() {
    let (robot, feet) = (four_legs::robot(), four_legs::feet::<f64>(1.0));
    let mut sensor = four_legs::inertial();
    sensor.pose = Pose {
        place: Vector3::new(0.1, -0.2, 0.05),
        turn: UnitQuaternion::from_euler_angles(0.3, 1.0, -2.0),
    };
    let own = sensor.pose;
    let mut random = 7_u64;
    let mut some = |most: f64| {
        random = random.wrapping_mul(6_364_136_223_846_793_005) + 1;
        most * ((random >> 11) as f64 / (1_u64 << 52) as f64 - 1.0)
    };
    // So short that nothing else changes meanwhile.
    let short = 1e-7;
    // The less noise there is, too.
    let little = |noise: f64| noise * short / 0.002;
    sensor.turning_noise = little(sensor.turning_noise) * (short / 0.002).sqrt();
    sensor.acceleration_noise *= (short / 0.002).sqrt();
    let noise = Noise {
        speeds: little(NOISE.speeds),
        ..NOISE
    };
    for _ in 0..20 {
        let mut state = four_legs::standing::<f64>();
        state.pose.turn = UnitQuaternion::from_euler_angles(some(3.0), some(1.5), some(3.0));
        state.positions = state.positions.map(|x| x + some(0.3));
        state.speeds = Whole {
            moving: Vector3::from_fn(|_, _| some(2.0)),
            turning: Vector3::from_fn(|_, _| some(3.0)),
            joints: SVector::from_fn(|_, _| some(5.0)),
        };
        let torques = SVector::from_fn(|_, _| some(10.0));
        let pushes = feet.map(|_| Vector3::from_fn(|_, _| some(60.0)));
        let mut forces = Whole {
            joints: torques,
            ..Whole::zeros()
        };
        for (foot, push) in feet.iter().zip(&pushes) {
            forces = forces + robot.push(&state, foot.link, &foot.at, push);
        }
        let speeding = robot.accelerations(&state, &forces);

        let (turning, change) = (state.speeds.turning, speeding.turning);
        let around = change.cross(&own.place) + turning.cross(&turning.cross(&own.place));
        let base = state.pose.turn.inverse() * (speeding.moving + Vector3::z() * 9.81);
        let own = own.turn.inverse();
        let felt = |before: f64| Felt {
            turning: own * (turning - change * before),
            acceleration: own * (base + around),
            joints: Joints {
                positions: state.positions,
                speeds: state.speeds.joints - speeding.joints * before,
            },
            standing: [false; 4],
        };
        let mut touch = Touch::<f64, 12, 4, 12>::new(robot, feet, sensor, noise, 10.0, short);
        let strained = |before: f64| Strained {
            felt: felt(before),
            torques,
            planned: [true; 4],
        };
        let first = touch.step(&strained(short), Elapsed::seconds(0.0)).unwrap();
        let second = touch.step(&strained(0.0), Elapsed::seconds(short)).unwrap();
        for ((push, first), second) in pushes.iter().zip(&first.pushes).zip(&second.pushes) {
            // It takes the mean with what it felt before, and here, both count the same.
            let feels = state.pose.turn * (second * 2.0 - first);
            // It prefers small pushes a bit.
            assert!((feels - push).norm() < 1.0, "{feels} instead of {push}");
        }
    }
}

/// In doubt, it believes the plan.
#[test]
fn a_light_foot_stands_if_it_should() {
    let robot = four_legs::robot();
    let state = four_legs::standing::<f64>();
    let feet = four_legs::feet::<f64>(1.0);
    // Each foot carries 29 N.
    let push = Vector3::z() * robot.total_mass() * 9.81 / 4.0;
    let mut torques = robot.forces(&state, &Whole::zeros()).joints;
    for foot in &feet {
        torques -= robot.push(&state, foot.link, &foot.at, &push).joints;
    }
    for (light, planned, stands) in [
        (40.0, true, true),
        (40.0, false, false),
        (80.0, true, false),
        (15.0, false, true),
    ] {
        let mut sensor = four_legs::inertial();
        sensor.pose = Pose::origin();
        let mut touch = Touch::<f64, 12, 4, 12>::new(robot, feet, sensor, NOISE, light, 0.01);
        let strained = Strained {
            felt: Felt {
                turning: Vector3::zeros(),
                acceleration: Vector3::z() * 9.81,
                joints: Joints {
                    positions: state.positions,
                    speeds: SVector::zeros(),
                },
                standing: [false; 4],
            },
            torques,
            planned: [planned; 4],
        };
        let Touched { standing, .. } = touch.step(&strained, Elapsed::seconds(0.0)).unwrap();
        assert_eq!(standing, [stands; 4], "{light}");
    }
}
