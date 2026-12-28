//! What a robot works out about its own motion, where the truth is known exactly.

mod common;

use core::array::from_fn;

use common::Largest;
use skeg::{
    Controller, Elapsed,
    manifold::Manifold,
    nalgebra::{Matrix3, Rotation3, SMatrix, SVector, UnitQuaternion, Vector3},
};
use skeg_body::{Base, Felt, Floating, Foot, Inertial, Joint, Joints, Link, Moving, Pose, Sense};

const STEP: f64 = 0.004;
const FEET: usize = 3;

/// Noise that is the same every time, with a normal distribution.
struct Random(u64);

impl Random {
    fn normal(&mut self) -> f64 {
        let mut sum = -6.0;
        for _ in 0..12 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            sum += (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
        }
        sum
    }

    fn vector(&mut self, sigma: f64) -> Vector3<f64> {
        Vector3::from_fn(|_, _| sigma * self.normal())
    }
}

/// The feet are balls.
const RADIUS: f64 = 0.04;

/// Each foot is at the end of three sliders along x, y and z, so they say directly where it is from the base. And a hinge turns it about y.
fn robot() -> (Floating<f64, 12>, [Foot<f64>; FEET]) {
    let base = Base {
        mass: 1.0,
        center: Vector3::zeros(),
        inertia: Matrix3::identity(),
    };
    let along =
        |i: usize| Rotation3::rotation_between(&Vector3::z(), &Vector3::ith(i, 1.0)).unwrap();
    let links = from_fn(|i| Link {
        parent: (i % 4 > 0).then(|| i - 1),
        joint: if i % 4 == 3 {
            Joint::Hinge
        } else {
            Joint::Slider
        },
        place: Vector3::zeros(),
        turn: match i % 4 {
            0 => along(0),
            // It is turned like the base before that.
            3 => along(1),
            axis => along(axis - 1).inverse() * along(axis),
        },
        mass: 0.1,
        center: Vector3::zeros(),
        inertia: Matrix3::zeros(),
        rotor: 0.0,
    });
    let feet = from_fn(|f| Foot {
        link: Some(4 * f + 3),
        at: Vector3::zeros(),
        friction: 1.0,
        strongest: 1.0,
    });
    (Floating::new(base, links).unwrap(), feet)
}

fn inertial() -> Inertial<f64> {
    Inertial {
        pose: Pose {
            place: Vector3::new(0.1, -0.05, 0.03),
            turn: UnitQuaternion::from_euler_angles(0.4, -0.3, 2.0),
        },
        turning_noise: 1e-3,
        acceleration_noise: 1e-2,
        offset: 0.02,
        drift: 1e-4,
    }
}

const SLIP: f64 = 0.05;

/// The angle of the hinge of a foot, and how fast it turns.
fn hinge(foot: usize, time: f64) -> [f64; 2] {
    let rate = 4.0 + foot as f64;
    // It starts slowly, from 0.5 s to 1.5 s.
    let start = (time - 0.5).clamp(0.0, 1.0);
    let starts = f64::from(u8::from(start > 0.0 && start < 1.0));
    [
        start * (rate * time).sin(),
        start * rate * (rate * time).cos() + starts * (rate * time).sin(),
    ]
}

/// Where the base is at a time, how fast it is, how that changes, and how fast it turns about its own axes, and how that changes.
fn truth(time: f64) -> [Vector3<f64>; 5] {
    // It rests at first.
    let start = |time: f64| 1.0 - (-time * time * 4.0).exp();
    let wave = |sizes: [f64; 3], rates: [f64; 3]| {
        move |time: f64| Vector3::from_fn(|i, _| start(time) * sizes[i] * (rates[i] * time).sin())
    };
    let place = wave([0.1, 0.08, 0.05], [2.0, 3.1, 4.3]);
    let turning = wave([0.8, 0.6, 0.5], [2.7, 3.7, 1.9]);
    let h = 1e-4;
    [
        place(time) + Vector3::new(0.0, 0.0, 0.5),
        (place(time + h) - place(time - h)) / (2.0 * h),
        (place(time + h) - place(time) * 2.0 + place(time - h)) / (h * h),
        turning(time),
        (turning(time + h) - turning(time - h)) / (2.0 * h),
    ]
}

/// How fast the middle of a ball moves that rolls on the ground, in the axes of the room.
fn rolls(
    turn: &UnitQuaternion<f64>,
    turning: &Vector3<f64>,
    foot: usize,
    time: f64,
) -> Vector3<f64> {
    let all = turning + Vector3::y() * hinge(foot, time)[1];
    (turn * all).cross(&Vector3::new(0.0, 0.0, RADIUS))
}

struct Compared {
    /// The mean of `error' · covariance⁻¹ · error`. It should be the number of errors, 9.
    surprise: f64,
    /// At the end: how far it is off in the place, in the speed and in what is up.
    place: f64,
    speed: f64,
    up: f64,
    /// And in the offset of the gyroscope.
    offset: f64,
}

/// `noise` 1 is as the filter expects. Two of the three feet stand at any time, and one goes somewhere else every 0.3 s.
fn compare(seed: u64, noise: f64, seconds: f64) -> Compared {
    let ((robot, feet), sensor) = (robot(), inertial());
    let mut random = Random(seed);
    let offset = random.vector(sensor.offset * noise);
    let mut sense = Sense::new(robot, feet, sensor, SLIP).with_round_feet(RADIUS);
    let mut turn = UnitQuaternion::<f64>::identity();
    let mut places = [
        Vector3::new(0.3, 0.2, RADIUS),
        Vector3::new(0.3, -0.2, RADIUS),
        Vector3::new(-0.3, 0.0, RADIUS),
    ];
    let (mut surprise, mut count) = (0.0, 0.0);
    let mut last = None;
    let steps = (seconds / STEP) as usize;
    for k in 0..=steps {
        let time = k as f64 * STEP;
        // The sensors see the mean over the last step, or about what is in its middle.
        let middle = (time - STEP / 2.0).max(0.0);
        let [_, _, change, turning, turning_change] = truth(middle);
        if k > 0 {
            for part in 0..20 {
                let time = time - STEP + (f64::from(part) + 0.5) * STEP / 20.0;
                let [.., turning, _] = truth(time);
                for (f, place) in places.iter_mut().enumerate() {
                    *place += rolls(&turn, &turning, f, time) * STEP / 20.0;
                }
                turn *= UnitQuaternion::from_scaled_axis(turning * STEP / 20.0);
            }
        }
        let half = turn * UnitQuaternion::from_scaled_axis(turning * (-STEP / 2.0));
        let own = sensor.pose.turn.inverse();
        let arm = sensor.pose.place;
        let here =
            change + half * (turning_change.cross(&arm) + turning.cross(&turning.cross(&arm)));
        let white = noise / STEP.sqrt();
        let felt_turning = own * turning + offset + random.vector(sensor.turning_noise * white);
        let acceleration = own * (half.inverse() * (here + Vector3::z() * 9.81))
            + random.vector(sensor.acceleration_noise * white);

        // One foot is in the air and comes down somewhere else.
        let (round, swings) = (k / 75, k / 75 % 3);
        if k % 75 == 74 && k > 75 {
            places[swings] += Vector3::new(
                0.05 * (round as f64).sin(),
                0.05 * (round as f64).cos(),
                0.0,
            );
        }
        let [place, speed, _, now, _] = truth(time);
        let legs: [[Vector3<f64>; 2]; FEET] = from_fn(|f| {
            let from = turn.inverse() * (places[f] - place);
            let own = rolls(&turn, &now, f, time);
            let moves = turn.inverse() * (own - speed) - now.cross(&from);
            [from, moves + random.vector(SLIP * noise)]
        });
        let felt = Felt {
            turning: if k == 0 { offset } else { felt_turning },
            acceleration,
            joints: Joints {
                positions: SVector::from_fn(|i, _| match i % 4 {
                    3 => hinge(i / 4, time)[0],
                    axis => legs[i / 4][0][axis],
                }),
                speeds: SVector::from_fn(|i, _| match i % 4 {
                    3 => hinge(i / 4, time)[1],
                    axis => legs[i / 4][1][axis],
                }),
            },
            standing: from_fn(|f| f != swings || k < 75),
        };
        let time = if k == 0 { 0.0 } else { STEP };
        let state = sense.step(&felt, Elapsed::seconds(time)).unwrap();
        let sees = turn * sensor.pose.turn;
        let known = sense.estimate().unwrap();
        let right = Moving {
            turn: sees,
            speed: speed + turn * now.cross(&arm),
            offset,
        };
        let error: SVector<f64, 9> = right.minus(&known.mean);
        // Nobody can see which way it looks, so that is not counted at the start, where it is exact by definition.
        if k > 250 {
            surprise += error.dot(&known.covariance.cholesky().unwrap().solve(&error));
            count += 1.0;
        }
        last = Some((state, place, speed, turn, known.mean.offset - offset));
    }
    let (state, place, speed, turn, offset) = last.unwrap();
    Compared {
        surprise: surprise / count,
        place: (state.pose.place - place).norm(),
        speed: (state.speeds.moving - speed).norm(),
        up: (state.pose.turn.inverse() * Vector3::z()).angle(&(turn.inverse() * Vector3::z())),
        offset: offset.norm(),
    }
}

#[test]
fn without_noise_it_knows_everything() {
    let Compared {
        place,
        speed,
        up,
        offset,
        ..
    } = compare(1, 0.0, 20.0);
    println!("off by {place:.1e} m, {speed:.1e} m/s, {up:.1e} rad and {offset:.1e} rad/s");
    // The gyroscope says how it turned on average over the last step, and the joints how they move now. That costs a few mm/s.
    assert!(place < 5e-3 && speed < 5e-3 && up < 1e-3 && offset < 1e-3);
}

/// If the noise is as it expects, it knows how wrong it is.
#[test]
fn it_is_as_sure_as_it_should_be() {
    let runs: Vec<Compared> = (0..20).map(|seed| compare(100 + seed, 1.0, 20.0)).collect();
    let mean = |part: fn(&Compared) -> f64| runs.iter().map(part).sum::<f64>() / runs.len() as f64;
    let (surprise, place) = (mean(|run| run.surprise), mean(|run| run.place));
    let (speed, up, offset) = (
        mean(|run| run.speed),
        mean(|run| run.up),
        mean(|run| run.offset),
    );
    println!(
        "surprise {surprise:.2} of 9, off by {place:.3} m, {speed:.4} m/s, {up:.4} rad and {offset:.1e} rad/s"
    );
    assert!((surprise - 9.0).abs() < 2.0, "{surprise}");
    assert!(place < 0.1 && speed < 0.02 && up < 0.01 && offset < 3e-3);
}

/// Slopes that the filter works out by hand, against small steps.
#[test]
fn steps_of_a_motion_keep_the_laws() {
    let mut random = Random(5);
    for _ in 0..50 {
        let mut some = || Moving {
            turn: UnitQuaternion::from_scaled_axis(random.vector(0.5)),
            speed: random.vector(1.0),
            offset: random.vector(0.1),
        };
        let (x, y, z) = (some(), some(), some());
        let step: SVector<f64, 9> = y.minus(&x);
        assert!(y.minus(&x.plus(&step)).largest() < 1e-9);
        let error: SVector<f64, 9> = z.minus(&x) * 1e-6;
        let left = x.plus(&error).plus(&step);
        let transport: SMatrix<f64, 9, 9> = x.transport(&step);
        let right = x.plus(&step).plus(&(transport * error));
        assert!(left.minus(&right).largest() < 1e-9);
    }
}
