//! What a robot works out about its own motion, where the truth is known exactly.

mod common;

use core::{array::from_fn, f64::consts::PI};

use common::Largest;
use skeg::{
    Controller, Elapsed,
    manifold::Manifold,
    nalgebra::{Matrix3, Rotation3, SMatrix, SVector, UnitQuaternion, Vector3},
};
use skeg_body::{
    Base, Felt, Floating, Foot, Inertial, Joint, Joints, Link, Moving, Pose, Sense, Sight,
};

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

/// What the feet do and say.
#[derive(Clone, Copy, PartialEq)]
enum Feet {
    Honest,
    /// The one that is not used slides at 1 m/s, and says that it stands.
    Slide,
    /// None of them touches anything for the last 0.4 s.
    Fly,
}

/// `noise` 1 is as the filter expects. Two of the three feet stand at any time, and one goes somewhere else every 0.3 s.
fn compare(seed: u64, noise: f64, seconds: f64, all: Feet) -> Compared {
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
        // There and back, so that it does not get too far away.
        let slides = if round % 6 < 3 { 1.0 } else { -1.0 };
        if all == Feet::Honest && k % 75 == 74 && k > 75 {
            places[swings] += Vector3::new(
                0.05 * (round as f64).sin(),
                0.05 * (round as f64).cos(),
                0.0,
            );
        }
        if all == Feet::Slide && k >= 75 {
            places[swings].x += slides * STEP;
        }
        let [place, speed, _, now, _] = truth(time);
        let legs: [[Vector3<f64>; 2]; FEET] = from_fn(|f| {
            let from = turn.inverse() * (places[f] - place);
            let mut own = rolls(&turn, &now, f, time);
            if all == Feet::Slide && f == swings && k >= 75 {
                own.x += slides;
            }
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
            standing: from_fn(|f| match all {
                Feet::Honest => f != swings || k < 75,
                Feet::Slide => true,
                Feet::Fly => k + 100 < steps,
            }),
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
    } = compare(1, 0.0, 20.0, Feet::Honest);
    println!("off by {place:.1e} m, {speed:.1e} m/s, {up:.1e} rad and {offset:.1e} rad/s");
    // The gyroscope says how it turned on average over the last step, and the joints how they move now. That costs a few mm/s.
    assert!(place < 5e-3 && speed < 5e-3 && up < 1e-3 && offset < 1e-3);
}

#[test]
fn a_foot_that_slides_does_not_count() {
    let off = compare(1, 0.0, 10.0, Feet::Slide);
    println!("off by {:.1e} m, {:.1e} m/s", off.place, off.speed);
    assert!(off.place < 5e-3 && off.speed < 5e-3 && off.up < 1e-3);
}

#[test]
fn in_the_air_it_goes_on() {
    let off = compare(1, 0.0, 10.0, Feet::Fly);
    println!("off by {:.1e} m, {:.1e} m/s", off.place, off.speed);
    assert!(off.place < 5e-3 && off.speed < 5e-3 && off.up < 1e-3);
}

/// At rest, with the base turned like this.
fn rests(
    turn: &UnitQuaternion<f64>,
    robot: &Floating<f64, 12>,
    feet: &[Foot<f64>; FEET],
) -> Felt<f64, 12, FEET> {
    let up = turn.inverse() * Vector3::z();
    let feet = feet.map(|foot| foot.link.unwrap());
    let mut positions = SVector::<f64, 12>::zeros();
    for (f, link) in feet.iter().enumerate() {
        // All at the same height below the base.
        let to_side = Vector3::new([0.3, 0.3, -0.3][f], [0.2, -0.2, 0.0][f], 0.0);
        let place = turn.inverse() * to_side - up * 0.4;
        positions.fixed_rows_mut::<3>(link - 3).copy_from(&place);
        assert!((robot.tree().point(&positions, *link, &Vector3::zeros()) - place).amax() < 1e-12);
    }
    Felt {
        turning: Vector3::zeros(),
        acceleration: inertial().pose.turn.inverse() * up * 9.81,
        joints: Joints {
            positions,
            speeds: SVector::zeros(),
        },
        standing: [true; FEET],
    }
}

/// And it stays right for hours: rounding does not make its turn longer or shorter.
#[test]
fn it_starts_crooked_and_stays_so() {
    let (robot, feet) = robot();
    let turn = UnitQuaternion::from_euler_angles(0.3, -0.2, 0.0);
    let felt = rests(&turn, &robot, &feet);
    let mut sense = Sense::new(robot, feet, inertial(), SLIP).with_round_feet(RADIUS);
    let first = sense.step(&felt, Elapsed::seconds(0.0)).unwrap();
    let off = (first.pose.turn.inverse() * Vector3::z()).angle(&(turn.inverse() * Vector3::z()));
    assert!(off < 1e-7, "{off}");
    assert!((first.pose.place - Vector3::new(0.0, 0.0, 0.4 + RADIUS)).amax() < 1e-12);

    let feet = feet.map(|foot| Foot {
        link: foot.link,
        at: foot.at.cast::<f32>(),
        friction: 1.0,
        strongest: 1.0,
    });
    let sensor = inertial();
    let sensor = Inertial {
        pose: sensor.pose.cast(),
        turning_noise: 1e-3,
        acceleration_noise: 1e-2,
        offset: 0.02,
        drift: 1e-4,
    };
    let mut sense = Sense::new(robot.cast(), feet, sensor, 0.05).with_round_feet(0.04);
    let felt = Felt {
        turning: Vector3::new(1e-3, -2e-3, 3e-3),
        acceleration: felt.acceleration.cast(),
        joints: Joints {
            positions: felt.joints.positions.cast(),
            speeds: SVector::zeros(),
        },
        standing: [true; FEET],
    };
    let mut last = sense.step(&felt, Elapsed::START).unwrap();
    for _ in 0..30_000 {
        last = sense.step(&felt, Elapsed::seconds(0.002)).unwrap();
    }
    assert!((last.pose.turn.coords.norm() - 1.0).abs() < 1e-6);
    let off =
        (last.pose.turn.inverse() * Vector3::z()).angle(&(turn.inverse() * Vector3::z()).cast());
    // It found that its gyroscope is wrong by that, except about the direction of up, where nothing tells it.
    assert!(
        off < 2e-3 && last.speeds.moving.norm() < 1e-3,
        "{off} {last:?}"
    );
}

/// It starts at the origin and looks along x. If somebody sees that this is wrong, it believes that bit by bit.
#[test]
fn it_believes_what_somebody_sees() {
    let (robot, feet) = robot();
    let turn = UnitQuaternion::from_euler_angles(0.2, -0.1, 0.0);
    let felt = rests(&turn, &robot, &feet);
    let mut sense = Sense::new(robot, feet, inertial(), SLIP).with_round_feet(RADIUS);
    let mut random = Random(3);
    let (place, heading) = (Vector3::new(1.0, -2.0, 0.3), 2.5);
    let nothing = Sight {
        place: None,
        heading: None,
    };
    assert!(sense.see(&nothing) && sense.estimate().is_none());
    let mut state = sense.step(&felt, Elapsed::seconds(0.0)).unwrap();
    let mut worst = 0.0_f64;
    for k in 0..15_000 {
        state = sense.step(&felt, Elapsed::seconds(STEP)).unwrap();
        // The feet do not know anything about the room, so they must not pull it back. Between two sights, it stays where it is.
        if k % 25 == 0 {
            let sight = Sight {
                place: Some((place + random.vector(0.05), 0.05)),
                heading: Some((heading + 0.1 * random.normal() - 2.0 * PI, 0.1)),
            };
            let before = state;
            assert!(sense.see(&sight));
            state = sense.step(&felt, Elapsed::seconds(STEP)).unwrap();
            if k > 10_000 {
                worst = worst.max((state.pose.place - place).norm());
                assert!((state.pose.place - before.pose.place).norm() < 0.04);
            }
        }
        assert!(
            state.speeds.moving.norm() < 0.02,
            "{k} {}",
            state.speeds.moving
        );
    }
    let ahead = state.pose.turn * Vector3::x();
    let off = ahead.y.atan2(ahead.x) - heading;
    println!(
        "off by {worst:.3} m and {off:.3} rad, although each sight is off by 0.05 m and 0.1 rad"
    );
    assert!(worst < 0.05 && off.abs() < 0.05);
    // What is up did not change.
    let up = (state.pose.turn.inverse() * Vector3::z()).angle(&(turn.inverse() * Vector3::z()));
    assert!(up < 1e-2, "{up}");

    // If only the heading changes, it stays where it is.
    let sight = Sight {
        place: None,
        heading: Some((heading + 1.0, 0.01)),
    };
    assert!(sense.see(&sight));
    let turned = sense.step(&felt, Elapsed::seconds(STEP)).unwrap();
    assert!((turned.pose.place - state.pose.place).norm() < 0.01);
    assert!((turned.pose.turn * Vector3::x()).angle(&ahead) > 0.2);

    let before = sense.state();
    for wrong in [
        Sight {
            place: Some((Vector3::new(f64::NAN, 0.0, 0.0), 1.0)),
            ..nothing
        },
        Sight {
            place: Some((place, 0.0)),
            ..nothing
        },
        Sight {
            heading: Some((0.0, f64::INFINITY)),
            ..nothing
        },
        Sight {
            heading: Some((f64::NAN, 1.0)),
            ..nothing
        },
    ] {
        assert!(!sense.see(&wrong));
    }
    assert_eq!(sense.state(), before);
}

#[test]
fn nonsense_changes_nothing() {
    let (robot, feet) = robot();
    let felt = rests(&UnitQuaternion::identity(), &robot, &feet);
    let mut sense = Sense::new(robot, feet, inertial(), SLIP);
    let step = Elapsed::seconds(STEP);
    sense.step(&felt, step).unwrap();
    let before = sense.state();
    for nonsense in [f64::NAN, f64::INFINITY] {
        for part in 0..4 {
            let mut wrong = felt;
            match part {
                0 => wrong.turning.x = nonsense,
                1 => wrong.acceleration.y = nonsense,
                2 => wrong.joints.positions[4] = nonsense,
                _ => wrong.joints.speeds[7] = nonsense,
            }
            assert_eq!(sense.step(&wrong, step), None);
        }
        assert_eq!(sense.step(&felt, Elapsed::seconds(nonsense)), None);
    }
    assert_eq!(sense.step(&felt, Elapsed::seconds(-1.0)), None);
    // So large that the numbers overflow on the way.
    let mut wrong = felt;
    wrong.acceleration.x = 1e308;
    assert_eq!(sense.step(&wrong, Elapsed::seconds(1e3)), None);
    assert_eq!(sense.state(), before);
    // What it remembers is all that matters.
    let next = sense.step(&felt, step);
    sense.restore(before);
    assert_eq!(sense.step(&felt, step), next);
}

/// If the noise is as it expects, it knows how wrong it is.
#[test]
fn it_is_as_sure_as_it_should_be() {
    let runs: Vec<Compared> = (0..20)
        .map(|seed| compare(100 + seed, 1.0, 20.0, Feet::Honest))
        .collect();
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
        let mut carried = SMatrix::<f64, 9, 2>::from_fn(|_, _| random.normal());
        let expected = transport * carried;
        x.carry(&step, &mut carried);
        assert!((carried - expected).amax() < 1e-12);
    }
}

/// The accelerometer feels a push that no foot moves with, such as if all of them slide. The feet correct the speed by just as much, and say so.
#[test]
fn it_says_how_much_its_feet_correct() {
    let ((robot, feet), sensor) = (robot(), inertial());
    for pushed in [0.0, 0.5] {
        let mut sense = Sense::new(robot, feet, sensor, SLIP);
        let felt = |pushed: f64| Felt {
            turning: Vector3::zeros(),
            acceleration: sensor.pose.turn.inverse() * Vector3::new(pushed, 0.0, 9.81),
            joints: Joints {
                positions: SVector::zeros(),
                speeds: SVector::zeros(),
            },
            standing: [true; FEET],
        };
        let mut before = Vector3::zeros();
        for _ in 0..1000 {
            before = sense
                .step(&felt(0.0), Elapsed::seconds(STEP))
                .unwrap()
                .speeds
                .moving;
        }
        let (mut sum, mut after) = (Vector3::zeros(), before);
        for _ in 0..25 {
            let state = sense.step(&felt(pushed), Elapsed::seconds(STEP)).unwrap();
            after = state.speeds.moving;
            sum += sense.corrected();
        }
        // What it was pushed, and what its feet took away from that.
        let expected = after - before - Vector3::x() * pushed * 25.0 * STEP;
        println!("{sum:.5?} instead of {expected:.5?}");
        assert!((sum - expected).norm() < 2e-3);
        assert!(pushed == 0.0 && sum.norm() < 1e-9 || sum.x < -0.01);
    }
}
