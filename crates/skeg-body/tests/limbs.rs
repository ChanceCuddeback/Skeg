//! Limbs stay apart, and what [`Limbs`] says about them is true.

use core::array::from_fn;

use skeg::nalgebra::{Matrix3, Rotation3, SVector, UnitQuaternion, Vector3};
use skeg_body::{
    Aim, Base, Bound, Floating, Joint, Limb, Limbs, Link, Pose, State, Whole, WholeBody,
};

/// Two arms with three joints each on a trunk that floats freely, without gravity.
fn robot() -> Floating<f64, 6> {
    let round = |x: f64| Matrix3::from_diagonal_element(x);
    let base = Base {
        mass: 5.0,
        center: Vector3::zeros(),
        inertia: round(0.05),
    };
    let links = from_fn(|i| {
        let left = if i < 3 { 1.0 } else { -1.0 };
        let (place, turn) = match i % 3 {
            0 => (Vector3::new(0.0, 0.15 * left, 0.0), Rotation3::identity()),
            // It moves up and down.
            1 => (
                Vector3::new(0.05, 0.0, 0.0),
                Rotation3::from_axis_angle(&Vector3::x_axis(), 1.5),
            ),
            _ => (Vector3::new(0.25, 0.0, 0.0), Rotation3::identity()),
        };
        Link {
            parent: (i % 3 > 0).then(|| i - 1),
            joint: Joint::Hinge,
            place,
            turn,
            mass: 0.8,
            center: Vector3::new(0.12, 0.0, 0.0),
            inertia: round(0.004),
            rotor: 0.01,
        }
    });
    Floating::new(base, links)
        .unwrap()
        .with_gravity(Vector3::zeros())
}

const LINE: [Vector3<f64>; 2] = [Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.25, 0.0, 0.0)];

fn limb(link: Option<usize>, ends: [Vector3<f64>; 2], radius: f64) -> Limb<f64> {
    Limb { link, ends, radius }
}

/// Upper arms, lower arms and the trunk.
fn limbs(gap: f64) -> Limbs<f64, 5, 7> {
    let trunk = [Vector3::new(0.0, 0.0, -0.2), Vector3::new(0.0, 0.0, 0.2)];
    let shapes = [
        limb(Some(1), LINE, 0.04),
        limb(Some(2), LINE, 0.03),
        limb(Some(4), LINE, 0.04),
        limb(Some(5), LINE, 0.03),
        limb(None, trunk, 0.08),
    ];
    let pairs = [[0, 2], [0, 3], [1, 2], [1, 3], [0, 4], [1, 4], [3, 4]];
    Limbs::new(shapes, pairs, gap, 20.0)
}

struct Random(u64);

impl Random {
    /// Between `-most` and `most`.
    fn next(&mut self, most: f64) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005) + 1;
        most * ((self.0 >> 11) as f64 / (1_u64 << 52) as f64 - 1.0)
    }

    fn whole(&mut self, most: f64) -> Whole<f64, 6> {
        Whole {
            moving: Vector3::from_fn(|_, _| self.next(most)),
            turning: Vector3::from_fn(|_, _| self.next(most)),
            joints: SVector::from_fn(|_, _| self.next(most)),
        }
    }

    fn state(&mut self) -> State<f64, 6> {
        State {
            pose: Pose {
                place: Vector3::from_fn(|_, _| self.next(1.0)),
                turn: UnitQuaternion::from_scaled_axis(Vector3::from_fn(|_, _| self.next(2.0))),
            },
            positions: SVector::from_fn(|_, _| self.next(1.2)),
            speeds: self.whole(2.0),
        }
    }
}

/// Where the robot is a short time later, or before.
fn later(state: &State<f64, 6>, speeding: &Whole<f64, 6>, time: f64) -> State<f64, 6> {
    let speeds = &state.speeds;
    let half = time * time / 2.0;
    // The axes in which the base turns turn with it. For so short times, this is enough.
    let turned = speeds.turning * time + speeding.turning * half;
    State {
        pose: Pose {
            place: state.pose.place + speeds.moving * time + speeding.moving * half,
            turn: state.pose.turn * UnitQuaternion::from_scaled_axis(turned),
        },
        positions: state.positions + speeds.joints * time + speeding.joints * half,
        speeds: *speeds,
    }
}

#[test]
fn it_knows_how_a_gap_changes() {
    let robot = robot();
    let mut random = Random(5);
    // Between balls, only their middles matter, so there it has to be exact but for how they move across.
    let balls = Limbs::new(
        [
            limb(Some(2), [LINE[1]; 2], 0.03),
            limb(Some(5), [LINE[1]; 2], 0.05),
            limb(None, [Vector3::new(0.1, 0.0, 0.0); 2], 0.01),
        ],
        [[0, 1], [0, 2], [2, 1]],
        0.02,
        20.0,
    );
    let short = 1e-4;
    for _ in 0..50 {
        let (state, speeding) = (random.state(), random.whole(5.0));
        let gaps = |time: f64| {
            let mut gaps = [0.0; 3];
            for near in balls.urgent::<6, 3>(&robot, &later(&state, &speeding, time)) {
                let near = near.unwrap();
                gaps[near.pair] = near.gap;
            }
            gaps
        };
        let [before, now, after] = [-short, 0.0, short].map(gaps);
        let urgent = balls.urgent::<6, 3>(&robot, &state).map(Option::unwrap);
        // The most urgent first.
        assert!(
            urgent
                .windows(2)
                .all(|two| two[0].gap + two[0].speed * 0.1 <= two[1].gap + two[1].speed * 0.1)
        );
        let bounds = balls.bounds::<6, 3>(&robot, &state).map(Option::unwrap);
        for (near, bound) in urgent.iter().zip(&bounds) {
            let pair = near.pair;
            let speed = (after[pair] - before[pair]) / (2.0 * short);
            assert!((near.speed - speed).abs() < 1e-5);
            let changes = (after[pair] - 2.0 * now[pair] + before[pair]) / (short * short);
            // How fast they move across it.
            let ends = [[2, 5], [2, 9], [9, 5]][pair];
            let moves = ends.map(|link| {
                let (link, at) = if link == 9 {
                    (None, Vector3::new(0.1, 0.0, 0.0))
                } else {
                    (Some(link), LINE[1])
                };
                robot.moving_point(&state, link, &at).1
            });
            let across = (moves[0] - moves[1]).cross(&near.way).norm_squared();
            let radii = [0.08, 0.04, 0.06][pair];
            let along = &bound.along;
            let is = along.joints.dot(&speeding.joints)
                + along.moving.dot(&speeding.moving)
                + along.turning.dot(&speeding.turning);
            // How the bound comes about, backwards.
            let anyway = -bound.least - 40.0 * near.speed - 400.0 * (near.gap - 0.02);
            let expected = is + anyway + across / (near.gap + radii);
            assert!(
                (changes - expected).abs() < 1e-3 * (1.0 + changes.abs()),
                "{changes} instead of {expected}"
            );
        }
    }
}

/// Moves the joints to a place where the arms would be in each other, and tells the smallest gap on the way and the last one.
fn claps(target: &SVector<f64, 6>, gap: f64, is_careful: bool) -> [f64; 2] {
    let robot = robot();
    let control = WholeBody::<f64, 6, 0, 6, 6, 12>::new(robot, [], SVector::repeat(40.0));
    let limbs = limbs(gap);
    let mut state = State {
        pose: Pose::origin(),
        positions: SVector::from([0.9, 0.0, 0.0, -0.9, 0.0, 0.0]),
        speeds: Whole::zeros(),
    };
    let (mut least, mut last) = (f64::INFINITY, 0.0);
    for _ in 0..1500 {
        let speeds = &state.speeds;
        let aim = Aim {
            accelerations: Whole {
                moving: speeds.moving * -10.0,
                turning: speeds.turning * -10.0,
                joints: (target - state.positions) * 100.0 - speeds.joints * 20.0,
            },
            feet: [],
        };
        let bounds = limbs.bounds::<6, 4>(&robot, &state);
        let effort = if is_careful {
            control.step_within::<4, 16>(&state, &aim, &bounds)
        } else {
            control.step(&state, &aim)
        };
        let forces = Whole {
            joints: effort.unwrap().torques,
            ..Whole::zeros()
        };
        state = robot.step(&state, &forces, 0.002);
        let nearest = limbs.urgent::<6, 7>(&robot, &state).into_iter().flatten();
        last = nearest.map(|near| near.gap).fold(f64::INFINITY, f64::min);
        least = least.min(last);
    }
    [least, last]
}

#[test]
fn arms_stop_before_they_hit_each_other() {
    for target in [
        // Its hands meet in front of it, one arm goes across the other one, and one arm into the trunk.
        [-0.6, 0.0, 0.0, 0.6, 0.0, 0.0],
        [-1.2, 0.1, 0.0, 0.5, -0.1, 0.0],
        [-0.9, 0.0, 2.6, -0.9, 0.0, 0.0],
    ] {
        let target = SVector::from(target);
        let [careless, _] = claps(&target, 0.01, false);
        let [careful, last] = claps(&target, 0.01, true);
        println!(
            "{careless:.3} m without bounds, and {careful:.4} m with them, at last {last:.4} m"
        );
        assert!(careless < 0.0);
        // It gets as close as it may, and not closer.
        assert!(careful > 0.009 && last < 0.012);
    }
}

#[test]
fn if_there_is_nothing_to_hit_nothing_changes() {
    let robot = robot();
    let control = WholeBody::<f64, 6, 0, 6, 6, 12>::new(robot, [], SVector::repeat(40.0));
    let mut random = Random(8);
    let (state, wanted) = (random.state(), random.whole(5.0));
    let aim = Aim {
        accelerations: wanted,
        feet: [],
    };
    let alone = control.step(&state, &aim).unwrap();
    let far = Bound {
        along: random.whole(1.0),
        least: -1e6,
    };
    let within = control
        .step_within::<2, 14>(&state, &aim, &[None, Some(far)])
        .unwrap();
    assert!((within.torques - alone.torques).amax() < 1e-9);
    // Nonsense in a bound is nonsense.
    let wrong = Bound {
        least: f64::NAN,
        ..far
    };
    assert_eq!(
        control.step_within::<1, 13>(&state, &aim, &[Some(wrong)]),
        None
    );
    // There are only 7 pairs.
    let found = limbs(0.0).urgent::<6, 9>(&robot, &state);
    assert_eq!(found.iter().flatten().count(), 7);
    let mut pairs = found.map(|near| near.map(|near| near.pair));
    pairs.sort_unstable();
    assert_eq!(pairs[2..], from_fn::<_, 7, _>(Some));
}
