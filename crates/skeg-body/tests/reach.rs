//! Putting a part of a robot somewhere: rows for `WholeBody`, and postures.

mod common;
mod robots;

use core::f64::consts::PI;

use common::{Answers, Largest, link, vector};
use robots::{POINT, each, off};
use skeg::{
    manifold::Manifold,
    nalgebra::{Matrix3, Rotation3, SVector, UnitQuaternion, Vector3},
    real::{Real, real},
};
use skeg_body::{
    Aim, Base, Bound, Floating, Foot, Joint, Limb, Limbs, Link, Pose, Posture, Pull, Reach, Sought,
    State, Step, Tree, Weights, Whole, WholeBody,
};

fn floating() -> Answers {
    Answers::read(include_str!("reference/floating.txt"))
}

fn dot<const N: usize>(a: &Whole<f64, N>, b: &Whole<f64, N>) -> f64 {
    a.moving.dot(&b.moving) + a.turning.dot(&b.turning) + a.joints.dot(&b.joints)
}

/// A step of a state as a motion, for the first half of it.
fn as_whole<const N: usize, const D: usize>(step: &SVector<f64, D>) -> Whole<f64, N> {
    Whole {
        moving: step.fixed_rows::<3>(0).into_owned(),
        turning: step.fixed_rows::<3>(3).into_owned(),
        joints: step.fixed_rows::<N>(6).into_owned(),
    }
}

/// A tool that is not in the middle of its link.
fn hand(link: usize) -> Reach<f64> {
    Reach {
        link: Some(link),
        at: Pose {
            place: POINT,
            turn: UnitQuaternion::from_euler_angles(0.4, -1.0, 2.0),
        },
        weights: [2.0, 0.5],
    }
}

/// The rows of a `Reach` say how the hand moves for each way in which the robot can.
#[test]
fn rows_say_how_a_hand_moves() {
    each::<12>(&floating(), |case, _| {
        let (robot, state) = (&case.robot, &case.state);
        let hand = hand(11);
        let here = hand.pose(robot, state);
        // It is where it should be, so nothing is missing.
        let rows = hand.steps(robot, state, &here).map(Option::unwrap);
        assert!(rows.iter().all(|row| row.by.abs() < 1e-12));
        assert!((rows[0].weight - 2.0).abs() < 1e-15 && (rows[5].weight - 0.5).abs() < 1e-15);
        for i in 0..18 {
            let mut step = SVector::<f64, 36>::zeros();
            step[i] = 1e-6;
            let [more, less] = [step, -step].map(|step| {
                let there: SVector<f64, 6> = hand.pose(robot, &state.plus(&step)).minus(&here);
                there
            });
            let moved = (more - less) / 2e-6;
            for (row, moved) in rows.iter().zip(&moved) {
                let ours = dot(&row.along, &as_whole(&step)) / 1e-6;
                assert!((ours - moved).abs() < 1e-7, "{i}: {ours} {moved}");
            }
        }
    });
}

/// How fast the hand moves and turns changes as the rows say, also if everything already moves.
#[test]
fn rows_say_how_a_hand_speeds_up() {
    each::<12>(&floating(), |case, _| {
        let (robot, state) = (&case.robot, &case.state);
        let hand = hand(11);
        let pose = hand.pose(robot, state);
        let speeds = hand.speeds(robot, state);
        // It wants just what it does, but some acceleration comes by itself. That has to be taken back.
        let sought = Sought {
            pose,
            moving: speeds[0],
            turning: speeds[1],
        };
        let rows = hand.pulls(robot, state, &sought, 100.0).map(Option::unwrap);
        // Along any motion, what comes by itself is the change of the speeds without accelerations.
        let later = |dt: f64| {
            let mut later = *state;
            later.pose = state
                .pose
                .moved(&state.speeds.moving, &state.speeds.turning, dt);
            later.positions += state.speeds.joints * dt;
            hand.speeds(robot, &later)
        };
        let (more, less) = (later(1e-5), later(-1e-5));
        for i in 0..6 {
            let change = (more[i / 3][i % 3] - less[i / 3][i % 3]) / 2e-5;
            let size = 1.0 + change.abs();
            assert!(
                (rows[i].by + change).abs() < 1e-6 * size,
                "{i}: {} {change}",
                rows[i].by
            );
        }
        // Too low and too slow: a spring and a damper.
        let mut higher = sought;
        higher.pose.place.z += 0.1;
        higher.moving.z += 0.2;
        let up = hand.pulls(robot, state, &higher, 100.0)[2].unwrap();
        assert!((up.by - rows[2].by - (0.1 * 100.0 + 0.2 * 20.0)).abs() < 1e-9);
    });
}

#[test]
fn a_direction_without_weight_is_not_there() {
    each::<3>(&floating(), |case, _| {
        let hand = Reach {
            weights: [1.0, 0.0],
            ..hand(2)
        };
        let here = hand.pose(&case.robot, &case.state);
        let rows = hand.steps(&case.robot, &case.state, &here);
        assert_eq!(
            rows.map(|row| row.is_some()),
            [true, true, true, false, false, false]
        );
    });
}

type Control = WholeBody<f64, 12, 1, 15, 9, 29>;

fn control(robot: &Floating<f64, 12>, joints: f64) -> Control {
    let foot = Foot {
        link: None,
        at: Vector3::new(0.0, 0.0, -0.1),
        friction: 0.5,
        strongest: 1e4,
    };
    WholeBody::new(*robot, [foot], SVector::repeat(1e3)).with_weights(Weights {
        moving: Vector3::repeat(1.0),
        turning: 1.0,
        joints,
        feet: 10.0,
    })
}

/// To pull at every joint is the same as to give the joints more weight.
#[test]
fn a_pull_counts_like_any_other_wish() {
    each::<12>(&floating(), |case, _| {
        let aim = Aim {
            accelerations: case.accelerations,
            feet: [Step::Stands(Vector3::z())],
        };
        let pulls: [_; 12] = core::array::from_fn(|i| {
            let mut along = Whole::zeros();
            along.joints[i] = 1.0;
            Some(Pull {
                along,
                by: case.accelerations.joints[i],
                weight: 0.4,
            })
        });
        let pulled = control(&case.robot, 0.3)
            .step_towards::<12, 21, 0, 29>(&case.state, &aim, &pulls, &[])
            .unwrap();
        let heavy = control(&case.robot, 0.5).step(&case.state, &aim).unwrap();
        assert!(off(&pulled.accelerations, &heavy.accelerations) < 1e-6);
        let nothing = control(&case.robot, 0.3)
            .step_towards::<2, 11, 0, 29>(&case.state, &aim, &[None; 2], &[])
            .unwrap();
        let usual = control(&case.robot, 0.3).step(&case.state, &aim).unwrap();
        assert!(off(&nothing.accelerations, &usual.accelerations) < 1e-9);
        assert!(off(&pulled.accelerations, &usual.accelerations) > 1e-3);
    });
}

/// Two arms with three joints each on a body that floats, and that is all.
fn two_arms() -> Floating<f64, 6> {
    let base = Base {
        mass: 20.0,
        center: Vector3::zeros(),
        inertia: Matrix3::from_diagonal_element(0.5),
    };
    let turn = |axis| Rotation3::from_axis_angle(&axis, core::f64::consts::FRAC_PI_2);
    let links = core::array::from_fn(|i| {
        let (arm, part) = (i / 3, i % 3);
        let side = if arm == 0 { 1.0 } else { -1.0 };
        Link {
            parent: (part > 0).then(|| i - 1),
            joint: Joint::Hinge,
            place: match part {
                0 => Vector3::new(0.0, 0.2 * side, 0.0),
                1 => Vector3::zeros(),
                _ => Vector3::new(0.4, 0.0, 0.0),
            },
            turn: if part == 1 {
                turn(Vector3::x_axis())
            } else {
                Rotation3::identity()
            },
            mass: 1.0,
            center: Vector3::new(if part == 0 { 0.0 } else { 0.2 }, 0.0, 0.0),
            inertia: Matrix3::from_diagonal_element(0.02),
            rotor: 0.01,
        }
    });
    Floating::new(base, links).unwrap()
}

const ELBOWS: [f64; 6] = [0.3, 0.4, 0.8, -0.3, 0.4, 0.8];

fn floats() -> State<f64, 6> {
    State {
        pose: Pose::origin(),
        positions: ELBOWS.into(),
        speeds: Whole::zeros(),
    }
}

/// The body floats in space. Its hand goes to a place in the room, and stays there, although all else moves.
#[test]
fn a_hand_goes_where_it_should() {
    let robot = two_arms().with_gravity(Vector3::zeros());
    let control = WholeBody::<f64, 6, 0, 6, 6, 12>::new(robot, [], SVector::repeat(30.0));
    let hand = Reach {
        link: Some(2),
        at: Pose {
            place: Vector3::new(0.4, 0.0, 0.0),
            turn: UnitQuaternion::identity(),
        },
        weights: [3.0, 0.0],
    };
    let mut state = floats();
    let goal = hand.pose(&robot, &state).place + Vector3::new(-0.1, 0.1, 0.15);
    let sought = Sought {
        pose: Pose {
            place: goal,
            turn: UnitQuaternion::identity(),
        },
        moving: Vector3::zeros(),
        turning: Vector3::zeros(),
    };
    for _ in 0..1000 {
        let aim = Aim {
            accelerations: Whole {
                joints: -state.speeds.joints * 5.0,
                ..Whole::zeros()
            },
            feet: [],
        };
        let pulls = hand.pulls(&robot, &state, &sought, 100.0);
        let effort = control
            .step_towards::<6, 12, 0, 12>(&state, &aim, &pulls, &[])
            .unwrap();
        let motors = Whole {
            joints: effort.torques,
            ..Whole::zeros()
        };
        for _ in 0..4 {
            state = robot.step(&state, &motors, 0.0005);
        }
    }
    let missed = (hand.pose(&robot, &state).place - goal).norm();
    assert!(missed < 1e-3, "{missed}");
    let [moves, _] = robot.momentum(&state);
    assert!(moves.norm() < 1e-6, "only its motors did that: {moves}");
}

/// Drake looks for the same postures.
#[test]
fn drake_finds_no_better_posture() {
    let trees = Answers::read(include_str!("reference/trees.txt"));
    let drake = Answers::read(include_str!("reference/reach.txt"));
    let (mut better, mut same) = (0, 0);
    for case in 0..25 {
        let links = trees.case("12.links", case, 25);
        let tree = Tree::new(core::array::from_fn(|i| link(&links[25 * i..25 * (i + 1)]))).unwrap();
        let get = |name: &str| drake.case(name, case, 25);
        if get("solved")[0] < 0.5 {
            continue;
        }
        let (rest, goal) = (vector::<12>(get("rest")), vector::<3>(get("goal")));
        let (low, high) = (vector::<12>(get("low")), vector(get("high")));
        let hand = Reach {
            link: Some(11),
            at: Pose {
                place: POINT,
                turn: UnitQuaternion::identity(),
            },
            weights: [1.0, 0.0],
        };
        let goal = Pose {
            place: goal,
            turn: UnitQuaternion::identity(),
        };
        let posture = Posture::<f64, 12, 18>::of_arm(tree, rest).with_ends(low, high);
        let found = posture
            .find::<6, 0, 18>(&posture.start(), |robot, state| {
                (hand.steps(robot, state, &goal), [])
            })
            .unwrap();
        assert!(found.is_settled, "{case}");
        let q = found.state.positions;
        assert!((0..12).all(|i| low[i] - 1e-12 <= q[i] && q[i] <= high[i] + 1e-12));
        let missed = (tree.point::<f64>(&q, 11, &POINT) - goal.place).norm();
        assert!(missed < 1e-5, "{case}: {missed}");
        assert!((found.off - missed).abs() < 1e-9);
        let far = |q: SVector<f64, 12>| (q - rest).norm_squared();
        let (ours, theirs) = (far(q), far(vector(get("q"))));
        if ours < theirs - 1e-3 * theirs {
            better += 1;
        } else {
            assert!(
                ours < theirs + 1e-3 * theirs + 1e-5,
                "{case}: {ours} {theirs}"
            );
            same += 1;
        }
    }
    assert!(same >= 20 && better + same >= 23, "{same} {better}");
}

/// Far away, it gets as close as it can, and says so.
#[test]
fn what_is_too_far_is_not_reached() {
    let arm = *two_arms().tree();
    let posture = Posture::<f64, 6, 12>::of_arm(arm, ELBOWS.into());
    let hand = Reach {
        link: Some(2),
        at: Pose {
            place: Vector3::new(0.4, 0.0, 0.0),
            turn: UnitQuaternion::identity(),
        },
        weights: [1.0, 0.0],
    };
    let goal = Pose {
        place: Vector3::new(2.0, 0.2, 0.0),
        turn: UnitQuaternion::identity(),
    };
    let found = posture
        .find::<6, 0, 12>(&posture.start(), |robot, state| {
            (hand.steps(robot, state, &goal), [])
        })
        .unwrap();
    // The shoulder is 2 m away, and the arm is 0.8 m long.
    assert!((found.off - 1.2).abs() < 1e-3, "{}", found.off);
    // Nonsense has no answer.
    let nowhere = Pose {
        place: Vector3::repeat(f64::NAN),
        ..goal
    };
    let nothing = posture.find::<6, 0, 12>(&posture.start(), |robot, state| {
        (hand.steps(robot, state, &nowhere), [])
    });
    assert!(nothing.is_none());
}

/// A free body, with both hands in one place, as close as its limbs may come.
#[test]
fn hands_do_not_go_into_each_other() {
    let robot = two_arms();
    let tip = Vector3::new(0.4, 0.0, 0.0);
    let limb = |link| Limb {
        link: Some(link),
        ends: [Vector3::zeros(), tip],
        radius: 0.03,
    };
    let limbs = Limbs::new([limb(2), limb(5)], [[0, 1]], 0.01, 20.0);
    let hands = [2, 5].map(|link| Reach {
        link: Some(link),
        at: Pose {
            place: tip,
            turn: UnitQuaternion::identity(),
        },
        weights: [1.0, 0.0],
    });
    let goal = Pose {
        place: Vector3::new(0.6, 0.0, 0.1),
        turn: UnitQuaternion::identity(),
    };
    let posture = Posture::<f64, 6, 12>::new(robot, floats());
    let find = |careful: bool| {
        posture
            .find::<12, 1, 13>(&posture.start(), |robot, state| {
                let rows = hands.map(|hand| hand.steps(robot, state, &goal));
                let bounds = if careful {
                    limbs.gaps(robot, state)
                } else {
                    [None]
                };
                (core::array::from_fn(|i| rows[i / 6][i % 6]), bounds)
            })
            .unwrap()
    };
    let gap = |state: &State<f64, 6>| limbs.urgent::<6, 1>(&robot, state)[0].unwrap().gap;
    assert!(gap(&find(false).state) < 0.0);
    let careful = find(true);
    assert!(gap(&careful.state) > 0.01 - 1e-5, "{}", gap(&careful.state));
    // Each hand gives way by about half.
    assert!(careful.off < 0.05, "{}", careful.off);
}

/// The middle of its mass moves as the rows say, and stays above its feet if it should.
#[test]
fn it_does_not_fall_over() {
    each::<12>(&floating(), |case, _| {
        let (robot, state) = (&case.robot, &case.state);
        let rows = robot.center_moves(state);
        for i in 0..18 {
            let mut step = SVector::<f64, 36>::zeros();
            step[i] = 1e-6;
            let at = |step| robot.center_of_mass(&state.plus(&step));
            let moved = (at(step) - at(-step)) / 2e-6;
            let ours = rows.map(|row| dot(&row, &as_whole(&step)) / 1e-6);
            assert!((Vector3::from(ours) - moved).largest() < 1e-7);
        }
    });

    let robot = two_arms();
    // In any order, and one of them is inside.
    let feet = [
        [0.1, 0.1],
        [-0.1, -0.1],
        [0.0, 0.02],
        [0.1, -0.1],
        [-0.1, 0.1],
    ]
    .map(|[x, y]| Vector3::new(x, y, -0.5));
    let edges = robot.balance(&floats(), &feet, 0.02);
    assert_eq!(edges.iter().flatten().count(), 4);
    let hand = Reach {
        link: Some(2),
        at: Pose {
            place: Vector3::new(0.4, 0.0, 0.0),
            turn: UnitQuaternion::identity(),
        },
        weights: [1.0, 0.0],
    };
    // The body itself may only lean, and the hand pulls it over the edge.
    let body = Reach {
        link: None,
        at: Pose::origin(),
        weights: [0.05, 0.05],
    };
    let goal = |x| Pose {
        place: Vector3::new(x, 0.2, 0.0),
        turn: UnitQuaternion::identity(),
    };
    let posture = Posture::<f64, 6, 12>::new(robot, floats());
    let find = |careful: bool| {
        let found = posture
            .find::<12, 5, 17>(&posture.start(), |robot, state| {
                let rows = [
                    hand.steps(robot, state, &goal(1.2)),
                    body.steps(robot, state, &Pose::origin()),
                ];
                let edges = robot.balance(state, &feet, 0.02);
                (
                    core::array::from_fn(|i| rows[i / 6][i % 6]),
                    if careful { edges } else { [None; 5] },
                )
            })
            .unwrap();
        robot.center_of_mass(&found.state).x
    };
    assert!(find(false) > 0.1);
    assert!((find(true) - 0.08).abs() < 1e-5, "{}", find(true));
}

/// Two flat feet side by side have four corners on one line, twice. Rounding must not make it lose that edge.
fn edges_of_flat_feet<S: Real>() {
    let turned = |angle: f64, [x, y]: [f64; 2]| {
        let (sin, cos) = angle.sin_cos();
        [cos * x - sin * y, sin * x + cos * y]
    };
    let base = Base {
        mass: S::one(),
        center: Vector3::zeros(),
        inertia: Matrix3::identity(),
    };
    let block = Floating::<S, 0>::new(base, []).unwrap();
    let mut state = State {
        pose: Pose::origin(),
        positions: SVector::zeros(),
        speeds: Whole::zeros(),
    };
    for case in 0..100_000 {
        // All over the room, and turned in every way.
        let part = |factor: f64| (f64::from(case) * factor).fract() * 2.0 - 1.0;
        let angle = part(0.618_033_988_75) * PI;
        let place = [part(0.754_877_666_2) * 3.0, part(0.569_840_290_9) * 3.0];
        let at = |point: [f64; 2]| {
            let [x, y] = turned(angle, point);
            Vector3::new(real(place[0] + x), real(place[1] + y), S::zero())
        };
        let corners: [Vector3<S>; 8] = core::array::from_fn(|i| {
            let side = [0.13, 0.07, -0.07, -0.13][i / 2];
            at([[0.1, -0.05][i % 2], side])
        });
        let mut broken = |point: [f64; 2]| {
            state.pose.place = at(point);
            let edges = block.balance(&state, &corners, S::zero());
            edges.iter().flatten().any(|edge| edge.least > S::zero())
        };
        assert!(!broken([0.02, 0.0]), "{case}: it is above its feet");
        for outside in [[0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]] {
            assert!(broken(outside), "{case}: nothing keeps it from {outside:?}");
        }
    }
}

/// The docs say that places on one line keep nothing from the ends of it.
#[test]
fn a_line_has_no_ends() {
    let base = Base {
        mass: 1.0,
        center: Vector3::zeros(),
        inertia: Matrix3::identity(),
    };
    let block = Floating::<f64, 0>::new(base, []).unwrap();
    let places = [-0.1, 0.0, 0.1].map(|x| Vector3::new(x, 0.0, 0.0));
    let is_broken = |x: f64, y: f64| {
        let state = State {
            pose: Pose {
                place: Vector3::new(x, y, 0.5),
                ..Pose::origin()
            },
            positions: SVector::zeros(),
            speeds: Whole::zeros(),
        };
        let edges = block.balance(&state, &places, 0.0);
        edges.iter().flatten().any(|edge| edge.least > 0.0)
    };
    assert!(is_broken(0.0, 0.01) && is_broken(0.0, -0.01));
    assert!(!is_broken(0.5, 0.0), "it got better. Update the docs");
}

#[test]
fn no_edge_gets_lost() {
    edges_of_flat_feet::<f32>();
    edges_of_flat_feet::<f64>();
}

/// A bound that nobody can keep gives way, and that shows.
#[test]
fn an_impossible_bound_is_broken_a_little() {
    let posture = Posture::<f64, 6, 12>::new(two_arms(), floats())
        .with_ends(SVector::repeat(-1.0), SVector::repeat(1.0));
    let found = posture
        .find::<0, 1, 13>(&posture.start(), |_, state| {
            let mut along = Whole::zeros();
            along.joints[0] = 1.0;
            let least = 1.5 - state.positions[0];
            ([], [Some(Bound { along, least })])
        })
        .unwrap();
    assert!((found.state.positions[0] - 1.0).abs() < 1e-9);
    assert!((found.broken - 0.5).abs() < 1e-9);
}

/// What `held` says a moment does is what `twist` says, too.
#[test]
fn a_moment_turns_what_it_should() {
    each::<12>(&floating(), |case, _| {
        let (robot, state) = (&case.robot, &case.state);
        // Two opposite forces that are 1 m apart.
        let (a, b) = (Vector3::zeros(), Vector3::y());
        let turn = state.pose.turn * robot.tree().turn(&state.positions, 7);
        let force = turn * Vector3::z() * 3.0;
        let pair = robot.push(state, Some(7), &b, &force) + robot.push(state, Some(7), &a, &-force);
        let twist = robot.twist(state, Some(7), &(turn * Vector3::x() * 3.0));
        assert!(off(&pair, &twist) < 1e-12);
    });
}

/// It also works with the numbers of a small chip.
#[test]
fn single_precision_finds_the_same_posture() {
    let arm = *two_arms().tree();
    let hand = Reach {
        link: Some(2),
        at: Pose {
            place: Vector3::new(0.4, 0.0, 0.0),
            turn: UnitQuaternion::identity(),
        },
        weights: [1.0_f32, 0.0],
    };
    let goal = Pose {
        place: Vector3::new(0.5, 0.3, 0.1),
        turn: UnitQuaternion::identity(),
    };
    let rest = SVector::<f64, 6>::from(ELBOWS).cast::<f32>();
    let posture = Posture::<f32, 6, 12>::of_arm(arm.cast(), rest);
    let found = posture
        .find::<6, 0, 12>(&posture.start(), |robot, state| {
            (hand.steps(robot, state, &goal), [])
        })
        .unwrap();
    assert!(found.is_settled && found.rounds < 20, "{}", found.rounds);
    assert!(found.off < 1e-4, "{}", found.off);
}

/// Limits that bend do not hold it up: it slides along them to the best posture, in a few rounds.
#[test]
fn it_slides_along_curved_bounds() {
    let robot = two_arms();
    let tip = Vector3::new(0.4, 0.0, 0.0);
    let reach = |link: Option<usize>, place, weights| Reach {
        link,
        at: Pose {
            place,
            turn: UnitQuaternion::identity(),
        },
        weights,
    };
    let (hand, body) = (
        reach(Some(2), tip, [3.0, 0.0]),
        reach(None, Vector3::zeros(), [10.0, 10.0]),
    );
    let goal = Pose {
        place: Vector3::new(-0.3, -0.5, 0.0),
        turn: UnitQuaternion::identity(),
    };
    // The hand stays outside of a ball around the body, on the way from one side to the other.
    let ball = Vector3::new(-0.2, 0.1, 0.0);
    let posture = Posture::<f64, 6, 12>::new(robot, floats());
    let found = posture
        .find::<12, 1, 13>(&posture.start(), |robot, state| {
            let rows = [
                hand.steps(robot, state, &goal),
                body.steps(robot, state, &Pose::origin()),
            ];
            let away = hand.pose(robot, state).place - ball;
            let bound = Bound {
                along: robot.push(state, Some(2), &tip, &away.normalize()),
                least: 0.45 - away.norm(),
            };
            (core::array::from_fn(|i| rows[i / 6][i % 6]), [Some(bound)])
        })
        .unwrap();
    assert!(found.is_settled && found.rounds < 60, "{found:?}");
    let away = hand.pose(&robot, &found.state).place - ball;
    assert!(found.broken < 1e-6 && away.norm() > 0.45 - 1e-6);
    assert!(found.off < 0.05, "{}", found.off);
}
