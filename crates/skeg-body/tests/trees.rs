//! Random trees of hinges and sliders against Drake.

mod common;

use common::{Answers, Largest, link, matrix, vector};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Matrix3, Rotation3, SMatrix, SVector, Vector1, Vector2, Vector3, Vector4},
    optimize::Slope,
};
use skeg_body::{Follow, Joint, Joints, Link, Tree, Wanted};
use skeg_lab_optimal::{
    System,
    systems::{Acrobot, CartPole},
};

/// A tree in some state, and the largest difference to Drake for each question.
struct Case<const N: usize> {
    tree: Tree<f64, N>,
    q: SVector<f64, N>,
    v: SVector<f64, N>,
    a: SVector<f64, N>,
}

const CASES: usize = 25;

/// Calls `check` with each case, and a way to look up what Drake says about it.
fn each<const N: usize>(
    answers: &Answers,
    mut check: impl FnMut(&Case<N>, &dyn Fn(&str) -> Vec<f64>),
) {
    for case in 0..CASES {
        let get = |name: &str| answers.case(&format!("{N}.{name}"), case, CASES).to_vec();
        let links = get("links");
        let links: [_; N] = core::array::from_fn(|i| link(&links[25 * i..25 * (i + 1)]));
        let gravity = Vector3::from_column_slice(&get("gravity"));
        let tree = Tree::new(links).unwrap().with_gravity(gravity);
        let (q, v, a) = (vector(&get("q")), vector(&get("v")), vector(&get("a")));
        check(&Case { tree, q, v, a }, &get);
    }
}

fn answers() -> Answers {
    Answers::read(include_str!("reference/trees.txt"))
}

/// How far the torques are off, compared to the largest one.
fn torques<const N: usize>() -> f64 {
    let mut worst = 0.0_f64;
    each::<N>(&answers(), |case, drake| {
        let right = vector::<N>(&drake("torques"));
        let ours = case.tree.torques(&case.q, &case.v, &case.a);
        worst = worst.max((ours - right).largest() / right.largest());
    });
    worst
}

#[test]
fn random_trees_need_the_same_torques_as_in_drake() {
    let worst = [
        torques::<1>(),
        torques::<2>(),
        torques::<5>(),
        torques::<12>(),
    ];
    println!("off by {worst:?} of the largest");
    assert!(worst.iter().all(|off| *off < 1e-9), "{worst:?}");
}

#[test]
fn gravity_is_the_only_thing_that_holding_counts() {
    each::<5>(&answers(), |case, _| {
        let Case { tree, q, v, a } = case;
        let without = tree.with_gravity(Vector3::zeros()).torques(q, v, a);
        let off = without + tree.holding(q) - tree.torques(q, v, a);
        assert!(off.largest() < 1e-12, "{off}");
        let still = tree.torques(q, &SVector::zeros(), &SVector::zeros());
        assert!((still - tree.holding(q)).largest() < 1e-15);
    });
}

/// How far the mass matrix is off, and how far accelerations are from those that the torques were for.
fn mass_and_accelerations<const N: usize>() -> [f64; 2] {
    let mut worst = [0.0_f64; 2];
    each::<N>(&answers(), |case, drake| {
        let Case { tree, q, v, a } = case;
        let (ours, right) = (tree.mass(q), matrix::<N, N>(&drake("mass")));
        worst[0] = worst[0].max((ours - right).largest() / right.largest());
        assert!((ours - ours.transpose()).largest() <= 0.0);
        let back = tree.accelerations(q, v, &vector(&drake("torques")));
        worst[1] = worst[1].max((back - a).largest());
    });
    worst
}

#[test]
fn random_trees_weigh_the_same_as_in_drake() {
    let worst = [
        mass_and_accelerations::<1>(),
        mass_and_accelerations::<2>(),
        mass_and_accelerations::<5>(),
        mass_and_accelerations::<12>(),
    ];
    println!("mass and accelerations are off by {worst:?}");
    assert!(worst.iter().flatten().all(|off| *off < 1e-9), "{worst:?}");
}

/// A numerical derivative says the same as the slopes that numbers carry along.
#[test]
fn slopes_are_those_of_small_steps() {
    const N: usize = 5;
    each::<N>(&answers(), |case, drake| {
        let Case { tree, q, v, .. } = case;
        let torques = vector::<N>(&drake("torques"));
        let start = [*q, *v, torques];
        for which in 0..3 {
            let numbers: [SVector<Slope<f64, N>, N>; 3] = core::array::from_fn(|i| {
                if i == which {
                    SVector::from(Slope::inputs(start[i].into()))
                } else {
                    start[i].map(Into::into)
                }
            });
            let ours = tree.accelerations(&numbers[0], &numbers[1], &numbers[2]);
            let ours = SMatrix::<f64, N, N>::from_fn(|i, j| ours[i].slopes[j]);
            let step = 1e-5;
            let mut right = SMatrix::<f64, N, N>::zeros();
            for j in 0..N {
                let moved = |by: f64| {
                    let mut there = start;
                    there[which][j] += by;
                    tree.accelerations(&there[0], &there[1], &there[2])
                };
                right.set_column(j, &((moved(step) - moved(-step)) / (2.0 * step)));
            }
            let off = (ours - right).largest() / right.largest();
            assert!(off < 1e-5, "{which}: {off}");
        }
    });
}

fn blank() -> Link<f64> {
    Link {
        parent: None,
        joint: Joint::Hinge,
        place: Vector3::zeros(),
        turn: Rotation3::identity(),
        mass: 0.0,
        center: Vector3::zeros(),
        inertia: Matrix3::zeros(),
        rotor: 0.0,
    }
}

/// Two models that somebody wrote down with pen and paper.
#[test]
fn a_robot_from_links_is_the_one_written_by_hand() {
    // Both move in a plane, with x to the side and z up. At 0, a link hangs down along its own x axis, and with a small angle, it
    // points a bit to the side.
    let hanging = Rotation3::from_matrix_unchecked(Matrix3::new(
        0.0, 1.0, 0.0, //
        0.0, 0.0, -1.0, //
        -1.0, 0.0, 0.0,
    ));
    // The own z axis of a cart points to the side.
    let sideways = Rotation3::from_matrix_unchecked(Matrix3::new(
        0.0, 0.0, 1.0, //
        0.0, 1.0, 0.0, //
        -1.0, 0.0, 0.0,
    ));
    let rod = |mass, center, inertia| Link {
        mass,
        center: Vector3::new(center, 0.0, 0.0),
        inertia: Matrix3::from_diagonal(&Vector3::new(0.0, inertia, inertia)),
        ..blank()
    };

    let acrobot = Acrobot::default();
    let upper = Link {
        turn: hanging,
        ..rod(acrobot.mass[0], acrobot.center[0], acrobot.inertia[0])
    };
    let lower = Link {
        parent: Some(0),
        place: Vector3::new(acrobot.length, 0.0, 0.0),
        ..rod(acrobot.mass[1], acrobot.center[1], acrobot.inertia[1])
    };
    let two_links = Tree::new([upper, lower]).unwrap();

    let robot = CartPole::default();
    let cart = Link {
        joint: Joint::Slider,
        turn: sideways,
        mass: robot.cart,
        ..blank()
    };
    let pole = Link {
        parent: Some(0),
        turn: sideways.inverse() * hanging,
        ..rod(robot.pole, robot.length, 0.0)
    };
    let on_a_cart = Tree::new([cart, pole]).unwrap();

    each::<12>(&answers(), |case, _| {
        for k in 0..4 {
            let q = Vector2::new(case.q[k], case.q[k + 4]);
            let v = Vector2::new(case.v[k], case.v[k + 4]);
            let (state, push) = (Vector4::new(q[0], q[1], v[0], v[1]), case.a[k]);
            let right = |rates: Vector4<f64>| Vector2::new(rates[2], rates[3]);

            let damped = -v.component_mul(&Vector2::from(acrobot.damping));
            let ours = two_links.accelerations(&q, &v, &(damped + Vector2::new(0.0, push)));
            let off = ours - right(acrobot.f(&state, &Vector1::new(push)));
            assert!(off.largest() < 1e-9, "acrobot: {off}");

            let ours = on_a_cart.accelerations(&q, &v, &Vector2::new(push, 0.0));
            let off = ours - right(robot.f(&state, &Vector1::new(push)));
            assert!(off.largest() < 1e-9, "cart-pole: {off}");
        }
    });
}

/// There is no answer to how fast nothing speeds up, but asking must not hurt.
#[test]
fn a_link_without_mass_gives_no_numbers_and_no_panic() {
    let tree = Tree::new([blank()]).unwrap();
    let still = Vector1::zeros();
    for push in [0.0, 1.0] {
        let acceleration = tree.accelerations(&still, &still, &Vector1::new(push));
        assert!(!acceleration[0].is_finite());
    }
}

/// How far places, Jacobians, centers of mass and energies are off.
fn places<const N: usize>() -> [f64; 6] {
    const POINT: Vector3<f64> = Vector3::new(0.1, -0.05, 0.2);
    let mut worst = [0.0_f64; 6];
    each::<N>(&answers(), |case, drake| {
        let Case { tree, q, v, .. } = case;
        let last = N - 1;
        let place = vector::<3>(&drake("point"));
        let jacobian = matrix::<6, N>(&drake("jacobian"));
        let (there, speed) = tree.moving_point(q, v, last, &POINT);
        let turn = tree.turn(q, last);
        let ours = tree.jacobian(q, last, &POINT);
        let energy = vector::<2>(&drake("energy"));
        let off = [
            (tree.point(q, last, &POINT) - place)
                .largest()
                .max((there - place).largest()),
            (turn.matrix() - matrix::<3, 3>(&drake("turn"))).largest(),
            (ours - jacobian).largest(),
            (speed - (jacobian * v).fixed_rows::<3>(0)).largest(),
            (tree.center_of_mass(q) - vector::<3>(&drake("center"))).largest(),
            (SVector::from(tree.energy(q, v)) - energy).largest(),
        ];
        for (worst, off) in worst.iter_mut().zip(off) {
            *worst = worst.max(off);
        }
    });
    worst
}

#[test]
fn random_trees_are_where_drake_says() {
    let worst = [places::<1>(), places::<2>(), places::<5>(), places::<12>()];
    println!("places, turns, jacobians, speeds, centers and energies are off by {worst:?}");
    assert!(worst.iter().flatten().all(|off| *off < 1e-9), "{worst:?}");
}

/// A force at a point costs the joints as much as its work does, for each way to move. (Virtual work.)
#[test]
fn a_jacobian_turns_forces_into_torques() {
    each::<5>(&answers(), |case, _| {
        let (force, at) = (Vector3::new(3.0, -2.0, 5.0), Vector3::new(0.2, 0.0, 0.1));
        let q = SVector::<Slope<f64, 5>, 5>::from(Slope::inputs(case.q.into()));
        for link in 0..5 {
            let place = case.tree.point(&q, link, &at);
            let work = place[0] * force[0] + place[1] * force[1] + place[2] * force[2];
            let jacobian = case.tree.jacobian(&case.q, link, &at);
            let torques = jacobian.fixed_rows::<3>(0).transpose() * force;
            assert!(
                (torques - SVector::from(work.slopes)).largest() < 1e-9,
                "{link}"
            );
        }
    });
}

/// If the model is right, the error follows its own simple rule, whatever the robot does.
#[test]
fn the_error_goes_away_as_promised() {
    each::<5>(&answers(), |case, _| {
        let Case { tree, q, v, a } = case;
        let stiffness = SVector::from([400.0, 100.0, 25.0, 900.0, 1.0]);
        let mut follow = Follow::new(*tree, stiffness);
        let wanted = Wanted {
            positions: v * 0.1,
            speeds: q * 0.5,
            accelerations: *a,
        };
        let joints = Joints {
            positions: *q,
            speeds: *v,
        };
        let torques = follow
            .step(&(joints, wanted), Elapsed::seconds(0.0))
            .unwrap();
        let damping = stiffness.map(|k| 2.0 * k.sqrt());
        let right = a
            + stiffness.component_mul(&(wanted.positions - q))
            + damping.component_mul(&(wanted.speeds - v));
        let off = tree.accelerations(q, v, &torques) - right;
        assert!(off.largest() < 1e-9 * right.largest(), "{off}");
    });
}

#[test]
fn nonsense_has_no_answer() {
    let tree = Tree::new([Link {
        mass: 1.0,
        ..blank()
    }])
    .unwrap();
    let mut follow = Follow::new(tree, Vector1::new(100.0));
    let zero = Vector1::zeros();
    let fine = (
        Joints {
            positions: zero,
            speeds: zero,
        },
        Wanted {
            positions: zero,
            speeds: zero,
            accelerations: zero,
        },
    );
    assert!(follow.step(&fine, Elapsed::seconds(0.0)).is_some());
    for i in 0..5 {
        let mut broken = fine;
        let (joints, wanted) = (&mut broken.0, &mut broken.1);
        let numbers = [
            &mut joints.positions,
            &mut joints.speeds,
            &mut wanted.positions,
            &mut wanted.speeds,
            &mut wanted.accelerations,
        ];
        numbers.into_iter().nth(i).unwrap()[0] = f64::NAN;
        assert_eq!(follow.step(&broken, Elapsed::seconds(0.0)), None, "{i}");
    }
}

#[test]
fn a_response_gives_the_same_slopes() {
    each::<5>(&answers(), |case, drake| {
        let Case { tree, q, v, .. } = case;
        let torques =
            SVector::<Slope<f64, 5>, 5>::from(Slope::inputs(vector::<5>(&drake("torques")).into()));
        let slow = tree.accelerations(&q.map(Into::into), &v.map(Into::into), &torques);
        let fast = tree.response(q, v).accelerations(&torques);
        for (slow, fast) in slow.iter().zip(&fast) {
            assert!((slow.value - fast.value).abs() < 1e-9 * slow.value.abs().max(1.0));
            let (slow, fast) = (SVector::from(slow.slopes), SVector::from(fast.slopes));
            assert!((slow - fast).largest() < 1e-9 * slow.largest());
        }
    });
}

/// The same if it is only rounding that leaves a bit of mass: two hinges on the same axis, with nothing in between.
#[test]
fn two_hinges_on_one_axis_give_no_numbers_either() {
    each::<5>(&answers(), |case, _| {
        let mut links = *case.tree.links();
        links[3] = Link {
            parent: links[3].parent,
            place: links[3].place,
            turn: links[3].turn,
            ..blank()
        };
        links[4] = Link {
            parent: Some(3),
            joint: Joint::Hinge,
            place: Vector3::new(0.0, 0.0, 0.1),
            turn: Rotation3::from_euler_angles(0.0, 0.0, 0.7),
            rotor: 0.0,
            ..links[4]
        };
        let Case { q, v, a, .. } = case;
        let fine = Tree::new(links).unwrap().accelerations(q, v, a);
        assert!(!fine.iter().all(|x| x.is_finite()), "{fine}");
        let tree = Tree::new(links).unwrap().cast::<f32>();
        let rough = tree.accelerations(&q.cast::<f32>(), &v.cast(), &a.cast());
        assert!(!rough.iter().all(|x| x.is_finite()), "{rough}");
        // A small motor is enough.
        links[3].rotor = 1e-3;
        let ours = Tree::new(links).unwrap().accelerations(q, v, a);
        assert!(ours.iter().all(|x| x.is_finite()), "{ours}");
    });
}
