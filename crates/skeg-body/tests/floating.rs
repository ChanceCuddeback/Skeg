//! Robots whose base is free, against Drake, and in free fall.

mod common;
mod robots;

use common::{Answers, Largest, matrix, vector};
use robots::{Case, POINT, off, whole};
use skeg::{
    design::{Sampled, lqr},
    feedback::StateFeedback,
    manifold::Manifold,
    nalgebra::{Matrix3, Quaternion, SMatrix, SVector, UnitQuaternion, Vector3},
    optimize::Slope,
};
use skeg_body::{BadTree, Base, Floating, Pose, State, Whole};

/// Each case, with what Drake says about it.
fn each<const N: usize>(check: impl FnMut(&Case<N>, &dyn Fn(&str) -> Vec<f64>)) {
    robots::each(
        &Answers::read(include_str!("reference/floating.txt")),
        check,
    );
}

/// How far everything is off, compared to the largest number of each kind.
fn compare<const N: usize, const D: usize>() -> [f64; 8] {
    let mut worst = [0.0_f64; 8];
    each::<N>(|case, drake| {
        let Case {
            robot,
            state,
            accelerations,
        } = case;
        let right = whole::<N>(&drake("forces"));
        let size = right
            .moving
            .largest()
            .max(right.turning.largest())
            .max(right.joints.largest());
        let forces = robot.forces(state, accelerations);

        let mass = robot.mass(state);
        let right_mass = matrix::<D, D>(&drake("mass"));
        let ours = SMatrix::<f64, D, D>::from_fn(|i, j| match (i < 6, j < 6) {
            (true, true) => mass.base[(i, j)],
            (true, false) => mass.coupling[(i, j - 6)],
            (false, true) => mass.coupling[(j, i - 6)],
            (false, false) => mass.joints[(i - 6, j - 6)],
        });

        let (last, place) = (Some(N - 1), vector::<3>(&drake("point")));
        let right_jacobian = matrix::<6, D>(&drake("jacobian"));
        let (base, joints) = robot.jacobian(state, last, &POINT);
        let jacobian = SMatrix::<f64, 6, D>::from_fn(|i, j| {
            if j < 6 {
                base[(i, j)]
            } else {
                joints[(i, j - 6)]
            }
        });
        let v = SVector::<f64, D>::from_column_slice(&drake("v"));
        let (there, speed) = robot.moving_point(state, last, &POINT);
        let momentum = vector::<6>(&drake("momentum"));
        let [moving, turning] = robot.momentum(state);
        let numbers = [
            off(&forces, &right) / size,
            (ours - right_mass).largest() / right_mass.largest(),
            off(&robot.accelerations(state, &right), accelerations) / 10.0,
            (robot.point(state, last, &POINT) - place)
                .largest()
                .max((there - place).largest()),
            (jacobian - right_jacobian)
                .largest()
                .max((speed - (right_jacobian * v).fixed_rows::<3>(0)).largest()),
            (robot.center_of_mass(state) - vector::<3>(&drake("center"))).largest(),
            (moving - momentum.fixed_rows::<3>(0))
                .largest()
                .max((turning - momentum.fixed_rows::<3>(3)).largest()),
            (SVector::from(robot.energy(state)) - vector::<2>(&drake("energy"))).largest(),
        ];
        for (worst, off) in worst.iter_mut().zip(numbers) {
            *worst = worst.max(off);
        }
    });
    worst
}

#[test]
fn free_trees_do_the_same_as_in_drake() {
    let worst = [compare::<1, 7>(), compare::<3, 9>(), compare::<12, 18>()];
    println!(
        "forces, mass, accelerations, points, jacobians, centers, momenta and energies are off by {worst:?}"
    );
    assert!(worst.iter().flatten().all(|off| *off < 1e-9), "{worst:?}");
}

/// In `f32`, as on a chip.
#[test]
fn single_precision_is_enough() {
    let mut worst = 0.0_f64;
    each::<12>(|case, drake| {
        let robot = case.robot.cast::<f32>();
        let forces = whole::<12>(&drake("forces")).cast::<f32>();
        let ours = robot.accelerations(&case.state.cast(), &forces);
        worst = worst.max(off(&ours.cast(), &case.accelerations));
    });
    println!("accelerations of up to 10 are off by {worst:.1e}");
    assert!(worst < 0.02, "{worst}");
}

/// Forces can carry slopes. They are the inverse of the mass, so slopes times mass is 1.
#[test]
fn a_response_carries_slopes() {
    each::<3>(|case, drake| {
        let forces = whole::<3>(&drake("forces"));
        let numbers = SVector::<Slope<f64, 3>, 3>::from(Slope::inputs(forces.joints.into()));
        let forces = Whole {
            moving: forces.moving.map(Into::into),
            turning: forces.turning.map(Into::into),
            joints: numbers,
        };
        let response = case.robot.response(&case.state);
        let ours = response.accelerations(&forces);
        let mass = case.robot.mass(&case.state);
        for j in 0..3 {
            let base = SVector::<f64, 6>::from_fn(|i, _| {
                if i < 3 {
                    ours.moving[i].slopes[j]
                } else {
                    ours.turning[i - 3].slopes[j]
                }
            });
            let joints = SVector::<f64, 3>::from_fn(|i, _| ours.joints[i].slopes[j]);
            let zero = mass.base * base + mass.coupling * joints;
            let one = mass.coupling.transpose() * base + mass.joints * joints;
            assert!(zero.largest() < 1e-9 && (one - SVector::ith(j, 1.0)).largest() < 1e-9);
        }
    });
}

/// If the joints should move in a certain way and only some force acts on the base, how does the base answer?
#[test]
fn torques_for_wanted_joints_leave_the_base_alone() {
    each::<12>(|case, _| {
        let Case {
            robot,
            state,
            accelerations,
        } = case;
        let push = [Vector3::new(1.0, -20.0, 30.0), Vector3::new(0.5, 0.1, -2.0)];
        let (torques, base) = robot.torques(state, &accelerations.joints, &push);
        let all = Whole {
            moving: base[0],
            turning: base[1],
            joints: accelerations.joints,
        };
        let forces = robot.forces(state, &all);
        let wanted = Whole {
            moving: push[0],
            turning: push[1],
            joints: torques,
        };
        assert!(off(&forces, &wanted) < 1e-9, "{forces:?} {wanted:?}");
    });
}

/// Nothing pushes in free fall. So the momentum changes only by gravity, whatever the joints do.
#[test]
fn nothing_in_free_fall_changes_the_momentum() {
    each::<3>(|case, _| {
        let robot = &case.robot;
        let mut state = case.state;
        let mass: f64 = robot.base().mass
            + robot
                .tree()
                .links()
                .iter()
                .map(|link| link.mass)
                .sum::<f64>();
        let start = robot.momentum(&state);
        let (dt, steps) = (1e-3, 1000);
        for k in 0..steps {
            let time = f64::from(k) * dt;
            let forces = Whole {
                moving: Vector3::zeros(),
                turning: Vector3::zeros(),
                joints: Vector3::new((9.0 * time).sin(), -0.5, (5.0 * time).cos()),
            };
            state = robot.step(&state, &forces, dt);
        }
        let end = robot.momentum(&state);
        let fallen = robot.tree().gravity() * mass * dt * f64::from(steps);
        let size = start[1].norm().max(1.0);
        assert!(
            (end[0] - start[0] - fallen).largest() < 1e-6 * mass,
            "{end:?}"
        );
        assert!(
            (end[1] - start[1]).largest() < 1e-6 * size,
            "{end:?} {start:?}"
        );
        assert!((state.pose.turn.norm() - 1.0).abs() < 1e-12);
    });
}

/// How a robot turns about its center of mass follows from its speeds, and how that changes from its accelerations.
#[test]
fn it_knows_how_it_turns_as_a_whole() {
    each::<3>(|case, _| {
        let (robot, state) = (&case.robot, &case.state);
        let (turns, anyway) = robot.center_turns(state);
        let along = |motion: &Whole<f64, 3>| {
            let sum = |row: &Whole<f64, 3>| {
                row.moving.dot(&motion.moving)
                    + row.turning.dot(&motion.turning)
                    + row.joints.dot(&motion.joints)
            };
            Vector3::from_fn(|axis, _| sum(&turns[axis]))
        };
        let [_, now] = robot.momentum(state);
        let size = now.norm().max(1.0);
        assert!((along(&state.speeds) - now).largest() < 1e-10 * size);
        // The slope between a moment before and one after, with accelerations that nobody else has to know.
        let speeding = Whole {
            moving: Vector3::new(0.7, -1.1, 0.4),
            turning: Vector3::new(-0.9, 0.3, 1.3),
            joints: Vector3::new(2.0, -3.0, 1.0),
        };
        let [before, after] = [-1e-5, 1e-5].map(|time| {
            let mean = state.speeds + speeding.map(|x| x * time / 2.0);
            let there = state.plus(&{
                let mut step = SVector::<f64, 18>::zeros();
                step.fixed_rows_mut::<3>(0).copy_from(&(mean.moving * time));
                step.fixed_rows_mut::<3>(3)
                    .copy_from(&(mean.turning * time));
                step.fixed_rows_mut::<3>(6).copy_from(&(mean.joints * time));
                step
            });
            let speeds = state.speeds + speeding.map(|x| x * time);
            robot.momentum(&State { speeds, ..there })[1]
        });
        let slope = (after - before) / 2e-5;
        let expected = along(&speeding) + anyway;
        let size = slope.norm().max(1.0);
        assert!(
            (slope - expected).largest() < 1e-6 * size,
            "{slope} {expected}"
        );
    });
}

/// Without anybody at the joints, a robot in free fall keeps its energy.
#[test]
fn a_robot_that_falls_keeps_its_energy() {
    each::<3>(|case, _| {
        let robot = &case.robot;
        let mut state = case.state;
        let start: f64 = robot.energy(&state).iter().sum();
        let size = robot.energy(&state)[0];
        for _ in 0..1000 {
            state = robot.step(&state, &Whole::zeros(), 1e-3);
        }
        let end: f64 = robot.energy(&state).iter().sum();
        assert!((end - start).abs() < 1e-5 * size, "{start} {end} {size}");
    });
}

/// The laws of a [`Manifold`], which filters rely on.
#[test]
fn a_pose_can_be_moved_by_steps() {
    let mut random = Vec::new();
    each::<12>(|case, _| random.push((case.state.pose, case.accelerations)));
    for pair in random.windows(2) {
        let ((x, _), (y, a)) = (pair[0], pair[1]);
        let step = SVector::<f64, 6>::from_fn(|i, _| a.joints[i] * 0.1);
        let small = |a: &Pose<f64>, b: &Pose<f64>| {
            (a.place - b.place).largest().max(a.turn.angle_to(&b.turn))
        };
        assert!(small(&x.plus(&SVector::zeros()), &x) < 1e-12);
        assert!(small(&x.plus(&y.minus(&x)), &y) < 1e-7);
        assert!((x.plus(&step).minus(&x) - step).largest() < 1e-9);
        // An error stays the same in the room.
        let error = SVector::<f64, 6>::from_fn(|i, _| a.joints[i + 6] * 1e-7);
        let left = x.plus(&error).plus(&step);
        let right = x.plus(&step).plus(&(x.transport(&step) * error));
        assert!((left.minus(&right)).largest() < 1e-11);
        // And speeds in the terms of this crate are steps per second.
        let speeds = whole::<0>(&step.as_slice()[..6]);
        assert!(
            small(
                &x.plus(&(step * 1e-3)),
                &x.moved(&speeds.moving, &speeds.turning, 1e-3)
            ) < 1e-12
        );
    }
}

/// The laws again for the whole state of a robot, and nonsense stays nonsense.
#[test]
fn a_state_can_be_moved_by_steps() {
    let mut states = Vec::new();
    each::<3>(|case, _| states.push(case.state));
    for pair in states.windows(3) {
        let [x, y, z] = [pair[0], pair[1], pair[2]];
        let small = |a: &State<f64, 3>, b: &State<f64, 3>| {
            (a.pose.place - b.pose.place)
                .largest()
                .max(a.pose.turn.angle_to(&b.pose.turn))
                .max((a.positions - b.positions).largest())
                .max(off(&a.speeds, &b.speeds))
        };
        let step: SVector<f64, 18> = y.minus(&x);
        assert!(small(&x.plus(&step), &y) < 1e-7);
        let error: SVector<f64, 18> = z.minus(&x) * 1e-7;
        let left = x.plus(&error).plus(&step);
        let right = x.plus(&step).plus(&(x.transport(&step) * error));
        let apart: SVector<f64, 18> = left.minus(&right);
        assert!(apart.largest() < 1e-10);
        // First where it is, and then how fast. Both in the order of a `Whole`.
        assert!((step.fixed_rows::<3>(0) - (y.pose.place - x.pose.place)).largest() < 1e-12);
        assert!((step.fixed_rows::<3>(6) - (y.positions - x.positions)).largest() < 1e-12);
        let speeds = whole::<3>(&step.as_slice()[9..]);
        assert!((speeds.moving - (y.speeds.moving - x.speeds.moving)).largest() < 1e-12);
        assert!((speeds.turning - (y.speeds.turning - x.speeds.turning)).largest() < 1e-12);
        assert!((speeds.joints - (y.speeds.joints - x.speeds.joints)).largest() < 1e-12);

        let mut nowhere = x;
        nowhere.pose.turn = UnitQuaternion::new_unchecked(Quaternion::new(f64::NAN, 0.0, 0.0, 0.0));
        let step: SVector<f64, 18> = nowhere.minus(&x);
        assert!(!step.largest().is_finite());
        assert!(!nowhere.pose.minus(&x.pose).largest().is_finite());
    }
}

/// A drone can only push along its own z axis and turn. What `skeg` has for states of all kinds brings it back from 1 m away, on its side.
#[test]
fn a_drone_comes_back() {
    const STEP: f64 = 0.01;
    let base = Base {
        mass: 1.2,
        center: Vector3::new(0.0, 0.0, -0.01),
        inertia: Matrix3::from_diagonal(&Vector3::new(0.01, 0.012, 0.02)),
    };
    let drone = Floating::<f64, 0>::new(base, []).unwrap();
    let home = State {
        pose: Pose {
            place: Vector3::new(3.0, 2.0, 1.0),
            turn: UnitQuaternion::from_euler_angles(0.0, 0.0, 2.0),
        },
        positions: SVector::zeros(),
        speeds: Whole::zeros(),
    };
    let after = |state: &State<f64, 0>, command: &SVector<f64, 4>| {
        let thrust = Vector3::new(0.0, 0.0, 1.2 * 9.81 + command[0]);
        let forces = Whole {
            moving: state.pose.turn * thrust,
            turning: command.fixed_rows::<3>(1).into_owned(),
            joints: SVector::zeros(),
        };
        drone.step(state, &forces, STEP)
    };
    // Slopes about home from small steps.
    let small = 1e-6;
    let slope = |a: State<f64, 0>, b: State<f64, 0>| -> SVector<f64, 12> {
        let step: SVector<f64, 12> = a.minus(&b);
        step / (2.0 * small)
    };
    let nothing = SVector::<f64, 4>::zeros();
    let mut system = Sampled {
        transition: SMatrix::<f64, 12, 12>::zeros(),
        input: SMatrix::<f64, 12, 4>::zeros(),
    };
    for i in 0..12 {
        let step = SVector::<f64, 12>::ith(i, small);
        let moved = |step| after(&home.plus(&step), &nothing);
        system
            .transition
            .set_column(i, &slope(moved(step), moved(-step)));
    }
    for i in 0..4 {
        let step = SVector::<f64, 4>::ith(i, small);
        system
            .input
            .set_column(i, &slope(after(&home, &step), after(&home, &-step)));
    }
    let effort = SMatrix::from_diagonal(&SVector::from([0.1, 10.0, 10.0, 10.0]));
    let gain = lqr(&system, &SMatrix::identity(), &effort).unwrap();
    let control = StateFeedback::towards(home, gain);

    let mut state = home;
    state.pose = state
        .pose
        .plus(&SVector::from([0.8, -0.6, 0.0, 1.0, 0.5, -1.0]));
    for _ in 0..1500 {
        state = after(&state, &control.command(&state).unwrap());
    }
    let left: SVector<f64, 12> = state.minus(&home);
    assert!(left.largest() < 1e-3, "{left}");
}

/// And it needs some mass to push against in every direction. Otherwise, there is no answer to how fast it speeds up.
#[test]
fn a_base_has_to_be_a_body() {
    let of = |x: f64, y: f64, z: f64| Matrix3::from_diagonal(&Vector3::new(x, y, z));
    let is_fine = |mass: f64, center: f64, inertia: Matrix3<f64>| {
        let center = Vector3::new(center, 0.0, 0.0);
        let base = Base {
            mass,
            center,
            inertia,
        };
        match Floating::<f64, 0>::new(base, []) {
            Ok(robot) => robot.base() == &base,
            Err(error) => {
                assert_eq!(error, BadTree::Base);
                false
            }
        }
    };
    assert!(is_fine(1.0, 0.0, Matrix3::identity()));
    // A pole of 1 m that is as thick as a finger.
    assert!(is_fine(1.0, 0.5, of(5e-5, 0.0833, 0.0833)));
    for mass in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
        assert!(!is_fine(mass, 0.0, Matrix3::identity()), "{mass}");
    }
    assert!(!is_fine(1.0, f64::NAN, Matrix3::identity()));
    for (x, y, z) in [
        (1.0, 1.0, 3.0),
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (f64::NAN, 1.0, 1.0),
    ] {
        assert!(!is_fine(1.0, 0.0, of(x, y, z)), "{x} {y} {z}");
    }
}
