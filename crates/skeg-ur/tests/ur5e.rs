//! A UR5e against Drake, with the numbers of its maker.

#[path = "../../skeg-body/tests/common/mod.rs"]
mod common;

use common::{Answers, Largest, matrix, vector};
use skeg::{
    Controller, Elapsed,
    nalgebra::{Matrix3, SVector, Vector3},
    sim::rk4,
};
use skeg_body::{Follow, Joints, Tree, Wanted};
use skeg_ur::{Ur, ur5e};

const CASES: usize = 100;

fn arm() -> Tree<f64, 6> {
    Tree::new(ur5e::links()).unwrap()
}

/// The arm in some state, some with a load of 5 kg, and some on a ceiling.
struct Case {
    tree: Tree<f64, 6>,
    q: SVector<f64, 6>,
    v: SVector<f64, 6>,
    a: SVector<f64, 6>,
}

fn each(mut check: impl FnMut(&Case, &dyn Fn(&str) -> Vec<f64>)) {
    let answers = Answers::read(include_str!("reference/ur5e.txt"));
    let mut kinds = [0; 2];
    for case in 0..CASES {
        let get = |name: &str| answers.case(&format!("arm.{name}"), case, CASES).to_vec();
        let mut links = ur5e::links();
        if get("loaded")[0] > 0.5 {
            let inertia = Matrix3::from_diagonal(&Vector3::new(0.01, 0.02, 0.015));
            links[5] = links[5].with_load(5.0, &Vector3::new(0.0, 0.02, 0.05), &inertia);
            kinds[0] += 1;
        }
        let mut tree = Tree::new(links).unwrap();
        if get("hanging")[0] > 0.5 {
            tree = tree.with_gravity(Vector3::new(0.0, 0.0, 9.81));
            kinds[1] += 1;
        }
        let (q, v, a) = (vector(&get("q")), vector(&get("v")), vector(&get("a")));
        check(&Case { tree, q, v, a }, &get);
    }
    assert!(kinds[0] == 25 && kinds[1] == 20);
}

#[test]
fn a_ur5e_needs_the_same_torques_as_in_drake() {
    let (mut fine, mut rough) = (0.0_f64, 0.0_f64);
    each(|Case { tree, q, v, a }, drake| {
        let right = vector::<6>(&drake("torques"));
        fine = fine.max((tree.torques(q, v, a) - right).largest());
        let ours = tree
            .cast::<f32>()
            .torques(&q.cast::<f32>(), &v.cast(), &a.cast());
        rough = rough.max((ours.cast::<f64>() - right).largest());
    });
    println!("off by {fine:.1e} N m in f64 and {rough:.1e} N m in f32");
    assert!(fine < 1e-9 && rough < 1e-4, "{fine} {rough}");
}

#[test]
fn an_arm_that_is_stretched_out_is_heavy() {
    let right = SVector::from([0.0, -59.756, -18.439, 0.0, 0.0, 0.0]);
    let ours = arm().holding(&SVector::<f64, 6>::zeros());
    assert!((ours - right).largest() < 1e-3, "{ours}");
}

#[test]
fn a_ur5e_weighs_the_same_as_in_drake() {
    let mut worst = [0.0_f64; 3];
    each(|Case { tree, q, v, a }, drake| {
        let right = matrix::<6, 6>(&drake("mass"));
        worst[0] = worst[0].max((tree.mass(q) - right).largest());
        let torques = vector::<6>(&drake("torques"));
        worst[1] = worst[1].max((tree.accelerations(q, v, &torques) - a).largest());
        let rough = tree
            .cast::<f32>()
            .accelerations(&q.cast::<f32>(), &v.cast(), &torques.cast());
        worst[2] = worst[2].max((rough.cast::<f64>() - a).largest());
    });
    println!("mass, accelerations and those in f32 are off by {worst:?}");
    assert!(
        worst[0] < 1e-9 && worst[1] < 1e-9 && worst[2] < 1e-3,
        "{worst:?}"
    );
}

#[test]
fn a_ur5e_is_where_drake_says() {
    const POINT: Vector3<f64> = Vector3::new(0.1, -0.05, 0.2);
    each(|Case { tree, q, v, .. }, drake| {
        let off = [
            (tree.point(q, 5, &POINT) - vector::<3>(&drake("point"))).largest(),
            (tree.jacobian(q, 5, &POINT) - matrix::<6, 6>(&drake("jacobian"))).largest(),
            (tree.center_of_mass(q) - vector::<3>(&drake("center"))).largest(),
            (SVector::from(tree.energy(q, v)) - vector::<2>(&drake("energy"))).largest(),
        ];
        assert!(off.iter().all(|off| *off < 1e-9), "{off:?}");
    });
}

/// From the maker's own kinematics, stretched out to the side, and upright.
#[test]
fn the_tool_of_a_ur5e_is_where_the_maker_says() {
    use core::f64::consts::FRAC_PI_2;
    let arm = arm();
    let upright = SVector::from([0.0, -FRAC_PI_2, 0.0, -FRAC_PI_2, 0.0, 0.0]);
    for (q, right) in [
        (SVector::zeros(), [-0.8172, -0.2329, 0.0628]),
        (upright, [0.0, -0.2329, 1.0794]),
    ] {
        let place = arm.point(&q, 5, &Vector3::<f64>::zeros());
        assert!((place - Vector3::from(right)).largest() < 1e-9, "{place}");
    }
}

#[test]
fn an_arm_that_swings_freely_keeps_its_energy() {
    let arm = arm();
    let mut state = SVector::<f64, 12>::zeros();
    let split = |x: &SVector<f64, 12>| -> [SVector<f64, 6>; 2] {
        [
            x.fixed_rows::<6>(0).into_owned(),
            x.fixed_rows::<6>(6).into_owned(),
        ]
    };
    let energy = |x: &SVector<f64, 12>| {
        let [q, v] = split(x);
        arm.energy(&q, &v).iter().sum::<f64>()
    };
    let (start, mut worst, mut fastest) = (energy(&state), 0.0_f64, 0.0_f64);
    for _ in 0..10_000 {
        let rates = |x: &SVector<f64, 12>| {
            let [q, v] = split(x);
            let change = arm.accelerations(&q, &v, &SVector::zeros());
            SVector::from_fn(|i, _| if i < 6 { v[i] } else { change[i - 6] })
        };
        state = rk4(rates, &state, 0.0005);
        worst = worst.max((energy(&state) - start).abs());
        fastest = fastest.max(state.fixed_rows::<6>(6).largest());
    }
    println!("off by {worst:.1e} J, up to {fastest:.0} rad/s");
    assert!(worst < 1e-5 && fastest > 10.0, "{worst}");
}

/// Who holds the arm against gravity.
#[derive(Clone, Copy, PartialEq)]
enum Robot {
    /// Nobody but the controller, as for most robots.
    Plain,
    /// The robot itself, and it gets what `Ur` says.
    Wrapped,
    /// The robot itself, but it gets the full torques all the same.
    Misunderstood,
}

/// The largest error in rad while all joints swing back and forth for 5 s. The controller runs in `f32`, 500 times per second.
fn follow(robot: Robot) -> f64 {
    use core::f64::consts::FRAC_PI_2 as QUARTER;
    let arm = arm();
    let mut control = Follow::new(arm.cast::<f32>(), SVector::repeat(400.0));
    let ur = Ur::<f32>::ur5e();
    let home = SVector::from([0.0, -QUARTER, QUARTER, -QUARTER, -QUARTER, 0.0]);
    let path = |t: f64| Wanted {
        positions: home + SVector::repeat(0.5 * (2.0 * t).sin()),
        speeds: SVector::repeat((2.0 * t).cos()),
        accelerations: SVector::repeat(-2.0 * (2.0 * t).sin()),
    };
    let (mut q, mut v) = (path(0.0).positions, path(0.0).speeds);
    let mut worst = 0.0_f64;
    for k in 0..2500 {
        let wanted = path(f64::from(k) * 0.002);
        worst = worst.max((wanted.positions - q).largest());
        let joints = Joints {
            positions: q.cast::<f32>(),
            speeds: v.cast(),
        };
        let wanted = Wanted {
            positions: wanted.positions.cast(),
            speeds: wanted.speeds.cast(),
            accelerations: wanted.accelerations.cast(),
        };
        let torques = control
            .step(&(joints, wanted), Elapsed::seconds(0.002))
            .unwrap();
        let sent = if robot == Robot::Wrapped {
            ur.command(&joints, &torques).unwrap().direct_torque
        } else {
            torques
        };
        for torque in torques.iter().zip(ur5e::TORQUES) {
            assert!(f64::from(torque.0.abs()) < torque.1, "{torques}");
        }
        for _ in 0..4 {
            let rates = |x: &SVector<f64, 12>| {
                let (q, v) = (
                    x.fixed_rows::<6>(0).into_owned(),
                    x.fixed_rows::<6>(6).into_owned(),
                );
                let mut pushed = sent.cast::<f64>();
                if robot != Robot::Plain {
                    pushed += arm.holding(&q);
                }
                let change = arm.accelerations(&q, &v, &pushed);
                SVector::from_fn(|i, _| if i < 6 { v[i] } else { change[i - 6] })
            };
            let start = SVector::<f64, 12>::from_fn(|i, _| if i < 6 { q[i] } else { v[i - 6] });
            let end = rk4(rates, &start, 0.0005);
            (q, v) = (
                end.fixed_rows::<6>(0).into_owned(),
                end.fixed_rows::<6>(6).into_owned(),
            );
        }
    }
    worst
}

#[test]
fn a_robot_that_takes_full_torques_stays_on_the_path() {
    let worst = follow(Robot::Plain);
    println!("{worst:.1e} rad off");
    assert!(worst < 1e-3, "{worst}");
}

#[test]
fn a_ur_stays_on_the_path_through_its_wrapper() {
    let worst = follow(Robot::Wrapped);
    println!("{worst:.1e} rad off");
    assert!(worst < 1e-3, "{worst}");
}

/// The mistake that the wrapper is there to prevent.
#[test]
fn a_ur_without_the_wrapper_does_not() {
    let worst = follow(Robot::Misunderstood);
    println!("{worst:.2} rad off");
    assert!(worst > 0.1, "{worst}");
}

#[test]
fn too_much_is_cut_off_with_gravity_counted() {
    let ur = Ur::<f64>::ur5e();
    let still = Joints {
        positions: SVector::zeros(),
        speeds: SVector::zeros(),
    };
    let wanted = SVector::from([0.0, 200.0, -10.0, 0.0, 0.0, -30.0]);
    let command = ur.command(&still, &wanted).unwrap();
    let reached = SVector::from([0.0, 150.0, -10.0, 0.0, 0.0, -28.0]);
    assert!((command.reached - reached).largest() < 1e-12, "{command:?}");
    let sent = SVector::from([0.0, 150.0 + 59.756, -10.0 + 18.439, 0.0, 0.0, -28.0]);
    assert!(
        (command.direct_torque - sent).largest() < 1e-3,
        "{command:?}"
    );
}

#[test]
fn nonsense_is_not_sent() {
    let ur = Ur::<f64>::ur5e();
    let (zero, broken) = (SVector::zeros(), SVector::repeat(f64::NAN));
    let joints = |positions, speeds| Joints { positions, speeds };
    assert!(ur.command(&joints(zero, zero), &zero).is_some());
    assert_eq!(ur.command(&joints(broken, zero), &zero), None);
    assert_eq!(ur.command(&joints(zero, broken), &zero), None);
    assert_eq!(ur.command(&joints(zero, zero), &broken), None);
}

#[test]
fn base_is_turned() {
    let place = Ur::in_base(&Vector3::new(-0.8172, -0.2329, 0.0628));
    assert!((place - Vector3::new(0.8172, 0.2329, 0.0628)).largest() < 1e-15);
}
