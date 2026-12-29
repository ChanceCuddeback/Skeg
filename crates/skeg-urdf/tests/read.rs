//! What a file can say, what it must not, and what comes out.

use std::{error::Error, process::Command};

use skeg::nalgebra::{Matrix3, Rotation3, SVector, Vector3};
use skeg_body::BadTree;
use skeg_ur::ur5e;
use skeg_urdf::{BadRobot, Robot};

#[path = "written/odd.rs"]
mod odd;

const ODD: &str = include_str!("robots/odd.urdf");
const UR5E: &str = include_str!("robots/ur5e.urdf");
const WALKER: &str = include_str!("robots/walker.urdf");

/// A robot with these joints between links that weigh something.
fn small(links: &[&str], joints: &str) -> String {
    let links = links.iter().fold(String::new(), |all, name| {
        all + &format!(
            r#"<link name="{name}"><inertial><origin xyz="0.1 0 0"/><mass value="1"/>
            <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial></link>"#
        )
    });
    format!(r#"<robot name="small">{links}{joints}</robot>"#)
}

fn joint(name: &str, kind: &str, parent: &str, child: &str, more: &str) -> String {
    format!(
        r#"<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>{more}</joint>"#
    )
}

/// The maker's file, and what `skeg-ur` has from the maker's tables.
#[test]
fn a_ur5e_is_the_one_that_was_written_by_hand() {
    let robot = Robot::read(UR5E).unwrap();
    assert_eq!(robot.name(), "ur5e");
    assert_eq!(robot.doubtful().len(), 0);
    let mut right = ur5e::links();
    // The file starts with the axes that point ahead, and the tables with those of the controller.
    right[0].turn = Rotation3::from_axis_angle(&Vector3::z_axis(), core::f64::consts::PI);
    assert_eq!(robot.links().len(), 6);
    for (ours, right) in robot.links().iter().zip(&right) {
        assert_eq!((ours.parent, ours.joint), (right.parent, right.joint));
        assert!((ours.place - right.place).amax() < 1e-9);
        assert!((ours.turn.matrix() - right.turn.matrix()).amax() < 1e-9);
        assert!((ours.mass - right.mass).abs() < 1e-12);
        assert!((ours.center - right.center).amax() < 1e-12);
        assert!((ours.inertia - right.inertia).amax() < 1e-12);
    }
    for (joint, most) in robot.joints().iter().zip(ur5e::TORQUES) {
        assert!((joint.strongest.unwrap() - most).abs() < 1e-12);
        assert!((joint.fastest.unwrap() - ur5e::SPEED).abs() < 1e-12);
    }
    let tool = robot.part("tool0").unwrap();
    assert_eq!(tool.link, Some(5));
    assert!((tool.turn.matrix() - Matrix3::identity()).amax() < 1e-12);
}

#[test]
fn joints_come_after_what_carries_them_and_else_as_in_the_file() {
    let robot = Robot::read(ODD).unwrap();
    let names: Vec<_> = robot.joints().iter().map(|joint| &*joint.name).collect();
    let right = [
        "shoulder",
        "lift",
        "wrist",
        "finger",
        "other_finger",
        "antenna",
    ];
    assert_eq!(names, right);
    let parents: Vec<_> = robot.links().iter().map(|link| link.parent).collect();
    let right = [None, Some(0), Some(1), Some(2), Some(2), None];
    assert_eq!(parents, right);
    assert_eq!(robot.joint("wrist"), Some(2));
    assert_eq!(robot.joint("tip_fixed"), None);
}

#[test]
fn it_says_what_the_file_says_about_a_joint() {
    let robot = Robot::read(ODD).unwrap();
    let joint = |name| &robot.joints()[robot.joint(name).unwrap()];
    let near = |ours: Option<f64>, right: f64| ours.is_some_and(|x| (x - right).abs() < 1e-15);
    let wrist = joint("wrist");
    let [low, high] = wrist.ends.unwrap();
    assert!(near(Some(low), -1.5) && near(Some(high), 2.0));
    assert!(near(wrist.strongest, 12.0) && near(wrist.fastest, 4.0));
    assert!(near(Some(wrist.damping), 0.2) && near(Some(wrist.friction), 0.05));
    assert_eq!(joint("shoulder").ends, None);
    assert!(near(joint("shoulder").strongest, 80.0));
    // The file says nothing about it.
    let antenna = joint("antenna");
    assert_eq!(
        (antenna.ends, antenna.strongest, antenna.fastest),
        (None, None, None)
    );
    // Its motor is as strong as the file says, until it is too fast.
    let motor = wrist.motor().unwrap();
    assert!((motor.does(50.0, 3.9) - 12.0).abs() < 1e-15 && motor.does(50.0, 4.1).abs() < 1e-15);
    assert_eq!(antenna.motor(), None);
    assert_eq!(joint("other_finger").follows.as_deref(), Some("finger"));
    assert_eq!(wrist.follows, None);
}

/// If a joint does not move, it does not matter whether it could.
#[test]
fn a_joint_that_is_held_is_one_that_does_not_move() {
    let robot = Robot::read(ODD)
        .unwrap()
        .hold("other_finger", 0.01)
        .unwrap();
    let whole = robot.tree::<5>().unwrap();
    // A hinge and a slider in the middle, and one that hangs on the base.
    for (held, at) in [(0, 0.7), (1, 0.2), (2, -0.9), (4, 1.3)] {
        let name = robot.joints()[held].name.clone();
        let less = robot.clone().hold(&name, at).unwrap();
        assert_eq!(less.joint(&name), None);
        let kept: Vec<_> = (0..5).filter(|i| *i != held).collect();
        let grow = |x: [f64; 4], at| {
            let mut all = SVector::<f64, 5>::zeros();
            all[held] = at;
            for (i, x) in kept.iter().zip(x) {
                all[*i] = x;
            }
            all
        };
        let (q, v, a) = (
            [0.3, 0.1, -0.7, 0.02],
            [1.0, -0.5, 0.8, 0.3],
            [2.0, 3.0, -4.0, 1.0],
        );
        let all = whole.torques(&grow(q, at), &grow(v, 0.0), &grow(a, 0.0));
        let tree = less.tree::<4>().unwrap();
        let ours = tree.torques(&q.into(), &v.into(), &a.into());
        for (i, k) in kept.iter().enumerate() {
            assert!((ours[i] - all[*k]).abs() < 1e-12, "{name}: {ours} {all}");
        }
        // Everything is still where it was.
        for (part, before) in less.parts().iter().zip(robot.parts()) {
            let ours = part.link.map_or(part.place, |i| {
                tree.point(&SVector::from(q), i, &part.place)
            });
            let right = before.link.map_or(before.place, |i| {
                whole.point(&grow(q, at), i, &before.place)
            });
            assert_eq!(part.name, before.name);
            assert!((ours - right).amax() < 1e-12, "{name}: {}", part.name);
        }
    }
}

#[test]
fn a_finger_that_follows_has_to_be_held() {
    let robot = Robot::read(ODD).unwrap();
    let bad = robot.tree::<6>().unwrap_err();
    assert!(
        matches!(&bad, BadRobot::Follows { joint, other } if joint == "other_finger" && other == "finger"),
        "{bad}"
    );
    assert!(matches!(robot.rust_source(), Err(BadRobot::Follows { .. })));
    assert!(matches!(
        robot.clone().hold("tip_fixed", 0.0),
        Err(BadRobot::NoJoint(name)) if name == "tip_fixed"
    ));
    assert!(matches!(
        robot.hold("finger", f64::NAN),
        Err(BadRobot::Position(_))
    ));
}

#[test]
fn the_number_of_joints_has_to_fit() {
    let robot = Robot::read(UR5E).unwrap();
    assert!(robot.tree::<6>().is_ok());
    let bad = robot.tree::<7>().unwrap_err();
    assert_eq!(bad.to_string(), "the robot has 6 joints, and not 7");
}

#[test]
fn a_base_can_be_free() {
    let robot = Robot::read(WALKER).unwrap();
    let mass = robot.floating::<4>().unwrap().total_mass();
    assert!((mass - 12.7).abs() < 1e-12, "{mass}");
    // Its feet are links of the file, but nothing that moves.
    let foot = robot.part("right_foot").unwrap();
    assert_eq!((foot.link, robot.joint("right_knee")), (Some(3), Some(3)));
    assert_eq!(robot.part("world"), None);
    // A base without mass cannot.
    let light = joint("j", "revolute", "world", "a", "");
    let robot = Robot::read(&small(&["a"], &light)).unwrap();
    assert!(robot.tree::<1>().is_ok());
    assert!(matches!(
        robot.floating::<1>(),
        Err(BadRobot::Base(BadTree::Base))
    ));
}

#[test]
fn what_is_no_tree_of_hinges_and_sliders_is_refused() {
    let read = |links: &[&str], joints: &[String]| {
        Robot::read(&small(links, &joints.concat())).unwrap_err()
    };
    let turns = |name, parent, child| joint(name, "revolute", parent, child, "");
    let refused = |bad: BadRobot, message: &str| assert_eq!(bad.to_string(), message);
    refused(read(&["a", "a"], &[]), "there are two of `a`");
    refused(
        read(
            &["a", "b", "c"],
            &[turns("j", "a", "b"), turns("j", "b", "c")],
        ),
        "there are two of `j`",
    );
    refused(
        read(&["a"], &[turns("j", "a", "b")]),
        "joint `j` needs a link `b`, and there is none",
    );
    refused(
        read(
            &["a", "b", "c"],
            &[
                turns("i", "a", "b"),
                turns("j", "a", "c"),
                turns("k", "b", "c"),
            ],
        ),
        "two joints hold link `c`",
    );
    refused(
        read(&["b", "a"], &[]),
        r#"exactly one link must hang on no joint, but these do: ["a", "b"]"#,
    );
    refused(
        read(&["a", "b"], &[turns("i", "a", "b"), turns("j", "b", "a")]),
        "exactly one link must hang on no joint, but these do: []",
    );
    refused(
        read(
            &["a", "b", "c"],
            &[turns("i", "b", "c"), turns("j", "c", "b")],
        ),
        r#"nothing holds these joints: ["i", "j"]"#,
    );
    for kind in ["planar", "floating"] {
        refused(
            read(&["a", "b"], &[joint("j", kind, "a", "b", "")]),
            &format!("joint `j` is {kind}, and there is nothing like that in skeg-body"),
        );
    }
    let with = |more| read(&["a", "b"], &[joint("j", "revolute", "a", "b", more)]);
    refused(
        with(r#"<axis xyz="0 0 0"/>"#),
        "the axis of joint `j` has no direction",
    );
    refused(
        with(r#"<limit lower="1" upper="-1" effort="1" velocity="1"/>"#),
        "the lower end of joint `j` is above the upper one",
    );
}

#[test]
fn what_is_no_urdf_says_why() {
    for text in [
        "",
        "robot",
        "<robot><link/></robot>",
        "<robot><link name=\"a\"><visual></link></robot>",
        "<robot><link name=\"a\"/>",
    ] {
        let bad = Robot::read(text).unwrap_err();
        assert!(matches!(bad, BadRobot::Syntax(_)), "{text}: {bad}");
        assert!(bad.source().is_some());
    }
    let heavy = small(&["a"], "").replace(r#"mass value="1""#, r#"mass value="-1""#);
    assert!(matches!(Robot::read(&heavy), Err(BadRobot::Mass(name)) if name == "a"));
}

/// Shapes and colors do not matter here, so mistakes in them must not either. The first two are in files of iCub, Romeo and Go2.
#[test]
fn how_it_looks_does_not_matter() {
    let plain = small(&["a", "b"], &joint("j", "revolute", "a", "b", ""));
    let shape = r#"<geometry><box size="1 1 1"/></geometry>"#;
    for looks in [
        format!(r#"<visual>{shape}<material name="x"><texture/></material></visual>"#),
        format!(r#"<visual>{shape}<material name="x"/><material name="y"/></visual>"#),
        "<visual/><collision><geometry><mesh/></geometry></collision>".into(),
    ] {
        let text = plain.replace("</inertial>", &format!("</inertial>{looks}"));
        assert_ne!(text, plain);
        assert_eq!(Robot::read(&text).unwrap(), Robot::read(&plain).unwrap());
    }
    let named = plain.replace(
        "<link name=\"a\"",
        "<material><texture/></material><link name=\"a\"",
    );
    assert_eq!(Robot::read(&named).unwrap(), Robot::read(&plain).unwrap());
}

#[test]
fn what_no_body_weighs_is_not_hidden() {
    let hinge = joint("j", "revolute", "a", "b", "");
    let hidden = joint("k", "fixed", "b", "c", "");
    let text = small(&["a", "b", "c"], &[&*hinge, &*hidden].concat());
    assert_eq!(Robot::read(&text).unwrap().doubtful().len(), 0);
    // The last one.
    let at = text.rfind(r#"izz="0.01""#).unwrap();
    let flat = format!("{}izz=\"0.03\"{}", &text[..at], &text[at + 10..]);
    let robot = Robot::read(&flat).unwrap();
    assert_eq!(robot.doubtful(), ["c"]);
    assert!(robot.tree::<1>().is_ok());
    // Alone on its joint, it is refused.
    let alone = flat.replace(r#""k" type="fixed""#, r#""k" type="revolute""#);
    let bad = Robot::read(&alone).unwrap().tree::<2>().unwrap_err();
    assert!(
        matches!(&bad, BadRobot::Carried { joint, source: BadTree::Inertia(1) } if joint == "k"),
        "{bad}"
    );
    // An inertia without a mass.
    let at = text.rfind(r#"value="1""#).unwrap();
    let light = format!("{}value=\"0\"{}", &text[..at], &text[at + 9..]);
    assert_eq!(Robot::read(&light).unwrap().doubtful(), ["c"]);
}

/// The module for a chip. `cargo fmt` has changed how it looks, and another computer may round sines differently.
#[test]
fn what_is_written_is_the_same_robot() {
    let robot = Robot::read(ODD)
        .unwrap()
        .hold("other_finger", 0.02)
        .unwrap();
    let bare = |text: &str| -> String {
        text.chars()
            .filter(|x| !x.is_whitespace() && !",.-e0123456789".contains(*x))
            .collect()
    };
    assert_eq!(
        bare(&robot.rust_source().unwrap()),
        bare(include_str!("written/odd.rs")),
        "write it again: cd crates/skeg-urdf; \
         cargo run -- tests/robots/odd.urdf --hold other_finger=0.02 > tests/written/odd.rs; cargo fmt"
    );
    let near =
        |ours: &[f64], right: &[f64]| ours.iter().zip(right).all(|(x, y)| (x - y).abs() < 1e-12);
    for (ours, right) in robot.links().iter().zip(&odd::links()) {
        assert_eq!((ours.parent, ours.joint), (right.parent, right.joint));
        assert!(near(&[ours.mass, ours.rotor], &[right.mass, right.rotor]));
        assert!(near(ours.place.as_slice(), right.place.as_slice()));
        assert!(near(
            ours.turn.matrix().as_slice(),
            right.turn.matrix().as_slice()
        ));
        assert!(near(ours.center.as_slice(), right.center.as_slice()));
        assert!(near(ours.inertia.as_slice(), right.inertia.as_slice()));
    }
    let (ours, right) = (robot.base(), odd::base());
    assert!(near(&[ours.mass], &[right.mass]));
    assert!(near(ours.center.as_slice(), right.center.as_slice()));
    assert!(near(ours.inertia.as_slice(), right.inertia.as_slice()));
    for (i, joint) in robot.joints().iter().enumerate() {
        assert_eq!(joint.name, odd::NAMES[i]);
        assert_eq!(joint.ends, odd::ENDS[i]);
        assert_eq!(joint.strongest, odd::STRONGEST[i]);
        assert_eq!(joint.fastest, odd::FASTEST[i]);
    }
    for part in robot.parts() {
        let (link, place, turn) = odd::part(&part.name).unwrap();
        assert_eq!(part.link, link);
        assert!(near(part.place.as_slice(), place.as_slice()));
        assert!(near(
            part.turn.matrix().as_slice(),
            turn.matrix().as_slice()
        ));
    }
    assert_eq!(odd::part("nothing"), None);
}

#[test]
fn the_program_writes_it_or_says_why_not() {
    let run = |words: &[&str]| {
        let robots = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/robots");
        let done = Command::new(env!("CARGO_BIN_EXE_skeg-urdf"))
            .current_dir(robots)
            .args(words)
            .output()
            .unwrap();
        let text = |bytes: &[u8]| String::from_utf8(bytes.to_vec()).unwrap();
        (
            done.status.success(),
            text(&done.stdout),
            text(&done.stderr),
        )
    };
    let (is_fine, source, said) = run(&["odd.urdf", "--hold", "other_finger=0.02"]);
    assert!(is_fine && said.contains("2 wrist"), "{said}");
    let robot = Robot::read(ODD)
        .unwrap()
        .hold("other_finger", 0.02)
        .unwrap();
    assert_eq!(source, robot.rust_source().unwrap());
    for (words, why) in [
        (&["odd.urdf"][..], "follows `finger`"),
        (&["odd.urdf", "--hold", "other_finger"], "JOINT=POSITION"),
        (&["none.urdf"], "cannot read none.urdf"),
        (&["odd.txt"], "not a URDF file"),
        (&[], "which file?"),
    ] {
        let (is_fine, source, said) = run(words);
        assert!(
            !is_fine && source.is_empty() && said.contains(why),
            "{said}"
        );
    }
}
