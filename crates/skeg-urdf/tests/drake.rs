//! Robots against Drake, which reads the same files on its own. `py/urdf_reference.py` wrote down what it says.

use std::{fs, path::Path};

use skeg::nalgebra::{Matrix3, Quaternion, Rotation3, SVector, UnitQuaternion, Vector3};
use skeg_body::{BadTree, Base, Floating, Joint, Link, Pose, State, Tree, Whole};
use skeg_urdf::{BadRobot, Robot};

/// More joints than any of them has. The rest weighs nothing and hangs on the base, so it changes nothing.
const MOST: usize = 160;

/// The rows of one kind: a name, and numbers.
fn rows<'a>(answers: &'a str, kind: &str) -> Vec<(&'a str, Vec<f64>)> {
    let rows = answers.lines().filter_map(|line| {
        let mut row = line.split('\t');
        (row.next() == Some(kind)).then(|| {
            let name = row.next().unwrap();
            (name, row.map(|x| x.parse().unwrap()).collect())
        })
    });
    rows.collect()
}

/// Infinity if it is not a number, because `f64::max` would pass over that.
fn size(x: f64) -> f64 {
    if x.is_nan() { f64::INFINITY } else { x.abs() }
}

/// The largest errors: of torques compared to the largest one, of places in m and turns, and of the mass and its center.
#[derive(Debug, Default)]
struct Off {
    fixed: f64,
    free: f64,
    places: f64,
    weight: f64,
}

/// Also says whether its base can be free. It cannot if it has no mass.
fn compare(text: &str, answers: &str) -> Result<(Off, bool), BadRobot> {
    let mut robot = Robot::read(text)?;
    let motion = rows(answers, "joint");
    for (name, x) in &motion {
        let joint = robot.joint(name).unwrap();
        if robot.joints()[joint].follows.is_some() {
            robot = robot.hold(name, x[0])?;
        }
    }
    let count = robot.links().len();
    assert!(count <= MOST, "{count}");
    let nothing = Link {
        parent: None,
        joint: Joint::Hinge,
        place: Vector3::zeros(),
        turn: Rotation3::identity(),
        mass: 0.0,
        center: Vector3::zeros(),
        inertia: Matrix3::zeros(),
        rotor: 0.0,
    };
    let links: [_; MOST] =
        std::array::from_fn(|i| robot.links().get(i).copied().unwrap_or(nothing));
    let named = |bad| match bad {
        BadTree::Inertia(i) => BadRobot::Carried {
            joint: robot.joints()[i].name.clone(),
            source: bad,
        },
        _ => BadRobot::Base(bad),
    };
    let (mut q, mut v, mut a) = (SVector::zeros(), SVector::zeros(), SVector::zeros());
    let mut right = SVector::<f64, MOST>::zeros();
    for (name, x) in &motion {
        if let Some(i) = robot.joint(name) {
            (q[i], v[i], a[i], right[i]) = (x[0], x[1], x[2], x[3]);
        }
    }

    let mut off = Off::default();
    let tree = Tree::new(links).map_err(named)?;
    let relative = |error: f64, right: f64| size(error) / right.max(1e-3);
    off.fixed = relative((tree.torques(&q, &v, &a) - right).amax(), right.amax());
    let places = rows(answers, "link");
    // Drake's own files may leave out the world, and some have one that is only there to be left.
    assert!(robot.parts().len().abs_diff(places.len()) <= 1);
    for (name, x) in places {
        let part = robot.part(name).unwrap();
        let (place, turn) = part.link.map_or((part.place, part.turn), |i| {
            (tree.point(&q, i, &part.place), tree.turn(&q, i) * part.turn)
        });
        let right = Matrix3::from_row_slice(&x[3..]);
        off.places = off
            .places
            .max(size((place - Vector3::from_column_slice(&x[..3])).amax()))
            .max(size((turn.matrix() - right).amax()));
    }

    let base = *robot.base();
    let free = match Floating::new(base, links) {
        Err(BadTree::Base) => return Ok((off, false)),
        free => free.map_err(named)?,
    };
    let (_, x) = rows(answers, "free").remove(0);
    let three = |first: usize| Vector3::from_column_slice(&x[first..first + 3]);
    let whole = |first: usize, joints| Whole {
        moving: three(first),
        turning: three(first + 3),
        joints,
    };
    let mut right = SVector::<f64, MOST>::zeros();
    for (name, x) in rows(answers, "torque") {
        if let Some(i) = robot.joint(name) {
            right[i] = x[0];
        }
    }
    let state = State {
        pose: Pose {
            place: three(0),
            turn: UnitQuaternion::new_normalize(Quaternion::new(x[3], x[4], x[5], x[6])),
        },
        positions: q,
        speeds: whole(7, v),
    };
    let ours = free.forces(&state, &whole(13, a));
    let right = whole(19, right);
    let largest = right
        .moving
        .amax()
        .max(right.turning.amax())
        .max(right.joints.amax());
    let error = size((ours.moving - right.moving).amax())
        .max(size((ours.turning - right.turning).amax()))
        .max(size((ours.joints - right.joints).amax()));
    off.free = relative(error, largest);
    let (_, x) = rows(answers, "center").remove(0);
    let center = free.center_of_mass(&state) - Vector3::from_column_slice(&x[1..]);
    off.weight = size(free.total_mass() - x[0]).max(size(center.amax()));
    Ok((off, true))
}

/// Files in `tests/robots`: their names, and the text of each with the answers of Drake.
macro_rules! robots {
    ($($name:literal),*) => {
        [$((
            $name,
            include_str!(concat!("robots/", $name, ".urdf")),
            include_str!(concat!("robots/", $name, ".txt")),
        )),*]
    };
}

fn all_agree(robots: &[(&str, &str, &str)], can_be_free: bool) {
    for (name, text, answers) in robots {
        let (off, is_free) = compare(text, answers).unwrap();
        println!("{name}: {off:?}");
        assert_eq!(is_free, can_be_free, "{name}");
        assert!(off.fixed < 1e-12 && off.free < 1e-12, "{name}: {off:?}");
        assert!(off.places < 1e-12 && off.weight < 1e-12, "{name}: {off:?}");
    }
}

#[test]
fn robots_do_the_same_as_in_drake() {
    all_agree(&robots!["ur5e", "odd", "walker"], true);
}

/// `textbook.rs` compares them with their equations. They stand on the ground, which weighs nothing here.
#[test]
fn textbook_systems_do_the_same_as_in_drake() {
    let robots = robots![
        "pendulum",
        "acrobot",
        "cart_pole",
        "cart_two_poles",
        "furuta",
        "reaction_wheel",
        "bead_on_beam",
        "spherical_pendulum"
    ];
    all_agree(&robots, false);
}

/// See `py/urdf_reference.py` for how to get them.
#[test]
#[ignore = "needs robots that are not in the repository"]
fn real_robots_do_the_same_as_in_drake() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../output/urdf");
    let mut files: Vec<_> = fs::read_dir(folder)
        .expect("py/urdf_reference.py --real writes them")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|kind| kind == "urdf"))
        .collect();
    files.sort();
    let (mut same, mut free, mut wrong, mut doubtful) = (0, 0, Vec::new(), 0);
    for path in &files {
        let name = path.file_stem().unwrap().to_string_lossy();
        let text = fs::read_to_string(path).unwrap();
        let Ok(answers) = fs::read_to_string(path.with_extension("txt")) else {
            println!("{name}: no answer of Drake, {:?}", Robot::read(&text).err());
            continue;
        };
        match compare(&text, &answers) {
            Ok((off, is_free)) => {
                let worst = off.fixed.max(off.free).max(off.places).max(off.weight);
                if worst < 1e-9 {
                    same += 1;
                    free += usize::from(is_free);
                } else if !Robot::read(&text).unwrap().doubtful().is_empty() {
                    // Drake replaces what no body has.
                    doubtful += 1;
                    println!("{name}: {off:?}, but Drake did not use the numbers of the file");
                } else {
                    wrong.push(format!("{name}: {off:?}"));
                }
            }
            Err(bad) => {
                use std::error::Error;
                let why = bad.source().map(ToString::to_string).unwrap_or_default();
                println!("{name}: refused. {bad} {why}");
            }
        }
    }
    println!(
        "{same} of {} robots are the same, {free} of them also with a free base. {doubtful} have numbers that Drake replaces",
        files.len()
    );
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_base_is_what_is_fixed_to_the_first_link() {
    let robot = Robot::read(include_str!("robots/walker.urdf")).unwrap();
    let Base { mass, center, .. } = robot.base();
    assert!((mass - 8.3).abs() < 1e-12);
    let right = (Vector3::new(0.02, 0.0, 0.1) * 8.0 + Vector3::new(0.1, 0.02, 0.2) * 0.3) / 8.3;
    assert!((center - right).amax() < 1e-12);
}
