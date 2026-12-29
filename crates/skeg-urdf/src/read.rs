use std::collections::{HashMap, HashSet};

use quick_xml::{Reader, Writer, events::Event};
use skeg::nalgebra::{Matrix3, Rotation3, Vector3};
use skeg_body::{Base, Joint, Link, Tree};
use urdf_rs::JointType;

use crate::{BadRobot, JointInfo, Part, Robot, robot::Frame};

/// Files for Drake hang robots on this one without listing it.
const WORLD: &str = "world";

pub(crate) fn read(text: &str) -> Result<Robot, BadRobot> {
    let bare = without_looks(text).map_err(|bad| BadRobot::Syntax(bad.into()))?;
    let mut file = urdf_rs::read_from_string(&bare).map_err(|bad| BadRobot::Syntax(bad.into()))?;
    let first = add_world_and_find_first(&mut file)?;
    let bodies: HashMap<_, _> = file
        .links
        .iter()
        .map(|link| Ok((link.name.as_str(), body(link)?)))
        .collect::<Result<_, BadRobot>>()?;

    let mut robot = Robot {
        name: file.name.clone(),
        base: Base {
            mass: 0.0,
            center: Vector3::zeros(),
            inertia: Matrix3::zeros(),
        },
        links: Vec::new(),
        joints: Vec::new(),
        parts: Vec::new(),
        doubtful: file
            .links
            .iter()
            .filter(|link| !is_of_a_body(&bodies[link.name.as_str()]))
            .map(|link| link.name.clone())
            .collect(),
    };
    let mut waiting: Vec<_> = file.joints.iter().collect();
    // A base that is free hangs on the world with a floating joint in some files.
    let is_empty = |body: &Base<f64>| body.mass <= 0.0 && body.inertia.amax() <= 0.0;
    let mut on_first = waiting.iter().filter(|joint| joint.parent.link == first);
    let first = match (on_first.next(), on_first.next()) {
        (Some(only), None)
            if only.joint_type == JointType::Floating && is_empty(&bodies[first.as_str()]) =>
        {
            let base = only.child.link.clone();
            waiting.retain(|joint| joint.parent.link != first);
            base
        }
        _ => first,
    };
    robot.fix(None, &bodies[first.as_str()]);
    robot.parts.push(part(first, None, Frame::origin()));

    // The first one in the file that hangs on something that is there already.
    while let Some((i, on)) = waiting
        .iter()
        .enumerate()
        .find_map(|(i, joint)| Some((i, robot.part(&joint.parent.link)?.clone())))
    {
        add(&mut robot, waiting.remove(i), &on, &bodies)?;
    }
    if waiting.is_empty() {
        Ok(robot)
    } else {
        let names = waiting.iter().map(|joint| joint.name.clone());
        Err(BadRobot::Circle(names.collect()))
    }
}

/// The same file without shapes and colors. Nothing here needs them, and `urdf-rs` refuses the whole robot if there is a mistake in one.
fn without_looks(text: &str) -> Result<String, quick_xml::Error> {
    let is_look = |name: &[u8]| matches!(name, b"visual" | b"collision" | b"material");
    let (mut reader, mut writer) = (Reader::from_str(text), Writer::new(Vec::new()));
    loop {
        match reader.read_event()? {
            Event::Eof => break,
            Event::Start(tag) if is_look(tag.name().as_ref()) => {
                reader.read_to_end(tag.name())?;
            }
            Event::Empty(tag) if is_look(tag.name().as_ref()) => {}
            event => writer.write_event(event)?,
        }
    }
    // It was a `str` before, and only whole tags are gone.
    Ok(String::from_utf8_lossy(&writer.into_inner()).into_owned())
}

/// Checks how links and joints hang together, and says which link hangs on nothing.
fn add_world_and_find_first(file: &mut urdf_rs::Robot) -> Result<String, BadRobot> {
    let mut links = HashSet::new();
    if let Some(link) = file.links.iter().find(|link| !links.insert(&*link.name)) {
        return Err(BadRobot::Twice(link.name.clone()));
    }
    let mut names = HashSet::new();
    if let Some(joint) = file.joints.iter().find(|joint| !names.insert(&*joint.name)) {
        return Err(BadRobot::Twice(joint.name.clone()));
    }
    let is_missing =
        !links.contains(WORLD) && file.joints.iter().any(|joint| joint.parent.link == WORLD);
    if is_missing {
        links.insert(WORLD);
    }
    let mut held = HashSet::new();
    for joint in &file.joints {
        for link in [&joint.parent.link, &joint.child.link] {
            if !links.contains(link.as_str()) {
                return Err(BadRobot::NoLink {
                    joint: joint.name.clone(),
                    link: link.clone(),
                });
            }
        }
        if !held.insert(joint.child.link.as_str()) {
            return Err(BadRobot::TwoParents(joint.child.link.clone()));
        }
    }
    let mut roots: Vec<_> = links
        .difference(&held)
        .map(|name| (*name).to_owned())
        .collect();
    if is_missing {
        file.links.push(urdf_rs::Link {
            name: WORLD.into(),
            inertial: urdf_rs::Inertial::default(),
            visual: Vec::new(),
            collision: Vec::new(),
        });
    }
    if roots.len() == 1 {
        Ok(roots.remove(0))
    } else {
        roots.sort();
        Err(BadRobot::Roots(roots))
    }
}

/// Adds a joint and the link that it holds.
fn add(
    robot: &mut Robot,
    joint: &urdf_rs::Joint,
    on: &Part,
    bodies: &HashMap<&str, Base<f64>>,
) -> Result<(), BadRobot> {
    let here = Frame {
        place: on.place,
        turn: on.turn,
    }
    .then(&frame(&joint.origin));
    let child = &joint.child.link;
    let body = &bodies[child.as_str()];
    let refuse = |kind| {
        Err(BadRobot::Kind {
            joint: joint.name.clone(),
            kind,
        })
    };
    let kind = match joint.joint_type {
        JointType::Fixed => {
            robot.fix(on.link, &here.carry(body));
            robot.parts.push(part(child.clone(), on.link, here));
            return Ok(());
        }
        JointType::Revolute | JointType::Continuous => Joint::Hinge,
        JointType::Prismatic => Joint::Slider,
        JointType::Floating => return refuse("floating"),
        JointType::Planar => return refuse("planar"),
        JointType::Spherical => return refuse("spherical"),
    };
    let axis = Vector3::from(joint.axis.xyz.0)
        .try_normalize(0.0)
        .filter(|axis| axis.iter().all(|x| x.is_finite()))
        .ok_or_else(|| BadRobot::Axis(joint.name.clone()))?;
    // The axes of the file, in those of the link.
    let turn = z_to(&axis);
    let from_file = Frame {
        place: Vector3::zeros(),
        turn: turn.transpose(),
    };
    let Base {
        mass,
        center,
        inertia,
    } = from_file.carry(body);
    robot.joints.push(info(joint)?);
    robot
        .parts
        .push(part(child.clone(), Some(robot.links.len()), from_file));
    robot.links.push(Link {
        parent: on.link,
        joint: kind,
        place: here.place,
        turn: here.turn * turn,
        mass,
        center,
        inertia,
        rotor: 0.0,
    });
    Ok(())
}

fn part(name: String, link: Option<usize>, Frame { place, turn }: Frame) -> Part {
    Part {
        name,
        link,
        place,
        turn,
    }
}

fn frame(pose: &urdf_rs::Pose) -> Frame {
    let [roll, pitch, yaw] = pose.rpy.0;
    Frame {
        place: pose.xyz.0.into(),
        turn: Rotation3::from_euler_angles(roll, pitch, yaw),
    }
}

/// What a link weighs, in its own axes.
fn body(link: &urdf_rs::Link) -> Result<Base<f64>, BadRobot> {
    let mass = link.inertial.mass.value;
    if !(mass.is_finite() && mass >= 0.0) {
        return Err(BadRobot::Mass(link.name.clone()));
    }
    let urdf_rs::Inertia {
        ixx,
        ixy,
        ixz,
        iyy,
        iyz,
        izz,
    } = link.inertial.inertia;
    Ok(frame(&link.inertial.origin).carry(&Base {
        mass,
        center: Vector3::zeros(),
        inertia: Matrix3::new(ixx, ixy, ixz, ixy, iyy, iyz, ixz, iyz, izz),
    }))
}

/// Whether something can weigh this. Nothing at all can, too.
fn is_of_a_body(body: &Base<f64>) -> bool {
    let link = Link {
        parent: None,
        joint: Joint::Hinge,
        place: Vector3::zeros(),
        turn: Rotation3::identity(),
        mass: body.mass,
        center: body.center,
        inertia: body.inertia,
        rotor: 0.0,
    };
    let has_mass_if_it_resists = body.mass > 0.0 || body.inertia.amax() <= 0.0;
    has_mass_if_it_resists && Tree::new([link]).is_ok()
}

fn info(joint: &urdf_rs::Joint) -> Result<JointInfo, BadRobot> {
    let limit = &joint.limit;
    let ends = [limit.lower, limit.upper];
    // The parser says 0 for what is missing.
    let is_said = ends.iter().any(|end| *end != 0.0) && ends.iter().any(|end| end.is_finite());
    let ends = (is_said && joint.joint_type != JointType::Continuous).then_some(ends);
    if ends.is_some_and(|[low, high]| low.is_nan() || high.is_nan() || low > high) {
        return Err(BadRobot::Ends(joint.name.clone()));
    }
    let said = |x: f64| (x.is_finite() && x > 0.0).then_some(x);
    let (damping, friction) = joint
        .dynamics
        .as_ref()
        .map_or((0.0, 0.0), |x| (x.damping, x.friction));
    Ok(JointInfo {
        name: joint.name.clone(),
        follows: joint.mimic.as_ref().map(|mimic| mimic.joint.clone()),
        ends,
        strongest: said(limit.effort),
        fastest: said(limit.velocity),
        damping,
        friction,
    })
}

/// The shortest turn that moves the z axis to this one, or that after half a turn about x if it points down. For axes along x, y or z, all numbers are exact.
fn z_to(axis: &Vector3<f64>) -> Rotation3<f64> {
    if axis.z < 0.0 {
        let half = Matrix3::from_diagonal(&Vector3::new(1.0, -1.0, -1.0));
        return z_to(&-axis) * Rotation3::from_matrix_unchecked(half);
    }
    // Rodrigues' formula, with the sine and the cosine taken from the axis itself.
    let by = Vector3::z().cross(axis);
    Rotation3::from_matrix_unchecked(
        Matrix3::from_diagonal_element(axis.z)
            + by.cross_matrix()
            + by * by.transpose() / (1.0 + axis.z),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_goes_to_any_axis() {
        for axis in [
            Vector3::x(),
            -Vector3::x(),
            Vector3::y(),
            -Vector3::y(),
            Vector3::z(),
            -Vector3::z(),
            Vector3::new(0.6, 0.0, -0.8),
            Vector3::new(1e-9, 0.0, -1.0),
            Vector3::new(-0.48, 0.64, 0.6),
        ] {
            let turn = z_to(&axis);
            let matrix = turn.matrix();
            assert!((turn * Vector3::z() - axis).amax() < 1e-15, "{axis}");
            assert!((matrix * matrix.transpose() - Matrix3::identity()).amax() < 1e-15);
            assert!((matrix.determinant() - 1.0).abs() < 1e-15);
            if axis.amax() >= 1.0 && axis.iter().filter(|x| **x != 0.0).count() == 1 {
                assert!(matrix.iter().all(|x| x.fract() == 0.0), "{matrix}");
            }
        }
    }
}
