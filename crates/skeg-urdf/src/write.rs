use std::fmt::Write;

use skeg::nalgebra::{Matrix3, Vector3};
use skeg_body::{Base, Joint, Link};

use crate::{JointInfo, Part, Robot};

pub(crate) fn rust_source(robot: &Robot) -> String {
    let Robot {
        name,
        base,
        links,
        joints,
        parts,
        doubtful,
    } = robot;
    let count = joints.len();
    let base = body(base, "        ");
    let list = |of: &dyn Fn(&JointInfo) -> String| -> String {
        joints.iter().fold(String::new(), |all, joint| {
            all + "    " + &of(joint) + ",\n"
        })
    };
    let names = list(&|joint| format!("{:?}", joint.name));
    let ends = list(&|joint| match joint.ends {
        Some([low, high]) => format!("Some([{}, {}])", number(low), number(high)),
        None => "None".into(),
    });
    let maybe =
        |x: Option<f64>| x.map_or_else(|| "None".into(), |x| format!("Some({})", number(x)));
    let strongest = list(&|joint| maybe(joint.strongest));
    let fastest = list(&|joint| maybe(joint.fastest));
    let links = links
        .iter()
        .zip(joints)
        .fold(String::new(), |all, (link, joint)| {
            all + &source_of(link, joint)
        });
    let parts = parts
        .iter()
        .fold(String::new(), |all, part| all + &arm_of(part));
    let careful = if doubtful.is_empty() {
        String::new()
    } else {
        format!("//!\n//! Careful: no body has the mass and the inertia of {doubtful:?}.\n")
    };
    format!(
        "//! The robot {name:?}, for `skeg-body`. `skeg-urdf` wrote this from a URDF file, so do not change it here.
//!
//! The numbers are those of the file, and its license holds for them. It says nothing about the inertia of the motors, so
//! [`rotor`](Link::rotor) is 0.
{careful}#![allow(
    dead_code,
    clippy::approx_constant,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    reason = \"a program wrote this\"
)]

use skeg::nalgebra::{{Matrix3, Rotation3, Vector3}};
use skeg_body::{{Base, Joint, Link}};

/// How many joints it has.
pub const JOINTS: usize = {count};

/// What the file calls them.
pub const NAMES: [&str; JOINTS] = [
{names}];

/// How far they can go, in rad or m, if the file says so.
pub const ENDS: [Option<[f64; 2]>; JOINTS] = [
{ends}];

/// The most that their motors can do, in N m or N, if the file says so.
pub const STRONGEST: [Option<f64>; JOINTS] = [
{strongest}];

/// How fast they can go, in rad/s or m/s, if the file says so.
pub const FASTEST: [Option<f64>; JOINTS] = [
{fastest}];

/// The first link, with all that is fixed to it. Only a robot whose base is free needs it.
#[must_use]
pub fn base() -> Base<f64> {{
    Base {{
{base}    }}
}}

/// What moves, in the order of [`NAMES`].
#[must_use]
pub fn links() -> [Link<f64>; JOINTS] {{
    [
{links}    ]
}}

/// Where a link of the file is: the link in [`links`] that it is fixed to, or `None` for the base, and its place and turn there.
#[must_use]
pub fn part(name: &str) -> Option<(Option<usize>, Vector3<f64>, Rotation3<f64>)> {{
    Some(match name {{
{parts}        _ => return None,
    }})
}}
"
    )
}

fn source_of(link: &Link<f64>, joint: &JointInfo) -> String {
    let Link {
        parent,
        joint: kind,
        place,
        turn,
        mass,
        center,
        inertia,
        rotor,
    } = link;
    let kind = match kind {
        Joint::Hinge => "Hinge",
        Joint::Slider => "Slider",
    };
    let (name, place, turn) = (&joint.name, vector(place), rotation(turn.matrix()));
    let (rotor, body) = (
        number(*rotor),
        body(
            &Base {
                mass: *mass,
                center: *center,
                inertia: *inertia,
            },
            "            ",
        ),
    );
    format!(
        "        // {name:?}
        Link {{
            parent: {parent:?},
            joint: Joint::{kind},
            place: {place},
            turn: {turn},
{body}            rotor: {rotor},
        }},
"
    )
}

fn arm_of(part: &Part) -> String {
    let Part {
        name,
        link,
        place,
        turn,
    } = part;
    let (place, turn) = (vector(place), rotation(turn.matrix()));
    format!("        {name:?} => ({link:?}, {place}, {turn}),\n")
}

fn body(body: &Base<f64>, indent: &str) -> String {
    let Base {
        mass,
        center,
        inertia,
    } = body;
    let (mass, center, inertia) = (number(*mass), vector(center), matrix(inertia));
    format!("{indent}mass: {mass},\n{indent}center: {center},\n{indent}inertia: {inertia},\n")
}

fn vector(of: &Vector3<f64>) -> String {
    format!("Vector3::new({})", numbers(of.iter()))
}

/// Row by row, as `nalgebra` takes it.
fn matrix(of: &Matrix3<f64>) -> String {
    format!("Matrix3::new({})", numbers(of.transpose().iter()))
}

fn rotation(of: &Matrix3<f64>) -> String {
    format!("Rotation3::from_matrix_unchecked({})", matrix(of))
}

fn numbers<'a>(of: impl Iterator<Item = &'a f64>) -> String {
    let mut all = String::new();
    for x in of {
        let comma = if all.is_empty() { "" } else { ", " };
        write!(all, "{comma}{}", number(*x)).expect("a String takes everything");
    }
    all
}

/// All digits, so that reading it gives the same number.
fn number(x: f64) -> String {
    if x.is_nan() {
        "f64::NAN".into()
    } else if x.is_infinite() {
        let sign = if x < 0.0 { "NEG_" } else { "" };
        format!("f64::{sign}INFINITY")
    } else {
        // There is no need for a negative 0.
        format!("{:?}", x + 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_digit_is_lost() {
        for x in [0.1, 1.0 / 3.0, -2.5e-17, 6.02e23, f64::MIN_POSITIVE] {
            let again: f64 = number(x).parse().unwrap();
            assert_eq!(again.to_bits(), x.to_bits());
        }
        assert_eq!(number(-0.0), "0.0");
        assert_eq!(number(f64::NEG_INFINITY), "f64::NEG_INFINITY");
    }
}
