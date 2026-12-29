//! The robot "odd", for `skeg-body`. `skeg-urdf` wrote this from a URDF file, so do not change it here.
//!
//! The numbers are those of the file, and its license holds for them. It says nothing about the inertia of the motors, so
//! [`rotor`](Link::rotor) is 0.
#![allow(
    dead_code,
    clippy::approx_constant,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    reason = "a program wrote this"
)]

use skeg::nalgebra::{Matrix3, Rotation3, Vector3};
use skeg_body::{Base, Joint, Link};

/// How many joints it has.
pub const JOINTS: usize = 5;

/// What the file calls them.
pub const NAMES: [&str; JOINTS] = ["shoulder", "lift", "wrist", "finger", "antenna"];

/// How far they can go, in rad or m, if the file says so.
pub const ENDS: [Option<[f64; 2]>; JOINTS] = [
    None,
    Some([-0.1, 0.4]),
    Some([-1.5, 2.0]),
    Some([0.0, 0.04]),
    None,
];

/// The most that their motors can do, in N m or N, if the file says so.
pub const STRONGEST: [Option<f64>; JOINTS] =
    [Some(80.0), Some(200.0), Some(12.0), Some(20.0), None];

/// How fast they can go, in rad/s or m/s, if the file says so.
pub const FASTEST: [Option<f64>; JOINTS] = [Some(2.0), Some(0.5), Some(4.0), Some(0.2), None];

/// The first link, with all that is fixed to it. Only a robot whose base is free needs it.
#[must_use]
pub fn base() -> Base<f64> {
    Base {
        mass: 6.0,
        center: Vector3::new(0.05, 0.0, 0.4),
        inertia: Matrix3::new(
            0.08584983571450122,
            0.0049272486499423035,
            0.0,
            0.0049272486499423035,
            0.08415016428549879,
            0.0,
            0.0,
            0.0,
            0.03,
        ),
    }
}

/// What moves, in the order of [`NAMES`].
#[must_use]
pub fn links() -> [Link<f64>; JOINTS] {
    [
        // "shoulder"
        Link {
            parent: None,
            joint: Joint::Hinge,
            place: Vector3::new(
                -0.014421768723769102,
                0.07648421872844885,
                0.6000000000000001,
            ),
            turn: Rotation3::from_matrix_unchecked(Matrix3::new(
                0.6250708789874978,
                0.6354735722465112,
                -0.45327666520355414,
                0.7780958793365459,
                -0.4610892259129725,
                0.4265718325281959,
                0.06207413955331281,
                -0.6193303357040038,
                -0.782672815725372,
            )),
            mass: 2.5,
            center: Vector3::new(
                0.11979516915889213,
                -0.009590338317784273,
                0.021380899352993952,
            ),
            inertia: Matrix3::new(
                0.014068128221082747,
                -0.004900819402402371,
                -0.007657494193218646,
                -0.00490081940240237,
                0.031036792267752366,
                0.0010367005120571673,
                -0.007657494193218648,
                0.0010367005120571673,
                0.026895079511164897,
            ),
            rotor: 0.0,
        },
        // "lift"
        Link {
            parent: Some(0),
            joint: Joint::Slider,
            place: Vector3::new(
                0.25345224838248487,
                -0.006904496764969757,
                0.026726124191242435,
            ),
            turn: Rotation3::from_matrix_unchecked(Matrix3::new(
                0.9603567451474546,
                0.21634502891755344,
                -0.17581169048857317,
                0.07928650970509074,
                0.3926455570745715,
                0.9162658543721818,
                0.2672612419124244,
                -0.8938815888988108,
                0.35992656695382486,
            )),
            mass: 2.0,
            center: Vector3::new(
                0.0589915783218499,
                0.009287225314982711,
                0.0047610657214021395,
            ),
            inertia: Matrix3::new(
                0.005588124450421709,
                -0.0016935219069152195,
                -0.00032274617415908803,
                -0.0016935219069152195,
                0.011950616536446086,
                -0.0004798104975626071,
                -0.000322746174159088,
                -0.0004798104975626067,
                0.011531729983152786,
            ),
            rotor: 0.0,
        },
        // "wrist"
        Link {
            parent: Some(1),
            joint: Joint::Hinge,
            place: Vector3::new(
                0.29364997330941967,
                0.07333151191859932,
                0.030272973128865573,
            ),
            turn: Rotation3::from_matrix_unchecked(Matrix3::new(
                0.579036045421505,
                -0.20251774334874023,
                0.7897492144545373,
                0.39288824424442154,
                0.9180785790074217,
                -0.05263601715792554,
                -0.7143921091649602,
                0.34076133348231796,
                0.6111674303872809,
            )),
            mass: 0.66,
            center: Vector3::new(
                0.009683414932687727,
                0.05651515151515152,
                -0.015870023532637164,
            ),
            inertia: Matrix3::new(
                0.001208615179224218,
                0.00011330957783125863,
                9.299182860698894e-6,
                0.00011330957783125863,
                0.0006234024160570519,
                -0.00017575049377584155,
                9.299182860698894e-6,
                -0.00017575049377584155,
                0.0011927569338025306,
            ),
            rotor: 0.0,
        },
        // "finger"
        Link {
            parent: Some(2),
            joint: Joint::Slider,
            place: Vector3::new(0.0, 0.1, -0.01),
            turn: Rotation3::from_matrix_unchecked(Matrix3::new(
                1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0,
            )),
            mass: 0.05,
            center: Vector3::new(0.0, -0.02, 0.0),
            inertia: Matrix3::new(1e-5, 0.0, 0.0, 0.0, 5e-6, 0.0, 0.0, 0.0, 1e-5),
            rotor: 0.0,
        },
        // "antenna"
        Link {
            parent: None,
            joint: Joint::Hinge,
            place: Vector3::new(
                -0.026484218728448847,
                -0.0644217687237691,
                0.30000000000000004,
            ),
            turn: Rotation3::from_matrix_unchecked(Matrix3::new(
                0.0,
                -0.644217687237691,
                0.7648421872844885,
                0.0,
                0.7648421872844885,
                0.644217687237691,
                -1.0,
                0.0,
                0.0,
            )),
            mass: 0.02,
            center: Vector3::new(-0.15, 0.0, 0.0),
            inertia: Matrix3::new(1e-6, 0.0, 0.0, 0.0, 0.00015, 0.0, 0.0, 0.0, 0.00015),
            rotor: 0.0,
        },
    ]
}

/// Where a link of the file is: the link in [`links`] that it is fixed to, or `None` for the base, and its place and turn there.
#[must_use]
pub fn part(name: &str) -> Option<(Option<usize>, Vector3<f64>, Rotation3<f64>)> {
    Some(match name {
        "ground" => (
            None,
            Vector3::new(0.0, 0.0, 0.0),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            )),
        ),
        "column" => (
            None,
            Vector3::new(0.05, 0.0, 0.2),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                0.7648421872844885,
                -0.644217687237691,
                0.0,
                0.644217687237691,
                0.7648421872844885,
                0.0,
                0.0,
                0.0,
                1.0,
            )),
        ),
        "upper arm" => (
            Some(0),
            Vector3::new(0.0, 0.0, 0.0),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                0.9603567451474546,
                -0.07928650970509074,
                0.2672612419124244,
                0.07928650970509074,
                -0.8414269805898186,
                -0.5345224838248488,
                0.2672612419124244,
                0.5345224838248488,
                -0.8017837257372732,
            )),
        ),
        "carriage" => (
            Some(1),
            Vector3::new(0.0, 0.0, 0.0),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0,
            )),
        ),
        "plate" => (
            Some(1),
            Vector3::new(0.02, -0.03, -0.04),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                0.879923176281257,
                0.2990566541632349,
                -0.36918873417778486,
                0.3720255519422596,
                0.04963943229667611,
                0.9268942310012082,
                0.29552020666133955,
                -0.9529433584227107,
                -0.06757782989179326,
            )),
        ),
        "hand" => (
            Some(2),
            Vector3::new(0.0, 0.0, 0.0),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
            )),
        ),
        "finger" => (
            Some(3),
            Vector3::new(0.0, 0.0, 0.0),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0,
            )),
        ),
        "other_finger" => (
            Some(2),
            Vector3::new(0.005910404133226791, 0.1, 0.029106729782512122),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                0.955336489125606,
                -0.29552020666133955,
                0.0,
                0.0,
                0.0,
                1.0,
                -0.29552020666133955,
                -0.955336489125606,
                0.0,
            )),
        ),
        "tip" => (
            Some(2),
            Vector3::new(0.00955336489125606, 0.13, 0.007044797933386606),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                0.8088838516750252,
                -0.5454520399762992,
                0.21951990020285012,
                -0.19866933079506122,
                0.09784339500725571,
                0.975170327201816,
                -0.5533872166040865,
                -0.8324114019756983,
                -0.02922064954846243,
            )),
        ),
        "antenna" => (
            Some(4),
            Vector3::new(0.0, 0.0, 0.0),
            Rotation3::from_matrix_unchecked(Matrix3::new(
                0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0,
            )),
        ),
        _ => return None,
    })
}
