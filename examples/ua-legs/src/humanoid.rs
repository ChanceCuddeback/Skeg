//! What all humanoids here have in common: two legs with 6 joints each, a back with 3 and two arms with 7. Which robot it is, [`g1`](crate::g1) and [`atlas`](crate::atlas) say.
//!
//! Nothing here is about how they keep their balance. `skeg-body` does that.

use skeg::{
    nalgebra::{Matrix3, Quaternion, SVector, UnitQuaternion, Vector2, Vector3},
    real::{Real, real},
};
use skeg_body::{
    Aim, Base, Effort, Floating, Joint, Limb, Limbs, Link, Pull, State, Weights, WholeBody, Wish,
    stride::{Stride, Want},
};

use crate::g1_links::Part;

/// 6 for each leg, 3 for the waist and 7 for each arm.
pub const JOINTS: usize = 29;
/// The four corners of each foot. A flat foot is no more than that.
pub const CORNERS: usize = 8;
/// How many pairs of limbs may be close to each other at the same time.
pub const NEAR: usize = 16;

/// The controller of all joints.
pub type Control<S> = WholeBody<S, JOINTS, CORNERS, 53, 30, 98>;

/// It walks, jogs and leaps, and looks 0.8 s ahead. For a computer: it takes 500 KB and some ms for each plan.
pub type Strides = Stride<JOINTS, CORNERS, 2, 10, 16, 17, 20, 8>;

/// A robot from a table of its parts, such as one that a program wrote. `rotors` say what the motor of each joint adds to its inertia, in kg m².
///
/// # Panics
///
/// If these are numbers that no robot has.
pub fn robot(
    (mass, center, inertia): (f64, [f64; 3], [f64; 6]),
    parts: &[Part; JOINTS],
    rotors: &[f64; JOINTS],
) -> Floating<f64, JOINTS> {
    let full =
        |[xx, xy, xz, yy, yz, zz]: [f64; 6]| Matrix3::new(xx, xy, xz, xy, yy, yz, xz, yz, zz);
    let base = Base {
        mass,
        center: center.into(),
        inertia: full(inertia),
    };
    let links = core::array::from_fn(|i| {
        let part = parts[i];
        let [w, x, y, z] = part.turn;
        Link {
            parent: part.parent,
            joint: Joint::Hinge,
            place: part.place.into(),
            turn: UnitQuaternion::new_normalize(Quaternion::new(w, x, y, z)).to_rotation_matrix(),
            mass: part.mass,
            center: part.center.into(),
            inertia: full(part.inertia),
            rotor: rotors[i],
        }
    });
    Floating::new(base, links).expect("numbers that a robot can have")
}

pub(crate) fn limb<S: Real>((link, ends, radius): (Option<usize>, [[f64; 3]; 2], f64)) -> Limb<S> {
    Limb {
        link,
        ends: ends.map(|end| Vector3::from(end).map(real)),
        radius: real(radius),
    }
}

/// How quickly it stops turning as a whole, in 1/s.
const CALMS: f64 = 5.0;

/// It should not turn about its center of mass, whichever parts of it move. (Regulation of the centroidal angular momentum.) `weights` say how much that counts about each axis of the room: roll, pitch and yaw.
pub fn calm<S: Real>(
    robot: &Floating<S, JOINTS>,
    state: &State<S, JOINTS>,
    weights: &[f64; 3],
) -> [Option<Pull<S, JOINTS>>; 3] {
    let (turns, anyway) = robot.center_turns(state);
    let [_, now] = robot.momentum(state);
    core::array::from_fn(|axis| {
        (weights[axis] > 0.0).then(|| Pull {
            along: turns[axis],
            by: -now[axis] * real::<S>(CALMS) - anyway[axis],
            weight: real::<S>(weights[axis]) / robot.total_mass(),
        })
    })
}

/// What its motors have to do, without hitting itself and without turning as a whole, as [`calm`] says.
pub fn effort_calm<S: Real, const L: usize, const P: usize>(
    control: &Control<S>,
    limbs: &Limbs<S, L, P>,
    state: &State<S, JOINTS>,
    aim: &Aim<S, JOINTS, CORNERS>,
    weights: &[f64; 3],
) -> Option<Effort<S, JOINTS, CORNERS>> {
    let bounds = limbs.bounds::<JOINTS, NEAR>(control.robot(), state);
    let calm = calm(control.robot(), state, weights);
    control.step_towards::<3, 33, NEAR, { 98 + NEAR }>(state, aim, &calm, &bounds)
}

/// Its controller if it follows a plan that looks ahead. Its joints matter more then: in a jog, it would throw its arms around otherwise, and fall because of that.
pub fn strider(control: &Control<f32>) -> Control<f32> {
    control.with_center([true; 3]).with_weights(Weights {
        moving: Vector3::repeat(10.0),
        turning: 3.0,
        joints: 0.3,
        feet: 10.0,
    })
}

/// What its motors have to do for that. The plan says how it should turn as a whole, and `weights` how much that counts about each axis of the room.
pub fn effort_ahead<const L: usize, const P: usize>(
    control: &Control<f32>,
    limbs: &Limbs<f32, L, P>,
    state: &State<f32, JOINTS>,
    aim: &Aim<f32, JOINTS, CORNERS>,
    turning: &Vector3<f32>,
    weights: &[f64; 3],
    leaps: bool,
) -> Option<Effort<f32, JOINTS, CORNERS>> {
    let bounds = limbs.bounds::<JOINTS, NEAR>(control.robot(), state);
    let (turns, anyway) = control.robot().center_turns(state);
    let control = &if leaps {
        // Its legs stretch as fast as they have to, whatever they look like while it stands.
        control.with_joints(SVector::from_fn(|i, _| if i < 12 { 1e-3 } else { 0.3 }))
    } else {
        *control
    };
    let pulls = core::array::from_fn::<_, 3, _>(|axis| {
        (weights[axis] > 0.0).then(|| Pull {
            along: turns[axis],
            by: turning[axis] - anyway[axis],
            weight: real::<f32>(weights[axis]) / control.robot().total_mass(),
        })
    });
    control.step_towards::<3, 33, NEAR, { 98 + NEAR }>(state, aim, &pulls, &bounds)
}

/// Where somebody wants it to go if it can also jog: it walks for a while, jogs, and walks again until it stands.
pub fn outing(time: f64) -> Want {
    let (what, ahead) = match time {
        t if t < 2.0 => (0, 0.0),
        t if t < 5.0 => (0, 0.5),
        t if t < 9.0 => (1, 1.0),
        t if t < 11.0 => (0, 0.5),
        _ => (0, 0.0),
    };
    Want {
        what,
        wish: Wish {
            moving: Vector2::new(ahead, 0.0),
            turning: 0.0,
        },
    }
}

/// It does this leap as soon as it can from 1 s on, until it `has` done it, and then stands.
pub fn once(what: usize, time: f64, has: bool) -> Want {
    Want {
        what: if time >= 1.0 && !has { what } else { 0 },
        wish: Wish {
            moving: Vector2::zeros(),
            turning: 0.0,
        },
    }
}

/// Where somebody wants it to go. For 3 s, it may stand. Then it goes ahead, to the left and round a curve, and after 15 s, it may stand again.
pub fn stroll<S: Real>(time: S) -> Wish<S> {
    let c = real::<S>;
    let (ahead, left, turning) = match time {
        t if t < c(3.0) => (0.0, 0.0, 0.0),
        t if t < c(7.0) => (0.4, 0.0, 0.0),
        t if t < c(10.0) => (0.0, 0.15, 0.0),
        t if t < c(15.0) => (0.3, 0.0, 0.4),
        _ => (0.0, 0.0, 0.0),
    };
    Wish {
        moving: Vector2::new(c(ahead), c(left)),
        turning: c(turning),
    }
}
