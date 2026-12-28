# skeg-body

How a robot with joints moves, for small chips, in Rust. `no_std`, no heap, no `unsafe`. It goes with
[`skeg`](https://github.com/ChanceCuddeback/Skeg), which has the controllers and solvers.

You give it a list of links and joints. It says which torques a motion takes, how the robot speeds up with others, and where its hand is.

```rust
use skeg::nalgebra::{Matrix3, Rotation3, Vector2, Vector3};
use skeg_body::{Joint, Link, Tree};

// Two rods of 0.5 m and 1 kg that swing from a ceiling, one below the other. Their hinges point to the side.
let sideways = Rotation3::from_matrix_unchecked(Matrix3::new(
    0.0, 1.0, 0.0, //
    0.0, 0.0, -1.0, //
    -1.0, 0.0, 0.0,
));
let rod = Link {
    parent: None,
    joint: Joint::Hinge,
    place: Vector3::zeros(),
    turn: sideways,
    mass: 1.0,
    center: Vector3::new(0.25, 0.0, 0.0),
    inertia: Matrix3::from_diagonal(&Vector3::new(0.0, 0.021, 0.021)),
    rotor: 0.0,
};
let lower = Link {
    parent: Some(0),
    place: Vector3::new(0.5, 0.0, 0.0),
    turn: Rotation3::identity(),
    ..rod
};
let robot = Tree::new([rod, lower]).unwrap();

// Hold both out to the side.
let out = Vector2::new(core::f64::consts::FRAC_PI_2, 0.0);
let torques = robot.holding(&out);
assert!((torques - Vector2::new(9.81, 2.4525)).amax() < 1e-9);
// With just that, nothing moves.
let still = Vector2::zeros();
assert!(robot.accelerations(&out, &still, &torques).amax() < 1e-9);
// The tip is 1 m to the side.
let tip = robot.point::<f64>(&out, 1, &Vector3::new(0.5, 0.0, 0.0));
assert!((tip - Vector3::new(1.0, 0.0, 0.0)).amax() < 1e-9);
```

> **Status:** early. The API will change, and it has not moved a real robot yet.

## What it can say

| Question | Method | In textbooks |
|---|---|---|
| Which torques give these accelerations? | `Tree::torques` | inverse dynamics |
| Which torques hold it still? | `Tree::holding` | gravity compensation |
| How does it speed up with these torques? | `Tree::accelerations`, or `Tree::response` for many torques in one state | forward dynamics |
| How heavy is it for its joints? | `Tree::mass` | mass matrix |
| Where is a point, and how fast does it move? | `Tree::point`, `Tree::moving_point`, `Tree::turn`, `Tree::center_of_mass` | forward kinematics |
| How does a point move with each joint, and what does a force there cost them? | `Tree::jacobian` | geometric Jacobian |
| How do I keep it on a path? | `Follow` | computed torque control |

Most of it takes any `skeg::optimize::Number`. So a robot can go right into the solvers and the safety filter of `skeg`, which need slopes.

## One interface for all robots

This crate knows no robot. It and whatever moves the joints only have to agree on this:

- **In:** the positions and speeds of the joints, in rad and rad/s (in m and m/s for sliders).
- **Out:** one torque for each joint (a force for sliders). It is **everything the joint has to do, also against gravity.**

If a robot expects something else, write a wrapper for it, in a crate or a project of its own: a function from full torques to what the robot wants to hear. `skeg-ur` is
one. The arms of Universal Robots hold themselves against gravity, so it takes that out, keeps the limits of the motors, and has the numbers of a UR5e. Controllers
and simulations never notice.

## Where the numbers come from

From the maker, or from a URDF file. If each joint there has the axis `0 0 1`, the numbers mean the same here. `Tree::new` refuses what cannot be, such as an inertia that
no body has.

Look out for `Link::rotor`, the inertia of the motor behind its gears. Makers seldom publish it, and for a light wrist it is most of what there is.

## How long it takes

For a UR5e in `f32`, on an emulated Cortex-M4F at 168 MHz. A real chip is a bit slower, because its flash memory makes it wait.

| | ms |
|---|---|
| `torques` | 0.03 |
| `mass` | 0.05 |
| `accelerations` | 0.08 |
| `Follow`, and `skeg_ur::Ur` behind it | 0.07 |
| a safety filter that keeps the hand off a table and all joints below their speed, at most | 1.2 |

## What it cannot do

- **No friction.** It is in the joints of every real robot, and often the largest error.
- **No limits of positions, speeds or torques.** For those, there is `skeg::safety`.
- **The base does not move,** so nothing that walks or flies yet. And there are no closed loops of links.
- **No contact.** A hand that touches something feels nothing. With `jacobian`, you can add a force that you know.

## How we know that it is right

`py/body_reference.py` asks [Drake](https://drake.mit.edu) about 100 random trees with up to 12 hinges and sliders, and about 100 states of a UR5e, some with a load or on a ceiling. All
answers agree to 1e-9, and in `f32`, torques of the UR5e to 1e-4 N m. A swinging arm keeps its energy, and an acrobot and a cart-pole from links do the same as those that were
written by hand.
