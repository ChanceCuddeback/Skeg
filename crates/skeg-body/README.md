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

## Robots that walk, fly or float

A `Tree` stands on the ground. A `Floating` is the same tree on a `Base` that is free, such as the trunk of a robot with legs, a drone or a satellite.

| Question | Method | In textbooks |
|---|---|---|
| Which forces give these accelerations, and the other way round? | `Floating::forces`, `Floating::accelerations`, `Floating::response` | inverse and forward dynamics |
| The joints should move like this. What do the motors do, and how does the base answer? | `Floating::torques` | hybrid dynamics |
| How heavy is it? | `Floating::mass` | mass matrix |
| How do points move? | `Floating::point`, `Floating::moving_point`, `Floating::jacobian` | |
| How much does it move and turn as a whole? | `Floating::momentum`, `Floating::center_of_mass` | centroidal momentum |
| Where is it a moment later? | `Floating::step` | simulation, by the Runge-Kutta method |

The base **moves in the axes of the room, and turns about its own axes.** Position sensors and gyroscopes see it like that, and [MuJoCo](https://mujoco.org) counts like that. A force on the base
acts at the origin of its axes.

`Pose` and `State` are no vectors, because an orientation is none. They implement `skeg::manifold::Manifold`, so the filters and `StateFeedback` of `skeg` work with them.

### Standing on something

`Floating::push` says what a force at a point does to the whole robot, and `Floating::speeding_point` how a point speeds up. With those, `WholeBody` finds the torques that get a robot closest
to what you want, in one step (whole-body control). You say

- how the base and the joints should speed up, such as from springs and dampers that pull them to a plan,
- what each foot does: it `Stands`, or it `Swings` and should speed up in a certain way,
- how strong each motor is, how far each joint can turn, and how much friction there is.

It keeps the laws of motion and all limits, and only what you want gives way. A foot can push but not pull, and does not push sideways more than friction allows. **Say
less friction than you measured.** Half is good. In the example `four_legs` in `examples/ua-legs`, a robot in `MuJoCo` slides 12 cm if its controller believes in 0.5 where 0.6 is
true, and not at all with 0.3.

It has to be told which feet stand. That is what `Walk` is for.

### Taking steps

`Walk` decides when a robot takes a step and where to, and `WholeBody` finds the torques for that. You say how fast it should go and turn, and which feet touch the ground. If nobody
wants anything, it stands. If somebody pushes it so hard that it would fall over, it takes as many steps as it needs, and stands again.

It works out where the robot would come to rest, from how far its center of mass is away from its feet and how fast it moves (the capture point). It puts its feet there, or a bit short of
it to keep going. For that, you give it a `Gait`: which feet step together, how long a step takes, and how far and high feet go.

In `MuJoCo`, the example `trot` in `examples/ua-legs` survives these shoves of 0.1 s. The robot weighs 12 kg, so 120 N make it 1 m/s faster. Of 15 in several directions and at several moments:

| | 90 N | 120 N | 150 N | 180 N | 210 N | 240 N | 270 N |
|---|---|---|---|---|---|---|---|
| it stands, and may not step | 15 | 6 | 0 | 0 | 0 | 0 | 0 |
| it stands, and `Walk` may step | 15 | 15 | 15 | 15 | 15 | 7 | 1 |
| it trots | 15 | 15 | 15 | 12 | 11 | 7 | 4 |

With noise in all sensors, a delay of 2 ms, 2 kg that it does not know about and plates of up to 2 cm on the ground, it survived 179 of 180 shoves with 90 to 150 N.

### Knowing where it is

`WholeBody` and `Walk` need the `State` of the robot, and no sensor tells that. `Sense` works it out from what a robot carries itself: a gyroscope, an accelerometer, its joints, and which
feet touch the ground (a Kalman filter for leg odometry). The sensors say how the motion goes on, and a foot that stands does not move, so its leg says how fast the body does.

If the feet are balls, tell it their radius with `with_round_feet`. They roll, and that alone made it 7 % too slow for a radius of 2 cm.

In `MuJoCo`, the robot survives as many shoves with it as if somebody told it its state, within the luck of a few. In the example `alone`, its speed is off by 0.014 m/s, what it thinks is up by
0.5°, and its place by some cm after a few metres.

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

In `f32`, on an emulated Cortex-M4F at 168 MHz. A real chip is a bit slower, because its flash memory makes it wait.

| | UR5e, ms | Free base with 12 joints, ms |
|---|---|---|
| `torques`, and `forces` | 0.03 to 0.04 | 0.08 |
| `mass` | 0.05 | 0.11 |
| `accelerations` | 0.08 to 0.09 | 0.34 |
| `Floating::torques` | | 0.21 |
| `WholeBody::step` with four feet, if it stands | | 1.3 |
| the same if something hit it and many limits matter, typically and at most | | 2.6 and 4.1 |
| `Walk::step` | | 0.3 |
| both together, typically and at most | | 2.0 and 4.0 |
| `Sense::step`, with two and with four feet on the ground | | 0.6 and 1.0 |

The longer times are for a program with both robots, because the compiler then shares code between them. And for the UR5e:

| | ms |
|---|---|
| `Follow`, and `skeg_ur::Ur` behind it | 0.07 to 0.08 |
| a safety filter that keeps the hand off a table and all joints below their speed, at most | 1.2 |

## What it cannot do

- **No friction.** It is in the joints of every real robot, and often the largest error.
- **`Follow` knows no limits** of positions, speeds or torques. For those, there is `skeg::safety`. `WholeBody` knows positions and torques.
- **It cannot walk on two legs, run or climb.** `Walk` expects that the feet that carry the robot have their middle below it, and that the ground is about level. On plates of up to
  4 cm, it gets up to 50 % too fast.
- **`Sense` does not see the room.** Its place, its height and which way it looks drift: in a minute with 14 shoves, its height by 10 cm, and its place by 4 cm. For a goal in the room, add a
  camera or a map. It has to start while the robot stands still, and it expects level ground if feet are round.
- **No simulation of contact.** `Floating::step` lets robots fall through the floor, unless you say how the floor pushes. For that, we use `MuJoCo`.
- **No slopes along the state of a robot with a free base.** Only along forces, from `Floating::response`. The safety filter needs no more than that, but planners do.
- **No closed loops of links.**

## How we know that it is right

`py/body_reference.py` asks [Drake](https://drake.mit.edu) about 100 random trees with up to 12 hinges and sliders, and about 100 states of a UR5e, some with a load or on a ceiling. All
answers agree to 1e-9, and in `f32`, torques of the UR5e to 1e-4 N m. The same goes for 75 trees with a free base. `MuJoCo`, which shares no code with Drake, says the same to 1e-13 if forces push at the
feet. A swinging arm keeps its energy, a robot in free fall keeps its momentum, and an acrobot and a cart-pole from links do the same as those that were
written by hand.

For `WholeBody`, `MuJoCo` provides the numbers of 50 random robots on up to four feet, and Clarabel solves the usual quadratic program with them. It finds nothing better: costs agree to
1e-9, and pushes to 0.001 N. And it steers a robot with four legs in `MuJoCo`, with friction, round feet and shoves that it does not know about
(`py/mujoco_legs.py`). What the ground really does to each foot is never more than 4 N off what it wanted, once it stands.

For `Sense`, there is a robot whose motion is known exactly. Without noise, it finds that motion to a few mm and mm/s. With noise, its errors are about as large as it says
(10.4 instead of 9 for the usual measure, NEES, over 20 runs). The rest comes from the gyroscope, which tells the mean over the last step and so is half a step late.
