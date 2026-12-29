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
| Something holds some of its points, such as the ground its feet. How does it speed up, and what pushes them? | `Floating::held` | constrained forward dynamics |
| Where is it a moment later? | `Floating::step`, and `State::coast` for plans | simulation, by the Runge-Kutta and the semi-implicit Euler method |

The base **moves in the axes of the room, and turns about its own axes.** Position sensors and gyroscopes see it like that, and [MuJoCo](https://mujoco.org) counts like that. A force on the base
acts at the origin of its axes.

`Pose` and `State` are no vectors, because an orientation is none. They implement `skeg::manifold::Manifold`, so the filters and `StateFeedback` of `skeg` work with them. They are
also a `Space`, and most methods take numbers that carry slopes. So `Ilqr` and `Mpc` can plan with the whole robot.

### Standing on something

`Floating::push` says what a force at a point does to the whole robot, and `Floating::speeding_point` how a point speeds up. With those, `WholeBody` finds the torques that get a robot closest
to what you want, in one step (whole-body control). You say

- how the base and the joints should speed up, such as from springs and dampers that pull them to a plan,
- what each foot does: it `Stands`, or it `Swings` and should speed up in a certain way,
- how strong each motor is, how far each joint can turn, and how much friction there is.

It keeps the laws of motion and all limits, and only what you want gives way. A foot can push but not pull, and does not push sideways more than friction allows. **Say
less friction than you measured.** Half is good. In the example `four_legs` in `examples/ua-legs`, a robot in `MuJoCo` slides 15 cm if its controller ignores friction, and not at all
with 0.3 or 0.5 where 0.6 is true.

**A flat foot is several points on the same link,** such as its four corners. There is nothing special about it. If most of the mass is not in the base, as in a humanoid, let the aim count for the
center of mass, with `with_center`.

It has to be told which feet stand. That is what `Walk` is for.

### Keeping arms and legs apart

`WholeBody` knows the ends of each joint, but not that two hands cannot be at the same place. `Limbs` does. Say which shape each part of your robot has, as a rod with round ends
(a capsule), and which of them could meet. It finds how far apart they are, and how much each of them may still speed up towards the other so that they stop in time. `WholeBody::step_within` keeps
to that:

```text
let bounds = limbs.bounds::<JOINTS, 16>(control.robot(), &state);
let effort = control.step_within::<16, C>(&state, &aim, &bounds);
```

Here `C` is the number of limits of your `WholeBody`, and 16 more. It only looks at the 16 pairs that have the least time left. That is what counts, and not which are closest: a hand that rests
at a hip is close, but one that swings at it is urgent. These limits give way if nothing else helps, because a robot that touches itself is better off than one that has no torques at all.

It works for any robot, also for two arms on one table. Nothing plans a way around: a hand that wants to go through a hip stops in front of it.

### Hands, and anything else that should be somewhere

A `Reach` is a part of a robot that should be somewhere: a hand, a tool, a camera or a foot. It works for any link. There are two things to do with it.

**While the robot moves,** `Reach::pulls` says how all joints should speed up so that the hand goes to a place and stays there, and `WholeBody::step_towards` does that along with everything else:

```text
let pulls = hand.pulls(control.robot(), &state, &sought, 100.0);
let effort = control.step_towards::<6, J, 16, C>(&state, &aim, &pulls, &bounds);
```

Here `J` is the number `K` of your `WholeBody`, and 6 more. The aim can come from `Walk`, so a robot can reach for something and still take a step if somebody pushes it.

**Before it moves,** `Posture` finds out how to stand so that the hand is there (inverse kinematics). It works for arms on a table as well as for a whole humanoid. You say what should be where with
`Reach::steps`, and what must not happen: `Limbs::gaps` keeps limbs apart, and `Floating::balance` keeps the center of mass above the feet. Ends of joints always hold.

Both take the same simple things, a `Pull` and a `Bound`: a direction in which the robot can move, and how far it should go or has to go at least. So you can add your own.

In the example `reach`, a humanoid puts its hand on a shelf, far to its side and close to the ground, to less than 1 mm and in a few ms on a PC. And while it stands in `MuJoCo` and somebody shoves it with 120 N, its hand
draws a circle, and is never off by more than 13 mm.

### Plans for the whole body

`skeg::optimize::ilqr` can plan with a `Floating`, because that says how everything changes with its state. In the example `jump`, a robot with four legs and a humanoid both plan a jump of 30 cm, with
the same code. They only know when their feet leave the ground and when they are back. That the ground cannot pull, how slippery it is, and what motors and joints can do are limits of the plan. In `MuJoCo`,
which knows nothing about the plan, they land 27 cm further ahead and stand.

**This is for a computer.** For 60 steps, the robot with 12 joints takes some seconds, and the humanoid 7 minutes. And a planner uses every mistake of a model: with steps of 20 ms, it first let a hip kick
with 38 rad/s, and got speed from nowhere. So look at what comes out, and do not trust a plan only because it is `Solved`.

### Taking steps, on any number of legs

`Walk` decides when a robot takes a step and where to, and `WholeBody` finds the torques for that. You say how fast it should go and turn, and which feet touch the ground. If nobody
wants anything, it stands. If somebody pushes it so hard that it would fall over, it takes as many steps as it needs, and stands again.

It works out where the robot would come to rest, from how far its center of mass is away from its feet and how fast it moves (the capture point). It puts its feet there, or a bit short of
it to keep going. For that, you give it a `Gait`: which feet step together, how long a step takes, and how far and high feet go.

**It does not know what a trot is, or that there are humanoids.** If the feet that carry a robot are to one side, as with two legs, it has to sway. How far follows from where the feet of all
groups are. So the same code trots, paces, lifts one leg at a time, and walks on two legs, all with the speed that you ask for. Before it takes the first step, it shifts its weight if it has to.
If it falls so fast that a step would get too long, it takes it earlier.

In `examples/ua-legs`, it steers three robots in `MuJoCo`: a made-up one with four legs and 12 kg (`trot`), and two of Unitree, the Go2 with four legs and 16 kg (`tests/go2.rs`), and the G1, a humanoid with 29 joints and 33 kg
(`humanoid`). Somebody shoves them for 0.1 s. 120 N make the first one 1 m/s faster, 160 N the second one, and 330 N the third one. How many of 15 shoves they survive, in several directions and at several moments:

| | 90 N | 120 N | 150 N | 180 N | 210 N | 240 N | 270 N |
|---|---|---|---|---|---|---|---|
| four legs, stands, and may not step | 15 | 6 | 0 | | | | |
| four legs, stands, and `Walk` may step | | | 15 | 15 | 14 | 15 | 6 |
| four legs, trots | | | 15 | 15 | 15 | 14 | 7 |
| Go2, stands | | | 15 | 15 | 15 | 15 | 14 |
| Go2, trots | | | 15 | 15 | 15 | 14 | 13 |
| humanoid, stands | | | 15 | 15 | 15 | 15 | 15 |
| humanoid, walks | | | 15 | 15 | 15 | 15 | 15 |

And of 60, with a delay of 2 ms, 2 kg that they do not know about, and plates of up to 2 cm on the ground (`python py/mujoco_legs.py --table`):

| | 90 N | 120 N | 150 N | 180 N |
|---|---|---|---|---|
| four legs, somebody tells it its state, with noise | 60 | 60 | 60 | 59 |
| four legs, only its own sensors | 60 | 60 | 60 | 60 |
| Go2, somebody tells it its state, with noise | 60 | 60 | 60 | 60 |
| Go2, only its own sensors | 60 | 60 | 60 | 60 |
| humanoid, somebody tells it its state, with noise | 60 | 59 | 59 | 60 |
| humanoid, only its own sensors | 60 | 60 | 58 | 58 |
| four legs, also without switches in its feet | 59 | 60 | 57 | 54 |
| Go2, also without switches in its feet | 60 | 60 | 60 | 57 |
| humanoid, also without switches in its feet | 27 | 28 | 25 | 25 |

Arms and legs are solid there. Those of the humanoid have their published shapes, and `Limbs` keeps them apart.

The Go2 comes from its maker's URDF file, through [`skeg-urdf`](https://github.com/ChanceCuddeback/Skeg/tree/main/crates/skeg-urdf). It trots with the numbers of the made-up robot, and none of them was tuned for it. Its motors get
weaker the faster they turn, as the real ones do (`Motor`). The others have ideal ones in these tables. With real ones (`--motors real`), the humanoid survives about as many of them, and the made-up robot only fewer of the
hardest ones, see [what came of it](https://github.com/ChanceCuddeback/Skeg/blob/main/docs/plans/2026-12-28-real-motors.md#what-step-1-came-to).

### Slopes, ice and snow

Without help, `Walk` expects level and firm ground, and `WholeBody` believes the friction that you tell it. `Feel` and `HeightMap` tell them more. How often robots are still up after they walked ahead, to the side
and round a curve with their own sensors only, of 8 (`python py/mujoco_legs.py --terrain`, with `--how feels`, `--how feels+looks` and `--how feels+looks+exact`). In snow, they walk for 4 s. All of them assume a friction of 0.4 at first:

| | humanoid | with `Feel` | with `Feel` and eyes | and with a planner | four legs | with `Feel` and eyes |
|---|---|---|---|---|---|---|
| level | 8 | 8 | 8 | 8 | 8 | 8 |
| 5° up | 8 | 8 | 8 | 8 | 8 | 8 |
| 5° down | 8 | 8 | 8 | 8 | 8 | 8 |
| 8° up | 0 | 8 | 7 | 8 | 8 | 8 |
| 8° down | 7 | 8 | 7 | 8 | 8 | 8 |
| 10° up | 0 | 8 | 7 | 8 | 8 | 8 |
| 10° down | 0 | 8 | 7 | 8 | 8 | 8 |
| 15° up | 0 | 5 | 4 | 6 | 6 | 8 |
| 15° down | 0 | 2 | 0 | 7 | 0 | 1 |
| stairs of 5 cm, up | 1 | 4 | 1 | 3 | 4 | 2 |
| stairs of 5 cm, down | 1 | 1 | 5 | 5 | 7 | 7 |
| stairs of 10 cm, up | 0 | 0 | 0 | 0 | 6 | 5 |
| stairs of 10 cm, down | 0 | 0 | 0 | 0 | 0 | 0 |
| friction of 0.3 | 8 | 8 | 7 | 8 | 8 | 8 |
| friction of 0.2 | 0 | 8 | 7 | 8 | 6 | 8 |
| friction of 0.15 | 0 | 8 | 7 | 8 | 1 | 8 |
| friction of 0.1 | 0 | 5 | 6 | 7 | 1 | 8 |
| snow, 1 cm | 7 | 6 | 7 | 6 | 8 | 8 |
| snow, 2 cm | 2 | 1 | 3 | 0 | 8 | 8 |
| snow, 3 cm | 0 | 2 | 0 | 0 | 8 | 8 |
| snow, 4 cm | 0 | 1 | 0 | 0 | 8 | 8 |
| packed snow (friction of 0.2, 1 cm) | 7 | 8 | 7 | 8 | 8 | 8 |
| **all, of 176** | 57 | 115 | 106 | 122 | 135 | 151 |

- **Begin with `Feel`.** For the humanoid, it does the most. Eyes on top of that only help with a planner that [chooses where to step](../../docs/FOOTHOLDS.md): then, it is better on steep slopes and low stairs, but worse in snow.
- **Loose snow and stairs of 10 cm are not solved.** The humanoid stumbles in snow of 2 cm and more. On stairs of 10 cm, it gets up a few steps with a planner, but falls before it has gone sideways and round the curve.
- **It costs a bit on rough ground.** With plates of 2 cm, a load that it does not know, a delay, and shoves of 150 and 210 N, the humanoid survives 36 of 36 without, 34 with `Feel`, and 32 with eyes, too.

Snow is a simple model there: columns of 5 cm that go down if something presses on them, and stay there. The number says how deep with 32 kPa, as below a humanoid on one foot. Nobody compared it
with real snow. With `--controller`, the same grounds test any other controller that speaks like `in_mujoco`.

**If it knows the ground, it can do much more.** Give `Walk::step_on` something that knows, a `Terrain`. Then the body goes along the slope instead of level, feet turn with the ground, and they go
over the edge of a stair and come down behind it. How often robots are still up with their own sensors if somebody tells them the slope (`--how knows` and `--assume 0.55`), of 3, and of 4 for the humanoid that knows:

| | humanoid | humanoid, and it knows | four legs | four legs, and they know |
|---|---|---|---|---|
| 10° up, and down | 0, and 0 | 4, and 4 | | |
| 15° up, and down | 0, and 0 | 4, and 3 | 0, and 0 | 3, and 3 |
| 20° up, and down | | 0, and 0 of 2 | | |

All of them assume a friction of 0.55 here, where 0.6 is true. 15° is as far as the ankles of the humanoid turn, so there, a bit less friction or other noise is enough
to make it fall.

What was wrong before: a robot that walks *across* a slope has one leg above the other. It expected the ground at the height of the foot that stands, so the lower foot came down too late, and
it had fallen too far to that side until then. Straight up or down, that hardly matters. That is why it fell in curves.

**Whoever knows the slope has to believe in enough friction for it:** more than the tangent of the slope, and about 0.2 on top for walking. The humanoid that assumes 0.2 walks on 8° as long as it does not
know about it, and falls if it does, because then it never pushes hard enough along the slope to stay on it.

### Three steps at a time

`Walk::with_plan` looks for the best next three steps together (model predictive control over footsteps). It is a small quadratic program: steps as usual, legs that reach only so far and do not cross, and at the
end, the robot has to be where it could go on forever. As long as nothing is in the way, the first step is almost the same as without it.

It helps the humanoid a bit after very hard shoves, because later steps make up for what the first one cannot do. On slopes and for four legs, it makes no clear difference:

| still up after a shove | one step | three steps |
|---|---|---|
| humanoid, simple floor in Rust, 240, 300 and 360 N, of 96 | 54 | 72 |
| humanoid, `MuJoCo`, 330 and 400 N, of 30 | 27 | 30 |
| four legs, `MuJoCo`, 240 and 270 N, of 30 | 20 | 20 |

Limits for friction in the plan did not help, so there are none.

### Stairs, gaps and stones

`Walk::step_by` asks a `Planner` where to step, so that each foot lands on one flat piece of ground. The planner also chooses how long the step takes, and how to push with flat feet meanwhile. `Pieces` finds those
pieces in a `HeightMap`. There are six planners to choose from, and `Exact` is the one to begin with. It is for humanoids so far, because four legs do better without a planner on their way down: [how they compare, what works, and what does not](../../docs/FOOTHOLDS.md).

### Feeling slopes, ice and snow

`Feel` finds out with the feet alone what the ground is like, so that nobody has to guess it:

- **How steep.** A flat foot shows a plane, and tips of legs remember where they stood. It is a `Terrain`, so `Walk::step_on` puts feet on slopes.
- **How slippery.** `WholeBody` knows how the ground should push each foot, and `Touch` how it does. If it pushes less, and the foot moves away, that foot slides, and the ground pushes as much as friction
  allows. Tell `WholeBody::believe` that.
- **How soft.** If all points of a foot go down after it touched the ground, it sinks in, and the next one will, too.

You say with a `Guess` how much friction it believes in at first, and that is also the most.

It believes in 0.15 to 0.23 where 0.2 is true, and in 0.11 to 0.13 where 0.1 is. Slopes of up to 10° are off by about 1°. **It does not help in loose snow.** It knows that the feet sink in, but a humanoid still
stumbles there.

After a hard shove, a foot can really slide or seem to, and then it believes for a while that a usual floor is slippery: in 1 of 12 shoves of 180 N, and in 4 of 12 of 240 N, for up to 2.4 s or longer. It survived
all of them.

### Knowing where it is

`WholeBody` and `Walk` need the `State` of the robot, and no sensor tells that. `Sense` works it out from what a robot carries itself: a gyroscope, an accelerometer, its joints, and which
feet touch the ground (a Kalman filter for leg odometry). The sensors say how the motion goes on, and a foot that stands does not move, so its leg says how fast the body does.

If the feet are balls, tell it their radius with `with_round_feet`. They roll, and that alone made it 7 % too slow for a radius of 2 cm.

In the example `alone`, the speed of the robot is off by 0.014 m/s, what it thinks is up by 0.5°, and its place by some cm after a few metres. The speed of the humanoid is off by 0.03 m/s.

It does not see the room, so its place drifts. If somebody else does, such as a camera with a map, motion capture or satellites, tell it with `Sense::see`. Any rate will do. It believes that
bit by bit, so noise in it hardly shakes the robot.

### Feeling the ground

Without switches in its feet, a robot can still feel which of them stand. `Touch` knows how heavy the robot is, how it speeds up and what its motors do, so what is missing has to come from the
ground. On a simple floor, it is off by 3 N of 118 N for the robot with four legs, and wrong about a foot 3 % of the time.

**That is enough for four legs, but not yet for two.** On flat ground, the humanoid survives 23 of 30 shoves of 120 N with it, but on plates and with a load less than half, as you can see above. A robot
with two legs has no other foot that helps if it notices one too late. So give it a sensor in each foot.

### Seeing the ground

`HeightMap` remembers what a lidar or a camera saw of the ground, as a grid of heights that goes along with the robot. It fuses points that are more or less sure, forgets with time and with the
way, and is a `Terrain`. `spot` says how high and how steep the ground is below a foot, and `safe` finds the closest place where a foot can stand: flat, no edge, and nothing unknown.

The eyes do not see what is close to the feet, so the robot has to remember that, and meanwhile what it believes about its own height drifts. So tell the map with `feel` when a foot stands. That
corrects each height by how long ago somebody saw it. `python py/mujoco_sight.py` compares the map with the ground while robots walk with their own sensors, a simulated Livox MID-360 and a `RealSense`
D435i. The height above the feet that stand is off by, in mm (the median, and what 95 % are below):

| | around the feet, only eyes | around the feet, with `feel` | 0.3 to 1 m ahead |
|---|---|---|---|
| humanoid, level | 6 and 16 | 2 and 6 | 4 and 11 |
| humanoid, 5° up | 7 and 66 | 3 and 10 | 4 and 13 |
| humanoid, 10° up, until it falls | 7 and 32 | 3 and 13 | 3 and 12 |
| humanoid, in front of stairs of 10 cm, until it falls | 7 and 35 | 3 and 30 | 6 and 39 |
| humanoid, plates of up to 2 cm | 7 and 24 | 5 and 17 | 5 and 14 |
| humanoid, snow of 2 cm, until it falls | 7 and 20 | 7 and 19 | 6 and 14 |
| four legs, 10° up | 4 and 20 | 2 and 17 | 3 and 12 |

On stairs, a safe place can be closer to an edge than the circle of a foot allows, by about a cell. For the humanoid, that was at most 4 cm of its 10 cm, except in less than 1 of 100 places.

**Filter what your camera sees in the air.** Near edges, depth cameras mix what is near and far. The map ignores single points like that where it also sees the ground. But where nobody sees the ground, just
in front of the feet, some of many agree by chance, and it believes them.

In the examples, `Feel` says what is below the feet that stand, and the map what comes. If the map decides both, the humanoid fell more often on slopes, stairs and ice.

## One interface for all robots

This crate knows no robot. It and whatever moves the joints only have to agree on this:

- **In:** the positions and speeds of the joints, in rad and rad/s (in m and m/s for sliders).
- **Out:** one torque for each joint (a force for sliders). It is **everything the joint has to do, also against gravity.**

If a robot expects something else, write a wrapper for it, in a crate or a project of its own: a function from full torques to what the robot wants to hear. `skeg-ur` is
one. The arms of Universal Robots hold themselves against gravity, so it takes that out, keeps the limits of the motors, and has the numbers of a UR5e. Controllers
and simulations never notice.

## Where the numbers come from

From the maker, or from a URDF file. [`skeg-urdf`](https://github.com/ChanceCuddeback/Skeg/tree/main/crates/skeg-urdf) reads one on a computer, and can write the links as Rust code for a chip. If you
copy them by hand: if each joint there has the axis `0 0 1`, the numbers mean the same here. `Tree::new` refuses what cannot be, such as an inertia that
no body has.

How strong a motor is depends on how fast it turns. `Motor` says how much, from four numbers that some makers publish. With `WholeBody::with_motors`, a controller
never asks its motors for more than they have at their speed. A Go2 jumps up to 14 % higher with that.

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
| the same if it plans three steps, typically and at most | | 0.4 and 1.0 |
| both together, typically and at most | | 2.0 and 4.0 |
| `Sense::step`, with two and with four feet on the ground | | 0.6 and 1.0 |
| `Touch::step` | | 0.3 |
| `HeightMap::see`, for 100 points with their way from the camera to the room | | 0.46 |
| `HeightMap::go`, `spot` | | 0.01, 0.03 |
| `HeightMap::safe`, if the place is good and at most (0.2 m around) | | 0.05 and 1.7 |
| `HeightMap::feel`, once for each step of a foot | | 1.1 |
| `Feel::step`, and one `Feel::spot` | | 0.3 and 0.02 |

`HeightMap` is for 64 x 64 cells there, which take 49 KB.

The humanoid with 29 joints is too much for that chip: `Walk`, `Limbs` and `WholeBody` take 16 ms typically and 20 ms at most, `Sense` 1.1 to 1.8 ms, `Touch` 1.5 ms and `Feel` 0.3 ms. `Limbs` alone is 2.9 ms
of that, for 90 pairs. On a PC, `Limbs` and `WholeBody` need 0.09 to 0.13 ms for it, so the computer of a real one has time to spare.

The longer times are for a program with both robots, because the compiler then shares code between them. And for the UR5e:

| | ms |
|---|---|
| `Follow`, and `skeg_ur::Ur` behind it | 0.07 to 0.08 |
| a safety filter that keeps the hand off a table and all joints below their speed, at most | 1.2 |

## What it cannot do

- **No friction.** It is in the joints of every real robot, and often the largest error.
- **`Follow` knows no limits** of positions, speeds or torques. For those, there is `skeg::safety`. `WholeBody` knows positions and torques.
- **It cannot run or climb.** `Walk` always has some feet on the ground, and it expects that this is about level and firm, unless a `Terrain` says something else. Without one,
  plates of 2 cm and slopes of 5° are fine, but the humanoid falls on 10°. In loose snow, it falls anyway. On stairs, use `Walk::step_by` with a planner.
- **`Walk` keeps still what does not walk.** Arms help with the balance, but only because `WholeBody` finds that this is best at the moment. Nothing plans ahead with them.
- **`Feel` does not see ice before it steps on it.** While a robot stands still, its feet do not push sideways, so they feel nothing. It needs to know the pushes to about 2 % of the load. In the simulation,
  `Touch` does. With gears that rub, it may not, and then force sensors in the feet are better.
- **`Limbs` cannot always stop in time.** After hard shoves of 240 N and more, the arms of the humanoid sometimes still touch its body for a moment. It also does not feel that they touch.
- **`Sense` does not see the room.** Its place, its height and which way it looks drift: in a minute with 14 shoves, its height by 10 cm, and its place by 4 cm. For a goal in the room, somebody
  has to tell it with `Sense::see`. It has to start while the robot stands still, and it expects level ground if feet are round.
- **No simulation of contact.** `Floating::step` lets robots fall through the floor, unless you say how the floor pushes. For that, we use `MuJoCo`.
- **`Posture` finds the best posture nearby,** and no way there. If it gets stuck, start from somewhere else.
- **Slopes come from numbers that carry them,** and not from formulas of their own. That is exact, but formulas would be some times faster.
- **No closed loops of links.**

## How we know that it is right

`py/body_reference.py` asks [Drake](https://drake.mit.edu) about 100 random trees with up to 12 hinges and sliders, and about 100 states of a UR5e, some with a load or on a ceiling. All
answers agree to 1e-9, and in `f32`, torques of the UR5e to 1e-4 N m. The same goes for 75 trees with a free base. `MuJoCo`, which shares no code with Drake, says the same to 1e-13 if forces push at the
feet. A swinging arm keeps its energy, a robot in free fall keeps its momentum, and an acrobot and a cart-pole from links do the same as those that were
written by hand.

For `WholeBody`, `MuJoCo` provides the numbers of 50 random robots on up to four feet, and Clarabel solves the usual quadratic program with them. It finds nothing better: costs agree to
1e-9, and pushes to 0.001 N. And it steers a robot with four legs and a humanoid in `MuJoCo`, with friction, round feet and shoves that it does not know about
(`py/mujoco_legs.py`). What the ground really does to each foot is never more than 4 N off what it wanted, once it stands.

For the plan of `Walk`, `py/steps_reference.py` moves the pendulum with `SciPy`, adds up all later steps one by one, and lets Clarabel find the best ones, for 60 random robots with 2 to 4 groups of feet.
Places agree to 1e-5 m, and to 1 mm in `f32`.

For `Sense`, there is a robot whose motion is known exactly. Without noise, it finds that motion to a few mm and mm/s. With noise, its errors are about as large as it says
(10.4 instead of 9 for the usual measure, NEES, over 20 runs). The rest comes from the gyroscope, which tells the mean over the last step and so is half a step late.

For `HeightMap`, numpy and scipy work out the same in other ways: many readings of a cell as one problem of least squares, what a foot tells as a normal distribution of all cells, and the plane
below a foot (`py/map_reference.py`). They agree to 1e-7 m or better.

Slopes along the state of a robot with a free base, also if something holds it, are the same as from small steps, and so are the slopes of slopes. For `Posture`, Drake looks for the same with its own inverse kinematics, for
24 random trees with 12 joints. It never finds anything better.

The numbers of the G1 come from `MuJoCo` Menagerie. Its forces, its center of mass and its feet are the same as those of the original there, to 1e-5 N m and 1e-8 m (`py/g1_links.py`).
