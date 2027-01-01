# A library for robots with many joints

December 2026. What it is for, what we measured, and in which order to build it. Part 1, arms, is done: [`skeg-body`](../crates/skeg-body), with a UR5e in
[`skeg-ur`](../crates/skeg-ur), after [this plan](plans/2026-12-27-skeg-body-arms.md). The rest is still a plan.

## The goal

Every model in Skeg is written by hand: a pendulum, a cart with a pole, the acrobot. That ends at about two joints. The equations of an
arm with six joints fill pages, and nobody gets them right.

So the library should take a list of links and joints, and answer what controllers ask:

| Question | Name in textbooks | Who asks |
|---|---|---|
| Which torques give these accelerations? | inverse dynamics | arms that follow a path, whole-body control |
| How heavy is it in each direction? | mass matrix | the same, and every simulation |
| How does it move with these torques? | forward dynamics | simulations, `optimize`, `safety` |
| Where is the hand, and how does it move with each joint? | kinematics, Jacobians | everything that touches something |
| Where is the center of mass, and how much momentum is there? | centroidal dynamics | walking, balance |

It opens up much of what we still lack from *Underactuated Robotics*: whole-body control, push recovery, planning through contact, and
real arms and legs for all solvers that we have.

## What there is already

| Library | Why not simply that |
|---|---|
| [Drake](https://drake.mit.edu), [Pinocchio](https://github.com/stack-of-tasks/pinocchio) | C++, and made for computers. They are what we test against |
| [`featherstone`](https://docs.rs/featherstone) 0.1 | Rust, and it has all three algorithms and contact. But it keeps its state in vectors on the heap, and only in `f32`. So it does not run on our chips, and our solvers cannot get slopes from it |
| [`dynamics-rs`](https://docs.rs/dynamics-rs) 0.0.3 | Rust, close to Pinocchio, and calls itself experimental |

What we need and did not find is one library without a heap, with sizes that are known in advance, and for any number type. The last point matters:
if a model is written for any [`Number`](../crates/skeg/src/optimize/number.rs), then iterative LQR, MPC and the safety filter
work with it at once.

## What we measured

A prototype of about 100 lines, for trees of hinges. (It is not in the repository.) For a tree with 12 joints, it agrees with Drake to 5e-13 in `f64`, and to 1e-5 of 60 N m in
`f32`. On an emulated Cortex-M4F at 168 MHz, in `f32`:

| Joints | Inverse dynamics | Mass matrix | Forward dynamics | All slopes of the inverse dynamics |
|---|---|---|---|---|
| 6, an arm | 0.030 ms | 0.042 ms | 0.079 ms | 0.9 ms |
| 12, a trunk with three legs | 0.059 ms | 0.096 ms | 0.219 ms | 3.9 ms |
| 18, as many as a body with four legs | 0.089 ms | 0.178 ms | 0.430 ms | 9.2 ms |

The emulator counts cycles, but no waiting for the flash memory, so a real chip is somewhat slower. "Forward dynamics" is the mass matrix, the inverse dynamics and a
Cholesky factorization. The slopes are those along all positions and speeds, from numbers that carry them along.

What follows from that:

- **An arm can use its full model a thousand times per second,** with most of the time left.
- **The model is not what limits whole-body control.** For four legs, it needs about 0.27 ms. What the optimization on top takes is open.
- **Slopes from numbers are enough for an arm, but not for four legs.** A plan with 20 steps would need at least 180 ms for the slopes of a single pass. The
  known closed formulas (Carpentier and Mansard, 2018) should be several times faster. We have to write and measure them to know.

## Decisions

The first three parts were built like that.

- **A crate of its own, `skeg-body`,** in this workspace, and like `skeg` without `std` and without a heap. `skeg` has no models and no
  orientations [on purpose](SKEG.md#decisions). It depends on `skeg` for numbers and slopes, and `skeg` knows nothing about it.
- **A robot is an array of links,** `[Link; N]`, each with its parent, and parents first. `N` is known to the compiler, so all sizes are.
- **Every joint has one degree of freedom:** a hinge or a slider. A ball joint is three hinges, as in most robots. Only the body of a robot that walks or flies is
  different, see part 2.
- **Vectors with 3 numbers in the axes of each link, and not matrices of 6 × 6.** That is what the prototype does. It needs fewer multiplications,
  and each line can be compared with a drawing.
- **Forward dynamics from the mass matrix first.** The articulated-body algorithm grows more slowly with the number of joints, but we need the mass matrix
  anyway. If simulations of long chains become important, it can be added.
- **It knows no robot.** It takes angles and speeds, and says the full torque of each joint, also what it takes against gravity. A robot that expects something else gets a wrapper
  in a crate of its own, with its numbers. The first one is `skeg-ur`. Reading a URDF file happens on a computer, and writes an array of links:
  [`skeg-urdf`](../crates/skeg-urdf).
- **Drake is the reference,** as for the rest.

## The parts

Each one is useful alone, and gets its own pull request.

1. **Arms.** Hinges and sliders on a fixed base: inverse dynamics, mass matrix, forward dynamics, places and Jacobians of points, center of mass, energy, and a
   controller that uses the model to follow a path. The first robot is a UR5e.
2. **Bodies that float.** The base gets a place, an orientation and six speeds. Its state is not a plain vector, so it implements
   [`Manifold`](../crates/skeg/src/manifold.rs), as filters already need. Also the momentum about the center of mass.
3. **Feet on the ground.** Forces at contacts, and whole-body control: the accelerations and forces that come closest to what a plan wants, where no foot slides and no
   motor does too much. (After Kuindersma, Permenter and Tedrake, 2014. The notes have no text for that yet.) It has the
   [safety filter's](../crates/skeg/src/safety.rs) kind of problem, but larger: about 30 unknowns for four legs. First find out which of our solvers
   does that in under 1 ms, and write a new one only if none does.
4. **Fast slopes,** in closed form. They have to be the same as those from numbers, which makes them easy to test.
5. **Contact on a computer,** in `skeg-lab-optimal`: a simulation where things touch, slide and come to rest, and then plans that find out by themselves
   when to touch the ground (contact-implicit optimization).

Parts 4 and 5 do not depend on each other. Closed loops of links and inverse kinematics can come after part 3.

## What part 1 came to

- 100 random trees with up to 12 joints agree with Drake to 1e-9 in everything, and so does a UR5e, also with a load and on a ceiling. In `f32`, its torques are off by 3e-5 N m of 100.
- Nothing in `skeg-body` is there only because of one robot. A UR5e that holds itself against gravity stays within 2e-4 rad of its path through its wrapper, and gets 0.12 rad off without it.
- For a UR5e, torques take 0.031 ms on the chip, the mass matrix 0.045 ms and accelerations 0.079 ms, as in the prototype.
  (Up to 20 % more if the program has a second robot, because the compiler then shares code between them.) A step of `Follow` with the wrapper takes 0.067 ms of the
  2 ms that the robot gives.
- With the whole model, its hand draws a circle to 0.05 mm in a simulation, instead of 75 mm with springs alone. An unknown load of 3 kg makes that 46 mm.
- A `SafetyFilter` keeps the hand off a table and all joints below their speed. It takes up to 1.2 ms. That was 2.7 ms until the arm was worked out only once per step, which is
  what `Tree::response` is for.

One thing went wrong on the way: the tool that counts cycles missed all code that had run before a step began. So all times that we wrote down before were too low, for the cone solver
by a third. It is fixed, and checked against a count of single instructions. The times here are new.

## What part 2 came to

- `Floating` is a `Tree` on a `Base` that is free. 75 random ones with up to 12 joints agree with Drake to 1e-11 in everything. Nothing about arms changed, and they are as fast as before.
- The base moves in the axes of the room and turns about its own. Rust cannot add 6 to the number of joints yet, so forces and the mass matrix come in blocks: the base, the joints, and
  what is between them. That also helps: accelerations solve for the joints first, and then for the 6 numbers of the base.
- A robot with four legs and 12 joints needs 0.08 ms for its forces, 0.11 ms for its mass matrix and 0.34 ms for its accelerations.
- `Pose` and `State` are manifolds. An LQR from `skeg` brings a drone back from 1 m away and on its side.
- A UR5e on a satellite of 100 kg misses its goal by 17 cm if it thinks that it is bolted down, and by less than 0.01 mm if each step counts how the satellite answers. If it goes round in a
  loop five times, the satellite turns by 36°, while the momentum of both together stays 0. (The example `in_space`.)

Two things went wrong on the way. A base without mass gave accelerations of 1e17 m/s², because only rounding was left to divide by. There is no right answer for one, so
`Floating::new` refuses it. And the tests of part 1 would have passed results that are not a number, because `f64::max` skips those. There were none.

## What part 3 came to

- `WholeBody` finds the torques with which a robot gets closest to what you want while it stands. In 50 random cases with numbers from MuJoCo, Clarabel finds nothing better.
- **None of our solvers for chips did that in time.** The first version used [`Allocator`](../crates/skeg/src/allocate.rs), with 28 unknowns, and took 15 ms on the chip, and up to 39 ms. So there is
  a new one, [`Squares`](../crates/skeg/src/optimize/squares.rs): least squares with limits, for small problems that change every time. With 24 unknowns, it takes 1.3 ms if the robot stands, and up
  to 3.8 ms if something hit it, at 168 MHz. The goal was 1 ms, so we missed that. It is enough for 500 steps per second while it stands, but not after a hard bump.
- **In MuJoCo, it stands.** The robot sways, lifts a leg, and takes shoves of 50 to 80 N for 0.1 s, with a controller in `f32` that runs 500 times per second. What the ground
  does to each foot is within 4 N of what the controller wanted.
- **Friction is not a detail.** The same controller slid 12 cm if it believed in 0.5 where 0.6 was true. If it ignored friction, it fell. If it believed in 0.3, nothing slid. (Now feet that stand
  also brake. With that, 0.5 is fine, and it slides 15 cm if it ignores friction.)

MuJoCo found a mistake that no other test had shown. Feet can push against each other without moving anything, and nearly nothing said how much. In `f32`, rounding decided that, and pushes
jumped by up to 34 N from step to step. All accelerations were right, so the comparison with Clarabel was fine. Now small pushes count a bit more, there is a test for it, and
pushes in `f32` are off by 0.04 N.

## What came after part 3: steps

- `Walk` decides when and where to step, from the point where the robot would come to rest. On an ideal stick that falls over, one step catches a shove, and it walks at exactly the speed that
  you want. In MuJoCo, a robot with four legs trots ahead, to the side and round curves, and is as fast as it should within a few percent on flat ground.
- **It survives twice as much.** Without steps, all shoves of up to 90 N, and none of 150 N. With steps, all of up to 210 N if it stands, and of up to 150 N if it trots. With noise, a delay, an
  unknown load and rough ground, 179 of 180 with up to 150 N. (`python py/mujoco_legs.py --table`)
- **250 steps per second are enough.** It survives as much as with 500. With 166, it does not. On the chip with 168 MHz, a step takes 2.0 ms typically and
  4.0 ms at most. So usually that is enough, but the worst case leaves nothing to spare, and a real chip is a bit slower. For a robot, take a faster one.
- `Squares` has limits with a price now, so that they give way if nobody can keep them. That is exact, too. `WholeBody` needs it for the ends of joints.

Each fall in MuJoCo showed something, and most of that was not about steps:

- The robot dropped although two feet stood, because height counted no more than the way to the side. Weights are per direction now.
- A knee became straight and bent the wrong way, so joints have ends now.
- A weak shove was worse than a strong one, because one foot landed on another. Feet keep apart now.
- A foot slid off an edge and pushed against the air. It looks for the ground now.
- Long steps are worse than short ones: the body hangs so far from its feet that friction cannot hold it.

## What came after steps: knowing where it is

- `Sense` works out the state from a gyroscope, an accelerometer, the joints and the feet, with the Kalman filter of `skeg`. **In MuJoCo, the robot now runs on nothing else.** The sensors have
  noise, and errors that stay the same, such as 0.3° in each joint.
- **It survives as much as before.** If it trots, all shoves of up to 150 N and 13 of 15 with 180 N. With a delay, an unknown load and rough ground, 180 of 180 with up to 150 N, and 58 of 60 with 180 N.
- **Round feet roll.** The first version thought that it was 7 % slower than it was. In MuJoCo, smaller feet made that error smaller in proportion. Now it knows that its feet are balls, and the speed is off by
  half as much.
- The filter took 0.97 ms with two feet on the ground and 1.66 ms with four. Now it takes 0.61 and 0.99 ms. It skips what is 0, copies less, and takes no sines in `f64`. All Kalman
  filters of `skeg` get the first two.
- **With 250 steps per second, it is worse now:** 54 of 60 shoves with 150 N, instead of all. And all three together take about 2.5 ms typically and 5 ms at most on the chip with 168 MHz. So 250 per second is
  possible most of the time there, but not always. A chip that is twice as fast has enough time for that, and one that is three times as fast for 500.

## What came after that: a humanoid, and nothing special for it

- **The same code walks on two legs.** `Walk` used to expect that the feet that carry the robot are below it. Now it works out how the robot has to sway from where the feet of each group are. That covers a
  trot, a pace, one leg at a time and two legs, and each goes at the speed that it should, to 0.02 m/s.
- The G1 of Unitree, with 29 joints and 33 kg, walks in MuJoCo with its own sensors only. With a delay, an unknown load, rough ground and friction in its joints, it survives 236 of 240 shoves of 90 to 180 N.
- **The robot with four legs got better, too,** without any new number: 29 of 30 shoves with 240 N instead of 14.
- `Touch` feels which feet stand, from the torques of the motors. `Sense::see` takes a place and a heading from outside.
- **Its arms and legs are solid, and it knows that.** At first, they went through each other in the simulation, and in 14 % of a run a hand was inside a hip. With the published shapes, they stop each other.
  `Limbs` keeps them apart before that. In 18 runs with shoves of 180 N, nothing touches, and in 2 of 18 with 240 N something does for a moment. It is for any robot, also for two arms.
- The chip with 168 MHz is too slow for the humanoid: all parts together take up to 23 ms for a step, and it needs one every 2 ms. A PC takes about 0.1 ms. For the robot with four legs, nothing changed.

Again, each fall showed something that was wrong for all robots:

- A corner of a foot that carried nothing was taken for one that had lost the ground, so it hesitated between two feet.
- The hips stayed at the same height on wide steps, until a knee was straight.
- A push that is not possible was made shorter, and not moved to the closest point of the feet.
- Feet that stood were told not to speed up, but not to stop. So a foot that had begun to tip went on. This one change brought it from 6 to 29 of 30 on rough ground.

## What came after the humanoid: hands, postures, and plans for the whole body

- **One simple thing for all wishes.** A `Pull` is a direction in which the robot can move, and how far it should go. `Reach` makes six of them for a hand, `WholeBody` takes them as accelerations and
  `Posture` as steps. Limits are the same with `Bound`. So balance, limbs and hands need nothing of each other.
- **`Posture` is inverse kinematics,** for arms and for robots with a free base. Drake finds nothing better in 24 cases. The first version judged a step by a fixed and high price for each broken limit, and then it could
  hardly move along a limit that bends. Now that price is twice what the limit really pushes back.
- **`Floating` has slopes along its state.** Solving with numbers that carry slopes would take long. So it solves with plain numbers, puts the answer into the inverse dynamics with slopes, and what is missing there
  is the slope of the answer. For second derivatives, it does that twice.
- **`Ilqr` and `Mpc` plan with orientations** now. See [SKEG.md](SKEG.md#orientations-in-the-optimizer).
- **Two robots plan a jump with the same code,** and do it in MuJoCo. The one with four legs lands 27.5 cm ahead, and the humanoid 27 cm, where both planned 30.

What went wrong on the way to that jump:

- From standing still, the planner found nothing. It needs an idea that already works. So it begins with a hop of 0.1 s, and lets that grow.
- The first plan was `Solved`, and impossible: a hip kicked with 38 rad/s in the last step on the ground, and the robot got momentum from nowhere because a step of 20 ms was too coarse for that. A plot of how hard the
  ground pushes showed it, below 0 in the air. Now the flight is simulated by a better method, fast joints cost something, and a test looks at the momentum of every step.
- Four corners of a foot that lands not quite level want four different things. Without some give, pushes became a million times the weight.

## At the same time: ground that is not level

`Walk` asks a `Terrain` about the ground. Three parts were built side by side, each checked against the simulation and then put together:

- **Feet feel it** (`Feel`): how steep, how slippery and how soft. This did the most. With its own sensors and told nothing, the humanoid now walks on slopes of 10° (16 of 16, before 0) and on ice with a friction of 0.15 (8 of 8,
  before 0).
- **Eyes see it** (`HeightMap`): a simulated lidar and a depth camera, 5 mm off in the usual case. That gets a Go2 up stairs, see below. The humanoid gains little so far.
- **Three steps at a time** (`Walk::with_plan`): not clearly better than one step, except after very hard shoves. So it is only an option.

What was wrong on slopes was simple: the lower foot came down too late, because it expected the ground at the height of the other one.

What is still open: loose snow, stairs of 10 cm (see [where to step](FOOTHOLDS.md)), and how much the height drifts that `Sense` believes in, up to 16 cm in 18 s on a slope of 5°.

## Then: a robot with four legs that you can buy

- The Go2 of Unitree stands and trots in MuJoCo with the code and the numbers of the made-up robot. Only what it is changed: its file, and 0.01 kg m² for each motor, which the file does not say.
- **It survives more than the made-up one:** with the same kind of motors, 113 of 120 shoves of 240 and 270 N, where that one survives 73. It is heavier, 16 kg instead of 12, and its knees are twice as strong.
- **Motors are not what makes it look good.** After hard shoves, its knees turned with up to 31 rad/s in the first simulation, and those of the real one can do 15.7. So now a `Motor` gets weaker the faster it turns,
  with the curves that Unitree measured. That hardly changed how much the robots survive. [The plan](plans/2026-12-28-real-motors.md) has the numbers, and what is still missing: friction with a
  source, and heat.
- **If the controller knows its motors, it jumps up to 14 % higher.** With a heavy load, that helps little: up to 20 kg on its back are fine, and with more it tips over.
- **With its own eyes, it climbs stairs of 15 cm** in 17 of 20 cases, without a planner that chooses where to step. Down stairs of 10 cm, it falls.

## Then: nothing but their own sensors

At first, some simulations told the robots more than a real one can know: where they are, which feet touch the ground, or where the next stair is. Now no simulation in MuJoCo does that. A robot gets a gyroscope, an accelerometer, its joints, the currents of its
motors, and what its eyes see, with noise and late. And no two runs are the same: other stairs, another slope, another load, and parts and motors that are a bit off.

The humanoid fell in 34 of 36 walks at first, on level ground and gentle slopes. Each fall showed something that a real robot would have run into as well:

- **Noise looked like landings.** `Touch` took all joints for equally good. Now it weighs them by their noise, as a textbook does, and a test compares both. That was most of it.
- **Torques and joints have to be from the same moment.** With one step in between, each jump in a torque looked like a landing.
- **A load is something that is missing all the time.** So `Touch` learns it, and the robot with four legs does not sink to the ground any more.
- **A toe that scrapes over an edge has not landed.** If the foot is free again, it goes on.
- **Its own legs are in the picture.** The robot knows where they are, and leaves them out.
- One mistake was ours: the first picture was taken before the robot was in its place, so its map began with walls that were not there.

After that, 36 of 36 walks were fine. What did not survive is what we believed about stairs: with robots that know everything, planners looked useful, and [with their own sensors, they are not](FOOTHOLDS.md).

One test began to fail only on another computer. There, sines are rounded in another way, and in snow, that decides who falls. A test about luck has to count several different runs.

## Then: a box between two hands

The humanoid looks for a box on a table, walks to it, lifts it between its hands, and walks away with it. In MuJoCo, it did that in 38 of 40 runs, half of them on tables that we also used while we built it. It never fell. In each run, the table is somewhere else, and the box is another one: 0.7 to 3 kg, with a friction of 0.4 to 0.8. (`python py/mujoco_carry.py --count 20`)

It believes little: there is something with a flat top on something flat, and it fits between two hands. Its camera says where and how large that is, to about 1 cm. Its hands have no sensors. What presses them, it feels with its motors, like its feet.

What it took, and what is in `skeg-body` now because other robots need it, too:

- **Other pushes count** (`WholeBody::reckon`). To press with 40 N, it reckons with a box that presses back. That also keeps it on its feet.
- **What it carries belongs to its balance** (`Walk::carry`). Without that, it ran after the box and fell forward.
- **Hands or loads, not both** (`Touch::without_loads`). `Touch` learned a weight that was not there, 90 N after some seconds, because fingers do not touch exactly where it expects that. If hands feel what they hold, there is no load to learn.
- **It has to press along the line between its palms.** Straight to the side sounds right, but if one hand is a bit higher, that turns the box, and then it is even higher.
- **It walks with its arms down, and raises them in front of the table.** With raised arms, it cannot go sideways as fast.

What it cannot do:

- **It sometimes holds the box at a slant,** and does not notice.
- **It cannot press with more than about 50 N.** With more, its walk gets restless. So boxes of 3 kg with a friction of 0.4 are close to the end.
- **If it loses the box, it only looks again on the table,** and not on the floor.
- It walks by what its feet feel. The map of its eyes takes the table for a stair.

## Then: a hand with fingers

The same humanoid picks up a can or a square block with the hand that Unitree sells for it, with three fingers and seven motors. It did that in 18 of 20 runs on tables that nobody had tried before, and in 18 of the 20 that we used while we built it. It never fell.
The things weigh 100 to 600 g, are 4 to 7 cm wide and 10 to 22 cm high, and have a friction of 0.4 to 0.9. (`python py/mujoco_fingers.py --count 20`, and `--from 400` for the others)

Its fingers feel nothing. They only know how far they are bent, and what their motors do. That is enough:

- **They pull a bit all the time, and go around whatever is there.** Nobody plans where they touch it.
- **Then they stay like that.** If they only pulled, the thumb would give way to the two fingers.
- **If they close all the way, there is nothing in between.** Then the robot steps back and begins again.
- **The arm learns what pulls it down,** such as the weight of the thing and friction in its joints. Without that, the palm turned down by 30° while it walked.

- **What does not fit into a hand is not the thing.** Some looks of its camera also showed its own hand, and one of them was enough to move the thing by 13 cm.

(In these runs, its hand reached out while its body still swayed. [That is better now](#then-steady-hands-and-rough-ground).)

What it cannot do: if something lies on the table, it does not know how to take it. In the simulation, its fingers go through each other and through its own body.

**One thing that looked like a weak grip was the simulation.** Things slid out of the hand by 5 mm each second while the robot walked, however hard it held them, and however slippery they were. MuJoCo stops something that slides within a time that one can choose, and it leaves out
how contacts speed up in a hand that turns. So the thing slid all the time, and half as long a time made it slide less than half as fast: 21, 10, 3, 0.7 and 0.1 mm in 2 s for 0.04, 0.02, 0.01, 0.005 and 0.0025 s. Now that is 0.004 s for boxes and for things. What is really slippery (0.1) still falls.

## Then: a humanoid that does not throw its arms around

While it walked, its trunk and its arms moved fast. No term was missing in the dynamics of its joints: `Floating::forces` has all of them, compared to Drake. What was missing was a wish. `Walk` plans as if all of the mass were in one point, and one point cannot turn. So nobody told the whole-body controller
that the robot should not turn about its center of mass either, and it swung its trunk to push that center to where the plan wanted it.

Now it can have that wish (`Floating::center_turns` and `effort_calm`): the turning as a whole should stop, with 5/s, about both level axes. About the vertical axis, it may turn, because legs and arms swing against each other there. In MuJoCo, with its own sensors:

| | before | with it |
|---|---|---|
| Turning as a whole, roll and pitch, two walks | 0.55 and 0.82 kg m²/s | 0.20 and 0.17 |
| Shoves of 300 N, everything is hard | 17 of 24 | 20 of 24 |
| Shoves of 360 N, everything is hard | 15 of 24 | 22 of 24 |
| Slopes of 8°, up and down | 23 of 24 | 24 of 24 |
| Stairs of 5 cm, no planner | 2 of 12 | 9 of 12 |

**High stairs need a bit of freedom.** Legs that swing up 10 cm turn the robot ahead and back by twice as much as on level ground, and only its waist and its arms can make up for that. If it must not turn at all, its waist gets to its end, its motors to their limits, and it falls. So if somebody chooses its
steps, turning ahead and back counts less (`effort_climb`). With a planner and a simulation that both know everything, from 8 places to start:

| Stairs | without the wish | the same as on the ground | `effort_climb` |
|---|---|---|---|
| 10 cm up | 8 of 8 | 3 of 8 | 8 of 8 |
| 13 cm up | 2 of 8 | 0 of 8 | 8 of 8 |
| 10 cm down | 5 of 8 | 8 of 8 | 8 of 8 |

With its own sensors in MuJoCo, it still falls on stairs of 10 cm. And `effort_climb` does not help against shoves. What is left: one plan that says how much the robot should turn, for both.

## Then: steady hands, and rough ground

The arms moved fast while the robot carried something, because its hand had to follow its pelvis, and that sways with each step. Three things changed that:

- **Its hand follows where the robot wants to go, and not how it sways** (`smooth.rs`). As long as the thing is on the table, the hand even stays where it is in the room.
- **It waits until it stands still** before it reaches for something.
- **How fast the goal of its hand moves counts, too.** Otherwise, the hand stayed behind, aimed further and further ahead, and then went 4 cm too far.

| | before | now |
|---|---|---|
| Things picked up and carried, tables that nobody had tried before | 18 of 20 | 40 of 40 |
| How much the hand shakes while the robot walks | 3.4 m/s² | 1.1 m/s² |
| Fastest joint of both arms, on average | 1.6 rad/s | 1.1 rad/s |
| How much the box shakes, 4 runs | 2.1 m/s² | 0.9 m/s² |

Now the wish not to turn as a whole also helps while it carries something. On a course with loose plates of up to 2 cm, a ramp of 8° up and down, a slippery part (friction 0.3) and three steps of 3 cm, all without a map, it stayed up in 8 of 10 runs, and in 5 of 10 if that wish counted half as much. 9 of 10 got over all of it.
In 6 of 10, it still stood at the end and had the thing in its hand. (`python py/mujoco_course.py --count 10 --from 600`) On ice (friction 0.2) in the middle of a normal floor, it nearly always falls: it does not see that coming.

## Then: a look ahead, as in Atlas

The hydraulic Atlas of Boston Dynamics had three layers: a list of moves, a controller that always looks about a second ahead, and one that finds the torques. We had the last one, and one move for the first (the [jump](../examples/ua-legs/src/jump.rs)). Now there is the one in the middle
([`foresight`](../crates/skeg-body/src/foresight.rs)), and something that goes from move to move with it ([`stride`](../crates/skeg-body/src/stride.rs)). This is our own design after what they wrote about it. They never published theirs.

- **The plan** takes the robot as one stiff body on soles without mass (centroidal dynamics). It decides how hard and where the ground pushes each sole, where the feet land, how the body turns, and how much longer or shorter each part of a step takes. It looks 0.8 s ahead in 20 steps. An [`Ilqr`](../crates/skeg/src/optimize/ilqr.rs)
  makes one round 100 times per second, always from the last plan. (Model predictive control with real-time iteration.)
- **A move** that goes on and on only says when which sole is on the ground (`Rhythm`). There are a walk and a jog. A move that happens once is a sketch of a jump: how long it goes down, flies and comes to rest, where it lands and how far it turns ([`Leap`](../crates/skeg-body/src/leap.rs)). The plan already sees the next move before it begins.
- **The whole-body controller** follows how the center of mass should speed up and how the whole robot should turn.

The same code makes a robot with four legs trot. (`tests/ahead.rs`)

**The plans are right.** Another solver (`py/foresight_reference.py`: rotation matrices, JAX and L-BFGS-B) finds the same costs for eight robots that stand, walk and run, to ten digits. Without help, ours finds all of them, and for one a plan that is 0.4 % better.

**It is about as good as the usual walk, and it can also jog.** In MuJoCo, both with their own sensors, on runs that nobody had tried before (`python py/mujoco_ahead.py --from 9500`):

| | the usual walk | with a look ahead |
|---|---|---|
| Shoves of 300, 360 and 450 N, from all sides | 24, 20 and 18 of 24 | 22, 19 and 17 of 24 |
| Level ground, 8° up and 10° down | 24 of 24 | 24 of 24 |
| 12° up | 3 of 8 | 7 of 8 |
| Ice everywhere (friction 0.2) | 8 of 8 | 8 of 8 |
| Snow of 3 cm | 0 of 8 | 1 of 8 |
| Jog with 0.94 m/s, no foot on the ground for 15 % of the time | cannot | 8 of 8 |

In an earlier count from other starts (9000), the usual walk got up 12° in 7 of 8 runs and the new one in 8 of 8, and 14 of 16 jogs stayed up. So the difference on that slope may be luck.

**What we learned:**

- **Without any input, a push should point at the center of mass.** At first, no input meant a push straight up. Then the robot turned over in every first guess, and the solver often got stuck.
- **A foot that feels something has not landed.** A leg that swings hard looks like a contact in the torques of the motors. The robot then stood on a foot in the air. Now the ground must also have stopped the foot. That was the largest step against shoves: from 15 to 22 of 24.
- **The same for a foot that stands:** right after a shove, the robot does not feel its feet for up to 40 ms. If it stops pushing then, it falls.
- **Trunk and arms count, too.** If the plan only looks at the pelvis, the robot bends its waist more and more to keep that upright. So the plan gets how the whole robot is turned on average.
- **A plan that corrects how the robot turns too hard gets in its own way.** The jerks looked like a slip to `Feel`, which then believed in ice. With much less of that, it stayed up in 16 of 16 walks on slopes instead of 9.

**What it cannot do yet:** deep snow, stairs (it walks as if there were no edges), and a jog with longer flights: with soles on the ground for 36 % of the time instead of 40 %, it fell in 2 of 3 tries while we built it. The friction in the plan is fixed, even if the robot feels ice. And a plan takes 2.8 ms on a computer, so it is too much for a small chip.

### It leaps

`g1::MOVES` has six of them: ahead, back, up, a quarter turn, onto a box and down from one. The same runs as above, with new starts (`python py/mujoco_ahead.py --leaps --count 16 --from 9700`):

| | stays up | on average |
|---|---|---|
| 40 cm ahead | 16 of 16 | 43 cm |
| A quarter turn | 16 of 16 | 92° |
| 30 cm back | 16 of 16 | 31 cm |
| As high as it can | 13 of 16 | 0.47 s in the air |
| Onto a box of 20 cm, and of 30 cm | 14 and 11 of 16 | |
| Down from 10, 20 and 30 cm | 13, 13 and 5 of 16 | |
| A course: onto a box of 15 cm, down, onto one of 20 cm, down | 5 of 16 | passes all four edges in 7 |

On the course, nobody tells it when to jump ([`explore`](../examples/ua-legs/src/explore.rs)). It walks until its own eyes find an edge (`Brink`), stands at the right distance, and jumps up or down. In every run, the boxes are somewhere else and have another height.

**What we learned:**

- **Never leap without knowing the ground there.** Its eyes need a moment to see that the floor behind an edge is lower. At first, it jumped after exactly 1 s, still believed in level ground in 5 of 6 runs, and came down 20 cm too late. Now it waits.
- **Come to rest from where you are.** The ground stops a part of the body at once when it lands. A controller that sticks to its sketch then pushes *less*, because the robot falls less than it should, and it collapses. So the sketch begins again from what is true 30 ms after it landed.
- **A light foot is still there.** When it goes down before a jump, its feet carry little. It took one of them for lost, stopped pushing with it, so never felt it again, and jumped with one leg.
- **The right distance to a box is narrow.** At 10 cm to the last good place for a foot, its knees hit the box while it goes down. At 20 cm, its heels land on the edge. At 15 cm, it works.
- **How much it counts that it does not turn depends on the leap** (`Leap::calm`). Up or with a turn, it must not spin when it leaves the ground. Down, its legs have to stop the fall above all, and it may lean over. With the same number for both, one of them always failed.

**What limits it:** it lands with its trunk 30° to 50° ahead, because its legs swing forward in the air. The motor of its waist (50 N m) cannot stop that, and when the trunk gets up again, the rest goes back. That is why it falls off boxes backwards. A plan that only knows one stiff body cannot see that. Atlas took such leaps from plans of the whole body that were made before.

### The big Atlas, with the same controller

This is the Atlas of the DARPA Robotics Challenge of 2015: 1.9 m, 175 kg, hydraulic, 30 joints. [`atlas.rs`](../examples/ua-legs/src/atlas.rs) has its motors, feet, eyes and numbers, `py/atlas_links.py` reads the rest from the description that MIT published, and Drake finds the same forces for it as we do. The
smaller Atlas that did somersaults (since 2016) is another robot, and nobody published its numbers.

Everything else is the code of the G1: the plan, the whole-body controller, the estimator, the map and the explorer. Shoves and loads are 5.25 times as large, like its weight. New runs for both, each with its own sensors (`python py/mujoco_ahead.py --robot atlas --from 9500`, and `--leaps --count 16 --from 9800`):

| | Atlas, the usual walk | Atlas, with a look ahead | G1, with a look ahead |
|---|---|---|---|
| Shoves like 300, 360 and 450 N for a G1 | 9, 5 and 2 of 24 | 12, 9 and 8 of 24 | 22, 19 and 17 of 24 |
| Level ground | 5 of 8 | 8 of 8 | 8 of 8 |
| 8° up, 12° up, 10° down | 2, 2 and 0 of 8 | 7, 3 and 8 of 8 | 8, 7 and 8 of 8 |
| Ice everywhere (friction 0.2) | 2 of 8 | 8 of 8 | 8 of 8 |
| Snow of 3 cm | 0 of 8 | 0 of 8 | 1 of 8 |
| Jog | cannot | 6 of 8, 0.90 m/s | 8 of 8, 0.94 m/s |

| Leaps | Atlas | G1 |
|---|---|---|
| Ahead, a quarter turn, back | 14, 13 and 16 of 16 | 16, 16 and 16 of 16 |
| As high as it can | 16 of 16, 0.48 s in the air | 13 of 16, 0.48 s in the air |
| Onto a box of 20 cm, and of 30 cm | 14 and 0 of 16 | 14 and 15 of 16 |
| Down from 10, 20 and 30 cm | 9, 13 and 12 of 16 | 13, 12 and 15 of 16 |
| The course | 0 of 16 | 4 of 16 |

Both have the same new code here. What Atlas taught us helped the G1, too: on the same runs (from 9700), it came down from 30 cm in 11 of 16 instead of 5. Its walks in the first table are from before that. The usual walk of Atlas was counted before its head looked further down, but it does not use its eyes.

**What we learned:**

- **The look ahead matters more for a heavy robot.** The usual walk has numbers that fit a G1, and we did not tune it for Atlas, so that comparison is not quite fair. The new one got its own weights for how the body turns and for its leaps.
- **How light a foot can feel depends on the robot.** With 200 N as the least that counts as ground, a leg that felt for the floor could not press hard enough to believe in it. With 90 N, 16 of 16 walks on level ground stayed up instead of about 5 of 8.
- **An edge is no slope.** In a map, a cell on an edge has a height between both sides. The robot leaned as if it were a slope, and put feet on it. Now a foot goes to the closest place where a whole sole fits, and heights only count from such places.
- **A guess is not knowledge.** The map begins with a guess of level ground around the feet. That counted as known, and Atlas jumped before its eyes had seen the floor.
- **To get faster is no mistake of the plan.** The controller learns how much slower than its wish it goes. It must not learn that while the wish has just changed.
- **Look at where it lands, not only at whether it stands.** At first, we only counted who still stood at the end, and Atlas seemed to come down from 20 cm in 16 of 16 runs. In 11 of them, it had never jumped. Its head looked down by 49°, so it did not see the floor right behind the edge. Now it looks down by 63°, which its neck can do, and the leap down has the numbers of the leap up, because the old ones came from the wrong count.
- **The explorer believed in every edge,** also in one wrong cell and in edges behind it.

**What limits it:**

- **Its knees, for a box of 30 cm.** They need all of their torque (890 N m) and all of their speed (12 rad/s) at the same time.
- **Its waist.** It turns with only 106 N m, and it lands with its trunk far ahead, like the G1.
- **Edge after edge.** On the course, it passes the first edge in 14 of 16 runs, the second in 12, the third in 4 and never the last one. One leap works in most runs, but four in a row, with walks between them, rarely do.

These numbers are our guesses, as nobody published them: the inertia and the stiction of its motors, how their torque falls with speed, where its IMU is, and the noise of its camera.

### Against real robots

Until now, we only compared simulations with each other. Three groups published what their sensors measured, so we could check ourselves:

- **[A real G1](real/G1.md)** (NVIDIA): its joints stick with 0.3 to 1.7 N m, and not with 0.3. With that, our simulation is closer to it at every joint of the leg, and three times closer at the knee, in recordings of the whole leg that we did not fit. It also has a battery of 2.5 kg that our description leaves out.
- **[29 landings of a real Cassie](real/LANDINGS.md)** (University of Pennsylvania): our ground was too soft. About 2.5 times the damping fits better.
- **[A real ANYmal D](real/ANYMAL.md)** (ETH Zürich): our estimators know its speed to about 2 cm/s in snow and on stairs, from its own sensors alone.

This made the simulation harder for our robots. Then the G1 learned [how much its own joints rub](real/G1.md#with-its-friction-known). Both robots again, on the harder ground (`--from 9500` for walks, and `--from 10000` for the leaps of the G1 and 9900 for those of Atlas):

| | G1 | Atlas |
|---|---|---|
| Shoves like 300, 360 and 450 N for a G1 | 23, 20 and 17 of 24 | 19, 16 and 8 of 24 |
| Level ground, ice | 8 and 8 of 8 | 8 and 7 of 8 |
| 8° up, 12° up, 10° down | 8, 8 and 8 of 8 | 4, 3 and 8 of 8 |
| Snow of 3 cm | 0 of 8 | 0 of 8 |
| Jog | 8 of 8, 1.00 m/s | 5 of 8, 0.85 m/s |
| Ahead, a quarter turn, back | 16, 16 and 16 of 16 | 14, 12 and 16 of 16 |
| As high as it can | 15 of 16 | 16 of 16 |
| Onto a box of 20 cm, and of 30 cm | 12 and 6 of 16 | 12 and 0 of 16 |
| Down from 10, 20 and 30 cm | 10, 11 and 12 of 16 | 12, 9 and 10 of 16 |
| The course | 2 of 16 | 0 of 16 |

**Who lies on its hands does not stand.** We found that while we watched a film: after some shoves, Atlas lay on its hands, with its pelvis high enough to count as up. Now a robot also has to lean over by less than 45° in the last half second. That changed the shoves of Atlas most (43 of 72 and not 50 here, and 29 and not 32 in the table above), one of its walks up 12°, and one shove of the G1 in the older version. The numbers of the usual walk of Atlas above were not counted again, so they may be too high.

**Only `py/mujoco_ahead.py` has the harder ground,** and only these counts have the real G1. All older numbers in this repo, for example for stairs and for carrying things, are from the lighter robot with joints that hardly stick. Nobody published such measurements for Atlas, so its motors are still guesses.

## What to do next

- **Part 4,** slopes from formulas instead of numbers that carry them. It would make plans several times faster. The slopes that there are now make it easy to test.
- **Leaps from plans of the whole body,** made before, with legs and arms that have mass and with the real limits of the motors. That is what high boxes, half turns and a somersault need. And places to step on from a [planner](FOOTHOLDS.md), for stairs.
- **Stairs for the humanoid.** With its own eyes, it falls often on 5 cm and nearly always on 10 cm, with and without a [planner](FOOTHOLDS.md). The next step there is a plan that knows that legs have mass.
- **Going down stairs,** for all robots.
- **Fewer numbers for a flat foot.** Four corners have 12 numbers, but only 6 of them matter. That would help the most with the time of a humanoid, also in `Touch`, which takes 7 ms for it on a chip with 168 MHz.

If a real arm comes first: friction and the inertia of the motors, from measurements. `skeg-lab-optimal` can already
[fit](../crates/skeg-lab-optimal/src/identify.rs) such numbers for two links.

## Why a UR5e

Its maker publishes the [full description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description), and since 2025, the robots take torques from outside,
500 times per second. (The larger and smaller ones have the same shape with other numbers.) We checked the prototype with it:

- It agrees with Drake to 1e-8 N m of up to 90.
- The last joint moves 16 000 times less inertia than the first one. Even so, accelerations in `f32` are off by at most 1e-4 of 10 rad/s².

Two things about the real robot matter. It always holds itself against gravity. In a simulation, a controller that sends that as well ends up 0.1 rad off its
path, and one that leaves it out 0.0001 rad. So `skeg-ur` takes it out, and nothing else has to know. And the inertia of the motors is not in the description.
Every robot with gears has that, so there is a number for it per joint, which has to be measured. (A place to start is Gnad and others, *A complete set of physically
consistent dynamics parameters for the Universal Robots UR5e and UR10e*, 2026. We have only read its summary.)

## Books and papers

- R. Featherstone, *Rigid Body Dynamics Algorithms*, 2008. The algorithms of part 1 and 2.
- R. Tedrake, [Multi-body dynamics](https://underactuated.csail.mit.edu/multibody.html), in *Underactuated Robotics*. Constraints and contact.
- J. Carpentier and N. Mansard, [Analytical derivatives of rigid body dynamics algorithms](https://hal.laas.fr/hal-01790971v1), 2018. Part 4.
- S. Kuindersma and others, [*Optimization-based locomotion planning, estimation, and control design for the Atlas humanoid robot*](https://doi.org/10.1007/s10514-015-9479-3), 2016. And two texts by Boston Dynamics:
  [*Picking up momentum*](https://bostondynamics.com/blog/picking-up-momentum/) and [*Flipping the script with Atlas*](https://bostondynamics.com/blog/flipping-the-script-with-atlas/). The look ahead.
- S. Kuindersma, F. Permenter and R. Tedrake, *An efficiently solvable quadratic program for stabilizing dynamic locomotion*, 2014. Part 3.
