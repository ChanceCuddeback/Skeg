# Why there are two libraries

December 2026. How the control and estimation code is divided, and why. What it is all for is in [VISION.md](VISION.md).

## The goal

All control and estimation in one place, and all middleware in
[Surf](https://github.com/ChanceCuddeback/Surf). A controller that was designed on a computer has to run
on a small chip without being written again.

| Where | What | On |
|---|---|---|
| `skeg-lab` | finds and designs: data, decompositions, identification, plots | `faer`, any size, `f64`, heap |
| `skeg` | runs: controllers, estimators, filters | `nalgebra`, fixed sizes, `f32`, no heap |
| `skeg-body` | knows how robots with joints move, for the controllers in `skeg` | as `skeg` |
| `skeg-ur` | turns that into what one maker's arms expect | as `skeg` |
| `skeg-urdf` | reads robots from URDF files for `skeg-body` | a computer |
| Surf | moves data: sensors, timestamps, waves, recording, shutdown | Embassy |

Models of real things and code for their sensors belong into none of them. They start in the demo, the board
or the project that needs them. `skeg-ur` is an exception, because many people have such an arm, and it shows how to write a wrapper for another one. See "What belongs in here" in the README of `skeg`.

`skeg` knows nothing about the other two. Surf depends on it, and `skeg-lab` does as well, to hand
designs over.

## What we looked at

- **A new crate for chips (chosen).** The desktop code stays as it is and checks the new crate with
  different code and a different matrix library.
- **Making the existing crates `no_std`.** One code base, but `faer` needs a heap and sizes at run time.
- **`nalgebra` for everything.** One matrix library. In a test in December 2026, it was as fast as
  `faer` up to 100 × 100, but 3 to 5 times slower for large SVDs, and it has no eigenvectors for general
  matrices, which DMD needs. It would also have cost the independent check.

## Decisions

- **No clock.** `skeg` gets the elapsed time as a number. Surf turns timestamps into it.
- **Design in `f64`, run in `f32`.** Measured on the cart-pendulum: gains designed in `f32` were mostly
  within 3 %, and once almost 6 times too large. The same loop ran well in `f32` with a gain from `f64`.
- **Filters carry the square root of the covariance** (since 0.1.1). If one thing is known a thousand times better than another, their
  variances differ by a million, and `f32` cannot hold both in one matrix for long. In 0.1.0, a filter for how a device is turned lost track of up
  within 2 minutes in 18 of 20 tilted positions, and was sure of itself. Nothing showed its heading, which grew very uncertain. Now none does.
  Two details matter: `root - gain * (jacobian * root)` and not `(1 - gain * jacobian) * root`, which always rounds down, and no
  variance is ever subtracted from another. Filters save their root as well, so states that were saved by 0.1.0 cannot be read.
- **Each saved state begins with the number of its format.** Its bytes have no names, so those of another version could be read as
  something else: an old integral as a new derivative. The number is one byte, and takes no memory while a program runs. A state
  inside another has its own, so a change counts once. `tests/formats.rs` spells out what each saves, and fails if somebody changes that.
  It cannot see a number that only changes its unit. Recorded inputs and outputs have no number: they have to stay readable.
- **Sampled designs only.** The continuous LQR of `skeg-lab` is unstable for the cart-pendulum at 10 Hz
  with a low cost for the force. `skeg::design` works on sampled systems, so that cannot happen.
- **The Riccati equation without large matrices.** Rust cannot express "twice the size of the state" as
  the size of a matrix yet. The doubling algorithm only needs matrices of the state's size.
- **A controller says nothing if the input is nonsense.** Repeating the last command would hide a dead
  sensor. With Surf, `trip_if_idle` then switches the actuator off.
- **The filter learns the command after the limit.** Otherwise, it would believe in a force that the motor
  never had.

- **Clock synchronization stays in Surf.** It estimates too, but what it estimates is the timestamps
  themselves. Nothing without a clock could use it. The same goes for smoothing by timestamp
  (`LowPass`, rolling windows), and for the checks that watch riders.
- **The filter for orientation and the motion sensor code moved out.** Their math was sound, but they were about
  one kind of sensor. Now they are in Surf's `demo/motion`, until there is a library for such models. [`skeg-body`](MULTIBODY.md) is one for robots with joints. Its `Pose` is an orientation and a place.
- **A state only has to know small steps.** `Kalman`, `Ukf` and `StateFeedback` need no more than moving a state by a
  step and finding the step between two states. So they take any type that can do both (`Manifold`), and Skeg still has no
  orientations of its own. Uncertainties and gains are about steps, which are vectors. See
  [below](#moving-an-uncertainty-to-a-new-state) for the third method of the trait.
- **Vectors pay nothing for it.** They are the default, their numbers are the same down to the last bit, and so
  is what gets recorded. On a computer, a step takes between 4 % fewer and 1 % more instructions than before.
- **A pair, and not a tuple.** Rust cannot add the sizes of two states yet. `Pair<A, 3, B, 3>` says them, and the compiler
  checks the sum.
- **Filters and controllers share one interface.** `Controller` takes a measurement and the elapsed time, and what
  comes out is a command or an estimate. So a middleware needs one adapter for all of them, and not one each.

## Moving an uncertainty to a new state

An uncertainty is about steps from the present state, and a correction moves that state. For an orientation, the axes
of the body point elsewhere then, so the uncertainty has to be turned. By how much?

The derivative of a step, the right Jacobian, looks like the exact answer, and is the wrong one here. It turns only about half as far as the body did. The unseen direction, such as the vertical if all that sensors see is
what is up, then no longer matches what the filter takes for unseen, and each reading makes it a bit more sure
of the heading. Turned all the way (`Manifold::transport`), an error stays the same in the room, and so does what is unseen.
(Filters that are built this way are called invariant.)

A gyroscope and a sensor for "up" with a noise of 0.05, for 40 s, 400 times. The heading was uncertain by 0.3 rad at first, and
nothing says more about it. The error is the squared one compared to what the filter claims, and should be 6:

| Uncertainty after a correction | Error, `Kalman` | Error, `Ukf` | Heading off by | `Kalman` claims | `Ukf` claims |
|---|---|---|---|---|---|
| stays as it is | 20.8 | 18.1 | 0.32 rad | 0.10 rad | 0.10 rad |
| turned with the right Jacobian | 10.4 | 9.5 | 0.34 rad | 0.16 rad | 0.17 rad |
| turned all the way | 5.8 | 5.8 | 0.30 rad | 0.30 rad | 0.30 rad |

Two limits remain. If the first guess was uncertain by 1 rad, the error was still 26 and 16. And turning all the way is right if
the unseen is fixed in the room. If it is fixed in the body, the uncertainty must stay as it is: with a sensor for where a
mast on the body points and 0.6 rad at first, the error was 6.2 then, and 25 if turned. So a type decides that for all its sensors.

## The optimizer

`skeg::optimize` finds the best plan while something runs. [OpEn](https://alphaville.github.io/optimization-engine/)
is the example to follow. It needs a heap and `std`, so its code could not be used on a chip, but it runs
in our tests on a computer.

- **PANOC with L-BFGS, as in OpEn.** It inverts no matrices, needs little memory, and any set that has a
  nearest point can be a limit. Interior-point methods need fewer but much more costly steps.
- **Models are written in Rust,** and the slopes come from numbers that carry them along. OpEn generates
  code from Python instead. That can be added later without changing the solver.
- **Only the inputs are variables.** The states follow from a simulation. That keeps the problem small,
  but long plans of unstable systems are hard on the numbers. For the cart-pendulum, 1 s was fine in
  `f32`, and 1.5 s was not.
- **Input limits always hold, others almost.** Limits on the states cost more and more until they are
  kept (augmented Lagrangian). The answer says by how much they are broken.
- **Steps can get longer again.** With the method from the paper they only get shorter, and in one of our
  tests it then crawled through 20 000 iterations without getting anywhere.

- **A planner does not keep the plan from before the last reading** (December 2026). One wrong reading can make a
  pendulum that stands upright go around once. We tried to plan from both plans and to keep the cheaper one. With
  feedback and plans of up to 1.5 s, none of 1440 runs fell then, but the command for the wrong reading still pushed the
  pendulum by 0.04 rad. If the reading was refused, none fell either, and it stayed within 0.015 rad. That needs no more
  memory and nothing new, so the docs of `Mpc` say how to do it. To repeat it, run
  `cargo run --release --bin wrong_reading` in `tools/review`.
- **Limits on outputs have a price that fits, unless you set one** (December 2026). Without one, a limit that cannot be
  kept made the prices of a `LinearMpc` grow for seconds. With a fixed one, a target far away was worth breaking a limit: an
  `ExactMpc` for a cart with at most 0.5 m/s went at 2.6 m/s if the target was 30 m away. And a price in terms of the
  last cost was 0 if the end cost nothing, so limits did not count at all. Now it follows from how hard it is for the
  inputs to move the outputs, and from the distance to the target.
- **One way for all limits.** `Mpc`, `Mhe` and `Optimizer` share it. A number has to be not above 0, or
  exactly 0. Simple shapes are [sets](../crates/skeg/src/optimize/sets.rs) instead, which is much faster.

**How we know that it works.** `py/optimize_reference.py` solves the same problems with IPOPT, Clarabel
and OSQP, and gets the slopes from CasADi. All 24 plans that the test makes are among those that IPOPT
finds from 82 first guesses. 9 of them are the best one: like every solver of this kind, it finds a good
way close to the first guess, and not always the best of all.

The other two are tested with problems whose answers are known. `Optimizer` solves problem 71 of Hock and
Schittkowski and that of Rosen and Suzuki. `Mhe` is the same as a textbook Kalman filter for a linear
model, for windows of 2 to 20 readings, and the same as IPOPT for the cart-pendulum. It also gets the gas
reactor of Haseltine and Rawlings (2005) right, for which an extended Kalman filter ends up with a negative
pressure.

**How much computing?** (This and the next table are from the first version, which counted iterations. One is
about 5 of the passes that count now. They were made without feedback.) A pendulum swings up with 3 N, in `f32`, 20 steps of 50 ms, on a rail of ±0.4 m.
60 random starts each, with a model that is exactly right:

| Iterations per step | Upright after 8 s | Went over the end by more than 2 cm | Furthest |
|---|---|---|---|
| 10 | 60 of 60 | 29 | 0.62 m |
| 20 | 60 of 60 | 13 | 0.68 m |
| 50 | 60 of 60 | 1 | 0.46 m |
| 100 | 60 of 60 | 0 | 0.41 m |

These change a bit with any change of the last digits. In an earlier count, one of the 60 hovered around
straight down for 7 s first. From there, all plans of 1 s cost about the same, so nothing tells it where to
go. `suggest` helps.

**Where does the first plan start?** From inputs of 0, unless you say otherwise. For something that falls over, that can be the wrong
start. A pendulum 0.3 rad from upright, with a motor that could push it straight back, fell and came up on the other
side, with plans of 1.5 s from an `Mpc`, an `Ilqr` and a `SamplingMpc`. With plans of 0.75 s, the first two pushed it
back. `suggest_from` starts from what a `Policy` would do. With the LQR that holds the target, all three
came straight back.

**How long is a step?** That matters more. With a motor of 5 N and 10 iterations per step, 5 starts with
each of 5 pendulums, 4 of which are 10 to 20 % heavier, lighter, longer or shorter than the model says:

| Steps | Upright after 15 s | Went over the end by more than 2 cm |
|---|---|---|
| 20 of 50 ms | 15 of 25 | 0 |
| 30 of 25 ms | 25 of 25 | 1 |
| 20 of 25 ms | 24 of 25 | 10 |
| 20 of 20 ms | 0 of 25 | 10 |

With 50 ms, it never catches a pendulum of another length, not even with perfect plans. With 0.4 s in all, it
does not see that there is a way up.

**What does it cost?** On an emulated Cortex-M4F, 30 steps of the cart-pendulum take about 153 000
instructions for each iteration, and 709 000 for a plan with up to 10 of them. The longest took 1.9 million.
For one every 25 ms, that needs a chip with
roughly 80 to 150 MHz, at one to two cycles for each instruction. The planner keeps 2.9 KB.

That was without feedback. With gains along the plan and a budget of 50 passes, which is what Surf's demo uses now, a
plan takes about 885 000 instructions, and finding the state and planning took 1.72 million at most.

It was 18 times as much at first, because `libm` computes the sine of an `f32` in `f64`, and that chip does
that in software. Models use a sine of our own now.

### Next to something with hard deadlines

A solver takes a while, and nobody knows how long in advance. So nothing with a hard deadline may wait for
it. Skeg has two promises for that, and [Surf](https://github.com/ChanceCuddeback/Surf) builds on them.

- **`Anytime`: work in small portions.** `Mpc`, `Mhe` and `Optimizer` ask the model for one gradient at a time,
  whatever the problem is. An iteration of the solver would not do: it needed between 4 and 28 passes
  through the model. The budget counts passes for the same reason. When time is up, a few more portions
  give the best answer so far, and it always respects the limits of the inputs.
- **`Policy`: an answer for the coming moments.** A solver does not hand over a command, but a rule that a fast
  loop can ask at any time and that costs next to nothing. For `Mpc` that is a `Plan`. It expires.

**A plan needs feedback.** With the inputs alone, a pendulum that already stood upright fell over again
and again when its sensors were poor: 69 times in 30 runs of 10 s. A small error made the old plan useless
at its end, and the solver found another good way, once more around. More computing did not help. With
gains along the plan (`with_feedback`) it never fell, also not if each plan came a whole step late. The gains
do two things: they hold the course between two plans, and they correct the old plan before the next one
starts from it.

The gains are computed as if the last step went on for the length of another plan. At first, they were not, so there
was almost none at the end: nothing seemed to come after it. That went unnoticed until a solver was late, because
the last steps are what a loop uses then.

### Estimating with it

`Mhe` looks for the most likely explanation of the last few readings. All that it does not know counts in
standard deviations, so that one step length fits all, and a tolerance of 0.1 means a tenth of a standard
deviation. What is older than the window becomes one estimate, as in a Kalman filter. The straight lines for
that go through the best explanation, and not through what it thought at first.

**It does not replace the Kalman filters.** For the cart-pendulum with two encoders, `Ukf` is as good: the
errors of both were within 15 % of each other. And it is 19 times cheaper. On an emulated Cortex-M4F, `Mhe`
takes 147 000 instructions for a reading, with a window of 5 and about 25 passes, and `Ukf` takes 7 800. With some wrong readings, a `Ukf` with a
gate was better at the angle. `Mhe` is for limits, and for bad first guesses.

**20 to 50 passes for each reading are enough** there. With a hundred times as many, the errors were the same
to 1 %.

### Orientations in the optimizer

`Mpc` and `Ilqr` plan with any state that is a `Space`, and not only with vectors. What that took:

- **The state is a family of types.** A model is written for any `Number`, and the solver runs it once with plain
  numbers and once with numbers that carry a slope. So a `Space` is a `Manifold` that says what the same state is with other numbers in it (`Space::With`).
- **Slopes of steps.** The solver asks for the step between `next(state.plus(e))` and `next(state)`, at `e = 0`. The formulas for exponential and logarithm
  divide 0 by 0 right there. So each type looks at the value, and takes the first terms of a series if it is small.
- **What is remembered.** Gains multiply the step from the planned state to the real one. A plan writes each state down as the step from one that never changes, and turns that back into a state before it
  computes with it. So it does not matter that such steps jump after half a turn, and saved plans look the same as before.
- **`AnyTask` next to `Task`.** Every `Task` is an `AnyTask`, so nobody has to change anything. The price is that Rust lets nobody implement `AnyTask` for `f32` and `f64` at once.
- **A model may change from step to step,** and say something about a step that is no part of the state, such as how hard the ground pushed (`Noted`). Limits can look at that. A robot that jumps needs
  both.

If somebody turns the whole room, the plan stays the same to 1e-7 (`tests/space.rs`). `Mhe` still needs vectors.

## Later

This list is part of the [roadmap](../ROADMAP.md) now.
