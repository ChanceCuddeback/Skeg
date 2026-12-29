# Vision

What Skeg is for, what you can rely on, and what it will not be. What comes next is in the
[roadmap](../ROADMAP.md), and why things are as they are is in the [decisions](SKEG.md).

## What it is for

A controller that was designed on a computer has to run on a small chip without being written again. Skeg is all of
the math for that in one place: the controllers, estimators and planners that run on the chip, and the tools that
find their numbers and check them.

It is for you if

- you write firmware for something that moves, and a PID controller is not enough or you do not know whether it is,
- you have a model, or data from which to find one, and want an LQR, a Kalman filter or a planner on a chip without
  a heap,
- you want to know how sure an estimate is, and not only what it is,
- you want to try all of that on a computer first, and get the same result every time.

You do not have to know the textbooks. The docs say what something does in plain words first, and then what
textbooks call it.

## What you can rely on

These are the promises. Where the code does not keep one yet, that is a mistake, and the roadmap lists those that
we know of.

- **The same input gives the same result.** Nothing in `skeg` looks at a clock or does any I/O. You say how much
  time has passed.
- **An estimate says how uncertain it is, and that can be checked.** Each reading comes back with how surprising it
  was. If your noise figures are right, the average is known in advance.
- **Work is limited.** Solvers count their work and stop. They do it in small portions, so that something with a
  hard deadline can run next to them.
- **Nonsense does no harm.** If an input makes no sense, such as NaN, a controller says nothing and forgets it. (A
  Kalman filter ignores such a reading and goes on with its prediction.) It never repeats the last command by
  itself. What the actuator does then is up to you.
- **It fits.** No `std`, no heap and no `unsafe` in what runs on a chip, and sizes that the compiler knows.
- **The docs say what does not work.** Limits and failed attempts are part of them.

## What it will not be

- **No models of particular machines.** You write how your system moves. `skeg-ur` is the one exception, because
  many people have such an arm, and it shows how to write a wrapper for another one.
- **No drivers, units or calibration,** and no filter that only works with one kind of sensor.
- **No clock and no data flow.** That is what a middleware is for.
- **Not a certified safety system.** `safety` keeps a model within limits. It is no replacement for an emergency
  stop.

## Who does what

| Where | What |
|---|---|
| [`skeg`](../crates/skeg) | runs in the loop: controllers, estimators, filters, planners |
| [`skeg-body`](../crates/skeg-body) | knows how robots with joints move, for the controllers in `skeg`. It knows no robot |
| [`skeg-ur`](../crates/skeg-ur) | turns that into what the arms of one maker expect |
| [`skeg-urdf`](../crates/skeg-urdf) | reads robots from URDF files for `skeg-body`, on a computer |
| `skeg-lab` and `skeg-lab-*` | finds, designs and checks, on a computer |
| [Surf](https://github.com/ChanceCuddeback/Surf) | moves data on a real system: sensors, timestamps, recording, shutdown. It runs the controllers of Skeg through their interfaces and has no algorithms of its own for that |

`skeg` knows nothing about the others. You can use it without any of them.

**Why the lab is in here.** It has three jobs:

1. **It designs what the chips run:** models from data, gains, tables, regions in which a controller works.
2. **It is the second implementation.** Where it computes the same thing in another way, and mostly with another
   matrix library, a mistake would have to be made twice. That is why the two are not merged.
3. **It is a general numerical toolbox:** decompositions, spectral methods, sparse regression, classification,
   system identification, reduced-order models, reinforcement learning. Most of it is useful without a robot. The
   algorithms count for what they do.

## How we decide

- **Claims are bounds or tested statistics.** If the docs say that something is off by at most so much, or fails so
  rarely, a test or a measurement with stated conditions has to show it.
- **Test against something that is known to be true:** a formula, a simulated world, or a solver by somebody else.
- **Everything runs on a host.** Whether the logic is right must never depend on having a board. Skeg has not run
  on real hardware yet, and we say so wherever it matters.
- **Pay for what you use.** What is left out costs nothing. For example, states that are vectors pay nothing for
  those that are orientations.
- **Design in `f64` for the rate at which it runs, and run in `f32`.**
- **Measure before deciding,** and write down what went wrong on the way. [`SKEG.md`](SKEG.md) and
  [`MULTIBODY.md`](MULTIBODY.md) do that.
- **Something moves into a library when a second project needs it.** Until then, it stays where it is used.

## Where it should go

Somebody without a control background describes a system or records it, designs a controller on a computer, sees
how much delay and how wrong a model it survives, and gets code for the chip, with its cost in cycles and memory
known before there is a board. Parts of that exist. The [roadmap](../ROADMAP.md) has the rest.
