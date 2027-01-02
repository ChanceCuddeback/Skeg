# skeg

Control and estimation for small chips, in Rust. `no_std`, no heap, no `unsafe`.

A skeg is the fin that keeps a surfboard on course. This one goes well with
[surf](https://github.com/ChanceCuddeback/Surf), which moves the data, but it does not need it.

```rust
use skeg::{Controller, Elapsed};
use skeg::pid::{Gains, Pid, Tracking};

let gains = Gains { proportional: 8.0_f32, integral: 0.5, derivative: 0.0 };
let mut heater = Pid::new(gains, 0.0, 100.0); // 0 to 100 %

let reading = Tracking { target: 60.0, measured: 57.5 };
assert_eq!(heater.step(&reading, Elapsed::START), Some(20.0));
```

> **Status:** early. The API will change, and it has not run on real hardware yet.
> What comes next is in the [roadmap](https://github.com/ChanceCuddeback/Skeg/blob/main/ROADMAP.md).

## What belongs in here

Math for control and estimation that fits any system. Nothing in here is about one of them.

- **No models.** You write how your system moves and what its sensors see, and Skeg does the rest.
  [`examples/cart_pole`](examples/cart_pole) shows that for a pendulum on a cart:
  `cargo run --release -p skeg --example cart_pole`.
- **No sensors.** Not their drivers, units or calibration, and no filter that only works with one kind.
- **No clock and no data flow.** That is what a middleware is for.

A model starts in the project that needs it. If a second one wants it as well, it is time for a library of models. For robots with joints, there is [`skeg-body`](../skeg-body).

## What is in it

| Module | What | Use it when |
|---|---|---|
| `pid` | PID with limits, anti-windup and a smoothed derivative | you have one measurement, one actuator and no model |
| `feedback` | state feedback (LQR) and LQG | you have a model |
| `allocate` | shares out what you want among actuators with limits | several actuators do several things at once, such as the motors of a drone |
| `kalman` | Kalman filter for several sensors at different rates, extended for nonlinear models, aware of your commands | you want to know what you cannot measure directly |
| `learn` | learns how noisy each sensor is while a Kalman filter runs | you do not know the noise, or it changes, and do not want to tune it by hand |
| `ukf` | unscented Kalman filter | the model is strongly curved, or you do not want to work out its derivatives |
| `manifold` | makes `feedback`, `kalman`, `ukf`, `optimize::Mpc` and `optimize::ilqr` work for orientations and other states that are not vectors | something turns in space, or an angle goes all the way round |
| `health` | notices sensors that drift, scatter or freeze | you run a `kalman` filter |
| `filter` | Butterworth filters | readings come at a fixed rate, and a delay is fine |
| `optimize` | model predictive control, moving horizon estimation, and a solver (PANOC) for any smooth problem with limits | something has limits that you must plan for or that you know about, and you have computing time. It works in small portions, so that it can run next to a loop with hard deadlines |
| `optimize::exact` | the same as `optimize::linear`, but exactly and many times faster. Needs more memory | a plan has up to about 100 inputs and limited outputs in total |
| `optimize::linear` | model predictive control for linear models, with nearly everything computed in advance | the model is linear, the cost is quadratic, and the plan is long or the limits have other shapes, such as the cones of friction and of a rocket engine |
| `optimize::ilqr` | plans by solving an LQR around the last plan (iterative LQR). Hands out gains with each plan, for a fast loop in between | the model is smooth |
| `optimize::tube` | leaves room for gusts at all limits, for each of the three above (tube MPC). For the two linear ones, it can also keep a backup, so that there is always a next plan | a limit must hold although something pushes, and you know how hard it can |
| `optimize::squares` | finds the best numbers for a small least-squares problem with limits, exactly | the problem is different in every step, such as for the motors of a robot with legs |
| `optimize::sampling` | plans by trying many variations (MPPI, CEM) | the cost has jumps, or you have no derivatives, and you have a lot of computing time |
| `mesh` | a table over a grid, with values in between | `skeg-lab-optimal` found a policy or a cost by dynamic programming |
| `region` | when to hand over from one controller to the next, by regions of attraction and funnels | you have several controllers that each work somewhere (LQR-trees) |
| `safety` | lets any controller do what it wants as long as that is safe, and otherwise finds the closest command that is (control barrier and Lyapunov functions) | somebody or something steers that you do not trust fully, and you know the model |
| `tune` | improves the numbers of a controller, trial by trial | you can repeat a task and measure how good it was |
| `seek` | extremum seeking | you can measure how good it is, but not why |
| `polynomial` | runs a model found with `SINDy` | `skeg-lab` found one in your data |
| `design` | sampling, LQR and steady Kalman gains | you need the numbers for the above |
| `sim` | simulated worlds, and straight-line models of them | you test all this |

## Three rules

1. **Design in `f64`, run in `f32`.** Most small chips compute `f64` in software. But gains that are
   *designed* in `f32` can be off by several percent, and in bad cases by a lot more. The filters
   carry the square root of their covariance, so that `f32` is enough for them, too.
2. **Design for the rate at which it runs.** A gain for continuous time can be unstable at 10 Hz.
   `design::sample` turns a model into one with steps.
3. **Nothing here looks at a clock.** You say how much time has passed. That way, a recording gives the
   same result every time.

If an input makes no sense, such as NaN, controllers return `None` and forget it. They never keep
sending the last command by themselves. What the actuator does then is up to you, and off is usually
right.

## Features

| Feature | What it adds |
|---|---|
| `nalgebra` (default) | everything but `pid` and a few small types |
| `serde` | save and restore what filters and controllers remember. Bytes in [another format](../../CHANGELOG.md) are refused |
| `defmt` | `defmt::Format` for the data types |
| `postcard-schema` | describes the data types to a viewer |

## How it is tested

Against formulas, against simulated worlds with a known truth, and against
[`skeg-lab`](../skeg-lab), which computes the same things with another matrix library in another way.

This is not a certified safety system.
