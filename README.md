# Skeg: control and estimation in Rust

Skeg is a library for the part of a robot or machine that decides what to do next: how fast it moves, what its
sensors really say, and what the motors should do about it. It runs on small chips without `std`, without a heap
and without `unsafe`. A companion for the computer designs what the chip runs, and checks it.

```rust
use skeg::{Controller, Elapsed};
use skeg::pid::{Gains, Pid, Tracking};

let gains = Gains { proportional: 8.0_f32, integral: 0.5, derivative: 0.0 };
let mut heater = Pid::new(gains, 0.0, 100.0); // 0 to 100 %

let reading = Tracking { target: 60.0, measured: 57.5 };
assert_eq!(heater.step(&reading, Elapsed::START), Some(20.0));
```

It is for people who write firmware for something that moves, and want more than a PID controller without taking on
a robotics framework: LQR, Kalman filters, model predictive control and whole-body control. Most of them share one
small interface, `Controller`.

> **Status:** early. The API will change, and nothing in here has run on real hardware yet. See [Status](#status).

| Read this | For |
|---|---|
| [`crates/skeg`](crates/skeg/README.md) | everything that runs on a chip, and when to use what |
| [`docs/VISION.md`](docs/VISION.md) | what Skeg is for, what you can rely on, and what it will not be |
| [`ROADMAP.md`](ROADMAP.md) | what comes next, and how we will know that it works |
| [`docs/SKEG.md`](docs/SKEG.md) | the decisions so far, with measurements |
| [`docs/MULTIBODY.md`](docs/MULTIBODY.md) | robots with many joints: what is done and what is planned |
| [`docs/real/`](docs/real) | our simulations and estimators against measurements of a real G1, Cassie and ANYmal D |
| [`docs/TRAIN.md`](docs/TRAIN.md) | teaching robots with reinforcement learning on a graphics card |
| [`docs/FOOTHOLDS.md`](docs/FOOTHOLDS.md) | where to step on stairs, gaps and stones: six planners compared |

## Why Skeg

- **Nothing looks at a clock.** You say how much time has passed. So the same recording gives the same result every
  time, and a problem in the field can be repeated at a desk.
- **Estimates say how sure they are.** The Kalman filter carries the square root of its covariance, so that `f32`
  is enough. It counts errors of timestamps, and says for each reading how surprising it was. `health` turns that
  into a warning when a sensor drifts, scatters or freezes.
- **Planners can run next to hard deadlines.** They work in small portions (`Anytime`) and hand over a rule for the
  coming moments (`Policy`), which a fast loop can ask at any time.
- **Made for small chips.** Sizes are known to the compiler, and `unsafe` is forbidden in the whole workspace.
  Design in `f64`, run in `f32`.
- **Checked against something else.** Against formulas, simulated worlds with a known truth, other software such as
  IPOPT, Clarabel and Drake, and a second implementation in `skeg-lab`, much of it on another matrix library.

## What is in here

| Crate | What | Runs on |
|---|---|---|
| [`skeg`](crates/skeg) | controllers, estimators, filters and planners | chips: no `std`, no heap, fixed sizes, on `nalgebra` |
| [`skeg-body`](crates/skeg-body) | how robots with joints move, on a fixed or a free base. Whole-body control, steps, and an estimate of where the robot is | as `skeg` |
| [`skeg-ur`](crates/skeg-ur) | what is special about the arms of Universal Robots: the numbers of a UR5e, and a wrapper for its torques | as `skeg` |
| [`skeg-urdf`](crates/skeg-urdf) | reads a robot from a URDF file for `skeg-body`, and writes it as Rust code for a chip | a computer |
| [`skeg-lab`](crates/skeg-lab) and `skeg-lab-*` | designs and checks what `skeg` runs, and a general numerical toolbox | a computer: any size, `f64`, mostly on `faer` |

**What belongs where.** If it reacts to a measurement in real time, it belongs into `skeg`. If it needs a data set,
it belongs into `skeg-lab`. If it is about one kind of sensor or machine, it belongs into neither: `skeg` has the
math, and models of real things are up to who uses it. (`skeg-ur` is an exception, because many people have such an
arm, and it shows how to write a wrapper for another one.) How data gets from a sensor to a controller is up to a
middleware, such as [Surf](https://github.com/ChanceCuddeback/Surf).

## Status

Version 0.1.1. For every change, [CI](.github/workflows/ci.yml) shows that

- all tests of the workspace pass on a computer, and those of `skeg` also with all of its features and without
  `nalgebra`,
- `skeg`, `skeg-body` and `skeg-ur` build without `std` for four kinds of chips: Cortex-M0, Cortex-M4F, Cortex-M33
  and RISC-V (`riscv32imac`),
- formatting, lints and docs have no warnings.

What it does not show:

- **That it works on a real chip or a real robot.** It has not run on any. [`tools/on-chip`](tools/on-chip) counts
  clock cycles on an emulated Cortex-M4F. That includes neither waiting for flash memory nor interrupts, so measure
  on your own chip. CI does not run it.
- **That the reference data are up to date.** Tests that need Python or downloaded data are run by hand, see
  [below](#how-it-is-checked-against-other-implementations).

This is not a certified safety system.

## Using it from another project

On a chip, or anywhere else. Pin a `rev`, because the API still changes:

```toml
[dependencies]
skeg = { git = "https://github.com/ChanceCuddeback/Skeg" }
```

`skeg::nalgebra` re-exports the exact version of `nalgebra` that it uses. For the toolbox:

```toml
[dependencies]
skeg-lab = { path = "../Skeg/crates/skeg-lab" }
# or pick modules:
skeg-lab = { path = "../Skeg/crates/skeg-lab", default-features = false, features = ["control", "dynamics"] }
# or depend on one crate directly:
skeg-lab-decomp = { path = "../Skeg/crates/skeg-lab-decomp" }
```

```rust
use skeg_lab::prelude::*;

let x = Mat::from_fn(100, 50, |i, j| ((i * j) as f64).sin());
let svd = Svd::new(x.as_ref())?;
let x10 = svd.reconstruct(10);
```

`skeg_lab::chip` hands matrices and models over to `skeg`, with fixed sizes and usually in `f32`.

## Setup

Rust comes from `rust-toolchain.toml`. The rest is only for notebooks, data sets and reference tests:

```sh
git clone https://github.com/ChanceCuddeback/Skeg && cd Skeg
git submodule update --init --checkout         # data sets and reference notebooks (optional)
pixi install                                   # Python environment (optional)
```

The submodule needs `--checkout`, because it is switched off by default. Otherwise, Cargo would download it for
everyone who depends on a crate in here.

## Running

```sh
cargo test --workspace
cargo run --release -p skeg --example cart_pole            # a pendulum on a cart, balanced by skeg
cargo run -p trajopt-playground --release                  # interactive: watch a solver turn a guess into a swing-up
cargo run --release -p ua-mpc --bin ilqr_realtime          # ~40 s: a pole planned anew every 25 ms -> output/ua-mpc/*.png
cargo run --release -p ua-legs --bin humanoid              # a recorded walk of a humanoid, as a figure
cargo run --release -p ua-legs --bin jump                  # two robots jump as they planned, as a figure
cargo run -p ch08-control --bin lqg_robustness             # how much an LQG can lose against an LQR
cargo run -p ch08-cartpole-app --release                   # interactive: tune LQR and LQG on a cart-pendulum
cargo run -p mpc-playground --release                      # interactive: watch an MPC plan, act and plan again
cargo run --release -p ch07-dynamics --bin sindy_lorenz    # finds the equations of the Lorenz system in data
cargo run -p sindyc-playground --release                   # interactive: SINDYc and SINDy-PI find the equation of a pushed ball, and an MPC uses it
```

Examples write their figures to `output/`. Some read data sets from the submodule (`skeg_lab_examples::data_path`).
Without it, the image examples of `ch01-svd` use a synthetic image instead.

## Layout

```
crates/                 the libraries, see below
examples/               one package per topic, see below. `common` has paths and timing helpers
docs/                   vision, decisions, and the plan for robots with many joints
tools/on-chip/          counts the clock cycles of the real-time controllers on a Cortex-M4F, in an emulator
py/                     Python scripts that compute reference answers for tests
reference/              git submodule with reference notebooks and data sets
pixi.toml               Python environment for the notebooks and reference scripts
data/                   data sets of your own (not committed)
output/                 generated figures and reference arrays (not committed)
```

### The toolbox

| Crate | What it does |
|---|---|
| `skeg-lab` | umbrella crate: re-exports the others behind Cargo features. `skeg-lab-rl` and `skeg-lab-optimal` are not in it, so add them on their own |
| `skeg-lab-core` | `Mat` type (`faer`), errors, grids, image and `.mat` files; expm, solve, inv, pinv, rank, cond, MATLAB's backslash (basic solution from column-pivoted QR); cubic splines, mean and median, Gaussian blur and anti-aliased resize |
| `skeg-lab-decomp` | SVD and truncation, optimal hard threshold, randomized SVD, PCA; an SVD through unblocked Householder QR for very long matrices, which keeps singular values that `faer`'s SVD loses below ~1e-12 σ₁ |
| `skeg-lab-spectral` | Fourier series, 1-D and 2-D FFT, PSD filtering, spectral derivatives, solvers for heat, advection, Burgers and Schrödinger equations, spectrogram, Haar wavelets, DCT-II/III |
| `skeg-lab-sparse` | basis pursuit (interior point) and denoising (LASSO homotopy) with certified exact solutions, CoSaMP and OMP, LASSO with k-fold CV and debiasing, elastic net, square-root LASSO, L1 (robust) regression, robust PCA, sparse representation classification, QR-pivoted sensor placement |
| `skeg-lab-regression` | Nelder–Mead (SciPy's `fmin` step for step), Brent, steepest and alternating descent, L-BFGS; polynomial libraries, line fits in three norms; ridge, Huber; k-fold splits; KL divergence, AIC/BIC, AR(p) fits |
| `skeg-lab-classify` | k-means (Lloyd, k-means++), hierarchical clustering (7 linkages, dendrogram coordinates, flat clusters), Gaussian mixtures by EM, LDA and QDA, linear and kernel SVM (libsvm's SMO), CART trees, random forests, stratified k-fold |
| `skeg-lab-dynamics` | RK4 integration, numerical linearization; Lorenz, pendulum, cart-pendulum, logistic map and a slow-manifold system |
| `skeg-lab-control` | state-space models and transfer functions, controllability, observability, continuous LQR and Kalman design, pole placement, Lyapunov equations and Gramians, zero-order hold, simulation, Bode, margins, H∞ norm, balanced truncation, balanced POD, Butterworth filters |
| `skeg-lab-sysid` | exact DMD, SINDy, SINDYc and SINDy-PI (sequentially thresholded least squares, with inputs, and for equations that are fractions; models that can be simulated), EDMD, HAVOK, Hankel matrices, ERA, OKID |
| `skeg-lab-nn` | small neural networks on `faer` alone: dense, 2-D convolution and max-pooling layers, backpropagation with a finite-difference check, SGD and Adam with Keras' update rules, early stopping |
| `skeg-lab-mlc` | binary-coded genetic algorithm, extremum-seeking control |
| `skeg-lab-rom` | POD of real or complex snapshots, also quadrature-weighted; POD-Galerkin models of `u_t = L u + γ\|u\|²u`; Gauss–Hermite functions; alignment of data that moves along |
| `skeg-lab-interp` | gappy POD, greedy sensor placement by condition number or a cheaper proxy, maximal-variance candidates, DEIM and Q-DEIM for real or complex bases |
| `skeg-lab-rl` | reinforcement learning: MDPs and dynamic programming, bandits, Monte Carlo, TD and n-step methods, Dyna, MCTS, linear function approximation, off-policy gradient and emphatic TD, eligibility traces, actor-critic, models of conditioning, HJB on a grid |
| `skeg-lab-optimal` | plans, proofs and simulations for nonlinear systems, on `nalgebra` like `skeg`: dynamic programming, LQR (also in discrete time) and tracking, regions of attraction by sums of squares, trajectory optimization, LQR-trees, robust and stochastic control, identification, walking |
| `skeg-lab-plot` | figures on `plotters`: grids of line plots, 3-D plots, box plots, matrix images, animated GIFs |

All of them depend on `skeg-lab-core`, and some on each other: `sparse` on `decomp`; `mlc` on `control`; `spectral`
and `rl` on `dynamics`; `sysid` on `decomp`, `control` and `dynamics`; `rom` on `dynamics` and `spectral`;
`optimal` on `skeg`, `control` and `nn`.

**Limits of `skeg-lab-optimal`.** Its solvers run on one core, and have no second-order cones (`skeg::optimize`
does) and no warm start. The semidefinite solver stores full matrices, so some 2500 constraints are its limit. The
largest region of attraction in the tests has four states.

### The examples

`cargo run --release -p <package> --bin <name>`. The names of the binaries are the files in `src/bin/` of each
package. (The package names have a historical prefix. The [roadmap](ROADMAP.md) has a step for better ones.)

| Topic | Packages |
|---|---|
| LQR, LQG, PID, frequency response | `ch08-control`, `ua-lqr`, and two interactive apps without a `--bin`: `ch08-cartpole-app` and `ch08-pole-zero-app` |
| Model predictive control | `ua-mpc`, and an interactive app with short lessons, without a `--bin`: `mpc-playground` |
| Swing-up and trajectory optimization | `ua-swing-up`, `ua-trajopt` |
| Trajectory optimization, as an interactive app with short lessons, without a `--bin` | `trajopt-playground` |
| Regions of attraction, planning with feedback | `ua-lyapunov`, `ua-feedback-planning` |
| Robust, adaptive and learned control | `ua-robust`, `ua-policy-search`, `ch10-data-driven-control` |
| Arms (a UR5e) | `ua-arm` |
| Legs: a made-up robot, a Go2, and a humanoid | `ua-legs` |
| Dynamic programming | `ua-dp`, `sb03-mdp`, `sb04-dp` |
| Reinforcement learning | `ch11-rl`, `sb01-tic-tac-toe`, `sb02-bandits`, `sb05-monte-carlo`, `sb06-td`, `sb07-n-step`, `sb08-planning`, `sb09-prediction`, `sb10-control`, `sb11-off-policy`, `sb12-traces`, `sb13-policy-gradient`, `sb14-conditioning` |
| Finding models in data | `ch07-dynamics`, `ch09-balanced` (also makes models smaller), and an interactive app without a `--bin`: `sindyc-playground` |
| Reduced-order models, interpolation | `ch11-rom`, `ch12-interp` |
| SVD, Fourier, wavelets, compressed sensing | `ch01-svd`, `ch02-fourier`, `ch03-sparsity` |
| Regression, classification, neural networks | `ch04-regression`, `ch05-classify`, `ch06-nn` |

## How it is checked against other implementations

**With stored answers.** `skeg`, `skeg-body`, `skeg-ur`, `skeg-urdf` and `skeg-lab-optimal` are compared with Drake, MuJoCo,
IPOPT, Clarabel, OSQP and SciPy. The answers are small text files in `tests/reference`, so these tests need no
Python and run in CI. The scripts that wrote them are in `py/` and `py/underactuated`. For example, to compute some
of them again and compare:

```sh
pip install drake==1.60.0 underactuated==2026.9.8 scipy
python py/underactuated/lqr_reference.py --check
```

`py/mujoco_reference.py` and `py/mujoco_legs.py` need `pip install mujoco clarabel scipy`. The second one starts
the controller, so first `cargo build --release -p ua-legs`. `py/mujoco_carry.py` is the same with a box to carry, `py/mujoco_fingers.py` with things to pick up, `py/mujoco_course.py` with rough ground to carry them over, and `py/mujoco_ahead.py` compares the usual walk with the controller that looks ahead, which also jogs, jumps and explores a course of boxes (`--leaps`), with a G1 or with the hydraulic Atlas of 2015 (`--robot atlas`). `py/g1_links.py` reads the description of the humanoid
from a clone of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

**With arrays from Python.** The rest of the toolbox is compared with NumPy, SciPy, scikit-learn, python-control,
cvxpy, statsmodels, Keras and others:

```sh
pixi run test-ref        # exports .npy files with py/*.py, then runs the ignored Rust tests
```

These tests need the submodule or the exported arrays. They are `#[ignore]`d, so plain `cargo test` works with
neither. The Keras arrays need the `ml` environment (`pixi run -e ml ...`), and their test is skipped without them.

How well the results agree, given the same data and starting points:

- Deterministic algorithms mostly agree to rounding, between 1e-16 and 1e-13.
- Where two different optimizers or integrators meet, their tolerances are the limit: about 1e-10 to 1e-3.
- Whatever is random, such as a forest or the training of a network, is only compared statistically.

## Conventions

- `Mat` is `faer::Mat<f64>` (column-major). `skeg_lab::faer` re-exports the exact `faer` version.
- Snapshot and data matrices store **states as columns** (DMD, SINDy, POD), except `Pca` and `skeg-lab-classify`,
  which take **observations as rows**, like scikit-learn.
- Images load as grayscale matrices in `[0, 1]`, with pixel `(row, col)` at entry `(row, col)`.
- Most crates of the toolbox return `skeg_lab_core::Result`. Examples use `anyhow`.
- `grid::arange` uses NumPy's fill rule, so grids match NumPy bit for bit.
- Numerics that several crates need (interpolation, statistics, matrix helpers) go in `skeg-lab-core`.
  `examples/common` is only for running the examples (paths, dataset loaders, timing).
- Dependencies are pinned to a minor version in the root `Cargo.toml`, because most of them are pre-1.0 and break
  on minor bumps.

## Adding an algorithm

1. Put it into the matching `crates/skeg-lab-*` crate, with unit tests. If it reacts in real time, it belongs into
   `skeg` instead.
2. Create `examples/<topic>/` (copy `examples/ch01-svd/Cargo.toml`), with one binary per question in `src/bin/`.
3. Write figures to `skeg_lab_examples::output_path("<topic>", "name.png")`.
4. Optional: compare with another implementation. Add `py/<topic>_reference.py`, which exports `.npy` arrays, add
   it to the `export-ref` task in `pixi.toml`, and compare in an `#[ignore]`d test. If the answers are small, store
   them as text in `tests/reference`, and the test can run in CI.

## Workflow

Branches (`main` / `dev` / `feature/*`), CI and the lint policy are described in
[CONTRIBUTING.md](CONTRIBUTING.md). Run `pixi run ci` before pushing.

## License and origins

MIT or Apache-2.0, as you like. The repository began as a reproduction of a book by Brunton & Kutz, see
[`docs/ORIGINS.md`](docs/ORIGINS.md).

The robots in [`crates/skeg-urdf/tests/robots`](crates/skeg-urdf/tests/robots) belong to those who described them. Each file has its own license at the top. They are only for tests.
