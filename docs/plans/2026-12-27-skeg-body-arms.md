# skeg-body, part 1: arms — implementation plan

**Done.** What came of it is in [`docs/MULTIBODY.md`](../MULTIBODY.md).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a crate that takes a list of links and joints and says how any robot arm moves, small and fast enough for a chip, and a thin wrapper around it for a UR5e, the robot that proves it.

**Architecture:** `Tree<S, N>` holds an array of `Link<S>`, parents first. All algorithms are loops over that array, with vectors of 3 numbers in the axes of each link: Newton-Euler for torques, composite bodies for the mass matrix, and a Cholesky factorization for accelerations. What solvers need slopes of is generic over `skeg::optimize::Number`. `skeg-body` knows no robot. What is special about one maker's robots is in a crate of its own, here `skeg-ur`.

**Tech stack:** Rust 2024, `no_std`, no heap, `nalgebra` 0.35 through `skeg::nalgebra`. Drake 1.60 for the reference, Unicorn for the timing.

**Spec:** [`docs/MULTIBODY.md`](../MULTIBODY.md), part 1.

## Global constraints

- `no_std`, no heap, no `unsafe`. `rust-version = "1.89"`, as in `skeg`. Builds for `thumbv6m-none-eabi`, `thumbv7em-none-eabihf`, `thumbv8m.main-none-eabihf` and `riscv32imac-unknown-none-elf`.
- Dependencies: `skeg`, `num-traits`, `thiserror`, and `skeg-body` for `skeg-ur`. Nothing else outside of tests.
- `skeg` must not learn anything about `skeg-body`, and `skeg-body` nothing about `skeg-ur`. No name, number or option in `skeg-body` may be there only because of one robot.
- Lints as in the workspace, with `#[expect(…, reason = "…")]` only. Docs in short, plain sentences that say why, and the textbook name in parentheses.
- SI units and rad. The axes of the base have z up. Gravity is 9.81 m/s² unless somebody says otherwise.
- Each task ends with a commit and a push to `feature/skeg-body`. Pull requests go to `dev`.

## The interface

This is all that `skeg-body` and a robot have to agree on:

| | What | Rule |
|---|---|---|
| in | `Joints { positions, speeds }` | in rad and rad/s, or m and m/s for sliders, counted as in the links |
| out | one torque per joint, or a force for sliders | **everything that the joint has to do,** also against gravity |

A robot that expects something else gets a wrapper. It turns the full torques into what that robot wants to hear, and its own way of counting into ours. The
controllers, the safety filter and the simulation never notice. So the same `Follow` drives a simulated arm, a UR through `skeg-ur`, and the next robot through the next
wrapper. There is no trait for wrappers yet: one robot does not show what two have in common.

## The robot: UR5e

From Universal Robots' own description, [`Universal_Robots_ROS2_Description`](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description), `config/ur5e/` (BSD-3-Clause, so its notice goes into the file). Each joint is a hinge about its own z axis.

| Link | `place` / m | `turn`: roll, pitch, yaw | `mass` / kg | `center` / m | tensor is turned by roll |
|---|---|---|---|---|---|
| 0 shoulder | 0, 0, 0.1625 | 0, 0, 0 | 3.761 | 0, −0.00193, −0.02561 | π/2 |
| 1 upper arm | 0, 0, 0 | π/2, 0, 0 | 8.058 | −0.2125, 0, 0.11336 | 0 |
| 2 forearm | −0.425, 0, 0 | 0, 0, 0 | 2.846 | −0.2422, 0, 0.0265 | 0 |
| 3 wrist 1 | −0.3922, 0, 0.1333 | 0, 0, 0 | 1.37 | 0, −0.01634, −0.0018 | π/2 |
| 4 wrist 2 | 0, −0.0997, 0 | π/2, 0, 0 | 1.3 | 0, 0.01634, −0.0018 | −π/2 |
| 5 wrist 3 | 0, 0.0996, 0 | π/2, π, π | 0.365 | 0, 0, −0.001159 | 0 |

| Link | xx | xy | xz | yy | yz | zz (kg m²) |
|---|---|---|---|---|---|---|
| 0 | 0.00700210 | 0.00000073 | −0.00001053 | 0.00648091 | 0.00049994 | 0.00657286 |
| 1 | 0.01505885 | −0.00005400 | 0.00000563 | 0.33388086 | −0.00000181 | 0.33247207 |
| 2 | 0.00399632 | −0.00001365 | 0.00137272 | 0.07879254 | −0.00000660 | 0.07848510 |
| 3 | 0.00165491 | −0.00000282 | −0.00000438 | 0.00135962 | 0.00010157 | 0.00126279 |
| 4 | 0.00135617 | −0.00000274 | 0.00000444 | 0.00127827 | −0.00005048 | 0.00096614 |
| 5 | 0.00018694 | 0.00000006 | −0.00000017 | 0.00018908 | −0.00000092 | 0.00025756 |

`inertia = R · tensor · Rᵀ`, where `R` turns by the roll in the last column of the first table. Torque limits: 150 N m for joints 0 to 2, and 28 N m for 3 to 5. Speeds: at most π rad/s.

The prototype has these numbers and agrees with Drake for 100 random states: 1e-8 N m of up to 90 (the rest is that the maker writes π/2 with 9 digits), and 1e-9 kg m² for the mass matrix. So a difference in a test is a mistake in the code, not in the table.

**Three facts about a real UR:**

- Its torque interface ([`direct_torque`](https://www.universal-robots.com/manuals/EN/HTML/SW10_15/Content/prod-scriptmanual/all_scripts/direct_torque.htm), 500 times per second) always adds what holds the arm against gravity, and most of the friction. Who sends that as well sends it twice.
- Neither source gives the inertia of the rotors, which counts by the square of the gear ratio. The last wrist has only 0.00026 kg m² without its rotor. So `Link` has a field for it, which every geared robot needs, and which is 0 for our
  UR5e. The docs say so.
- In its own description, the axes that the UR's controller calls "Base" are turned by half a turn about z compared to those of the first joint.

The first and the last are what `skeg-ur` is for.

## Files

| File | What for |
|---|---|
| `crates/skeg-body/Cargo.toml`, `README.md`, `src/lib.rs` | the crate, the interface above, and an example |
| `…/src/link.rs` | `Link`, `Joint`, `BadTree`, and what makes a link impossible |
| `…/src/tree.rs` | `Tree`, `Joints`, and turning vectors from link to link |
| `…/src/dynamics.rs` | torques, gravity, mass matrix, accelerations |
| `…/src/places.rs` | points, Jacobians, center of mass, energy |
| `…/src/follow.rs` | `Follow`, a controller that knows the model |
| `…/src/small.rs` | cross products and the Cholesky solver for any `Number` |
| `…/tests/trees.rs`, `tests/reference/trees.txt` | random trees against Drake |
| `crates/skeg-ur/src/lib.rs`, `src/ur5e.rs` | the wrapper `Ur`, and the numbers of the UR5e |
| `crates/skeg-ur/tests/ur5e.rs`, `tests/reference/ur5e.txt` | the UR5e against Drake, and whole runs |
| `py/body_reference.py` | writes both references with Drake |
| `tools/on-chip/src/main.rs`, `chip.ld` | the scenes `ur5e_*` |
| `examples/ua-arm/` | the two examples with figures |
| `Cargo.toml`, `.github/workflows/ci.yml` | the workspace dependencies, and the builds for chips |

## Review focus

What the spec does not spell out and a user will meet, each with a test in the task that owns it:

1. **A robot that already adds gravity.** Follow a path on it, and the arm must not jump up. (Task 6)
2. **A gripper or a load on the last link.** One call, and everything counts it. (Task 1, checked in task 2)
3. **An arm on a wall or a ceiling.** Gravity then points elsewhere. (Task 2)
4. **A last link that is only a point on its own axis, as in rough data sheets.** Its joint can move without moving any mass. No panic: numbers that are not finite, which every solver in `skeg` treats as "no answer". (Task 3)
5. **NaN from an encoder.** Neither `Follow` nor `Ur` sends it on. (Tasks 5 and 6)

---

### Task 1: links, and what cannot be one

**Files:** create `Cargo.toml`, `src/lib.rs`, `src/link.rs`, `src/tree.rs`; modify the root `Cargo.toml` (`skeg-body = { path = "crates/skeg-body" }`) and `ci.yml` (one more `cargo build --release -p skeg-body --target …` in the job `embedded`).

**Produces:**

```rust
pub enum Joint { Hinge, Slider }            // about or along its own z axis
pub struct Link<S> {
    pub parent: Option<usize>,              // `None`: the base
    pub joint: Joint,
    pub place: Vector3<S>,                  // of the joint, in the axes of the parent
    pub turn: Rotation3<S>,                 // the axes of the joint in those of the parent, at 0
    pub mass: S,
    pub center: Vector3<S>,                 // of the mass, from the joint
    pub inertia: Matrix3<S>,                // about the center of mass
    pub rotor: S,                           // of the motor, times the square of the gear ratio
}
impl<S: Real> Link<S> {
    pub fn with_load(self, mass: S, center: &Vector3<S>, inertia: &Matrix3<S>) -> Self;
    pub fn cast<T: Real>(&self) -> Link<T>;
}
pub enum BadTree { NoParent(usize), NotFinite(usize), Negative(usize), Inertia(usize) }  // thiserror
pub struct Tree<S, const N: usize> { /* private */ }
impl<S: Real, const N: usize> Tree<S, N> {
    pub fn new(links: [Link<S>; N]) -> Result<Self, BadTree>;
    pub fn with_gravity(self, gravity: Vector3<S>) -> Self;   // (0, 0, -9.81) at first
    pub fn links(&self) -> &[Link<S>; N];
    pub fn cast<T: Real>(&self) -> Tree<T, N>;
}
/// Where the joints are and how fast they move.
pub struct Joints<S, const N: usize> { pub positions: SVector<S, N>, pub speeds: SVector<S, N> }
```

- [ ] **Write the failing tests** in `src/link.rs` and `src/tree.rs`:
  - `a_parent_has_to_come_first`: parent 1 for link 1, and parent 2 of 2 links, are `NoParent(1)`.
  - `what_no_body_has_is_refused`: mass −1 and rotor −1 are `Negative(0)`; NaN in any field is `NotFinite(0)`; an inertia that is not symmetric, `diag(-1, 1, 1)` and `diag(1, 1, 3)` are `Inertia(0)`; `diag(0, 0, 0)` and `diag(1, 1, 2)` are fine.
  - `a_load_is_like_one_heavier_body`: two balls of 1 kg at ±0.1 m along x give a mass of 2 kg, the center at 0, and an inertia of `(0, 0.02, 0.02)` on top of their own.
- [ ] **Run** `cargo test -p skeg-body`. Expected: it does not compile, `Link` is missing.
- [ ] **Implement.** An inertia is one of a body if its eigenvalues `a ≤ b ≤ c` have `a ≥ 0` and `a + b ≥ c`, both up to 1e-6 of `c`, so that `f32` and rounded data sheets pass. `with_load` uses the parallel axis theorem.
- [ ] **Run** `cargo test -p skeg-body` and `cargo build --release -p skeg-body --target thumbv7em-none-eabihf`. Expected: both pass.
- [ ] **Commit** "Add skeg-body: links, and trees of them".

### Task 2: torques, against Drake

**Files:** create `py/body_reference.py`, `src/small.rs`, `src/dynamics.rs`, `tests/trees.rs`, and the crate `skeg-ur` with `src/lib.rs`, `src/ur5e.rs` and `tests/ur5e.rs`. So far, that has only the numbers.

**Consumes:** `Tree`, `Link`. **Produces:**

```rust
/// What the joints have to do for these accelerations. (Inverse dynamics, recursive Newton-Euler.)
pub fn torques<T: Number<S>>(&self, q: &SVector<T, N>, v: &SVector<T, N>, a: &SVector<T, N>) -> SVector<T, N>;
/// What holds it still against gravity. A part of `torques`.
pub fn holding<T: Number<S>>(&self, q: &SVector<T, N>) -> SVector<T, N>;
// skeg-ur, src/ur5e.rs
pub fn links() -> [Link<f64>; 6];
/// The most that each joint can do, in N m.
pub const TORQUES: [f64; 6] = [150.0, 150.0, 150.0, 28.0, 28.0, 28.0];
```

- [ ] **Write the reference.** `py/body_reference.py` uses `Answers(…, crate=…)` from `py/underactuated/common.py`, builds each robot in Drake from the same numbers, and saves for each: the links, `q`, `v`, `a`, torques, mass matrix, place and Jacobian of the point `(0.1, −0.05, 0.2)` on the last link, center of mass, kinetic and potential energy.
  - `trees.txt`: 100 random trees, 25 each with 1, 2, 5 and 12 joints. Hinges and sliders, random parents, rotors in half of them (Drake: `set_default_rotor_inertia` with a gear ratio of 1).
  - `ur5e.txt`: 100 random states with `|q| ≤ 2π`, `|v| ≤ π` and `|a| ≤ 10`. Every fourth has a load of 5 kg at `(0, 0.02, 0.05)` on the last link, and every fifth hangs from the ceiling (gravity `(0, 0, 9.81)`).
- [ ] **Write the failing tests:**
  - `random_trees_need_the_same_torques_as_in_drake`: off by less than 1e-9 of the largest torque.
  - `a_ur5e_needs_the_same_torques_as_in_drake`: less than 1e-9 N m in `f64` and 1e-4 N m in `f32`.
  - `an_arm_that_is_stretched_out_is_heavy`: `holding` at `q = 0` is `[0, −59.756, −18.439, 0, 0, 0]` to 1e-3.
  - `gravity_is_the_only_thing_that_holding_counts`: `torques(q, v, a)` with gravity 0, plus `holding(q)`, is `torques(q, v, a)` to 1e-12.
- [ ] **Run** `cargo test -p skeg-body -p skeg-ur`. Expected: FAIL, `torques` is missing.
- [ ] **Implement** `torques` as in the prototype: outwards, turn the turning rate `w`, its change and the acceleration of the joint into the axes of the link, and add the joint's own part; inwards, add up forces and moments. A hinge adds `v z` to `w`, and `w × v z + a z` to its change. A slider adds `2 w × v z + a z` to the acceleration instead, and its place moves by `q z`. The base accelerates by minus gravity. The rotor adds `rotor · a`.
- [ ] **Run** the tests and `/home/claude/drake/bin/python py/body_reference.py --check` (any Python with `drake==1.60.0`). Expected: PASS, and "answers are the same" twice.
- [ ] **Commit** "Work out the torques of a robot, checked with Drake".

### Task 3: mass matrix and accelerations

**Files:** modify `src/dynamics.rs`, `src/small.rs`, the tests; `skeg-lab-optimal` becomes a dev-dependency.

**Produces:**

```rust
/// (Composite rigid bodies.) Symmetric.
pub fn mass<T: Number<S>>(&self, q: &SVector<T, N>) -> SMatrix<T, N, N>;
/// (Forward dynamics.) Not finite if a joint can move without moving any mass.
pub fn accelerations<T: Number<S>>(&self, q: &SVector<T, N>, v: &SVector<T, N>, torques: &SVector<T, N>) -> SVector<T, N>;
// src/small.rs: solves `matrix x = right` for a symmetric positive matrix, by Cholesky.
pub(crate) fn solve<S: Real, T: Number<S>, const N: usize>(matrix: &SMatrix<T, N, N>, right: &SVector<T, N>) -> SVector<T, N>;
```

- [ ] **Write the failing tests:**
  - `random_trees_weigh_the_same_as_in_drake` (1e-9) and the same for the UR5e, also with loads.
  - `accelerations_undo_torques`: 1e-9 in `f64` for all trees. For the UR5e in `f32`, less than 1e-3 rad/s² of 10 (the prototype had 1e-4).
  - `a_robot_from_links_is_the_one_written_by_hand`: `Acrobot` and `CartPole` of `skeg-lab-optimal`, built as trees, have the same accelerations in 100 random states, to 1e-9.
  - `slopes_are_those_of_small_steps`: the slopes of `accelerations` along `q`, `v` and the torques by `Slope`, against central differences, to 1e-5 of the largest.
  - `a_link_without_mass_gives_no_numbers_and_no_panic`: a single link with mass 0, inertia 0 and rotor 0 gives an acceleration that is not finite.
- [ ] **Run.** Expected: FAIL. **Implement**, with the composite mass, first moment and inertia about each joint. **Run.** Expected: PASS.
- [ ] **Commit** "Work out how heavy a robot is, and how it accelerates".

### Task 4: where things are

**Files:** create `src/places.rs`; modify the tests.

**Produces:**

```rust
/// A point of a link in the axes of the base. `at` is from the joint of that link.
pub fn point<T: Number<S>>(&self, q: &SVector<T, N>, link: usize, at: &Vector3<S>) -> Vector3<T>;
/// The same, and how fast it moves.
pub fn moving_point<T: Number<S>>(&self, q: &SVector<T, N>, v: &SVector<T, N>, link: usize, at: &Vector3<S>) -> (Vector3<T>, Vector3<T>);
/// How a link is turned.
pub fn turn(&self, q: &SVector<S, N>, link: usize) -> Rotation3<S>;
/// Times the speeds of the joints: how fast the point moves (rows 0 to 2) and the link turns (3 to 5), in the axes of the base.
pub fn jacobian(&self, q: &SVector<S, N>, link: usize, at: &Vector3<S>) -> SMatrix<S, 6, N>;
pub fn center_of_mass<T: Number<S>>(&self, q: &SVector<T, N>) -> Vector3<T>;
/// Kinetic and potential, which is 0 if the center of mass is at the base.
pub fn energy(&self, q: &SVector<S, N>, v: &SVector<S, N>) -> [S; 2];
```

- [ ] **Write the failing tests:**
  - All of it against Drake for the random trees and the UR5e, to 1e-9.
  - `the_tool_of_a_ur5e_is_where_the_maker_says`: joint 5 at `q = 0` is at `(−0.8172, −0.2329, 0.0628)`, and with joints 1 and 3 at −π/2, at `(0, −0.2329, 1.0794)`, to 1e-9.
  - `a_jacobian_turns_forces_into_torques`: for a random force `f`, the slopes of `f · point(q)` along `q` are `jacobianᵀ` times `(f, 0)`, to 1e-9.
  - `an_arm_that_swings_freely_keeps_its_energy`: the UR5e from `q = 0`, without torques, for 5 s with `rk4` at 0.5 ms: the sum changes by less than 1e-5 J. (The prototype had 3e-6, although the last joint got to 99 rad/s.) This one is in `skeg-ur`.
- [ ] **Run, implement, run** as before. `link ≥ N` panics, and the docs say so.
- [ ] **Commit** "Say where the points of a robot are, and how they move".

### Task 5: follow a path, with any robot

**Files:** create `src/follow.rs`; tests in it.

**Produces:**

```rust
pub struct Wanted<S, const N: usize> { pub positions: SVector<S, N>, pub speeds: SVector<S, N>, pub accelerations: SVector<S, N> }
/// (Computed torque control.) `torques(q, v, wanted acceleration + stiffness · error + damping · error of the speed)`.
pub struct Follow<S, const N: usize> { /* private */ }
impl<S: Real, const N: usize> Follow<S, N> {
    /// `stiffness` in 1/s². The damping is `2 √stiffness`, so nothing swings.
    pub fn new(tree: Tree<S, N>, stiffness: SVector<S, N>) -> Self;
}
impl<S: Real, const N: usize> Controller for Follow<S, N> { type Input = (Joints<S, N>, Wanted<S, N>); type Output = SVector<S, N>; type State = (); /* … */ }
```

- [ ] **Write the failing tests:**
  - `the_error_goes_away_as_promised`: for 100 random states of a random tree with 5 joints, `accelerations` of its torques are the wanted ones plus `k e + 2 √k ė`, to 1e-9.
  - `nonsense_has_no_answer`: NaN in a position, a speed or a wish gives `None`.
- [ ] **Run, implement, run. Commit** "Follow a path with the model of a robot".

### Task 6: the wrapper for a UR

**Files:** modify `crates/skeg-ur/src/lib.rs`, `tests/ur5e.rs`.

**Consumes:** `Tree::holding`, `Joints`, `Follow`. **Produces:**

```rust
/// What a robot of Universal Robots expects, from what everything else here says.
pub struct Ur<S> { /* private */ }
impl<S: Real> Ur<S> {
    /// `tree` has to be the one that the robot itself believes in, also with the load that is set on it.
    pub fn new(tree: Tree<S, 6>, strongest: SVector<S, 6>) -> Self;
    pub fn ur5e() -> Self;
    /// For `direct_torque`: within the limits, and without what holds the arm, because the robot adds that. `None` if a number is not finite.
    pub fn command(&self, joints: &Joints<S, 6>, torques: &SVector<S, 6>) -> Option<Command<S>>;
    /// A place in the axes that the robot calls "Base". They are turned by half a turn about z.
    pub fn in_base(place: &Vector3<S>) -> Vector3<S>;
}
pub struct Command<S> {
    pub direct_torque: SVector<S, 6>,
    /// What all joints really get, with the limits and with gravity, in the terms of `skeg-body`. Tell it to filters and integrators.
    pub reached: SVector<S, 6>,
}
```

- [ ] **Write the failing tests.** The UR5e is simulated at 0.5 ms and gets commands at 500 Hz from a `Follow` in `f32` with a stiffness of 400 1/s², along `0.5 sin(2 t)` rad in all joints around `(0, −π/2, π/2, −π/2, −π/2, 0)`, for 5 s:
  - `a_robot_that_takes_full_torques_stays_on_the_path`: `Follow` alone, at most 1e-3 rad off (the prototype: 4e-4), and no torque beyond the limits (34 N m).
  - `a_ur_stays_on_the_path_through_its_wrapper`: the simulation adds `holding(q)` to each command. At most 1e-3 rad off (1e-4).
  - `a_ur_without_the_wrapper_does_not`: the same with the full torques is more than 0.1 rad off (0.116). That is the mistake that the wrapper is there to prevent.
  - `too_much_is_cut_off_with_gravity_counted`: 200 N m for joint 1 at `q = 0` becomes `reached[1] = 150`, and `direct_torque[1] = 150 + 59.756`, to 1e-3. The limit is for what the joint does, not for the number that is sent. (That is our reading of the maker's documents. Check it before the first real robot.)
  - `nonsense_is_not_sent`: NaN in the state or in a torque gives `None`.
  - `base_is_turned`: `in_base` of `(−0.8172, −0.2329, 0.0628)` is `(0.8172, 0.2329, 0.0628)`.
- [ ] **Run, implement, run.** The limit holds for the full torque: clip it first, and then subtract `holding`.
- [ ] **Commit** "Wrap a UR, which holds itself against gravity".

### Task 7: on the chip

**Files:** modify `tools/on-chip/{Cargo.toml,chip.ld,src/main.rs}`.

- [ ] **Add the scenes** `ur5e_torques`, `ur5e_mass`, `ur5e_accelerations`, `ur5e_follow` (with the wrapper), in `f32` with random states, and `ur5e_slopes` (all slopes of `accelerations` along the 6 torques).
- [ ] **Run** `python run.py ur5e_torques ur5e_mass ur5e_accelerations ur5e_follow ur5e_slopes --steps 100`. Expected at 168 MHz, from the prototype plus 20 %: at most 0.036, 0.050 and 0.095 ms for the first three. `ur5e_follow` at most 0.08 ms, because the wrapper needs gravity once more. That is 4 % of the 2 ms that a UR gives.
- [ ] If one is slower, profile with `--where` before changing anything. Write the times into the docs.
- [ ] **Commit** "Time a UR5e on the chip".

### Task 8: two examples with figures

**Files:** create `examples/ua-arm/{Cargo.toml,src/lib.rs,src/bin/follow_path.rs,src/bin/keep_distance.rs}`; modify `README.md`.

- [ ] **`follow_path`:** the tool of a UR5e draws a circle of 0.2 m in 2 s. Three controllers with the same gains: springs and dampers alone, those plus `holding`, and `Follow`. No wrapper: the simulated arm takes full torques. Then `Follow` with a load of 3 kg that it does not know, and with one that it does. Plots the error of the tool, and prints the largest for each. Expected order: each better than the one before, `Follow` below 1 mm.
- [ ] **`keep_distance`:** somebody drives the tool towards the table. A `SafetyFilter` with `Barriers<S, 12, 6, 2>` keeps the tool and the elbow 5 cm above it: `next` is one step of 2 ms with `accelerations`, and the rooms are `braking(height, speed upwards, 5.0)` from `moving_point`. The torque limits are its range.
  - Before the figure, it draws 20 000 random states with some room and speeds up to 1 rad/s, and prints for how many the filter knows no way out. If that is not 0, lower the 5 m/s² until it is, and say so in the text.
  - It prints the time of one `check`. A scene `ur5e_guarded` times it on the chip. The goal is less than 1 ms of the 2 ms.
- [ ] **Look at both figures** before the commit "Draw with a UR5e, and keep it off the table".

### Task 9: planted mistakes, docs, pull request

- [ ] **Plant at least 15 mistakes,** one at a time, and see that a test fails for each: a missing `w ×` term, the factor 2 of the slider, the order of two rotations, the sign of gravity, the rotor left out of the mass matrix, `with_load` without the parallel axis, the damping without its factor 2, and more of that kind. A mistake that survives means a missing test.
- [ ] **Docs:** an example in `src/lib.rs` that builds an arm of two links and holds it still. "What it cannot do": no friction, no floating base, no closed loops, no limits of joints, and that rotor inertias have to come from the maker or a measurement. In `docs/MULTIBODY.md`, part 1 becomes what was built, with the measured times. `docs/SKEG.md` gets both crates into its table. It says that models of real things belong into no crate, so it also has to say why the wrapper for a robot that many people have is one. The README of `skeg-body` has the interface first, and
  says how to write a wrapper, with `skeg-ur` as the example.
- [ ] **Run** `pixi run ci`, `cargo build` for the four chips, and `body_reference.py --check`.
- [ ] **Open the pull request** into `dev`, with what is off by how much, the times, and what it cannot do.

## After this

A real UR is not part of this plan. `skeg-ur` makes numbers and talks to nobody: whatever sends them to a robot belongs into Surf or a project. Its maker recommends to run the loop in its own script language and to send only targets or gains from outside, and in torque mode it does not back away from what it hits. So the first contact with one needs a plan of its own: gravity and friction, the rotor inertias (the robot can tell its mass matrix with and without them), a small workspace, and somebody at the emergency stop.
