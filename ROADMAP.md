# Roadmap

What we want to add next, in which order, and how we will know that it works.

## The idea

A controller that was designed on a computer should run on a small chip without being written again, and you should
know before that what it costs and how much it survives. Most of the algorithms are there. What is missing is
mostly around them: proof of what the docs promise, a straight way from a design to a chip, and names that people
find. [`docs/VISION.md`](docs/VISION.md) says what all of this is for.

Rules that apply to every step:

- **Claims are bounds or tested statistics.** A number in the docs has a test or a measurement behind it, with its
  conditions.
- **Everything runs on a host.** We have no boards. So no step needs one, and nothing may claim to have run on one.
  Tests on a computer, builds for four kinds of chips and an emulator have to do.
- **Pay for what you use.** No heap, no `unsafe`, and no cost for what is left out.
- **Mistakes before features.** Where the code does less than its docs say, that comes first.

## Where we are

Version 0.1.1. Done:

- **`skeg`:** PID, state feedback and LQG, Kalman filters (also extended, unscented, and for orientations),
  learning of noise, sensor health, Butterworth filters, MPC in five ways (PANOC, two for linear models, iterative
  LQR, sampling), tubes against gusts, moving horizon estimation, small least-squares problems, a safety filter,
  allocation, tables, regions and funnels, tuning by trial, extremum seeking, and design for sampled systems.
- **`skeg-body` and `skeg-ur`:** arms, robots with a free base, whole-body control, steps, and an estimate from a
  robot's own sensors. In MuJoCo, a robot with four legs and a humanoid walk with it. A UR5e has its numbers.
- **`skeg-lab`:** the toolbox, and a comparison of `skeg` with it in
  [`tests/chip.rs`](crates/skeg-lab/tests/chip.rs).
- **CI:** tests, lints and docs, and builds for Cortex-M0, Cortex-M4F, Cortex-M33 and RISC-V.

Clock cycles have been counted on an emulated Cortex-M4F. **Nothing has run on real hardware.**

## Step 1: do what the docs say

**Problem.** A review found places where the code does less than its docs promise, or where the docs promise too
little to be safe.

- **`design::lqr` accepts costs that are not valid.** It promises `NoSolution` if `error` is not symmetric or is
  negative, but it never looks. It gave a stabilizing gain for `diag(1, -0.5)`, and an asymmetric cost became the
  average with its transpose, without a word. `steady_kalman` does not look at `drift` either. The one such
  `drift` that was tried, `diag(1, -0.5)`, was refused all the same, because no solution came out.
  `skeg_lab_optimal::lqr` refuses asymmetric costs, but not negative ones either.
- **The integral of a `Pid` can get far larger than its output.** It stops growing once the output is at a limit,
  but the other parts count in that. With an output of 0 to 10 and a derivative part of -50, the integral went to
  60. When the other part is gone, the output stays at its limit until an error of the other sign has worn the
  integral down.
- **A `Pid` cannot be told what really happened.** If something else takes over, such as a person or a second
  controller behind it, its integral does not know. And there is no input for a command that is known in advance
  (feedforward).
- **Bad numbers panic.** `Pid::new` and `set_gains`, `StateFeedback::with_limit`, `butterworth`,
  `ExtremumSeeker::new`, `Health::new` and `Mpc::new` do, as documented. That is fine for constants, but not for a
  gain that arrives over a cable. Some newer constructors return an error already, such as those of `LinearMpc`,
  `ExactMpc` and `Tube`.
- **Without a price, one absurd reading throws a `LinearMpc` off for seconds.** It starts each plan from the last
  one and its prices, and a reading that is finite but far beyond the limits makes the prices huge. A cart that
  has to stay within 1 m got one reading of 1000 m and then right ones. For 39 to 52 steps of 0.1 s the plans were
  not solved, and the cart went to between 2.3 and 4.2 m. Its docs warn of states that no plan can save, and say
  to set a price, because on real hardware it can happen. With a price of 1 to 10 000, the cart was back to its
  usual plan after 2 steps, and by its docs a state that no input can save then gives `Stuck`. There is a test for
  the reading now, and the docs name a single reading. But a `LinearMpc` with limits on its outputs still has no
  price unless you set one. Without one, it says `OutOfTime` where an `ExactMpc` says `Stuck`.
- **A `SafetyFilter` does not know how much time has passed.** Its model has one fixed step, and `Guarded::step`
  gives the time to the controller only. If a step comes late, more room is gone than the filter counted with.
  With the usual share of 0.1, a cart whose commands lasted twice as long as the model says got 1 mm beyond its
  wall, and 17 mm with ten times. With a share of 1, it was 20 mm and 185 mm. `with_margin` is for what the model
  does not know, and helps here as well: with 0.01, the wall was kept in all of these, for 10 cm of room.
- **A `SafetyFilter` lets a command through if the room is NaN now.** `check` promises `None` if a number is not
  finite, also one from your model. It looks at the room after the step and at its slopes, but not at the room in
  the present state. With NaN only there, it returned the wanted command with the verdict `Changed`.
- **Alone, a `NoiseLearner` is fooled by a sensor that freezes.** A value that never changes looks like a sensor
  without noise. With two thermometers that scatter by 0.2 and 5 degrees, the better one froze. Its learned noise
  and that of the motion went to 0, the filter claimed an uncertainty of 0, and the estimate stayed at the frozen
  value: up to 7 degrees off after 10 minutes, and 17 after 45. A gate does not help. A `Health` behind it does: it
  called the sensor quiet within two of its windows in 320 of 320 runs, and without that sensor the filter was as
  good as it claimed. There is a test for that now, and the docs of `learn` say so. Its example still has no
  `Health`.
- **Without a gate, a few glitches spoil what a `NoiseLearner` learns.** The docs say that a reading that is far off
  counts less, and the example has no gate. With one reading in 200 off by 50 degrees, the squared error was 70
  times what the filter claimed. With a gate of 4, it was as claimed.
- **An `Allocator` gives up on a demand that only nearly equal actuators can meet.** The part that prefers commands
  in the middle is small compared to each demand, but not compared to the difference between two actuators. If
  they differ by 1 %, it reaches 96 % of a demand that it could meet in full, and with 0.1 %, 56 %. `reached` says
  so, but `is_best` is true.
- **One wrong reading sends a balanced pendulum once around, with an `Mpc` or an `Ilqr`.** It stood upright, and one
  reading said 5 rad/s. The command for that reading hardly moved it. But the next plans started from the one for
  the wrong state, and with right readings again, the pendulum fell, went around once, and stood after 41 to 48
  steps of 0.05 s. With 100 rad/s, it took up to 74 steps and three turns. One that never got the reading did not
  move. The docs say that a plan stays close to the last one, and name `suggest`, but nothing notices the case.
  For an `Ilqr`, what it remembered before the reading, given back with `restore`, or a suggested plan straight
  back kept it within 0.007 rad. Both need somebody who notices the reading.
- **A first plan can go the long way.** A pendulum that starts 0.3 rad from upright, with a motor that could push
  it straight back, falls and comes up on the other side, with an `Mpc` and with an `Ilqr`. From 0.02 rad as well.
  The first plan starts from inputs of 0, and with those the pendulum falls. `suggest` helps: with the inputs of a
  simple feedback, both hold it. But only if the next step says that no time has passed. Otherwise the plan is
  moved on by that time first, and without its first input it lets the pendulum fall as well. The docs of
  `suggest` do not say for which moment its inputs are, and the example of `Ilqr` gives its first step a time.
- **A `Tree` takes a link that nothing resists, and then answers NaN.** A last link without mass, inertia and rotor,
  such as a flange or the frame of a sensor, passes `Tree::new`. The mass matrix has no inverse then, and
  `accelerations` is NaN for every joint.
- **A `Region` takes any shape.** `Region::new` checks nothing. With a shape that is negative in some direction,
  states that are as far away as you like count as inside.

**What we add**

- A planner that does not let one reading replace a good plan. For example, it also tries the plan from before
  the last reading, or one that you name, and keeps the cheaper one, for the price of one more pass. And how far a
  state is from where the last plan expected it, in the answer, so that the caller can refuse a reading.
- A first plan that can come from a `Policy`, such as the LQR that holds the target. And docs for `suggest` that
  say for which moment its inputs are, or a `suggest` after which the next step does not move the plan on.
- `Tree::new` refuses a joint that moves nothing with any mass, or the docs say to join such a link to its parent.
- `Region::new` refuses a shape that is not symmetric or is negative in some direction.
- An example for `learn` with a `Health` behind it, which stops using a sensor that is called quiet. And a gate in
  the docs and the example, or far readings count so little that it does not need one.
- An `Allocator` whose preference for the middle is small compared to what the actuators can really do together,
  or docs that say when a demand is not met.

- A check of both matrices in `lqr` and `steady_kalman`, with a tolerance for rounding, and in
  `skeg_lab_optimal::lqr` as well.
- A decision: should limits on the outputs of a `LinearMpc` have a price unless you say otherwise, or should
  `with_outputs` ask for one? Its own docs say that hardware needs it.
- Docs for `SafetyFilter` that say what a late step costs, and that `with_margin` is for that as well. Whether
  the filter should get the time that has passed is a question for step 6.
- `None` from `SafetyFilter::check` if the room in the present state is not finite.
- Limits for the integral of a `Pid`, a way to tell it the command that was applied, so that it takes over without
  a jump (tracking, or bumpless transfer), and a feedforward input.
- A `try_` variant that returns an error for each of these constructors and setters. The ones that panic stay, and
  call it.

**Done when**

- Random asymmetric and negative costs all give `NoSolution`, and costs that are 0 in some directions still work.
- In a test, the integral stays within its limits for any sequence of inputs, also while a large derivative holds
  the output at the other end.
- After ten seconds of manual control, the first command of the `Pid` differs from the last manual one by no more
  than what the present error calls for.
- Every `try_` variant has a test with NaN, infinity and numbers out of range, and none panics.
- After one reading of 1000 m, a `LinearMpc` as the first example of its docs builds it is back to its usual plan
  within a few steps, and the cart stays within its limits. The same test runs for every planner.
- A test holds each command for twice and for ten times the step of the model of a `SafetyFilter`, and the wall is
  kept with the margin that the docs name.
- A room that is NaN in the present state gives `None`.
- The example of `learn` goes on with a sensor that freezes, and its estimate stays within what the filter claims.
- With one reading in 200 far off, the squared error is at most twice what the filter claims, as the example is
  written.
- For two actuators that differ by 0.1 %, a demand that can be met is met to 1 %, or `is_best` is false.
- After one reading of 5 rad/s, a pendulum that stood upright stays within 0.05 rad, with an `Mpc` and an `Ilqr`.
- From 0.3 rad, it comes back the short way.
- A tree with a last link without mass is refused, or its accelerations are finite.
- A region with a shape that is negative in some direction is refused.

## Step 2: evidence without hardware

**Problem.** [`tools/on-chip`](tools/on-chip) counts cycles on an emulated Cortex-M4F, but only if somebody starts
it. CI does not even build it, so a change can make a controller twice as slow unnoticed. It has scenes for
planners, the safety filter and robots, but none for a plain `Pid`, `Lqg`, `Kalman` or `Ukf`, or for `Mhe`. It
measures neither stack nor flash. And some costs are easy to see in the code:

- `LinearMotion::step` works out its series again for every reading, and `RootEstimate::moved` the root of the
  noise, also if the time step never changes.
- A `RootEstimate` keeps the covariance next to its root and computes it again after each step, whether anybody
  reads it or not.
- `Lqg::step` copies its whole state each time, only to be able to go back.
- Solvers are `Copy`. An `ExactMpc` for 12 states, 4 inputs and 20 steps has 69 kB, and one careless line copies it
  onto the stack.
- Some copies are part of the interface. `Controller::state` returns all that a controller remembers by value, and
  `plan` a whole plan. A solver is built on the stack and then moved to where it stays.

**What we add**

- Scenes for the basic controllers and filters.
- A budget for each scene: cycles at most, stack at most, and bytes kept. For flash, a build with just that scene,
  because scenes in one program share code.
- A CI job that runs them and fails if a budget is broken.
- Then the savings, one by one, each with its count before and after: reuse for equal time steps, a covariance on
  demand, no copy in `Lqg`.
- Solvers that are `Clone` and no longer `Copy`, see below.
- A way to save what a controller remembers into memory that the caller has, next to the one that returns it.
- A way to build a solver where it stays, such as in a `static`, without it passing over the stack. Where a
  constructor has to compute, that can be an empty solver that is filled in place.

**Decided: solvers are not `Copy`.** `Mpc`, `Mhe`, `Ilqr`, `LinearMpc`, `ExactMpc`, `TubeMpc`, `SamplingMpc`,
`SafetyFilter`, `Panoc` and `Optimizer` keep `Clone` and lose `Copy`. What is a value keeps it: gains, estimates,
verdicts, sets, plans, a `Tube`, and what `Manifold`, `Number` and `Shared` ask for. The filters are small and keep
it for now.

- **It costs little.** `Copy` makes nothing faster, because a move copies the same bytes. About 14 tests copy a
  solver to compare two runs, and write `.clone()` then. Surf only asks for a `Controller`.
- **It catches mistakes.** A second solver by accident compiles without a word now. Without `Copy`, the compiler
  says that the first one was moved. The danger is not time but a stack that is too small.
- **It keeps doors open.** A type that is `Copy` can never hold memory that it borrows from the caller, a flag that
  an interrupt can set to stop it, a list that grows, or anything that cleans up after itself. Taking `Copy` away
  later breaks programs, and giving it back never does.

**Done when**

- A pull request that makes a scene more expensive than its budget fails, and we have seen that happen on purpose.
- The size of `Mpc`, `Mhe`, `ExactMpc` and the filters is pinned in tests.
- A test shows that no solver is `Copy`, and the tests that compared two copies still pass with `.clone()`.
- On the emulated chip, building the largest solver of the scenes and saving what it remembers stay below a stated
  number of bytes of stack.
- The README of `skeg` has a table with cycles, stack and flash for each controller, and says how it was made.
- Reusing the work for equal time steps gives the same results, down to the last bit.

**What that shows, and what not.** The count of instructions is exact. Cycles come from ARM's table for each
instruction. Waiting for flash memory and interrupts are missing, so a real chip is slower. It says nothing about
sensors, actuators or electrical noise.

**Real boards: not planned, but welcome.** We do not have any. If you do, run a scene and compare its cycles with
ours. A pull request with the numbers, the chip, its clock rate and the version of the compiler is a great help. No
step waits for it.

## Step 3: checks that run by themselves

**Problem.** The manifests promise Rust 1.85, 1.89 or 1.95, depending on the package, but CI only uses the pinned
1.96. The 61 tests that need Python or data sets are ignored, so they run only if somebody remembers. Many tests
feed NaN to one controller, but nothing tries all controllers with all kinds of nonsense. And `pixi run ci` leaves
out more than the builds for chips: the tests with other features and the `cart_pole` example.

**What we add**

- A job for the oldest supported Rust, for each group of packages.
- A job once a week that runs `pixi run test-ref`, and one that computes stored answers again where the scripts can
  (`--check`).
- Property tests: any sequence of inputs, with NaN, infinities and times that make no sense, for every
  `Controller`.
- The missing checks in `pixi run ci`.

**Done when**

- A feature that is newer than the promised Rust fails in CI.
- The weekly job is green, or its failure is an open issue.
- For every `Controller`, an input that is refused leaves the state as it was, bit for bit. Where one is documented
  to move on, such as a `Kalman` that gets NaN, that is tested instead.

## Step 4: no error that stays

**Problem.** If something pushes all the time, or a sensor is always a bit off, `StateFeedback` and `Lqg` settle
next to the target and not at it. `LinearMpc` and `ExactMpc` can count with a constant push (`set_drift`), but
somebody has to know it. The filters treat errors as random. You can add an offset to the state by hand, but
nothing helps with that. `learn` does not help either: it learns how large noise is, not an error that lasts.

**What we add**

- Integral action for `StateFeedback` and `Lqg` that stops at the limits, with a design in `design`.
- An offset for each sensor and a constant push as ready-made parts of the filter, and an error if the sensors
  cannot tell them apart (observability).
- The estimated push goes into `set_drift`, so that a planner has no error either (offset-free MPC).

**Done when**

- A cart with an unknown constant push and a wrong mass stops at the target, up to a stated tolerance, with each of
  the three.
- Offsets are found within the uncertainty that the filter claims, in as many of 1000 simulations as it should be.
- An offset that no sensor can reveal is refused, and not made up.
- After a long time at its limit, it overshoots no more than a stated bound.

## Step 5: from a design to a chip

**Problem.** The way from the lab to a chip has gaps.

- **Handing over.** `skeg_lab::chip` moves matrices and polynomials. Which sample time and which model a gain
  belongs to is up to your memory. `skeg_lab_optimal::dp::rust_source` writes a table as Rust code, but nothing
  does that for gains.
- **Checking.** `skeg_lab_optimal::lqr::dlqr` is checked against Drake and SciPy, and against `design::lqr` for one
  system. But both use the same algorithm, and `skeg-lab-control` designs only in continuous time.
  `design::steady_kalman` is only compared with a textbook recursion and with the continuous filter for very short
  steps.
- **Margins.** `skeg_lab_control::margins` works for any function of a frequency, but nothing puts the sampled loop
  of a real design together for it, and it does not say how much delay is too much.
- **Delay.** An `Lqg` believes that a command acts from the time of the reading. If computing takes most of a step,
  that is wrong.

**What we add**

- Sampled Riccati, LQR and Kalman design in `skeg-lab-control`, by another algorithm than the one in `skeg`, with
  answers from SciPy.
- A design as one thing: gain, sample time, limits, and a fingerprint of the model. It can be written as Rust
  `const`s, so a chip never has to design anything in `f64` when it starts.
- A report for the sampled loop: how much more or less gain, how much phase and how much delay it survives, and how
  much it amplifies errors at worst (sensitivity peak). For an LQG it matters most, because that has no guaranteed
  margins.
- A model of a command that acts one step later, as an option of `Lqg`.

**Done when**

- For 100 random systems, `skeg::design`, the lab and SciPy agree on LQR and Kalman gains to a stated tolerance.
- The generated code compiles for all four chip targets in CI, and gives the same commands as the design on a
  computer.
- Using a design with another sample time or model than it was made for is an error, and there is a test for it.
- The margins are confirmed by simulation: just within them it settles, and just beyond it does not. A test can
  fail if a margin shrinks.
- With a delay of one step, an `Lqg` that knows about it does better than one that does not, in a simulation with
  known truth.

## Step 6: an interface to build on

**Problem.** Some names and types will hurt more, the later we change them.

- `Controller` is also what filters and `Health` implement. The output of `Health` is an option, so its `step`
  returns `Option<Option<Report>>`.
- `None` does not say what was wrong: the time, the input, or a computation that failed.
- States that were saved by 0.1.0 cannot be read by 0.1.1, and nothing in the bytes says which version they are
  from. There is no changelog.
- All crates share one version, so a new kind of plot in the lab would be a new version of `skeg`.
- [Surf](https://github.com/ChanceCuddeback/Surf) depends on a bare git revision, which says nothing about what
  changed since the last one.

**What we add**

- A name for the trait that fits all that implement it, and a reason instead of `None`.
- A number for the format of each saved state, and a `CHANGELOG.md` with every change of one.
- Versions for `skeg`, `skeg-body` and `skeg-ur` that do not follow those of the lab.
- A git tag for each version. Skeg stays a git dependency, and Surf pins a tag.

**Done when**

- Every refused input in the tests says why, and the enum of reasons can grow.
- Bytes from another format are refused with an error, and never read as something else.
- Every tag has an entry in the changelog, and the version in the manifests matches it.
- Surf builds with the tagged version, and its recordings of the present format either replay to the same bits or
  are refused.

## Step 7: a toolbox, not a course

**Problem.** The lab grew along books, and its names still show it: packages such as `ch07-dynamics`, `sb04-dp` and
`ua-lqr`, scripts such as `py/ch09_reference.py`, and comments that cite sections and figures. Without the book,
`CartPendulum::book_linear_model`, `ch12_interp::book_gappy` or `chapter7_tests` say little.

1. Rename the example packages, their folders in `output/` and the scripts in `py/` by topic.
2. Say in comments and docs what an algorithm does, and not which section it is from. References to papers stay,
   because they help to understand it.
3. Rename what needs a book to make sense. `book_linear_model` differs from the exact one in one sign, so it may
   only be needed in a test.
4. Decide about the submodule `reference/databook_python`: which data sets do examples and tests still need, and
   can they come from somewhere smaller? The same for `docs/ORIGINS.md`.
5. Decide which crates are on by default in `skeg-lab`. Now all 14 features are, also `plot` and `nn`, which a
   control design does not need.

**Done when**

- A search for chapters, sections and figures of the books finds nothing in `crates/`, `examples/` and `py/`.
- `cargo test --workspace` and `pixi run test-ref` pass as before, with the same number of tests.
- Every command in the README works with the new names.

## Step 8: docs that lead somewhere

**Problem.** Skeg uses plain names. That helps beginners, but somebody who looks for `NIS` or `dare` has to guess.
`skeg` has 21 aliases for the search in the docs. And there is a lot about each part, but little about the way from
one to the next.

**What we add**

- A glossary: the name in Skeg, in textbooks, in MATLAB and in python-control. For example, `Verdict::surprise` is
  the NIS (normalized innovation squared), and `Sampled::transition` and `input` are `A` and `B`. The same terms
  become aliases (`#[doc(alias)]`).
- A guide to tuning: where to start with a PID, an LQR and a Kalman filter, and what the numbers of `health` say
  about it.
- A walk from a model to a program: write down how something moves, design, test it on a computer, count its cycles
  on the emulated chip.
- [`docs/SKEG.md`](docs/SKEG.md) as records with a date, one for each decision, and the measurements on a page of
  their own.

**Done when**

- Searching the docs for each term in the glossary finds the item.
- The code of the walk is compiled and run in CI, including its part for the emulated chip.
- Every measurement in the docs says how to repeat it.

## Longer term

- **Orientations in `Mpc` and `Mhe`.** The design is in
  [`docs/SKEG.md`](docs/SKEG.md#orientations-in-the-optimizer).
- **Problems written in Python** that become Rust code, as in OpEn. The solver would not have to change.
- **Robots with many joints.** [`docs/MULTIBODY.md`](docs/MULTIBODY.md#what-to-do-next) has its own order: slopes
  in closed form, rougher ground, contact on a computer.

## Not planned

- Measurements on real hardware by ourselves, see [step 2](#step-2-evidence-without-hardware).
- Models of particular machines, drivers for sensors, clocks and data flow. Those belong into your project, into a
  library for them, or into Surf.
- A release on crates.io. Skeg is used as a git dependency.
- A certified safety system.
