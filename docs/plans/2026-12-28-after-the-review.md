# After the review: where things are, and what to do next

28 December 2026. For whoever works on Skeg next, a person or an agent. It says what a review of the controllers did,
what it got wrong, and what is left, in the order in which to do it. The list of open points is step 1 of the
[roadmap](../../ROADMAP.md). This page is about how to work on them.

## Where things are

- **`dev` has everything.** `main` has the README, the roadmap and the vision of the first release, and none of what
  came after. Release with a pull request from `dev` to `main` and a merge commit, when the owner asks for it.
- **CI is green on `dev`:** formatting, clippy, the tests of the workspace, and builds for four kinds of chips.
- **Nothing has run on hardware,** and no step may need it. The owner has no boards.
- **No release on crates.io** is planned. Skeg is a git dependency.
- **The "About" of the repository on GitHub is old.** It still says "Data-Driven Science & Engineering (Brunton & Kutz)
  in Rust". An agent in the cloud cannot change settings of the repository, so the owner has to paste it:
  - Description: `Control and estimation for small chips, in Rust: PID, LQR, Kalman filters, MPC and whole-body control.
    no_std, no heap, no unsafe. With a toolbox for the computer that designs and checks it.`
  - Topics: `rust, robotics, control-systems, state-estimation, kalman-filter, model-predictive-control, lqr,
    pid-controller, embedded, no-std`

## What the review did

It read `skeg` and tried to break it, with programs that are in [`tools/review`](../../tools/review) now. Pull requests
#54 to #67.

**Three changes of behavior,** each with a test that failed first:

| What | Where | Pull request |
|---|---|---|
| `design::lqr` and `steady_kalman` refuse a cost that is not symmetric or is negative in some direction | `design.rs`, in the Riccati solver | #62 |
| `SafetyFilter::check` gives `None` if the room in the present state is not finite | `safety.rs` | #63 |
| The integral of a `Pid` does not grow beyond the limits of the output | `pid.rs` | #65 |

**Docs and tests for what was there already:** a `Health` behind a `NoiseLearner` notices a sensor that froze (#59),
`with_price` gets a `LinearMpc` over one absurd reading (#60), what an `Allocator` does with nearly equal actuators
and what a `Region` takes for a shape (#66), what a late step costs a `SafetyFilter` and when a suggested plan
starts (#67).

**What held up,** so do not look there first: the tube of `TubeMpc` under the worst gusts, `ExactMpc` against
`LinearMpc` (5.7e-9), the `Allocator` against trying every combination of limits, the `SafetyFilter` on 400 000 random
states, saved states that replay to the last bit, and the dynamics of `skeg_body::Tree`.

## What the review got wrong

Four of its findings were no gaps. Learn from them before you call something one.

1. **A frozen sensor and the `NoiseLearner`** was rated high. A `Health` behind it was the remedy, and it was in the
   library.
2. **One absurd reading and the `LinearMpc`** was rated high. Its docs said to set a price, in bold.
3. **A `Tree` with a link without mass** was documented, with two tests.
4. **A suggested first plan that did not help** was a mistake in the experiment: its first step had a time.

So, before a finding goes into the roadmap:

- **Read the docs of the item to the end,** "What it cannot do" above all. The author writes limits down.
- **Search the tests** for the case. `grep` for the word in `crates/*/tests`.
- **Try what the docs name as a remedy,** and only then call it a gap.
- **Run the real code.** Two findings first rested on a copy in NumPy, and one of them was worded more strongly than
  the real code then showed.
- **Say how sure you are.** "Read in part" and "one plant, one seed" belong next to the finding.

## How to work here

- **Branch off `dev`,** open a pull request against `dev`, and squash-merge it when all seven checks are green. The
  owner wants the work done and not asked about at each step. Ask before something that cannot be undone, or
  that is a decision about the interface.
- **A failing test first** for every change of behavior. Watch it fail for the right reason. If it passes at once,
  the behavior is there already: then look for the docs and the tests that you missed.
- **Fill in the template of the pull request honestly.** Leave a box open if you did not do what it says.
- **Write like the rest:** short sentences, plain words first, the textbook term in brackets, numbers with their
  conditions. Lines of about 120 characters. No claim without a test or a measurement.
- **Only `ROADMAP.md` lists open points.** When one is done, take it out there in the same pull request.

**The toolchain.** `rust-toolchain.toml` pins 1.96. A session in the cloud may not be able to install it, because
`static.rust-lang.org` is not allowed there. Then:

```sh
export RUSTUP_TOOLCHAIN=stable CARGO_TARGET_DIR=/somewhere/outside/the/repository
cargo fmt -p skeg && cargo test -p skeg --locked
RUSTDOCFLAGS="-D warnings" cargo doc -p skeg --locked --no-deps
cargo clippy -p skeg --locked --all-targets     # newer lints fire in old lines. Look only at yours
```

CI decides. One pull request failed there on `assert_eq!` with two floats (`clippy::float_cmp`), which the newer clippy
had not shown in the lines that were looked at. Use `assert!` with `<` or `>=` in tests. The whole workspace takes long
to build on two cores, so let CI run the lab crates.

**The experiments.** `tools/review` is a package of its own, like `tools/on-chip`. Its programs print what happens
and assert nothing:

```sh
cd tools/review
cargo run --bin safety_and_linear -- tube        # or: erosion nan sweep odd agree recover remedy
cargo run --bin learn_and_allocate -- learn      # or: allocate
cargo run --bin planners -- glitch               # or: replay odd policy timing free swing
cargo run --bin body_tune_region                 # body tuner region
cargo run --bin remedies -- why                  # or: costs pid late planners
```

## What to do next

In this order. Each point is in step 1 of the roadmap unless it says otherwise.

1. **`skeg_lab_optimal::lqr` and costs that are negative in some direction.** Its docs say that the whole cost must
   not be negative (`lqr.rs`, at `lqr_with_cross`), but promise no error for it. Read the 17 places in the crate that
   call it first: does one of them give such a cost on purpose? If none does, check the cost without the cross
   term, `Q - N R⁻¹ Nᵀ` in `without_cross`, and return `LqrError::Cost`. A failing test first.
2. **The example of `learn` with a `Health` and a gate.** It is a doctest in the module docs of `learn.rs`. Without a
   gate, one reading in 200 that is far off made the squared error 70 times what the filter claims. With a gate
   of 4, it was as claimed. Keep the assertions of the example true.
3. **A fair test of an `Mpc` after one wrong reading.** The review ran it without feedback, which its docs warn
   against for what falls over, and with a plan of 2.5 s. Run it `with_feedback` and a shorter plan, and with
   `restore` and `suggest` as for the `Ilqr` (`tools/review`, `remedies -- planners`). Only then decide whether a
   planner should keep the plan from before the last reading.
4. **The rest of `skeg-body`.** Only `Tree` was tried. `Floating`, `WholeBody`, `walk`, `sense` and `touch` are most of
   the crate. Physics that has to hold is a good start: momentum without forces, energy, and forward against inverse
   dynamics, as in `body_tune_region.rs`. Read their docs and tests first.
5. **Ask the owner, do not decide:**
   - Should limits on the outputs of a `LinearMpc` have a price unless somebody says otherwise? Its own docs say that
     hardware needs one.
   - `Pid`: a way to tell it the command that was applied, and a feedforward input. That adds to what a `Pid` saves,
     and step 6 of the roadmap wants a number for the format of saved states first.
   - `try_` variants for the constructors and setters that panic. New interface in six types.
   - Solvers will not be `Copy` (decided, step 2 of the roadmap). When to do it is open.
6. **Then step 2 of the roadmap:** scenes for the plain controllers in `tools/on-chip`, budgets, and a job in CI.

## What nobody has looked at

- **Pull request #56,** "Hands, postures, and plans for the whole body", was merged after the review, once it was up to
  date with `dev` and green. Nobody of the review read it. It lets `Ilqr` and `Mpc` take any state that is a `Space`,
  such as an orientation. So check "Longer term" in the roadmap against it: "Orientations in `Mpc` and `Mhe`" may be
  done in part.
- `Ilqr::with_bends`, `Combine::Elites`, `Careful`, `Rest`, cones, `correct_about` and `correct_only`.
- `Switch` and `Funnel` were read, not tried.
- The lab crates, apart from what `skeg` is compared with.
- `f32` for most of the experiments with planners for linear systems.
