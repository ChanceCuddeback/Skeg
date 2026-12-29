# Where to step: stairs, gaps and stones

On stairs, each foot has to land on one stair, and not on its edge. That is a choice, and choices make planning hard: with 6 stairs for each of the next 3 steps, there are 216 plans. This page compares six ways to
choose, says which one to take, and what is still missing. All of them are in [`skeg_body::steps`](../crates/skeg-body/src/steps/mod.rs) and stay there, also those that lost here, because on another robot or
another computer another one may win.

**In short:** on paper, [`Exact`](../crates/skeg-body/src/steps/exact.rs) is the best, and [`TreeSearch`](../crates/skeg-body/src/steps/tree.rs) as good for less time. But a humanoid that only has its own sensors, on stairs that differ
each time, falls often on steps of 5 cm, with and without a plan, and nearly always on 10 cm. There, choosing well is not what is missing. So begin without a planner.

## What others do

We looked at what is published until the end of 2026, and built one of each kind:

| idea | who | here |
|---|---|---|
| take the closest safe place, and stay with it | most robots that you can buy | `Nearest` |
| a mixed-integer program: choose pieces of ground, places, time and ankles together | [Acosta and Posa](https://arxiv.org/abs/2501.19391), [Xiang and others](https://arxiv.org/abs/2603.07400), after Deits and Tedrake | `Exact` |
| let all pieces pull at once, with a price that makes most choices by itself | [SL1M](https://arxiv.org/abs/2011.09772) | `Sparse` |
| try all places on a grid for the next step, with a formula | [FastStair](https://arxiv.org/abs/2601.10365) | `Grid` |
| look for a way over the pieces like a map app, and think about balance afterwards | [CASSR](https://arxiv.org/abs/2603.02989) | `Route` |
| try whole plans, more often those that begin like good ones | [Monte Carlo tree search](https://arxiv.org/abs/2407.11788) | `TreeSearch` |

Learning is missing in that table. The best results on stairs come from networks that learned in simulation, often with one of these planners as a teacher. That needs a GPU, and it needs a teacher, so this comes first.

One thing from these papers matters more than the way to choose: **the plan has to choose the time of a step as well.** Xiang and others fall almost always without that.

## One problem for all of them

Once somebody has chosen a piece of ground for each step, the best places are a small convex problem: `Situation::solve_within`. Its unknowns are the places of the next three steps, how much longer the first one takes,
and how far the ankle pushes off the middle of the foot. It agrees with Clarabel to 0.02 mm (`py/steps_reference.py`). So a planner only chooses, and all of them get the same `Choices`.

## How they compare

**A point that falls over,** and that knows the ground (`cargo run --release -p ua-legs --bin footholds`), on 100 random grounds of each kind, with random shoves. How often it fell, and how long a plan takes:

| | stairs, 30 cm deep | 24 cm deep | gaps up to 30 cm | stones of 26 cm, some missing | on a PC, µs, typically and 99 % |
|---|---|---|---|---|---|
| `Exact` | 0 | 0 | 0 | 2 | 98 and 196 |
| `TreeSearch` | 0 | 0 | 0 | 2 | 87 and 131 |
| `Sparse` | 1 | 1 | 18 | 43 | 135 and 181 |
| `Nearest` | 0 | 3 | 22 | 41 | 8 and 19 |
| `Route` | 0 | 3 | 8 | 43 | 8 and 22 |
| `Grid` | 5 | 5 | 21 | 92 | 14 and 28 |

**A humanoid in MuJoCo** (a Unitree G1) that only has its own sensors, and no switches in its feet. Each time, the stairs begin somewhere else, it comes to them at another angle of up to 15°, each stair is a bit higher or deeper than the
one before, and there is a load on its back that it does not know about. How often it was still up after 14 s, of 16, and for how many s on average. It goes ahead, then to the side, and then round a curve. A plan takes so long on an emulated Cortex-M4F at 168 MHz:

| | 5 cm up | 5 cm down | 10 cm up | 10 cm down | on the chip, ms, typically and at most |
|---|---|---|---|---|---|
| `Exact` | 7, 11.6 s | 6, 10.3 s | 1, 8.5 s | 0, 6.8 s | 13 and 21 |
| `TreeSearch` | 6, 10.3 s | 5, 11.3 s | 0, 8.9 s | 0, 7.3 s | 11 and 12 |
| `Sparse` | 4, 9.1 s | 1, 8.9 s | 0, 8.0 s | 0, 7.4 s | 15 and 17 |
| `Nearest` | 5, 10.1 s | 0, 8.4 s | 0, 7.9 s | 0, 7.0 s | 1.1 and 1.4 |
| `Route` | 3, 8.6 s | 0, 8.5 s | 0, 7.7 s | 0, 7.1 s | 1.2 and 1.5 |
| `Grid` | 0, 7.2 s | 0, 8.0 s | 0, 6.9 s | 0, 6.9 s | 2.5 and 2.8 |
| nobody chooses | 3, 10.9 s | 12, 13.7 s | 0, 7.9 s | 1, 8.5 s | |

An earlier version of this page had 12 and 19 of 20 for `Exact` on 10 cm. In those runs, somebody told the robot where each stair is. No robot has that, so these runs do not exist any more.

What the numbers say:

- **With its own sensors, no planner is clearly better than none.** Up, `Exact` helps a bit (7 against 3, which can be chance). Down, it is better to step as usual, even if a foot hangs over an edge (12 against 6). A step that a planner makes longer,
  shorter or later costs balance, and the robot has little to spare.
- **Among the planners, it is the same order as on paper:** `Exact` and `TreeSearch` first, `Grid` last.
- **Looking ahead matters on gaps and stones,** for the point that falls over. There, `Exact` and `TreeSearch` hardly ever fall. `Nearest`, `Sparse` and `Grid` fall in 1 of 5 walks over gaps, and more than 2 of 5 on stones. On regular stairs, the closest one is often right.
- **`Route` does not know that the robot is falling.** It finds the same way as `Exact` in quiet moments, for almost nothing, and the wrong one after a shove.
- **`Grid` only thinks about one step,** so it walks into dead ends. In its paper, a network behind it repairs that.
- **`Sparse` is no faster here.** It takes few but large problems. With many more choices for each step, that would change.
- **`Exact` is fast enough.** It leaves out most of the 216 plans, and typically solves 18 small problems instead: 0.1 ms on a PC, where others report 2 to 11 ms with a commercial solver for larger ones.

## What had to change besides the plan

To find mistakes in the walk itself, we first gave it perfect knowledge of the stairs. With the exact planner, it still fell each time. What it needed, each found by looking at one fall step by step:

1. **A foot that comes down behind an edge in time.** It has to arrive above its place earlier, because it cannot come down before its heel is past the edge.
2. **A body that goes up from foot to foot.** Before, it had to jump up by a whole stair when a foot landed.
3. **A crouch.** Between two stairs, one leg has to be longer, and there is no more leg.
4. **4 cm between foot and edge** if there is room. A robot does not know where it is to 1 cm.
5. **A foot that first goes up** if its toe is already below the next stair, as far as it knows.
6. **A foot that goes on** if its toe only scraped over an edge. Before, it stopped there, and came down half over the edge.

And with nothing but its own sensors, more was missing:

1. **To feel when a foot lands, without a switch in it.** Each joint has some noise, and that looked like a landing in 76 of 85 steps. Now, [`Touch`](../crates/skeg-body/src/touch.rs) weighs each sensor by its noise, and it is 1 of 85. It also learns what the robot
   carries.
2. **To know its own body in the picture.** The eyes see arms and legs, too. The robot knows where they are, and leaves out what is close to them, and points that are alone in the air.

## Finding stairs

[`Pieces`](../crates/skeg-body/src/steps/pieces.rs) finds flat pieces in a `HeightMap`. It grows each one from a point until it meets something in the way (IRIS). Compared to Drake's `Iris` on 24 maps with stairs
and boxes, its pieces have 101 % of the area in the middle case (`py/pieces_reference.py`). In MuJoCo, with a simulated lidar and depth camera, its stairs are off by 1 to 3 cm.

**What is missing is reserve, and not the plan.** With switches in its feet and stairs straight ahead, 9 of 12 survive on 5 cm, so its sensors do not explain most falls either. On the simple floor in Rust, we gave the robot perfect stairs with one flaw at a time: with 2 cm of
error in where a stair ends, or 1 cm in its height, it falls about as often as with its own eyes. When a leg swings over a stair in 0.3 s, the rest of the body goes back and forth with up to 1.5 m/s, because one leg
is a fifth of the robot, and the plan thinks that legs weigh nothing.

What did not help: a stronger will to stay with a choice, to wait longer at the edge, slower steps, to keep a stair as it was first seen, a larger margin, and to wait until a foot that touches something stays there.

## What to do next

1. **A plan that knows that legs have mass.** That is where the reserve goes.
2. **A trot.** On the simple floor in Rust, a planner helps four legs up short stairs (26 cm deep and 10 or 12 cm high: 16 of 16 instead of 10), but down stairs of 5 cm, they fall each time, and never without one. So give
   it to a humanoid, and not to four legs yet. A Go2 in MuJoCo says the same, see below.
3. **Learning on top,** with `Exact` as the teacher, once there is a GPU.

## A Go2 climbs stairs with its own eyes, without a planner

It trots over stairs in MuJoCo for 18 s, with real motors, a simulated lidar and a depth camera, and feet that feel the ground. Nobody tells it where the stairs are, and they are others in each case. So many of 20 runs are still up
(`python py/mujoco_go2.py stairs none exact tree`):

| stairs | none | exact | tree |
|---|---|---|---|
| 5 cm up | 20 | 5 | 8 |
| 10 cm up | 15 | 2 | 5 |
| 15 cm up | 17 | 4 | 4 |
| 5 cm down | 14 | 1 | 1 |
| 10 cm down | 2 | 0 | 0 |
| all 100 | **68** | 12 | 18 |

Without a planner, it walks by its map all the same: its body follows the ground, its feet go over the edges, and they come down behind them. In an earlier count, somebody told it where the stairs are, but it felt nothing with its feet and saw
nothing. There, it was 3 of 20 on 15 cm. A controller that knows its motors changes nothing clear here: 70 instead of 68.

Why planners harm a trot, we do not know. A guess: they move a foot at the last moment, and a trot has only two feet on the ground that have to be below its body.

## How to use it

```rust,ignore
let mut planner = Exact::default();
let mut pieces = Pieces::<f32, 16>::default();
// A few times per second:
pieces.look(&map, &place_of_the_robot, 1.0);
// In each step of the controller, with a `Terrain` that passes on the `regions` of `pieces`:
let aim = walk.step_by(&seen, &ground, &mut planner, time)?;
```

[`ua_legs::sight`](../examples/ua-legs/src/sight.rs) does all of that, and `python py/mujoco_legs.py --terrain humanoid --how feels+looks+exact` tests it. Instead of `exact`, there are `tree`, `nearest`, `sparse`, `route` and
`grid`. The tests in `tests/stairs.rs` tell the robot where the stairs are. They only check the walk, on a simple floor.
