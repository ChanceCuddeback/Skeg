# Teaching robots with a graphics card

[`examples/train`](../examples/train) teaches robots by reinforcement learning: thousands of them try things in MuJoCo at the same time, and one network learns from all. This says how to run it, how it works, and how we know that it is right.

## On Windows 11 with a card of NVIDIA

You need this once:

1. **The driver** of the card, version 580 or newer. MuJoCo Warp needs that, and a card from 2018 or later (an RTX 3080 is fine).
2. **Rust**, from [rustup.rs](https://rustup.rs). It asks for the C++ build tools of Visual Studio. Say yes. The right version of Rust comes by itself.
3. **Python** 3.11 or newer, and then `pip install mujoco mujoco-warp numpy`. For films, also `pip install imageio imageio-ffmpeg`.
4. **This repo**: `git clone https://github.com/ChanceCuddeback/Skeg`, then `cd Skeg`.

Then, in PowerShell:

```powershell
# Does it learn at all? Half a minute, on the CPU, without MuJoCo.
cargo test --release -p skeg-train
# Do the card and the CPU move robots in the same way?
cargo test --release -p skeg-train --test walk -- --ignored
# Teach a Go2 to walk. Below it says how to teach a G1.
cargo run --release -p skeg-train --features vulkan --bin teach -- go2
# How well does it walk?
cargo run --release -p skeg-train --bin exam -- go2 output/go2/policy.txt --to walk.csv
python py/train_show.py go2 walk.csv
```

If Python is not called `python`, say so first: `$env:SKEG_PYTHON = "C:\path\to\python.exe"`.

**If the card runs out of memory,** take fewer robots: `--count 2048`. **Without a card,** `--engine cores` runs MuJoCo on the CPU, and without `--features vulkan`, the network learns there, too.

`--features cuda` instead of `vulkan` may be faster. It needs CUDA 12 from NVIDIA. **Nobody tried either of them on a card yet,** because this was made on a computer without one. The version for Vulkan passes its tests on a CPU. The one for CUDA did not even get compiled, as that needs a download that was blocked here.

## How it works

```text
  Rust                                                      Python
  ┌────────────────────────────┐   goals of the joints   ┌──────────────────────┐
  │ Walk: what they see, what  │ ──────────────────────▶ │ train_worlds.py:     │
  │ is good, who starts again  │ ◀────────────────────── │ MuJoCo Warp on the   │
  └────────────┬───────────────┘   places, speeds, feet  │ card, or the CPU     │
               │ what they see, rewards                  └──────────────────────┘
  ┌────────────▼───────────────┐
  │ Ppo: learns, with Burn on  │ ──▶ policy.txt: in plain Rust, without Burn
  │ the card or on the CPU     │
  └────────────────────────────┘
```

- **Everything that learns or judges is in Rust.** Python only moves the robots, because MuJoCo Warp is made for Python. Its bindings for Rust (`mujoco-rs`) have an older MuJoCo than our other simulations, and nothing for graphics cards.
- **The robot only sees what its own sensors say,** each with mistakes: how it turns, which way is up, and its joints. It does not know how fast it walks. Only the teacher knows that, and nobody needs the teacher after the lessons. (Asymmetric actor and critic.)
- **No two worlds are the same.** Floors are more or less slippery and soft, and robots are heavier, stronger, or stickier than others. How much so comes from [what we measured on real robots](real). Somebody shoves each robot from time to time.
- **It learns with PPO** (proximal policy optimization), with the usual settings for robots that walk. `skeg-lab-rl` has the methods of the textbook, but for tables and for one world at a time, so this is new.

**Two legs need more help than four.** [`Walk`](../examples/train/src/walk.rs) sees from the file of a robot whether it has flat feet, and then:

- it has a clock. Each foot should swing once in 0.8 s, one after the other. The robot sees that clock, so a real one needs it, too;
- it marches on the spot by itself: while a foot should swing, the goals of its hip, knee and ankle already bend by a fixed amount. What it learned is added to that, and makes the difference between marching and walking (a residual policy on a reference motion). **Whoever uses its policy has to do the same;**
- its arms swing by themselves, each against the leg on its side. It learns to do more or less of that, with its shoulders and elbows. Waist and wrists stay where they are;
- how fast it turns counts on average over a step, because its trunk turns left and right with each of them. And that costs something, too.

**Rough ground** ([`Ground`](../examples/train/src/ground.rs)): with `--ground rough`, they learn on a course of bumps (up to 6 cm above or below the middle), hills and hollows (up to 15° steep), and square stones (as high as the bumps, but with edges). There are ten grades of each. Who walks well to the end goes on to a harder one, and who falls, to an easier one. **The robots do not see the ground.** They have to feel it. Only the teacher knows how high it is around them.

**To teach something else,** write another `Worlds`: what a robot sees, what is good, and when it ends. `Walk` is one of about 300 lines. Another robot with legs needs a file in `examples/train/robots`, and `py/train_robots.py` writes those.

## The first lesson

On two cores of a CPU, 1024 robots learned for an hour: 30 million steps, with a small network (`--engine cores --count 1024 --rounds 1200 --hidden 128,64,32`). After 2 million steps they stand, after 7 million they walk back and turn, and after 13 million they walk ahead. Then the exam: 100 others for each line, for 10 s, and nobody
shoves them.

| Told: ahead, left, turning (m/s, rad/s) | They do | Fell |
|---|---|---|
| 0, 0, 0 | 0.00, 0.01, -0.02 | 0 of 100 |
| 0.5, 0, 0 | 0.46, 0.02, -0.02 | 0 of 100 |
| 1, 0, 0 | 0.97, 0.01, -0.01 | 0 of 100 |
| -0.5, 0, 0 | -0.53, 0.01, 0.00 | 0 of 100 |
| 0, 0.4, 0 | 0.01, 0.39, 0.02 | 0 of 100 |
| 0, 0, 1 | -0.02, 0.01, 0.96 | 0 of 100 |
| 0.8, 0, 0.8 | 0.80, 0.03, 0.76 | 0 of 100 |
| 0.5, -0.3, -0.5 | 0.46, -0.28, -0.50 | 0 of 100 |

[`go2.txt`](../examples/train/policies/go2.txt) is what they learned.

**This exam is easy:** level ground, and the same kind of worlds as in the lessons. What is missing there, and real: motors that get weaker if they turn fast, sensors and motors that are some ms late, and slopes, stairs and rough ground. Only the feet touch the floor, too. Nobody tried this policy in our other simulations, which have most of that, or on a robot.

## The second lesson: a G1

First on rough ground from nothing, and then on, with less curiosity:

```powershell
cargo run --release -p skeg-train --features vulkan --bin teach -- g1 --ground rough --curious 0.01 --rounds 700 --to output/g1_first
cargo run --release -p skeg-train --features vulkan --bin teach -- g1 --ground rough --curious 0.003 --rounds 600 --from output/g1_first
cargo run --release -p skeg-train --bin exam -- g1 output/g1/policy.txt --ground rough --to walk.csv
```

With 1024 robots and a small network on two cores (`--engine cores --count 1024 --hidden 128,64,32`), that took about two hours: 32 million steps. [`g1.txt`](../examples/train/policies/g1.txt) is what they learned. Then the exam: 100 others for each line, for 10 s.

| On level ground, told: ahead, left, turning (m/s, rad/s) | They do | Fell |
|---|---|---|
| 0, 0, 0 | -0.04, -0.01, -0.02 | 0 of 100 |
| 0.5, 0, 0 | 0.44, 0.01, -0.01 | 0 of 100 |
| 1, 0, 0 | 0.93, 0.05, -0.04 | 0 of 100 |
| -0.5, 0, 0 | -0.44, 0.02, -0.02 | 0 of 100 |
| 0, 0.3, 0 | 0.02, 0.27, -0.03 | 0 of 100 |
| 0, 0, 0.8 | -0.01, 0.02, 0.70 | 0 of 100 |
| 0.8, 0, 0.8 | 0.68, -0.10, 0.66 | 0 of 100 |
| 0.5, -0.3, -0.5 | 0.44, -0.21, -0.52 | 0 of 100 |

| On rough ground, who fell of 100 | 0.5 m/s ahead | 1 m/s ahead | 0.3 m/s to the left |
|---|---|---|---|
| Bumps of 3 cm | 0 | 0 | 0 |
| Bumps of 6 cm | 0 | 1 | 0 |
| From a hill of 8° | 0 | 0 | 0 |
| From a hill of 15° | 6 | 20 | 2 |
| Up from a hollow of 8° | 0 | 0 | 0 |
| Up from a hollow of 15° | 4 | 9 | 1 |
| Stones of 3 cm | 1 | 1 | 0 |
| Stones of 6 cm | 23 | 36 | 13 |

**What is still weak:** large stones and steep hills. Up a steep hill, it gets slower (0.35 m/s instead of 0.5). Its left arm swings about twice as far as its right one: nothing tells it that both sides are the same.

**Our first run was made before three things changed:** its arms did not swing by themselves, twisting was free, and turning counted in each moment. Only the second one has those. So the first command above is not quite what we did. We tried its first 300 rounds from nothing: after 7 million steps, most of them stayed up and the first ones went on to harder ground, about 40 rounds later than in our first run. Nobody has run all of it yet.

**What we learned on the way:**

- **Legs need a march to start from.** Without one, they stood there after 5 million steps, and still did after 13 million. Standing is safe, and whoever lifts a foot falls at first.
- **With more joints, nothing worked at first.** Each joint costs a bit, and with the arms, all rewards were below 0. We count those as 0, so there was nothing to learn from. Now these costs are as if all robots had twelve joints, and arms only try small things.
- **Arms matter for turning.** Without a reason to swing them, it swung one. Its trunk turned left and right by 0.8 rad/s at 1 m/s, so that nobody could see whether it turned: 0.12 when told 0.8. Arms that swing the wrong way made that twice as bad. With the three changes above, it is 0.3, and it turns with 0.70.
- **An older G1 that only learned to move its legs, on level ground,** turned with 0.48, and its trunk by 0.4 rad/s. It walked at 1.01 m/s when told 1, a bit faster than this one.

To see it with its real shape, take its files from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): `python py/train_show.py g1 walk.csv --look mujoco_menagerie/unitree_g1/scene.xml`. The joints of both files are in the same places.

## How we know that it is right

- **Against the best answer that there is.** For a mass on ice, the best way to push it is known exactly (the linear-quadratic regulator). After 200 rounds, what it learned costs 1 to 2 % more, and after 600 about 1 %, with three different seeds. (`tests/push.rs`)
- **Against the textbook:** how good each step was (generalized advantage estimation), and how much two ways to act differ (Kullback-Leibler divergence), with numbers worked out by hand.
- **Both engines against each other.** The same 16 robots in 16 different worlds: after one second, places differ by less than 0.01 mm.
- **The policy in plain Rust against the network in Burn:** the same to 1e-5.
- **Through Vulkan:** the same tests pass with the version for graphics cards, with a driver that does everything on the CPU (Mesa's lavapipe). There, it learns to push the mass for 0.4 % more than the best.
- **Sixteen planted mistakes** are caught, in learning, walking, the ground and the simulation. Eight of them only by the tests that need Python.
- **The ground of the teacher is that of MuJoCo:** where soles lie on rough ground, both agree to 1 cm. On bumps, 16 Go2 that kick around are at nearly the same height in both engines after half a second: 1 mm apart in the middle (median), and 15 mm for the worst. The engines do not do quite the same where a foot pushes the edge between two triangles of the map.

**Two things went wrong on the way:**

- **The ELU of Burn 0.22 has no gradient for numbers above 88.** It also takes the exponential of those, and throws that away afterwards, but infinity times 0 stays. So we have our own, and a test that fails when Burn has a better one.
- **Who learned to rest forgot how to move.** We scale what the robot sees by how large it usually is. The more robots rested, the smaller that got, and the larger everything else looked. So now that only changes in the first 50 rounds.
