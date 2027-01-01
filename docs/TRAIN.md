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
# Teach a Go2 to walk.
cargo run --release -p skeg-train --features vulkan --bin teach -- go2
# How well does it walk?
cargo run --release -p skeg-train --bin exam -- go2 output/go2/policy.txt --to walk.csv
python py/train_show.py go2 walk.csv
```

If Python is not called `python`, say so first: `$env:SKEG_PYTHON = "C:\path\to\python.exe"`.

**If the card runs out of memory,** take fewer robots: `--count 2048`. **Without a card,** `--engine cores` runs MuJoCo on the CPU, and without `--features vulkan`, the network learns there, too.

`--features cuda` instead of `vulkan` may be faster. It needs CUDA 12 from NVIDIA. **Nobody tried either of them on a card yet,** because this was made on a computer without one. We know that the version for Vulkan compiles, and not even that for CUDA.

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

**To teach something else,** write another `Worlds`: what a robot sees, what is good, and when it ends. `Walk` is one of about 300 lines. Another robot with legs needs a file in `examples/train/robots`, and `py/train_robots.py` writes those.

## How we know that it is right

- **Against the best answer that there is.** For a mass on ice, the best way to push it is known exactly (the linear-quadratic regulator). After 200 rounds, what it learned costs 0.3 to 1.5 % more, with three different seeds. (`tests/push.rs`)
- **Against the textbook:** how good each step was (generalized advantage estimation), and how much two ways to act differ (Kullback-Leibler divergence), with numbers worked out by hand.
- **Both engines against each other.** The same 16 robots in 16 different worlds: after one second, places differ by less than 0.01 mm.
- **The policy in plain Rust against the network in Burn:** the same to 1e-5.

**Two things went wrong on the way:**

- **The ELU of Burn 0.22 has no gradient for numbers above 88.** It also takes the exponential of those, and throws that away afterwards, but infinity times 0 stays. So we have our own, and a test that fails when Burn has a better one.
- **Who learned to rest forgot how to move.** We scale what the robot sees by how large it usually is. The more robots rested, the smaller that got, and the larger everything else looked. So now that only changes in the first 50 rounds.
