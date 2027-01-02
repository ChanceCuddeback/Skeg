# Motors like real ones

28 December 2026. In MuJoCo, robots with legs survive nearly every shove. How much of that is because their motors are better than real ones? The first look at a Go2 said: some of it. After hard
shoves, its knees turned twice as fast as they can. This page says what is missing, in which order to add it, and when each step is done.

## Rules for all steps

- **Generic.** `skeg-body` knows what a motor is, and no particular one. Numbers of real motors are in `examples/ua-legs/src/motors.rs`, and every robot there has some. A robot from a URDF file gets motors
  from its file.
- **Reproducible.** Each number has a source with a commit. Each count in the docs comes from a command in this repository, with fixed seeds, and that command is next to it.
- **Before and after.** Each step can be switched off, so that its effect can be measured: `python py/mujoco_legs.py --table --motors ideal`, and the same with `real`.
- **The controller only knows what it is told.** First the simulation gets harder, and we count. Only then the controller learns about it, and we count again.

## What a motor cannot do

| What | In the simulation before | Step |
|---|---|---|
| It gets weaker the faster it turns | no | 1 |
| It brakes harder than it pushes | no | 1 |
| The controller has to know that | no | 2 |
| Friction, and the inertia of its rotor behind its gears | one guess for all joints of a robot | 3 |
| It gets hot, and the battery gets weaker | no | 4 |

## Step 1: strength that depends on speed

A `Motor` in `skeg-body` has four numbers: how hard it pushes (with the way that it turns), how hard it brakes (against that), up to which speed it can do all of that, and at which speed nothing is left. In
between, it is a straight line. That is the curve that Unitree publishes for its motors (`UnitreeActuator` in
[`unitree_actuators.py`](https://github.com/unitreerobotics/unitree_rl_lab/blob/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py)), so those numbers
can be used as they are. Two things make it fit more joints: `geared`, for another gear behind it, and `together`, for several motors on one joint.

**Done when** (all of it is)

- the curve is that of Unitree's code, at the points of a table that this code wrote,
- the floor of springs in Rust and MuJoCo do the same with a motor, and a test compares them,
- all three robots with legs have motors, and the table of shoves is there with `ideal` and with `real` ones,
- a robot from any URDF file gets motors from what the file says.

### What step 1 came to

(Counted before robots only had their own sensors, see [the end](#after-that).)

Done, with all four points. How many shoves the robots survive, in five directions and at three moments, standing and walking, and each of that with the real state and with their own sensors only:

| | 150 to 210 N, of 180 | 240 and 270 N, of 120 |
|---|---|---|
| Go2, ideal motors | 180 | 115 |
| Go2, real motors | 180 | 113 |
| made-up robot, ideal motors | 180 | 86 |
| made-up robot, real motors | 180 | 73 |

And while everything is hard (noise, a delay, 2 kg that they do not know about, and plates on the ground), of 240 with 90 to 180 N and without switches in the feet: the Go2 237 with both, and the made-up one 237 with ideal
motors and 233 with real ones. The humanoid survives all 150 of up to 270 N with real motors if it knows its state. (Of those with ideal ones, too.) With its own sensors only, it survives 149 of 150 with real ones. That was not counted with ideal ones.

- **We expected more.** Up to 210 N, real motors change nothing. A motor cannot do what it should in less than 1 % of all cases there, and in up to 3.6 % after the hardest shoves. For the Go2, the difference is no larger than chance.
- **The made-up robot loses a bit.** It has the motor of a Go2 without the second gear at its knees, so they are half as strong. Its controller believes in 24 N m, and the motor pushes with 20.
- **Step 2 cannot gain much** in shoves. It is still worth it for jumps and heavy loads, where a plan needs all that a motor has. So measure those there, too.

To count again (about an hour for each kind on two cores, half of it for the humanoid):

```sh
cargo build --release -p ua-legs
python py/mujoco_legs.py --table --motors real
python py/mujoco_legs.py --table --motors ideal
```

## Step 2: a controller that knows

`WholeBody` has one number per motor, for both directions and all speeds. It gets the range of each motor at the speed that it has in this step instead. It asks for less than it could, but what it asks for happens, so it
can push with other joints or other feet. That must cost nothing for those who do not use it, and must not take longer on the chip.

**Done when** a robot survives at least as much as in step 1 with real motors, a test shows a state in which the old controller asks for something impossible and the new one does not, and the cycles are counted
again with `tools/on-chip`.

### What step 2 came to

(Counted before robots only had their own sensors, see [the end](#after-that). With them, the last jump rises by 12.5 cm, or by 14.3 cm if it knows its motors.)

`WholeBody::with_motors` does it, for all three robots with legs (the word `motors` in `in_mujoco.rs`). `py/mujoco_go2.py` measures what a Go2 gains, always with real motors. `py/film_go2.py` makes a film of that.

**Jumps get higher.** Both controllers follow the same plan, of somebody who does not know the motors. The body rises by so many cm:

| planned time in the air | 0.24 s | 0.28 s | 0.32 s | 0.34 s | 0.36 s | 0.38 s | 0.40 s | 0.44 s |
|---|---|---|---|---|---|---|---|---|
| does not know its motors | 4.2 | 6.4 | 8.6 | 9.7 | 10.6 | 10.7 | 11.5 | 12.9 |
| knows them | 4.3 | 6.6 | 9.2 | 10.4 | 11.7 | 12.0 | 13.0 | 14.7 |

These are single runs without noise. With ideal motors, the last one gets to 20.4 cm. It does not jump further: with 0.44 s, it lands 24 cm ahead instead of 29, and the plan says 30.

**Heavy loads hardly change.** Nobody tells the robot about the load, and in 30 cases somebody shoves it with 120 N. In the last of 9 s, the median of how far it leans is:

| load | 10 kg | 18 kg | 20 kg | 21 kg | 22 kg | 23 kg | 24 kg | 26 kg |
|---|---|---|---|---|---|---|---|---|
| does not know its motors | 2° | 5° | 11° | 29° | 48° | 49° | 51° | 52° |
| knows them | 2° | 5° | 11° | 19° | 37° | 43° | 47° | 49° |

So up to 20 kg, it stands, and then it tips over, about 1 kg later if it knows its motors. The body also sinks, from 31.5 cm without a load to 24.7 cm with 20 kg, the same for both. At first we counted who was "still up". That
said 30 of 30 with 21 kg and 0 of 30 with 23 kg, but it was mostly about where we had put the limit.

**Shoves:** nothing gained, and perhaps a bit lost. Counted as in step 1 (`python py/mujoco_legs.py --table go2 --motors known`):

| real motors | 150 to 210 N, of 180 | 240 and 270 N, of 120 | everything is hard, no switches, of 240 |
|---|---|---|---|
| Go2, does not know them | 180 | 113 | 237 |
| Go2, knows them | 180 | 110 | 237 |
| made-up robot, does not know them | 180 | 73 | 233 |
| made-up robot, knows them | 178 | 69 | 228 |

Each difference is small enough to be chance, but none of them goes the other way, and we wanted at least as many. So **this point is not met.** It stays switched off unless one asks for it. The humanoid can know its motors as well, but nobody has counted that.

**On the chip,** it costs nothing if one does not use it. If one does, a step for the made-up robot takes 1.37 ms instead of 1.32 while it stands, and 2.19 instead of 2.13 while it walks and gets hit. The worst one takes
3.70 instead of 3.65. (`python run.py legs_walk --rounds 1` in `tools/on-chip`.) So it is a bit slower, by 2 to 4 %, and the plan said that it must not be.

- **The planner does not use it well.** If it knows the motors, too, it finds jumps of up to 0.32 s, and nothing above. But there are some: the plans for 0.34 and 0.36 s of the one that does not know them stay within all
  limits, a test checks that. So its search gets stuck. To begin with such a plan could help. That is not done.
- **With a load, jumps end badly.** With 6 kg that nobody told it about, it falls from 0.34 s on, whether it knows its motors or not.

## Step 3: friction and rotors

For the motors of a G1, Unitree says both: static friction, friction that grows with the speed, and inertia. For a Go2, it does not, so that stays a guess, and the docs have to say so. The simulation gets both kinds of
friction per joint. Behind a second gear, a rotor counts with the square of it. So 0.01 kg m² at a hip of a Go2 are 0.037 at its knee, if the motors are the same. That is a guess from the file, too: the knee is as much
stronger as it is slower, 1.92 times.

**Done when** each joint has its own numbers with a source or the word "guess" next to them, the table is there again, and it says how much the robots depend on them: with half and with twice of each.

## Step 4: heat and battery

What a motor can do for a second, it cannot do for a minute. That is about standing with a load and long walks, and not about shoves. It needs a source for how fast these motors warm up. If there is none, the step is only to
write down how much heat each task makes (the mean of the squared torques), so that somebody who has the robot can compare.

**Done when** that number is in the output of `--table`, or a limit with a source is in `Motor`.

## After that

Done: real motors are the default for all robots, and all recorded runs were made anew with them. At the same time, the simulations stopped telling the robots things that no sensor tells: where they are, how fast they move, which feet stand, and what the ground is like.
The tables in [the README of `skeg-body`](../../crates/skeg-body/README.md#taking-steps-on-any-number-of-legs) and in [FOOTHOLDS.md](../FOOTHOLDS.md) are from after that. `--motors ideal` still switches it off.
