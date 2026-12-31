# Our estimators on a real robot: ANYmal D

Our controllers never see where the robot is. [`Touch`](../../crates/skeg-body/src/touch.rs) finds out from the torques of the motors which feet stand, and [`Sense`](../../crates/skeg-body/src/sense.rs) how the robot moves, from its legs, a gyroscope and an accelerometer. Until now, only simulated robots tried that.
[`anymal_real.py`](../../py/anymal_real.py) gives both the recorded sensors of a real one: an ANYmal D (57 kg in its description, about 65 kg with what it carries here) that ETH Zürich sent through snow and over stairs. A satellite receiver on its back says how it really moved, to about 1 cm.

**The short answer: they work, at once.** With the numbers that the simulated Go2 has, they know the speed of the real robot to about 2 cm/s in each direction while it walks. That is as good as the robot's own estimator in one of three missions, and better in two. Which way it looks drifts too much with those numbers, because they do not
trust the gyroscope enough. With two of them changed, it is off by 1 % after 10 m on solid ground, and by 3 % in snow.

## Results

Speeds are off by so much (RMS) while it walks, in the axes of the robot, and over 0.2 s, because steps shake everything. "After 10 m" begins again at each meter, at the right place and looking the right way. "Whole path" is how far off the path is on average after it is laid over the true one (absolute trajectory error). "Feet" is how often each foot stands or not as the robot's own estimator says, while it walks.

| | ahead, aside, up, m/s | after 10 m, level | up | turned | whole path | feet |
|---|---|---|---|---|---|---|
| **SNOW-1**, snow on a mountain, 33 m | | | | | | |
| The robot's own estimator | 0.051, 0.024, 0.017 | 6.1 % | +0.1 % | 0.7° | 0.48 m | |
| Ours, numbers of the Go2 | 0.016, 0.015, 0.011 | 6.9 % | 0.0 % | 6.4° | 0.24 m | 93.0 % |
| Ours, trusts the gyroscope more | 0.016, 0.014, 0.011 | 2.8 % | 0.0 % | 3.6° | 0.16 m | 93.0 % |
| **SPX-1**, stairs on an industrial site, 39 m and 4.2 m up | | | | | | |
| The robot's own estimator | 0.017, 0.019, 0.022 | 0.9 % | 0.0 % | 0.7° | 0.16 m | |
| Ours, numbers of the Go2 | 0.015, 0.018, 0.020 | 2.7 % | -0.9 % | 3.6° | 0.60 m | 96.3 % |
| Ours, trusts the gyroscope more | 0.015, 0.018, 0.020 | 1.0 % | -0.9 % | 1.2° | 0.24 m | 96.3 % |
| **PIL-2**, a mountain trail with stairs, 252 m, 22 m up and 29 m down | | | | | | |
| The robot's own estimator | 0.055, 0.050, 0.030 | 2.4 % | +1.5 % | 1.0° | 1.55 m | |
| Ours, numbers of the Go2 | 0.018, 0.022, 0.015 | 1.6 % | -0.4 % | 2.0° | 1.46 m | 91.5 % |
| Ours, trusts the gyroscope more | 0.018, 0.022, 0.015 | 1.0 % | -0.4 % | 1.1° | 2.14 m | 91.5 % |

For comparison: somebody who always guesses the average speed is off by 0.17 to 0.20 m/s ahead, 0.04 to 0.08 aside, and 0.05 to 0.07 up. What is up, all of them know to 0.3° to 0.45°.

**PIL-2 is the fair one.** We had already seen SNOW-1 and SPX-1 when we changed the numbers. PIL-2 came after that, and nothing was changed for it. There, the new numbers are better after 10 m, but worse for the whole path, so over long ways, it is not clear that they help.

`--try` has nine pairs of numbers for SNOW-1 and SPX-1. With a `slip` of 0.1 instead of 0.05, both drift a bit less (2.6 and 0.9 %), but in snow, the speed is off by twice as much. So we left that one as it is.

## Which feet stand

`Touch` agrees with the robot's own estimator for 92 to 96 % of the steps and feet, and on how hard the ground pushes each foot, nearly completely (correlation 0.98 to 0.99). At rest, it finds a robot of 64.5 to 65.9 kg, and the robot itself 64.2 to 64.9 kg. **Those are not measurements.** Nobody measured either one, there are no switches or scales in the feet.

And this hardly matters for the speed. With `Sense` as it is:

| Feet, after 10 m on the level | SNOW-1 | SPX-1 | PIL-2 |
|---|---|---|---|
| From `Touch` | 2.8 % | 1.0 % | 1.0 % |
| From the robot itself | 2.8 % | 1.1 % | 1.2 % |
| Those whose knee holds 10 N m or more | 2.2 % | 1.0 % | 1.1 % |
| All four, always | 2.9 % | 1.1 % | 1.2 % |

`Sense` leaves out a foot that moves much faster than one that stands should. At a walk, that is enough. So these recordings show that `Sense` is robust, and not that it needs `Touch`.

## What we learned

- **The feet must not teach the gyroscope too much.** `Sense` also learns what the gyroscope says at rest. The numbers of the Go2 allow up to 0.02 rad/s, and that it changes by 1e-4 rad/s per √s. The feet of a real robot are off in ways that are not noise, so it learned up to 0.009 rad/s that was not there, and turned away by up to 6° in 10 m. With 0.0005 and 1e-6, it does not.
  The sensor of this ANYmal is a good one (or its maker already corrects it), so others may need more. Measure it at rest first.
- **The size of the feet matters.** If they are points and not balls of 3.1 cm, the robot seems 2 cm/s too slow in the snow, and it is off by 6.5 % instead of 2.8 %.
- **A robot on its belly runs away.** At the end of SPX-1, it lies down, and the feet carry 40 to 50 N each. If a foot only counts from 60 N on, none does, and `Sense` goes on with the accelerometer alone: it believes in 2 m/s after less than a minute, and the path is off by 180 m. (`--try`) With our 28 N, that did not happen, but only by luck. A robot
  that rests on something else than its feet should know that it does not move.
- **Read what a column says, not its name.** The dataset has `LF_FOOT_contact`, which is 1 all the time, also in the air. The right one is `LF_FOOT_state`.

## How we know that we read the data correctly

`--check` compares things that do not know of each other:

- **Axes of the sensors.** The gyroscope is turned by half a turn about y. With that, it turns as the satellites say (correlation 0.98 to 1.00 about each axis). Without, two of three have the wrong sign. At rest, the accelerometer says 9.82 to 9.84 m/s² upwards.
- **Clocks.** Both fit best with a shift of 2.5 ms, which is one step.
- **The receiver.** From how it moves if the robot turns, it is at (0.07, -0.03, 0.26) m in PIL-2. The dataset says (0.076, -0.036, 0.280).
- **The joints.** Left and right swapped in the feet, or feet as points, or the sensor not turned: the test in `examples/ua-legs/tests/anymal.rs` finds each of them. It has 4 s of PIL-2, in which the robot starts to walk.
- **Another judge.** A surveyor's laser followed a prism on the robot. For SPX-1 and PIL-2, it agrees with the satellites to 12 and 10 cm, and gives the robot's own estimator the same error, 0.16 and 1.58 m. For ours, it says 0.52 m in SPX-1, where it also sees the part without satellites, and 2.14 m in PIL-2. In SNOW-1, both are 40 cm apart, so we do not use it there.
- **Only while it walks.** It rests for more than 60 % of the time in SNOW-1 and SPX-1, and nothing is easier than to know the speed then. So the speeds only count from 0.15 m/s on.

## What is unsure

- **Three missions, one robot, one gait.** It never runs, jumps, slides far or falls.
- **The robot's own estimator is the one that ran on it.** We do not know its version or its numbers. It has to work all the time and for everything, and ours was only run afterwards. In SNOW-1 and PIL-2, its speed is off by 5 cm/s, and we do not know why.
- **We interpolate.** Each sensor has its own times, and we bring them to 400 steps per second. On the robot, the newest numbers would be up to 2.5 ms older.
- **Measured joint speeds are 1 to 4 % smaller than how fast the angles change.** We used them as they are.
- **It sinks slowly,** by 0.4 to 0.9 % of the way where there are stairs, up or down. We do not know why.
- **Its motors measure torques behind springs.** The Go2 and the G1 only know the currents of their motors, with the friction of the gears in them. `Touch` has a harder time there, and this does not test that.

## Where the data is from

- [GrandTour](https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset) of ETH Zürich, revision `af6b6dd6f916`. Its card says MIT License. The paper is Tuna, Frey and others, [arXiv 2602.18164](https://arxiv.org/abs/2602.18164). We use `anymal_imu`, `anymal_state_actuator`, `anymal_state_state_estimator`, `cpt7_ie_tc_odometry` (satellites and an inertial sensor, worked out afterwards) and `prism_position` of the missions SNOW-1, SPX-1 and PIL-2.
  In SPX-1, there are satellites only for the second half.
- The robot: [ANYbotics/anymal_d_simple_description](https://github.com/ANYbotics/anymal_d_simple_description), commit `d5bf4dc3a81a`, BSD 3-Clause License, Copyright 2023, ANYbotics AG. `examples/ua-legs/src/anymal_d.urdf` has the links and joints of it, with the license. It carries a camera of 5.5 kg there, which the real one did not have. We left it in.

The script loads 1.2 GB into `~/.cache/skeg/grandtour`. In this repo, there are only 4 s, in `examples/ua-legs/tests/reference/anymal.txt`, and `anymal_license.txt` next to it says whose they are.

    cargo build --release -p ua-legs --bin anymal_real
    python py/anymal_real.py             # the tables, 3 minutes
    python py/anymal_real.py --check
    python py/anymal_real.py --try --mission SNOW-1
