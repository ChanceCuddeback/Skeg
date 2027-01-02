# Landings of a real Cassie, against our simulated ground

Our robots walk and jump in MuJoCo. Is the ground there like a real one? Cassie, a robot of 33 kg with two legs, jumped 29 times in a lab in Pennsylvania in 2021, and its joints, its motors and its pelvis were measured while it landed.
[`cassie_landings.py`](../../py/cassie_landings.py) starts MuJoCo from the first measured state, gives it the measured torques, and looks at how far it is off during the next 50 ms.

**The short answer: our ground is too soft for a hard landing.** A foot that comes down with 2.6 m/s sinks in by 22 mm. With 2.5 times the damping, the speeds after a landing are 15 % closer to the real ones (in the measure of the paper below), and the foot sinks in by about 9 mm. That also holds for
landings that the numbers were not fitted to. For feet that touch down slowly, these data say nothing.

## What we compare

- **The measurement** has 100 samples of 0.5 ms for each landing: where the pelvis is, how it turns and moves, all joints, and the torques that the motors really had. It begins about 5 ms before the first foot touches the ground.
- **The model** has the numbers of `cassie_v2.urdf`. Springs (1500 and 1250 N m/rad), rotors and rods are as in the authors' [dairlib](https://github.com/DAIRLab/dairlib). Each foot is a blade that touches the ground with two points. In each leg, a rod from the thigh to the heel spring closes a loop: in MuJoCo, a tendon that cannot change its length.
- **The measure** is that of Acosta, Yang and Posa, [*Validating Robotics Simulators on Real-World Impacts*](https://arxiv.org/abs/2110.00541). It adds up the squares of all errors with weights: 100 for how the pelvis moves, 5 for how it turns, 1 for hip yaw, hip pitch, knees and ankles, 0.01 for hip roll, knee springs and toes, and 10 for all positions.
  Nobody measured how fast the heel springs move, so that does not count.
- **Our ground** is that of `mujoco_legs.py`: MuJoCo's own `solref="0.02 1"` and `solimp`, friction 0.6, elliptic cones, `impratio="10"`, steps of 1 ms. In other words, a stiffness of 2500 1/s² and a damping of 100 1/s. (MuJoCo counts both for each kg that a contact moves.)

## Results

Averages of all 29 landings. The loss is the measure of the paper. Then come typical errors (RMS) of how the pelvis moves up and down, of how it turns, and of the joints that carry the robot (hip pitch, knees, ankles). "Center of mass" says how much faster it moves up at the end than the real one. The last two are of the simulation alone.

| | loss | pelvis, m/s | turning, rad/s | joints, rad/s | center of mass, m/s | deepest foot, mm | hardest push, N |
|---|---|---|---|---|---|---|---|
| Everything keeps its speed | 188.9 | 0.192 | 1.67 | 4.56 | -0.15 | | |
| No ground at all | 515.1 | 0.097 | 1.13 | 8.38 | -0.69 | 190 | 0 |
| **Our ground today** | **37.4** | 0.115 | 0.84 | 1.72 | +0.21 | 22.4 | 1052 |
| Ours, but `solref="0.012 1"` | 31.7 | 0.122 | 0.83 | 1.48 | +0.22 | 12.8 | 1120 |
| Ours, but `solref="0.008 1"` | 31.9 | 0.127 | 0.84 | 1.48 | +0.22 | 8.1 | 1337 |
| Ours, but `solref="0.004 1"` | 35.7 | 0.130 | 0.83 | 1.66 | +0.21 | 3.7 | 2066 |
| Ours, but a damping of 250 (`solref="-2500 -250"`) | 31.4 | 0.125 | 0.83 | 1.46 | +0.21 | 9.5 | 1288 |
| As hard as it gets (damping of 2000, steps of 0.5 ms) | 37.9 | 0.135 | 0.83 | 1.74 | +0.21 | 1.1 | 5908 |

**Fitted on some, judged on others.** We tried 425 kinds of ground: stiffness, damping and friction. The best one for the even landings was judged on the odd ones, and the other way round.

| | our ground | fitted, on landings that it never saw | better in |
|---|---|---|---|
| Steps of 1 ms, as in our simulations | 37.4 | 32.0 | 21 of 29 |
| Steps of 0.5 ms | 36.5 | 30.9 | 22 of 29 |

- **Damping is what matters.** The best is 200 to 320 (bootstrap over the landings, steps of 0.5 ms), and we have 100. With a stiffness of 2500 and a friction of 0.6, the loss is 51 at 50, 36.5 at 100, 30.6 at 250, 32 at 400 and 38 at 2000.
- **Stiffness hardly matters** from 100 to 6400, and friction hardly from 0.45 to 1.4. The feet nearly stick. So these landings cannot tell which ones are right.
- **Another day is not always better.** Fitted on two of the three days and judged on the third, with steps of 1 ms, the loss was 44.9 instead of 55.6, 24.1 instead of 24.9, and 38.7 instead of 36.1. The third day has only 5 landings, and most of them are of another kind of jump.

**Against the paper.** They fitted their numbers on 22 jumps and did not say which, so this is close to the same, but not the same:

| | theirs | ours, with the ground that they found |
|---|---|---|
| MuJoCo (stiffness 1600, damping 270, friction 0.43) | 30.0 | 31.4 |
| Drake (9400 N/m, 3.0 s/m, friction 0.45) | 38.0 | 30.3 |

Their damping of 270 is also what comes out of our own fit. We cannot explain the difference in Drake. They had an older solver (TAMSI, which Drake no longer has), and made the rods from springs.
**One thing is our reading:** the formula in the paper is a sum over 100 samples, but only the average over them fits its numbers. The sum would be 3140 and not 31.4.

## How we know that we read the data correctly

`--check` compares things that do not know of each other:

- **Axes.** How the pelvis turns and moves is in the axes of the room. Against its quaternion, turning is off by 0.07 rad/s that way, and by 0.40 if it were in the axes of the pelvis. Moving is off by 0.011 m/s, or else by 0.92.
- **Joints.** How fast each measured angle changes is 0.88 to 1.00 times the measured speed of the same joint, but for both heel springs, where it is always 0, as the authors say.
- **The order of the joints.** From the measured angles, each rod is 501.20 mm long in all samples, as it should be. With the left toe and the right heel spring swapped, which are next to each other in the data, it would be 441 to 565 mm. (The authors worked out the angle of the heel spring from that rod. So this checks how we read it, not the robot.)
- **The feet.** The point that lands first comes down with 2.6 m/s. In the last 20 ms, it moves up or down with 0.3 m/s. The lowest point is at -2 mm on average.
- **The model.** Without ground and with the same slightly soft rods, Drake and MuJoCo differ over 25 ms by at most 0.85 rad/s in any joint, and by less than 0.05 rad/s in half of the landings. Joints turn with up to 15 rad/s there. Drake reads the original file, so our reader got it right, too. (`--drake`)

`--detail 12` shows one landing. The real foot is at 1.7 mm after 7.5 ms and stays between -0.7 and 3.2 mm. Ours is 33.7 mm deep at 32 ms.

## And our own dynamics?

`skeg-body` finds the same forces as Drake for this robot, at ten of the measured states: to 1e-8 of up to 4100 N, and back from forces to accelerations. (`examples/ua-legs/tests/cassie.rs`) `skeg-urdf` already had such a test for another description of Cassie, at made up states.

That is the tree of its links alone. **`skeg-body` cannot have closed loops or springs in joints**, so it cannot simulate or control a whole Cassie. The G1, Atlas and the Go2 are described as plain trees, so they do not need that.

## What we would change

- **For leaps: `solref="0.008 1"` for floor and feet** instead of 0.02. It is one number, it needs no smaller steps (MuJoCo wants at least twice the step, so 0.002), and feet sink in by 8 instead of 22 mm. Anything from 0.006 to 0.012 is about as good. `py/mujoco_ahead.py` has that now, see [below](#our-robots-on-the-harder-ground). All other simulations still have the soft ground.
- **Expect harder pushes.** The hardest one is about 27 % higher on such a ground. Leaps and landings that were tuned on the soft one should be counted again.
- **For walking, there is no evidence here.** A foot that comes down with 0.3 m/s sinks in by about 2.5 mm today, if that grows with the speed as in the table.
- **Friction and `solimp` can stay.** With other values of `solimp`, up to 0.999, the loss changed by at most 0.4. (That was a separate try, and the script does not repeat it.)

## Our robots on the harder ground

Eight of the same runs each, with `solref` of 0.02 and of 0.008 s, before anything else changed:

| | Soft | Harder |
|---|---|---|
| G1 ahead, onto 30 cm, down 30 cm | 8, 8 and 7 of 8 | 8, 8 and 6 of 8 |
| G1, a shove of 360 N | 4 of 8 | 7 of 8 |
| Atlas onto 20 cm, down 20 cm | 7 and 6 of 8 | 7 and 2 of 8 |

The hardest push of a leap down from 30 cm goes from 3500 to 7900 N for the G1. For Atlas, 2 of 8 was partly bad luck: on 8 other runs, it was 7 of 8. [MULTIBODY.md](../MULTIBODY.md) has the full counts.

## What is unsure

- **The robot in the simulation pushes itself up too hard, on every ground.** At the end, its center of mass moves up 0.21 m/s faster than the real one, in all 29 landings. The real springs also bend 20 to 40 % more. No ground changes that, so something in the model of the robot or in the measured torques is wrong.
  For the center of mass alone, the guess that nothing changes is closer. And the pelvis alone moves as well without any ground: in 50 ms, the springs hide the landing from it. So it is the joints and how the pelvis turns that tell grounds apart.
- **Does that spoil the result?** `--doubts` changes something else in the robot and looks for the best damping again. With torques of 80 %, it is 160. With springs of 70 %, 400. With torques that come 2 to 4 ms later, 200, and that alone makes the loss 27.5. Our 100 was never the best one, but the best is not known better than 160 to 400.
- **The height of the feet.** The authors moved each landing by up to 2 cm, so that contact starts on time. With feet 6 mm lower than they say, the best damping is 158, with feet 6 mm higher 398.
- **The pelvis was not measured from outside.** Its place and speed come from an estimator that believes that standing feet do not move. So that the measured feet do not sink in is partly its assumption.
- **Rubber.** Cassie has narrow feet with rubber pads. A soft contact may also stand for those, and for whatever gives way in the legs. The feet of a G1 or Atlas are others.
- **50 ms is short.** This says nothing about standing, sliding or slow steps.

## Where the data is from

- Landings: [DAIRLab/cassie_impact_dataset](https://github.com/DAIRLab/cassie_impact_dataset), commit `fcf6423`, BSD 3-Clause License, Copyright (c) 2020, Dynamic Autonomy and Intelligent Robotics Lab.
- The description of the robot: `examples/Cassie/urdf/cassie_v2.urdf` in [DAIRLab/dairlib](https://github.com/DAIRLab/dairlib), commit `0364a6f0303f`, MIT License, Copyright (c) 2023 Michael Posa.

The script loads both into `~/.cache/skeg/cassie`. In this repo, there are only ten states and the numbers of the links, in `examples/ua-legs/tests/reference/cassie.txt`, with both licenses in `cassie_license.txt` next to it.

    python py/cassie_landings.py            # the tables, 2 minutes
    python py/cassie_landings.py --check
    python py/cassie_landings.py --doubts
    python py/cassie_landings.py --detail 12
    python py/cassie_landings.py --drake
