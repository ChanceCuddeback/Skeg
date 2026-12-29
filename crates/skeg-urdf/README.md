# skeg-urdf

Reads a robot from a URDF file for [`skeg-body`](https://github.com/ChanceCuddeback/Skeg/tree/main/crates/skeg-body). It runs on a computer, with `std` and a heap. For a
chip, it writes the robot as a Rust module.

[`urdf-rs`](https://docs.rs/urdf-rs) reads the file itself. This crate turns what it finds into links that `skeg-body` can work with.

## On a computer

```rust
use skeg::nalgebra::SVector;
use skeg_urdf::Robot;

let text = std::fs::read_to_string("tests/robots/ur5e.urdf")?;
let robot = Robot::read(&text)?;
assert_eq!(robot.joints()[1].name, "shoulder_lift_joint");
assert_eq!(robot.joints()[1].strongest, Some(150.0));

// Stretched out to the side, the shoulder has to carry 60 N m.
let arm = robot.tree::<6>()?;
let still = SVector::<f64, 6>::zeros();
assert!((arm.holding(&still)[1] + 59.8).abs() < 0.1);

// Its tool is fixed to the last wrist.
let tool = robot.part("tool0").ok_or("no tool")?;
let wrist = tool.link.ok_or("on the base")?;
let place = arm.point::<f64>(&still, wrist, &tool.place);
assert!((place.x - 0.817).abs() < 1e-3);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`N` in `tree::<N>()` is the number of joints that move. If it is wrong, the error says the right one. For a robot that walks or flies, take `floating::<N>()`.

## For a chip

```sh
cargo run -p skeg-urdf -- panda.urdf --hold panda_finger_joint1=0.04 --hold panda_finger_joint2=0.04 > src/panda.rs
cargo fmt
```

The module needs only `skeg` and `skeg-body`, and no `std`. It has

- `links()` for `Tree::new`, and `base()` for `Floating::new`,
- `NAMES`, `ENDS`, `STRONGEST` and `FASTEST` of the joints,
- `part("...")`, which says where a link of the file is, such as a tool or a foot.

The numbers are those of the file, so look at its license before you publish them.

## What it does with a file

- **Only what moves is a link.** Whatever is fixed to something becomes a part of it, with its mass. `part` finds it again.
- **The z axis of each link is that of its joint,** because `skeg-body` wants that. So for a joint with another axis, the axes of the link are not those in the file. `part` knows how they are turned.
- **Joints have the order of the file,** but each comes after the one that carries it. Look up their numbers with `joint("...")`, or in `NAMES`.
- **A joint can be held still,** with `hold` or `--hold`. That is for fingers and for everything else that your controller does not move.

## What to look out for

- **The inertia of the motors is missing.** URDF has no place for it, so `Link::rotor` is 0. Behind a large gear, that can be more than the whole link.
- **Some files have an inertia that no body has.** That was so for 20 of 83 that we tried. `doubtful` lists such links, and the program warns. The numbers are used all the same, but `tree` refuses
  a link that cannot be together with all that is fixed to it. Drake replaces such numbers with its own.
- **0 can mean that nobody knows.** Many files say `effort="0"`. Then `strongest` is `None`, and so are `ends` if both are 0.
- **A link that moves but has no mass** gives accelerations that are not a number, as always in `skeg-body`. Hold its joint still.

## What it cannot do

- **No joint that follows another one** (`mimic`). It says so, and you can hold it still.
- **No planar or ball joints,** and floating ones only between the world and the first link that weighs something.
- **No closed loops.** URDF has none either. The rods in the legs of Cassie are such loops, so in its file, the end of each heel spring hangs free. Whoever simulates it has to add what holds
  it there.
- **No `xacro`.** Run `xacro robot.urdf.xacro > robot.urdf` first.
- **No shapes, and no damping or friction in `skeg-body`.** `JointInfo` has the numbers for damping and friction.

## How it was checked

Drake 1.60 reads the same files on its own, and says which torques a random motion takes, on a base that is bolted down and on one that is free, and where each link is then. It gets the masses and
inertias of the file even where no body has them.

- All files in [`tests/robots`](https://github.com/ChanceCuddeback/Skeg/tree/main/crates/skeg-urdf/tests/robots) are the same to 1e-12. One of them, `odd`, has everything that can be odd in a file.
  This runs in CI.
- 84 files come with `example-robot-data` 6.0.0, `mujoco` 4.2.0 and `drake` 1.60.0, such as a Panda, a PR2, a Talos and a G1. One is empty. 79 are the same to 1e-9. The other 4, two of iCub and two
  of Romeo, are refused, because a joint carries something with an inertia that no body has. (`py/urdf_reference.py` says how to repeat this.)
- A UR5e from the file of its maker is the same as the one in `skeg-ur`, which was written by hand, to 1e-9.

## Robots with legs

Real ones, to test with. Shapes are left out. The start of each file says where it is from, and has its license.

| File | What it is | Joints | License |
|---|---|---|---|
| `cassie` | a biped of Agility Robotics, with springs in its legs | 16 | MIT |
| `bolt` | a small open biped of the Open Dynamic Robot Initiative | 6 | BSD-3-Clause |
| `h1` | a humanoid of Unitree | 19 | BSD-3-Clause |
| `upkie` | a small open biped with wheels | 6 | Apache-2.0 |
| `go2` | four legs, of Unitree | 12 | BSD-3-Clause |
| `anymal_c` | four legs, of `ANYbotics` | 12 | BSD-3-Clause |
| `solo12` | four legs, small and open, of the Open Dynamic Robot Initiative | 12 | BSD-3-Clause |

In [`tests/legs.rs`](https://github.com/ChanceCuddeback/Skeg/blob/main/crates/skeg-urdf/tests/legs.rs), each one is thrown into the air while its motors push. Its center of mass falls like a stone, and its
angular momentum stays the same. None of them walks here, but in `examples/ua-legs`, the Go2 stands and trots.

## Systems from textbooks

These are small files to learn from, and to test with. The start of each file says more. In [`tests/textbook.rs`](https://github.com/ChanceCuddeback/Skeg/blob/main/crates/skeg-urdf/tests/textbook.rs), each one is the same as its equations from pen
and paper, and Drake says the same about the files. An LQR from `skeg`, designed with the model from the file, keeps each from falling over in a simulation, except for the spherical one, where nobody tries.

| File | What it shows |
|---|---|
| `pendulum` | one joint against gravity |
| `cart_pole` | one force for two joints |
| `acrobot` | the same without a cart. With the motor at the shoulder, it is a pendubot |
| `cart_two_poles` | one force for three joints |
| `furuta` | joints that do not move in a plane, with all forces between them that there are |
| `reaction_wheel` | a mass matrix that never changes, and a motor that can only push off from a wheel |
| `bead_on_beam` | a load that is heavier for the motor the further out it is |
| `spherical_pendulum` | gimbal lock: at a right angle, one hinge moves nothing, and the mass matrix has no inverse |

For a new one, put its `.urdf` into `tests/robots`, run `python py/urdf_reference.py`, and add its name in `tests/drake.rs` and its equations in `tests/textbook.rs`.
