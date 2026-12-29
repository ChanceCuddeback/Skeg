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
- **Some files have an inertia that no body has.** That was so for 17 of 80 that we tried. `doubtful` lists such links, and the program warns. The numbers are used all the same, but `tree` refuses
  a link that cannot be together with all that is fixed to it. Drake replaces such numbers with its own.
- **0 can mean that nobody knows.** Many files say `effort="0"`. Then `strongest` is `None`, and so are `ends` if both are 0.
- **A link that moves but has no mass** gives accelerations that are not a number, as always in `skeg-body`. Hold its joint still.

## What it cannot do

- **No joint that follows another one** (`mimic`). It says so, and you can hold it still.
- **No planar or ball joints,** and floating ones only between the world and the first link that weighs something.
- **No closed loops.** URDF has none either, but some files say in a comment where one is missing.
- **No `xacro`.** Run `xacro robot.urdf.xacro > robot.urdf` first.
- **No shapes, and no damping or friction in `skeg-body`.** `JointInfo` has the numbers for damping and friction.
- **An empty `<texture/>`** is an error in `urdf-rs`: "missing field `filename`". Take it out. Three of the 84 files had that.

## How it was checked

Drake 1.60 reads the same files on its own, and says which torques a random motion takes, on a base that is bolted down and on one that is free, and where each link is then.

- For three of the robots in [`tests/robots`](https://github.com/ChanceCuddeback/Skeg/tree/main/crates/skeg-urdf/tests/robots), everything is the same to 1e-12. One of them has everything that can be
  odd in a file. This runs in CI.
- 84 files come with `example-robot-data` 6.0.0, `mujoco` 4.2.0 and `drake` 1.60.0, such as a Panda, a PR2, a Talos and a G1. One is empty, and one is a single link that weighs nothing. Of the
  other 82, 66 are the same to 1e-9 as they are. For 12, Drake replaces numbers, 3 have the empty texture, and 1 is refused because of an inertia. Once, we took out the textures and put possible
  numbers where there were none. Then all 82 were the same. (`py/urdf_reference.py` says how to repeat this with the files as they are.)
- A UR5e from the file of its maker is the same as the one in `skeg-ur`, which was written by hand, to 1e-9.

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
