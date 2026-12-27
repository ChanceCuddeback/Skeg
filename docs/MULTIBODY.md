# The next step: a library for robots with many joints

December 2026. A plan, not code yet. What it is for, what we measured, and what to build first.

## The goal

Every model in Skeg is written by hand: a pendulum, a cart with a pole, the acrobot. That ends at about two joints. The equations of an
arm with six joints fill pages, and nobody gets them right.

So the library should take a list of links and joints, and answer what controllers ask:

| Question | Name in textbooks | Who asks |
|---|---|---|
| Which torques give these accelerations? | inverse dynamics | arms that follow a path, whole-body control |
| How heavy is it in each direction? | mass matrix | the same, and every simulation |
| How does it move with these torques? | forward dynamics | simulations, `optimize`, `safety` |
| Where is the hand, and how does it move with each joint? | kinematics, Jacobians | everything that touches something |
| Where is the center of mass, and how much momentum is there? | centroidal dynamics | walking, balance |

It opens up much of what we still lack from *Underactuated Robotics*: whole-body control, push recovery, planning through contact, and
real arms and legs for all solvers that we have.

## What there is already

| Library | Why not simply that |
|---|---|
| [Drake](https://drake.mit.edu), [Pinocchio](https://github.com/stack-of-tasks/pinocchio) | C++, and made for computers. They are what we test against |
| [`featherstone`](https://docs.rs/featherstone) 0.1 | Rust, and it has all three algorithms and contact. But it keeps its state in vectors on the heap, and only in `f32`. So it does not run on our chips, and our solvers cannot get slopes from it |
| [`dynamics-rs`](https://docs.rs/dynamics-rs) 0.0.3 | Rust, close to Pinocchio, and calls itself experimental |

What we need and did not find is one library without a heap, with sizes that are known in advance, and for any number type. The last point matters:
if a model is written for any [`Number`](../crates/skeg/src/optimize/number.rs), then iterative LQR, MPC and the safety filter
work with it at once.

## What we measured

A prototype of about 100 lines, for trees of hinges. (It is not in the repository.) For a tree with 12 joints, it agrees with Drake to 5e-13 in `f64`, and to 1e-5 of 60 N m in
`f32`. On an emulated Cortex-M4F at 168 MHz, in `f32`:

| Joints | Inverse dynamics | Mass matrix | Forward dynamics | All slopes of the inverse dynamics |
|---|---|---|---|---|
| 6, an arm | 0.030 ms | 0.042 ms | 0.079 ms | 0.9 ms |
| 12, a trunk with three legs | 0.059 ms | 0.096 ms | 0.219 ms | 3.9 ms |
| 18, as many as a body with four legs | 0.088 ms | 0.164 ms | 0.401 ms | 7.6 ms |

The emulator counts cycles, but no waiting for the flash memory, so a real chip is somewhat slower. "Forward dynamics" is the mass matrix, the inverse dynamics and a
Cholesky factorization. The slopes are those along all positions and speeds, from numbers that carry them along.

What follows from that:

- **An arm can use its full model a thousand times per second,** with most of the time left.
- **The model is not what limits whole-body control.** For four legs, it needs about 0.25 ms. What the optimization on top takes is open.
- **Slopes from numbers are enough for an arm, but not for four legs.** A plan with 20 steps would need at least 150 ms for the slopes of a single pass. The
  known closed formulas (Carpentier and Mansard, 2018) should be several times faster. We have to write and measure them to know.

## Decisions

These are proposals until the first part is built.

- **A crate of its own, `skeg-body`,** in this workspace, and like `skeg` without `std` and without a heap. `skeg` has no models and no
  orientations [on purpose](SKEG.md#decisions). It depends on `skeg` for numbers and slopes, and `skeg` knows nothing about it.
- **A robot is an array of links,** `[Link; N]`, each with its parent, and parents first. `N` is known to the compiler, so all sizes are.
- **Every joint has one degree of freedom:** a hinge or a slider. A ball joint is three hinges, as in most robots. Only the body of a robot that walks or flies is
  different, see part 2.
- **Vectors with 3 numbers in the axes of each link, and not matrices of 6 × 6.** That is what the prototype does. It needs fewer multiplications,
  and each line can be compared with a drawing.
- **Forward dynamics from the mass matrix first.** The articulated-body algorithm grows more slowly with the number of joints, but we need the mass matrix
  anyway. If simulations of long chains become important, it can be added.
- **Robots are not part of it.** An array of links goes into the project that has the robot. Reading a URDF file happens on a computer, and writes such an array.
- **Drake is the reference,** as for the rest.

## The parts

Each one is useful alone, and gets its own pull request.

1. **Arms.** Hinges and sliders on a fixed base: inverse dynamics, mass matrix, forward dynamics, places and Jacobians of points, center of mass, energy.
2. **Bodies that float.** The base gets a place, an orientation and six speeds. Its state is not a plain vector, so it implements
   [`Manifold`](../crates/skeg/src/manifold.rs), as filters already need. Also the momentum about the center of mass.
3. **Feet on the ground.** Forces at contacts, and whole-body control: the accelerations and forces that come closest to what a plan wants, where no foot slides and no
   motor does too much. (After Kuindersma, Permenter and Tedrake, 2014. The notes have no text for that yet.) It has the
   [safety filter's](../crates/skeg/src/safety.rs) kind of problem, but larger: about 30 unknowns for four legs. First find out which of our solvers
   does that in under 1 ms, and write a new one only if none does.
4. **Fast slopes,** in closed form. They have to be the same as those from numbers, which makes them easy to test.
5. **Contact on a computer,** in `skeg-lab-optimal`: a simulation where things touch, slide and come to rest, and then plans that find out by themselves
   when to touch the ground (contact-implicit optimization).

Parts 4 and 5 do not depend on each other. Closed loops of links and inverse kinematics can come after part 3.

## What to do first

Part 1, and nothing else. A draft of how it could look:

```rust
/// One link and the joint that holds it.
pub struct Link<S> {
    /// The link before it. `None` if it hangs on the base.
    pub parent: Option<usize>,
    pub joint: Joint,          // Hinge or Slider, along its own z axis
    pub place: Vector3<S>,     // of the joint, in the axes of the parent
    pub turn: Rotation3<S>,    // from the axes of the parent, if the joint is at 0
    pub mass: S,
    pub center: Vector3<S>,    // of the mass, from the joint
    pub inertia: Matrix3<S>,   // about the center of mass
}

impl<S: Real, const N: usize> Tree<S, N> {
    pub fn new(links: [Link<S>; N]) -> Result<Self, BadTree>;
    pub fn torques<T: Number<S>>(&self, q, v, acceleration) -> SVector<T, N>;
    pub fn mass(&self, q) -> SMatrix<S, N, N>;
    pub fn accelerations<T: Number<S>>(&self, q, v, torques) -> SVector<T, N>;
    pub fn point<T: Number<S>>(&self, q, link: usize, at: &Vector3<S>) -> Vector3<T>;
    pub fn jacobian(&self, q, link: usize, at: &Vector3<S>) -> SMatrix<S, 3, N>;
}
```

It is done when:

- 100 random trees with up to 12 joints agree with Drake to 1e-9 in everything above.
- The acrobot and the cart-pole, built from links, do the same as those in `skeg-lab-optimal`.
- An arm that swings freely keeps its energy, up to the error of the simulation.
- `Tree::new` refuses what cannot be: a parent that comes later, a negative mass, or an inertia that no body has.
- The times above are measured again for the real code, and are not more than 20 % longer.
- There are two examples: an arm that follows a path with the model and without it, and one that keeps its distance from an obstacle with a
  [`SafetyFilter`](../crates/skeg/src/safety.rs).

One question has to be answered on the way: forward dynamics for any `Number` needs a Cholesky factorization for any `Number`, and `nalgebra` only has one for
plain numbers. Writing one takes about 20 lines. The other way is to get the slopes from the inverse dynamics, which is faster and part of 4.

## Still open

- **Which robot comes first?** An arm needs only part 1. Four legs need parts 1 to 3. A real one that somebody has is worth more than any example.
- **Friction and gears in the joints.** Motors behind large gears feel their own inertia more than the arm. It is one number per joint, and easy to add to part 1
  if a robot needs it.

## Books and papers

- R. Featherstone, *Rigid Body Dynamics Algorithms*, 2008. The algorithms of part 1 and 2.
- R. Tedrake, [Multi-body dynamics](https://underactuated.csail.mit.edu/multibody.html), in *Underactuated Robotics*. Constraints and contact.
- J. Carpentier and N. Mansard, [Analytical derivatives of rigid body dynamics algorithms](https://hal.laas.fr/hal-01790971v1), 2018. Part 4.
- S. Kuindersma, F. Permenter and R. Tedrake, *An efficiently solvable quadratic program for stabilizing dynamic locomotion*, 2014. Part 3.
