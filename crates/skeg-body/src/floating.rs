//! Robots whose base is free: what walks, flies, swims or falls.

use core::ops::Add;

use num_traits::{Zero, float::FloatCore};
use skeg::{
    manifold::{Manifold, Space},
    nalgebra::{
        ComplexField, Matrix3, Matrix6, Quaternion, SMatrix, SVector, Scalar, UnitQuaternion,
        Vector3, try_convert,
    },
    optimize::Number,
    real::{Real, all_finite, real},
};

use crate::{
    BadTree, Bound, Link, Pose, Tree,
    dynamics::{Body, Load, Motion},
    link::is_of_a_body,
    places::carried,
    pose::{after, turned, whole_turn},
    small::{Factors, back, cross, out},
};

/// The body that carries all the rest, such as the trunk of a robot with legs, or the frame of a drone. Its axes are its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Base<S> {
    /// In kg. More than 0.
    pub mass: S,
    /// The center of mass, in m.
    pub center: Vector3<S>,
    /// About the center of mass, in kg m². More than 0 about every axis.
    pub inertia: Matrix3<S>,
}

/// One number for each way in which a robot can move: speeds, accelerations or forces.
///
/// For the base, moving is in the axes of the room, and turning about the own axes of the base. (`MuJoCo` counts like that, too.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Whole<T, const N: usize> {
    /// How the base moves in m/s, how that changes, or a force in N at the origin of its axes.
    pub moving: Vector3<T>,
    /// How the base turns in rad/s, how that changes, or a moment in N m about the origin of its axes.
    pub turning: Vector3<T>,
    /// The same for each joint, as in a [`Tree`].
    pub joints: SVector<T, N>,
}

impl<T: Scalar + Zero, const N: usize> Whole<T, N> {
    /// Nothing at all.
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            moving: Vector3::zeros(),
            turning: Vector3::zeros(),
            joints: SVector::zeros(),
        }
    }
}

impl<T: Scalar + Copy, const N: usize> Whole<T, N> {
    /// Every number turned into another one, such as plain numbers into some that can carry slopes.
    #[must_use]
    pub fn map<U: Scalar>(&self, f: impl Fn(T) -> U) -> Whole<U, N> {
        Whole {
            moving: self.moving.map(&f),
            turning: self.turning.map(&f),
            joints: self.joints.map(&f),
        }
    }

    /// `self + other * factor`.
    pub(crate) fn plus<S: Real>(&self, other: &Self, factor: S) -> Self
    where
        T: Number<S>,
    {
        let plus = |a: T, b: T| a + b * factor;
        Self {
            moving: self.moving.zip_map(&other.moving, plus),
            turning: self.turning.zip_map(&other.turning, plus),
            joints: self.joints.zip_map(&other.joints, plus),
        }
    }

    /// `self + other`, or `self - other`.
    fn both(&self, other: &Self, f: impl Fn(T, T) -> T) -> Self {
        Self {
            moving: self.moving.zip_map(&other.moving, &f),
            turning: self.turning.zip_map(&other.turning, &f),
            joints: self.joints.zip_map(&other.joints, &f),
        }
    }
}

impl<S: Real, const N: usize> Whole<S, N> {
    /// The same in another precision.
    #[must_use]
    pub fn cast<T: Real>(&self) -> Whole<T, N> {
        self.map(|x| real::<T>(try_convert(x).unwrap_or(f64::NAN)))
    }
}

impl<T: Scalar + Copy + Add<Output = T>, const N: usize> Add for Whole<T, N> {
    type Output = Self;

    /// For two motions at once, or for several forces that push together.
    fn add(self, other: Self) -> Self {
        self.both(&other, |a, b| a + b)
    }
}

/// Where a robot with a free base is, and how it moves.
#[derive(Clone, Copy, Debug)]
pub struct State<S: Scalar, const N: usize> {
    /// Where the base is.
    pub pose: Pose<S>,
    /// Where the joints are.
    pub positions: SVector<S, N>,
    /// How fast the base and the joints move.
    pub speeds: Whole<S, N>,
}

impl<S: Real, const N: usize> PartialEq for State<S, N> {
    fn eq(&self, other: &Self) -> bool {
        self.pose == other.pose && self.positions == other.positions && self.speeds == other.speeds
    }
}

impl<S: Real, const N: usize> State<S, N> {
    /// Whether a step can have this size.
    const fn check(size: usize) {
        assert!(
            size == 2 * N + 12,
            "a step has 12 numbers and 2 for each joint"
        );
    }

    /// The same in another precision.
    #[must_use]
    pub fn cast<T: Real>(&self) -> State<T, N> {
        State {
            pose: self.pose.cast(),
            positions: self
                .positions
                .map(|x| real::<T>(try_convert(x).unwrap_or(f64::NAN))),
            speeds: self.speeds.cast(),
        }
    }
}

/// A step has `D = 2 * N + 12` numbers: 6 for the [`Pose`], one for each joint, and then as many for the speeds, in the order of a
/// [`Whole`].
///
/// ```compile_fail
/// use skeg::{manifold::Manifold, nalgebra::SVector};
/// use skeg_body::State;
///
/// // It has to be 14.
/// fn too_short(state: &State<f32, 1>) -> SVector<f32, 13> { state.minus(state) }
/// fn main() { let _ = too_short as fn(&_) -> _; }
/// ```
impl<S: Real, const N: usize, const D: usize> Manifold<S, D> for State<S, N> {
    fn plus(&self, step: &SVector<S, D>) -> Self {
        const { Self::check(D) };
        let speeds = &self.speeds;
        Self {
            pose: self.pose.plus(&step.fixed_rows::<6>(0).into_owned()),
            positions: self.positions + step.fixed_rows::<N>(6),
            speeds: Whole {
                moving: speeds.moving + step.fixed_rows::<3>(N + 6),
                turning: speeds.turning + step.fixed_rows::<3>(N + 9),
                joints: speeds.joints + step.fixed_rows::<N>(N + 12),
            },
        }
    }

    fn minus(&self, from: &Self) -> SVector<S, D> {
        const { Self::check(D) };
        let (now, then) = (&self.speeds, &from.speeds);
        let mut step = SVector::<S, D>::zeros();
        let mut rows = |first: usize, part: &[S]| {
            step.as_mut_slice()[first..first + part.len()].copy_from_slice(part);
        };
        rows(0, self.pose.minus(&from.pose).as_slice());
        rows(6, (self.positions - from.positions).as_slice());
        rows(N + 6, (now.moving - then.moving).as_slice());
        rows(N + 9, (now.turning - then.turning).as_slice());
        rows(N + 12, (now.joints - then.joints).as_slice());
        step
    }

    fn transport(&self, step: &SVector<S, D>) -> SMatrix<S, D, D> {
        let mut matrix = SMatrix::<S, D, D>::identity();
        let pose = self.pose.transport(&step.fixed_rows::<6>(0).into_owned());
        matrix.fixed_view_mut::<6, 6>(0, 0).copy_from(&pose);
        matrix
    }
}

/// A planner can use it, because it can also be made of numbers that carry slopes.
impl<S: Real, const N: usize, const D: usize> Space<S, D> for State<S, N> {
    type With<T: Number<S>> = State<T, N>;

    fn origin() -> Self {
        Self {
            pose: Pose::origin(),
            positions: SVector::zeros(),
            speeds: Whole::zeros(),
        }
    }

    fn moved<T: Number<S>>(&self, step: &SVector<T, D>) -> State<T, N> {
        const { Self::check(D) };
        let there =
            |first: usize, here: &Vector3<S>| Vector3::from_fn(|i, _| step[first + i] + here[i]);
        let speeds = &self.speeds;
        State {
            pose: Space::moved(&self.pose, &step.fixed_rows::<6>(0).into_owned()),
            positions: SVector::from_fn(|i, _| step[6 + i] + self.positions[i]),
            speeds: Whole {
                moving: there(N + 6, &speeds.moving),
                turning: there(N + 9, &speeds.turning),
                joints: SVector::from_fn(|i, _| step[N + 12 + i] + speeds.joints[i]),
            },
        }
    }

    fn step_to<T: Number<S>>(&self, to: &State<T, N>) -> SVector<T, D> {
        const { Self::check(D) };
        let pose: SVector<T, 6> = self.pose.step_to(&to.pose);
        let (now, then) = (&to.speeds, &self.speeds);
        SVector::from_fn(|i, _| match i {
            i if i < 6 => pose[i],
            i if i < N + 6 => to.positions[i - 6] - self.positions[i - 6],
            i if i < N + 9 => now.moving[i - N - 6] - then.moving[i - N - 6],
            i if i < N + 12 => now.turning[i - N - 9] - then.turning[i - N - 9],
            i => now.joints[i - N - 12] - then.joints[i - N - 12],
        })
    }
}

impl<T: Scalar + Copy, const N: usize> State<T, N> {
    /// Where it is after some seconds if it speeds up like this: first the speeds change, and then everything moves on with the new ones. (The semi-implicit Euler method.)
    ///
    /// One step is not as exact as [`Floating::step`], but takes a quarter of the time, and it keeps the promise of a speed: if [`Floating::held`] says that a foot stops by the end of
    /// the step, it does not move in it. So it is good for plans with contact.
    #[must_use]
    pub fn coast<S: Real>(&self, accelerations: &Whole<T, N>, seconds: S) -> Self
    where
        T: Number<S>,
    {
        let speeds = self.speeds.plus(accelerations, seconds);
        let add = |x: T, speed: T| x + speed * seconds;
        let turning = speeds.turning.map(|x| x * seconds);
        Self {
            pose: Pose {
                place: self.pose.place.zip_map(&speeds.moving, add),
                turn: whole_turn::<S, T>(&after::<S, T>(
                    &self.pose.turn,
                    &turned::<S, T>(&turning),
                )),
            },
            positions: self.positions.zip_map(&speeds.joints, add),
            speeds,
        }
    }

    /// Without slopes.
    fn value<S: Real>(&self) -> State<S, N>
    where
        T: Number<S>,
    {
        State {
            pose: Pose {
                place: self.pose.place.map(Number::value),
                turn: UnitQuaternion::new_unchecked(Quaternion::from(
                    self.pose.turn.coords.map(Number::value),
                )),
            },
            positions: self.positions.map(Number::value),
            speeds: self.speeds.map(Number::value),
        }
    }
}

/// How heavy a robot with a free base is in each way in which it can move. (The mass matrix, in blocks.)
///
/// Rust cannot add 6 to the number of joints yet, so it is not in one piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WholeMass<S, const N: usize> {
    /// For the base alone: rows and columns 0 to 2 are for moving, and 3 to 5 for turning.
    pub base: Matrix6<S>,
    /// What an acceleration of each joint (the columns) needs at the base (the rows).
    pub coupling: SMatrix<S, 6, N>,
    /// For the joints alone.
    pub joints: SMatrix<S, N, N>,
}

/// A robot with `N` joints whose base is free to move and to turn.
///
/// It is a [`Tree`] on a [`Base`] instead of on the ground. Nothing drives the base itself. What pushes it is a force from outside, such as
/// from the propellers of a drone or from the ground below a foot.
///
/// ```
/// use skeg::nalgebra::{Matrix3, Rotation3, Vector1, Vector3};
/// use skeg_body::{Base, Floating, Joint, Link, Pose, State, Whole};
///
/// // A satellite with a wheel in it. Both have the same axis.
/// let base = Base { mass: 10.0, center: Vector3::zeros(), inertia: Matrix3::from_diagonal_element(0.4) };
/// let wheel = Link {
///     parent: None,
///     joint: Joint::Hinge,
///     place: Vector3::zeros(),
///     turn: Rotation3::identity(),
///     mass: 1.0,
///     center: Vector3::zeros(),
///     inertia: Matrix3::from_diagonal(&Vector3::new(0.05, 0.05, 0.1)),
///     rotor: 0.0,
/// };
/// let satellite = Floating::new(base, [wheel]).unwrap().with_gravity(Vector3::zeros());
///
/// // The motor turns the wheel one way, and the satellite the other way.
/// let still = State { pose: Pose::origin(), positions: Vector1::zeros(), speeds: Whole::zeros() };
/// let motor = Whole { joints: Vector1::new(0.2), ..Whole::zeros() };
/// let speeding = satellite.accelerations(&still, &motor);
/// assert!((speeding.turning[2] + 0.5_f64).abs() < 1e-9);
/// assert!((speeding.joints[0] - 2.5).abs() < 1e-9);
///
/// // Together, they do not turn at all.
/// let later = satellite.step(&still, &motor, 0.1);
/// let [_, turning] = satellite.momentum(&later);
/// assert!(turning.amax() < 1e-9);
/// ```
///
/// # What it cannot do
///
/// - **It feels no ground and no air.** Give it the forces of both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floating<S: Scalar, const N: usize> {
    base: Base<S>,
    tree: Tree<S, N>,
}

impl<S: Real, const N: usize> Floating<S, N> {
    /// Links without a parent hang on the base. The z axis of the room points up, and gravity is 9.81 m/s².
    ///
    /// # Errors
    ///
    /// If the base or a link cannot be. See [`BadTree`].
    pub fn new(base: Base<S>, links: [Link<S>; N]) -> Result<Self, BadTree> {
        let is_fine = all_finite(&base.center)
            && all_finite(&base.inertia)
            && base.mass > S::zero()
            && FloatCore::is_finite(base.mass)
            && is_of_a_body(&base.inertia)
            // Something has to resist about each axis, or there is no answer to how fast it turns.
            && base.inertia.symmetric_eigenvalues().min() > base.inertia.amax() * real(1e-6);
        if !is_fine {
            return Err(BadTree::Base);
        }
        Ok(Self {
            base,
            tree: Tree::new(links)?,
        })
    }

    /// Without looking whether that can be, for a base that never moves.
    pub(crate) const fn on(base: Base<S>, tree: Tree<S, N>) -> Self {
        Self { base, tree }
    }

    /// Where things fall, in the axes of the room, in m/s². 0 in space.
    #[must_use]
    pub const fn with_gravity(mut self, gravity: Vector3<S>) -> Self {
        self.tree = self.tree.with_gravity(gravity);
        self
    }

    /// Its base.
    pub const fn base(&self) -> &Base<S> {
        &self.base
    }

    /// All that hangs on the base.
    pub const fn tree(&self) -> &Tree<S, N> {
        &self.tree
    }

    /// The same in another precision, such as `f32` after a design in `f64`.
    #[must_use]
    pub fn cast<T: Real>(&self) -> Floating<T, N> {
        let to = |x: S| real::<T>(try_convert(x).unwrap_or(f64::NAN));
        Floating {
            base: Base {
                mass: to(self.base.mass),
                center: self.base.center.map(to),
                inertia: self.base.inertia.map(to),
            },
            tree: self.tree.cast(),
        }
    }

    /// Which forces it takes to accelerate like this, also against gravity. (Inverse dynamics.)
    pub fn forces<T: Number<S>>(
        &self,
        state: &State<T, N>,
        accelerations: &Whole<T, N>,
    ) -> Whole<T, N> {
        let turn = state.pose.matrix::<S>();
        let gravity = &self.tree.gravity;
        let motion = Motion {
            turning: state.speeds.turning,
            turning_change: accelerations.turning,
            acceleration: back(&turn, &accelerations.moving.zip_map(gravity, |a, g| a - g)),
        };
        let (joints, rest) = self.tree.sweep(
            &motion,
            &state.positions,
            &state.speeds.joints,
            &accelerations.joints,
        );
        let Base {
            mass,
            center,
            inertia,
        } = &self.base;
        let own = Load::of((*mass, center, inertia), &motion);
        Whole {
            moving: out(&turn, &(own.force + rest.force)),
            turning: own.moment + rest.moment,
            joints,
        }
    }

    /// How heavy it is in each way in which it can move. (The mass matrix.)
    pub fn mass(&self, state: &State<S, N>) -> WholeMass<S, N> {
        let turn = state.pose.matrix::<S>();
        let mut all = Body::<S, S>::of(self.base.mass, &self.base.center, &self.base.inertia);
        let mut coupling = SMatrix::<S, 6, N>::zeros();
        let joints = self
            .tree
            .compose::<S>(&state.positions, |i, load, on_base| {
                let force = turn * load.force;
                coupling.fixed_view_mut::<3, 1>(0, i).copy_from(&force);
                coupling
                    .fixed_view_mut::<3, 1>(3, i)
                    .copy_from(&load.moment);
                if let Some((body, frame)) = on_base {
                    all.add(body, frame);
                }
            });
        let mut base = Matrix6::zeros();
        let sideways = all.moment.cross_matrix() * turn.transpose();
        base.fixed_view_mut::<3, 3>(0, 0).fill_diagonal(all.mass);
        base.fixed_view_mut::<3, 3>(3, 0).copy_from(&sideways);
        base.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&sideways.transpose());
        base.fixed_view_mut::<3, 3>(3, 3).copy_from(&all.inertia);
        WholeMass {
            base,
            coupling,
            joints,
        }
    }

    /// How it speeds up with these forces. (Forward dynamics.)
    ///
    /// If something can move without moving any mass, there is no answer, and the result is not finite.
    ///
    /// The state and the forces can carry slopes. That takes a few times as long as [`forces`](Self::forces) with such numbers, because nothing has to be solved with them.
    pub fn accelerations<T: Number<S>>(
        &self,
        state: &State<T, N>,
        forces: &Whole<T, N>,
    ) -> Whole<T, N> {
        let response = self.response(&state.value());
        let plain = response.accelerations::<S>(&forces.map(Number::value));
        let mut found = plain.map(Into::into);
        // The laws of motion hold for the plain numbers. What is missing with slopes is what these have to be. Each round gets one more order right.
        for _ in 0..T::ORDER {
            let missing = forces.both(&self.forces(state, &found), |a, b| a - b);
            found = found + response.more(&missing);
        }
        found
    }

    /// How it speeds up if some of its points have to speed up in a certain way, such as feet that stand, and what has to push them for that. (Constrained forward
    /// dynamics.)
    ///
    /// `U` is `3 * F`. All others that are not held can move freely, and `None` is one that may as well not be there. Gravity counts by itself, and `forces` are all others.
    ///
    /// Several points of one link are fine, such as the corners of a flat foot. Among all pushes that do the same, it takes the smallest ones. If the points cannot all do what they should, the
    /// pushes get very large, unless they [give](Hold::give).
    ///
    /// It does not know that the ground cannot pull, or that a foot can slide. Look at the pushes. ([`WholeBody`](crate::WholeBody) does, but it cannot tell slopes.)
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn held<T: Number<S>, const F: usize, const U: usize>(
        &self,
        state: &State<T, N>,
        forces: &Whole<T, N>,
        holds: &[Option<Hold<S, T>>; F],
    ) -> Held<T, N, F> {
        const { assert!(U == 3 * F, "U is 3 numbers for each point") };
        let plain = state.value();
        let response = self.response(&plain);
        // How each point moves for each way to move, and how the robot answers to a push there.
        let reaches: [_; F] =
            core::array::from_fn(|f| holds[f].map(|hold| self.reach(&plain, hold.link, &hold.at)));
        let mut soft = SMatrix::<S, U, U>::zeros();
        for (f, reach) in reaches.iter().enumerate() {
            let Some((by_turning, by_joints)) = reach else {
                continue;
            };
            for axis in 0..3 {
                let push = Whole {
                    moving: Vector3::ith(axis, S::one()),
                    turning: by_turning.row(axis).transpose(),
                    joints: by_joints.row(axis).transpose(),
                };
                let answer = response.more(&push);
                for (g, reach) in reaches.iter().enumerate() {
                    if let Some(reach) = reach {
                        let moves = follow(reach, &answer);
                        soft.fixed_view_mut::<3, 1>(3 * g, 3 * f + axis)
                            .copy_from(&moves);
                    }
                }
            }
        }
        // Points that say the same twice would leave the pushes open.
        let count = reaches.iter().flatten().count().max(1);
        let tiny = soft.trace() / real((3 * count) as f64)
            * ComplexField::sqrt(<S as FloatCore>::epsilon())
            * real(0.1);
        let gives: [S; F] =
            core::array::from_fn(|f| holds[f].map_or_else(S::one, |hold| hold.give + tiny));
        for i in 0..U {
            soft[(i, i)] += gives[i / 3];
        }
        let factors = Factors::of::<S>(&soft);

        let start = response.accelerations::<S>(&forces.map(Number::value));
        let mut held = Held {
            accelerations: start.map(Into::into),
            pushes: [Vector3::zeros(); F],
        };
        // The first round finds the plain numbers, and each one after that one more order of slopes.
        for _ in 0..=T::ORDER.max(1) {
            let mut all = *forces;
            for (hold, push) in holds.iter().zip(&held.pushes) {
                if let Some(hold) = hold {
                    all = all + self.push(state, hold.link, &hold.at, push);
                }
            }
            let needs = self.forces(state, &held.accelerations);
            let more = response.more(&all.both(&needs, |a, b| a - b));
            let mut missing = SVector::<T, U>::zeros();
            for (f, (hold, reach)) in holds.iter().zip(&reaches).enumerate() {
                if let (Some(hold), Some(reach)) = (hold, reach) {
                    let now = self.speeding_point(state, &held.accelerations, hold.link, &hold.at);
                    let gets = follow(reach, &more);
                    for i in 0..3 {
                        missing[3 * f + i] =
                            hold.speeding[i] - now[i] - gets[i] - held.pushes[f][i] * gives[f];
                    }
                }
            }
            let pushes = factors.solve(&missing);
            let mut extra = Whole::zeros();
            for (f, reach) in reaches.iter().enumerate() {
                if let Some((by_turning, by_joints)) = reach {
                    let push = Vector3::from_fn(|i, _| pushes[3 * f + i]);
                    held.pushes[f] += push;
                    let sum = |by: [S; 3]| push[0] * by[0] + push[1] * by[1] + push[2] * by[2];
                    extra = extra
                        + Whole {
                            moving: push,
                            turning: Vector3::from_fn(|i, _| {
                                sum(by_turning.column(i).into_owned().into())
                            }),
                            joints: SVector::from_fn(|i, _| {
                                sum(by_joints.column(i).into_owned().into())
                            }),
                        };
                }
            }
            held.accelerations = held.accelerations + more + response.more(&extra);
        }
        held
    }

    /// What forces do in this state, worked out once for many of them.
    pub fn response(&self, state: &State<S, N>) -> FloatingResponse<S, N> {
        FloatingResponse {
            rest: self.forces(state, &Whole::zeros()),
            mass: self.mass(state).factors(),
        }
    }

    /// Which torques make the joints accelerate like this, and how the base answers. (Hybrid dynamics.)
    ///
    /// `push` is the force on the base from outside and the moment, as in a [`Whole`]. In the air or in space, both are 0. The two answers
    /// about the base are how it moves faster and how it turns faster.
    pub fn torques(
        &self,
        state: &State<S, N>,
        joints: &SVector<S, N>,
        push: &[Vector3<S>; 2],
    ) -> (SVector<S, N>, [Vector3<S>; 2]) {
        let mass = self.mass(state);
        let rest = self.forces(state, &Whole::zeros());
        let left = joined(&(push[0] - rest.moving), &(push[1] - rest.turning));
        let base = Factors::of::<S>(&mass.base).solve(&(left - mass.coupling * joints));
        let torques = rest.joints + mass.coupling.tr_mul(&base) + mass.joints * joints;
        (torques, [first(&base), last(&base)])
    }

    /// Where a point of a link is, in the axes of the room. `None` is the base. `at` is in the axes of the link.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn point<T: Number<S>>(
        &self,
        state: &State<T, N>,
        link: Option<usize>,
        at: &Vector3<S>,
    ) -> Vector3<T> {
        let point = link.map_or_else(
            || at.map(Into::into),
            |link| self.tree.point(&state.positions, link, at),
        );
        state.pose.place + out(&state.pose.matrix::<S>(), &point)
    }

    /// The same, and how fast it moves.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn moving_point<T: Number<S>>(
        &self,
        state: &State<T, N>,
        link: Option<usize>,
        at: &Vector3<S>,
    ) -> (Vector3<T>, Vector3<T>) {
        let State {
            pose,
            positions,
            speeds,
        } = state;
        let (point, speed) = link.map_or_else(
            || (at.map(Into::into), Vector3::zeros()),
            |link| self.tree.moving_point(positions, &speeds.joints, link, at),
        );
        let speed = speed + cross(&speeds.turning, &point);
        let turn = pose.matrix::<S>();
        (
            pose.place + out(&turn, &point),
            speeds.moving + out(&turn, &speed),
        )
    }

    /// How a point of a link speeds up in the axes of the room, if the robot speeds up like this.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn speeding_point<T: Number<S>>(
        &self,
        state: &State<T, N>,
        accelerations: &Whole<T, N>,
        link: Option<usize>,
        at: &Vector3<S>,
    ) -> Vector3<T> {
        let speeds = &state.speeds;
        let point = link.map_or_else(
            || [at.map(Into::into), Vector3::zeros(), Vector3::zeros()],
            |link| {
                let (q, v, a) = (&state.positions, &speeds.joints, &accelerations.joints);
                self.tree.speeding_point(q, v, a, link, at)
            },
        );
        let [_, _, change] = carried(&point, &speeds.turning, &accelerations.turning);
        accelerations.moving + out(&state.pose.matrix::<S>(), &change)
    }

    /// What a force at a point of a link does to the whole robot, such as the ground below a foot. The force is in the axes of the room, in N.
    ///
    /// Add it to the other [forces](Self::accelerations).
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn push<T: Number<S>>(
        &self,
        state: &State<T, N>,
        link: Option<usize>,
        at: &Vector3<S>,
        force: &Vector3<T>,
    ) -> Whole<T, N> {
        let own = back(&state.pose.matrix::<S>(), force);
        let (joints, turning) = link.map_or_else(
            || (SVector::zeros(), cross(&at.map(Into::into), &own)),
            |link| {
                let (joints, load) = self.tree.pushed(&state.positions, link, at, &own);
                (joints, load.moment)
            },
        );
        Whole {
            moving: *force,
            turning,
            joints,
        }
    }

    /// What a moment on a link does to the whole robot, such as from somebody who twists its hand. The moment is in the axes of the room, in N m.
    ///
    /// The other way round, each number says how fast the link turns about that axis for each way to move.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn twist<T: Number<S>>(
        &self,
        state: &State<T, N>,
        link: Option<usize>,
        moment: &Vector3<T>,
    ) -> Whole<T, N> {
        let own = back(&state.pose.matrix::<S>(), moment);
        let joints = link.map_or_else(SVector::zeros, |link| {
            let load = |turn: &Matrix3<T>| Load {
                force: Vector3::zeros(),
                moment: back(turn, &own),
            };
            self.tree.loaded(&state.positions, link, load).0
        });
        Whole {
            moving: Vector3::zeros(),
            turning: own,
            joints,
        }
    }

    /// How a link is turned: from its own axes to those of the room. `None` is the base.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn turn(&self, state: &State<S, N>, link: Option<usize>) -> UnitQuaternion<S> {
        link.map_or(state.pose.turn, |link| {
            let turn = self.tree.turn(&state.positions, link);
            state.pose.turn * UnitQuaternion::from_rotation_matrix(&turn)
        })
    }

    /// How fast a link turns, and how that changes if the robot speeds up like this, both in the axes of the room.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn turning(
        &self,
        state: &State<S, N>,
        accelerations: &Whole<S, N>,
        link: Option<usize>,
    ) -> [Vector3<S>; 2] {
        let speeds = &state.speeds;
        let [turning, change] = link.map_or_else(
            || [Vector3::zeros(); 2],
            |link| {
                let (q, v, a) = (&state.positions, &speeds.joints, &accelerations.joints);
                self.tree.turning(q, v, a, link)
            },
        );
        let change = accelerations.turning + change + speeds.turning.cross(&turning);
        [speeds.turning + turning, change].map(|x| state.pose.turn * x)
    }

    /// How the center of mass moves along each axis of the room for each way in which the robot can move.
    pub fn center_moves(&self, state: &State<S, N>) -> [Whole<S, N>; 3] {
        let mass = self.mass(state);
        let share = S::one() / mass.base[(0, 0)];
        core::array::from_fn(|axis| Whole {
            moving: Vector3::ith(axis, S::one()),
            turning: Vector3::from_fn(|i, _| mass.base[(axis, 3 + i)] * share),
            joints: mass.coupling.row(axis).transpose() * share,
        })
    }

    /// How the robot turns about its center of mass, along each axis of the room, for each way in which it can move, in kg m²/s. (The angular part of the centroidal momentum matrix.) And how that changes if nothing speeds up, in N m.
    ///
    /// Multiplied with the speeds, that is the second part of the [`momentum`](Self::momentum). Multiplied with accelerations, and with the second answer added, it is how fast that changes.
    pub fn center_turns(&self, state: &State<S, N>) -> ([Whole<S, N>; 3], Vector3<S>) {
        let mass = self.mass(state);
        let turn = state.pose.matrix::<S>();
        let away = self.center_of_mass(state) - state.pose.place;
        let turns = core::array::from_fn(|axis| {
            // What turns it about its center turns it about its base, without what only moves the center.
            let about = turn.row(axis);
            let aside = Vector3::ith(axis, S::one()).cross(&away);
            let of = |base: &dyn Fn(usize) -> S| {
                let turned = about[0] * base(3) + about[1] * base(4) + about[2] * base(5);
                turned - (aside[0] * base(0) + aside[1] * base(1) + aside[2] * base(2))
            };
            Whole {
                moving: Vector3::from_fn(|i, _| of(&|row| mass.base[(row, i)])),
                turning: Vector3::from_fn(|i, _| of(&|row| mass.base[(row, 3 + i)])),
                joints: SVector::from_fn(|i, _| of(&|row| mass.coupling[(row, i)])),
            }
        });
        // Gravity does not turn anything about its center, so it cancels.
        let anyway = self.forces(state, &Whole::zeros());
        (
            turns,
            state.pose.turn * anyway.turning - away.cross(&anyway.moving),
        )
    }

    /// Keeps a [`Posture`](crate::Posture) from falling over: its center of mass stays above the area between some places on the ground, and away from the edge of that by `margin`, in m.
    ///
    /// The places are in the axes of the room, in any order, such as where the corners of its feet stand. z is up. There is one bound for each edge, and `None` for those that are inside.
    ///
    /// They need some area between them. If all are on one line, such as those of a single foot without a width, nothing keeps the center of mass from its ends.
    pub fn balance<const F: usize>(
        &self,
        state: &State<S, N>,
        places: &[Vector3<S>; F],
        margin: S,
    ) -> [Option<Bound<S, N>>; F] {
        let center = self.center_of_mass(state);
        let [ahead, aside, _] = self.center_moves(state);
        // Each comparison of two directions can be off by a few times the rounding, and the search for the next corner makes one for each place.
        let almost = <S as FloatCore>::epsilon() * real((4 * (F + 1)) as f64);
        core::array::from_fn(|i| {
            let from = &places[i];
            // The next corner is the one with all others to the left of the way there. (Jarvis' march.)
            let mut way = None::<Vector3<S>>;
            for (j, to) in places.iter().enumerate() {
                let its = Vector3::new(to.x - from.x, to.y - from.y, S::zero());
                if its.norm_squared() == S::zero() {
                    if j < i {
                        // It is the same place as one before, which has the edge.
                        return None;
                    }
                    continue;
                }
                way = Some(way.map_or(its, |way| {
                    let left = way.x * its.y - way.y * its.x;
                    let is_further = left == S::zero()
                        && way.dot(&its) > S::zero()
                        && its.norm_squared() > way.norm_squared();
                    if left < S::zero() || is_further {
                        its
                    } else {
                        way
                    }
                }));
            }
            let way = way?;
            let is_edge = places.iter().all(|to| {
                let its = Vector3::new(to.x - from.x, to.y - from.y, S::zero());
                let left = way.x * its.y - way.y * its.x;
                // Rounding puts a corner on the line of the edge to either side, such as those of two flat feet side by side. Without some room for that, the edge would get lost.
                let rounding = way.norm() * its.norm() * almost;
                left > rounding || left >= -rounding && way.dot(&its) >= S::zero()
            });
            let inside = Vector3::new(-way.y, way.x, S::zero()).normalize();
            is_edge.then(|| Bound {
                along: Whole::zeros().plus(&ahead, inside.x).plus(&aside, inside.y),
                least: margin - inside.dot(&(center - from)),
            })
        })
    }

    /// How fast a point of a link moves in the room for each way in which the base turns, and for each joint. (If the base moves, it does the same.)
    pub(crate) fn reach(
        &self,
        state: &State<S, N>,
        link: Option<usize>,
        at: &Vector3<S>,
    ) -> (Matrix3<S>, SMatrix<S, 3, N>) {
        let turn = state.pose.matrix::<S>();
        let (point, joints) = link.map_or_else(
            || (*at, SMatrix::zeros()),
            |link| self.tree.reach(&state.positions, link, at),
        );
        (turn * -point.cross_matrix(), turn * joints)
    }

    /// How fast a point of a link moves (rows 0 to 2) and how fast that link turns (3 to 5), both in the axes of the room, for each way in
    /// which the robot can move: first for the base, moving and then turning, and then for the joints.
    ///
    /// The other way round, the transpose of both times a force at that point and a moment is what they do to the base and to the joints.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn jacobian(
        &self,
        state: &State<S, N>,
        link: Option<usize>,
        at: &Vector3<S>,
    ) -> (Matrix6<S>, SMatrix<S, 6, N>) {
        let turn = state.pose.matrix::<S>();
        let (point, own) = link.map_or_else(
            || (*at, SMatrix::zeros()),
            |link| {
                (
                    self.tree.point(&state.positions, link, at),
                    self.tree.jacobian(&state.positions, link, at),
                )
            },
        );
        let mut base = Matrix6::identity();
        base.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(turn * -point.cross_matrix()));
        base.fixed_view_mut::<3, 3>(3, 3).copy_from(&turn);
        let mut joints = SMatrix::<S, 6, N>::zeros();
        for first in [0, 3] {
            let part = turn * own.fixed_rows::<3>(first);
            joints.fixed_rows_mut::<3>(first).copy_from(&part);
        }
        (base, joints)
    }

    /// The mass of all of it.
    pub fn total_mass(&self) -> S {
        let links = self.tree.links().iter();
        links.fold(self.base.mass, |sum, link| sum + link.mass)
    }

    /// The center of mass of the whole robot, in the axes of the room.
    pub fn center_of_mass<T: Number<S>>(&self, state: &State<T, N>) -> Vector3<T> {
        let (rest, mass) = self.tree.weighted_center(&state.positions);
        let own = self.base.center * self.base.mass;
        let center = rest.zip_map(&own, |rest, own| (rest + own) / (mass + self.base.mass));
        state.pose.place + out(&state.pose.matrix::<S>(), &center)
    }

    /// How much it moves as a whole, in kg m/s, and how much it turns about its center of mass, in kg m²/s, both in the axes of the room.
    /// (Centroidal momentum.)
    ///
    /// Only what pushes from outside can change that. No joint can.
    pub fn momentum(&self, state: &State<S, N>) -> [Vector3<S>; 2] {
        let mass = self.mass(state);
        let speeds = &state.speeds;
        let all =
            mass.base * joined(&speeds.moving, &speeds.turning) + mass.coupling * speeds.joints;
        let (moving, about_base) = (first(&all), state.pose.turn * last(&all));
        let away = self.center_of_mass(state) - state.pose.place;
        [moving, about_base - away.cross(&moving)]
    }

    /// The energy of its motion, and that of its height, in J. The latter is 0 if the center of mass is at the origin of the room.
    pub fn energy(&self, state: &State<S, N>) -> [S; 2] {
        let mass = self.mass(state);
        let speeds = &state.speeds;
        let base = joined(&speeds.moving, &speeds.turning);
        let half: S = real(0.5);
        let moving = base.dot(&(mass.base * base)) * half
            + base.dot(&(mass.coupling * speeds.joints))
            + speeds.joints.dot(&(mass.joints * speeds.joints)) * half;
        let (rest, sum) = self.tree.weighted_center::<S>(&state.positions);
        let all = sum + self.base.mass;
        // The mass times the place of its center.
        let weighted =
            state.pose.place * all + state.pose.turn * (rest + self.base.center * self.base.mass);
        [moving, -weighted.dot(&self.tree.gravity)]
    }

    /// Where it is after some seconds with the same forces, for a simulation. (The classic fourth-order Runge-Kutta method.)
    ///
    /// Keep `dt` well below the time in which something happens.
    #[must_use]
    pub fn step<T: Number<S>>(
        &self,
        state: &State<T, N>,
        forces: &Whole<T, N>,
        dt: S,
    ) -> State<T, N> {
        /// How fast everything changes: the quaternion of the base, the joints with the place of the base, and all speeds.
        struct Rates<T: Scalar, const N: usize> {
            turn: Quaternion<T>,
            speeds: Whole<T, N>,
            accelerations: Whole<T, N>,
        }
        let half: S = real(0.5);
        let sum = |a: &Quaternion<T>, b: &Quaternion<T>, factor: S| {
            Quaternion::from(a.coords.zip_map(&b.coords, |a, b| a + b * factor))
        };
        let rates = |state: &State<T, N>| {
            let [x, y, z] = state.speeds.turning.map(|x| x * half).into();
            Rates {
                turn: after::<S, T>(&state.pose.turn, &Quaternion::new(T::zero(), x, y, z)),
                speeds: state.speeds,
                accelerations: self.accelerations(state, forces),
            }
        };
        // From the start on, with these rates.
        let moved = |rates: &Rates<T, N>, dt: S| {
            let add = |x: T, rate: T| x + rate * dt;
            State {
                pose: Pose {
                    place: state.pose.place.zip_map(&rates.speeds.moving, add),
                    turn: whole_turn::<S, T>(&sum(&state.pose.turn, &rates.turn, dt)),
                },
                positions: state.positions.zip_map(&rates.speeds.joints, add),
                speeds: state.speeds.plus(&rates.accelerations, dt),
            }
        };
        let a = rates(state);
        let b = rates(&moved(&a, dt * half));
        let c = rates(&moved(&b, dt * half));
        let d = rates(&moved(&c, dt));
        let (two, sixth) = (real::<S>(2.0), S::one() / real(6.0));
        let mean = |parts: [&Whole<T, N>; 4]| {
            let [a, b, c, d] = parts;
            let sum = a.plus(b, two).plus(c, two).plus(d, S::one());
            Whole::zeros().plus(&sum, sixth)
        };
        let turn = sum(
            &sum(&sum(&a.turn, &b.turn, two), &c.turn, two),
            &d.turn,
            S::one(),
        );
        let all = Rates {
            turn: Quaternion::from(turn.coords.map(|x| x * sixth)),
            speeds: mean([&a.speeds, &b.speeds, &c.speeds, &d.speeds]),
            accelerations: mean([&a, &b, &c, &d].map(|rates| &rates.accelerations)),
        };
        moved(&all, dt)
    }
}

/// A point of a robot that somebody or something holds, for [`Floating::held`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hold<S, T> {
    /// The link that it is on, or `None` for the base.
    pub link: Option<usize>,
    /// Where it is on that link, in its axes, in m.
    pub at: Vector3<S>,
    /// How it speeds up, in the axes of the room, in m/s². 0 for something that rests and should stay so.
    ///
    /// If it still moves at `v`, and a step of a simulation takes `dt`, then `-v / dt` stops it within that step. So a foot can also land like that.
    pub speeding: Vector3<T>,
    /// How much less it speeds up for each N that pushes it, in m/s² per N. With 0, it does exactly what it should.
    ///
    /// Give several points of one link a bit of that, such as 0.001, if they may not all fit together, as when a flat foot lands that is not quite level. Otherwise, the pushes against each other get
    /// as large as it takes.
    pub give: S,
}

/// What [`Floating::held`] finds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Held<T, const N: usize, const F: usize> {
    /// How the robot speeds up.
    pub accelerations: Whole<T, N>,
    /// What pushes each point, in the axes of the room, in N. 0 for one that is not held.
    pub pushes: [Vector3<T>; F],
}

/// How a point moves if the robot moves like that, from what [`Floating::reach`] says about it.
fn follow<S: Real, T: Number<S>, const N: usize>(
    (by_turning, by_joints): &(Matrix3<S>, SMatrix<S, 3, N>),
    whole: &Whole<T, N>,
) -> Vector3<T> {
    Vector3::from_fn(|i, _| {
        let turned = (0..3).fold(whole.moving[i], |sum, j| {
            sum + whole.turning[j] * by_turning[(i, j)]
        });
        (0..N).fold(turned, |sum, j| sum + whole.joints[j] * by_joints[(i, j)])
    })
}

/// How a robot with a free base answers to forces in one state. From [`Floating::response`].
#[derive(Clone, Copy, Debug)]
pub struct FloatingResponse<S, const N: usize> {
    /// What it takes to keep all speeds as they are.
    rest: Whole<S, N>,
    mass: WholeFactors<S, N>,
}

/// A [`WholeMass`], to solve with.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WholeFactors<S, const N: usize> {
    /// How heavy the base is if the joints follow freely. (A Schur complement, or articulated inertia.)
    base: Factors<S, 6>,
    coupling: SMatrix<S, 6, N>,
    joints: Factors<S, N>,
    /// How the joints follow the base.
    follow: SMatrix<S, N, 6>,
}

impl<S: Real, const N: usize> WholeMass<S, N> {
    pub(crate) fn factors(&self) -> WholeFactors<S, N> {
        let Self {
            base,
            coupling,
            joints,
        } = self;
        let joints = Factors::of::<S>(joints);
        // How the joints would follow if only the base were pushed.
        let mut follow = SMatrix::<S, N, 6>::zeros();
        for i in 0..6 {
            let column = joints.solve(&coupling.row(i).transpose());
            follow.set_column(i, &column);
        }
        WholeFactors {
            base: Factors::of::<S>(&(base - coupling * follow)),
            coupling: *coupling,
            joints,
            follow,
        }
    }
}

impl<S: Real, const N: usize> FloatingResponse<S, N> {
    /// The same as [`Floating::accelerations`], also for forces that carry slopes.
    pub fn accelerations<T: Number<S>>(&self, forces: &Whole<T, N>) -> Whole<T, N> {
        let less = |force: T, rest: S| force - rest;
        self.more(&Whole {
            moving: forces.moving.zip_map(&self.rest.moving, less),
            turning: forces.turning.zip_map(&self.rest.turning, less),
            joints: forces.joints.zip_map(&self.rest.joints, less),
        })
    }

    /// How much more it speeds up with these forces on top of others.
    pub fn more<T: Number<S>>(&self, forces: &Whole<T, N>) -> Whole<T, N> {
        self.mass.solve(forces)
    }
}

impl<S: Real, const N: usize> WholeFactors<S, N> {
    /// How it speeds up with these forces.
    pub(crate) fn solve<T: Number<S>>(&self, forces: &Whole<T, N>) -> Whole<T, N> {
        // The joints alone, as if the base were held.
        let alone = self.joints.solve(&forces.joints);
        let base = SVector::<T, 6>::from_fn(|i, _| {
            let left = if i < 3 {
                forces.moving[i]
            } else {
                forces.turning[i - 3]
            };
            (0..N).fold(left, |left, j| left - alone[j] * self.coupling[(i, j)])
        });
        let base = self.base.solve(&base);
        Whole {
            moving: Vector3::from_fn(|i, _| base[i]),
            turning: Vector3::from_fn(|i, _| base[i + 3]),
            joints: SVector::from_fn(|j, _| {
                (0..6).fold(alone[j], |left, i| left - base[i] * self.follow[(j, i)])
            }),
        }
    }
}

pub(crate) fn joined<S: Real>(first: &Vector3<S>, last: &Vector3<S>) -> SVector<S, 6> {
    SVector::from_fn(|i, _| if i < 3 { first[i] } else { last[i - 3] })
}

pub(crate) fn first<S: Real>(x: &SVector<S, 6>) -> Vector3<S> {
    x.fixed_rows::<3>(0).into_owned()
}

pub(crate) fn last<S: Real>(x: &SVector<S, 6>) -> Vector3<S> {
    x.fixed_rows::<3>(3).into_owned()
}
