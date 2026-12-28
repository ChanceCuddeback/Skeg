//! Robots whose base is free: what walks, flies, swims or falls.

use core::ops::Add;

use skeg::{
    manifold::Manifold,
    nalgebra::{
        Matrix3, Matrix6, Quaternion, SMatrix, SVector, Scalar, UnitQuaternion, Vector3,
        try_convert,
    },
    optimize::Number,
    real::{Real, all_finite, real},
};

use crate::{
    BadTree, Link, Pose, Tree,
    dynamics::{Body, Load, Motion},
    link::is_of_a_body,
    places::carried,
    small::Factors,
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

impl<S: Real, const N: usize> Whole<S, N> {
    /// Nothing at all.
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            moving: Vector3::zeros(),
            turning: Vector3::zeros(),
            joints: SVector::zeros(),
        }
    }

    /// The same in another precision.
    #[must_use]
    pub fn cast<T: Real>(&self) -> Whole<T, N> {
        let to = |x: S| real::<T>(try_convert(x).unwrap_or(f64::NAN));
        Whole {
            moving: self.moving.map(to),
            turning: self.turning.map(to),
            joints: self.joints.map(to),
        }
    }

    /// `self + other * factor`.
    fn plus(&self, other: &Self, factor: S) -> Self {
        Self {
            moving: self.moving + other.moving * factor,
            turning: self.turning + other.turning * factor,
            joints: self.joints + other.joints * factor,
        }
    }
}

impl<S: Real, const N: usize> Add for Whole<S, N> {
    type Output = Self;

    /// For two motions at once, or for several forces that push together.
    fn add(self, other: Self) -> Self {
        self.plus(&other, S::one())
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
/// - **States carry no slopes yet.** Only [forces](FloatingResponse) do, which is enough for a safety filter, but not for a plan.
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
            && num_traits::float::FloatCore::is_finite(base.mass)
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
    pub fn forces(&self, state: &State<S, N>, accelerations: &Whole<S, N>) -> Whole<S, N> {
        let turn = state.pose.matrix();
        let motion = Motion {
            turning: state.speeds.turning,
            turning_change: accelerations.turning,
            acceleration: turn.tr_mul(&(accelerations.moving - self.tree.gravity)),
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
        let own = Load::of::<S>((*mass, center, inertia), &motion);
        Whole {
            moving: turn * (own.force + rest.force),
            turning: own.moment + rest.moment,
            joints,
        }
    }

    /// How heavy it is in each way in which it can move. (The mass matrix.)
    pub fn mass(&self, state: &State<S, N>) -> WholeMass<S, N> {
        let turn = state.pose.matrix();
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
    pub fn accelerations(&self, state: &State<S, N>, forces: &Whole<S, N>) -> Whole<S, N> {
        self.response(state).accelerations(forces)
    }

    /// What forces do in this state, worked out once for many of them.
    pub fn response(&self, state: &State<S, N>) -> FloatingResponse<S, N> {
        let WholeMass {
            base,
            coupling,
            joints,
        } = self.mass(state);
        let joints = Factors::of::<S>(&joints);
        // How the joints would follow if only the base were pushed.
        let mut follow = SMatrix::<S, N, 6>::zeros();
        for i in 0..6 {
            let column = joints.solve(&coupling.row(i).transpose());
            follow.set_column(i, &column);
        }
        FloatingResponse {
            rest: self.forces(state, &Whole::zeros()),
            base: Factors::of::<S>(&(base - coupling * follow)),
            coupling,
            joints,
            follow,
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
    pub fn point(&self, state: &State<S, N>, link: Option<usize>, at: &Vector3<S>) -> Vector3<S> {
        let point = link.map_or(*at, |link| self.tree.point(&state.positions, link, at));
        state.pose.place + state.pose.turn * point
    }

    /// The same, and how fast it moves.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn moving_point(
        &self,
        state: &State<S, N>,
        link: Option<usize>,
        at: &Vector3<S>,
    ) -> (Vector3<S>, Vector3<S>) {
        let State {
            pose,
            positions,
            speeds,
        } = state;
        let (point, speed) = link.map_or_else(
            || (*at, Vector3::zeros()),
            |link| self.tree.moving_point(positions, &speeds.joints, link, at),
        );
        let speed = speed + speeds.turning.cross(&point);
        (
            pose.place + pose.turn * point,
            speeds.moving + pose.turn * speed,
        )
    }

    /// How a point of a link speeds up in the axes of the room, if the robot speeds up like this.
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn speeding_point(
        &self,
        state: &State<S, N>,
        accelerations: &Whole<S, N>,
        link: Option<usize>,
        at: &Vector3<S>,
    ) -> Vector3<S> {
        let speeds = &state.speeds;
        let point = link.map_or_else(
            || [*at, Vector3::zeros(), Vector3::zeros()],
            |link| {
                let (q, v, a) = (&state.positions, &speeds.joints, &accelerations.joints);
                self.tree.speeding_point(q, v, a, link, at)
            },
        );
        let [_, _, change] = carried(&point, &speeds.turning, &accelerations.turning);
        accelerations.moving + state.pose.turn * change
    }

    /// What a force at a point of a link does to the whole robot, such as the ground below a foot. The force is in the axes of the room, in N.
    ///
    /// Add it to the other [forces](Self::accelerations).
    ///
    /// # Panics
    ///
    /// If there is no such link.
    pub fn push(
        &self,
        state: &State<S, N>,
        link: Option<usize>,
        at: &Vector3<S>,
        force: &Vector3<S>,
    ) -> Whole<S, N> {
        let (base, joints) = self.reach(state, link, at);
        Whole {
            moving: *force,
            turning: base.tr_mul(force),
            joints: joints.tr_mul(force),
        }
    }

    /// How fast a point of a link moves in the room for each way in which the base turns, and for each joint. (If the base moves, it does the same.)
    pub(crate) fn reach(
        &self,
        state: &State<S, N>,
        link: Option<usize>,
        at: &Vector3<S>,
    ) -> (Matrix3<S>, SMatrix<S, 3, N>) {
        let turn = state.pose.matrix();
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
        let turn = state.pose.matrix();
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
    pub fn center_of_mass(&self, state: &State<S, N>) -> Vector3<S> {
        let (rest, mass) = self.tree.weighted_center::<S>(&state.positions);
        let sum = rest + self.base.center * self.base.mass;
        state.pose.place + state.pose.turn * (sum / (mass + self.base.mass))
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
    pub fn step(&self, state: &State<S, N>, forces: &Whole<S, N>, dt: S) -> State<S, N> {
        /// How fast everything changes: the quaternion of the base, the joints with the place of the base, and all speeds.
        struct Rates<S: Scalar, const N: usize> {
            turn: Quaternion<S>,
            speeds: Whole<S, N>,
            accelerations: Whole<S, N>,
        }
        let half: S = real(0.5);
        let rates = |state: &State<S, N>| Rates {
            turn: state.pose.turn.into_inner() * Quaternion::from_imag(state.speeds.turning) * half,
            speeds: state.speeds,
            accelerations: self.accelerations(state, forces),
        };
        // From the start on, with these rates.
        let moved = |rates: &Rates<S, N>, dt: S| State {
            pose: Pose {
                place: state.pose.place + rates.speeds.moving * dt,
                turn: UnitQuaternion::new_normalize(state.pose.turn.into_inner() + rates.turn * dt),
            },
            positions: state.positions + rates.speeds.joints * dt,
            speeds: state.speeds.plus(&rates.accelerations, dt),
        };
        let a = rates(state);
        let b = rates(&moved(&a, dt * half));
        let c = rates(&moved(&b, dt * half));
        let d = rates(&moved(&c, dt));
        let (two, sixth) = (real::<S>(2.0), S::one() / real(6.0));
        let mean = |a: &Whole<S, N>, b: &Whole<S, N>, c: &Whole<S, N>, d: &Whole<S, N>| {
            let sum = a.plus(b, two).plus(c, two).plus(d, S::one());
            Whole::zeros().plus(&sum, sixth)
        };
        let all = Rates {
            turn: (a.turn + (b.turn + c.turn) * two + d.turn) * sixth,
            speeds: mean(&a.speeds, &b.speeds, &c.speeds, &d.speeds),
            accelerations: mean(
                &a.accelerations,
                &b.accelerations,
                &c.accelerations,
                &d.accelerations,
            ),
        };
        moved(&all, dt)
    }
}

/// How a robot with a free base answers to forces in one state. From [`Floating::response`].
#[derive(Clone, Copy, Debug)]
pub struct FloatingResponse<S, const N: usize> {
    /// What it takes to keep all speeds as they are.
    rest: Whole<S, N>,
    /// How heavy the base is if the joints follow freely. (A Schur complement, or articulated inertia.)
    base: Factors<S, 6>,
    coupling: SMatrix<S, 6, N>,
    joints: Factors<S, N>,
    /// How the joints follow the base.
    follow: SMatrix<S, N, 6>,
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
