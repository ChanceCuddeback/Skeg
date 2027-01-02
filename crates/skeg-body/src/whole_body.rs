//! Which torques make a robot do what you want while it stands on something?

use num_traits::float::FloatCore;
use skeg::{
    nalgebra::{Matrix3, SMatrix, SVector, Scalar, Vector3},
    optimize::{Status, squares::Squares},
    real::{Real, all_finite, real},
};

use crate::{
    Floating, Motor, State, Whole, WholeMass,
    floating::{first, joined, last},
    small::Factors,
};

/// Feet can push against each other without moving anything, so it takes the smallest pushes that do the job. This is how much a push of `mass · 1 m/s²`
/// counts, compared to 1 m/s² of the base. With less, rounding in `f32` would decide, and pushes would jump by many N from step to step.
const TINY: f64 = 0.05;
/// How soon a foot that stands stops if it still moves, such as a flat one that tips, in 1/s.
const HOLD: f64 = 50.0;
/// How soon a joint slows down before its end, in 1/s: from about `speed / BRAKE` before it.
const BRAKE: f64 = 50.0;

/// Where a robot can stand or hold on, such as the tip of a leg. It can push there, but not turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foot<S> {
    /// The link that it is on, or `None` for the base.
    pub link: Option<usize>,
    /// Where it is on that link, in its axes, in m.
    pub at: Vector3<S>,
    /// How much it can push sideways for each N that it pushes against the ground. Say less than you measured. (The friction coefficient.)
    pub friction: S,
    /// The most that it may push against the ground, in N. Can be `∞`.
    pub strongest: S,
}

/// What a foot should do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Step<S> {
    /// It stands, so it does not speed up. The ground can push it away in this direction (in the axes of the room, with a length of 1), and
    /// sideways as far as friction goes. It cannot pull.
    Stands(Vector3<S>),
    /// It is in the air, and should speed up like this in the axes of the room, in m/s².
    Swings(Vector3<S>),
}

/// How a robot should speed up. It gets as close to that as it can.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aim<S, const N: usize, const F: usize> {
    /// The base and the joints. What the feet do is more important, so usually, not all of the joints can have what they want.
    pub accelerations: Whole<S, N>,
    /// What each foot does.
    pub feet: [Step<S>; F],
}

/// How bad it is to be off by 1 m/s² or 1 rad/s². Twice as much counts four times.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weights<S> {
    /// For how the base moves, along each axis of the room. If not everything is possible, a robot should rather drift to the side than fall down, so up
    /// should count more.
    pub moving: Vector3<S>,
    /// For how the base turns.
    pub turning: S,
    /// For each joint. A little is enough to choose among all ways that are as good.
    pub joints: S,
    /// For each foot. Much, so that no foot slides.
    pub feet: S,
}

/// Something that must not happen, whatever the aim is: a direction in which the robot has to speed up at least this much.
///
/// All ways to move get multiplied with `along` and added up. That should be at least `least`.
///
/// [`Limbs`](crate::Limbs) makes such bounds, so that the robot does not hit itself. You can also make your own, such as for a hand that has to stay above a table: [`Floating::push`] with a
/// force of 1 N upwards says how each motion raises the hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bound<S, const N: usize> {
    /// How much each way to move counts.
    pub along: Whole<S, N>,
    /// The least that is fine.
    pub least: S,
}

/// Something that should happen: a direction in which the robot should move by some amount, or as close to that as it can.
///
/// All ways to move get multiplied with `along` and added up. That should be `by`. For [`WholeBody::step_towards`], ways to move are accelerations, and for a [`Posture`](crate::Posture), they are
/// steps.
///
/// [`Reach`](crate::Reach) makes such pulls for a hand. You can also make your own from whatever is in proportion to how the robot moves, such as [`Floating::center_moves`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pull<S, const N: usize> {
    /// How much each way to move counts.
    pub along: Whole<S, N>,
    /// How much it should be.
    pub by: S,
    /// How bad it is to be off by 1. Twice as much counts four times.
    pub weight: S,
}

/// What to do now. From [`WholeBody::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effort<S, const N: usize, const F: usize> {
    /// For the motors. Always within their limits.
    pub torques: SVector<S, N>,
    /// What the ground should do to each foot, in the axes of the room, in N. Within the friction cone, up to rounding.
    pub pushes: [Vector3<S>; F],
    /// How the robot speeds up then. If this is far from the aim, the aim was too much.
    pub accelerations: Whole<S, N>,
    /// Whether this is the best that there is. If not, rounding was in the way, and some limits of the feet may not be kept.
    pub is_best: bool,
    /// How many times the search met or left a limit. Each one takes some time.
    pub rounds: u32,
}

/// Finds the torques with which a robot gets closest to an [`Aim`], in one step and for one state. (Whole-body control, by a quadratic
/// program.)
///
/// It knows how heavy everything is, how strong each motor is, and that feet can push but not pull, and slide if they push too much sideways.
///
/// `N` is the number of joints and `F` that of the feet. The others follow from these: `U = N + 3 * F`, `K = 3 * F + 6` and `C = 2 * N + 5 * F`.
///
/// # How it works
///
/// It chooses how the joints speed up, and how each foot pushes. The base has no motor, so how that speeds up follows, and so do the torques. All
/// of that is in proportion to these `U` numbers, so finding the best ones is a problem for [`Squares`]. The laws of motion always hold, and only the aim gives
/// way.
///
/// Instead of a round friction cone, it uses one with four sides that fits into it. So in some directions, it pushes sideways a bit less than it could.
#[derive(Clone, Copy, Debug, PartialEq)]
#[doc(alias = "WBC")]
#[doc(alias = "operational space control")]
pub struct WholeBody<
    S: Scalar,
    const N: usize,
    const F: usize,
    const U: usize,
    const K: usize,
    const C: usize,
> {
    robot: Floating<S, N>,
    feet: [Foot<S>; F],
    strongest: SVector<S, N>,
    motors: Option<[Motor<S>; N]>,
    low: SVector<S, N>,
    high: SVector<S, N>,
    weights: Weights<S>,
    /// The weight of each joint.
    each: SVector<S, N>,
    /// Along which axes the center of mass counts instead of the base.
    of_center: [bool; 3],
    /// What pushes the robot besides the ground.
    others: Whole<S, N>,
}

impl<S: Real, const N: usize, const F: usize, const U: usize, const K: usize, const C: usize>
    WholeBody<S, N, F, U, K, C>
{
    /// `strongest` is the most that each motor can do, in both directions.
    ///
    /// # Panics
    ///
    /// If a limit or friction is not above 0, or if friction is not finite.
    #[must_use]
    pub fn new(robot: Floating<S, N>, feet: [Foot<S>; F], strongest: SVector<S, N>) -> Self {
        const {
            assert!(
                U == N + 3 * F,
                "U is one number for each joint and 3 for each foot"
            );
            assert!(
                K == 3 * F + 6,
                "K is 3 numbers for each foot and 6 for the base"
            );
            assert!(
                C == 2 * N + 5 * F,
                "C is two limits for each joint and 5 for each foot"
            );
        };
        let is_fine = |foot: &Foot<S>| {
            foot.strongest > S::zero()
                && foot.friction > S::zero()
                && FloatCore::is_finite(foot.friction)
        };
        assert!(
            strongest.iter().all(|x| *x > S::zero()) && feet.iter().all(is_fine),
            "limits and friction must be above 0"
        );
        Self {
            robot,
            feet,
            strongest,
            motors: None,
            low: SVector::repeat(-<S as FloatCore>::infinity()),
            high: SVector::repeat(<S as FloatCore>::infinity()),
            weights: Weights {
                moving: Vector3::repeat(S::one()),
                turning: S::one(),
                joints: real(0.01),
                feet: real(10.0),
            },
            each: SVector::repeat(real(0.01)),
            of_center: [false; 3],
            others: Whole::zeros(),
        }
    }

    /// Other weights. At first, they are 1 for the base, 0.01 for the joints and 10 for the feet.
    ///
    /// # Panics
    ///
    /// If one is not finite and above 0.
    #[must_use]
    pub fn with_weights(mut self, weights: Weights<S>) -> Self {
        let Weights {
            moving,
            turning,
            joints,
            feet,
        } = weights;
        assert!(
            [turning, joints, feet]
                .iter()
                .chain(&moving)
                .all(|x| FloatCore::is_finite(*x) && *x > S::zero()),
            "a weight must be finite and above 0"
        );
        self.weights = weights;
        self.each = SVector::repeat(joints);
        self
    }

    /// Another weight for each joint, instead of the same one for all. So arms can stay where they are while legs do what a jump needs. Call it after [`with_weights`](Self::with_weights).
    ///
    /// # Panics
    ///
    /// If one is not finite and above 0.
    #[must_use]
    pub fn with_joints(mut self, weights: SVector<S, N>) -> Self {
        assert!(
            weights
                .iter()
                .all(|x| FloatCore::is_finite(*x) && *x > S::zero()),
            "a weight must be finite and above 0"
        );
        self.each = weights;
        self
    }

    /// What its motors can do at each speed. Then it never asks one for more than it has just now, and lets other joints and other feet help instead.
    ///
    /// Without that, it believes that they are always as strong as in [`new`](Self::new). They are never stronger than that with this either.
    #[must_use]
    pub const fn with_motors(mut self, motors: [Motor<S>; N]) -> Self {
        self.motors = Some(motors);
        self
    }

    /// The lowest and the highest torque of a motor while its joint moves with this speed.
    fn range(&self, i: usize, speed: S) -> [S; 2] {
        let most = self.strongest[i];
        self.motors.map_or([-most, most], |motors| {
            let [low, high] = motors[i].range(speed);
            [FloatCore::max(low, -most), FloatCore::min(high, most)]
        })
    }

    /// The joints have ends. It never lets one move towards its end faster than it can still slow down gently, and brings it back if it is beyond.
    ///
    /// Without that, a knee can become straight and bend the wrong way. If the motors are too weak for it, it does what it can.
    ///
    /// # Panics
    ///
    /// If a lower end is not below the upper one.
    #[must_use]
    pub fn with_ends(mut self, low: SVector<S, N>, high: SVector<S, N>) -> Self {
        assert!(
            low.iter().zip(&high).all(|(low, high)| low < high),
            "the lower end must be below the upper one"
        );
        (self.low, self.high) = (low, high);
        self
    }

    /// Along which axes of the room [`Aim::accelerations`]`.moving` is about the center of mass of the whole robot, instead of its base.
    ///
    /// For the balance, only the center of mass matters. If most of the mass is in the base, that is almost the same. But a humanoid has half of it in its arms and legs, so choose the center for
    /// the two axes along the ground. For its height, the base is better, or it would bob up and down with each leg that it lifts.
    #[must_use]
    pub const fn with_center(mut self, along: [bool; 3]) -> Self {
        self.of_center = along;
        self
    }

    /// The ground is not as slippery everywhere. This is how much each foot can push sideways from now on, as in [`Foot::friction`].
    ///
    /// Something that is not finite and above 0 does not count, and leaves that foot as it is.
    pub fn believe(&mut self, friction: &[S; F]) {
        for (foot, friction) in self.feet.iter_mut().zip(friction) {
            if FloatCore::is_finite(*friction) && *friction > S::zero() {
                foot.friction = *friction;
            }
        }
    }

    /// Something else pushes the robot from now on, such as a box that it holds between its hands, and it reckons with that. At first, nothing does.
    ///
    /// Add up what [`Floating::push`] says for each push. It is also the way to press against something: if a wall should push a hand with 30 N, the hand has to press with 30 N. Something that is not finite does not count, and
    /// changes nothing.
    pub fn reckon(&mut self, others: &Whole<S, N>) {
        if all_finite(&others.moving) && all_finite(&others.turning) && all_finite(&others.joints) {
            self.others = *others;
        }
    }

    /// The most that it asks from each motor, as in [`new`](Self::new).
    pub const fn strongest(&self) -> &SVector<S, N> {
        &self.strongest
    }

    /// The robot that it knows.
    pub const fn robot(&self) -> &Floating<S, N> {
        &self.robot
    }

    /// The best torques. `None` if a number makes no sense.
    #[must_use]
    pub fn step(&self, state: &State<S, N>, aim: &Aim<S, N, F>) -> Option<Effort<S, N, F>> {
        self.step_within::<0, C>(state, aim, &[])
    }

    /// The same, but within some more bounds. `P` is how many, and `D = C + P`.
    ///
    /// The motors and the ground come first. If a bound is not possible with these, it gives way as little as possible, like the end of a joint.
    #[must_use]
    pub fn step_within<const P: usize, const D: usize>(
        &self,
        state: &State<S, N>,
        aim: &Aim<S, N, F>,
        bounds: &[Option<Bound<S, N>>; P],
    ) -> Option<Effort<S, N, F>> {
        self.step_towards::<0, K, P, D>(state, aim, &[], bounds)
    }

    /// The same, but some more things should happen, such as that a hand goes somewhere. `R` is how many, and `J = K + R`.
    ///
    /// They compete with the [`Aim`], as their weights and [its own](Weights) say. The joints in it usually pull an arm back to where it rests, but that has little weight.
    #[must_use]
    pub fn step_towards<const R: usize, const J: usize, const P: usize, const D: usize>(
        &self,
        state: &State<S, N>,
        aim: &Aim<S, N, F>,
        pulls: &[Option<Pull<S, N>>; R],
        bounds: &[Option<Bound<S, N>>; P],
    ) -> Option<Effort<S, N, F>> {
        const {
            assert!(J == K + R, "J is one number more than K for each pull");
            assert!(D == C + P, "D is one limit more than C for each bound");
        };
        let WholeMass {
            base,
            coupling,
            joints: mass,
        } = self.robot.mass(state);
        let mut rest = self.robot.forces(state, &Whole::zeros());
        rest.moving -= self.others.moving;
        rest.turning -= self.others.turning;
        rest.joints -= self.others.joints;
        let wanted = &aim.accelerations;
        // Pushes are easier to compare if they say how much they speed up the whole robot, so each is a number times its mass.
        let share = base[(0, 0)];
        // All in one place, because copies of matrices take time.
        let mut problem = Squares {
            effect: SMatrix::<S, J, U>::zeros(),
            demand: SVector::zeros(),
            pull: SVector::from_fn(|i, _| {
                if i < N {
                    self.each[i]
                } else {
                    self.weights.joints
                }
            }),
            preferred: SVector::from_fn(|i, _| if i < N { wanted.joints[i] } else { S::zero() }),
            limited: SMatrix::<S, U, D>::zeros(),
            low: SVector::repeat(-<S as FloatCore>::infinity()),
            high: SVector::zeros(),
            // Only an end of a joint or a bound may give way, because all the others can always be kept. It is worth about as much as a foot.
            prices: SVector::from_fn(|i, _| {
                if i >= N && i < 2 * N || i >= C {
                    self.weights.feet * self.weights.feet
                } else {
                    <S as FloatCore>::infinity()
                }
            }),
        };

        // What moves the base: the joints that swing, and the feet.
        let mut speeding = SMatrix::<S, 6, U>::zeros();
        speeding.fixed_columns_mut::<N>(0).copy_from(&-coupling);
        let mut feet = [Contact::<S, N>::nowhere(); F];
        for (f, contact) in feet.iter_mut().enumerate() {
            let foot = &self.feet[f];
            (contact.by_turning, contact.by_joints) = self.robot.reach(state, foot.link, &foot.at);
            if let Step::Stands(up) = aim.feet[f] {
                contact.grip = grip(&up, foot.friction) * share;
                let mut on_base = speeding.fixed_columns_mut::<3>(N + 3 * f);
                on_base.fixed_rows_mut::<3>(0).copy_from(&contact.grip);
                on_base
                    .fixed_rows_mut::<3>(3)
                    .copy_from(&contact.by_turning.tr_mul(&contact.grip));
            }
        }
        // How the base speeds up for each of the numbers, and anyway.
        let factors = Factors::of::<S>(&base);
        for i in 0..U {
            let column = factors.solve(&speeding.column(i).into_owned());
            speeding.set_column(i, &column);
        }
        let anyway = -factors.solve(&joined(&rest.moving, &rest.turning));

        self.ask(&mut problem, state, aim, &feet, &speeding, &anyway);
        // What the motors have to do for each of the numbers, and anyway.
        let idle = coupling.tr_mul(&anyway) + rest.joints;
        let mut limited = problem.limited.fixed_columns_mut::<N>(0);
        limited.gemm_tr(S::one(), &speeding, &coupling, S::zero());
        let mut own = limited.fixed_rows_mut::<N>(0);
        own += mass;
        for (
            f,
            Contact {
                by_joints, grip, ..
            },
        ) in feet.iter().enumerate()
        {
            let mut feet = limited.fixed_rows_mut::<3>(N + 3 * f);
            feet.gemm_tr(-S::one(), grip, by_joints, S::one());
        }
        for i in 0..N {
            let [low, high] = self.range(i, state.speeds.joints[i]);
            (problem.low[i], problem.high[i]) = (low - idle[i], high - idle[i]);
        }
        // At its end, a joint must not go on. Before that, it may, as long as a spring and a damper that end there would let it. (An exponential control barrier function.)
        for i in 0..N {
            let brake: S = real(BRAKE);
            let slower = -state.speeds.joints[i] * brake * real(2.0);
            let to = |end: S| slower + (end - state.positions[i]) * brake * brake;
            problem.limited[(i, N + i)] = S::one();
            (problem.low[N + i], problem.high[N + i]) = (to(self.low[i]), to(self.high[i]));
        }
        for (f, foot) in self.feet.iter().enumerate() {
            limit_foot(&mut problem.limited, 2 * N + 5 * f, N + 3 * f);
            problem.high[2 * N + 5 * f + 4] = foot.strongest / share;
            // Sideways numbers count in terms of friction. Without that, feet that hold well would push hard against each other for nothing.
            let tiny = self.weights.moving.amax() * real(TINY);
            let pull = Vector3::new(foot.friction, foot.friction, S::one()) * tiny;
            problem.pull.fixed_rows_mut::<3>(N + 3 * f).copy_from(&pull);
        }

        // How much of a direction there is for each of the numbers, and anyway. How the base speeds up follows from the numbers.
        let seen = |along: &Whole<S, N>| {
            let on_base = joined(&along.moving, &along.turning);
            let mut column = speeding.tr_mul(&on_base);
            let mut own = column.fixed_rows_mut::<N>(0);
            own += along.joints;
            (column, on_base.dot(&anyway))
        };
        for (p, bound) in bounds.iter().enumerate() {
            problem.high[C + p] = <S as FloatCore>::infinity();
            if let Some(Bound { along, least }) = bound {
                let (column, already) = seen(along);
                problem.limited.set_column(C + p, &column);
                problem.low[C + p] = *least - already;
            }
        }
        for (r, pull) in pulls.iter().enumerate() {
            if let Some(Pull { along, by, weight }) = pull {
                let (column, already) = seen(along);
                let row = (column * *weight).transpose();
                problem.effect.set_row(K + r, &row);
                problem.demand[K + r] = (*by - already) * *weight;
            }
        }

        let best = problem.solve_in_place()?;
        let joints = best.x.fixed_rows::<N>(0).into_owned();
        let of_base = speeding * best.x + anyway;
        let mut torques = mass * joints + coupling.tr_mul(&of_base) + rest.joints;
        let pushes = core::array::from_fn(|f| feet[f].grip * best.x.fixed_rows::<3>(N + 3 * f));
        for (contact, push) in feet.iter().zip(&pushes) {
            torques -= contact.by_joints.tr_mul(push);
        }
        Some(Effort {
            // Exactly, without what rounding left.
            torques: SVector::from_fn(|i, _| {
                let [low, high] = self.range(i, state.speeds.joints[i]);
                FloatCore::max(FloatCore::min(torques[i], high), low)
            }),
            pushes,
            accelerations: Whole {
                moving: first(&of_base),
                turning: last(&of_base),
                joints,
            },
            is_best: best.status == Status::Solved,
            rounds: best.rounds,
        })
    }

    /// What we want beyond what happens anyway, and what each number does for that.
    fn ask<const J: usize, const D: usize>(
        &self,
        problem: &mut Squares<S, U, J, D>,
        state: &State<S, N>,
        aim: &Aim<S, N, F>,
        feet: &[Contact<S, N>; F],
        speeding: &SMatrix<S, 6, U>,
        anyway: &SVector<S, 6>,
    ) {
        let Squares { effect, demand, .. } = problem;
        let weights = &self.weights;
        let alone = Whole {
            moving: first(anyway),
            turning: last(anyway),
            joints: SVector::zeros(),
        };
        for (f, (foot, contact)) in self.feet.iter().zip(feet).enumerate() {
            let wanted = match aim.feet[f] {
                Step::Stands(_) => {
                    let (_, speed) = self.robot.moving_point(state, foot.link, &foot.at);
                    speed * -real::<S>(HOLD)
                }
                Step::Swings(wanted) => wanted,
            };
            let missing = wanted
                - self
                    .robot
                    .speeding_point(state, &alone, foot.link, &foot.at);
            demand
                .fixed_rows_mut::<3>(3 * f)
                .copy_from(&(missing * weights.feet));
            let mut rows = effect.fixed_rows_mut::<3>(3 * f);
            rows.copy_from(&speeding.fixed_rows::<3>(0));
            let turning = speeding.fixed_rows::<3>(3);
            rows.gemm(weights.feet, &contact.by_turning, &turning, weights.feet);
            let mut rows = rows.fixed_columns_mut::<N>(0);
            rows += contact.by_joints * weights.feet;
        }
        let wanted = &aim.accelerations;
        let parts = [
            (0, weights.moving, wanted.moving - alone.moving),
            (
                3,
                Vector3::repeat(weights.turning),
                wanted.turning - alone.turning,
            ),
        ];
        for (row, weight, missing) in parts {
            demand
                .fixed_rows_mut::<3>(3 * F + row)
                .copy_from(&missing.component_mul(&weight));
            let mut rows = effect.fixed_rows_mut::<3>(3 * F + row);
            rows.copy_from(&speeding.fixed_rows::<3>(row));
            for mut column in rows.column_iter_mut() {
                column.component_mul_assign(&weight);
            }
        }
        // Only gravity and the ground move the center of mass, whatever the joints do.
        let (gravity, share) = (self.robot.tree().gravity(), self.robot.total_mass());
        for axis in (0..3).filter(|axis| self.of_center[*axis]) {
            let (row, weight) = (3 * F + axis, weights.moving[axis]);
            demand[row] = (wanted.moving[axis] - gravity[axis]) * weight;
            effect.row_mut(row).fill(S::zero());
            for (f, contact) in feet.iter().enumerate() {
                for i in 0..3 {
                    effect[(row, N + 3 * f + i)] = contact.grip[(axis, i)] / share * weight;
                }
            }
        }
    }
}

/// A foot in one state.
#[derive(Clone, Copy)]
struct Contact<S, const N: usize> {
    /// How it moves for each way in which the base can turn, and for each joint.
    by_turning: Matrix3<S>,
    by_joints: SMatrix<S, 3, N>,
    /// How it pushes for each of its three numbers. 0 in the air.
    grip: Matrix3<S>,
}

impl<S: Real, const N: usize> Contact<S, N> {
    fn nowhere() -> Self {
        Self {
            by_turning: Matrix3::zeros(),
            by_joints: SMatrix::zeros(),
            grip: Matrix3::zeros(),
        }
    }
}

/// Sideways less than against the ground, on all four sides, and then what is against the ground.
fn limit_foot<S: Real, const U: usize, const C: usize>(
    limited: &mut SMatrix<S, U, C>,
    limit: usize,
    number: usize,
) {
    let one = S::one();
    for (side, [ahead, aside]) in [[one, one], [one, -one], [-one, one], [-one, -one]]
        .into_iter()
        .enumerate()
    {
        let mut column = limited.fixed_view_mut::<3, 1>(number, limit + side);
        (column[0], column[1], column[2]) = (ahead, aside, -one);
    }
    limited[(number + 2, limit + 4)] = one;
}

/// How a foot pushes, in the axes of the room, for three numbers: ahead, aside and against the ground. The first two count in terms of friction, so
/// if they are 1 and the last one, too, it is just about to slide.
fn grip<S: Real>(up: &Vector3<S>, friction: S) -> Matrix3<S> {
    // Any direction along the ground will do. The one across the axis that is flattest on it is the safest to work out.
    let flattest = Vector3::ith(up.iamin(), S::one());
    let ahead = up.cross(&flattest).normalize() * friction;
    Matrix3::from_columns(&[ahead, up.cross(&ahead), *up])
}
