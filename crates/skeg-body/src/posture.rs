//! How to bend all joints so that hands and feet are where they should be.

use num_traits::float::FloatCore;
use skeg::{
    manifold::Manifold,
    nalgebra::{ComplexField, Matrix3, SMatrix, SVector, Vector3},
    optimize::squares::Squares,
    real::{Real, all_finite, real},
};

use crate::{Base, Bound, Floating, Pose, Pull, State, Tree, Whole};

/// How far a joint or the base goes in one round at most, in rad or m. Further away, nothing is as straight as it looks from here.
const FAR: f64 = 0.5;
/// How much more a bound counts than the largest weight, when it looks for a step.
const PRICE: f64 = 100.0;
/// How much more a broken bound counts than it pushes back, when it judges a step. More than 1, or it could gain something by breaking one. With much more, it could not move along one that bends.
const STRICT: f64 = 2.0;
/// It is more careful by this factor after a step that made things worse, and less careful by the root of it after a good one.
const CARE: f64 = 4.0;
/// Two good steps in a row that each improve things by less than this part mean that it is there. It could go on for long to change how it bends by next to nothing.
const HARDLY: f64 = 1e-4;

/// What is missing in a posture: what should happen, and what must not.
type Wishes<S, const N: usize, const R: usize, const P: usize> =
    ([Option<Pull<S, N>>; R], [Option<Bound<S, N>>; P]);

/// Finds how a robot has to stand so that some parts of it are where they should be. (Inverse kinematics.)
///
/// You say what should be where, with [`Pull`]s, and what must not happen, with [`Bound`]s. Everything that this crate knows about places comes as one of these:
///
/// - [`Reach::steps`](crate::Reach::steps) for a hand or a foot,
/// - [`Limbs::gaps`](crate::Limbs::gaps) so that the robot does not go through itself,
/// - [`Floating::balance`] so that it does not fall over.
///
/// Among all postures that do that, it takes the one that is closest to how the robot rests. If not everything is possible, it finds the best compromise. Ends of joints always hold.
///
/// `U` is `N + 6`.
///
/// ```
/// use skeg::nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector2, Vector3};
/// use skeg_body::{Joint, Link, Pose, Posture, Reach, Tree};
///
/// // An arm that turns on a table, with two rods of 0.5 m.
/// let rod = Link {
///     parent: None,
///     joint: Joint::Hinge,
///     place: Vector3::zeros(),
///     turn: Rotation3::identity(),
///     mass: 1.0,
///     center: Vector3::new(0.25, 0.0, 0.0),
///     inertia: Matrix3::from_diagonal_element(0.02),
///     rotor: 0.0,
/// };
/// let arm = Tree::new([rod, Link { parent: Some(0), place: Vector3::x() * 0.5, ..rod }]).unwrap();
///
/// let hand = Reach {
///     link: Some(1),
///     at: Pose { place: Vector3::x() * 0.5, turn: UnitQuaternion::identity() },
///     weights: [1.0, 0.0], // It does not matter how it is turned.
/// };
/// let goal = Pose { place: Vector3::new(0.5, 0.5, 0.0), turn: UnitQuaternion::identity() };
///
/// // It rests with its elbow to the right, so it should stay there.
/// let posture = Posture::<f64, 2, 8>::of_arm(arm, Vector2::new(-0.2, 0.4));
/// let found = posture
///     .find::<6, 0, 8>(&posture.start(), |robot, state| (hand.steps(robot, state, &goal), []))
///     .unwrap();
/// assert!(found.is_settled && found.off < 1e-5);
/// let quarter = core::f64::consts::FRAC_PI_2;
/// assert!((found.state.positions - Vector2::new(0.0, quarter)).amax() < 1e-4);
/// ```
///
/// # How it works
///
/// It takes everything as straight, finds the best step with [`Squares`], and does the same from there (Gauss-Newton). A step that made things worse was too long, so it tries a shorter one
/// (Levenberg-Marquardt). It needs no heap, and works with `f32`.
///
/// # What it cannot do
///
/// - **It finds the best posture nearby,** and not the best of all. If a hand has to go around something, start from somewhere else.
/// - **It plans no way there.** The robot may not be able to get from here to that posture.
#[derive(Clone, Copy, Debug)]
#[doc(alias = "inverse kinematics")]
#[doc(alias = "IK")]
pub struct Posture<S: Real, const N: usize, const U: usize> {
    robot: Floating<S, N>,
    rest: State<S, N>,
    low: SVector<S, N>,
    high: SVector<S, N>,
    ease: S,
    rounds: u32,
    is_free: bool,
}

/// What [`Posture::find`] found.
#[derive(Clone, Copy, Debug)]
pub struct Found<S: Real, const N: usize> {
    /// How the robot stands. It does not move.
    pub state: State<S, N>,
    /// How far everything together is from where it should be, whatever its weight: the root of the sum of all squares, in m and rad.
    pub off: S,
    /// By how much the worst bound is broken. 0 if all hold.
    pub broken: S,
    /// Whether no small change makes it any better, or only by a hair. If not, it ran out of rounds.
    pub is_settled: bool,
    /// How many steps it tried.
    pub rounds: u32,
}

impl<S: Real, const N: usize, const U: usize> Posture<S, N, U> {
    /// `rest` is how it stands if nothing else matters. The base may go anywhere, so say where with a [`Reach`](crate::Reach) if it matters.
    #[must_use]
    pub fn new(robot: Floating<S, N>, rest: State<S, N>) -> Self {
        const { assert!(U == N + 6, "U is 6 more than the number of joints") };
        Self {
            robot,
            rest: State {
                speeds: Whole::zeros(),
                ..rest
            },
            low: SVector::repeat(-<S as FloatCore>::infinity()),
            high: SVector::repeat(<S as FloatCore>::infinity()),
            ease: real(3e-4),
            rounds: 100,
            is_free: true,
        }
    }

    /// For a robot that is bolted down. The base stays at the origin.
    #[must_use]
    pub fn of_arm(arm: Tree<S, N>, rest: SVector<S, N>) -> Self {
        // It never moves, so it does not matter what it weighs.
        let base = Base {
            mass: S::zero(),
            center: Vector3::zeros(),
            inertia: Matrix3::zeros(),
        };
        let rest = State {
            pose: Pose::origin(),
            positions: rest,
            speeds: Whole::zeros(),
        };
        Self {
            is_free: false,
            ..Self::new(Floating::on(base, arm), rest)
        }
    }

    /// Between which positions each joint can be. They always hold.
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

    /// How bad it is if a joint is 1 rad or 1 m away from where it rests, compared to the weights of all else. It is 0.0003 unless you change it. With more, hands get less close to their goals.
    ///
    /// # Panics
    ///
    /// If it is not finite and above 0.
    #[must_use]
    pub fn with_ease(mut self, ease: S) -> Self {
        assert!(
            FloatCore::is_finite(ease) && ease > S::zero(),
            "it must be finite and above 0"
        );
        self.ease = ease;
        self
    }

    /// The most steps that it tries. It is 100 unless you change it. Usually, it needs 10 to 50.
    #[must_use]
    pub const fn with_rounds(mut self, most: u32) -> Self {
        self.rounds = most;
        self
    }

    /// How it rests. A good place to start from.
    pub const fn start(&self) -> State<S, N> {
        self.rest
    }

    /// Looks for the best posture from `start` on. `wishes` says for each state what is missing: how to move so that all is well, and by how much each bound is broken.
    ///
    /// `R` is the number of pulls and `P` that of bounds, and `D` is `U + P`.
    ///
    /// `None` if a number makes no sense.
    #[must_use]
    pub fn find<const R: usize, const P: usize, const D: usize>(
        &self,
        start: &State<S, N>,
        wishes: impl Fn(
            &Floating<S, N>,
            &State<S, N>,
        ) -> ([Option<Pull<S, N>>; R], [Option<Bound<S, N>>; P]),
    ) -> Option<Found<S, N>> {
        const { assert!(D == U + P, "D is U and one more for each bound") };
        let mut state = State {
            pose: if self.is_free {
                start.pose
            } else {
                self.rest.pose
            },
            speeds: Whole::zeros(),
            positions: start
                .positions
                .zip_zip_map(&self.low, &self.high, |x, low, high| {
                    FloatCore::max(FloatCore::min(x, high), low)
                }),
        };
        let mut now = wishes(&self.robot, &state);
        let (mut price, mut hardly) = (S::zero(), 0);
        let mut caution = S::zero();
        let mut found = Found {
            state,
            off: S::zero(),
            broken: S::zero(),
            is_settled: false,
            rounds: 0,
        };
        let tiny = ComplexField::sqrt(<S as FloatCore>::epsilon());
        while found.rounds < self.rounds && !found.is_settled {
            found.rounds += 1;
            let (step, push) = self.best::<R, P, D>(&state, &now, caution)?;
            price = FloatCore::max(price * real(0.5), push * real(STRICT));
            let cost = self.cost(&state, &now, price);
            let there = State {
                pose: state.pose.plus(&step.fixed_rows::<6>(0).into_owned()),
                positions: (state.positions + step.fixed_rows::<N>(6)).zip_zip_map(
                    &self.low,
                    &self.high,
                    |x, low, high| FloatCore::max(FloatCore::min(x, high), low),
                ),
                speeds: state.speeds,
            };
            let then = wishes(&self.robot, &there);
            let its = self.cost(&there, &then, price);
            // Close to the best one, only rounding is left.
            let noise = (cost + self.ease * self.ease) * <S as FloatCore>::epsilon() * real(100.0);
            let is_small = step.amax() < tiny * real(10.0);
            if its <= cost + noise {
                hardly = if cost - its <= cost * real(HARDLY) {
                    hardly + 1
                } else {
                    0
                };
                // If it was careful, the step may only be small because of that.
                found.is_settled = is_small && caution <= self.ease || hardly > 1;
                (state, now) = (there, then);
                caution /= ComplexField::sqrt(real::<S>(CARE));
                if caution < self.ease * real(0.1) {
                    caution = S::zero();
                }
            } else if is_small && caution <= self.ease {
                found.is_settled = true;
            } else {
                caution = FloatCore::max(caution * real(CARE), self.ease * real(CARE));
            }
        }
        let (pulls, bounds) = &now;
        let missing = pulls.iter().flatten().map(|pull| pull.by * pull.by);
        let broken = bounds.iter().flatten().map(|bound| bound.least);
        found.state = state;
        found.off = ComplexField::sqrt(missing.fold(S::zero(), |sum, x| sum + x));
        found.broken = broken.fold(S::zero(), FloatCore::max);
        let cost = self.cost(&state, &now, price);
        (FloatCore::is_finite(cost) && all_finite(&state.positions)).then_some(found)
    }

    /// How hard a bound pushes back at most.
    fn price<const R: usize>(pulls: &[Option<Pull<S, N>>; R]) -> S {
        let most = pulls.iter().flatten().map(|pull| pull.weight);
        let most = most.fold(S::zero(), FloatCore::max);
        FloatCore::max(most * most, S::one()) * real(PRICE)
    }

    /// How bad a posture is, if this is what a bound costs that is broken by 1.
    fn cost<const R: usize, const P: usize>(
        &self,
        state: &State<S, N>,
        (pulls, bounds): &Wishes<S, N, R, P>,
        price: S,
    ) -> S {
        let square = |x: S| x * x;
        let off = (state.positions - self.rest.positions) * self.ease;
        let missing = pulls
            .iter()
            .flatten()
            .fold(off.norm_squared(), |sum, pull| {
                sum + square(pull.by * pull.weight)
            });
        bounds.iter().flatten().fold(missing, |sum, bound| {
            // `max` would turn NaN into 0.
            if bound.least <= S::zero() {
                sum
            } else {
                sum + bound.least * price * real(2.0)
            }
        })
    }

    /// The best step if everything were straight, and how hard the bounds push back at most. The more caution, the shorter the step.
    fn best<const R: usize, const P: usize, const D: usize>(
        &self,
        state: &State<S, N>,
        (pulls, bounds): &Wishes<S, N, R, P>,
        caution: S,
    ) -> Option<(SVector<S, U>, S)> {
        let far: S = real(FAR);
        let infinity = <S as FloatCore>::infinity();
        let weight = |i: usize| if i < 6 { S::zero() } else { self.ease };
        let mut problem = Squares {
            effect: SMatrix::<S, R, U>::zeros(),
            demand: SVector::zeros(),
            // Nothing says where the base should be, so it stays where it is if nothing else matters.
            pull: SVector::from_fn(|i, _| {
                let own = if i < 6 {
                    self.ease * real(0.1)
                } else {
                    self.ease
                };
                ComplexField::sqrt(own * own + caution * caution)
            }),
            preferred: SVector::zeros(),
            limited: SMatrix::<S, U, D>::zeros(),
            low: SVector::zeros(),
            high: SVector::repeat(infinity),
            prices: SVector::from_fn(|i, _| if i < U { infinity } else { Self::price(pulls) }),
        };
        for i in 0..U {
            problem.limited[(i, i)] = S::one();
            let (low, high) = if i >= 6 {
                let (x, low, high) = (state.positions[i - 6], self.low[i - 6], self.high[i - 6]);
                let home = self.rest.positions[i - 6] - x;
                let share = weight(i) / problem.pull[i];
                problem.preferred[i] = home * share * share;
                (FloatCore::max(low - x, -far), FloatCore::min(high - x, far))
            } else if self.is_free {
                (-far, far)
            } else {
                (S::zero(), S::zero())
            };
            (problem.low[i], problem.high[i]) = (low, high);
        }
        let number = |along: &Whole<S, N>, i: usize| match i {
            0..3 => along.moving[i],
            3..6 => along.turning[i - 3],
            _ => along.joints[i - 6],
        };
        for (r, pull) in pulls.iter().enumerate() {
            let Some(pull) = pull else { continue };
            for i in 0..U {
                problem.effect[(r, i)] = number(&pull.along, i) * pull.weight;
            }
            problem.demand[r] = pull.by * pull.weight;
        }
        for (p, bound) in bounds.iter().enumerate() {
            let Some(bound) = bound else {
                problem.low[U + p] = -infinity;
                continue;
            };
            for i in 0..U {
                problem.limited[(i, U + p)] = number(&bound.along, i);
            }
            problem.low[U + p] = bound.least;
        }
        let best = problem.solve_in_place()?;
        let push = best.pushes.fixed_rows::<P>(U).amax();
        all_finite(&best.x).then_some((best.x, push))
    }
}
