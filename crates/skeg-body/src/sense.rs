//! How a robot knows where it is and how it moves, from what it carries itself.

use num_traits::float::FloatCore;
use skeg::{
    Controller, Elapsed,
    kalman::{Estimate, Offset, Prediction, RootEstimate, Step as Moved},
    manifold::Manifold,
    nalgebra::{
        ComplexField, Matrix1, Matrix3, RealField, SMatrix, SVector, UnitQuaternion, Vector1,
        Vector3,
    },
    real::{Real, all_finite, real},
};

use crate::{Floating, Foot, Joints, Pose, State, Whole, places::carried, pose::turned};

/// A gyroscope and an accelerometer in one place on the base (an IMU), and how good they are.
///
/// Data sheets have the first two noises as densities. Say a bit more, because a robot shakes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inertial<S: Real> {
    /// Where it is on the base, and how it is turned there: from its own axes to those of the base.
    pub pose: Pose<S>,
    /// The noise of the gyroscope, in rad/s per √Hz.
    pub turning_noise: S,
    /// The noise of the accelerometer, in m/s² per √Hz.
    pub acceleration_noise: S,
    /// What the gyroscope may say at most while nothing turns, in rad/s. (Its bias, as one sigma.)
    pub offset: S,
    /// How fast that changes, in rad/s per √s.
    pub drift: S,
}

/// What a robot feels at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Felt<S, const N: usize, const F: usize> {
    /// What the gyroscope says, in its own axes, in rad/s.
    pub turning: Vector3<S>,
    /// What the accelerometer says, in its own axes, in m/s². At rest, that is 9.81 upwards.
    pub acceleration: Vector3<S>,
    /// Where the joints are, and how fast they move.
    pub joints: Joints<S, N>,
    /// Which feet stand on the ground.
    pub standing: [bool; F],
}

/// What somebody sees from outside, or what the robot sees of the room: a camera with a map, motion capture, or satellites.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sight<S> {
    /// Where the origin of the base is, and how far off that may be, in m (one sigma, along each axis). `None` if nobody knows.
    pub place: Option<(Vector3<S>, S)>,
    /// Where the x axis of the base points from above, from that of the room to the left, and how far off that may be, in rad. `None` if nobody knows.
    pub heading: Option<(S, S)>,
}

/// What the filter works out: how the sensor is turned in the room, how fast it moves, and what its gyroscope says at rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moving<S: Real> {
    /// From the axes of the sensor to those of the room.
    pub turn: UnitQuaternion<S>,
    /// Of the sensor, in the axes of the room, in m/s.
    pub speed: Vector3<S>,
    /// What the gyroscope says while nothing turns, in rad/s.
    pub offset: Vector3<S>,
}

/// A step has 9 numbers: how it turns about its own axes, and how the speed and the offset change.
impl<S: Real> Manifold<S, 9> for Moving<S> {
    fn plus(&self, step: &SVector<S, 9>) -> Self {
        Self {
            turn: self.turn * turned(&step.fixed_rows::<3>(0).into_owned()),
            speed: self.speed + step.fixed_rows::<3>(3),
            offset: self.offset + step.fixed_rows::<3>(6),
        }
    }

    fn minus(&self, from: &Self) -> SVector<S, 9> {
        let mut step = SVector::<S, 9>::zeros();
        let poses = [self.turn, from.turn].map(|turn| Pose {
            place: Vector3::zeros(),
            turn,
        });
        let turned: SVector<S, 6> = poses[0].minus(&poses[1]);
        step.fixed_rows_mut::<3>(0)
            .copy_from(&turned.fixed_rows::<3>(3));
        step.fixed_rows_mut::<3>(3)
            .copy_from(&(self.speed - from.speed));
        step.fixed_rows_mut::<3>(6)
            .copy_from(&(self.offset - from.offset));
        step
    }

    fn transport(&self, step: &SVector<S, 9>) -> SMatrix<S, 9, 9> {
        let mut matrix = SMatrix::<S, 9, 9>::identity();
        let back = back(&step.fixed_rows::<3>(0).into_owned());
        matrix.fixed_view_mut::<3, 3>(0, 0).copy_from(&back);
        matrix
    }

    fn carry<const K: usize>(&self, step: &SVector<S, 9>, errors: &mut SMatrix<S, 9, K>) {
        let back = back(&step.fixed_rows::<3>(0).into_owned());
        for mut error in errors.column_iter_mut() {
            let turned = back * error.fixed_rows::<3>(0);
            error.fixed_rows_mut::<3>(0).copy_from(&turned);
        }
    }
}

/// What a [`Sense`] remembers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SenseState<S: Real, const F: usize> {
    /// What it knows about its motion. `None` before the first reading.
    known: Option<RootEstimate<S, 9, Moving<S>>>,
    /// Where the sensor is in the room.
    place: Vector3<S>,
    /// Where each foot stands, if it does.
    holds: [Option<Vector3<S>>; F],
    /// How unsure it is about its place, as a variance in m².
    doubt: S,
    /// By how much its feet corrected its speed in the last step.
    corrected: Vector3<S>,
}

/// Works out the [`State`] of a robot with feet from what it feels itself: a gyroscope, an accelerometer, its joints, and which feet stand. (Leg odometry with an
/// error-state Kalman filter, close to Bloesch and others, 2012.)
///
/// # How it works
///
/// The gyroscope and the accelerometer say how the motion goes on, but small errors add up. A foot that stands does not move, so the leg says how fast the body
/// moves instead. The filter weighs both. That also shows which way is up: if it were wrong about that, gravity would look as if it made the robot faster to one side, and
/// the feet would say that this is not so. With two feet or more, it also finds the offset of the gyroscope.
///
/// Where the robot is follows from where its feet stand.
///
/// # What it cannot know
///
/// - **Where it is in the room, and which way it looks.** It starts at 0 and counts from there, and small errors add up with each step. For the balance, that
///   does not matter. If you need it, tell it with [`see`](Self::see) whenever somebody knows.
/// - **That a foot slides.** It ignores one that is much faster than the noise, but not one that slides slowly.
/// - **How it moves in the air,** for long. It goes on with the accelerometer, and that is good for about a second.
///
/// Start it while the robot stands still.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sense<S: Real, const N: usize, const F: usize> {
    robot: Floating<S, N>,
    feet: [Foot<S>; F],
    inertial: Inertial<S>,
    slip: S,
    radius: S,
    memory: SenseState<S, F>,
}

/// A foot that seems to be faster than so many sigmas slides, or does not stand.
const GATE: f64 = 4.0;
/// How far off the first guess of what is up may be, in rad.
const TILT: f64 = 0.05;
/// How fast its place gets wrong if nobody sees it, in m per √s.
const WANDER: f64 = 0.02;
/// How fast it may be at the start, in m/s.
const START: f64 = 0.05;

impl<S: Real, const N: usize, const F: usize> Sense<S, N, F> {
    /// `slip` is how fast a foot that stands seems to be, in m/s: from noise in the speeds of the joints, from rolling, and from ground that gives way. Something like 0.05.
    ///
    /// # Panics
    ///
    /// If a noise is not finite, or negative, or if `slip` or the noises of the sensors are 0.
    #[must_use]
    pub fn new(robot: Floating<S, N>, feet: [Foot<S>; F], inertial: Inertial<S>, slip: S) -> Self {
        let Inertial {
            turning_noise,
            acceleration_noise,
            offset,
            drift,
            ..
        } = inertial;
        assert!(
            [turning_noise, acceleration_noise, slip]
                .iter()
                .all(|x| FloatCore::is_finite(*x) && *x > S::zero())
                && [offset, drift]
                    .iter()
                    .all(|x| FloatCore::is_finite(*x) && *x >= S::zero()),
            "noises must be finite and above 0"
        );
        Self {
            robot,
            feet,
            inertial,
            slip,
            radius: S::zero(),
            memory: SenseState {
                known: None,
                place: Vector3::zeros(),
                holds: [None; F],
                doubt: S::zero(),
                corrected: Vector3::zeros(),
            },
        }
    }

    /// The feet are balls with this radius in m, and [`Foot::at`] is where their middle is. They roll on ground that is about level.
    ///
    /// That matters more than it seems. If a leg swings by 0.5 rad while it stands on a ball of 2 cm, the robot gets 1 cm further than the leg says.
    ///
    /// # Panics
    ///
    /// If the radius is not finite, or negative.
    #[must_use]
    pub fn with_round_feet(mut self, radius: S) -> Self {
        assert!(
            FloatCore::is_finite(radius) && radius >= S::zero(),
            "the radius must be finite and not negative"
        );
        self.radius = radius;
        self
    }

    /// What it knows about its motion, and how well. `None` before the first reading.
    pub fn estimate(&self) -> Option<&Estimate<S, 9, Moving<S>>> {
        self.memory.known.as_ref().map(RootEstimate::estimate)
    }

    /// By how much its feet corrected its speed in the last step, in the axes of the room, in m/s.
    ///
    /// That is what the gyroscope and the accelerometer did not expect. If it adds up in one direction, they were off, or a foot slides that should stand. [`Feel`](crate::Feel) wants to know that.
    pub const fn corrected(&self) -> Vector3<S> {
        self.memory.corrected
    }

    /// Corrects where it is and which way it looks. Call it after [`step`](Controller::step), whenever there is something new. Any rate will do, and it need not be regular.
    ///
    /// The better it knows its place itself, the less it moves. So noise in what it sees hardly shakes it, and the drift still goes away. Before the first step, nothing happens.
    ///
    /// `false` if that made no sense: a number that is not finite, or a noise that is not above 0. Then it changes nothing.
    pub fn see(&mut self, sight: &Sight<S>) -> bool {
        let is_noise = |noise: &S| FloatCore::is_finite(*noise) && *noise > S::zero();
        let is_fine = sight
            .place
            .is_none_or(|(place, noise)| all_finite(&place) && is_noise(&noise))
            && sight
                .heading
                .is_none_or(|(heading, noise)| FloatCore::is_finite(heading) && is_noise(&noise));
        let Some(mut known) = self.memory.known.filter(|_| is_fine) else {
            return is_fine;
        };
        let own = self.inertial.pose;
        let SenseState {
            mut place,
            mut holds,
            mut doubt,
            corrected,
            ..
        } = self.memory;
        if let Some((heading, noise)) = sight.heading {
            let turn = known.estimate().mean.turn;
            let ahead = turn * (own.turn.inverse() * Vector3::x());
            // It only says something about turns about the vertical. What is up, the accelerometer knows better.
            let mut slopes = SMatrix::<S, 1, 9>::zeros();
            slopes
                .fixed_view_mut::<1, 3>(0, 0)
                .copy_from(&(turn.inverse() * Vector3::z()).transpose());
            // The short way round.
            let off = heading - RealField::atan2(ahead.y, ahead.x);
            let off = RealField::atan2(ComplexField::sin(off), ComplexField::cos(off));
            known = Prediction::from_root(&known)
                .correct(
                    Vector1::new(off),
                    slopes,
                    Matrix1::new(noise * noise),
                    &mut Offset::default(),
                )
                .known();
            // Its feet stay where they are for the robot, so they turn around it, and so does the sensor.
            let base = place - turn * (own.turn.inverse() * own.place);
            let change = known.estimate().mean.turn * turn.inverse();
            for point in holds.iter_mut().flatten().chain([&mut place]) {
                *point = base + change * (*point - base);
            }
        }
        if let Some((seen, noise)) = sight.place {
            let turn = known.estimate().mean.turn;
            let share = doubt / (doubt + noise * noise);
            let shift = (seen + turn * (own.turn.inverse() * own.place) - place) * share;
            place += shift;
            for hold in holds.iter_mut().flatten() {
                *hold += shift;
            }
            doubt *= S::one() - share;
        }
        self.memory = SenseState {
            known: Some(known),
            place,
            holds,
            doubt,
            corrected,
        };
        true
    }

    /// At rest, the accelerometer shows what is up. It looks along the x axis of the room.
    fn start(&self, felt: &Felt<S, N, F>) -> RootEstimate<S, 9, Moving<S>> {
        let up = self.inertial.pose.turn * felt.acceleration;
        let turn = UnitQuaternion::rotation_between(&up, &Vector3::z())
            .unwrap_or_else(UnitQuaternion::identity);
        let sigmas = [real::<S>(TILT), real(START), self.inertial.offset];
        let mut covariance = SMatrix::zeros();
        for i in 0..9 {
            covariance[(i, i)] = sigmas[i / 3] * sigmas[i / 3];
        }
        let mean = Moving {
            turn: turn * self.inertial.pose.turn,
            speed: Vector3::zeros(),
            offset: Vector3::zeros(),
        };
        RootEstimate::new(Estimate::new(mean, covariance))
    }

    /// How the motion goes on for so many seconds.
    fn go_on(
        &self,
        motion: &Moving<S>,
        felt: &Felt<S, N, F>,
        seconds: S,
    ) -> Moved<S, 9, Moving<S>> {
        let change = (felt.turning - motion.offset) * seconds;
        // On average, it is turned as in the middle of the step.
        let half = motion.turn * turned(&(change * real::<S>(0.5)));
        let faster = half * felt.acceleration + self.robot.tree().gravity();
        // Rounding adds up over the hours.
        let mut turn = motion.turn * turned(&change);
        turn.renormalize_fast();
        let state = Moving {
            turn,
            speed: motion.speed + faster * seconds,
            offset: motion.offset,
        };
        let matrix = half.to_rotation_matrix().into_inner();
        let mut transition = SMatrix::<S, 9, 9>::identity();
        transition
            .fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&back(&change));
        transition
            .fixed_view_mut::<3, 3>(0, 6)
            .copy_from(&Matrix3::from_diagonal_element(-seconds));
        transition
            .fixed_view_mut::<3, 3>(3, 0)
            .copy_from(&(matrix * felt.acceleration.cross_matrix() * -seconds));
        let Inertial {
            turning_noise,
            acceleration_noise,
            drift,
            ..
        } = self.inertial;
        let mut noise = SMatrix::<S, 9, 9>::zeros();
        for (i, sigma) in [turning_noise, acceleration_noise, drift]
            .into_iter()
            .enumerate()
        {
            for j in 3 * i..3 * i + 3 {
                noise[(j, j)] = sigma * sigma * seconds;
            }
        }
        Moved {
            state,
            transition,
            noise,
        }
    }

    /// What a leg says while its foot stands, all in the axes of the sensor. `up` is so too, and `turning` is how fast the sensor turns.
    fn leg(
        &self,
        foot: &Foot<S>,
        joints: &Joints<S, N>,
        up: &Vector3<S>,
        turning: &Vector3<S>,
    ) -> Leg<S> {
        let [middle, speed, turns] = foot.link.map_or_else(
            || [foot.at, Vector3::zeros(), Vector3::zeros()],
            |link| self.robot.tree().turning_point(joints, link, &foot.at),
        );
        let back = self.inertial.pose.turn.inverse();
        let above = up * self.radius;
        let turns = back * turns;
        Leg {
            touches: back * (middle - self.inertial.pose.place) - above,
            speed: back * speed - turns.cross(&above),
            rolls: (turning + turns).cross(&above),
        }
    }
}

/// See [`Sense::leg`].
struct Leg<S> {
    /// Where the foot touches the ground, from the sensor.
    touches: Vector3<S>,
    /// How fast the joints move the part of the foot that is there now.
    speed: Vector3<S>,
    /// How fast the place at which it touches the ground moves on, because the foot rolls.
    rolls: Vector3<S>,
}

impl<S: Real, const N: usize, const F: usize> Controller for Sense<S, N, F> {
    type Scalar = S;
    type Input = Felt<S, N, F>;
    type Output = State<S, N>;
    type State = SenseState<S, F>;

    fn step(&mut self, felt: &Felt<S, N, F>, time: Elapsed<S>) -> Option<State<S, N>> {
        let Joints { positions, speeds } = &felt.joints;
        let is_fine = all_finite(&felt.turning)
            && all_finite(&felt.acceleration)
            && all_finite(positions)
            && all_finite(speeds);
        if !time.is_valid() || !is_fine {
            return None;
        }
        let before = &self.memory;
        let mut known = before.known.as_ref().map_or_else(
            || self.start(felt),
            |known| known.moved(&self.go_on(&known.estimate().mean, felt, time.since_last)),
        );
        let Moving {
            turn,
            offset,
            speed: expected,
        } = known.estimate().mean;
        let up = turn.inverse() * Vector3::z();
        let legs = self
            .feet
            .map(|foot| self.leg(&foot, &felt.joints, &up, &(felt.turning - offset)));
        let mut stands = felt.standing;
        for (leg, stands) in legs.iter().zip(&mut stands).filter(|(_, stands)| **stands) {
            // A foot that stands does not move.
            let Moving {
                turn,
                speed: moves,
                offset,
            } = known.estimate().mean;
            let around = (felt.turning - offset).cross(&leg.touches) + leg.speed;
            let matrix = turn.to_rotation_matrix().into_inner();
            let mut slopes = SMatrix::<S, 3, 9>::zeros();
            slopes
                .fixed_view_mut::<3, 3>(0, 0)
                .copy_from(&-(matrix * around.cross_matrix()));
            slopes
                .fixed_view_mut::<3, 3>(0, 3)
                .copy_from(&Matrix3::identity());
            slopes
                .fixed_view_mut::<3, 3>(0, 6)
                .copy_from(&(matrix * leg.touches.cross_matrix()));
            let correction = Prediction::from_root(&known)
                .with_gate(Some(real(GATE)))
                .correct(
                    -(moves + turn * around),
                    slopes,
                    Matrix3::from_diagonal_element(self.slip * self.slip),
                    &mut Offset::default(),
                );
            *stands = correction.fused().verdict.accepted;
            known = correction.known();
        }

        let Moving {
            turn,
            speed,
            offset,
        } = known.estimate().mean;
        // Where it is, from the feet that stood before and still do. By now, they have rolled on.
        let mut holds = before.holds;
        for (hold, leg) in holds.iter_mut().zip(&legs) {
            if let Some(hold) = hold {
                *hold += turn * leg.rolls * time.since_last;
            }
        }
        let (mut sum, mut count) = (Vector3::zeros(), S::zero());
        for ((hold, leg), _) in holds
            .iter()
            .zip(&legs)
            .zip(&stands)
            .filter(|(_, stands)| **stands)
        {
            if let Some(hold) = hold {
                sum += hold - turn * leg.touches;
                count += S::one();
            }
        }
        let middle = if count > S::zero() {
            sum / count
        } else if before.known.is_none() {
            // On the ground, which has a height of 0.
            let lowest = legs
                .iter()
                .map(|leg| (turn * leg.touches).z)
                .fold(S::zero(), FloatCore::min);
            // And the origin of the base is above that of the room.
            let own = turn * (self.inertial.pose.turn.inverse() * self.inertial.pose.place);
            Vector3::new(own.x, own.y, -lowest)
        } else {
            before.place + speed * time.since_last
        };
        for ((hold, leg), stands) in holds.iter_mut().zip(&legs).zip(&stands) {
            *hold = if *stands {
                Some(hold.unwrap_or_else(|| middle + turn * leg.touches))
            } else {
                None
            };
        }

        // From the sensor to the base.
        let own = self.inertial.pose.turn;
        let turn = turn * own.inverse();
        let turning = own * (felt.turning - offset);
        let [away, moves, _] = carried(
            &[
                -self.inertial.pose.place,
                Vector3::zeros(),
                Vector3::zeros(),
            ],
            &turning,
            &Vector3::zeros(),
        );
        let state = State {
            pose: Pose {
                place: middle + turn * away,
                turn,
            },
            positions: *positions,
            speeds: Whole {
                moving: speed + turn * moves,
                turning,
                joints: *speeds,
            },
        };
        let is_fine = all_finite(&state.pose.place)
            && all_finite(&state.speeds.moving)
            && all_finite(&turn.coords);
        let doubt = before.doubt + real::<S>(WANDER * WANDER) * time.since_last;
        is_fine.then(|| {
            self.memory = SenseState {
                known: Some(known),
                place: middle,
                holds,
                doubt,
                corrected: speed - expected,
            };
            state
        })
    }

    fn state(&self) -> SenseState<S, F> {
        self.memory
    }

    fn restore(&mut self, state: SenseState<S, F>) {
        self.memory = state;
    }
}

/// How the axes look afterwards from before a turn.
fn back<S: Real>(change: &Vector3<S>) -> Matrix3<S> {
    turned(&-change).to_rotation_matrix().into_inner()
}
