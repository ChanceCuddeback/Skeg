//! Which feet carry the robot, from what its motors have to do.

use num_traits::float::FloatCore;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Matrix3, SMatrix, SVector, Vector3},
    real::{Real, all_finite, real},
};

use crate::{Felt, Floating, Foot, Joints, Pose, State, Whole, places::carried, small::Factors};

/// What a [`Touch`] has to know in each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strained<S, const N: usize, const F: usize> {
    /// What the robot feels. It does not matter what it says about the feet.
    pub felt: Felt<S, N, F>,
    /// What the motors did since the last step, in N m, or in N for sliders.
    pub torques: SVector<S, N>,
    /// Which feet should stand, such as those that do in the last [`Aim`](crate::Aim). In doubt, it believes that.
    pub planned: [bool; F],
}

/// What a [`Touch`] works out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touched<S, const F: usize> {
    /// How the ground pushes each foot, **in the axes of the base**, in N.
    ///
    /// For the points of a flat foot, only their sum means something, and how it is spread.
    pub pushes: [Vector3<S>; F],
    /// Which feet carry something. All points of a link do, or none.
    pub standing: [bool; F],
}

/// What a [`Touch`] remembers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TouchState<S, const N: usize, const F: usize> {
    /// How fast the joints moved, and how fast the base turned. `None` before the first reading.
    last: Option<(SVector<S, N>, Vector3<S>)>,
    touched: Touched<S, F>,
}

/// Works out how the ground pushes each foot, without any sensor in the feet. (A contact estimator from inverse dynamics.)
///
/// The robot knows how heavy it is, how it speeds up, and what its motors do. What is missing has to come from outside. For that, it needs neither its place nor its speed nor what is up,
/// because the accelerometer already tells gravity and motion together. So you can use it to tell a [`Sense`](crate::Sense) which feet stand.
///
/// `U` is `3 * F`.
///
/// # What it cannot know
///
/// - **What is not a foot.** If somebody pushes the robot, or if it carries more than it thinks, it finds the pushes of the feet that explain this best.
/// - **Small pushes.** Friction in the joints and noise in their speeds look like pushes of some N. So a foot counts only from a limit on.
/// - **It is late,** by about the time over which it takes the mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touch<S: Real, const N: usize, const F: usize, const U: usize> {
    robot: Floating<S, N>,
    feet: [Foot<S>; F],
    /// Where the gyroscope and the accelerometer are.
    sensor: Pose<S>,
    light: S,
    seconds: S,
    memory: TouchState<S, N, F>,
}

/// A foot that should stand does so if it carries this part of what one has to carry that should be in the air.
const LEAVES: f64 = 0.5;
/// Among pushes that explain about the same, it takes the smallest. That is how much they count.
const TINY: f64 = 1e-3;

impl<S: Real, const N: usize, const F: usize, const U: usize> Touch<S, N, F, U> {
    /// `sensor` is where the gyroscope and the accelerometer are on the base, as in [`Inertial`](crate::Inertial).
    ///
    /// A foot stands if it carries more than `light`, in N, or half of that if it should stand. A tenth of the weight is good. It takes the mean over about so many `seconds`, such as 0.005.
    ///
    /// # Panics
    ///
    /// If a number is not finite and above 0.
    #[must_use]
    pub fn new(
        robot: Floating<S, N>,
        feet: [Foot<S>; F],
        sensor: Pose<S>,
        light: S,
        seconds: S,
    ) -> Self {
        const { assert!(U == 3 * F, "U is 3 numbers for each foot") };
        assert!(
            [light, seconds]
                .iter()
                .all(|x| FloatCore::is_finite(*x) && *x > S::zero()),
            "the limit and the time must be finite and above 0"
        );
        Self {
            robot,
            feet,
            sensor,
            light,
            seconds,
            memory: TouchState {
                last: None,
                touched: Touched {
                    pushes: [Vector3::zeros(); F],
                    standing: [false; F],
                },
            },
        }
    }

    /// The pushes that explain best what the robot feels, in the axes of the base. `missing` is what the motors do not explain.
    fn explain(&self, state: &State<S, N>, missing: &Whole<S, N>) -> [Vector3<S>; F] {
        let feet = self
            .feet
            .map(|foot| self.robot.reach(state, foot.link, &foot.at));
        // Forces and moments are not the same thing. A lever as long as a leg makes them comparable.
        let lever = feet
            .iter()
            .map(|(by_turning, _)| by_turning.norm_squared())
            .fold(S::zero(), |sum, x| sum + x)
            / real((2 * F) as f64);
        let mut normal = SMatrix::<S, U, U>::zeros();
        let mut right = SVector::<S, U>::zeros();
        for (f, (by_turning, by_joints)) in feet.iter().enumerate() {
            for (g, (its_turning, its_joints)) in feet.iter().enumerate().take(f + 1) {
                let mut both = by_joints * its_joints.transpose()
                    + by_turning * its_turning.transpose()
                    + Matrix3::from_diagonal_element(lever);
                if f == g {
                    both += Matrix3::from_diagonal_element(lever * real(TINY));
                }
                normal.fixed_view_mut::<3, 3>(3 * f, 3 * g).copy_from(&both);
            }
            right.fixed_rows_mut::<3>(3 * f).copy_from(
                &(by_joints * missing.joints
                    + by_turning * missing.turning
                    + missing.moving * lever),
            );
        }
        let pushes = Factors::of::<S>(&normal).solve(&right);
        core::array::from_fn(|f| pushes.fixed_rows::<3>(3 * f).into_owned())
    }
}

impl<S: Real, const N: usize, const F: usize, const U: usize> Controller for Touch<S, N, F, U> {
    type Scalar = S;
    type Input = Strained<S, N, F>;
    type Output = Touched<S, F>;
    type State = TouchState<S, N, F>;

    /// `None` if a number makes no sense. In the first step, it does not know how the robot speeds up, so it expects that it rests.
    fn step(&mut self, strained: &Strained<S, N, F>, time: Elapsed<S>) -> Option<Touched<S, F>> {
        let Strained {
            felt,
            torques,
            planned,
        } = strained;
        let Joints { positions, speeds } = felt.joints;
        if !time.is_valid() {
            return None;
        }
        let own = self.sensor.turn;
        let turning = own * felt.turning;
        let TouchState { last, mut touched } = self.memory;
        let (joints, turns) = match last {
            Some((joints, turned)) if time.since_last > S::zero() => (
                (speeds - joints) / time.since_last,
                (turning - turned) / time.since_last,
            ),
            _ => (SVector::zeros(), Vector3::zeros()),
        };
        // How the base speeds up, and gravity, as one. In a room without gravity, that would feel the same.
        let [_, _, around] = carried(
            &[self.sensor.place, Vector3::zeros(), Vector3::zeros()],
            &turning,
            &turns,
        );
        let up = own * felt.acceleration - around;
        let state = State {
            pose: Pose::origin(),
            positions,
            speeds: Whole {
                moving: Vector3::zeros(),
                turning,
                joints: speeds,
            },
        };
        let speeding = Whole {
            moving: up + self.robot.tree().gravity(),
            turning: turns,
            joints,
        };
        let mut missing = self.robot.forces(&state, &speeding);
        missing.joints -= torques;
        let pushes = self.explain(&state, &missing);
        if !pushes.iter().all(all_finite) {
            return None;
        }

        let part = if last.is_some() {
            time.since_last / (self.seconds + time.since_last)
        } else {
            S::one()
        };
        for (mean, push) in touched.pushes.iter_mut().zip(&pushes) {
            *mean += (push - *mean) * part;
        }
        // Against the ground. If the robot falls freely, nothing pushes, whatever the direction.
        let up = up.try_normalize(real(1.0)).unwrap_or_else(Vector3::z);
        for (f, standing) in touched.standing.iter_mut().enumerate() {
            let link = self.feet[f].link;
            let carries = (0..F)
                .filter(|g| self.feet[*g].link == link)
                .fold(S::zero(), |sum, g| sum + touched.pushes[g].dot(&up));
            let least = if planned[f] {
                self.light * real(LEAVES)
            } else {
                self.light
            };
            *standing = carries > least;
        }
        self.memory = TouchState {
            last: Some((speeds, turning)),
            touched,
        };
        Some(touched)
    }

    fn state(&self) -> TouchState<S, N, F> {
        self.memory
    }

    fn restore(&mut self, state: TouchState<S, N, F>) {
        self.memory = state;
    }
}
