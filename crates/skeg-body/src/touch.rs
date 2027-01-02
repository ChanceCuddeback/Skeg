//! Which feet carry the robot, from what its motors have to do.

use num_traits::float::FloatCore;
use skeg::{
    Controller, Elapsed,
    nalgebra::{Matrix6, SMatrix, SVector, Vector3},
    real::{Real, all_finite, real},
};

use crate::{
    Felt, Floating, Foot, Inertial, Joints, Pose, State, Whole, WholeMass, places::carried,
    small::Factors,
};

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

/// How far off the joints and their motors may be in each reading (one sigma).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise<S> {
    /// How fast a joint moves, in rad/s (in m/s for sliders).
    pub speeds: S,
    /// What a motor does, in N m (in N for sliders). Add what friction does in the joints.
    pub torques: S,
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
    /// What pushes and turns the base all the time, in its own axes, in N and N m.
    load: [Vector3<S>; 2],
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
/// - **What is not a foot.** If somebody pushes the robot, it finds the pushes of the feet that explain this best. What pushes it all the time, such as a load, it learns within some seconds.
/// - **Small pushes.** Friction in the joints and noise in their speeds look like pushes of some N. So a foot counts only from a limit on.
/// - **It is late,** by about the time over which it takes the mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touch<S: Real, const N: usize, const F: usize, const U: usize> {
    robot: Floating<S, N>,
    feet: [Foot<S>; F],
    /// The gyroscope and the accelerometer.
    sensor: Inertial<S>,
    noise: Noise<S>,
    light: S,
    seconds: S,
    /// Whether it learns loads.
    learns: bool,
    memory: TouchState<S, N, F>,
}

/// A foot that should stand does so if it carries this part of what one has to carry that should be in the air.
const LEAVES: f64 = 0.5;
/// How long it takes to notice a load, in s. Shoves are shorter.
const LEARNS: f64 = 1.0;

impl<S: Real, const N: usize, const F: usize, const U: usize> Touch<S, N, F, U> {
    /// Tell it honestly how much noise there is in `sensor` and in `noise`. That decides what it believes if they do not agree.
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
        sensor: Inertial<S>,
        noise: Noise<S>,
        light: S,
        seconds: S,
    ) -> Self {
        const { assert!(U == 3 * F, "U is 3 numbers for each foot") };
        assert!(
            [light, seconds, noise.speeds, noise.torques]
                .iter()
                .all(|x| FloatCore::is_finite(*x) && *x > S::zero()),
            "the limit, the time and the noise must be finite and above 0"
        );
        Self {
            robot,
            feet,
            sensor,
            noise,
            light,
            seconds,
            learns: true,
            memory: TouchState {
                last: None,
                touched: Touched {
                    pushes: [Vector3::zeros(); F],
                    standing: [false; F],
                },
                load: [Vector3::zeros(); 2],
            },
        }
    }

    /// The same, but it never learns a load.
    ///
    /// Use this if some of the points are hands. What they hold is a load, too, and then nothing says which part of it the hands feel.
    #[must_use]
    pub const fn without_loads(mut self) -> Self {
        self.learns = false;
        self
    }

    /// How much noise there is in what the motors do not explain, and which of it comes together, after so many `seconds`. (A covariance matrix.)
    ///
    /// Most of it comes from the speeds of the joints: they are off by a bit, and a bit in a short time is a lot of acceleration. A heavy part makes a large force of that, at all joints that carry it.
    fn doubt(&self, state: &State<S, N>, seconds: S) -> WholeMass<S, N> {
        let WholeMass {
            base,
            coupling,
            joints,
        } = self.robot.mass(state);
        // Of an acceleration, squared. A speed counts twice in that.
        let twice = real::<S>(2.0) / (seconds * seconds);
        let of_joints = self.noise.speeds * self.noise.speeds * twice;
        let [moving, turning] =
            [self.sensor.acceleration_noise, self.sensor.turning_noise].map(|x| x * x / seconds);
        let of_base = SVector::<S, 6>::from_fn(|i, _| if i < 3 { moving } else { turning * twice });
        let base_shakes = Matrix6::from_fn(|i, j| base[(i, j)] * of_base[j]);
        let shaking = SMatrix::<S, 6, N>::from_fn(|i, j| coupling[(i, j)] * of_base[i]);
        // The motors are off as well, and so is what somebody measured of the robot.
        let motors = self.noise.torques * self.noise.torques;
        let mut all = WholeMass {
            base: base_shakes * base.transpose() + coupling * coupling.transpose() * of_joints,
            coupling: base_shakes * coupling + coupling * joints * of_joints,
            joints: coupling.tr_mul(&shaking) + joints * joints * of_joints,
        };
        for i in 0..6 {
            all.base[(i, i)] += motors;
        }
        for i in 0..N {
            all.joints[(i, i)] += motors;
        }
        all
    }

    /// The pushes that explain best what the robot feels, in the axes of the base. `missing` is what the motors do not explain, after so many `seconds`.
    ///
    /// The more noise there is in something, the less it counts. (Weighted least squares, or the best linear unbiased estimate.) The second answer is what they do not explain of what pushes and turns the
    /// base.
    fn explain(
        &self,
        state: &State<S, N>,
        missing: &Whole<S, N>,
        seconds: S,
    ) -> ([Vector3<S>; F], [Vector3<S>; 2]) {
        let doubt = self.doubt(state, seconds).factors();
        let mut left = [missing.moving, missing.turning];
        let missing = doubt.solve(missing);
        let feet = self
            .feet
            .map(|foot| self.robot.reach(state, foot.link, &foot.at));
        let mut normal = SMatrix::<S, U, U>::zeros();
        let mut right = SVector::<S, U>::zeros();
        for (f, (by_turning, by_joints)) in feet.iter().enumerate() {
            for i in 0..3 {
                let k = 3 * f + i;
                let push = Whole {
                    moving: Vector3::ith(i, S::one()),
                    turning: by_turning.row(i).transpose(),
                    joints: by_joints.row(i).transpose(),
                };
                let its = doubt.solve(&push);
                right[k] = push.moving.dot(&missing.moving)
                    + push.turning.dot(&missing.turning)
                    + push.joints.dot(&missing.joints);
                for (g, (by_turning, by_joints)) in feet.iter().enumerate().skip(f) {
                    let both = its.moving + by_turning * its.turning + by_joints * its.joints;
                    normal.fixed_view_mut::<3, 1>(3 * g, k).copy_from(&both);
                }
            }
        }
        // Before it feels anything, it expects pushes of up to about its weight. That also decides between the points of a flat foot.
        let weight = self.robot.total_mass() * self.robot.tree().gravity().norm();
        let tiny = S::one() / FloatCore::max(weight * weight, S::one());
        for k in 0..U {
            normal[(k, k)] += tiny;
        }
        let pushes = Factors::of::<S>(&normal).solve(&right);
        let pushes = core::array::from_fn(|f| pushes.fixed_rows::<3>(3 * f).into_owned());
        for ((by_turning, _), push) in feet.iter().zip(&pushes) {
            left[0] -= push;
            left[1] -= by_turning.tr_mul(push);
        }
        (pushes, left)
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
        let own = self.sensor.pose.turn;
        let turning = own * felt.turning;
        let TouchState {
            last,
            mut touched,
            mut load,
        } = self.memory;
        let (joints, turns, seconds) = match last {
            Some((joints, turned)) if time.since_last > S::zero() => (
                (speeds - joints) / time.since_last,
                (turning - turned) / time.since_last,
                time.since_last,
            ),
            _ => (SVector::zeros(), Vector3::zeros(), self.seconds),
        };
        // How the base speeds up, and gravity, as one. In a room without gravity, that would feel the same.
        let [_, _, around] = carried(
            &[self.sensor.pose.place, Vector3::zeros(), Vector3::zeros()],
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
        missing.moving -= load[0];
        missing.turning -= load[1];
        let (pushes, left) = self.explain(&state, &missing, seconds);
        if !pushes.iter().chain(&left).all(all_finite) {
            return None;
        }
        // If something is left all the time, the robot carries something.
        let part = FloatCore::min(time.since_last / real(LEARNS), S::one());
        if self.learns {
            for (load, left) in load.iter_mut().zip(&left) {
                *load += left * part;
            }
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
            load,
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
