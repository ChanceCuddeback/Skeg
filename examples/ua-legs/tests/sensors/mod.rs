//! The sensors of a robot in these simulations.

use skeg::{
    Controller, Elapsed,
    nalgebra::{SVector, Vector3},
};
use skeg_body::{Felt, Joints, Sense, Sight, State};

use crate::floor::STEP;

/// The sensors of the robot, with noise and with errors that stay the same.
pub struct Sensors<const N: usize, const F: usize> {
    random: u64,
    sense: Sense<f32, N, F>,
    /// Where the gyroscope and the accelerometer are.
    arm: Vector3<f64>,
    turning_offset: Vector3<f64>,
    acceleration_offset: Vector3<f64>,
    joint_offsets: SVector<f64, N>,
    /// The state one step ago.
    last: State<f64, N>,
    /// Whether a camera tells it 10 times per second where it is and which way it looks. That has noise, too.
    pub is_seen: bool,
    steps: u32,
}

impl<const N: usize, const F: usize> Sensors<N, F> {
    pub fn new(
        seed: u64,
        sense: Sense<f32, N, F>,
        arm: Vector3<f64>,
        state: &State<f64, N>,
    ) -> Self {
        let mut sensors = Self {
            random: seed,
            // The feet of this simulation are points.
            sense: sense.with_round_feet(0.0),
            arm,
            turning_offset: Vector3::zeros(),
            acceleration_offset: Vector3::zeros(),
            joint_offsets: SVector::zeros(),
            last: *state,
            is_seen: false,
            steps: 0,
        };
        sensors.turning_offset = sensors.noise(0.01);
        sensors.acceleration_offset = sensors.noise(0.05);
        sensors.joint_offsets = sensors.noise(0.005);
        sensors
    }

    /// About normal, with this sigma.
    fn noise<const K: usize>(&mut self, sigma: f64) -> SVector<f64, K> {
        SVector::from_fn(|_, _| {
            let sum: f64 = (0..12)
                .map(|_| {
                    self.random = self.random.wrapping_mul(6_364_136_223_846_793_005) + 1;
                    (self.random >> 11) as f64 / (1_u64 << 53) as f64
                })
                .sum();
            sigma * (sum - 6.0)
        })
    }

    /// What it thinks that its state is.
    pub fn thinks(&mut self, state: &State<f64, N>, standing: [bool; F]) -> State<f32, N> {
        let arm = self.arm;
        let speed = |state: &State<f64, N>| {
            state.speeds.moving + state.pose.turn * state.speeds.turning.cross(&arm)
        };
        // Both sensors tell the mean over the last step.
        let change = (speed(state) - speed(&self.last)) / STEP + Vector3::z() * 9.81;
        let turning = (state.speeds.turning + self.last.speeds.turning) / 2.0;
        let felt = Felt {
            turning: turning + self.turning_offset + self.noise(5e-4 / STEP.sqrt()),
            acceleration: state.pose.turn.inverse() * change
                + self.acceleration_offset
                + self.noise(3e-3 / STEP.sqrt()),
            joints: Joints {
                positions: state.positions + self.joint_offsets + self.noise(0.001),
                speeds: state.speeds.joints + self.noise(0.05),
            },
            standing,
        };
        self.last = *state;
        let felt = Felt {
            turning: felt.turning.cast(),
            acceleration: felt.acceleration.cast(),
            joints: Joints {
                positions: felt.joints.positions.cast(),
                speeds: felt.joints.speeds.cast(),
            },
            standing,
        };
        self.steps += 1;
        if self.is_seen && self.steps.is_multiple_of(50) {
            let ahead = state.pose.turn * Vector3::x();
            let heading = ahead.y.atan2(ahead.x) + self.noise::<1>(0.05).x;
            let sight = Sight {
                place: Some(((state.pose.place + self.noise(0.03)).cast(), 0.03)),
                heading: Some((heading as f32, 0.05)),
            };
            assert!(self.sense.see(&sight));
        }
        self.sense
            .step(&felt, Elapsed::seconds(STEP as f32))
            .unwrap()
    }
}
