//! A real pendulum that does what a plan says, with or without looking where it is.

use skeg_lab_optimal::{
    System, Trajectory,
    lqr::LqrError,
    nalgebra::{Matrix1, Matrix2, Vector1, Vector2},
    systems::Pendulum,
    tracking::{TimeVaryingFeedback, Tracking},
};

use crate::plan::{State, TOP};

/// How long a step of the simulation is, in s.
const DT: f64 = 0.002;
/// How long it goes on after the end of the plan, in s.
pub const REST: f64 = 2.0;
/// How long the torque takes to let go at the end of the plan, in s.
const RELEASE: f64 = 1e-3;

/// A moment of the real pendulum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    /// When, in s.
    pub time: f64,
    /// Where it is.
    pub state: State,
    /// The torque until the next one, in N m.
    pub torque: f64,
}

/// A run of the real pendulum.
#[derive(Debug)]
pub struct Playback {
    /// The plan, and then rest at the top, with the gains of an LQR for each moment.
    follow: TimeVaryingFeedback<2, 1>,
    /// When the plan is over.
    arrival: f64,
    /// The largest torque of the motor.
    motor: f64,
    /// What the pendulum really weighs, in kg. The plan believes in 1 kg.
    pub mass: f64,
    /// Whether the torque depends on where the pendulum really is.
    pub has_feedback: bool,
    state: State,
    moments: Vec<Moment>,
    /// Time that was too short for a step.
    left: f64,
    miss: Option<f64>,
}

impl Playback {
    /// Hangs at rest at the start of `plan`.
    ///
    /// # Errors
    ///
    /// [`LqrError`] if there are no gains along this plan.
    pub fn new(plan: &Trajectory<2, 1>, motor: f64) -> Result<Self, LqrError> {
        let model = Pendulum::default();
        let arrival = plan.end();
        let (mut times, mut states, mut torques) =
            (plan.times.clone(), plan.states.clone(), plan.inputs.clone());
        for after in [RELEASE, REST] {
            times.push(arrival + after);
            states.push(TOP);
            torques.push(Vector1::zeros());
        }
        let nominal = Trajectory::new(&model, times, states, torques);
        let error = Matrix2::from_diagonal(&Vector2::new(10.0, 1.0));
        let follow =
            Tracking::to_rest(&model, &nominal, error, Matrix1::new(1.0))?.solve(&model, 0.01)?;
        Ok(Self {
            follow,
            arrival,
            motor,
            mass: model.mass,
            has_feedback: true,
            state: plan.states[0],
            moments: Vec::new(),
            left: 0.0,
            miss: None,
        })
    }

    /// The time since the start, in s.
    pub fn time(&self) -> f64 {
        self.moments.len() as f64 * DT
    }

    /// Whether the plan and the time after it are over.
    pub fn is_over(&self) -> bool {
        self.time() >= self.arrival + REST
    }

    /// Where the pendulum is.
    pub const fn state(&self) -> State {
        self.state
    }

    /// Where it should be.
    pub fn planned(&self) -> State {
        self.follow.nominal.state(self.time())
    }

    /// Everything so far.
    pub fn moments(&self) -> &[Moment] {
        &self.moments
    }

    /// How far from upright it was when the plan was over, in rad. `None` before that.
    pub const fn miss(&self) -> Option<f64> {
        self.miss
    }

    /// Changes the speed at once, by so many rad/s.
    pub fn shove(&mut self, speed: f64) {
        self.state.y += speed;
    }

    /// Lets some time pass.
    pub fn advance(&mut self, seconds: f64) {
        self.left += seconds;
        while self.left >= DT && !self.is_over() {
            self.left -= DT;
            self.step();
        }
    }

    fn step(&mut self) {
        let time = self.time();
        let torque = if self.has_feedback {
            self.follow.command(time, &self.state)
        } else {
            self.follow.nominal.input(time + 0.5 * DT)
        };
        let torque = torque[0].clamp(-self.motor, self.motor);
        self.moments.push(Moment {
            time,
            state: self.state,
            torque,
        });
        let real = Pendulum {
            mass: self.mass,
            ..Pendulum::default()
        };
        self.state = real.simulate(&self.state, DT, 1, |_, _| Vector1::new(torque))[1];
        if self.miss.is_none() && self.time() >= self.arrival {
            self.miss = Some((self.state.x - TOP.x).abs());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Guess, Task};

    fn playback() -> Playback {
        let film = Task {
            knots: 21,
            torque: 3.0,
            price: 10.0,
            guess: Guess {
                via: vec![],
                seconds: 2.0,
            },
        }
        .solve();
        Playback::new(film.plan().unwrap(), 3.0).unwrap()
    }

    #[test]
    fn with_feedback_it_stays_at_the_top_and_without_it_tips_over() {
        let mut run = playback();
        run.advance(10.0);
        assert!(run.is_over());
        assert!((run.state() - TOP).amax() < 1e-3);
        let mut run = playback();
        run.has_feedback = false;
        run.advance(10.0);
        assert!(run.miss().unwrap() < 0.05);
        assert!((run.state().x - TOP.x).abs() > 1.0);
    }

    #[test]
    fn the_motor_never_gives_more_than_it_can() {
        let mut run = playback();
        run.mass = 1.2;
        run.advance(0.5);
        run.shove(2.0);
        run.advance(10.0);
        assert!(run.moments().iter().all(|m| m.torque.abs() <= 3.0));
    }

    #[test]
    fn the_rate_of_the_screen_does_not_matter() {
        let (mut slow, mut fast) = (playback(), playback());
        for _ in 0..10 {
            slow.advance(0.1);
        }
        for _ in 0..1000 {
            fast.advance(0.001);
        }
        assert!((slow.time() - fast.time()).abs() < 2.1 * DT);
        let n = slow.moments().len().min(fast.moments().len());
        assert_eq!(slow.moments()[..n], fast.moments()[..n]);
    }
}
