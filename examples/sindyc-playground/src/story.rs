//! One run: record the ball under some push, test the equation with another push, and let an MPC use it.

use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;

use crate::{
    ball::{self, DT, State, World},
    control::{Pilot, STEP},
    learn::{Found, Kind, Method, Sample},
};

/// How long the test is, in s.
pub const TEST: f64 = 12.0;
/// How long the MPC has, in s.
pub const CONTROL: f64 = 12.0;
/// The most that the MPC may push. To go straight up, the ground needs 0.38.
pub const MOST: f64 = 0.3;
/// A prediction that is further off than this is of no use.
pub const FAR: f64 = 0.2;
/// How close to the top, at rest, the ball has to be.
const CLOSE: f64 = 0.05;
/// An equation that goes further than this has blown up.
const LOST: f64 = 20.0;
/// `SINDy-PI` takes longer, and only looks again after so many measurements.
const PATIENCE: usize = 5;
/// How many steps of the ball there are in one of the MPC.
const PER_PLAN: usize = (STEP / DT + 0.5) as usize;

/// How to record.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recording {
    /// What the ball is in.
    pub world: World,
    /// How long, in s.
    pub seconds: f64,
    /// How strong the wiggle is that somebody pushes with.
    pub wiggle: f64,
    /// How much push there is against each unit of the position. Like a spring.
    pub feedback: f64,
    /// The standard deviation of the errors of each measurement.
    pub noise: f64,
}

impl Recording {
    /// The push at some time.
    fn push(&self, time: f64, state: &State) -> f64 {
        let waves = (1.3 * time).sin() + 0.7 * (2.9 * time + 1.0).sin() + 0.5 * (0.47 * time).cos();
        self.wiggle * waves - self.feedback * state.x
    }
}

/// The push of the test, which no recording has.
fn other_push(time: f64) -> f64 {
    0.5 * (0.9 * time).sin() + 0.4 * (2.1 * time).cos()
}

/// What happens at the moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// It measures, and looks for the equation.
    Record,
    /// The equation says where the ball goes under a new push.
    Test,
    /// The MPC pushes.
    Control,
    /// Nothing any more.
    Over,
}

/// Everything about one run.
#[derive(Debug)]
pub struct Story {
    recording: Recording,
    method: Method,
    rng: StdRng,
    /// The ball before each step, and now.
    states: Vec<State>,
    /// The push in each step, at its start.
    pushes: Vec<f64>,
    samples: Vec<Sample>,
    found: Option<Found>,
    /// Where the equation says that the ball is, since the start of the test. It ends where it blows up.
    predicted: Vec<State>,
    /// It is large.
    pilot: Option<Box<Pilot>>,
}

impl Story {
    /// Nothing has been measured yet, and the ball lies in the valley on the right.
    pub fn new(recording: Recording, method: Method) -> Self {
        Self {
            recording,
            method,
            rng: StdRng::seed_from_u64(1),
            states: vec![State::new(1.0, 0.0)],
            pushes: Vec::new(),
            samples: Vec::new(),
            found: None,
            predicted: Vec::new(),
            pilot: None,
        }
    }

    fn steps(seconds: f64) -> usize {
        (seconds / DT).round() as usize
    }

    /// The step at which the test starts.
    fn test_start(&self) -> usize {
        Self::steps(self.recording.seconds)
    }

    fn control_start(&self) -> usize {
        self.test_start() + Self::steps(TEST)
    }

    fn end(&self) -> usize {
        self.control_start() + Self::steps(CONTROL)
    }

    /// When the test, the control and the end come, in s.
    pub fn borders(&self) -> [f64; 3] {
        [self.test_start(), self.control_start(), self.end()].map(|k| k as f64 * DT)
    }

    /// What happens now.
    pub fn phase(&self) -> Phase {
        match self.pushes.len() {
            k if k < self.test_start() => Phase::Record,
            k if k < self.control_start() => Phase::Test,
            k if k < self.end() => Phase::Control,
            _ => Phase::Over,
        }
    }

    /// Seconds since the start.
    pub fn now(&self) -> f64 {
        self.pushes.len() as f64 * DT
    }

    /// Where the ball is.
    pub fn ball(&self) -> State {
        self.states[self.states.len() - 1]
    }

    /// Where it was before each step, and where it is.
    pub fn states(&self) -> &[State] {
        &self.states
    }

    /// The push in each step.
    pub fn pushes(&self) -> &[f64] {
        &self.pushes
    }

    /// What was measured.
    pub fn samples(&self) -> &[Sample] {
        &self.samples
    }

    /// How it records.
    pub const fn recording(&self) -> &Recording {
        &self.recording
    }

    /// The equation so far.
    pub const fn found(&self) -> Option<&Found> {
        self.found.as_ref()
    }

    /// Where the equation says that the ball is, one every [`DT`] since the start of the test.
    pub fn predicted(&self) -> &[State] {
        &self.predicted
    }

    /// Where the equation says that the ball is now. `None` outside of the test, and if it has blown up.
    pub fn prediction(&self) -> Option<State> {
        let passed = self.pushes.len().checked_sub(self.test_start())?;
        self.predicted.get(passed).copied()
    }

    /// What the MPC wants, one every [`STEP`] from now on. Empty unless it is at work.
    ///
    /// It ends where the equation blows up. A dashed line to infinity would take all the memory.
    pub fn plan(&self) -> Vec<State> {
        match (&self.pilot, self.phase()) {
            (Some(pilot), Phase::Control) => {
                let mut plan = pilot.ahead(&self.ball());
                // Not a number is not small either.
                let end = plan.iter().position(|x| !x.iter().all(|x| x.abs() < LOST));
                plan.truncate(end.unwrap_or(plan.len()));
                plan
            }
            _ => Vec::new(),
        }
    }

    /// Looks for the equation in another way, in the same measurements. The test starts again.
    pub fn look_again(&mut self, method: Method) {
        self.method = method;
        let recorded = self.samples.len();
        self.states.truncate(recorded + 1);
        self.pushes.truncate(recorded);
        self.predicted.clear();
        self.pilot = None;
        self.learn();
    }

    fn learn(&mut self) {
        self.found = Found::new(&self.samples, &self.method);
    }

    /// Lets so many steps of [`DT`] pass.
    pub fn advance(&mut self, steps: usize) {
        let before = self.samples.len() / PATIENCE;
        for _ in 0..steps {
            match self.phase() {
                Phase::Record => self.record(),
                Phase::Test => self.test(),
                Phase::Control => self.control(),
                Phase::Over => return,
            }
        }
        let is_due = self.method.kind != Kind::SindyPi || self.samples.len() / PATIENCE > before;
        if self.phase() == Phase::Record && is_due {
            self.learn();
        }
    }

    fn record(&mut self) {
        let (time, state) = (self.now(), self.ball());
        let mut error = || self.recording.noise * self.rng.sample::<f64, _>(StandardNormal);
        let seen = State::new(state.x + error(), state.y + error());
        let recording = self.recording;
        let push = recording.push(time, &state);
        self.samples.push(Sample { state: seen, push });
        self.go(push, |t, x| recording.push(t, x));
        if self.phase() != Phase::Record {
            self.learn();
        }
    }

    fn test(&mut self) {
        let time = (self.pushes.len() - self.test_start()) as f64 * DT;
        if self.predicted.is_empty() {
            self.predicted.push(self.ball());
        }
        if let (Some(found), Some(last)) = (&self.found, self.prediction()) {
            let next = found.step(&last, other_push(time + 0.5 * DT));
            if next.amax() < LOST {
                self.predicted.push(next);
            }
        }
        let start = self.now() - time;
        self.go(other_push(time), |t, _| other_push(t - start));
    }

    fn control(&mut self) {
        let k = self.pushes.len() - self.control_start();
        let ball = self.ball();
        let push = if k.is_multiple_of(PER_PLAN) {
            if k == 0 {
                self.pilot = self
                    .found
                    .as_ref()
                    .map(|found| Box::new(Pilot::new(found, MOST)));
            }
            let since = if k == 0 { 0.0 } else { STEP };
            self.pilot
                .as_mut()
                .map_or(0.0, |pilot| pilot.push(&ball, since))
        } else {
            self.pushes[self.pushes.len() - 1]
        };
        self.go(push, |_, _| push);
    }

    fn go(&mut self, now: f64, push: impl Fn(f64, &State) -> f64) {
        let next = ball::step(self.recording.world, &self.ball(), self.now(), push);
        self.pushes.push(now);
        self.states.push(next);
    }

    /// How long the prediction was good in the test, in s. `None` if it still is, or was until the end.
    pub fn lost_after(&self) -> Option<f64> {
        let real = self.states.get(self.test_start()..)?;
        let tested = real.len().min(Self::steps(TEST) + 1);
        (0..tested)
            .find(|&k| {
                let predicted = self.predicted.get(k);
                // The first one only comes with the first step.
                (k > 0 || predicted.is_some())
                    && predicted.is_none_or(|x| (x.x - real[k].x).abs() > FAR)
            })
            .map(|k| k as f64 * DT)
    }

    /// How long the MPC took until the ball was on the hill for good, in s. `None` if it is not there.
    pub fn arrived_after(&self) -> Option<f64> {
        let run = self.states.get(self.control_start()..)?;
        let away = run.iter().rposition(|state| state.norm() > CLOSE);
        let first = away.map_or(0, |k| k + 1);
        (first < run.len()).then_some(first as f64 * DT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECORDING: Recording = Recording {
        world: World::Ground,
        seconds: 20.0,
        wiggle: 0.5,
        feedback: 0.0,
        noise: 0.002,
    };
    const METHOD: Method = Method {
        kind: Kind::Sindyc,
        order: 3,
        threshold: 0.1,
    };

    #[test]
    fn records_then_tests_then_controls() {
        let mut story = Story::new(RECORDING, METHOD);
        let mut phases = vec![story.phase()];
        while story.phase() != Phase::Over {
            story.advance(1);
            if phases.last() != Some(&story.phase()) {
                phases.push(story.phase());
            }
        }
        let all = [Phase::Record, Phase::Test, Phase::Control, Phase::Over];
        assert_eq!(phases, all);
        assert_eq!(story.samples().len(), 400);
        assert_eq!(story.predicted().len(), 241);
        assert_eq!(story.prediction(), None);
        assert!(story.pushes()[640..].iter().all(|u| u.abs() <= MOST));
    }

    #[test]
    fn the_size_of_the_steps_does_not_matter() {
        let (mut slow, mut fast) = (Story::new(RECORDING, METHOD), Story::new(RECORDING, METHOD));
        for _ in 0..800 {
            slow.advance(1);
        }
        for _ in 0..50 {
            fast.advance(16);
        }
        assert_eq!(slow.states(), fast.states());
        assert_eq!(slow.predicted(), fast.predicted());
    }

    #[test]
    fn looking_again_keeps_the_measurements() {
        let mut story = Story::new(RECORDING, METHOD);
        story.advance(700);
        let samples = story.samples().to_vec();
        story.look_again(Method {
            threshold: 0.3,
            ..METHOD
        });
        assert_eq!(story.phase(), Phase::Test);
        assert_eq!(story.samples(), samples);
        story.look_again(METHOD);
        story.advance(300);
        let mut direct = Story::new(RECORDING, METHOD);
        direct.advance(700);
        assert_eq!(story.states(), direct.states());
    }

    #[test]
    fn nothing_breaks_without_an_equation() {
        let recording = Recording {
            seconds: 1.0,
            ..RECORDING
        };
        let mut story = Story::new(recording, METHOD);
        story.advance(10_000);
        assert!(story.found().is_none());
        assert_eq!(story.phase(), Phase::Over);
        assert!(story.lost_after().is_some());
        assert_eq!(story.arrived_after(), None);
    }
}
