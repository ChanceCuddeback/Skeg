//! A pendulum that should swing up, and what the solver thinks on the way to a plan.
//!
//! The problem is solved by direct collocation ([`Problem::collocate`] does the same): the unknowns are angle, speed and
//! torque at some moments, the knots, and the duration. That each knot follows from the one before is only an equation
//! that has to hold in the end. Until then, there are gaps, and they are what this module makes visible.

use std::{cell::RefCell, f64::consts::PI};

use skeg_lab_optimal::{
    System, Trajectory,
    nalgebra::{DVector, Matrix1, Vector1, Vector2},
    nlp::{Entry, Program, Range, Reason, Sqp},
    systems::Pendulum,
    transcription::{self, Limits, Problem, Rule},
};

/// Angle (rad, 0 is down) and speed (rad/s).
pub type State = Vector2<f64>;

/// Upright and at rest.
pub const TOP: State = State::new(PI, 0.0);
/// The shortest and the longest plan, in s.
const DURATION: Range = (0.5, 10.0);
/// After so many rounds, the solver gives up.
const ROUNDS: usize = 150;
/// How long a step of a simulation is at most, in s.
const STEP: f64 = 0.02;

/// Where the search starts: straight lines from hanging over some points to upright.
#[derive(Clone, Debug, PartialEq)]
pub struct Guess {
    /// The points in between, at equal distances in time.
    pub via: Vec<State>,
    /// How long it takes, in s.
    pub seconds: f64,
}

impl Guess {
    /// All points, also the first and the last one.
    pub fn points(&self) -> Vec<State> {
        let mut points = vec![State::zeros()];
        points.extend(&self.via);
        points.push(TOP);
        points
    }

    fn for_solver(&self) -> transcription::Guess<2, 1> {
        let states = self.points();
        let parts = (states.len() - 1) as f64;
        transcription::Guess {
            times: (0..states.len())
                .map(|k| self.seconds * k as f64 / parts)
                .collect(),
            inputs: vec![Vector1::zeros(); states.len()],
            states,
        }
    }
}

/// What to plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Task {
    /// How many moments the plan is made of.
    pub knots: usize,
    /// The largest torque to either side, in N m.
    pub torque: f64,
    /// What a second costs, compared to a torque of 1 N m for a second.
    pub price: f64,
    /// Where the search starts.
    pub guess: Guess,
}

impl Task {
    fn problem(&self) -> Problem<Pendulum, 2, 1> {
        let mut problem = Problem::new(Pendulum::default(), self.knots, DURATION);
        problem.start = Limits::at(State::zeros());
        problem.end = Limits::at(TOP);
        problem.input = Limits::within(Vector1::new(self.torque));
        problem.cost.input = Matrix1::new(1.0);
        problem.cost.time = self.price;
        problem
    }

    /// The guess, as the solver sees it.
    pub fn first(&self) -> Frame {
        let problem = self.problem();
        let direct = problem.direct(Rule::Collocation);
        let x = direct.pack(&self.guess.for_solver());
        Frame::new(&problem, &x)
    }

    /// Solves it, and keeps every thought.
    pub fn solve(&self) -> Film {
        let problem = self.problem();
        let direct = problem.direct(Rule::Collocation);
        let recorder = Recorder {
            program: &direct,
            seen: RefCell::default(),
        };
        let solver = Sqp {
            iterations: ROUNDS,
            ..Sqp::default()
        };
        let answer = solver.solve(&recorder, &direct.pack(&self.guess.for_solver()));
        let (last, outcome) = match answer {
            Ok(best) => (best.x, Outcome::Solved),
            Err(stuck) => (stuck.last.x, Outcome::Stuck(stuck.reason)),
        };
        let mut seen = recorder.seen.into_inner();
        if seen.last() != Some(&last) {
            seen.push(last);
        }
        let frames = seen.iter().map(|x| Frame::new(&problem, x)).collect();
        Film { frames, outcome }
    }
}

/// Passes everything on, and writes down where the solver is in each round.
struct Recorder<'a, P> {
    program: &'a P,
    seen: RefCell<Vec<DVector<f64>>>,
}

impl<P: Program> Program for Recorder<'_, P> {
    fn limits(&self) -> Vec<Range> {
        self.program.limits()
    }

    fn targets(&self) -> Vec<Range> {
        self.program.targets()
    }

    fn cost(&self, x: &DVector<f64>) -> f64 {
        self.program.cost(x)
    }

    fn gradient(&self, x: &DVector<f64>) -> DVector<f64> {
        self.program.gradient(x)
    }

    fn constraints(&self, x: &DVector<f64>) -> DVector<f64> {
        self.program.constraints(x)
    }

    fn jacobian(&self, x: &DVector<f64>) -> Vec<Entry> {
        self.program.jacobian(x)
    }

    /// The solver asks for this once in each round, at the point where it is. Steps that it only tries out have none.
    fn curvature(&self, x: &DVector<f64>, y: &DVector<f64>) -> Option<Vec<Entry>> {
        self.seen.borrow_mut().push(x.clone());
        self.program.curvature(x, y)
    }
}

/// What the solver has after a round.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// The knots: angle, speed and torque at each moment.
    pub path: Trajectory<2, 1>,
    /// What a real pendulum would do from each knot to the time of the next one, with the torque of the plan.
    pub flights: Vec<Vec<State>>,
    /// What it costs.
    pub cost: f64,
}

impl Frame {
    fn new(problem: &Problem<Pendulum, 2, 1>, x: &DVector<f64>) -> Self {
        let direct = problem.direct(Rule::Collocation);
        let duration = x[x.len() - 1];
        let times: Vec<f64> = problem.mesh.iter().map(|part| part * duration).collect();
        let (states, torques) = (0..times.len()).map(|k| direct.knot(x, k)).unzip();
        let path = Trajectory::new(&problem.system, times, states, torques);
        let flights = path
            .times
            .windows(2)
            .zip(&path.states)
            .map(|(ends, from)| {
                let steps = ((ends[1] - ends[0]) / STEP).ceil().max(1.0);
                let dt = (ends[1] - ends[0]) / steps;
                let torque = |t: f64, _: &State| path.input(ends[0] + t + 0.5 * dt);
                problem.system.simulate(from, dt, steps as usize, torque)
            })
            .collect();
        Self {
            cost: direct.cost(x),
            path,
            flights,
        }
    }

    /// From where the pendulum really ends up to where the plan goes on, for each pair of knots.
    pub fn gaps(&self) -> impl Iterator<Item = [State; 2]> + '_ {
        self.flights
            .iter()
            .zip(&self.path.states[1..])
            .map(|(flight, next)| [flight[flight.len() - 1], *next])
    }

    /// The largest gap, in rad or rad/s.
    pub fn worst_gap(&self) -> f64 {
        self.gaps()
            .map(|[end, next]| (next - end).amax())
            .fold(0.0, f64::max)
    }
}

/// How the search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// No small change makes the plan cheaper.
    Solved,
    /// It found no plan.
    Stuck(Reason),
}

/// All that the solver thought, from the guess to the end.
#[derive(Clone, Debug, PartialEq)]
pub struct Film {
    /// One for each round. The first one is the guess.
    pub frames: Vec<Frame>,
    /// How it ended.
    pub outcome: Outcome,
}

impl Film {
    /// The last frame.
    pub fn last(&self) -> &Frame {
        &self.frames[self.frames.len() - 1]
    }

    /// The plan, if there is one.
    pub fn plan(&self) -> Option<&Trajectory<2, 1>> {
        (self.outcome == Outcome::Solved).then(|| &self.last().path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task() -> Task {
        Task {
            knots: 21,
            torque: 3.0,
            price: 10.0,
            guess: Guess {
                via: vec![],
                seconds: 2.0,
            },
        }
    }

    #[test]
    fn the_film_starts_with_the_guess_and_ends_with_the_answer_of_the_library() {
        let task = task();
        let film = task.solve();
        assert_eq!(film.frames[0], task.first());
        assert_eq!(film.outcome, Outcome::Solved);
        let plan = task.problem().collocate(&task.guess.for_solver()).unwrap();
        assert_eq!(film.frames.len(), plan.optimum.iterations + 1);
        assert!((film.last().cost - plan.cost).abs() < 1e-9);
        assert_eq!(film.plan(), Some(&plan.trajectory));
    }

    #[test]
    fn the_gaps_close() {
        let film = task().solve();
        // A pendulum does not rise by itself without any speed.
        assert!(film.frames[0].worst_gap() > 1.0);
        assert!(
            film.last().worst_gap() < 0.05,
            "{}",
            film.last().worst_gap()
        );
    }

    #[test]
    fn every_frame_keeps_the_ends_and_the_limit_of_the_torque() {
        for frame in task().solve().frames {
            let path = &frame.path;
            assert!(path.states[0].amax() < 1e-9);
            assert!((path.states[20] - TOP).amax() < 1e-9);
            assert!(path.inputs.iter().all(|u| u[0].abs() <= 3.0 + 1e-9));
        }
    }

    #[test]
    fn a_motor_that_is_far_too_weak_gets_stuck_and_says_so() {
        let film = Task {
            torque: 0.5,
            ..task()
        }
        .solve();
        assert!(matches!(film.outcome, Outcome::Stuck(_)));
        assert_eq!(film.plan(), None);
        assert!(film.last().worst_gap() > 0.05);
    }

    #[test]
    fn any_guess_gives_a_film() {
        for via in [
            vec![State::new(6.0, 20.0)],
            vec![State::new(-6.0, -20.0); 4],
            vec![State::zeros(); 3],
        ] {
            for seconds in [0.5, 6.0] {
                let guess = Guess {
                    via: via.clone(),
                    seconds,
                };
                let film = Task { guess, ..task() }.solve();
                let is_finite = |f: &Frame| f.path.states.iter().all(|x| x.amax().is_finite());
                assert!(film.frames.iter().all(is_finite));
            }
        }
    }
}
