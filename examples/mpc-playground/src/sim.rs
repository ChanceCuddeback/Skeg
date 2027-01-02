//! A brick on ice that is pushed towards a target, once by an MPC and once by an LQR that is cut off at the
//! limit of the force.
//!
//! The force goes in and the position comes out. It stays the same for a step of [`DT`] seconds, and the motion
//! in between is exact, so nothing here depends on how often the screen is drawn.

use std::{collections::VecDeque, fmt::Debug};

use skeg::{
    Controller, Elapsed,
    design::{DesignError, lqr, sample},
    nalgebra::{Matrix1, Matrix2, RowVector2, Vector1, Vector2},
    optimize::{
        Status,
        linear::{LinearMpc, LinearTask},
        sets::Range,
    },
};

/// How long a step is, in seconds.
pub const DT: f64 = 0.2;
/// The plan lengths to choose from, in steps. The solver has its length in its type, so there is one for each.
pub const LENGTHS: [usize; 5] = [3, 5, 10, 20, 40];
/// What the controllers believe the brick weighs, in kg.
pub const BELIEVED_MASS: f64 = 1.0;
/// How much a speed of 1 m/s costs, compared to being 1 m off.
const SPEED_COST: f64 = 0.1;
/// How many old plans to remember.
const OLD_PLANS: usize = 60;

/// Position (m) and speed (m/s).
pub type State = Vector2<f64>;

/// What the controllers are told to do, and what the brick is really like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// How many steps to plan: one of [`LENGTHS`].
    pub steps: usize,
    /// How much a force of 1 N costs, compared to being 1 m off.
    pub effort: f64,
    /// The largest force, in N, to either side.
    pub force_limit: f64,
    /// The largest speed, in m/s, to either side. Only the MPC knows it.
    pub speed_limit: Option<f64>,
    /// Whether the end of a plan also counts what an LQR would pay from there on.
    pub counts_rest: bool,
    /// What the brick really weighs, in kg.
    pub mass: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            steps: 20,
            effort: 0.1,
            force_limit: 1.0,
            speed_limit: None,
            counts_rest: true,
            mass: BELIEVED_MASS,
        }
    }
}

/// What the MPC wants to do from some moment on.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// The step at which it begins.
    pub start: usize,
    /// Where the brick should be: now, and after each step.
    pub states: Vec<State>,
    /// The force in each step. Only the first one is ever used.
    pub forces: Vec<f64>,
    /// How good it is.
    pub status: Status,
}

/// One of the two bricks, and how it has done so far.
#[derive(Clone, Debug, PartialEq)]
pub struct Brick {
    /// Where it was before each step, and where it is now.
    pub states: Vec<State>,
    /// Where it was after each step. A shove comes after that, so the next step can begin with another speed.
    pub ends: Vec<State>,
    /// The force in each step that is over.
    pub forces: Vec<f64>,
    /// What it has paid: the same cost that both controllers try to keep low.
    pub cost: f64,
    /// How far it went beyond the present target, in m.
    pub overshoot: f64,
    /// The highest speed so far, in m/s.
    pub top_speed: f64,
}

impl Brick {
    fn new(state: State) -> Self {
        Self {
            states: vec![state],
            ends: Vec::new(),
            forces: Vec::new(),
            cost: 0.0,
            overshoot: 0.0,
            top_speed: state.y.abs(),
        }
    }

    /// Position and speed now.
    pub fn state(&self) -> State {
        self.states[self.states.len() - 1]
    }
}

/// An MPC of some length.
trait Planner: Debug {
    fn plan(&mut self, state: &State, target: f64, time: Elapsed<f64>) -> Option<Plan>;
}

impl<const H: usize> Planner for LinearMpc<f64, 2, 1, H, 1> {
    fn plan(&mut self, state: &State, target: f64, time: Elapsed<f64>) -> Option<Plan> {
        self.set_target(Vector2::new(target, 0.0), Vector1::zeros());
        let status = self.step(state, time)?.status;
        Some(Plan {
            start: 0,
            states: std::iter::once(*state).chain(self.states(state)).collect(),
            forces: self.inputs().iter().copied().collect(),
            status,
        })
    }
}

/// The two controllers for some settings.
#[derive(Debug)]
struct Controllers {
    planner: Box<dyn Planner>,
    gain: RowVector2<f64>,
}

impl Controllers {
    fn new(settings: &Settings) -> Result<Self, DesignError> {
        let model = sample(
            &Matrix2::new(0.0, 1.0, 0.0, 0.0),
            &Vector2::new(0.0, 1.0 / BELIEVED_MASS),
            DT,
        );
        let error = Matrix2::from_diagonal(&Vector2::new(1.0, SPEED_COST)) * DT;
        let effort = Matrix1::new(settings.effort * DT);
        let gain = lqr(&model, &error, &effort)?;
        let mut task = LinearTask::new(model, error, effort, Range::within(settings.force_limit))?;
        if !settings.counts_rest {
            task.last = error;
        }
        let fastest = settings.speed_limit.unwrap_or(f64::INFINITY);
        let task = task.with_outputs(RowVector2::new(0.0, 1.0), Range::within(fastest));
        Ok(Self {
            planner: planner(task, settings.steps)?,
            gain,
        })
    }
}

/// The MPC with the longest of the [`LENGTHS`] that is not above `steps`.
fn planner(task: LinearTask<f64, 2, 1, 1>, steps: usize) -> Result<Box<dyn Planner>, DesignError> {
    fn of<const H: usize>(task: LinearTask<f64, 2, 1, 1>) -> Result<Box<dyn Planner>, DesignError> {
        let mpc = LinearMpc::<f64, 2, 1, H, 1>::new(task, DT)?;
        Ok(Box::new(mpc.with_rounds(2000)))
    }
    match steps {
        40.. => of::<40>(task),
        20.. => of::<20>(task),
        10.. => of::<10>(task),
        5.. => of::<5>(task),
        _ => of::<3>(task),
    }
}

/// Where a brick of some mass is after `seconds` with a constant force.
pub fn slide(state: &State, force: f64, mass: f64, seconds: f64) -> State {
    let pull = force / mass;
    Vector2::new(
        state.x + state.y * seconds + 0.5 * pull * seconds * seconds,
        state.y + pull * seconds,
    )
}

/// Both bricks, their controllers, and the plan for now.
#[derive(Debug)]
pub struct Simulation {
    settings: Settings,
    target: f64,
    controllers: Controllers,
    planned: Brick,
    reacting: Brick,
    plan: Plan,
    /// The force of the LQR in the present step.
    reaction: f64,
    old: VecDeque<Plan>,
    /// The target in each step that is over.
    targets: Vec<f64>,
    /// Which way the target was when it was set.
    side: f64,
}

impl Simulation {
    /// Both bricks are at 0 and stand still.
    ///
    /// # Errors
    ///
    /// [`DesignError`] if there are no controllers for the settings.
    pub fn new(settings: Settings, target: f64) -> Result<Self, DesignError> {
        let start = State::zeros();
        let mut new = Self {
            settings,
            target,
            controllers: Controllers::new(&settings)?,
            planned: Brick::new(start),
            reacting: Brick::new(start),
            plan: Plan {
                start: 0,
                states: vec![start],
                forces: vec![0.0],
                status: Status::OutOfTime,
            },
            reaction: 0.0,
            old: VecDeque::new(),
            targets: Vec::new(),
            side: target.signum(),
        };
        new.decide(Elapsed::seconds(0.0));
        Ok(new)
    }

    /// The settings that are in use.
    pub const fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Where both should go, in m.
    pub const fn target(&self) -> f64 {
        self.target
    }

    /// The brick with the MPC.
    pub const fn planned(&self) -> &Brick {
        &self.planned
    }

    /// The brick with the LQR.
    pub const fn reacting(&self) -> &Brick {
        &self.reacting
    }

    /// The plan for now. Its first force is the one in use.
    pub const fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The force of the LQR now, in N.
    pub const fn reaction(&self) -> f64 {
        self.reaction
    }

    /// Earlier plans, the oldest one first.
    pub const fn old_plans(&self) -> &VecDeque<Plan> {
        &self.old
    }

    /// The target in each step that is over.
    pub fn targets(&self) -> &[f64] {
        &self.targets
    }

    /// How many steps are over.
    pub fn step_count(&self) -> usize {
        self.targets.len()
    }

    /// Makes new controllers if something changed, and a new plan from where the brick is.
    ///
    /// # Errors
    ///
    /// [`DesignError`] if there are none for these settings. Then nothing changes.
    pub fn change(&mut self, settings: Settings, target: f64) -> Result<(), DesignError> {
        let is_new = settings != self.settings;
        #[expect(clippy::float_cmp, reason = "whether the user moved it at all")]
        let has_moved = target != self.target;
        if is_new {
            self.controllers = Controllers::new(&settings)?;
            self.settings = settings;
        }
        if has_moved {
            self.target = target;
            self.side = (target - self.planned.state().x).signum();
            self.planned.overshoot = 0.0;
            self.reacting.overshoot = 0.0;
        }
        if is_new || has_moved {
            self.decide(Elapsed::seconds(0.0));
        }
        Ok(())
    }

    /// Changes the speed of both bricks at once, by so many m/s. Nobody saw it coming.
    pub fn shove(&mut self, speed: f64) {
        for brick in [&mut self.planned, &mut self.reacting] {
            let last = brick.states.len() - 1;
            brick.states[last].y += speed;
            brick.top_speed = brick.top_speed.max(brick.states[last].y.abs());
        }
        self.decide(Elapsed::seconds(0.0));
    }

    /// Does the first step of the plan, and makes a new one.
    pub fn advance(&mut self) {
        let forces = [self.plan.forces[0], self.reaction];
        for (brick, force) in [&mut self.planned, &mut self.reacting]
            .into_iter()
            .zip(forces)
        {
            let before = brick.state();
            let after = slide(&before, force, self.settings.mass, DT);
            let off = before.x - self.target;
            brick.cost += DT
                * (off * off
                    + SPEED_COST * before.y * before.y
                    + self.settings.effort * force * force);
            brick.overshoot = brick.overshoot.max((after.x - self.target) * self.side);
            brick.top_speed = brick.top_speed.max(after.y.abs());
            brick.states.push(after);
            brick.ends.push(after);
            brick.forces.push(force);
        }
        self.targets.push(self.target);
        if self.old.len() == OLD_PLANS {
            self.old.pop_front();
        }
        self.old.push_back(self.plan.clone());
        self.decide(Elapsed::seconds(DT));
    }

    /// Measures, plans, and sets the force of the LQR.
    fn decide(&mut self, time: Elapsed<f64>) {
        let state = self.planned.state();
        if let Some(plan) = self.controllers.planner.plan(&state, self.target, time) {
            self.plan = Plan {
                start: self.step_count(),
                ..plan
            };
        }
        let off = self.reacting.state() - Vector2::new(self.target, 0.0);
        let limit = self.settings.force_limit;
        self.reaction = -(self.controllers.gain * off).x.clamp(-limit, limit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(settings: Settings, target: f64, steps: usize) -> Simulation {
        let mut sim = Simulation::new(settings, target).unwrap();
        for _ in 0..steps {
            sim.advance();
        }
        sim
    }

    #[test]
    fn does_the_first_step_of_each_plan() {
        let mut sim = Simulation::new(Settings::default(), 4.0).unwrap();
        for k in 0..30 {
            let plan = sim.plan().clone();
            assert_eq!(plan.start, k);
            assert_eq!(plan.states.len(), plan.forces.len() + 1);
            sim.advance();
            assert!((sim.planned().forces[k] - plan.forces[0]).abs() < 1e-12);
            // The model is right, so the brick goes where the plan said.
            assert!((sim.planned().state() - plan.states[1]).norm() < 1e-9);
            assert_eq!(sim.old_plans().back(), Some(&plan));
        }
    }

    #[test]
    fn every_length_gives_a_plan_of_that_length() {
        for steps in LENGTHS {
            let settings = Settings {
                steps,
                ..Settings::default()
            };
            assert_eq!(run(settings, 4.0, 1).plan().forces.len(), steps);
        }
    }

    #[test]
    fn without_a_limit_in_the_way_both_do_the_same() {
        let settings = Settings {
            effort: 1.0,
            force_limit: 5.0,
            ..Settings::default()
        };
        let sim = run(settings, 4.0, 60);
        for (planned, reacting) in sim.planned().states.iter().zip(&sim.reacting().states) {
            assert!((planned - reacting).norm() < 0.01);
        }
        assert!((sim.planned().state() - State::new(4.0, 0.0)).norm() < 0.01);
    }

    #[test]
    fn all_settings_of_the_sliders_keep_the_limits() {
        for steps in LENGTHS {
            for effort in [0.01, 10.0] {
                for force_limit in [0.2, 5.0] {
                    for speed in [0.2, 3.0] {
                        for counts_rest in [false, true] {
                            let settings = Settings {
                                steps,
                                effort,
                                force_limit,
                                speed_limit: Some(speed),
                                counts_rest,
                                ..Settings::default()
                            };
                            let sim = run(settings, -5.0, 80);
                            let brick = sim.planned();
                            assert!(brick.top_speed < speed + 0.01, "{settings:?}: {brick:?}");
                            assert!(
                                brick.forces.iter().all(|f| f.abs() <= force_limit + 1e-9),
                                "{settings:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_shove_beyond_the_speed_limit_is_undone() {
        let settings = Settings {
            speed_limit: Some(0.5),
            ..Settings::default()
        };
        let mut sim = run(settings, 4.0, 10);
        sim.shove(2.0);
        let brick = sim.planned();
        assert!((brick.state().y - brick.ends[9].y - 2.0).abs() < 1e-12);
        assert_ne!(sim.plan().status, Status::Solved);
        // It brakes as hard as it can: no plan can do better.
        assert!((sim.plan().forces[0] + 1.0).abs() < 1e-3);
        for _ in 0..60 {
            sim.advance();
        }
        assert_eq!(sim.plan().status, Status::Solved);
        assert!((sim.planned().state() - State::new(4.0, 0.0)).norm() < 0.05);
    }

    #[test]
    fn a_new_target_replaces_the_plan_at_once_and_counts_the_overshoot_anew() {
        let mut sim = run(Settings::default(), 4.0, 60);
        assert!(sim.planned().overshoot > 0.05);
        sim.change(Settings::default(), -2.0).unwrap();
        assert!(sim.planned().overshoot.abs() < 1e-12);
        assert!(sim.plan().forces[0] < -0.9);
        for _ in 0..80 {
            sim.advance();
        }
        assert!((sim.planned().state().x + 2.0).abs() < 0.01);
        assert!((0.0..0.5).contains(&sim.planned().overshoot));
    }

    #[test]
    fn nothing_grows_without_end() {
        let sim = run(Settings::default(), 4.0, 200);
        assert_eq!(sim.old_plans().len(), OLD_PLANS);
    }
}
