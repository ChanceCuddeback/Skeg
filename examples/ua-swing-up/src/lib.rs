//! Shared pieces for the swing-up by energy shaping and partial feedback linearization examples.

use skeg::{
    Controller, Elapsed, Policy,
    feedback::StateFeedback,
    nalgebra::{SVector, Vector1},
    region::{Region, Stage, Switch},
};
use skeg_lab_optimal::System;

/// What a stage does: hold the top, or get there.
#[derive(Clone, Copy, Debug)]
pub enum Law<const N: usize, P> {
    /// The LQR at the top.
    Hold(StateFeedback<f64, N, 1>),
    /// Energy shaping.
    Pump(P),
}

impl<const N: usize, P> Policy for Law<N, P>
where
    P: Policy<Scalar = f64, State = SVector<f64, N>, Command = Vector1<f64>>,
{
    type Scalar = f64;
    type State = SVector<f64, N>;
    type Command = Vector1<f64>;

    fn command(&self, x: &SVector<f64, N>, age: f64) -> Option<Vector1<f64>> {
        match self {
            Self::Hold(hold) => Policy::command(hold, x, age),
            Self::Pump(pump) => pump.command(x, age),
        }
    }
}

/// The list for the switch: hold the top if the state is in the region, and pump everywhere else.
pub fn stages<const N: usize, P>(
    top: Region<f64, N>,
    hold: StateFeedback<f64, N, 1>,
    pump: P,
) -> [Stage<'static, f64, N, 1, Law<N, P>>; 2] {
    [
        Stage::Hold {
            region: top,
            policy: Law::Hold(hold),
        },
        Stage::Hold {
            region: Region::everywhere(),
            policy: Law::Pump(pump),
        },
    ]
}

/// One simulated run.
#[derive(Clone, Debug)]
pub struct Run<const N: usize> {
    /// Times in seconds.
    pub times: Vec<f64>,
    /// The states then.
    pub states: Vec<SVector<f64, N>>,
    /// The commands from there on.
    pub commands: Vec<f64>,
    /// When the LQR took over for the last time.
    pub caught: Option<f64>,
    /// How often it took over.
    pub catches: usize,
}

/// Lets the switch steer, with a command each `period` seconds.
///
/// # Panics
///
/// If the switch has no answer.
pub fn run<const N: usize, P>(
    system: &impl System<N, 1>,
    stages: &[Stage<'_, f64, N, 1, Law<N, P>>],
    start: SVector<f64, N>,
    period: f64,
    seconds: f64,
) -> Run<N>
where
    P: Policy<Scalar = f64, State = SVector<f64, N>, Command = Vector1<f64>>,
{
    run_through(system, stages, start, period, seconds, |_, wanted| *wanted)
}

/// The same, but each command goes through a filter, which gets the state and what the switch wants.
///
/// # Panics
///
/// If the switch has no answer.
pub fn run_through<const N: usize, P>(
    system: &impl System<N, 1>,
    stages: &[Stage<'_, f64, N, 1, Law<N, P>>],
    start: SVector<f64, N>,
    period: f64,
    seconds: f64,
    mut filter: impl FnMut(&SVector<f64, N>, &Vector1<f64>) -> Vector1<f64>,
) -> Run<N>
where
    P: Policy<Scalar = f64, State = SVector<f64, N>, Command = Vector1<f64>>,
{
    let mut control = Switch::new(stages);
    let mut run = Run {
        times: Vec::new(),
        states: Vec::new(),
        commands: Vec::new(),
        caught: None,
        catches: 0,
    };
    let (mut x, mut stage) = (start, usize::MAX);
    for k in 0..(seconds / period).round() as usize {
        let time = k as f64 * period;
        let choice = control
            .step(&x, Elapsed::seconds(period))
            .expect("the pump works everywhere");
        if choice.stage != stage {
            stage = choice.stage;
            run.caught = (stage == 0).then_some(time);
            run.catches += usize::from(stage == 0);
        }
        run.times.push(time);
        run.states.push(x);
        let command = filter(&x, &choice.command);
        run.commands.push(command[0]);
        x = system.step(&x, &command, period);
    }
    run
}
