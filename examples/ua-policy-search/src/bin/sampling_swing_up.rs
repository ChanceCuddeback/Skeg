//! Swings up a pole on a cart by trying, in single precision, while it runs (own experiment for the notes' section
//! "Zero-order optimization", with `CartPole`).
//!
//! Every 25 ms, `SamplingMpc` tries 200 variations of its last plan of 1 s and does the first step of what came out. It
//! sees no slope. The real pole is 10 % longer and 10 % heavier than it thinks, the motor is too weak to lift
//! the pole at once, and the rail ends at 0.6 m. `Mpc`, which follows slopes, is there to compare. It needs a push,
//! because hanging straight down, left and right look the same to it.
//!
//! All swing up in about a second, by a move that nobody told them. But trying is bad at balancing: whatever
//! noise it adds, the pole falls over within the plan, so hardly any sample shows what a good one is like. The
//! line without an LQR wobbles at the top, and its force never rests. So the others hand over to an LQR within
//! 20° of upright, as the notes do for swing-ups by energy. The table says how long one decision takes on this computer,
//! and one portion of it, which is what others have to wait for.
//!
//! Run: `cargo run --release -p ua-policy-search --bin sampling_swing_up`

use core::{f64::consts::PI, task::Poll};
use std::time::{Duration, Instant};

use skeg_lab_optimal::{
    System,
    nalgebra::{Matrix1, Matrix4, SMatrix, Vector1, Vector2, Vector4},
    skeg::{
        Anytime, Controller, Elapsed,
        design::{lqr, sample},
        feedback::StateFeedback,
        optimize::{
            Mpc, Number, Task,
            sampling::{Combine, SamplingMpc},
            sets::{Range, Set},
        },
        real::{Real, real},
        sim::rk4,
    },
    systems::CartPole,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_policy_search::save;

const DT: f64 = 0.025;
const STEPS: usize = 40;
/// The strongest force in N.
const FORCE: f64 = 5.0;
/// The end of the rail in m.
const RAIL: f64 = 0.6;
/// How long it runs, in steps.
const RUN: usize = 240;

#[derive(Clone, Copy)]
struct SwingUp(CartPole);

impl<S: Real> Task<S, 4, 1, 2> for SwingUp {
    fn next<T: Number<S>>(&self, x: &Vector4<T>, u: &Vector1<T>) -> Vector4<T> {
        rk4(|x| self.0.rates::<S, T>(x, u), x, real::<S>(DT))
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector4<T>, u: &Vector1<T>) -> T {
        let c = T::constant;
        (x[1].cos() + T::one()) * c(2.0)
            + x[0].squared()
            + x[2].squared() * c(0.02)
            + x[3].squared() * c(0.005)
            + u[0].squared() * c(0.01)
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector4<T>) -> T {
        let c = T::constant;
        (x[1].cos() + T::one()) * c(40.0)
            + x[0].squared() * c(10.0)
            + x[2].squared() * c(2.0)
            + x[3].squared() * c(0.5)
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(real(FORCE))
    }
    fn excess<T: Number<S>>(&self, _: usize, x: &Vector4<T>, _: &Vector1<T>) -> Vector2<T> {
        // 5 cm of room for what the model does not know.
        let rail = T::constant(RAIL - 0.05);
        Vector2::new(x[0] - rail, -x[0] - rail)
    }
}

/// What happened in one run.
struct Report {
    states: Vec<Vector4<f64>>,
    forces: Vec<f64>,
    /// How long each decision took.
    decisions: Vec<Duration>,
    /// How long each portion took.
    portions: Vec<Duration>,
}

type Balance = StateFeedback<f32, 4, 1>;

/// An LQR for the model, close to upright.
fn balance(model: &CartPole) -> anyhow::Result<Balance> {
    let (rates, input) = model.jacobians(&Vector4::new(0.0, PI, 0.0, 0.0), &Vector1::zeros());
    let effort = Matrix1::new(0.1);
    let gain = lqr(&sample(&rates, &input, DT), &Matrix4::identity(), &effort)?;
    Ok(StateFeedback::new(gain.cast()).with_limit(FORCE as f32))
}

/// Runs a controller on the real cart. `force` takes the force out of its answer. With a `balance`, that one takes
/// over as long as the pole is close to upright and slow.
fn drive<C>(
    mut control: C,
    real: &CartPole,
    mut balance: Option<Balance>,
    force: impl Fn(C::Output) -> f32,
) -> anyhow::Result<Report>
where
    C: Anytime<Scalar = f32, Input = Vector4<f32>>,
{
    let mut state = Vector4::zeros();
    let mut report = Report {
        states: vec![state],
        forces: Vec::new(),
        decisions: Vec::new(),
        portions: Vec::new(),
    };
    let mut waited = 0.0;
    for _ in 0..RUN {
        // To the nearest upright, whichever way round it went.
        let mut off = state;
        off[1] = state[1].rem_euclid(2.0 * PI) - PI;
        let is_close = off[1].abs() < 0.35 && off[3].abs() < 3.0;
        let force = if let Some(balance) = balance.as_mut().filter(|_| is_close) {
            let command = balance.step(&off.cast(), Elapsed::seconds(DT as f32));
            command.ok_or_else(|| anyhow::anyhow!("a valid state"))?[0]
        } else {
            anyhow::ensure!(
                control.begin(&state.cast(), Elapsed::seconds(waited)),
                "a valid state"
            );
            waited = 0.0;
            let mut all = Duration::ZERO;
            let answer = loop {
                let start = Instant::now();
                let answer = control.advance();
                let took = start.elapsed();
                all += took;
                report.portions.push(took);
                if let Poll::Ready(answer) = answer {
                    break answer.ok_or_else(|| anyhow::anyhow!("no plan makes sense"))?;
                }
            };
            report.decisions.push(all);
            force(answer)
        };
        waited += DT as f32;
        let force = f64::from(force);
        state = real.step(&state, &Vector1::new(force), DT);
        report.states.push(state);
        report.forces.push(force);
    }
    Ok(report)
}

/// The value in the middle, and the one that 99 % stay below. Not the highest, because this computer does other
/// things as well.
fn micros(times: &[Duration]) -> [f64; 2] {
    let mut times: Vec<f64> = times.iter().map(|time| time.as_secs_f64() * 1e6).collect();
    times.sort_by(f64::total_cmp);
    [times[times.len() / 2], times[times.len() * 99 / 100]]
}

fn main() -> anyhow::Result<()> {
    let model = CartPole {
        cart: 0.5,
        pole: 0.1,
        length: 0.3,
        gravity: 9.81,
    };
    let real = CartPole {
        pole: 0.11,
        length: 0.33,
        ..model
    };
    let task = SwingUp(model);
    let sampling = |combine, samples, rounds| {
        SamplingMpc::<f32, _, 4, 1, STEPS, 2>::new(task, DT as f32, combine)
            .with_noise(Vector1::new(2.0), 4.0)
            .with_samples(samples, rounds)
            .with_limits(50.0)
    };
    let mut smooth = Mpc::<f32, _, 4, 1, STEPS, 2>::new(task, DT as f32).with_passes(200);
    smooth.suggest(SMatrix::from_fn(|_, k| if k < 6 { 1.0 } else { 0.0 }));

    let weighted = Combine::Weighted { temperature: 0.5 };
    let top = Some(balance(&model)?);
    let reports = [
        (
            "weighted, then LQR",
            drive(sampling(weighted, 200, 1), &real, top, |choice| {
                choice.input[0]
            })?,
        ),
        (
            "4 x 50 elites, then LQR",
            drive(sampling(Combine::Elites, 50, 4), &real, top, |choice| {
                choice.input[0]
            })?,
        ),
        (
            "best one, then LQR",
            drive(sampling(Combine::Best, 200, 1), &real, top, |choice| {
                choice.input[0]
            })?,
        ),
        (
            "weighted, no LQR",
            drive(sampling(weighted, 200, 1), &real, None, |choice| {
                choice.input[0]
            })?,
        ),
        (
            "Mpc, no LQR",
            drive(smooth, &real, None, |decision| decision.input[0])?,
        ),
    ];

    let plot = |title: &str, label: &str| {
        LinePlot::new()
            .title(title)
            .x_label("time (s)")
            .y_label(label)
    };
    let mut angles =
        plot("Angle of the pole", "half turns, 1 and -1 are upright").y_range(-1.5, 2.5);
    let mut forces = plot("Force on the cart", "force (N)").y_range(-6.0, 10.0);
    let mut carts = plot("Position of the cart", "position (m)").y_range(-0.7, 1.1);
    let mut costs = plot("Cost so far", "cost").y_range(0.0, 300.0);
    println!(
        "{:<24} up after  cost  farthest  decision (99 %)     portion (99 %)",
        ""
    );
    for (name, report) in reports {
        let time: Vec<f64> = (0..=RUN).map(|k| k as f64 * DT).collect();
        let state = |i: usize| -> Vec<f64> { report.states.iter().map(|x| x[i]).collect() };
        let angle: Vec<f64> = state(1).iter().map(|angle| angle / PI).collect();
        // From then on, it stays within 15°.
        let falls = report
            .states
            .iter()
            .rposition(|x| x[1].cos() > -(PI / 12.0).cos());
        let up = falls.map_or(0.0, |k| (k + 1) as f64 * DT);
        let up = if up > time[RUN] {
            "never".into()
        } else {
            format!("{up:.2} s")
        };
        let mut sum = 0.0;
        let running: Vec<f64> = report
            .states
            .iter()
            .zip(&report.forces)
            .map(|(x, &force)| {
                sum += Task::<f64, 4, 1, 2>::cost(&task, 0, x, &Vector1::new(force));
                sum
            })
            .collect();
        let farthest = state(0).iter().fold(0.0_f64, |most, x| most.max(x.abs()));
        let ([decision, slow], [portion, slowest]) =
            (micros(&report.decisions), micros(&report.portions));
        println!(
            "{name:<24} {up:>7} {sum:>6.1} {farthest:>6.2} m {decision:>6.0} µs ({slow:.0} µs) {portion:>9.2} µs ({slowest:.2} µs)"
        );
        angles = angles.series(Series::line(&time, &angle).label(name));
        carts = carts.series(Series::line(&time, &state(0)).label(name));
        forces = forces.series(Series::line(&time[..RUN], &report.forces).label(name));
        costs = costs.series(Series::line(&time[..RUN], &running).label(name));
    }
    let figure = Figure::new(2, 2)
        .panel_size(700, 440)
        .panel(angles)
        .panel(forces)
        .panel(carts)
        .panel(costs);
    save(&figure, "sampling_swing_up")
}
