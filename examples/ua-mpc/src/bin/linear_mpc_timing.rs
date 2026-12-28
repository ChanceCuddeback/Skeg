//! How long linear model predictive control takes per step, in `f32`, on this computer.
//!
//! An experiment of our own, for `skeg::optimize::linear`. A controller holds a random system, some of whose parts
//! grow by 2 % per step, at 0 while gusts push it around. Every 25 steps, one is so strong that several inputs
//! hit their limits.
//!
//! * Left: the time for one round (one pass backward and one forward) against the length of the plan. It is
//!   proportional.
//! * Right: how often a control step takes how long. Most of them only need a few rounds, because the
//!   last plan still fits. The slowest ones are cut off by `with_rounds`. That times the
//!   time of a round is what a program with deadlines has to reckon with.
//!
//! The last lines compare it with `skeg::optimize::Mpc`, which solves the same problem without knowing that it is
//! linear.
//!
//! A chip takes much longer: count with a few clock cycles for each multiplication instead of a fraction of one.
//!
//! Run: `cargo run --release -p ua-mpc --bin linear_mpc_timing`

use std::{hint::black_box, time::Instant};

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg_lab_optimal::{
    nalgebra::{Matrix1, Matrix2, SMatrix, SVector, Vector1, Vector2},
    skeg::{
        Controller, Elapsed,
        design::Sampled,
        optimize::{
            Mpc, Number, Status, Task,
            linear::{LinearMpc, LinearTask},
            sets::{Range, Set},
        },
        real::{Real, real},
    },
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_mpc::brick;

const ROUNDS: u32 = 50;
const DT: f64 = 0.02;
/// The strong gusts. With 0.5, a plan of 10 steps loses the largest system, however exact it is: it does not see
/// far enough ahead to use all inputs in time.
const GUST: f64 = 0.25;

/// The shortest of many tries, in microseconds, because other programs run as well.
fn shortest(mut f: impl FnMut()) -> f64 {
    let once = |f: &mut dyn FnMut()| {
        let start = Instant::now();
        f();
        start.elapsed().as_secs_f64() * 1e6
    };
    (0..200).map(|_| once(&mut f)).fold(f64::INFINITY, f64::min)
}

/// A random system that is a bit unstable.
fn system<const N: usize, const M: usize>(rng: &mut StdRng) -> Sampled<f64, N, M> {
    let mut random = || rng.random_range(-1.0..1.0);
    let transition = SMatrix::<f64, N, N>::from_fn(|i, j| {
        if i == j {
            1.02
        } else {
            0.1 * random() / (N as f64).sqrt()
        }
    });
    Sampled {
        transition,
        input: SMatrix::from_fn(|_, _| 0.2 * random()),
    }
}

/// The time of one round, and of each control step in a closed loop, in microseconds.
fn measure<const N: usize, const M: usize, const H: usize>() -> anyhow::Result<(f64, Vec<f64>)> {
    let mut rng = StdRng::seed_from_u64(5);
    let model = system::<N, M>(&mut rng);
    let (error, effort) = (SMatrix::identity(), SMatrix::identity() * 0.1);
    let task = LinearTask::new(model, error, effort, Range::within(1.0))?;
    let design = LinearMpc::<f64, N, M, H>::new(task, DT)?;
    let mut control = design.cast::<f32>().with_rounds(ROUNDS);
    let time = Elapsed::seconds(DT as f32);

    // With a tolerance of 0, it never settles. The difference is so many rounds, without what is around.
    let state = SVector::<f32, N>::repeat(0.3);
    let endless = control.with_tolerance(0.0);
    let run = |rounds: u32| {
        let mut control = endless.with_rounds(rounds);
        shortest(|| {
            black_box(control.step(black_box(&state), time));
        })
    };
    let round = (run(110) - run(10)) / 100.0;

    let mut state = SVector::<f64, N>::zeros();
    let (mut times, mut late, mut limited) = (Vec::new(), 0, 0);
    for k in 0..5000 {
        let input = state.cast();
        let start = Instant::now();
        let decision = control.step(black_box(&input), time);
        times.push(start.elapsed().as_secs_f64() * 1e6);
        let decision = decision.ok_or_else(|| anyhow::anyhow!("no plan"))?;
        late += usize::from(decision.status == Status::OutOfTime);
        limited += usize::from(decision.input.amax() >= 1.0);
        let size = if k % 25 == 0 { GUST } else { 0.01 };
        let gust = SVector::<f64, N>::from_fn(|_, _| size * rng.random_range(-1.0..1.0));
        state = model.transition * state + model.input * decision.input.cast() + gust;
        anyhow::ensure!(state.amax() < 100.0, "it got away");
    }
    times.sort_by(f64::total_cmp);
    let at = |part: f64| times[((times.len() - 1) as f64 * part) as usize];
    println!(
        "{N:>2} {M:>2} {H:>3}  {round:>9.2}  {:>7.1}  {:>5.1}  {:>5.1}  {:>9.1}  {:>5.1} %  {:>5.1} %  {:>6.1}",
        at(0.5),
        at(0.99),
        at(0.999),
        round * f64::from(ROUNDS),
        100.0 * late as f64 / times.len() as f64,
        100.0 * limited as f64 / times.len() as f64,
        size_of_val(&control) as f64 / 1000.0,
    );
    Ok((round, times))
}

/// The brick on ice once more, for a solver that has to find out by itself that it is linear.
struct Brick {
    last: Matrix2<f64>,
}

impl<S: Real> Task<S, 2, 1> for Brick {
    fn next<T: Number<S>>(&self, x: &Vector2<T>, u: &Vector1<T>) -> Vector2<T> {
        let dt = T::constant(real(0.1));
        let half = T::constant(real(0.005));
        Vector2::new(x[0] + x[1] * dt + u[0] * half, x[1] + u[0] * dt)
    }
    fn cost<T: Number<S>>(&self, _: usize, x: &Vector2<T>, u: &Vector1<T>) -> T {
        x[0].squared()
            + x[1].squared() * T::constant(real(0.1))
            + u[0].squared() * T::constant(real(0.1))
    }
    fn final_cost<T: Number<S>>(&self, x: &Vector2<T>) -> T {
        let p = self.last.map(|p| T::constant(real(p)));
        x[0].squared() * p[(0, 0)]
            + x[0] * x[1] * (p[(0, 1)] + p[(1, 0)])
            + x[1].squared() * p[(1, 1)]
    }
    fn allowed(&self) -> impl Set<S, 1> {
        Range::within(S::one())
    }
}

/// Both solvers on the way from (-2, 0) to 0, with the same tolerance for the answer.
fn compare() -> anyhow::Result<()> {
    let error = Matrix2::new(1.0, 0.0, 0.0, 0.1);
    let task = LinearTask::new(brick(0.1), error, Matrix1::new(0.1), Range::within(1.0))?;
    let linear = LinearMpc::<f64, 2, 1, 20>::new(task, 0.1)?;
    let mut exact = linear.with_tolerance(1e-9).with_rounds(100_000);
    let mut linear = linear.cast::<f32>().with_rounds(1000);
    let mut general = Mpc::<f32, _, 2, 1, 20>::new(Brick { last: task.last }, 0.1);
    let mut state = Vector2::new(-2.0, 0.0);
    let (mut sums, mut gaps) = ([0.0; 2], [0.0_f64; 2]);
    let time = Elapsed::seconds(0.1_f32);
    for _ in 0..40 {
        let best = exact
            .step(&state, Elapsed::seconds(0.1))
            .ok_or_else(|| anyhow::anyhow!("no plan"))?
            .input;
        let x = state.cast();
        // The same step again and again, from the same memory.
        let memory = (linear.state(), general.state());
        let mut answers = [0.0_f32; 2];
        sums[0] += shortest(|| {
            linear.restore(memory.0);
            answers[0] = linear
                .step(black_box(&x), time)
                .map_or(f32::NAN, |d| d.input[0]);
        });
        sums[1] += shortest(|| {
            general.restore(memory.1);
            answers[1] = general
                .step(black_box(&x), time)
                .map_or(f32::NAN, |d| d.input[0]);
        });
        for (gap, answer) in gaps.iter_mut().zip(answers) {
            *gap = gap.max((f64::from(answer) - best[0]).abs());
        }
        state = task.model.transition * state + task.model.input * best;
    }
    println!(
        "\nThe brick with 20 steps, per control step on average, and the largest error of the input:"
    );
    for (name, (sum, gap)) in ["LinearMpc", "Mpc"].iter().zip(sums.iter().zip(gaps)) {
        println!("{name:<10} {:>6.1} µs  {gap:.4}", sum / 40.0);
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    println!(
        "Times in µs. At most {ROUNDS} rounds. Late: not settled by then. Limited: an input is at its limit.\n"
    );
    println!(
        " N  M   H  one round   median    99 %  99.9 %  all rounds     late  limited  memory (kB)"
    );
    let lengths = [10.0, 20.0, 40.0];
    let small = [
        measure::<2, 1, 10>()?,
        measure::<2, 1, 20>()?,
        measure::<2, 1, 40>()?,
    ];
    let middle = [
        measure::<6, 2, 10>()?,
        measure::<6, 2, 20>()?,
        measure::<6, 2, 40>()?,
    ];
    let large = [
        measure::<12, 4, 10>()?,
        measure::<12, 4, 20>()?,
        measure::<12, 4, 40>()?,
    ];
    let mut rounds = LinePlot::new()
        .title("One round")
        .x_label("steps in the plan")
        .y_label("µs")
        .log_y(true)
        .y_range(0.05, 100.0);
    let mut steps = LinePlot::new()
        .title("Control steps with a plan of 20 steps")
        .x_label("µs")
        .y_label("part that takes longer")
        .log_x(true)
        .log_y(true)
        .y_range(2e-4, 3.0);
    let names = [
        "2 states, 1 input",
        "6 states, 2 inputs",
        "12 states, 4 inputs",
    ];
    for (name, runs) in names.iter().zip([small, middle, large]) {
        let times = runs.each_ref().map(|run| run.0);
        rounds = rounds.series(Series::line(&lengths, &times).label(*name).width(2));
        let sorted = &runs[1].1;
        let count = sorted.len() as f64;
        let longer: Vec<f64> = (0..sorted.len()).map(|i| 1.0 - i as f64 / count).collect();
        steps = steps.series(Series::line(sorted, &longer).label(*name).width(2));
    }
    compare()?;
    let file = skeg_lab_examples::output_path("ua-mpc", "linear_mpc_timing.png");
    Figure::new(1, 2)
        .panel_size(620, 460)
        .panel(rounds)
        .panel(steps)
        .save(&file)?;
    println!("Wrote {}", file.display());
    Ok(())
}
