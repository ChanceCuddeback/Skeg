//! Where noise takes a system in the long run (the notes' examples "Discretized cubic polynomial w/ noise", which is left open there,
//! "The Cubic Polynomial + Noise" and "The Stochastic Van der Pol Oscillator").
//!
//! `metastable.png`:
//!
//! * Top left: the bistable system `x' = x − x³` with noise. The distribution settles in both valleys. Dots are a simulation, and the dashed line is
//!   `exp(−2U/σ²)`, the law for infinitely short steps. The peaks of the real one are a bit lower, because steps are 0.1 s long.
//! * Top right: the same system the other way around, `x' = −x + x³`. Everything gets lost sooner or later, but until then the distribution keeps its shape.
//! * Bottom left: how rarely that happens. Half the noise turns minutes into more than the age of the universe. The dots at the top are simulated
//!   failures: simulations end where it becomes interesting.
//! * Bottom right: the stochastic Van der Pol oscillator. The noise spreads the state along the whole limit cycle, and it stays
//!   longest where the motion is slow.
//!
//! Run: `cargo run --release -p ua-robust --bin metastable`

use rand::{SeedableRng, rngs::StdRng};
use skeg::nalgebra::{DVector, Vector1, Vector2};
use skeg_lab_core::Mat;
use skeg_lab_optimal::{
    System,
    stochastic::{Cells, Chain, Edge},
    systems::VanDerPol,
};
use skeg_lab_plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use ua_robust::normal;

/// The step of the notes, in seconds.
const H: f64 = 0.1;

fn valleys(x: f64) -> f64 {
    x + H * (x - x.powi(3))
}

fn hollow(x: f64) -> f64 {
    x + H * (x.powi(3) - x)
}

fn chain(step: fn(f64) -> f64, sigma: f64, half: f64, count: usize, edge: Edge) -> Chain<1> {
    let cells = Cells::new(Vector1::new(-half), Vector1::new(half), [count]);
    Chain::new(cells, |x| x.map(step), Vector1::new(H * sigma), edge)
}

fn centers(chain: &Chain<1>) -> Vec<f64> {
    (0..chain.cells().len())
        .map(|i| chain.cells().center(i)[0])
        .collect()
}

fn two_valleys(rng: &mut StdRng) -> LinePlot {
    let sigma = 1.5;
    let chain = chain(valleys, sigma, 2.5, 500, Edge::Keep);
    let xs = centers(&chain);
    let volume = chain.cells().volume();
    let settled = chain.stationary().expect("both valleys are within reach");
    let density: Vec<f64> = settled.iter().map(|p| p / volume).collect();
    // Noise of H σ per step has the density H σ² per second.
    let law: Vec<f64> = xs
        .iter()
        .map(|x| (-2.0 * (0.25 * x.powi(4) - 0.5 * x * x) / (H * sigma * sigma)).exp())
        .collect();
    let sum: f64 = law.iter().sum::<f64>() * volume;
    let law: Vec<f64> = law.iter().map(|p| p / sum).collect();

    let (steps, bins) = (4_000_000, 50);
    let (mut x, mut counts) = (1.0, vec![0.0; bins]);
    for _ in 0..steps {
        x = valleys(x) + H * sigma * normal(rng);
        let bin = ((x + 2.5) / 5.0 * bins as f64) as usize;
        counts[bin.min(bins - 1)] += 1.0 / (f64::from(steps) * 5.0 / bins as f64);
    }
    let places: Vec<f64> = (0..bins)
        .map(|k| -2.5 + 5.0 * (k as f64 + 0.5) / bins as f64)
        .collect();
    LinePlot::new()
        .title("Two valleys: where it settles")
        .x_label("x")
        .y_label("density")
        .y_range(0.0, 1.3)
        .series(Series::line(&xs, &density).label("Markov chain"))
        .series(Series::points(&places, &counts).label("simulation"))
        .series(Series::line(&xs, &law).dashed().label("exp(-2U/s^2)"))
}

fn before_the_failure() -> LinePlot {
    let chain = chain(hollow, 1.5, 1.5, 400, Edge::Lose);
    let xs = centers(&chain);
    let start = 0.6;
    let mut p = DVector::zeros(xs.len());
    p[chain
        .cells()
        .find(&Vector1::new(start))
        .expect("in the box")] = 1.0;
    let mut plot = LinePlot::new()
        .title("One valley with edges: not lost yet")
        .x_label("x")
        .y_label("density of the rest")
        .y_range(0.0, 3.6);
    let mut done = 0;
    for steps in [3, 10, 200] {
        for _ in done..steps {
            p = chain.step(&p);
        }
        done = steps;
        let left = p.sum();
        let density: Vec<f64> = p
            .iter()
            .map(|p| p / left / chain.cells().volume())
            .collect();
        let label = format!("{:.1} s, {:.0} % left", f64::from(steps) * H, 100.0 * left);
        plot = plot.series(Series::line(&xs, &density).label(label));
    }
    let slow = chain.metastable().expect("it can be lost");
    let density: Vec<f64> = slow
        .distribution
        .iter()
        .map(|p| p / chain.cells().volume())
        .collect();
    plot.series(Series::line(&xs, &density).dashed().label("metastable"))
}

fn rates(rng: &mut StdRng) -> LinePlot {
    let sigmas: Vec<f64> = (0..15).map(|k| 0.3 + 0.1 * f64::from(k)).collect();
    println!("Mean time to failure in the valley with edges:");
    let times: Vec<f64> = sigmas
        .iter()
        .map(|&sigma| {
            // Cells of a quarter of the noise or less.
            let slow = chain(hollow, sigma, 1.5, 500, Edge::Lose).metastable();
            H / slow.expect("it can be lost").rate
        })
        .collect();
    for (sigma, time) in sigmas
        .iter()
        .zip(&times)
        .filter(|(s, _)| [0.3, 0.6, 0.9, 1.5].iter().any(|w| (*s - w).abs() < 1e-9))
    {
        println!(
            "  σ = {sigma:.1}: {time:.2e} s = {:.1e} years",
            time / 3.156e7
        );
    }
    let simulated = [1.1, 1.3, 1.5, 1.7];
    let found: Vec<f64> = simulated
        .iter()
        .map(|sigma| {
            let runs = 400;
            let mut steps = 0_u64;
            for _ in 0..runs {
                let mut x: f64 = 0.0;
                while x.abs() < 1.5 {
                    x = hollow(x) + H * sigma * normal(rng);
                    steps += 1;
                }
            }
            steps as f64 * H / f64::from(runs)
        })
        .collect();
    LinePlot::new()
        .title("One valley with edges: mean time to failure")
        .x_label("noise")
        .y_label("s")
        .log_y(true)
        .series(Series::line(&sigmas, &times).label("Markov chain"))
        .series(Series::points(&simulated, &found).label("simulation"))
}

fn van_der_pol() -> ImagePlot {
    let count = 90;
    let cells = Cells::new(
        Vector2::new(-3.0, -3.8),
        Vector2::new(3.0, 3.8),
        [count, count],
    );
    // 0.05 s at a time, with a noise of density 0.25.
    let (dt, sigma) = (0.05, 0.5);
    let system = VanDerPol::default();
    let noise = Vector2::new(0.0, sigma * f64::sqrt(dt));
    let step = |x: &Vector2<f64>| system.step(x, &Vector1::zeros(), dt);
    let chain = Chain::with_starts(cells, step, noise, Edge::Keep, 4);
    let mut p = DVector::zeros(cells.len());
    p[cells
        .find(&Vector2::new(-0.1144, 2.0578))
        .expect("on the cycle")] = 1.0;
    let settled = chain.settle(&p, 1e-7, 100_000).expect("it mixes");
    let most = settled.max();
    println!(
        "Van der Pol: the most likely cell is {:.1} times as likely as the mean",
        most * cells.len() as f64
    );
    let image = Mat::from_fn(count, count, |i, j| {
        settled[(count - 1 - i) * count + j].sqrt()
    });
    ImagePlot::new(image)
        .title("Van der Pol: q (across), velocity (up)")
        .colormap(Colormap::Viridis)
}

fn main() -> anyhow::Result<()> {
    let mut rng = StdRng::seed_from_u64(1);
    let path = skeg_lab_examples::output_path("ua-robust", "metastable.png");
    Figure::new(2, 2)
        .panel_size(600, 440)
        .panel(two_valleys(&mut rng))
        .panel(before_the_failure())
        .panel(rates(&mut rng))
        .panel(van_der_pol())
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
