//! How much of a guessed gradient is gradient (the notes' examples "Signal-to-noise ratio for additive Gaussian
//! noise" and "for additive uniform noise").
//!
//! * Left: the signal-to-noise ratio of one update of weight perturbation against the number of parameters.
//!   Lines are the formulas, and dots the average of many updates. It falls about as one over the number of
//!   parameters. The kind of noise only matters if there are few. Random signs are the best, which the notes
//!   do not mention, and with a single parameter they have no noise at all.
//! * Right: the distance to the best parameters for a bowl with 10 of them, median of 100 runs. Without
//!   a baseline, the cost itself drowns the signal, and some runs get lost for good. An average of the last trials as the baseline gets there
//!   with half the trials of an exact one, because that one costs a trial as well.
//!
//! Run: `cargo run --release -p ua-policy-search --bin signal_to_noise`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_optimal::{
    nalgebra::DVector,
    policy_search::{Baseline, Perturbation, WeightPerturbation},
};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use ua_policy_search::save;

/// The ratio in 20 000 updates on a slope.
fn measured(perturbation: Perturbation, parameters: usize, rng: &mut StdRng) -> f64 {
    let search = WeightPerturbation {
        perturbation,
        sigma: 0.1,
        rate: 1.0,
        baseline: Baseline::Zero,
    };
    let slope = DVector::from_fn(parameters, |i, _| (i as f64).cos());
    let here = DVector::zeros(parameters);
    let count = 20_000;
    let noise: f64 = (0..count)
        .map(|_| {
            let (update, _) = search.update(&here, 0.0, &mut |x| slope.dot(x), rng);
            (update + &slope).norm_squared()
        })
        .sum();
    slope.norm_squared() / (noise / f64::from(count))
}

fn ratios() -> LinePlot {
    let mut rng = StdRng::seed_from_u64(1);
    let mut plot = LinePlot::new()
        .title("Signal to noise of one update")
        .x_label("parameters")
        .y_label("signal-to-noise ratio")
        .log_x(true)
        .log_y(true);
    println!("Signal to noise, formula and measured:");
    for (color, (name, kind)) in PALETTE.into_iter().zip([
        ("Gaussian", Perturbation::Gaussian),
        ("uniform", Perturbation::Uniform),
        ("random signs", Perturbation::Signs),
    ]) {
        let counts = [1, 2, 3, 5, 10, 20, 50, 100];
        let x: Vec<f64> = counts.iter().map(|&n| f64::from(n)).collect();
        let formula: Vec<f64> = counts
            .iter()
            .map(|&n| kind.signal_to_noise(n as usize))
            .collect();
        let dots: Vec<f64> = counts
            .iter()
            .map(|&n| measured(kind, n as usize, &mut rng))
            .collect();
        println!(
            "  {name}, 2 parameters: {:.3} {:.3}, 100: {:.5} {:.5}",
            formula[1], dots[1], formula[7], dots[7]
        );
        plot = plot
            .series(Series::line(&x, &formula).color(color).label(name))
            .series(Series::points(&x, &dots).color(color).width(4));
    }
    plot.y_range(5e-3, 10.0)
}

fn baselines() -> LinePlot {
    const TRIALS: usize = 4000;
    const RUNS: u64 = 100;
    let cost = |x: &DVector<f64>| 5.0 + x.norm_squared();
    let mut plot = LinePlot::new()
        .title("What a baseline is worth, 10 parameters")
        .x_label("trials")
        .y_label("distance to the best parameters")
        .y_range(0.0, 7.0);
    println!(
        "Median distance after {TRIALS} trials, from {:.2}:",
        10f64.sqrt()
    );
    for (name, baseline) in [
        ("no baseline (REINFORCE)", Baseline::Zero),
        ("a second trial", Baseline::Evaluated),
        (
            "average of the last trials",
            Baseline::Estimated { weight: 0.1 },
        ),
    ] {
        let search = WeightPerturbation {
            perturbation: Perturbation::Gaussian,
            sigma: 0.1,
            rate: 2e-4,
            baseline,
        };
        let runs: Vec<Vec<f64>> = (0..RUNS)
            .map(|seed| {
                let mut rng = StdRng::seed_from_u64(seed);
                let done = search.run(DVector::from_element(10, 1.0), TRIALS, cost, &mut rng);
                // One that got out of hand is infinitely far away.
                let far = |x: &DVector<f64>| Some(x.norm()).filter(|far| far.is_finite());
                let distances = done.parameters.iter().map(far);
                distances.map(|far| far.unwrap_or(f64::INFINITY)).collect()
            })
            .collect();
        let lost = runs.iter().filter(|run| run[TRIALS] > 10.0).count();
        let middle: Vec<f64> = (0..=TRIALS)
            .map(|trial| {
                let mut all: Vec<f64> = runs.iter().map(|run| run[trial]).collect();
                all.sort_by(f64::total_cmp);
                all[all.len() / 2]
            })
            .collect();
        println!(
            "  {name}: {:.2}, and {lost} of {RUNS} runs got lost",
            middle[TRIALS]
        );
        plot = plot.series(Series::indexed(&middle).label(name));
    }
    plot
}

fn main() -> anyhow::Result<()> {
    let figure = Figure::new(1, 2)
        .panel_size(640, 500)
        .panel(ratios())
        .panel(baselines());
    save(&figure, "signal_to_noise")
}
