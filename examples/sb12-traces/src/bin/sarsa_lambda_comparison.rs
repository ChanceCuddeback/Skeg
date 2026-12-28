//! Four kinds of trace for SARSA(λ) on the mountain car (Sutton & Barto Fig. 12.11).
//!
//! Return per episode, averaged over the first 20 episodes, against the step size
//! (times the number of tilings, 8) at λ = 0.9. Higher is better.
//!
//! * **accumulating**: a tile that stays active for several steps collects a trace
//!   well above 1. That multiplies the step size, so the method fails first when α grows.
//! * **replacing**: the trace stops at 1, and α can be much larger.
//! * **replacing with clearing**: the traces of the actions *not* taken are also
//!   set to zero in the tiles of the current state. On this task that hurts.
//! * **true online**: the dutch trace with its two correction terms. It is ahead of the
//!   others at small and medium step sizes, and its best return is level with that of
//!   replacing traces (the difference is within two standard errors). It fails
//!   suddenly near `α = 2/8`, where replacing traces still work.
//!
//! The setup is that of `mountain_car_lambda`. An episode that hits the limit of 5000
//! steps counts as −5000, so averages far down on the plot depend on that limit.
//!
//! Run: `cargo run --release -p sb12-traces --bin sarsa_lambda_comparison`

use sb12_traces::{CUTOFF, Sweep, TILINGS, mountain_car_features, mountain_car_steps};
use skeg_lab_plot::{Figure, LinePlot};
use skeg_lab_rl::features::FeatureMap;
use skeg_lab_rl::traces::{LinearTrace, TdLambda, TrueOnlineTd};

const RUNS: u64 = 100;
const EPISODES: usize = 20;
const LAMBDA: f64 = 0.9;
/// Curves are cut at this many steps per episode; the return is minus the steps.
const Y_MAX: f64 = 550.0;

/// Maps a step size to the mean steps per episode and its standard error.
type Run<'a> = Box<dyn Fn(f64) -> (f64, f64) + 'a>;

fn main() -> anyhow::Result<()> {
    let block = mountain_car_features().states.dim();
    let with_trace = |kind| {
        move |alpha: f64| {
            let new = |w| TdLambda::new(w, alpha, kind).with_cutoff(CUTOFF);
            mountain_car_steps(new, LAMBDA, EPISODES, RUNS)
        }
    };
    let true_online = |alpha: f64| {
        let new = |w| TrueOnlineTd::new(w, alpha).with_cutoff(CUTOFF);
        mountain_car_steps(new, LAMBDA, EPISODES, RUNS)
    };
    let methods: [(&str, Run<'_>); 4] = [
        ("true online", Box::new(true_online)),
        ("replacing", Box::new(with_trace(LinearTrace::Replacing))),
        (
            "replacing, clearing",
            Box::new(with_trace(LinearTrace::ReplacingClear { block })),
        ),
        (
            "accumulating",
            Box::new(with_trace(LinearTrace::Accumulating)),
        ),
    ];

    let mut plot = LinePlot::new()
        .title("SARSA(λ) on the mountain car, λ = 0.9")
        .x_label("α × number of tilings")
        .y_label("Return per episode, first 20 episodes")
        .x_range(0.0, 2.6)
        .y_range(-Y_MAX, -150.0);
    // Finer steps at small α, where accumulating traces work best.
    let steps: Vec<f64> = [0.1, 0.2, 0.3, 0.4, 0.5]
        .into_iter()
        .chain((3..=10).map(|i| 0.2 * f64::from(i)))
        .collect();
    println!("Best return per episode, {RUNS} runs of {EPISODES} episodes, λ = {LAMBDA}:");
    for (name, run) in &methods {
        let mut errors = Vec::new();
        let sweep = Sweep::run(&steps, Y_MAX, |x| {
            let (steps, error) = run(x / TILINGS as f64);
            errors.push(error);
            steps
        });
        let (x, y) = sweep.best();
        let k = sweep.x.iter().position(|&v| v >= x).unwrap_or(0);
        let last = (sweep.x[sweep.x.len() - 1], sweep.y[sweep.y.len() - 1]);
        println!(
            "  {name:<20} {:.0} ± {:.0} at α = {x:.1}/8;  {:.0} at α = {:.1}/8",
            -y, errors[k], -last.1, last.0
        );
        let mut curve = sweep.series(0.0, Y_MAX).label(*name);
        // The palette of the plot tells methods apart better than shades do.
        curve.color = None;
        curve.y.iter_mut().for_each(|y| *y = -*y);
        plot = plot.series(curve);
    }

    let path = skeg_lab_examples::output_path("sb12", "sarsa_lambda_comparison.png");
    Figure::new(1, 1)
        .panel_size(820, 560)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
