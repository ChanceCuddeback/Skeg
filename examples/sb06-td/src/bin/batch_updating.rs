//! Batch TD(0) and batch Monte Carlo on the random walk (S&B Fig. 6.2), and "You are
//! the predictor" (Example 6.4).
//!
//! After each new episode, all episodes so far are replayed until the values stop
//! changing. Both methods then have one definite answer for the data. Monte Carlo gives
//! the mean of the returns seen from each state, which has the smallest squared error on
//! this very data. Still, TD is closer to the true values: it gives the exact values
//! of the Markov model that fits the data best, so it also uses that the walk is Markov.
//!
//! The dots are that model solved directly. They lie on the batch TD curve. The first few
//! points are off the plot: after one episode, every state seen has value 0 or 1.
//!
//! Run: `cargo run --release -p sb06-td --bin batch_updating`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::RandomWalk;
use skeg_lab_rl::td_control::{BatchConfig, Episode, batch_mc, batch_td, certainty_equivalence};

const RUNS: u64 = 100;
const EPISODES: usize = 100;

/// Batch settings for `episodes`. The increments of a sweep are summed, so the step
/// size must shrink as data comes in; one over the number of steps is always stable.
fn config(episodes: &[Episode]) -> BatchConfig {
    let steps: usize = episodes.iter().map(|e| e.rewards.len()).sum();
    BatchConfig {
        alpha: 1.0 / steps as f64,
        gamma: 1.0,
        tol: 1e-5,
        max_sweeps: 100_000,
    }
}

fn predictor() {
    let episode = |states: &[usize], rewards: &[f64]| Episode {
        states: states.to_vec(),
        rewards: rewards.to_vec(),
        terminated: true,
    };
    // A = 0, B = 1, terminal = 2.
    let mut episodes = vec![episode(&[0, 1, 2], &[0.0, 0.0]), episode(&[1, 2], &[0.0])];
    episodes.extend((0..6).map(|_| episode(&[1, 2], &[1.0])));
    let cfg = BatchConfig {
        tol: 1e-10,
        ..config(&episodes)
    };
    let (mut td, mut mc) = ([0.0; 3], [0.0; 3]);
    batch_td(&episodes, &mut td, &cfg);
    batch_mc(&episodes, &mut mc, &cfg);
    println!("You are the predictor (Example 6.4):");
    println!("  batch TD: V(A) = {:.3}, V(B) = {:.3}", td[0], td[1]);
    println!("  batch MC: V(A) = {:.3}, V(B) = {:.3}", mc[0], mc[1]);
}

fn main() -> anyhow::Result<()> {
    predictor();

    let mut td_error = vec![0.0; EPISODES];
    let mut mc_error = vec![0.0; EPISODES];
    let mut model_error = vec![0.0; EPISODES];
    for run in 0..RUNS {
        let mut env = RandomWalk::new(5, 0.0);
        let mut rng = StdRng::seed_from_u64(run);
        let mut episodes: Vec<Episode> = Vec::new();
        // Each batch starts from the previous answer; the end point does not depend on it.
        let mut td = vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0];
        let mut mc = td.clone();
        for k in 0..EPISODES {
            episodes.push(Episode::record(&mut env, |_| 0, &mut rng));
            let cfg = config(&episodes);
            batch_td(&episodes, &mut td, &cfg);
            batch_mc(&episodes, &mut mc, &cfg);
            let mut model = certainty_equivalence(&episodes, 7, 1.0);
            // States never seen keep the initial value in all three methods.
            for (s, v) in model.iter_mut().enumerate().take(5) {
                if !episodes.iter().any(|e| e.states.contains(&s)) {
                    *v = 0.5;
                }
            }
            td_error[k] += env.rms_error(&td) / RUNS as f64;
            mc_error[k] += env.rms_error(&mc) / RUNS as f64;
            model_error[k] += env.rms_error(&model) / RUNS as f64;
        }
    }

    println!("Random walk, RMS error, mean of {RUNS} runs:");
    println!("  episodes   batch TD   batch MC   model solved directly");
    for k in [1, 10, 25, 50, 100] {
        println!(
            "  {k:>8}   {:>8.3}   {:>8.3}   {:>8.3}",
            td_error[k - 1],
            mc_error[k - 1],
            model_error[k - 1]
        );
    }

    let x: Vec<f64> = (1..=EPISODES).map(|k| k as f64).collect();
    let every_fifth = |y: &[f64]| y.iter().copied().skip(4).step_by(5).collect::<Vec<_>>();
    let plot = LinePlot::new()
        .title(format!(
            "Batch updating on the random walk, mean of {RUNS} runs"
        ))
        .x_label("Episodes")
        .y_label("RMS error over the states")
        .x_range(0.0, EPISODES as f64)
        .y_range(0.0, 0.25)
        .series(Series::line(&x, &td_error).label("batch TD(0)"))
        .series(Series::line(&x, &mc_error).label("batch Monte Carlo"))
        .series(
            Series::points(&every_fifth(&x), &every_fifth(&model_error))
                .label("best-fitting Markov model, solved"),
        );
    let path = skeg_lab_examples::output_path("sb06", "batch_updating.png");
    Figure::new(1, 1)
        .panel_size(760, 460)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
