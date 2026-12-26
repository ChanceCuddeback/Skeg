//! Emphatic TD on Baird's counterexample (Sutton & Barto, 2nd ed., Fig. 11.6).
//!
//! One-step emphatic TD in expectation, step size 0.03, interest 1 in every state.
//! The emphasis starts at zero and grows until the seventh state, where the target
//! policy stays, outweighs the others by far. The updates are then effectively
//! on-policy, and the root value error goes to zero after a first overshoot. The
//! weights themselves do not go to zero: any point where all seven values vanish will do.
//!
//! This is the expected update only. In the sampled algorithm the emphasis is a running
//! product of ratios that are 7 or 0. It is usually small and now and then enormous, and
//! an update multiplied by it overshoots by far. The program prints how a batch of
//! sampled runs ends with the same step size: none of them converges.
//!
//! Run: `cargo run --release -p sb11-off-policy --bin baird_emphatic`

use rand::{SeedableRng, rngs::StdRng};
use sb11_off_policy::{History, show};
use skeg_lab_core::stats::median;
use skeg_lab_plot::{Figure, LinePlot};
use skeg_lab_rl::off_policy::{Counterexample, EmphaticTd};

const ALPHA: f64 = 0.03;
const SWEEPS: usize = 1000;
const RUNS: u64 = 200;

fn main() -> anyhow::Result<()> {
    let task = Counterexample::baird();
    let problem = task.problem();
    let n = problem.num_states();

    let mut w = Counterexample::baird_initial_weights();
    let mut f = vec![0.0; n];
    let mut history = History::default();
    let row = |w: &[f64]| [w, &[problem.ve(w).sqrt()]].concat();
    history.push(&row(&w));
    for sweep in 1..=SWEEPS {
        problem.emphatic_sweep(&mut w, &mut f, &vec![1.0; n], ALPHA);
        history.push(&row(&w));
        if [10, 100, 300, SWEEPS].contains(&sweep) {
            println!("Sweep {sweep:>4}: √VE = {:.2e}", problem.ve(&w).sqrt());
        }
    }
    println!("Final weights: {}", show(&w));
    println!(
        "Expected emphasis: {:.0} in the upper states, {:.0} in the lower one",
        f[0] * n as f64,
        f[n - 1] * n as f64
    );

    // The same algorithm from samples.
    let finals: Vec<f64> = (0..RUNS)
        .map(|seed| {
            let mut env = task.clone();
            let mut rng = StdRng::seed_from_u64(seed);
            let mut w = Counterexample::baird_initial_weights();
            let mut learner = EmphaticTd::new();
            for _ in 0..SWEEPS {
                let (_, _, step) = env.next_step(&mut rng);
                learner.update(&mut w, &step, 1.0, ALPHA, task.gamma());
            }
            problem.ve(&w).sqrt()
        })
        .collect();
    let initial = history.component(8)[0];
    let below = |limit: f64| finals.iter().filter(|&&e| e < limit).count();
    println!(
        "Sampled, {RUNS} runs of {SWEEPS} steps: median √VE = {:.1e}; {} runs below the initial {initial:.2}, {} below 0.01",
        median(finals.iter().copied()),
        below(initial),
        below(0.01)
    );

    let plot = LinePlot::new()
        .title("Expected emphatic TD on Baird's counterexample")
        .x_label("Sweeps")
        .x_range(0.0, 1.15 * SWEEPS as f64);
    let path = skeg_lab_examples::output_path("sb11", "baird_emphatic.png");
    Figure::new(1, 1)
        .panel_size(800, 480)
        .panel(history.plot(plot, &["√VE"]))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
