//! TDC on Baird's counterexample (Sutton & Barto, 2nd ed., Fig. 11.5).
//!
//! TD with gradient correction descends the projected Bellman error, so it does not
//! diverge: sampled on the left, expected (synchronous sweeps) on the right. Step sizes
//! 0.005 for `w` and 0.05 for the second vector `v`, which starts at zero.
//!
//! The root PBE falls to nearly zero within a few hundred steps while the root value
//! error stays near 2: the estimated values are far from the true ones, which are all 0.
//! There is no contradiction. All seven estimates end up close to one constant `c`,
//! and with `γ = 0.99` a constant has a Bellman error of only `0.01 c`. (The features
//! can represent any values here, so the projection does nothing and PBE = BE.) The
//! only point with PBE = 0 is the right answer, `VE = 0`, but the slope toward it is
//! almost flat: the program continues the expected sweeps to show how slowly the value
//! error falls.
//!
//! Run: `cargo run --release -p sb11-off-policy --bin baird_tdc`

use rand::{SeedableRng, rngs::StdRng};
use sb11_off_policy::{History, show};
use skeg_lab_plot::{Figure, LinePlot};
use skeg_lab_rl::off_policy::{Counterexample, GradientTdConfig, LinearProblem, tdc};

const STEPS: usize = 1000;

/// The weights, then √VE and √PBE.
fn record(problem: &LinearProblem, w: &[f64], history: &mut History) {
    let mut row = w.to_vec();
    row.push(problem.ve(w).sqrt());
    row.push(problem.pbe(w).sqrt());
    history.push(&row);
}

fn report(name: &str, history: &History) {
    let (w, errors) = history.last().split_at(8);
    println!(
        "{name}: √VE = {:.3}, √PBE = {:.4}, w = {}",
        errors[0],
        errors[1],
        show(w)
    );
}

fn main() -> anyhow::Result<()> {
    let mut task = Counterexample::baird();
    let problem = task.problem();
    let cfg = GradientTdConfig {
        alpha: 0.005,
        beta: 0.05,
        gamma: task.gamma(),
    };

    let mut rng = StdRng::seed_from_u64(0);
    let mut w = Counterexample::baird_initial_weights();
    let mut v = vec![0.0; w.len()];
    let mut sampled = History::default();
    record(&problem, &w, &mut sampled);
    for _ in 0..STEPS {
        let (_, _, step) = task.next_step(&mut rng);
        tdc(&mut w, &mut v, &step, &cfg);
        record(&problem, &w, &mut sampled);
    }
    report("Sampled TDC,  1000 steps ", &sampled);

    let mut w = Counterexample::baird_initial_weights();
    let mut v = vec![0.0; w.len()];
    let mut expected = History::default();
    record(&problem, &w, &mut expected);
    for _ in 0..STEPS {
        problem.tdc_sweep(&mut w, &mut v, &cfg);
        record(&problem, &w, &mut expected);
    }
    report("Expected TDC, 1000 sweeps", &expected);
    println!("  estimated values: {}", show(&problem.values(&w)));

    let mut sweeps = STEPS;
    for until in [10_000, 100_000, 1_000_000] {
        for _ in sweeps..until {
            problem.tdc_sweep(&mut w, &mut v, &cfg);
        }
        sweeps = until;
        println!(
            "  after {until:>7} sweeps: √VE = {:.3}, √PBE = {:.4}",
            problem.ve(&w).sqrt(),
            problem.pbe(&w).sqrt()
        );
    }

    let panel = |title: &str, x: &str| {
        LinePlot::new()
            .title(title)
            .x_label(x)
            .x_range(0.0, 1.25 * STEPS as f64)
            .y_range(-4.0, 11.0)
    };
    let path = skeg_lab_examples::output_path("sb11", "baird_tdc.png");
    Figure::new(1, 2)
        .panel_size(620, 460)
        .panel(sampled.plot(panel("TDC", "Steps"), &["√VE", "√PBE"]))
        .panel(expected.plot(panel("Expected TDC", "Sweeps"), &["√VE", "√PBE"]))
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
