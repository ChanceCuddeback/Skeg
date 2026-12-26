//! Off-policy prediction with traces: what is stable, and what it converges to
//! (Sutton & Barto §12.11). Not a figure of the book.
//!
//! Three states in a ring, two actions: *move* to the next state or *wait*. The
//! target policy always moves; the behavior does so too in the first two states, but
//! waits in the third 75% of the time, and so spends most of its time there. The
//! three true values are approximated with two features.
//!
//! * **left**: exact, the smallest real part of the eigenvalues of the matrix `A` in the
//!   expected update `w += α (b − A w)`. Below zero, TD(λ) diverges for every step size.
//!   A larger λ bootstraps less and cures it. With the emphatic weighting `A` is
//!   positive definite for every λ.
//! * **middle**: the value error of the solutions of `A w = b` (lines, exact) and of what the
//!   algorithms learned (dots). GTD(λ) and HTD(λ) are stable where TD(λ) is not, but
//!   they look for the *same* solution, and around the λ where `A` becomes singular that
//!   solution is useless. Emphatic TD(λ) has a different and here much better one.
//!   At λ = 1 nothing is bootstrapped, and both are the smallest possible error.
//! * **right**: learning curves at λ = 0, the median of the runs. TD(0) diverges. GTD(0) and
//!   HTD(0) settle at TD's poor solution, emphatic TD(0) at its own.
//!
//! Traces have a second enemy, variance. Once around the ring multiplies the mean square
//! of the trace by `(γλ)⁶ / 0.25`, which exceeds 1 for λ > 0.88: there the methods with
//! ratios in the trace blow up at any constant step size, so the dots stop at λ = 0.8. The
//! followon trace of emphatic TD has no λ in it and has infinite variance here for every
//! λ. It gets by with a step size ten times smaller, and is summarized by medians.
//! A constant step size also leaves a small bias in GTD(0): its dot moves to the line
//! as α shrinks.
//!
//! Errors are weighted by how often the behavior visits a state, and are relative to
//! predicting zero everywhere.
//!
//! Run: `cargo run --release -p sb12-traces --bin off_policy_traces`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_core::faer;
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::features::FeatureVec;
use skeg_lab_rl::policy::TabularPolicy;
use skeg_lab_rl::traces::{
    EmphaticTd, GtdLambda, HtdLambda, LinearPrediction, LinearTrace, TdLambda, TraceLearner,
    predict_continuing, stationary_distribution,
};
use skeg_lab_rl::{FiniteMdp, Outcome};

const RUNS: u64 = 7;
const STEPS: usize = 2_000_000;
/// Points per learning curve.
const CHUNKS: usize = 200;
const GAMMA: f64 = 0.9;

struct Ring {
    mdp: FiniteMdp,
    features: Vec<FeatureVec>,
    behavior: TabularPolicy,
    target: TabularPolicy,
    visits: Vec<f64>,
}

impl Ring {
    fn new() -> Self {
        let mut mdp = FiniteMdp::new(3, 2);
        for (s, reward) in [1.0, 1.0, -1.0].into_iter().enumerate() {
            for (a, next) in [(s + 1) % 3, s].into_iter().enumerate() {
                let certain = Outcome {
                    prob: 1.0,
                    next,
                    reward,
                };
                mdp.set(s, a, vec![certain]);
            }
        }
        let target = TabularPolicy::deterministic(&[0; 3], 2);
        let mut behavior = target.clone();
        behavior.set(2, &[0.25, 0.75]);
        Self {
            visits: stationary_distribution(&mdp, &behavior),
            mdp,
            features: vec![
                vec![(0, 3.0), (1, 0.5)],
                vec![(1, 3.0)],
                vec![(0, 1.0), (1, 1.0)],
            ],
            behavior,
            target,
        }
    }

    fn problem(&self, lambda: f64) -> LinearPrediction {
        LinearPrediction::new(
            &self.mdp,
            &self.target,
            &self.features,
            2,
            vec![GAMMA; 3],
            vec![lambda; 3],
        )
    }

    /// Value error of `w`, relative to that of `w = 0`.
    fn error(&self, problem: &LinearPrediction, w: &[f64]) -> f64 {
        problem.value_error(&self.visits, w) / problem.value_error(&self.visits, &[0.0; 2])
    }

    /// Error after each chunk of one long run, and the median weights of its second half.
    fn learn(
        &self,
        problem: &LinearPrediction,
        learner: &mut dyn TraceLearner,
        seed: u64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut state = 0;
        let mut curve = Vec::with_capacity(CHUNKS);
        let mut late = [Vec::new(), Vec::new()];
        learner.start_episode();
        for chunk in 0..CHUNKS {
            state = predict_continuing(
                &self.mdp,
                problem,
                &self.features,
                (&self.behavior, &self.target),
                learner,
                STEPS / CHUNKS,
                state,
                &mut rng,
            );
            curve.push(self.error(problem, learner.weights()));
            if chunk >= CHUNKS / 2 {
                for (values, &w) in late.iter_mut().zip(learner.weights()) {
                    values.push(w);
                }
            }
        }
        (curve, late.map(median).to_vec())
    }
}

fn learner(name: &str) -> Box<dyn TraceLearner> {
    let w = vec![0.0; 2];
    match name {
        "TD" => Box::new(TdLambda::new(w, 0.0005, LinearTrace::Accumulating)),
        "GTD" => Box::new(GtdLambda::new(w, 0.0005, 0.001)),
        "HTD" => Box::new(HtdLambda::new(w, 0.0005, 0.001)),
        _ => Box::new(EmphaticTd::new(w, 0.00005)),
    }
}

fn smallest_real_part(problem: &LinearPrediction, weighting: &[f64]) -> anyhow::Result<f64> {
    let (a, _) = problem.system(weighting);
    let eigenvalues = a
        .eigenvalues()
        .map_err(|e| anyhow::anyhow!("no eigenvalues: {e:?}"))?;
    Ok(eigenvalues
        .iter()
        .map(|z: &faer::c64| z.re)
        .fold(f64::INFINITY, f64::min))
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() -> anyhow::Result<()> {
    let ring = Ring::new();
    let ones = [1.0; 3];
    println!("Behavior's state distribution: {:.3?}", ring.visits);
    println!("True values: {:.2?}", ring.problem(0.0).true_values());

    let lambdas: Vec<f64> = (0..=100).map(|i| f64::from(i) / 100.0).collect();
    let mut stability = [Vec::new(), Vec::new()];
    let mut exact = [Vec::new(), Vec::new()];
    for &lambda in &lambdas {
        let problem = ring.problem(lambda);
        let emphasis = problem.emphasis(&ring.visits, &ones);
        for (k, weighting) in [&ring.visits, &emphasis].into_iter().enumerate() {
            stability[k].push(smallest_real_part(&problem, weighting)?);
            exact[k].push(ring.error(&problem, &problem.fixed_point(weighting)));
        }
    }
    let stable_from = lambdas
        .iter()
        .zip(&stability[0])
        .find(|&(_, &e)| e > 0.0)
        .map_or(f64::NAN, |(&l, _)| l);
    println!("Off-policy TD(λ) is stable from λ = {stable_from:.2}");

    let mut left = LinePlot::new()
        .title("Stable where positive")
        .x_label("λ")
        .y_label("Smallest real part of eig(A)")
        .x_range(0.0, 1.0);
    let mut middle = LinePlot::new()
        .title("Error of the solution")
        .x_label("λ")
        .y_label("Relative value error")
        .log_y(true)
        .x_range(-0.03, 1.03)
        .y_range(0.05, 60.0);
    for (k, name) in ["behavior weighting", "emphatic weighting"]
        .into_iter()
        .enumerate()
    {
        left = left.series(Series::line(&lambdas, &stability[k]).label(name));
        middle = middle.series(Series::line(&lambdas, &exact[k]).label(name));
    }
    left = left.series(
        Series::line(&[0.0, 1.0], &[0.0, 0.0])
            .color(skeg_lab_plot::plotters::style::BLACK)
            .dashed(),
    );

    println!(
        "Relative value error, exact solution and learned ({STEPS} steps, median of {RUNS} runs):"
    );
    let shown = [0.0, 0.5, 0.8];
    for name in ["GTD", "HTD", "ETD"] {
        let mut learned = Vec::new();
        for &lambda in &shown {
            let problem = ring.problem(lambda);
            let weighting = if name == "ETD" {
                problem.emphasis(&ring.visits, &ones)
            } else {
                ring.visits.clone()
            };
            let want = ring.error(&problem, &problem.fixed_point(&weighting));
            let runs = (0..RUNS).map(|seed| {
                let (_, w) = ring.learn(&problem, learner(name).as_mut(), seed);
                ring.error(&problem, &w)
            });
            let got = median(runs.collect());
            println!("  {name}({lambda:<4})  exact {want:.3}  learned {got:.3}");
            learned.push(got);
        }
        middle =
            middle.series(Series::points(&shown, &learned).label(format!("{name}(λ), learned")));
    }

    let mut right = LinePlot::new()
        .title("Learning at λ = 0")
        .x_label("Steps (thousands)")
        .y_label("Relative value error")
        .log_y(true)
        .y_range(0.05, 60.0);
    let problem = ring.problem(0.0);
    let x: Vec<f64> = (1..=CHUNKS)
        .map(|k| (k * STEPS / CHUNKS) as f64 / 1000.0)
        .collect();
    for name in ["TD", "GTD", "HTD", "ETD"] {
        let curves: Vec<Vec<f64>> = (0..RUNS)
            .map(|seed| ring.learn(&problem, learner(name).as_mut(), seed).0)
            .collect();
        let y: Vec<f64> = (0..CHUNKS)
            .map(|k| median(curves.iter().map(|c| c[k]).collect()))
            .collect();
        let last = y[CHUNKS - 1];
        if last < 1e3 {
            println!("  {name}(0) after {STEPS} steps: {last:.3}");
        } else {
            println!("  {name}(0) after {STEPS} steps: diverged");
        }
        // Keep what fits on the plot.
        let n = y.iter().take_while(|&&e| e < 60.0).count();
        right = right.series(Series::line(&x[..n], &y[..n]).label(format!("{name}(0)")));
    }

    let path = skeg_lab_examples::output_path("sb12", "off_policy_traces.png");
    Figure::new(1, 3)
        .panel_size(560, 460)
        .panel(left)
        .panel(middle)
        .panel(right)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
