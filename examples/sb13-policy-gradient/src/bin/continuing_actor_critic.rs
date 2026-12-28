//! Actor–critic without episodes or discount (S&B §13.6): maximize the average reward.
//!
//! The book gives the algorithm but no experiment; this task is ours. A machine is in one of
//! eight states of wear. Running it earns 5 per step when new and less with wear,
//! and may wear it further. Repairing costs 6 and makes it new. It goes on forever. Repairing
//! too early wastes money, and too late means running a bad machine; the best policy
//! repairs from some level of wear on. The model is small enough to compute the average
//! reward of any policy exactly, and to try every threshold.
//!
//! * **Left**: the exact average reward `r(π)` of the policy during learning, the best possible
//!   value, and the learner's own running estimate `r̄`, which it gets from the TD errors.
//!   The step size of `r̄` matters more than it seems. The same TD errors that raise `r̄`
//!   raise the values of all visited states, and nothing pulls that common level back. If `r̄`
//!   is slow, the level climbs far before `r̄` arrives. Rarely visited states stay behind, look
//!   terrible, and the policy repairs too early to avoid them.
//! * **Middle**: the learned probability of repairing for every level of wear, next to the best
//!   threshold. States beyond the threshold are hardly visited any more, so the policy
//!   there stays undecided, and it costs nothing.
//! * **Right**: the critic's differential values against the exact ones of the learned policy,
//!   for the states that the policy visits. Only differences mean anything, so
//!   both are drawn relative to the new machine. The critic's step size is constant, so it
//!   keeps jittering around the exact values.
//!
//! Run: `cargo run --release -p sb13-policy-gradient --bin continuing_actor_critic`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_core::{Mat, linalg};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::actor_critic::{
    ContinuingActorCritic, ContinuingConfig, LinearSoftmax, MdpEnv, average_reward,
};
use skeg_lab_rl::features::OneHot;
use skeg_lab_rl::policy::TabularPolicy;
use skeg_lab_rl::{FiniteMdp, Outcome};

const LEVELS: usize = 8;
const RUN: usize = 0;
const REPAIR: usize = 1;
const RUNS: u64 = 20;
const STEPS: usize = 200_000;
/// Steps between two points of a curve.
const EVERY: usize = 1000;
const CONFIG: ContinuingConfig = ContinuingConfig {
    alpha_w: 0.05,
    alpha_theta: 0.01,
    alpha_reward: 0.02,
    lambda_w: 0.5,
    lambda_theta: 0.5,
};
/// Too small a step size for the average-reward estimate.
const SLOW_ALPHA_REWARD: f64 = 0.001;

fn machine() -> FiniteMdp {
    let outcome = |prob, next, reward| Outcome { prob, next, reward };
    let mut m = FiniteMdp::new(LEVELS, 2);
    for s in 0..LEVELS {
        let earns = 5.0 - 0.2 * (s * s) as f64;
        let worse = (s + 1).min(LEVELS - 1);
        m.set(
            s,
            RUN,
            vec![outcome(0.6, s, earns), outcome(0.4, worse, earns)],
        );
        m.set(s, REPAIR, vec![outcome(1.0, 0, -6.0)]);
    }
    m
}

type Learner = ContinuingActorCritic<LinearSoftmax<OneHot>, OneHot>;

/// The learner's policy as a table.
fn table(learner: &Learner) -> TabularPolicy {
    let mut out = TabularPolicy::uniform(LEVELS, 2);
    for s in 0..LEVELS {
        out.set(s, &learner.policy.probs(&[s as f64]));
    }
    out
}

/// The exact differential values of `policy` relative to state 0, from
/// `v(s) = r(s) − r(π) + Σ P(s' | s) v(s')` with `v(0) = 0`.
fn differential_values(mdp: &FiniteMdp, policy: &TabularPolicy) -> Vec<f64> {
    let rate = average_reward(mdp, policy);
    let mut lhs = Mat::from_fn(LEVELS, LEVELS, |i, j| if i == j { 1.0 } else { 0.0 });
    let mut rhs = Mat::from_fn(LEVELS, 1, |_, _| -rate);
    for s in 0..LEVELS {
        for a in [RUN, REPAIR] {
            for o in mdp.outcomes(s, a) {
                let p = policy.prob(s, a) * o.prob;
                lhs[(s, o.next)] -= p;
                rhs[(s, 0)] += p * o.reward;
            }
        }
    }
    // One equation follows from the others; replace it by v(0) = 0.
    for j in 0..LEVELS {
        lhs[(0, j)] = if j == 0 { 1.0 } else { 0.0 };
    }
    rhs[(0, 0)] = 0.0;
    let v = linalg::solve(lhs.as_ref(), rhs.as_ref());
    (0..LEVELS).map(|s| v[(s, 0)]).collect()
}

/// Averages over the runs.
struct Results {
    /// Exact average reward of the policy, every [`EVERY`] steps.
    rate: Vec<f64>,
    /// The learner's estimate of it.
    estimate: Vec<f64>,
    /// Final probability of repairing in each state.
    repair: Vec<f64>,
    /// The learner of the last run.
    learner: Learner,
}

fn learn(mdp: &FiniteMdp, config: ContinuingConfig) -> Results {
    let features = OneHot { n_states: LEVELS };
    let start = ContinuingActorCritic::new(LinearSoftmax::new(features, 2), features, config);
    let points = STEPS / EVERY;
    let mut results = Results {
        rate: vec![0.0; points + 1],
        estimate: vec![0.0; points + 1],
        repair: vec![0.0; LEVELS],
        learner: start.clone(),
    };
    let share = 1.0 / RUNS as f64;
    for seed in 0..RUNS {
        let mut learner = start.clone();
        let mut env = MdpEnv::new(mdp.clone(), 0);
        let mut rng = StdRng::seed_from_u64(seed);
        for k in 0..=points {
            if k > 0 {
                learner.run(&mut env, EVERY, &mut rng);
            }
            results.rate[k] += share * average_reward(mdp, &table(&learner));
            results.estimate[k] += share * learner.average_reward;
        }
        let policy = table(&learner);
        for (s, p) in results.repair.iter_mut().enumerate() {
            *p += share * policy.prob(s, REPAIR);
        }
        results.learner = learner;
    }
    results
}

fn main() -> anyhow::Result<()> {
    let mdp = machine();
    println!("Exact average reward of repairing from a level of wear on:");
    let threshold_policy = |from: usize| {
        let actions: Vec<usize> = (0..LEVELS).map(|s| usize::from(s >= from)).collect();
        TabularPolicy::deterministic(&actions, 2)
    };
    let (mut best, mut best_from) = (f64::NEG_INFINITY, 0);
    for from in 1..LEVELS {
        let rate = average_reward(&mdp, &threshold_policy(from));
        println!("  from {from}: {rate:.3}");
        if rate > best {
            (best, best_from) = (rate, from);
        }
    }

    let good = learn(&mdp, CONFIG);
    let slow = learn(
        &mdp,
        ContinuingConfig {
            alpha_reward: SLOW_ALPHA_REWARD,
            ..CONFIG
        },
    );
    let points = STEPS / EVERY;
    println!("\nMean of {RUNS} runs of {STEPS} steps:");
    println!("  uniformly random policy:   {:.3}", good.rate[0]);
    println!(
        "  learned policy:            {:.3} (best {best:.3}, repairing from {best_from})",
        good.rate[points]
    );
    println!("  its own estimate:          {:.3}", good.estimate[points]);
    println!(
        "  with a slow estimate r̄:    {:.3} (α_r = {SLOW_ALPHA_REWARD} instead of {})",
        slow.rate[points], CONFIG.alpha_reward
    );
    println!(
        "  P(repair) one level early: {:.3}, with a slow estimate {:.3}",
        good.repair[best_from - 1],
        slow.repair[best_from - 1]
    );

    let steps: Vec<f64> = (0..=points).map(|k| (k * EVERY) as f64 / 1000.0).collect();
    let wear: Vec<f64> = (0..LEVELS).map(|s| s as f64).collect();
    let progress = LinePlot::new()
        .title(format!("Average reward ({RUNS} runs)"))
        .x_label("Steps (thousands)")
        .y_label("Reward per step")
        .y_range(2.5, 4.0)
        .series(Series::line(&steps, &good.rate).label("exact r(π) of the policy"))
        .series(
            Series::line(&steps, &good.estimate)
                .width(1)
                .label("the learner's estimate"),
        )
        .series(
            Series::line(&[0.0, steps[points]], &[best, best])
                .dashed()
                .label("best policy (dashed)"),
        )
        .series(
            Series::line(&steps, &slow.rate)
                .label(format!("exact r(π), α_r = {SLOW_ALPHA_REWARD}")),
        );
    let threshold: Vec<f64> = (0..LEVELS)
        .map(|s| f64::from(u8::from(s >= best_from)))
        .collect();
    let policy = LinePlot::new()
        .title("When to repair")
        .x_label("Wear")
        .y_label("P(repair)")
        .y_range(0.0, 1.3)
        .series(Series::bars(&wear, &good.repair).label("learned (mean of runs)"))
        .series(
            Series::points(&wear, &threshold)
                .width(5)
                .label("best policy"),
        );
    let visited = &wear[..=best_from];
    let exact = differential_values(&mdp, &table(&good.learner));
    let zero = good.learner.value(&[0.0]);
    let learned: Vec<f64> = visited
        .iter()
        .map(|&s| good.learner.value(&[s]) - zero)
        .collect();
    let values = LinePlot::new()
        .title("Differential value (one run)")
        .x_label("Wear")
        .y_label("v(s) − v(0)")
        .series(Series::line(visited, &exact[..=best_from]).label("exact, for the learned policy"))
        .series(Series::points(visited, &learned).width(5).label("critic"));
    let path = skeg_lab_examples::output_path("sb13", "continuing_actor_critic.png");
    Figure::new(1, 3)
        .panel_size(480, 400)
        .panel(progress)
        .panel(policy)
        .panel(values)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
