//! Differential semi-gradient SARSA on the access-control queue (S&B Example 10.2,
//! Fig. 10.5), next to the exact solution.
//!
//! Ten servers, customers who pay 1, 2, 4 or 8. The task never ends, so the agent
//! maximizes the average reward per step and learns that average along with the values.
//!
//! * **Top**: the learned and the exact policy. Cheap customers are only accepted when
//!   enough servers are free. The two can differ where the decision hardly matters, and
//!   on the right, where the agent has almost never been.
//! * **Bottom left**: the differential value of the best action. Solid is learned, dashed
//!   exact. They agree where the queue spends its time. With many free servers the
//!   learned values fall away from the exact ones, for lack of data.
//! * **Bottom right**: the estimate `r̄` during learning. It keeps moving by some tenths
//!   around the exact average, because each update adds `β` times an error that has the
//!   size of the values. A single reading of `r̄`, such as the one at the end of a run,
//!   can therefore be far from what the policy earns.
//!
//! "Exact" means the best policy that explores with the same `ε = 0.1`, from relative
//! value iteration on the model.
//!
//! Run: `cargo run --release -p sb10-control --bin access_control`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::control::{DifferentialConfig, DifferentialSarsa};
use skeg_lab_rl::env::{DiscreteStates, Environment};
use skeg_lab_rl::features::OneHot;
use skeg_lab_rl::queuing::{AccessControl, relative_value_iteration};

const STEPS: usize = 2_000_000;
/// `r̄` is recorded this often.
const CHUNK: usize = 10_000;
const EPSILON: f64 = 0.1;

/// Dots for accepted and rejected customers. `accept` gets the state index.
fn policy_plot(title: &str, env: &AccessControl, accept: impl Fn(usize) -> bool) -> LinePlot {
    let mut plot = LinePlot::new()
        .title(title)
        .x_label("free servers")
        .y_label("customer pays")
        .x_range(0.0, 13.0)
        .y_range(0.0, 9.0);
    for (wanted, label, color) in [(true, "accept", PALETTE[0]), (false, "reject", PALETTE[1])] {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for free in 1..=env.servers() {
            for (customer, &pays) in env.priorities().iter().enumerate() {
                if accept(env.index(free, customer)) == wanted {
                    x.push(free as f64);
                    y.push(pays);
                }
            }
        }
        plot = plot.series(Series::points(&x, &y).width(8).color(color).label(label));
    }
    plot
}

/// The fraction of time in each state while the agent acts and no longer learns.
fn visits(
    agent: &DifferentialSarsa<OneHot>,
    env: &mut AccessControl,
    rng: &mut StdRng,
) -> Vec<f64> {
    let steps = 500_000;
    let mut count = vec![0.0; env.num_states()];
    let mut obs = env.reset(rng);
    for _ in 0..steps {
        count[env.state()] += 1.0 / f64::from(steps);
        let action = agent.q.epsilon_greedy(&obs, EPSILON, rng);
        obs = env.step(action).observation;
    }
    count
}

fn main() -> anyhow::Result<()> {
    let mut env = AccessControl::default();
    let n_states = env.num_states();
    let optimal = relative_value_iteration(&env.model(), 0.0, 1e-10, 10_000);
    let exact = relative_value_iteration(&env.model(), EPSILON, 1e-10, 10_000);

    let cfg = DifferentialConfig {
        n: 1,
        alpha: 0.01,
        beta: 0.01,
        epsilon: EPSILON,
    };
    let mut agent = DifferentialSarsa::new(OneHot { n_states }, 2, cfg);
    let mut rng = StdRng::seed_from_u64(0);
    let (mut time, mut average, mut earned) = (Vec::new(), Vec::new(), Vec::new());
    for k in 1..=STEPS / CHUNK {
        earned.push(agent.run(&mut env, CHUNK, &mut rng));
        average.push(agent.average_reward);
        time.push((k * CHUNK) as f64 / 1e6);
    }
    let late = &average[average.len() / 2..];
    let mean = late.iter().sum::<f64>() / late.len() as f64;
    let (lo, hi) = late
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &r| {
            (lo.min(r), hi.max(r))
        });
    let late_earned = earned[earned.len() / 2..].iter().sum::<f64>() / late.len() as f64;
    println!("Average reward per step, one run of {STEPS} steps:");
    println!(
        "  best policy without exploration   {:.3}",
        optimal.average_reward
    );
    println!(
        "  best policy with ε = {EPSILON}          {:.3}",
        exact.average_reward
    );
    println!("  earned while learning, second half {late_earned:.3}");
    println!(
        "  estimate r̄, second half           {mean:.3} on average, from {lo:.2} to {hi:.2}; {:.2} at the end",
        agent.average_reward
    );

    // Differential values have a free constant. Match it where the agent has been.
    let learned: Vec<f64> = (0..n_states).map(|s| agent.q.max(&[s as f64])).collect();
    let mu = visits(&agent, &mut env, &mut rng);
    let offset: f64 = (0..n_states)
        .map(|s| mu[s] * (learned[s] - exact.q.max(s)))
        .sum();
    let accepts = |s: usize| {
        let q = agent.q.values(&[s as f64]);
        q[AccessControl::ACCEPT] > q[AccessControl::REJECT]
    };
    let should = |s: usize| exact.q.greedy(s) == AccessControl::ACCEPT;
    println!("\nfree servers  time there  RMS error of the values  wrong decisions");
    for free in 0..=env.servers() {
        let states: Vec<usize> = (0..4).map(|c| env.index(free, c)).collect();
        let here: f64 = states.iter().map(|&s| mu[s]).sum();
        let square: f64 = states
            .iter()
            .map(|&s| (learned[s] - offset - exact.q.max(s)).powi(2))
            .sum();
        // With no free server both actions do the same.
        let wrong = states
            .iter()
            .filter(|&&s| free > 0 && accepts(s) != should(s))
            .count();
        println!(
            "{free:>12}  {:>9.3}%  {:>23.2}  {wrong:>15}",
            100.0 * here,
            (square / 4.0).sqrt()
        );
    }

    let mut values = LinePlot::new()
        .title("Differential value of the best action")
        .x_label("free servers")
        .y_label("differential value")
        .x_range(0.0, 13.0);
    let free: Vec<f64> = (0..=env.servers()).map(|f| f as f64).collect();
    for (customer, pays) in env.priorities().iter().enumerate() {
        let along = |value: &dyn Fn(usize) -> f64| -> Vec<f64> {
            (0..=env.servers())
                .map(|f| value(env.index(f, customer)))
                .collect()
        };
        let color = PALETTE[customer];
        values = values
            .series(
                Series::line(&free, &along(&|s| learned[s]))
                    .color(color)
                    .label(format!("pays {pays}")),
            )
            .series(
                Series::line(&free, &along(&|s| exact.q.max(s) + offset))
                    .color(color)
                    .dashed(),
            );
    }
    let ends = [0.0, STEPS as f64 / 1e6];
    let trace = LinePlot::new()
        .title("Estimate of the average reward")
        .x_label("million steps")
        .y_label("reward per step")
        .y_range(1.5, 4.0)
        .series(Series::line(&time, &average).width(1).label("estimate"))
        .series(Series::line(&time, &earned).label("earned in 10 000 steps"))
        .series(
            Series::line(&ends, &[exact.average_reward; 2])
                .dashed()
                .label("exact"),
        );
    let path = skeg_lab_examples::output_path("sb10", "access_control.png");
    Figure::new(2, 2)
        .panel_size(600, 400)
        .panel(policy_plot("Learned policy", &env, accepts))
        .panel(policy_plot("Exact policy", &env, should))
        .panel(values)
        .panel(trace)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
