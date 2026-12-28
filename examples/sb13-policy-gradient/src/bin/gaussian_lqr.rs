//! Continuous actions (S&B §13.7): a Gaussian policy learns to control a linear
//! plant, and the exact answer is known.
//!
//! The book gives the Gaussian policy but no experiment for it; this problem is ours.
//! The plant is an integrator, `x' = x + 0.5 u`, with reward `−(x² + 0.5 u²)` and
//! discount 0.9. The policy is `u ~ N(θ₀ + θ₁ x, σ²)`. The optimum of this linear–quadratic
//! regulator is `u = −k x`, with `k` from a Riccati equation that has a closed form here.
//! For every gain and `σ` the exact policy gradient is known too, so the dashed curves show
//! where plain gradient ascent on the true objective goes with the same step size.
//!
//! * **Left**: the actor starts from no control and reaches the optimal gain. The critic
//!   uses the features `1, x, x²`, which can represent the true value function, so the end
//!   point is right. On the way the runs climb faster than the exact gradient, because the
//!   critic starts at zero and lags behind the policy; its error biases the actor. With
//!   `λ = 1` the runs lie on the exact curve, but the critic then diverges in some of them.
//! * **Middle**: `σ` shrinks by itself. Exploration costs control effort and disturbs the
//!   state, and the best policy is deterministic. As the cost of `σ` is quadratic, the
//!   shrinking slows down: `σ` falls like one over the square root of the number of episodes.
//! * **Right**: the same with noise in the plant. The TD error is then random even for a
//!   perfect critic, and the score of the mean grows like `1/σ`. So the learned gain gets
//!   *less* steady while the policy becomes more certain. A lower limit on `σ`, or a step
//!   size that falls with it, would prevent this.
//!
//! Run: `cargo run --release -p sb13-policy-gradient --bin gaussian_lqr`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::actor_critic::{ActorCritic, ActorCriticConfig, GaussianPolicy, ScalarLqr};
use skeg_lab_rl::features::Polynomial;

const RUNS: u64 = 10;
const EPISODES: usize = 10_000;
/// Long enough that what is cut off hardly counts: `0.9⁴⁰ < 0.02`.
const STEPS: usize = 40;
/// Episodes between two points of a curve.
const EVERY: usize = 20;
const GAMMA: f64 = 0.9;
const SIGMA_0: f64 = 0.4;
const CONFIG: ActorCriticConfig = ActorCriticConfig {
    alpha_w: 0.01,
    alpha_theta: 0.002,
    lambda_w: 0.5,
    lambda_theta: 0.5,
    gamma: GAMMA,
};

fn plant(noise: f64) -> ScalarLqr {
    let mut env = ScalarLqr::new(1.0, 0.5, 1.0, 0.5);
    env.noise = noise;
    env.max_steps = STEPS;
    env
}

/// The features `1, x, …, x^order`: the unit interval as bounds leaves `x` unscaled.
fn powers(order: usize) -> Polynomial {
    Polynomial::new(&[(0.0, 1.0)], order)
}

/// Gain and `σ`, sampled every [`EVERY`] episodes.
#[derive(Default)]
struct Curve {
    gain: Vec<f64>,
    sigma: Vec<f64>,
}

fn learn(noise: f64, seed: u64) -> Curve {
    let mut policy = GaussianPolicy::new(powers(1), powers(0));
    policy.theta[2] = SIGMA_0.ln();
    let mut learner = ActorCritic::new(policy, powers(2), CONFIG);
    let mut env = plant(noise);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut curve = Curve::default();
    for episode in 0..=EPISODES {
        if episode % EVERY == 0 {
            curve.gain.push(-learner.policy.theta[1]);
            curve.sigma.push(learner.policy.std_dev(&[0.0]));
        }
        learner.episode(&mut env, &mut rng);
    }
    curve
}

/// Gradient ascent on the exact objective, one step per episode. The actor's
/// parameter is `ln σ`, whose gradient is `σ ∂J/∂σ`.
fn exact_ascent(noise: f64) -> Curve {
    let env = plant(noise);
    let (mut k, mut sigma) = (0.0, SIGMA_0);
    let mut curve = Curve::default();
    for episode in 0..=EPISODES {
        if episode % EVERY == 0 {
            curve.gain.push(k);
            curve.sigma.push(sigma);
        }
        let (dk, ds) = env.gradient(k, sigma, GAMMA);
        k += CONFIG.alpha_theta * dk;
        sigma *= (CONFIG.alpha_theta * sigma * ds).exp();
    }
    curve
}

/// Root-mean-square distance of the gain from `best` over runs and the points in `range`.
fn rms(curves: &[Curve], range: std::ops::Range<usize>, best: f64) -> f64 {
    let errors: Vec<f64> = curves
        .iter()
        .flat_map(|c| &c.gain[range.clone()])
        .map(|k| (k - best).powi(2))
        .collect();
    (errors.iter().sum::<f64>() / errors.len() as f64).sqrt()
}

fn main() -> anyhow::Result<()> {
    let best = plant(0.0).optimal_gain(GAMMA);
    println!("Optimal gain k* = {best:.4}; {RUNS} runs of {EPISODES} episodes\n");
    let episodes: Vec<f64> = (0..=EPISODES / EVERY).map(|i| (i * EVERY) as f64).collect();
    let points = episodes.len();
    let ends = [0.0, EPISODES as f64];
    let optimum = || {
        Series::line(&ends, &[best, best])
            .dashed()
            .color(PALETTE[1])
            .label("optimal gain (Riccati)")
    };

    let mut plots = Vec::new();
    let mut sigma_plot = LinePlot::new()
        .title("σ, plant without noise")
        .x_label("Episode")
        .y_label("σ")
        .log_x(true)
        .log_y(true);
    for noise in [0.0, 0.1] {
        let curves: Vec<Curve> = (0..RUNS).map(|seed| learn(noise, seed)).collect();
        let exact = exact_ascent(noise);
        let mean = |f: fn(&Curve) -> f64| curves.iter().map(f).sum::<f64>() / curves.len() as f64;
        println!("Plant noise {noise}:");
        println!(
            "  final gain {:.3}, σ {:.3} (gradient ascent on the exact objective: {:.3}, {:.3})",
            mean(|c| c.gain[c.gain.len() - 1]),
            mean(|c| c.sigma[c.sigma.len() - 1]),
            exact.gain[points - 1],
            exact.sigma[points - 1],
        );
        println!(
            "  RMS distance of the gain from k*: {:.4} in episodes 2000–3000, {:.4} in the last 1000",
            rms(&curves, 2000 / EVERY..3000 / EVERY, best),
            rms(&curves, points - 1000 / EVERY..points, best),
        );

        let title = if noise > 0.0 {
            format!("Gain, plant noise {noise}")
        } else {
            "Gain, plant without noise".to_owned()
        };
        let mut plot = LinePlot::new()
            .title(title)
            .x_label("Episode")
            .y_label("Gain k = −θ₁")
            .y_range(0.0, 1.4);
        for (j, c) in curves.iter().enumerate() {
            let line = Series::line(&episodes, &c.gain).color(PALETTE[5]).width(1);
            plot = plot.series(if j == 0 {
                line.label(format!("actor–critic, {RUNS} runs"))
            } else {
                line
            });
        }
        plots.push(
            plot.series(
                Series::line(&episodes, &exact.gain)
                    .color(PALETTE[0])
                    .label("exact gradient ascent"),
            )
            .series(optimum()),
        );

        if noise == 0.0 {
            let average: Vec<f64> = (0..points)
                .map(|t| curves.iter().map(|c| c.sigma[t]).sum::<f64>() / RUNS as f64)
                .collect();
            sigma_plot = sigma_plot
                .series(
                    Series::line(&episodes, &average)
                        .color(PALETTE[5])
                        .width(5)
                        .label("actor–critic, mean"),
                )
                .series(
                    Series::line(&episodes, &exact.sigma)
                        .color(PALETTE[0])
                        .dashed()
                        .label("exact ascent (dashed)"),
                );
        }
    }

    let path = skeg_lab_examples::output_path("sb13", "gaussian_lqr.png");
    let mut figure = Figure::new(1, 3).panel_size(480, 400);
    let noisy = plots.pop();
    for plot in plots.into_iter().chain([sigma_plot]).chain(noisy) {
        figure = figure.panel(plot);
    }
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
