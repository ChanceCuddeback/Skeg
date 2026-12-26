//! Shared pieces for the Sutton & Barto Chapter 2 examples.

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, SeedableRng};
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::bandit::{
    Bandit, BanditAgent, EpsilonGreedy, GaussianBandit, StepSize, Ucb, ValueAgent, run,
};

/// Arms of the testbed.
pub const ARMS: usize = 10;
/// Random tasks each curve is averaged over (as in the book).
pub const TASKS: u64 = 2000;
/// Pulls per task (as in the book).
pub const STEPS: usize = 1000;

/// A learning curve averaged over many random tasks.
#[derive(Clone, Debug)]
pub struct Curve {
    /// Mean reward at each step.
    pub reward: Vec<f64>,
    /// Percentage of tasks in which the best arm was pulled at each step.
    pub optimal: Vec<f64>,
}

/// A bandit with its own random stream, separate from the agent's.
///
/// Two agents that face the same `OwnStream` get the same reward noise and the
/// same drift at every step, whatever they do with their own random numbers. The
/// difference between them is then the method, not luck.
#[derive(Clone, Debug)]
pub struct OwnStream<B> {
    bandit: B,
    rng: Xoshiro256PlusPlus,
}

impl<B: Bandit> OwnStream<B> {
    /// Draw a problem with `task` from the stream `seed`, and keep the stream.
    pub fn new(seed: u64, task: impl Fn(&mut Xoshiro256PlusPlus) -> B) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        Self {
            bandit: task(&mut rng),
            rng,
        }
    }
}

impl<B: Bandit> Bandit for OwnStream<B> {
    fn num_arms(&self) -> usize {
        self.bandit.num_arms()
    }

    fn context(&self) -> usize {
        self.bandit.context()
    }

    fn mean(&self, arm: usize) -> f64 {
        self.bandit.mean(arm)
    }

    fn pull<R: Rng + ?Sized>(&mut self, arm: usize, _rng: &mut R) -> f64 {
        self.bandit.pull(arm, &mut self.rng)
    }
}

/// The random stream of the agent that plays task `seed`.
pub fn agent_rng(seed: u64) -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x5bd1_e995_0000_0000)
}

/// Average `steps` pulls over `tasks` tasks. `task` draws the problem; every
/// method that is given the same `task` faces the same problems.
pub fn average_curve<B: Bandit, A: BanditAgent>(
    tasks: u64,
    steps: usize,
    task: impl Fn(&mut Xoshiro256PlusPlus) -> B,
    agent: impl Fn() -> A,
) -> Curve {
    let mut curve = Curve {
        reward: vec![0.0; steps],
        optimal: vec![0.0; steps],
    };
    let weight = 1.0 / tasks as f64;
    for seed in 0..tasks {
        let mut rng = agent_rng(seed);
        let mut bandit = OwnStream::new(seed, &task);
        run(&mut bandit, &mut agent(), steps, &mut rng, |p| {
            curve.reward[p.step] += weight * p.reward;
            curve.optimal[p.step] += 100.0 * weight * f64::from(u8::from(p.optimal));
        });
    }
    curve
}

/// [`average_curve`] on the book's 10-armed testbed with means around `center`.
pub fn testbed_curve<A: BanditAgent>(center: f64, agent: impl Fn() -> A) -> Curve {
    average_curve(
        TASKS,
        STEPS,
        |rng| GaussianBandit::testbed(ARMS, center, rng),
        agent,
    )
}

/// An ε-greedy agent for the testbed.
pub fn epsilon_greedy(epsilon: f64, initial: f64, step: StepSize) -> ValueAgent<EpsilonGreedy> {
    ValueAgent::new(ARMS, initial, step, EpsilonGreedy(epsilon))
}

/// A UCB agent for the testbed, with sample averages.
pub fn ucb(c: f64) -> ValueAgent<Ucb> {
    ValueAgent::new(ARMS, 0.0, StepSize::SampleAverage, Ucb { c })
}

/// The mean of `x`.
pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Print reward and % optimal action, averaged over the last tenth of the steps.
pub fn print_tail(name: &str, curve: &Curve) {
    let from = curve.reward.len() * 9 / 10;
    println!(
        "{name:<34} {:>6.3}   {:>5.1}%",
        mean(&curve.reward[from..]),
        mean(&curve.optimal[from..])
    );
}

/// Print the header that goes with [`print_tail`].
pub fn print_tail_header(tasks: u64, steps: usize) {
    println!(
        "Mean over steps {}–{steps}, {tasks} tasks:",
        steps * 9 / 10 + 1
    );
    println!("{:<34} reward   optimal", "");
}

/// A panel with one line per method against the step number (from 1).
pub fn step_panel<'a>(
    title: &str,
    y_label: &str,
    curves: impl IntoIterator<Item = (&'a str, &'a [f64])>,
) -> LinePlot {
    let mut plot = LinePlot::new()
        .title(title)
        .x_label("Step")
        .y_label(y_label);
    for (name, y) in curves {
        let steps: Vec<f64> = (1..=y.len()).map(|t| t as f64).collect();
        plot = plot.series(Series::line(&steps, y).label(name).width(1));
    }
    plot
}

/// Add one method to a parameter study: score it at every power of two in
/// `exponents`, print its best setting, and draw the curve.
pub fn study(
    plot: LinePlot,
    name: &str,
    exponents: std::ops::RangeInclusive<i32>,
    score: impl Fn(f64) -> f64,
) -> LinePlot {
    let xs: Vec<f64> = exponents.map(|e| f64::from(e).exp2()).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| score(x)).collect();
    let best = (0..xs.len()).fold(0, |b, i| if ys[i] > ys[b] { i } else { b });
    println!("{name:<42} {:.3} at {}", ys[best], xs[best]);
    plot.series(Series::line(&xs, &ys).label(name))
}

/// Save `figure` as `output/sb02/<name>.png` and say so.
pub fn save(figure: &Figure, name: &str) -> anyhow::Result<()> {
    let path = skeg_lab_examples::output_path("sb02", &format!("{name}.png"));
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
