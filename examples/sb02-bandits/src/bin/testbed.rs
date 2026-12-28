//! One task of the 10-armed testbed (Sutton & Barto, Fig. 2.1).
//!
//! The true mean of each arm is drawn from N(0, 1); its rewards then scatter
//! around that mean with variance 1. Each violin is the reward distribution of one
//! arm, wide where rewards are likely, with its mean marked. The distributions
//! overlap a lot: a single pull says little about which arm is best, which is
//! why the agent has to explore. The book draws the same picture for another
//! random task, so the means differ.
//!
//! It also prints how good the best of ten arms is on average, the ceiling of
//! the reward curves in the other examples.
//!
//! Run: `cargo run --release -p sb02-bandits --bin testbed`

use rand::{SeedableRng, rngs::StdRng};
use sb02_bandits::{ARMS, save};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::bandit::{Bandit, GaussianBandit};

fn main() -> anyhow::Result<()> {
    let mut rng = StdRng::seed_from_u64(1);
    let bandit = GaussianBandit::testbed(ARMS, 0.0, &mut rng);
    let mut plot = LinePlot::new()
        .title("Reward distributions of one 10-armed task")
        .x_label("Arm")
        .y_label("Reward")
        .x_range(0.4, 10.6)
        .y_range(-5.0, 5.0)
        .series(
            Series::line(&[0.4, 10.6], &[0.0, 0.0])
                .color(PALETTE[1])
                .dashed(),
        );
    println!("arm  true mean");
    for (a, &m) in bandit.means().iter().enumerate() {
        println!("{:>3}  {m:>6.3}", a + 1);
        let center = (a + 1) as f64;
        // Outline: up the right side, down the left. Half-width 0.42 at the peak.
        let (xs, ys): (Vec<f64>, Vec<f64>) = (-30..=30)
            .map(|i| (1.0, f64::from(i) / 10.0))
            .chain((-30..=30).rev().map(|i| (-1.0, f64::from(i) / 10.0)))
            .map(|(side, z)| (center + side * 0.42 * (-0.5 * z * z).exp(), m + z))
            .unzip();
        plot = plot
            .series(Series::line(&xs, &ys).color(PALETTE[0]))
            .series(Series::line(&[center - 0.42, center + 0.42], &[m, m]).color(PALETTE[0]));
    }

    let tasks = 200_000;
    let best: f64 = (0..tasks)
        .map(|_| GaussianBandit::testbed(ARMS, 0.0, &mut rng).best_mean())
        .sum::<f64>()
        / f64::from(tasks);
    println!("Mean of the best arm, over {tasks} random tasks: {best:.3}");
    save(
        &Figure::new(1, 1).panel_size(900, 500).panel(plot),
        "testbed",
    )
}
