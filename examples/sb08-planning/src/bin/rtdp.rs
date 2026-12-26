//! Real-time dynamic programming against full sweeps (§8.7).
//!
//! The book compares the two on its racetrack (Example 8.6). **This is not that
//! problem**, so the numbers cannot be compared; the question is the same. A slippery
//! 100 × 160 grid has a start and a goal near its middle, walls between them, and a cost
//! of 1 per step. Value iteration sweeps all states. RTDP updates only the states that it
//! passes through while acting greedily.
//!
//! Both run from two first guesses: 0 everywhere, and minus the number of steps to the
//! goal if there were no walls and no slipping. Both guesses are optimistic, as RTDP
//! needs. The better guess saves value iteration a quarter of its work, and RTDP more
//! than nine tenths.
//! From 0, every unvisited state looks better than the visited ones, so RTDP wanders over
//! the whole grid before it settles, and saves little. With the distance, it never looks
//! at most of the grid.
//!
//! Left: how far the estimate `V(start)` still is from the optimal cost, against the
//! number of updates. Right: how often RTDP updated each state from the second guess.
//!
//! Run: `cargo run --release -p sb08-planning --bin rtdp`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_core::Mat;
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use skeg_lab_rl::planning::Rtdp;
use skeg_lab_rl::{Cell, FiniteMdp, GridWorld, value_iteration};

const ROWS: usize = 100;
const COLS: usize = 160;
/// Trials at the end over which RTDP's own cost is averaged.
const TAIL: usize = 500;
const GOAL: (usize, usize) = (50, 90);
const RUNS: u64 = 10;
const TRIALS: usize = 5000;
const MAX_STEPS: usize = 10_000;

fn world() -> GridWorld {
    let mut g = GridWorld::new(ROWS, COLS, (50, 68));
    g.step_reward = -1.0;
    g.slip = 0.2;
    g.set(GOAL.0, GOAL.1, Cell::Terminal(0.0));
    // Two walls that force a bend: around the lower end of one, the upper end of the other.
    for row in 40..57 {
        g.set(row, 75, Cell::Wall);
    }
    for row in 45..63 {
        g.set(row, 83, Cell::Wall);
    }
    g
}

/// Error of `V(start)`, relative to the optimal cost, after so many updates.
#[derive(Default)]
struct Curve {
    updates: Vec<f64>,
    error: Vec<f64>,
}

impl Curve {
    fn push(&mut self, updates: usize, value: f64, optimal: f64) {
        self.updates.push(updates as f64);
        self.error.push((value - optimal).abs() / optimal.abs());
    }

    /// The first number of updates after which the error stays at or below `level`.
    fn reaches(&self, level: f64) -> f64 {
        let above = self.error.iter().rposition(|&e| e > level);
        above.map_or(self.updates[0], |i| {
            self.updates.get(i + 1).copied().unwrap_or(f64::NAN)
        })
    }
}

fn sweeps(mdp: &FiniteMdp, guess: &[f64], start: usize, optimal: f64) -> Curve {
    let mut v = guess.to_vec();
    let states: Vec<usize> = (0..v.len()).filter(|&s| !mdp.is_terminal(s)).collect();
    let mut curve = Curve::default();
    let mut updates = 0;
    while curve.error.last().is_none_or(|&e| e > 1e-4) {
        for &s in &states {
            v[s] = mdp.greedy(&v, 1.0, s).1;
        }
        updates += states.len();
        curve.push(updates, v[start], optimal);
    }
    curve
}

fn main() -> anyhow::Result<()> {
    let g = world();
    let mdp = g.to_mdp();
    let start = g.start();
    let exact = value_iteration(&mdp, 1.0, 1e-10, 100_000);
    let optimal = exact.values[start];
    let n_states = (0..mdp.num_states())
        .filter(|&s| !mdp.is_terminal(s))
        .count();
    println!("{n_states} states, optimal expected cost {:.2}", -optimal);

    let distance: Vec<f64> = (0..mdp.num_states())
        .map(|s| {
            let (row, col) = g.coords(s);
            if mdp.is_terminal(s) {
                0.0
            } else {
                -((row.abs_diff(GOAL.0) + col.abs_diff(GOAL.1)) as f64)
            }
        })
        .collect();
    let guesses = [("0", vec![0.0; mdp.num_states()]), ("distance", distance)];

    let mut plot = LinePlot::new()
        .title("Error of V(start), slippery grid (not the book's)")
        .x_label("Updates")
        .y_label("Relative error")
        .log_x(true)
        .log_y(true)
        .x_range(1e3, 3e6)
        .y_range(1e-4, 30.0);
    let mut counts = Vec::new();
    println!(
        "                         updates until V(start)     states    states with    cost of last"
    );
    println!(
        "method     first guess   stays within 1 %   0.1 %   touched   100+ updates   {TAIL} trials"
    );
    for (i, (name, guess)) in guesses.iter().enumerate() {
        let shade = |c: Colormap| c.color(0.35 + 0.35 * i as f64);
        let dp = sweeps(&mdp, guess, start, optimal);
        println!(
            "sweeps     {name:<11} {:>18.0} {:>7.0}     100 %",
            dp.reaches(0.01),
            dp.reaches(0.001)
        );
        plot = plot.series(
            Series::line(&dp.updates, &dp.error)
                .label(format!("sweeps from {name}"))
                .color(shade(Colormap::Gray)),
        );

        let share = 1.0 / RUNS as f64;
        let (mut to_1, mut to_01) = (0.0, 0.0);
        let (mut touched, mut often, mut cost) = (0.0, 0.0, 0.0);
        counts = vec![0.0; mdp.num_states()];
        for seed in 0..RUNS {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut rtdp = Rtdp::with_values(&mdp, 1.0, guess.clone());
            let mut curve = Curve::default();
            for k in 0..TRIALS {
                let steps = rtdp.trial(start, MAX_STEPS, &mut rng);
                curve.push(rtdp.updates(), rtdp.values()[start], optimal);
                if k >= TRIALS - TAIL {
                    cost += share * steps as f64 / TAIL as f64;
                }
            }
            to_1 += share * curve.reaches(0.01);
            to_01 += share * curve.reaches(0.001);
            let fraction = |least: usize| {
                let n = rtdp.counts().iter().filter(|&&c| c >= least).count();
                n as f64 / n_states as f64
            };
            touched += share * fraction(1);
            often += share * fraction(100);
            for (sum, &c) in counts.iter_mut().zip(rtdp.counts()) {
                *sum += share * c as f64;
            }
            // Each run is a thin line; one of them carries the label.
            let mut series = Series::line(&curve.updates, &curve.error)
                .color(shade(Colormap::Viridis))
                .width(1);
            if seed == 0 {
                series = series.label(format!("RTDP from {name}, {RUNS} runs"));
            }
            plot = plot.series(series);
        }
        println!(
            "RTDP       {name:<11} {to_1:>18.0} {to_01:>7.0} {:>7.0} % {:>12.1} % {cost:>14.2}",
            100.0 * touched,
            100.0 * often
        );
    }

    let image = Mat::from_fn(ROWS, COLS, |r, c| {
        let s = r * COLS + c;
        match g.cell(s) {
            // Below the states that were never updated, which are 0.
            Cell::Wall => -1.0,
            _ => (1.0 + counts[s]).log10(),
        }
    });
    let path = output_path("sb08", "rtdp.png");
    Figure::new(1, 2)
        .panel_size(640, 440)
        .panel(plot)
        .panel(
            ImagePlot::new(image)
                .title("log10(1 + RTDP updates per state), walls darkest")
                .colormap(Colormap::Viridis),
        )
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
