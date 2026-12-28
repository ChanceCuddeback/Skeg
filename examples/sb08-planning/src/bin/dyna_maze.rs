//! Dyna-Q on the Dyna maze (Example 8.1): how much does planning save?
//!
//! Left (Fig. 8.2): steps per episode for 0, 5 and 50 planning steps after each real
//! step. The agent without planning is Q-learning. It learns one new state–action
//! value per episode at first, because the only reward is at the goal; planning
//! spreads the same news over the maze while the next episode is still running. The
//! first episode is the same kind of random walk for all, so it is only printed. The
//! exact mean length of that walk is 869 steps (from its linear equations), which these
//! runs scatter around; the book reports about 1700 for its seeds.
//!
//! Right (Fig. 8.3): the best action value per state, halfway through the second
//! episode of a single run. Without planning only the last step before the goal has a
//! value. With 50 planning steps a policy already reaches back almost to the start.
//! The greedy actions are printed as arrows; states with all values equal show a dot.
//!
//! Run: `cargo run --release -p sb08-planning --bin dyna_maze`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_core::Mat;
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Colormap, Figure, ImagePlot, LinePlot, Series};
use skeg_lab_rl::gridworld::ARROWS;
use skeg_lab_rl::planning::{Dyna, DynaConfig, PlanningAgent, step_agent, train_episodes};
use skeg_lab_rl::{Cell, Environment, GridWorld, QTable};

const RUNS: u64 = 30;
const EPISODES: usize = 50;

fn agent(env: &GridWorld, planning_steps: usize) -> Dyna {
    // The book's α = 0.1, γ = 0.95, ε = 0.1 are the defaults.
    let config = DynaConfig {
        planning_steps,
        ..DynaConfig::default()
    };
    Dyna::new(env.rows() * env.cols(), 4, config)
}

/// Steps per episode, averaged over the runs.
fn learning_curve(planning_steps: usize) -> Vec<f64> {
    let mut mean = vec![0.0; EPISODES];
    for seed in 0..RUNS {
        let mut env = GridWorld::dyna_maze();
        let mut learner = agent(&env, planning_steps);
        let mut rng = StdRng::seed_from_u64(seed);
        let t = train_episodes(&mut learner, &mut env, EPISODES, &mut rng);
        for (m, &n) in mean.iter_mut().zip(&t.lengths) {
            *m += n as f64 / RUNS as f64;
        }
    }
    mean
}

/// The action values halfway through the second episode. The length of that episode is
/// not known in advance, so play both once, then again from the same seed.
fn halfway_values(planning_steps: usize, seed: u64) -> (QTable, usize) {
    let play = |episodes| {
        let mut env = GridWorld::dyna_maze();
        let mut learner = agent(&env, planning_steps);
        let mut rng = StdRng::seed_from_u64(seed);
        let lengths = train_episodes(&mut learner, &mut env, episodes, &mut rng).lengths;
        (env, learner, rng, lengths)
    };
    let half = play(2).3[1] / 2;
    let (mut env, mut learner, mut rng, _) = play(1);
    env.reset(&mut rng);
    for _ in 0..half {
        step_agent(&mut learner, &mut env, &mut rng);
    }
    (learner.q().clone(), half)
}

fn main() -> anyhow::Result<()> {
    let episodes: Vec<f64> = (2..=EPISODES).map(|k| k as f64).collect();
    let mut plot = LinePlot::new()
        .title(format!("Fig. 8.2: Dyna-Q, mean of {RUNS} runs"))
        .x_label("Episode (first not shown)")
        .y_label("Steps per episode")
        .y_range(0.0, 800.0);
    println!("Mean of {RUNS} runs. The shortest path takes 14 steps.");
    println!("planning   episode 1   2     5    10    25    50   first below 30 steps");
    for n in [0, 5, 50] {
        let curve = learning_curve(n);
        let good = curve.iter().position(|&x| x < 30.0).map(|i| i + 1);
        println!(
            "{n:>8} {:>10.0} {:>5.0} {:>5.0} {:>5.0} {:>5.0} {:>5.0}   {}",
            curve[0],
            curve[1],
            curve[4],
            curve[9],
            curve[24],
            curve[49],
            good.map_or_else(|| "never".to_owned(), |e| format!("episode {e}"))
        );
        plot =
            plot.series(Series::line(&episodes, &curve[1..]).label(format!("{n} planning steps")));
    }
    let mut figure = Figure::new(1, 3).panel_size(520, 420).panel(plot);

    let world = GridWorld::dyna_maze();
    for n in [0, 50] {
        let (q, half) = halfway_values(n, 1);
        println!("\n{n} planning steps, after {half} steps of episode 2:");
        #[expect(clippy::float_cmp, reason = "looks for values that were never updated")]
        let arrows = world.render(|s| {
            if q.row(s).iter().all(|&v| v == q.get(s, 0)) {
                '.'
            } else {
                ARROWS[q.greedy(s)]
            }
        });
        print!("{arrows}");
        // Early values span many powers of ten, so color by the logarithm: 1e-8 and
        // below to 1 fills the upper part of the scale. States without a value come
        // below that, and walls darkest.
        let image = Mat::from_fn(world.rows(), world.cols(), |r, c| {
            let s = r * world.cols() + c;
            match world.cell(s) {
                Cell::Wall => 0.0,
                Cell::Terminal(_) => 1.0,
                _ if q.max(s) <= 0.0 => 0.2,
                _ => 0.4 + 0.6 * (1.0 + q.max(s).log10() / 8.0).max(0.0),
            }
        });
        figure = figure.panel(
            ImagePlot::new(image)
                .title(format!("Fig. 8.3: log of max Q, {n} planning steps"))
                .colormap(Colormap::Viridis)
                .range(0.0, 1.0),
        );
    }

    let path = output_path("sb08", "dyna_maze.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
