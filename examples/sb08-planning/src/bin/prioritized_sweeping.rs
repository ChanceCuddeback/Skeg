//! Prioritized sweeping on mazes of growing size (Example 8.4).
//!
//! Both agents may do up to 5 updates after each real step. Dyna-Q spends them on
//! random remembered transitions, most of which change nothing; prioritized sweeping
//! works backward from the values that did change. The figure counts value updates until
//! the greedy path from the start is at most 20 % longer than the shortest.
//!
//! Why not until it is exactly the shortest? Because that measures luck in exploration,
//! not planning. Prioritized sweeping makes full use of what it knows, so once it has a
//! nearly shortest path it sticks to it, and finding the last shortcut takes a rare run of
//! exploratory moves, in some runs millions of steps. It costs few updates (the queue is
//! empty meanwhile) but a lot of time.
//!
//! The step size is 1 for both, which is right for a deterministic maze.
//!
//! The mazes are the Dyna maze with each cell split into `k × k`, so `47 k²` states.
//! That follows the idea of the book's figure ("same structure, finer grid"), but not
//! its exact sizes, so compare the gap between the curves and not single points. On the
//! log–log axes both curves are nearly straight, with prioritized sweeping 35 to 65 times
//! lower. That is more than the factor of 5 to 10 which the book calls typical for mazes.
//!
//! Run: `cargo run --release -p sb08-planning --bin prioritized_sweeping`

use rand::{SeedableRng, rngs::StdRng};
use sb08_planning::{mean, scaled_dyna_maze, shortest_path};
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::planning::{
    Dyna, DynaConfig, PlanningAgent, PrioritizedSweeping, SweepingConfig, greedy_steps, step_agent,
};
use skeg_lab_rl::{DiscreteStates, Environment, GridWorld};

const RUNS: u64 = 10;
/// A path counts as good when it is at most this much longer than the shortest.
const TOLERANCE: f64 = 1.2;
const ALPHA: f64 = 1.0;
const PLANNING_STEPS: usize = 5;

/// `(updates, real steps)` until the greedy path is at most `limit` steps long. The policy is
/// tested whenever the number of updates has grown by 2 %, so the count is that exact.
fn until_optimal(
    agent: &mut impl PlanningAgent,
    maze: &GridWorld,
    limit: usize,
    seed: u64,
) -> (f64, f64) {
    let (mut env, mut probe) = (maze.clone(), maze.clone());
    let mut rng = StdRng::seed_from_u64(seed);
    let mut probe_rng = StdRng::seed_from_u64(0);
    env.reset(&mut rng);
    let mut next_test = 1;
    for real_steps in 1_usize.. {
        if step_agent(agent, &mut env, &mut rng).done() {
            env.reset(&mut rng);
        }
        if agent.updates() >= next_test {
            if greedy_steps(&mut probe, agent.q(), limit, &mut probe_rng).is_some() {
                return (agent.updates() as f64, real_steps as f64);
            }
            next_test = agent.updates() + 1 + agent.updates() / 50;
        }
    }
    unreachable!("the loop only ends by returning")
}

fn main() -> anyhow::Result<()> {
    println!(
        "α = {ALPHA}, at most {PLANNING_STEPS} planning updates per step, mean of {RUNS} runs"
    );
    println!(
        "states  shortest   prioritized: updates  real steps   Dyna-Q: updates  real steps   ratio"
    );
    let mut sizes = Vec::new();
    let (mut sweeping, mut random) = (Vec::new(), Vec::new());
    for k in [1, 2, 3, 4, 6, 8] {
        let maze = scaled_dyna_maze(k);
        let shortest = shortest_path(&maze);
        let limit = (TOLERANCE * shortest as f64) as usize;
        let average = |run: &dyn Fn(u64) -> (f64, f64)| {
            let (updates, steps): (Vec<_>, Vec<_>) = (0..RUNS).map(run).unzip();
            (mean(&updates), mean(&steps))
        };
        let (ps, ps_steps) = average(&|seed| {
            let cfg = SweepingConfig {
                alpha: ALPHA,
                planning_steps: PLANNING_STEPS,
                ..SweepingConfig::default()
            };
            let mut agent = PrioritizedSweeping::new(maze.num_states(), 4, cfg);
            until_optimal(&mut agent, &maze, limit, seed)
        });
        let (dq, dq_steps) = average(&|seed| {
            let cfg = DynaConfig {
                alpha: ALPHA,
                planning_steps: PLANNING_STEPS,
                ..DynaConfig::default()
            };
            let mut agent = Dyna::new(maze.num_states(), 4, cfg);
            until_optimal(&mut agent, &maze, limit, seed)
        });
        let states = 47 * k * k;
        println!(
            "{states:>6} {shortest:>9} {ps:>22.0} {ps_steps:>11.0} {dq:>17.0} {dq_steps:>11.0} {:>7.1}",
            dq / ps
        );
        sizes.push(states as f64);
        sweeping.push(ps);
        random.push(dq);
    }

    let top = random.iter().copied().fold(0.0, f64::max);
    let plot = LinePlot::new()
        .title("Example 8.4: updates until the path is within 20 % of optimal")
        .x_label("Number of states")
        .y_label(format!("Value updates, mean of {RUNS} runs"))
        .log_x(true)
        .log_y(true)
        .y_range(10.0, 10.0 * top)
        .series(Series::line(&sizes, &random).label("Dyna-Q"))
        .series(Series::line(&sizes, &sweeping).label("Prioritized sweeping"));
    let path = output_path("sb08", "prioritized_sweeping.png");
    Figure::new(1, 1)
        .panel_size(760, 480)
        .panel(plot)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
