//! Dyna-Q and Dyna-Q+ when the model becomes wrong (Examples 8.2 and 8.3).
//!
//! Left (Fig. 8.4), the **blocking maze**: after 1000 steps the short path closes and a
//! longer one opens at the other end of the wall. Both curves go flat while the agents
//! walk into the wall that was not there before. Dyna-Q+ gets going again within a few
//! hundred steps, since its bonus sends it to try what it has neglected.
//!
//! Right (Fig. 8.5), the **shortcut maze**: after 3000 steps a shorter path opens, and
//! the old one stays. Nothing goes wrong for Dyna-Q, so it never looks, and its slope
//! does not change. Dyna-Q+ revisits the far end of the wall and finds the new path.
//!
//! The book does not give its settings; the ones here are printed. One result is
//! stronger than in the book's figure: in the blocking maze about two thirds of the
//! Dyna-Q runs earn next to nothing for the remaining 2000 steps. They do find the new
//! gap. But every state they know still has a small positive value, a leftover of the
//! path that is gone, which shrinks but does not reach zero, and the unexplored cells
//! behind the gap have value exactly zero. So the greedy action is to turn back. That
//! holds for all step sizes from 0.1 to 1 and 5 to 50 planning steps that were tried.
//! A larger bonus is no cure-all: with κ = 0.01 it outweighs the reward at the goal and
//! Dyna-Q+ does nothing but explore.
//!
//! Run: `cargo run --release -p sb08-planning --bin changing_mazes`

use rand::{SeedableRng, rngs::StdRng};
use sb08_planning::{mean, standard_error};
use skeg_lab_examples::output_path;
use skeg_lab_plot::{Figure, LinePlot, Series};
use skeg_lab_rl::DiscreteStates;
use skeg_lab_rl::planning::{
    ChangingMaze, Dyna, DynaConfig, PlanningAgent, cumulative_reward, greedy_steps,
};

const RUNS: u64 = 30;
const KAPPA: f64 = 1e-3;
const CONFIG: DynaConfig = DynaConfig {
    alpha: 0.5,
    gamma: 0.95,
    epsilon: 0.1,
    q_init: 0.0,
    planning_steps: 20,
    bonus: None,
};

struct Setting {
    name: &'static str,
    maze: fn() -> ChangingMaze,
    /// Time step of the change.
    change: usize,
    steps: usize,
    /// Length of the shortest path after the change.
    shortest: usize,
}

const SETTINGS: [Setting; 2] = [
    Setting {
        name: "Blocking maze (Fig. 8.4)",
        maze: ChangingMaze::blocking,
        change: 1000,
        steps: 3000,
        shortest: 16,
    },
    Setting {
        name: "Shortcut maze (Fig. 8.5)",
        maze: ChangingMaze::shortcut,
        change: 3000,
        steps: 6000,
        shortest: 10,
    },
];

struct Outcome {
    /// Cumulative reward per time step, averaged over the runs.
    curve: Vec<f64>,
    /// Reward earned after the change, per run.
    after: Vec<f64>,
    /// Runs whose final greedy policy takes the shortest path there is.
    optimal: usize,
    /// Runs without any reward in the last 500 steps.
    stuck: usize,
}

fn experiment(setting: &Setting, bonus: Option<f64>) -> Outcome {
    let Setting {
        maze,
        change,
        steps,
        shortest,
        ..
    } = *setting;
    let mut out = Outcome {
        curve: vec![0.0; steps],
        after: Vec::new(),
        optimal: 0,
        stuck: 0,
    };
    for seed in 0..RUNS {
        let mut env = maze();
        let mut agent = Dyna::new(env.num_states(), 4, DynaConfig { bonus, ..CONFIG });
        let mut rng = StdRng::seed_from_u64(seed);
        let total = cumulative_reward(&mut agent, &mut env, steps, &mut rng);
        for (m, r) in out.curve.iter_mut().zip(&total) {
            *m += r / RUNS as f64;
        }
        out.stuck += usize::from(total[steps - 1] - total[steps - 501] < 1.0);
        out.after.push(total[steps - 1] - total[change - 1]);
        let found = greedy_steps(&mut env, agent.q(), shortest, &mut rng);
        out.optimal += usize::from(found.is_some());
    }
    out
}

fn main() -> anyhow::Result<()> {
    println!(
        "α = {}, γ = {}, ε = {}, {} planning steps, κ = {KAPPA} for Dyna-Q+; {RUNS} runs",
        CONFIG.alpha, CONFIG.gamma, CONFIG.epsilon, CONFIG.planning_steps
    );
    let mut figure = Figure::new(1, 2).panel_size(620, 440);
    for setting in &SETTINGS {
        let Setting {
            name,
            change,
            steps,
            ..
        } = *setting;
        println!("\n{name}, change after {change} of {steps} steps");
        println!(
            "           reward before    reward after     greedy path shortest   no reward in last 500 steps"
        );
        let times: Vec<f64> = (1..=steps).map(|t| t as f64).collect();
        let mut plot = LinePlot::new()
            .title(name)
            .x_label("Time steps")
            .y_label("Cumulative reward");
        let mut top: f64 = 0.0;
        for (agent, bonus) in [("Dyna-Q+", Some(KAPPA)), ("Dyna-Q", None)] {
            let r = experiment(setting, bonus);
            println!(
                "  {agent:<8} {:>9.1}      {:>6.1} ± {:<4.1}     {:>2} of {RUNS} runs          {:>2} of {RUNS} runs",
                r.curve[change - 1],
                mean(&r.after),
                standard_error(&r.after),
                r.optimal,
                r.stuck
            );
            top = top.max(r.curve[steps - 1]);
            plot = plot.series(Series::line(&times, &r.curve).label(agent));
        }
        let at = change as f64;
        plot = plot
            .series(
                Series::line(&[at, at], &[0.0, 1.25 * top])
                    .label("maze changes")
                    .dashed(),
            )
            // Room for the legend above the curves.
            .y_range(0.0, 1.25 * top);
        figure = figure.panel(plot);
    }
    let path = output_path("sb08", "changing_mazes.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
