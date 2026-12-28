//! Racing around a corner (S&B Exercise 5.12, tracks after Fig. 5.5).
//!
//! On-policy first-visit Monte Carlo control with ε = 0.1 learns to drive two tracks
//! from complete episodes. The left panels show trajectories of the greedy policy with
//! the failures of the controls switched off, as the exercise asks. The right panels
//! show the return while learning. The tracks are small enough to be solved exactly,
//! which gives the dashed line.
//!
//! What to look at:
//!
//! * The car speeds up on the straight and slows down for the corner. All drawn
//!   trajectories finish within four steps of the shortest possible time.
//! * **The policy is good, not optimal.** On average it needs 15.4 steps on track 1
//!   (optimum 11.7) and 10.7 on track 2 (optimum 8.9). From one drawn start cell on
//!   each track it even crashes first and gets away from another cell, a short line
//!   that ends near the start. Values are averages over all policies ever followed,
//!   and a lucky first choice is hard to displace with little exploration.
//! * Off-policy control (§5.7) does worse here, see the printed output. From some start
//!   cells its greedy policy never finishes: it leaves the car standing on the start
//!   line. An episode in which the target policy stands still forever can never be
//!   observed, so nothing corrects the mistake.
//!
//! Track 1 agrees with an independent transcription of the book's left track, track 2
//! is only similar to the right one. See `skeg_lab_rl::racetrack`.
//!
//! Run: `cargo run --release -p sb05-monte-carlo --bin racetrack`

use rand::{SeedableRng, rngs::StdRng};
use skeg_lab_examples::{output_path, timed};
use skeg_lab_plot::{Colormap, Figure, LinePlot, PALETTE, Series};
use skeg_lab_rl::monte_carlo::{
    Behavior, ChosenStarts, McControlConfig, off_policy_mc_control, on_policy_mc_control,
};
use skeg_lab_rl::racetrack::{Car, Racetrack, TrackCell};
use skeg_lab_rl::{DiscreteStates, Environment, policy_evaluation, value_iteration};

const EPISODES: usize = 500_000;
const OFF_POLICY_EPISODES: usize = 300_000;
const EPSILON: f64 = 0.1;
/// Below any return of a sensible drive, so that untried actions do not look good.
const Q_INIT: f64 = -300.0;
/// Episodes averaged for one point of the learning curve.
const WINDOW: usize = 1000;
/// The learning curve is drawn from where it comes above this return.
const FLOOR: f64 = -80.0;

/// The outline of the track, the start line and the finish line. Row 0 is at the top
/// of the map, so cell `(row, col)` is drawn with its centre at `(col, rows − 1 − row)`.
fn draw_track(track: &Racetrack, title: String) -> LinePlot {
    let (rows, cols) = (track.rows(), track.cols());
    let at = |r: usize, c: usize| {
        if r < rows && c < cols {
            track.cell(r, c)
        } else {
            TrackCell::Off
        }
    };
    let mut plot = LinePlot::new()
        .title(title)
        .x_label("column")
        .y_label("row, from the start line")
        .x_range(-1.0, cols as f64)
        .y_range(-1.0, rows as f64);
    let gray = Colormap::Gray.color(0.35);
    let mut edge = |a: (f64, f64), b: (f64, f64), color, width| {
        plot.series.push(
            Series::line(&[a.0, b.0], &[a.1, b.1])
                .color(color)
                .width(width),
        );
    };
    for r in 0..rows {
        for c in 0..cols {
            let cell = at(r, c);
            if cell == TrackCell::Off {
                continue;
            }
            let (x, y) = (c as f64, (rows - 1 - r) as f64);
            let (left, right, low, high) = (x - 0.5, x + 0.5, y - 0.5, y + 0.5);
            // Neighbors outside the map wrap to a huge index, which `at` treats as off.
            let sides = [
                (r.wrapping_sub(1), c, (left, high), (right, high)),
                (r + 1, c, (left, low), (right, low)),
                (r, c.wrapping_sub(1), (left, low), (left, high)),
                (r, c + 1, (right, low), (right, high)),
            ];
            for (r2, c2, a, b) in sides {
                if at(r2, c2) == TrackCell::Off {
                    edge(a, b, gray, 2);
                }
            }
            match cell {
                TrackCell::Start => edge((left, high), (right, high), PALETTE[2], 4),
                TrackCell::Finish => edge((left, low), (left, high), PALETTE[1], 4),
                TrackCell::Open | TrackCell::Off => {}
            }
        }
    }
    plot
}

/// Drive from `start` by `policy`. Returns the positions `(col, row from below)`, one
/// list per attempt (a crash begins a new one), and whether the car finished.
fn drive(track: &mut Racetrack, start: usize, policy: &[usize]) -> (Vec<Vec<(f64, f64)>>, bool) {
    let rows = track.rows();
    let place = |car: Car| (car.col as f64, (rows - 1 - car.row) as f64);
    track.reset_to(start, &mut StdRng::seed_from_u64(0));
    let mut attempts = vec![vec![place(track.car())]];
    loop {
        let step = track.step(policy[track.state()]);
        let car = track.car();
        // A successful move that ends without speed is possible only on the start
        // line, and the greedy policies here never make one.
        if (car.up, car.right) == (0, 0) {
            attempts.push(Vec::new());
        }
        if let Some(attempt) = attempts.last_mut() {
            attempt.push(place(car));
        }
        if step.done() {
            return (attempts, step.terminated);
        }
    }
}

fn main() -> anyhow::Result<()> {
    let mut figure = Figure::new(2, 2).panel_size(620, 620);
    for (name, mut track) in [
        ("Track 1", Racetrack::track_1()),
        ("Track 2", Racetrack::track_2()),
    ] {
        let mdp = track.to_mdp();
        let line = track.start_line();
        let mean = |v: &[f64]| line.iter().map(|&s| v[s]).sum::<f64>() / line.len() as f64;
        let best = value_iteration(&mdp, 1.0, 1e-9, 10_000);
        let optimum = mean(&best.values);
        println!("{name}: optimal expected return from the start line {optimum:.2}");

        let cfg = McControlConfig {
            episodes: EPISODES,
            q_init: Q_INIT,
            ..McControlConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(0);
        let run = timed("  on-policy training", || {
            on_policy_mc_control(&mut track, &cfg, EPSILON, &mut rng)
        });
        let values = policy_evaluation(&mdp, &run.policy, 1.0, 1e-6, 5000);
        println!(
            "  on-policy, {EPISODES} episodes: greedy policy {:.2} (exact evaluation), \
             last {WINDOW} episodes while exploring {:.2}",
            mean(&values),
            run.training.returns[EPISODES - WINDOW..]
                .iter()
                .sum::<f64>()
                / WINDOW as f64
        );

        let off_cfg = McControlConfig {
            episodes: OFF_POLICY_EPISODES,
            ..cfg
        };
        let mut rng = StdRng::seed_from_u64(0);
        let off = timed("  off-policy training", || {
            off_policy_mc_control(
                &mut track,
                &Behavior::EpsilonGreedy(EPSILON),
                &off_cfg,
                &mut rng,
            )
        });
        // A failed action keeps the velocity, so it cannot get a standing car going.
        let standing = line
            .iter()
            .filter(|&&s| {
                track.reset_to(s, &mut rng);
                track.step(off.policy[s]);
                let car = track.car();
                track.state() == s && (car.up, car.right) == (0, 0)
            })
            .count();
        println!(
            "  off-policy, {OFF_POLICY_EPISODES} episodes: greedy policy stands still forever \
             in {standing} of {} start cells",
            line.len()
        );

        // Trajectories without failures, from four cells spread over the start line.
        track.failure = 0.0;
        track.max_steps = 200;
        let calm = value_iteration(&track.to_mdp(), 1.0, 1e-9, 10_000).values;
        let mut plot = draw_track(&track, format!("{name}, learned policy without failures"));
        let colors = [PALETTE[0], PALETTE[3], PALETTE[4], PALETTE[5]];
        for (i, color) in colors.into_iter().enumerate() {
            let start = line[i * (line.len() - 1) / (colors.len() - 1)];
            let (attempts, finished) = drive(&mut track, start, &run.policy);
            println!(
                "  from column {}: {} steps, {} crashes{} (shortest possible {:.0} steps)",
                attempts[0][0].0,
                // Every position but the very first took one step.
                attempts.iter().map(Vec::len).sum::<usize>() - 1,
                attempts.len() - 1,
                if finished { "" } else { ", did not finish" },
                -calm[start]
            );
            for attempt in attempts {
                let (x, y): (Vec<f64>, Vec<f64>) = attempt.into_iter().unzip();
                plot = plot
                    .series(Series::line(&x, &y).color(color))
                    .series(Series::points(&x, &y).color(color).width(4));
            }
        }

        let (x, y): (Vec<f64>, Vec<f64>) = run
            .training
            .returns
            .chunks_exact(WINDOW)
            .enumerate()
            .map(|(i, r)| {
                let episodes = ((i + 1) * WINDOW) as f64;
                (episodes, r.iter().sum::<f64>() / WINDOW as f64)
            })
            .filter(|&(_, mean)| mean > FLOOR)
            .unzip();
        let ends = [WINDOW as f64, EPISODES as f64];
        let curve = LinePlot::new()
            .title(format!("{name}, learning"))
            .x_label("episodes (log scale)")
            .y_label(format!("return, mean of {WINDOW} episodes"))
            .log_x(true)
            .y_range(FLOOR, 25.0)
            .series(Series::line(&x, &y).label("on-policy, exploring"))
            .series(Series::line(&ends, &[mean(&values); 2]).label("its greedy policy at the end"))
            .series(
                Series::line(&ends, &[optimum; 2])
                    .label("optimal policy")
                    .dashed(),
            );
        figure = figure.panel(plot).panel(curve);
    }
    let path = output_path("sb05", "racetrack.png");
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
