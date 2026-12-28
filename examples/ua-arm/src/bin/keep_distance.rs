//! A UR5e that must not hit the table that it stands on, although its path leads through it.
//!
//! Somebody has planned a path that ends 10 cm below the table. The controller that follows it knows nothing of a table. A
//! [`SafetyFilter`](skeg::safety::SafetyFilter) between the two changes the torques only where the hand or the elbow would get closer than 5 cm
//! otherwise, or a joint too fast.
//!
//! * Left: the height of the hand. It stops at 5 cm, slides along, and leaves as soon as the path does.
//! * Middle: how fast the joints turn, compared to the limit of the robot.
//! * Right: what the filter does to the torques.
//!
//! The filter weighs a change of a torque by how much that speeds up its joint. Otherwise, it takes 1 N m for little everywhere, and spins the
//! light wrist as fast as it may.
//!
//! That the arm can always slow down its hand with 5 m/s² is a guess. So the last lines of the output try many states, at up to 95 % of
//! the speed limit, and count those where the filter knows no way out. (To find none is no proof.)
//!
//! Run: `cargo run --release -p ua-arm --bin keep_distance`

use rand::{RngExt, SeedableRng, rngs::StdRng};
use skeg::{
    Controller, Elapsed,
    nalgebra::{SVector, Vector3},
    safety::Verdict,
};
use skeg_body::{Follow, Joints, Tree};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use skeg_ur::ur5e;
use ua_arm::table::{Guard, STEP, path, split};

const HEIGHT: f64 = 0.05;

fn main() -> anyhow::Result<()> {
    let arm = Tree::new(ur5e::links())?;
    let mut guard = Guard::new(arm, HEIGHT);
    let mut control = Follow::new(arm, SVector::repeat(100.0));
    let hand = |q: &SVector<f64, 6>| arm.point::<f64>(q, 5, &Vector3::zeros())[2];

    let mut state = SVector::<f64, 12>::zeros();
    state
        .fixed_rows_mut::<6>(0)
        .copy_from(&path::<f64>(0.0).positions);
    let (mut times, mut planned, mut heights) = (Vec::new(), Vec::new(), Vec::new());
    let mut speeds_over_time = vec![Vec::new(); 6];
    let mut changes = vec![Vec::new(); 6];
    let (mut changed, mut impossible, mut coarse) = (0, 0, Vec::new());
    for k in 0..3000 {
        let time = f64::from(k) * STEP;
        let wanted = path(time);
        let [positions, speeds] = split(&state);
        let joints = Joints { positions, speeds };
        let torques = control
            .step(&(joints, wanted), Elapsed::seconds(STEP))
            .expect("numbers that make sense");
        let checked = guard.check(&state, &torques).expect("the same");
        changed += u32::from(checked.verdict != Verdict::Fine);
        impossible += u32::from(checked.verdict == Verdict::Impossible);
        // Do three rounds find the same as many?
        let exact = guard
            .with_rounds(8)
            .check(&state, &torques)
            .expect("the same");
        coarse.push((exact.input - checked.input).amax());

        times.push(time);
        planned.push(hand(&wanted.positions));
        heights.push(hand(&positions));
        for i in 0..6 {
            speeds_over_time[i].push(speeds[i]);
            changes[i].push(checked.input[i] - torques[i]);
        }
        state = guard.next(&state, &checked.input);
    }
    let least = |values: &[f64]| values.iter().copied().fold(f64::INFINITY, f64::min);
    let most = |values: &[f64]| values.iter().map(|x| x.abs()).fold(0.0, f64::max);
    println!(
        "The path leads to {:.3} m, and the hand gets to {:.4} m.",
        least(&planned),
        least(&heights)
    );
    println!(
        "No joint gets faster than {:.3} rad/s, and {:.3} are allowed.",
        speeds_over_time
            .iter()
            .map(|speeds| most(speeds))
            .fold(0.0, f64::max),
        ur5e::SPEED
    );
    println!("The filter changed {changed} of 3000 commands, and {impossible} had no way out.");
    coarse.sort_by(f64::total_cmp);
    println!(
        "Three rounds are off by less than {:.2} N m in 99 % of the steps, and by {:.1} N m at most.",
        coarse[2970], coarse[2999]
    );

    let (mut random, mut states, mut hopeless) = (StdRng::seed_from_u64(1), 0, 0);
    while states < 20_000 {
        let state = SVector::<f64, 12>::from_fn(|i, _| {
            let most = if i < 6 {
                core::f64::consts::PI
            } else {
                0.95 * ur5e::SPEED
            };
            random.random_range(-most..most)
        });
        if guard.room(&state).min() < 0.0 {
            continue;
        }
        states += 1;
        let [positions, _] = split(&state);
        let checked = guard.check(&state, &arm.holding(&positions));
        hopeless += u32::from(checked.is_none_or(|c| c.verdict == Verdict::Impossible));
    }
    println!("Of {states} random states with room left, {hopeless} had no way out.");

    let gray = RGBColor(170, 170, 170);
    let end = times[times.len() - 1];
    let limits = |plot: LinePlot, at: &[f64]| {
        at.iter().fold(plot, |plot, y| {
            plot.series(Series::line(&[0.0, end], &[*y, *y]).color(gray).width(3))
        })
    };
    let plot = |title: &str, label: &str| {
        LinePlot::new()
            .title(title)
            .x_label("time / s")
            .y_label(label)
    };
    let height = limits(plot("Hand", "height / m"), &[HEIGHT])
        .series(
            Series::line(&times, &planned)
                .color(PALETTE[1])
                .label("path"),
        )
        .series(
            Series::line(&times, &heights)
                .color(PALETTE[0])
                .label("hand"),
        );
    let mut speed = limits(
        plot("Joints", "speed / (rad/s)"),
        &[-ur5e::SPEED, ur5e::SPEED],
    );
    let mut change = plot("What the filter changed", "torque / N m");
    for i in 0..6 {
        let name = [
            "shoulder 1",
            "shoulder 2",
            "elbow",
            "wrist 1",
            "wrist 2",
            "wrist 3",
        ][i];
        let color = PALETTE[i % PALETTE.len()];
        speed = speed.series(Series::line(&times, &speeds_over_time[i]).color(color));
        change = change.series(Series::line(&times, &changes[i]).color(color).label(name));
    }
    let path = skeg_lab_examples::output_path("ua-arm", "keep_distance.png");
    Figure::new(1, 3)
        .panel_size(560, 460)
        .panel(height)
        .panel(speed)
        .panel(change)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
