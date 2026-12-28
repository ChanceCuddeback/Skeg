//! A robot with four legs walks, and catches itself with a step if somebody pushes it.
//!
//! [`Walk`](skeg_body::Walk) says when and where to step, and [`WholeBody`](skeg_body::WholeBody) finds the torques, in `f32` and 500 times per second. `MuJoCo` simulated the
//! robot, and `py/mujoco_legs.py` recorded that. It made it hard: sensors with noise, a delay of 2 ms, 2 kg on its back that the controller does not know about, plates of up to
//! 2 cm on the ground, and four shoves with 150 N for 0.1 s.
//!
//! It should stand, go ahead, to the left and round a curve, and stand again.
//!
//! * Left: its way from above, with the places where its feet stood. The large dots are where it got pushed.
//! * Right: how fast it went, as a mean over two steps, and how fast it should go.
//!
//! Run: `cargo run --release -p ua-legs --bin trot`

use anyhow::Context;
use skeg::nalgebra::{Quaternion, UnitQuaternion, Vector3};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_legs::four_legs::stroll;

const STEP: f64 = 0.04;
/// Two steps, in rows of the recording.
const STRIDE: usize = 8;
const SHOVES: [f64; 4] = [1.0, 5.0, 9.5, 12.0];

/// The recorded numbers with this name, with so many in each row.
fn recorded(name: &str, size: usize) -> anyhow::Result<Vec<Vec<f64>>> {
    let text = include_str!("../../tests/reference/trot.txt");
    let mut lines = text.lines().filter_map(|line| line.split_once(" = "));
    let (_, numbers) = lines
        .find(|(found, _)| *found == name)
        .context("nobody recorded that")?;
    let numbers: Vec<f64> = numbers
        .split(' ')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    Ok(numbers.chunks_exact(size).map(<[f64]>::to_vec).collect())
}

fn main() -> anyhow::Result<()> {
    let time = recorded("hard.time", 1)?.concat();
    let (poses, feet, pushes) = (
        recorded("hard.pose", 7)?,
        recorded("hard.feet", 12)?,
        recorded("hard.pushes", 12)?,
    );
    let side =
        |rows: &[Vec<f64>], i: usize| -> Vec<f64> { rows.iter().map(|row| row[i]).collect() };
    let gray = RGBColor(170, 170, 170);

    let mut above = LinePlot::new()
        .title("Its way from above")
        .x_label("x / m")
        .y_label("y / m")
        .x_range(-0.6, 3.2)
        .y_range(-0.4, 2.9);
    for (foot, name) in ["left front", "right front", "left rear", "right rear"]
        .into_iter()
        .enumerate()
    {
        let stands: Vec<usize> = (0..feet.len())
            .filter(|k| pushes[*k][3 * foot + 2] > 5.0)
            .collect();
        let at = |i: usize| -> Vec<f64> { stands.iter().map(|k| feet[*k][3 * foot + i]).collect() };
        above = above.series(
            Series::points(&at(0), &at(1))
                .color(PALETTE[foot])
                .width(2)
                .label(name),
        );
    }
    let pushed: Vec<usize> = SHOVES.iter().map(|shove| (shove / STEP) as usize).collect();
    let at = |i: usize| -> Vec<f64> { pushed.iter().map(|k| poses[*k][i]).collect() };
    let black = RGBColor(30, 30, 30);
    above = above
        .series(
            Series::line(&side(&poses, 0), &side(&poses, 1))
                .color(black)
                .width(3)
                .label("body"),
        )
        .series(Series::points(&at(0), &at(1)).color(black).width(7));

    // As the robot sees it.
    let mut speeds = [Vec::new(), Vec::new()];
    for (from, to) in poses.iter().zip(&poses[STRIDE..]) {
        let turn =
            |x: &[f64]| UnitQuaternion::from_quaternion(Quaternion::new(x[3], x[4], x[5], x[6]));
        let half = turn(from).slerp(&turn(to), 0.5);
        let way = Vector3::new(to[0] - from[0], to[1] - from[1], 0.0) / (STEP * STRIDE as f64);
        let way = half.inverse() * way;
        speeds[0].push(way.x);
        speeds[1].push(way.y);
    }
    let middle: Vec<f64> = time[..speeds[0].len()]
        .iter()
        .map(|time| time + STEP * STRIDE as f64 / 2.0)
        .collect();
    let mut fast = LinePlot::new()
        .title("How fast it goes")
        .x_label("time / s")
        .y_label("speed / (m/s)")
        .y_range(-1.3, 1.6);
    for (i, name) in ["ahead", "to the left"].into_iter().enumerate() {
        let wish: Vec<f64> = time.iter().map(|time| stroll(*time).moving[i]).collect();
        fast = fast
            .series(
                Series::line(&time, &wish)
                    .color(gray)
                    .width(if i == 0 { 5 } else { 3 }),
            )
            .series(
                Series::line(&middle, &speeds[i])
                    .color(PALETTE[i])
                    .label(name),
            );
    }
    let last = poses.last().context("nobody recorded anything")?;
    println!(
        "After {:.1} s and four shoves, it stands at ({:.2}, {:.2}) m, {:.2} m high.",
        time[time.len() - 1],
        last[0],
        last[1],
        last[2]
    );

    let path = skeg_lab_examples::output_path("ua-legs", "trot.png");
    Figure::new(1, 2)
        .panel_size(640, 560)
        .panel(above)
        .panel(fast)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
