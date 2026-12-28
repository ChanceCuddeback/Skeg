//! A humanoid that you can buy, the Unitree G1 with 29 joints, walks with the code of the robot with four legs.
//!
//! [`Walk`](skeg_body::Walk) and [`WholeBody`](skeg_body::WholeBody) do not know what a leg is. Here, they get other numbers: how the robot is built, where the corners of its feet are,
//! and that the four corners of a foot step together. That it has to sway from foot to foot follows from that.
//!
//! `MuJoCo` simulated it, and `py/mujoco_legs.py` recorded that. It only has a gyroscope, an accelerometer, sensors in its joints, and one switch in each foot, all of them with errors. It was
//! hard: a delay of 2 ms, 2 kg that nobody told it about, plates of up to 2 cm on the ground, friction in its joints, and four shoves with 150 N for 0.1 s.
//!
//! It should stand, go ahead, to the left and round a curve, and stand again.
//!
//! * Left: its way from above, and where its feet stood. The large dots are where it got pushed.
//! * Right: how fast its pelvis moves in the room (gray), and how fast it thinks that it does.
//!
//! Run: `cargo run --release -p ua-legs --bin humanoid`

use anyhow::Context;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};

const STEP: f64 = 0.04;
const SHOVES: [f64; 4] = [1.0, 6.0, 9.0, 13.0];

/// The recorded numbers with this name, with so many in each row.
fn recorded(name: &str, size: usize) -> anyhow::Result<Vec<Vec<f64>>> {
    let text = include_str!("../../tests/reference/walk.txt");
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
    let time = recorded("walk.time", 1)?.concat();
    let (poses, moving, feet, thinks) = (
        recorded("walk.pose", 7)?,
        recorded("walk.moving", 3)?,
        recorded("walk.feet", 24)?,
        recorded("walk.thinks", 10)?,
    );
    let side =
        |rows: &[Vec<f64>], i: usize| -> Vec<f64> { rows.iter().map(|row| row[i]).collect() };
    let (gray, black) = (RGBColor(170, 170, 170), RGBColor(30, 30, 30));

    let mut above = LinePlot::new()
        .title("Its way from above, and its feet")
        .x_label("x / m")
        .y_label("y / m")
        .x_range(-0.6, 3.4)
        .y_range(-0.6, 2.9);
    for (foot, name) in ["left foot", "right foot"].into_iter().enumerate() {
        // All corners of a foot that hardly moved since the last row.
        let mut at = [Vec::new(), Vec::new()];
        for (before, now) in feet.iter().zip(&feet[1..]) {
            let corners = 12 * foot..12 * (foot + 1);
            let stands = before[corners.clone()]
                .iter()
                .zip(&now[corners.clone()])
                .all(|(a, b)| (a - b).abs() < 0.002);
            if stands {
                for corner in now[corners].chunks_exact(3) {
                    at[0].push(corner[0]);
                    at[1].push(corner[1]);
                }
            }
        }
        above = above.series(
            Series::points(&at[0], &at[1])
                .color(PALETTE[foot])
                .width(2)
                .label(name),
        );
    }
    let pushed: Vec<usize> = SHOVES.iter().map(|shove| (shove / STEP) as usize).collect();
    let at = |i: usize| -> Vec<f64> { pushed.iter().map(|k| poses[*k][i]).collect() };
    above = above
        .series(
            Series::line(&side(&poses, 0), &side(&poses, 1))
                .color(black)
                .width(3)
                .label("pelvis"),
        )
        .series(Series::points(&at(0), &at(1)).color(black).width(7));

    let mut fast = LinePlot::new()
        .title("How fast it moves (gray), and what it thinks")
        .x_label("time / s")
        .y_label("speed / (m/s)")
        .y_range(-1.2, 1.5);
    for (i, name) in ["along x", "along y"].into_iter().enumerate() {
        fast = fast
            .series(Series::line(&time, &side(&moving, i)).color(gray).width(6))
            .series(
                Series::line(&time, &side(&thinks, 7 + i))
                    .color(PALETTE[i])
                    .label(name),
            );
    }
    let last = poses.last().context("nobody recorded anything")?;
    println!(
        "After {:.1} s and four shoves, it stands at ({:.2}, {:.2}) m, and its pelvis is {:.2} m high.",
        time[time.len() - 1],
        last[0],
        last[1],
        last[2]
    );
    let path = skeg_lab_examples::output_path("ua-legs", "humanoid.png");
    Figure::new(1, 2)
        .panel_size(640, 560)
        .panel(above)
        .panel(fast)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
