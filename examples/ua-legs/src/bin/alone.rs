//! What the robot of `trot` knows about itself. Nobody tells it where it is and how fast it moves.
//!
//! It only has what a real robot has: a gyroscope, an accelerometer, its joints, and the currents of their motors. All of them have noise and errors that stay the same.
//! [`Touch`](skeg_body::Touch) works out which feet stand, and [`Sense`](skeg_body::Sense) the rest. As in `trot`, it is hard: a delay of 2 ms, 2 kg that nobody told it about, plates on the ground, and four shoves with 150 N.
//!
//! * Left: its way from above, and where it thinks that it is. It does not see the room, so small errors add up.
//! * Right: how fast it moves in the room, and how fast it thinks that it does. That is what it needs so as not to fall.
//!
//! Run: `cargo run --release -p ua-legs --bin alone`

use anyhow::Context;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};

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
    let (poses, moving, thinks) = (
        recorded("hard.pose", 7)?,
        recorded("hard.moving", 3)?,
        recorded("hard.thinks", 10)?,
    );
    let side =
        |rows: &[Vec<f64>], i: usize| -> Vec<f64> { rows.iter().map(|row| row[i]).collect() };
    let gray = RGBColor(170, 170, 170);

    let above = LinePlot::new()
        .title("Its way from above")
        .x_label("x / m")
        .y_label("y / m")
        .x_range(-0.3, 3.1)
        .y_range(-0.3, 2.5)
        .series(
            Series::line(&side(&poses, 0), &side(&poses, 1))
                .color(gray)
                .width(6)
                .label("where it is"),
        )
        .series(
            Series::line(&side(&thinks, 0), &side(&thinks, 1))
                .color(PALETTE[0])
                .label("where it thinks it is"),
        );
    let mut fast = LinePlot::new()
        .title("How fast it moves (gray), and what it thinks")
        .x_label("time / s")
        .y_label("speed / (m/s)")
        .y_range(-0.9, 1.9);
    for (i, name) in ["along x", "along y"].into_iter().enumerate() {
        fast = fast
            .series(Series::line(&time, &side(&moving, i)).color(gray).width(6))
            .series(
                Series::line(&time, &side(&thinks, 7 + i))
                    .color(PALETTE[i])
                    .label(name),
            );
    }

    let off = |i: usize| -> f64 {
        moving
            .iter()
            .zip(&thinks)
            .map(|(is, thinks)| (is[i] - thinks[7 + i]).powi(2))
            .sum::<f64>()
            / moving.len() as f64
    };
    let (is, thought) = (
        poses.last().context("nobody recorded anything")?,
        thinks.last().context("nobody recorded anything")?,
    );
    println!(
        "Its speed is off by {:.3} m/s. At the end, its place is off by {:.2} m, and its height by {:.2} m.",
        (off(0) + off(1) + off(2)).sqrt(),
        (is[0] - thought[0]).hypot(is[1] - thought[1]),
        (is[2] - thought[2]).abs()
    );
    let path = skeg_lab_examples::output_path("ua-legs", "alone.png");
    Figure::new(1, 2)
        .panel_size(640, 560)
        .panel(above)
        .panel(fast)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
