//! A robot with four legs stands on the ground, lifts a leg, and gets pushed.
//!
//! [`WholeBody`](skeg_body::WholeBody) steers it in `f32`, 500 times per second. `MuJoCo` simulated it, with friction and round feet, and it was
//! somebody else's idea of physics that decided what happened. (`py/mujoco_legs.py` recorded that, and this only draws it.) The controller did not know
//! about the shoves.
//!
//! * Left: how hard each foot presses on the ground: thin and dark what the controller wanted, and wide and light what `MuJoCo` says.
//! * Right: how far any foot slid, for three controllers that differ only in how much friction they believe in. In truth, it is 0.6.
//!
//! Run: `cargo run --release -p ua-legs --bin four_legs`

use anyhow::Context;
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, colormap::lighten};

/// The recorded numbers with this name, with so many in each row.
fn recorded(name: &str, size: usize) -> anyhow::Result<Vec<Vec<f64>>> {
    let text = include_str!("../../tests/reference/stand.txt");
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
    let times = |name: &str| -> anyhow::Result<Vec<f64>> {
        Ok(recorded(&format!("{name}.time"), 1)?.concat())
    };
    let time = times("careful")?;
    let (wanted, pushes) = (
        recorded("careful.wanted", 12)?,
        recorded("careful.pushes", 12)?,
    );
    let mut presses = LinePlot::new()
        .title("How hard each foot presses")
        .x_label("time / s")
        .y_label("force / N")
        .y_range(-3.0, 80.0);
    for (foot, name) in ["left front", "right front", "left rear", "right rear"]
        .into_iter()
        .enumerate()
    {
        let up =
            |rows: &[Vec<f64>]| -> Vec<f64> { rows.iter().map(|row| row[3 * foot + 2]).collect() };
        presses = presses
            .series(
                Series::line(&time[1..], &up(&pushes)[1..])
                    .color(lighten(PALETTE[foot], 0.6))
                    .width(6),
            )
            .series(
                Series::line(&time, &up(&wanted))
                    .color(PALETTE[foot])
                    .label(name),
            );
    }

    let mut slides = LinePlot::new()
        .title("How far a foot slides")
        .x_label("time / s")
        .y_label("distance / mm")
        .y_range(0.0, 300.0);
    for (i, (name, label)) in [
        ("careful", "believes in 0.3"),
        ("bold", "believes in 0.5"),
        ("careless", "believes in 5, and falls"),
    ]
    .into_iter()
    .enumerate()
    {
        let feet = recorded(&format!("{name}.feet"), 12)?;
        let slid: Vec<f64> = feet
            .iter()
            .map(|now| {
                let far = |foot: usize| {
                    (now[foot] - feet[0][foot]).hypot(now[foot + 1] - feet[0][foot + 1])
                };
                1000.0 * [0, 3, 6, 9].map(far).into_iter().fold(0.0, f64::max)
            })
            .collect();
        println!(
            "The controller that {label}: a foot slid by up to {:.0} mm.",
            slid.iter().copied().fold(0.0, f64::max)
        );
        slides = slides.series(
            Series::line(&times(name)?, &slid)
                .color(PALETTE[i])
                .label(label),
        );
    }
    let path = skeg_lab_examples::output_path("ua-legs", "four_legs.png");
    Figure::new(1, 2)
        .panel_size(640, 560)
        .panel(presses)
        .panel(slides)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
