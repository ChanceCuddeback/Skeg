//! The Unitree G1 reaches for something with its right hand, with its whole body.
//!
//! * Top: postures. [`Posture`](skeg_body::Posture) bends all 29 joints and moves the pelvis so that the hand is at the red dot: up on a shelf, in front of its chest, far to the right, and
//!   close to the ground. Both feet stay flat where they are, its center of mass stays above them, and no limb touches another one. Each takes a few ms.
//! * Bottom: it does that while it stands. Its hand should draw a circle in the room (gray). `MuJoCo` simulated it, `py/mujoco_legs.py` recorded that, and somebody shoved it twice with 120 N
//!   for 0.1 s. [`Walk`](skeg_body::Walk) catches it, with a step if it has to, and a [`Reach`](skeg_body::Reach) pulls the hand, both in the same
//!   [`WholeBody`](skeg_body::WholeBody).
//!
//! Run: `cargo run --release -p ua-legs --bin reach`

use anyhow::Context;
use skeg::nalgebra::{Quaternion, SVector, UnitQuaternion, Vector3};
use skeg_body::{Pose, State, Whole};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use ua_legs::{g1, outline};

const SHOVES: [f64; 2] = [5.0, 8.0];

/// The recorded numbers with this name, with so many in each row.
fn recorded(name: &str, size: usize) -> anyhow::Result<Vec<Vec<f64>>> {
    let text = include_str!("../../tests/reference/whole.txt");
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
    let (robot, feet) = (g1::robot(), g1::feet(1.0));
    let (gray, red) = (RGBColor(170, 170, 170), RGBColor(200, 30, 30));
    let mut figure = Figure::new(2, 4).panel_size(430, 520);

    let names = [
        "on a shelf",
        "at its chest",
        "far to its right",
        "near the ground",
    ];
    for (goal, name) in g1::PLACES.into_iter().zip(names) {
        let found = g1::reaching(1, goal.into(), &g1::standing()).context("no posture")?;
        println!(
            "{name}: {:.1} mm off after {} rounds",
            1e3 * found.off,
            found.rounds
        );
        // From the front for what is to its side, and from the side for the others.
        let across = usize::from(name.contains("right"));
        let mut plot = LinePlot::new()
            .title(name)
            .x_label(if across == 1 { "y / m" } else { "x / m" })
            .y_label("z / m")
            .x_range(-0.75, 0.75)
            .y_range(-0.05, 1.75);
        for [from, to] in outline(&robot, &feet, &found.state) {
            let line = Series::line(&[from[across], to[across]], &[from.z, to.z]);
            plot = plot.series(line.color(PALETTE[0]).width(3));
        }
        let dot = Series::points(&[goal[across]], &[goal[2]]);
        figure = figure.panel(plot.series(dot.color(red).width(6)));
    }

    let time = recorded("reach.time", 1)?.concat();
    let hands = recorded("reach.seen", 7 + g1::JOINTS)?
        .into_iter()
        .map(|x| {
            let state = State {
                pose: Pose {
                    place: Vector3::from_column_slice(&x[..3]),
                    turn: UnitQuaternion::new_normalize(Quaternion::new(x[3], x[4], x[5], x[6])),
                },
                positions: SVector::from_column_slice(&x[7..]),
                speeds: Whole::zeros(),
            };
            (
                g1::hand::<f64>(1).pose(&robot, &state).place,
                state.pose.place,
            )
        });
    let (hands, bodies): (Vec<_>, Vec<_>) = hands.unzip();
    let goals: Vec<Vector3<f64>> = time.iter().map(|t| g1::circle(*t).pose.place).collect();
    let side = |all: &[Vector3<f64>], i: usize| -> Vec<f64> { all.iter().map(|x| x[i]).collect() };
    let off: Vec<f64> = hands
        .iter()
        .zip(&goals)
        .map(|(a, b)| 1e3 * (a - b).norm())
        .collect();
    let sway: Vec<f64> = bodies
        .iter()
        .map(|x| 1e3 * (x - bodies[0]).xy().norm())
        .collect();
    let from = time.iter().position(|t| *t >= 3.0).context("too short")?;
    println!(
        "its hand is off by {:.0} mm at most, although its body moves by up to {:.0} mm",
        off[from..].iter().fold(0.0_f64, |most, x| most.max(*x)),
        sway.iter().fold(0.0_f64, |most, x| most.max(*x)),
    );
    let circle = LinePlot::new()
        .title("its hand, from behind")
        .x_label("y / m")
        .y_label("z / m")
        .series(
            Series::line(&side(&goals, 1), &side(&goals, 2))
                .color(gray)
                .width(7),
        )
        .series(Series::line(&side(&hands, 1), &side(&hands, 2)).color(PALETTE[1]));
    let shoved = |top: f64| Series::points(&SHOVES, &[top; 2]).color(red).width(6);
    let wrong = LinePlot::new()
        .title("how far it is off (shoves: dots)")
        .x_label("time / s")
        .y_label("mm")
        .series(Series::line(&time, &off).color(PALETTE[1]))
        .series(shoved(0.0));
    let moves = LinePlot::new()
        .title("how far its pelvis moved")
        .x_label("time / s")
        .y_label("mm")
        .series(Series::line(&time, &sway).color(PALETTE[0]))
        .series(shoved(0.0));
    let height = LinePlot::new()
        .title("how high its hand is, and should be")
        .x_label("time / s")
        .y_label("z / m")
        .series(Series::line(&time, &side(&goals, 2)).color(gray).width(7))
        .series(Series::line(&time, &side(&hands, 2)).color(PALETTE[1]));
    let path = skeg_lab_examples::output_path("ua-legs", "reach.png");
    figure
        .panel(circle)
        .panel(height)
        .panel(wrong)
        .panel(moves)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
