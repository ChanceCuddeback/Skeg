//! A UR5e draws a circle, and the better its controller knows it, the rounder that gets.
//!
//! The hand draws a circle of 0.2 m in 2 s, upright in front of the arm. All controllers have the same springs and dampers, and run 500 times per
//! second in `f32`:
//!
//! 1. springs and dampers alone, scaled by how heavy each joint is in the middle of the circle,
//! 2. the same, and what holds the arm against gravity,
//! 3. the whole model: [`Follow`],
//! 4. the whole model while the hand carries 3 kg that it does not know,
//! 5. the same if it does.
//!
//! * Left: what the hand draws in the first four cases.
//! * Right: how far it is from where it should be.
//!
//! The simulated arm takes full torques. A real one of Universal Robots holds itself against gravity, so there, `skeg_ur::Ur` goes in between.
//! It also has friction, which is not in here.
//!
//! Run: `cargo run --release -p ua-arm --bin follow_path`

use core::f64::consts::TAU;

use skeg::{
    Controller, Elapsed,
    nalgebra::{Matrix3, SVector, Vector3},
    sim::rk4,
};
use skeg_body::{Follow, Joints, Tree, Wanted};
use skeg_lab_plot::{Figure, LinePlot, PALETTE, Series, plotters::style::RGBColor};
use skeg_ur::ur5e;

type Six = SVector<f64, 6>;

const STEP: f64 = 0.002;
const STIFFNESS: f64 = 400.0;

/// The controllers, in the order of the list above.
#[derive(Clone, Copy, PartialEq)]
enum Knows {
    Nothing,
    Gravity,
    Arm,
    ArmWithLoad,
}

/// Joint positions for which the hand is at a place, starting from others that are close. Only the first three joints move. (Newton's method.)
fn reach(arm: &Tree<f64, 6>, start: &Six, place: &Vector3<f64>) -> Six {
    let mut q = *start;
    for _ in 0..20 {
        let off = place - arm.point::<f64>(&q, 5, &Vector3::zeros());
        let jacobian = arm.jacobian(&q, 5, &Vector3::zeros());
        let first: Matrix3<f64> = jacobian.fixed_view::<3, 3>(0, 0).into_owned();
        let step = first.lu().solve(&off).expect("the circle is within reach");
        for i in 0..3 {
            q[i] += step[i];
        }
    }
    q
}

/// Where the joints have to be for the circle, and how they get there.
fn circle(arm: &Tree<f64, 6>) -> (impl Fn(f64) -> Vector3<f64>, Vec<Wanted<f64, 6>>) {
    let home = Six::from([0.0, -1.2, 1.6, -2.0, -1.6, 0.0]);
    let middle = arm.point::<f64>(&home, 5, &Vector3::zeros());
    // It speeds up and slows down smoothly, and rests at both ends.
    let place = move |time: f64| {
        let part = (time / 2.0).clamp(0.0, 1.0);
        let angle = TAU * part.powi(3) * (10.0 - 15.0 * part + 6.0 * part * part);
        middle + Vector3::new(0.0, 0.1 * angle.sin(), 0.1 * (angle.cos() - 1.0))
    };
    // Slopes from places that are close in time.
    let small = 1e-3;
    let mut q = home;
    let steps = 1001;
    let wanted = (0..steps)
        .map(|k| {
            let time = f64::from(k) * STEP;
            q = reach(arm, &q, &place(time));
            let (before, after) = (
                reach(arm, &q, &place(time - small)),
                reach(arm, &q, &place(time + small)),
            );
            Wanted {
                positions: q,
                speeds: (after - before) / (2.0 * small),
                accelerations: (after - q * 2.0 + before) / (small * small),
            }
        })
        .collect();
    (place, wanted)
}

/// Where the hand is over time.
fn draw(
    robot: &Tree<f64, 6>,
    believed: &Tree<f64, 6>,
    knows: Knows,
    path: &[Wanted<f64, 6>],
) -> Vec<Vector3<f64>> {
    let mut control = Follow::new(believed.cast::<f32>(), SVector::repeat(STIFFNESS as f32));
    let weight = believed
        .mass::<f64>(&path[path.len() / 2].positions)
        .diagonal();
    let (mut q, mut v) = (path[0].positions, path[0].speeds);
    path.iter()
        .map(|wanted| {
            let hand = robot.point::<f64>(&q, 5, &Vector3::zeros());
            let torques: Six = match knows {
                Knows::Arm | Knows::ArmWithLoad => {
                    let joints = Joints {
                        positions: q.cast(),
                        speeds: v.cast(),
                    };
                    let wanted = Wanted {
                        positions: wanted.positions.cast(),
                        speeds: wanted.speeds.cast(),
                        accelerations: wanted.accelerations.cast(),
                    };
                    let torques = control.step(&(joints, wanted), Elapsed::seconds(STEP as f32));
                    torques.expect("numbers that make sense").cast()
                }
                Knows::Nothing | Knows::Gravity => {
                    let pull = (wanted.positions - q) * STIFFNESS
                        + (wanted.speeds - v) * (2.0 * STIFFNESS.sqrt());
                    let mut torques = pull.component_mul(&weight);
                    if knows == Knows::Gravity {
                        torques += believed.holding(&q);
                    }
                    torques
                }
            };
            for _ in 0..4 {
                let rates = |x: &SVector<f64, 12>| {
                    let (q, v) = (
                        x.fixed_rows::<6>(0).into_owned(),
                        x.fixed_rows::<6>(6).into_owned(),
                    );
                    let change = robot.accelerations(&q, &v, &torques);
                    SVector::from_fn(|i, _| if i < 6 { v[i] } else { change[i - 6] })
                };
                let start = SVector::<f64, 12>::from_fn(|i, _| if i < 6 { q[i] } else { v[i - 6] });
                let end = rk4(rates, &start, STEP / 4.0);
                (q, v) = (
                    end.fixed_rows::<6>(0).into_owned(),
                    end.fixed_rows::<6>(6).into_owned(),
                );
            }
            hand
        })
        .collect()
}

fn main() -> anyhow::Result<()> {
    let links = ur5e::links();
    let arm = Tree::new(links)?;
    let mut loaded = links;
    loaded[5] = links[5].with_load(
        3.0,
        &Vector3::new(0.0, 0.0, 0.05),
        &Matrix3::from_diagonal_element(0.005),
    );
    let loaded = Tree::new(loaded)?;

    let (place, path) = circle(&arm);
    let times: Vec<f64> = (0..path.len()).map(|k| k as f64 * STEP).collect();
    let runs = [
        ("springs alone", &arm, &arm, Knows::Nothing),
        ("springs, and gravity", &arm, &arm, Knows::Gravity),
        ("whole model", &arm, &arm, Knows::Arm),
        ("whole model, unknown load", &loaded, &arm, Knows::Arm),
        (
            "whole model, known load",
            &loaded,
            &loaded,
            Knows::ArmWithLoad,
        ),
    ];
    let gray = RGBColor(170, 170, 170);
    let side =
        |hands: &[Vector3<f64>], i: usize| -> Vec<f64> { hands.iter().map(|x| x[i]).collect() };
    let right: Vec<Vector3<f64>> = times.iter().map(|time| place(*time)).collect();
    let mut drawing = LinePlot::new()
        .title("What the hand draws")
        .x_label("to the side / m")
        .y_label("up / m")
        .series(
            Series::line(&side(&right, 1), &side(&right, 2))
                .color(gray)
                .width(5),
        );
    let mut errors = LinePlot::new()
        .title("How far it is off")
        .x_label("time / s")
        .y_label("distance / mm")
        .log_y(true);
    println!("The hand is off by at most:");
    for (i, (name, robot, believed, knows)) in runs.into_iter().enumerate() {
        let hands = draw(robot, believed, knows, &path);
        let off: Vec<f64> = hands
            .iter()
            .zip(&right)
            .map(|(hand, right)| 1000.0 * (hand - right).norm())
            .collect();
        println!(
            "  {:>7.2} mm with {name}",
            off.iter().copied().fold(0.0, f64::max)
        );
        let color = PALETTE[i];
        if i < 4 {
            drawing = drawing.series(Series::line(&side(&hands, 1), &side(&hands, 2)).color(color));
        }
        // The first step is exact, and a logarithm cannot show that.
        errors = errors.series(
            Series::line(&times[1..], &off[1..])
                .color(color)
                .label(name),
        );
    }
    let path = skeg_lab_examples::output_path("ua-arm", "follow_path.png");
    Figure::new(1, 2)
        .panel_size(640, 560)
        .panel(drawing)
        .panel(errors)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
