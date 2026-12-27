//! A swing-up that gets better with every try (the notes' section "Model-based Iterative Learning Control").
//!
//! A pendulum should swing up in 3 s along a given path. The model thinks it weighs 0.7 kg and has no friction, while the real one
//! weighs 1 kg. There is no feedback during a try. Between two tries, the model says how to change the torques to remove the error that was measured.
//!
//! * `iterative_learning.png`, left: the angle in the first tries, against the wanted one.
//! * Middle: the error of each try. With the same torques and no learning it would stay at the first dot. With a noise that is different in each try,
//!   learning stops at the noise, and faster learning (a small price on changes) takes more of it into the torques.
//! * Right: the torques of the wrong model and those that were learned, which are those of the real pendulum.
//!
//! Run: `cargo run --release -p ua-robust --bin iterative_learning`

use std::f64::consts::PI;

use rand::{SeedableRng, rngs::StdRng};
use skeg::nalgebra::{Matrix1, Matrix2, Vector1, Vector2};
use skeg_lab_optimal::{System, identify::Rehearsal, systems::Pendulum};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use ua_robust::normal;

const DT: f64 = 0.05;
const STEPS: usize = 60;
const TRIES: usize = 20;

/// Torques that lead along a smooth path from hanging down to upright, for a given pendulum: the inverse of each step.
fn torques(pendulum: &Pendulum) -> (Vec<Vector1<f64>>, Vec<Vector2<f64>>) {
    let (mut x, mut inputs, mut states) = (Vector2::zeros(), Vec::new(), vec![Vector2::zeros()]);
    for k in 0..STEPS {
        // A polynomial that starts and ends at rest.
        let s = (k as f64 + 1.0) / STEPS as f64;
        let wanted = PI * s.powi(3) * (10.0 - 15.0 * s + 6.0 * s * s);
        let speed = PI * 30.0 * s * s * (1.0 - s).powi(2) / (STEPS as f64 * DT);
        // Newton on the velocity at the end of the step, pulled a little toward the wanted angle.
        let mut u = Vector1::zeros();
        for _ in 0..5 {
            let miss = |u: &Vector1<f64>| {
                let next = pendulum.step(&x, u, DT);
                next[1] - speed - 2.0 * (wanted - next[0])
            };
            let slope = (miss(&(u + Vector1::new(1e-4))) - miss(&u)) / 1e-4;
            u[0] -= miss(&u) / slope;
        }
        x = pendulum.step(&x, &u, DT);
        inputs.push(u);
        states.push(x);
    }
    (inputs, states)
}

fn main() -> anyhow::Result<()> {
    let real = Pendulum::default();
    let model = Pendulum {
        mass: 0.7,
        damping: 0.0,
        ..real
    };
    let (ideal, wanted) = torques(&real);
    let (first, _) = torques(&model);
    let run = |inputs: &[Vector1<f64>], noise: f64, rng: &mut StdRng| {
        let mut x = Vector2::zeros();
        let mut path = vec![x];
        for u in inputs {
            x = real.step(&x, &(u + Vector1::new(noise * normal(rng))), DT);
            path.push(x);
        }
        path
    };
    let times: Vec<f64> = (0..=STEPS).map(|k| k as f64 * DT).collect();
    let angle = |path: &[Vector2<f64>]| -> Vec<f64> { path.iter().map(|x| x[0]).collect() };

    let mut tries = LinePlot::new()
        .title("Angle")
        .x_label("s")
        .y_label("rad")
        .y_range(-2.0, 5.5)
        .series(
            Series::line(&times, &angle(&wanted))
                .color(Colormap::Gray.color(0.6))
                .width(6)
                .label("wanted"),
        );
    let mut errors = LinePlot::new()
        .title("Error of each try")
        .x_label("try")
        .y_label("RMS of angle and velocity")
        .log_y(true)
        .y_range(1e-10, 1e7);
    let count: Vec<f64> = (1..=TRIES).map(|k| k as f64).collect();
    let mut learned = Vec::new();
    for (name, price, noise) in [
        ("no noise", 1e-3, 0.0),
        ("noise, careful", 0.3, 0.05),
        ("noise, fast", 1e-3, 0.05),
    ] {
        let rehearsal = Rehearsal {
            wanted: wanted.clone(),
            error: Matrix2::identity(),
            change: Matrix1::new(price),
            dt: DT,
        };
        let mut rng = StdRng::seed_from_u64(2);
        let (mut inputs, mut curve) = (first.clone(), Vec::new());
        for k in 0..TRIES {
            let path = run(&inputs, noise, &mut rng);
            let off: f64 = path
                .iter()
                .zip(&wanted)
                .map(|(a, b)| (a - b).norm_squared())
                .sum();
            curve.push((off / STEPS as f64).sqrt());
            if noise == 0.0 && k < 4 {
                tries = tries
                    .series(Series::line(&times, &angle(&path)).label(format!("try {}", k + 1)));
            }
            inputs = rehearsal
                .improve(&model, &path, &inputs)
                .ok_or_else(|| anyhow::anyhow!("the lesson makes no sense"))?;
        }
        let late = curve[TRIES - 10..].iter().sum::<f64>() / 10.0;
        println!(
            "{name:<16} {:.2} at first, {:.1e} after 3 lessons, {late:.1e} in the last 10 tries",
            curve[0], curve[3]
        );
        errors = errors.series(Series::line(&count, &curve).label(name));
        if noise == 0.0 {
            learned = inputs;
        }
    }
    let gap = learned
        .iter()
        .zip(&ideal)
        .map(|(a, b)| (a - b).amax())
        .fold(0.0, f64::max);
    println!("the learned torques are those of the real pendulum up to {gap:.1e} N m");
    let of = |u: &[Vector1<f64>]| -> Vec<f64> { u.iter().map(|u| u[0]).collect() };
    let torque = LinePlot::new()
        .title("Torque")
        .x_label("s")
        .y_label("N m")
        .y_range(-3.0, 9.0)
        .series(
            Series::line(&times[..STEPS], &of(&ideal))
                .color(Colormap::Gray.color(0.6))
                .width(6)
                .label("right for the real one"),
        )
        .series(Series::line(&times[..STEPS], &of(&first)).label("wrong model"))
        .series(Series::line(&times[..STEPS], &of(&learned)).label("learned"));
    let path = skeg_lab_examples::output_path("ua-robust", "iterative_learning.png");
    Figure::new(1, 3)
        .panel_size(500, 440)
        .panel(tries)
        .panel(errors)
        .panel(torque)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
