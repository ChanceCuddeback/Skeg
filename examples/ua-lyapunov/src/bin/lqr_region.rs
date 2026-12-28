//! From where does LQR with a weak motor hold a pendulum upright? Proven against sampled.
//!
//! After the notes' "Regions of attraction and LQR" and "Closed-loop dynamics with input saturations". The motor has 40 % of the torque
//! that holds the pendulum horizontally.
//!
//! Left, with `V` from LQR, so the ellipses have the same shape:
//!
//! * without a limit, for the model expanded to degree 3. That one is much too optimistic for the real motor;
//! * with the limit, also expanded, and the largest level that sampling the real model finds. They almost touch.
//!
//! Right, for the exact model in `sin q` and `1 − cos q`: the region of the clipped LQR, and that of a controller of degree 3 whose
//! region was made as large as possible, in turns with the shape of `V` (the notes' "Control design via alternations"). The gray points
//! are starts from which the clipped LQR gets there in a simulation, so the proven set is still far from the true one.
//!
//! Run: `cargo run --release -p ua-lyapunov --bin lqr_region`

use std::f64::consts::PI;

use rand::{SeedableRng, rngs::StdRng};
use skeg::nalgebra::{self, SVector, Vector1, Vector2, matrix, vector};
use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    System,
    region::{Dynamics, Region, design, largest_level, sampled_level, taylor},
    sos::Polynomial,
    systems::Pendulum,
};
use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};
use ua_lyapunov::{ellipse, feedback, outline};

/// `sin q`, `1 − cos q` and the speed.
fn lift(x: &Vector2<f64>) -> SVector<f64, 3> {
    vector![x[0].sin(), 1.0 - x[0].cos(), x[1]]
}

/// The edge of a region in lifted variables, in terms of the angle and the speed.
fn lifted_edge(region: &Region<3>) -> (Vec<f64>, Vec<f64>) {
    outline(360, |d| {
        let steps = linspace(0.0, 12.0, 12_001);
        let outside = |r: &f64| !region.contains(&lift(&(d * *r)));
        steps.into_iter().find(outside).unwrap_or(12.0)
    })
}

fn main() -> anyhow::Result<()> {
    let model = Pendulum::default();
    let inertia = model.mass * model.length * model.length;
    let weight = model.mass * model.gravity * model.length;
    let limit = vector![0.4 * weight];
    // LQR with Q = diag(10, 1) and R = 1, from Drake.
    let gain = matrix![10.741_011_052_08, 2.425_966_255_918_71];
    let s =
        matrix![15.232_066_986_722_8, 2.685_252_763_02; 2.685_252_763_02, 0.606_491_563_979_679];

    let upright = vector![PI, 0.0];
    let expanded = taylor(&model, &upright, &Vector1::zeros(), 3);
    let v = Polynomial::quadratic(&s);
    let policy = [feedback(&gain)];
    let free = largest_level::<2>(&v, &Dynamics::closed::<2>(&expanded, &policy), 2)?;
    let clipped = Dynamics::saturated::<2, 1>(&expanded, &policy, &-limit, &limit);
    let clipped = largest_level::<2>(&v, &clipped, 2)?;
    let push = |x: &Vector2<f64>| Vector1::new((-gain * x)[0].clamp(-limit[0], limit[0]));
    let real = |x: &Vector2<f64>| model.f(&(upright + x), &push(x));
    let mut rng = StdRng::seed_from_u64(0);
    let sampled = sampled_level(real, &s, 200.0, 2000, &mut rng);
    println!("Largest level of V = xᵀ S x:");
    println!("  no limit, expanded:   {:.3} proven", free.level);
    println!("  with limit, expanded: {:.4} proven", clipped.level);
    println!("  with limit, real:     {sampled:.4} sampled");

    let mut left = LinePlot::new()
        .title("V from LQR")
        .x_label("angle from upright in rad")
        .y_label("speed in rad/s")
        .x_range(-1.0, 1.4)
        .y_range(-5.0, 5.0);
    for (level, name) in [
        (free.level, "no limit"),
        (clipped.level, "limit, proven"),
        (sampled, "limit, sampled"),
    ] {
        let (x, y) = ellipse(&s, level);
        left = left.series(Series::line(&x, &y).label(name));
    }

    // The exact model.
    let [sin, cos, speed, torque] = Polynomial::variables();
    let rates = [
        &speed - &cos * &speed,
        &sin * &speed,
        (torque - &speed * model.damping + &sin * weight) * (1.0 / inertia),
    ];
    let [sin, cos, _] = Polynomial::variables();
    let circle = [&sin * &sin + &cos * &cos - &cos * 2.0];
    let v = Polynomial::quadratic(&matrix![
        s[(0, 0)], 0.0, s[(0, 1)];
        0.0, s[(0, 0)], 0.0;
        s[(0, 1)], 0.0, s[(1, 1)]
    ]);
    let policy = [feedback(&matrix![gain[0], 0.0, gain[1]])];
    let exact = Dynamics::saturated::<3, 1>(&rates, &policy, &-limit, &limit).on(circle.to_vec());
    let lqr = largest_level::<3>(&v, &exact, 2)?;
    let designs = design::<3, 1>(&rates, &circle, &policy, &v, (&-limit, &limit), 3, 2, 6)?;

    let ends_upright = |x: &Vector2<f64>, policy: &Polynomial| {
        let clip = |x: &Vector2<f64>| {
            let u = policy.at(lift(&(x - upright)).as_slice());
            Vector1::new(u.clamp(-limit[0], limit[0]))
        };
        let end = model.simulate(&(upright + x), 0.005, 2000, |_, x| clip(x))[2000] - upright;
        end.norm() < 1e-2
    };
    let mut good = (Vec::new(), Vec::new());
    for angle in linspace(-1.5, 1.5, 61) {
        for speed in linspace(-6.0, 6.0, 49) {
            if ends_upright(&vector![angle, speed], &policy[0]) {
                good.0.push(angle);
                good.1.push(speed);
            }
        }
    }
    let mut right = LinePlot::new()
        .title("Exact model")
        .x_label("angle from upright in rad")
        .y_label("speed in rad/s")
        .x_range(-1.2, 1.9)
        .y_range(-6.0, 6.0)
        .series(
            Series::points(&good.0, &good.1)
                .color(Colormap::Gray.color(0.75))
                .label("LQR, simulated"),
        );
    println!("Exact model, area in rad²/s:");
    println!("  LQR, simulated: {:.2}", good.0.len() as f64 * 0.05 * 0.25);
    let last = &designs[designs.len() - 1];
    for (region, name) in [(&lqr, "LQR, proven"), (&last.region, "designed, proven")] {
        let (x, y) = lifted_edge(region);
        println!("  {name}: {:.2}", ua_lyapunov::area(&x, &y));
        right = right.series(Series::line(&x, &y).label(name));
    }
    println!("After {} rounds: u = {:.3}", designs.len(), last.policy[0]);
    let (x, y) = lifted_edge(&last.region);
    let from_edge = x.iter().zip(&y).step_by(10);
    let failed = from_edge
        .filter(|(x, y)| !ends_upright(&vector![0.99 * **x, 0.99 * **y], &last.policy[0]))
        .count();
    println!("Of 37 starts next to its edge, {failed} do not end upright");
    let path = skeg_lab_examples::output_path("ua-lyapunov", "lqr_region.png");
    let figure = Figure::new(1, 2).panel_size(560, 500);
    figure.panel(left).panel(right).save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
