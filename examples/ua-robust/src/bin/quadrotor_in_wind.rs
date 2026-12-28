//! A planar quadrotor in gusts, with and without an estimate of the wind (the notes' example "A quadrotor flying in the wind").
//!
//! The wind is white noise behind a low-pass filter with a time constant of 2 s. One LQR knows only the quadrotor, and the other one also
//! the state of the wind. Both fly the nonlinear model through the same gusts.
//!
//! `quadrotor_in_wind.png`: the horizontal position, the angle and the wind. The one that knows the wind leans into a gust as soon as it comes, and does not wait until
//! it has been blown away. Look at how much less it moves for about the same tilt.
//!
//! The first controller gets the wind's state from the simulation, as in the notebook. A real one has to estimate it.
//!
//! Run: `cargo run --release -p ua-robust --bin quadrotor_in_wind`

use rand::{SeedableRng, rngs::StdRng};
use skeg::nalgebra::{Matrix2, SMatrix, Vector2, Vector6};
use skeg_lab_optimal::{
    System,
    robust::{Cost, Disturbed, Shaping},
    systems::PlanarQuadrotor,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_robust::normal;

const DT: f64 = 0.01;
const SECONDS: f64 = 20.0;
/// Seconds that a gust lasts.
const MEMORY: f64 = 2.0;
/// Density of the noise behind the wind, in N² s: the notebook's gain of 2, squared, times its sampling interval of 0.1 s.
const DENSITY: f64 = 0.4;

fn main() -> anyhow::Result<()> {
    let quadrotor = PlanarQuadrotor::default();
    let hover = quadrotor.hover();
    let (a, b) = quadrotor.jacobians(&Vector6::zeros(), &hover);
    let push = 1.0 / quadrotor.mass;
    let wind = SMatrix::<f64, 6, 2>::from_fn(|i, j| if i == j + 3 { push } else { 0.0 });
    let calm = Disturbed::continuous(a, b, wind);
    let q = Vector6::new(10.0, 10.0, 10.0, 1.0, 1.0, 0.25 / std::f64::consts::TAU);
    let cost = Cost::new(
        SMatrix::from_diagonal(&q),
        Matrix2::new(0.1, 0.05, 0.05, 0.1),
    );
    let windy: Disturbed<8, 2, 2> = calm.shaped(&Shaping::low_pass(MEMORY, DENSITY));

    let blind = calm.lqr(&cost)?.gain;
    let blind = SMatrix::<f64, 2, 8>::from_fn(|i, j| if j < 6 { blind[(i, j)] } else { 0.0 });
    let aware = windy.lqr(&cost.padded())?.gain;

    let steps = (SECONDS / DT) as usize;
    let times: Vec<f64> = (0..=steps).map(|k| k as f64 * DT).collect();
    let mut plots = [
        LinePlot::new()
            .title("Horizontal position")
            .y_label("m")
            .y_range(-0.5, 0.7),
        LinePlot::new()
            .title("Tilt")
            .y_label("rad")
            .y_range(-0.4, 0.55),
    ];
    let mut gusts = Vec::new();
    println!("              predicted cost   simulated cost   RMS position");
    for (name, gain) in [("LQR", blind), ("LQR that knows the wind", aware)] {
        // A long run for the averages, whose first seconds are drawn.
        let mut rng = StdRng::seed_from_u64(3);
        let (mut x, mut w) = (Vector6::zeros(), Vector2::zeros());
        let (mut paid, mut square, mut path) = (0.0, 0.0, Vec::new());
        let long = 100 * steps;
        for k in 0..=long {
            if k <= steps {
                path.push(x);
                gusts.push(w);
            }
            let both = SMatrix::<f64, 8, 1>::from_fn(|i, _| if i < 6 { x[i] } else { w[i - 6] });
            let u = -gain * both;
            paid += x.dot(&(cost.state * x)) + u.dot(&(cost.input * u));
            square += x[0] * x[0];
            let wind_now = wind * w;
            x = skeg::sim::rk4(|x| quadrotor.f(x, &(hover + u)) + wind_now, &x, DT);
            let noise = Vector2::from_fn(|_, _| normal(&mut rng));
            w += -w * (DT / MEMORY) + noise * ((DENSITY * DT).sqrt() / MEMORY);
        }
        println!(
            "{name:<24} {:>6.3} {:>14.3} {:>14.3} m",
            windy.average_cost(&cost.padded(), &gain),
            paid / long as f64,
            (square / long as f64).sqrt()
        );
        for (plot, row) in plots.iter_mut().zip([0, 2]) {
            let values: Vec<f64> = path.iter().map(|x| x[row]).collect();
            *plot = std::mem::take(plot).series(Series::line(&times, &values).label(name));
        }
    }
    let of = |row: usize| -> Vec<f64> { gusts[..=steps].iter().map(|w| w[row]).collect() };
    let gust = LinePlot::new()
        .title("Wind")
        .x_label("s")
        .y_label("N")
        .y_range(-0.8, 1.1)
        .series(Series::line(&times, &of(0)).label("horizontal"))
        .series(Series::line(&times, &of(1)).label("vertical"));
    let path = skeg_lab_examples::output_path("ua-robust", "quadrotor_in_wind.png");
    let [position, tilt] = plots;
    Figure::new(3, 1)
        .panel_size(900, 260)
        .panel(position)
        .panel(tilt)
        .panel(gust)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
