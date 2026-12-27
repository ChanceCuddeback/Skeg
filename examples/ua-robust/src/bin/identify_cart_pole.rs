//! The masses and the length of a cart-pole from noisy recordings (the notes' example "Parameter estimation for the Cart-Pole").
//!
//! Three ways: forces and accelerations, energy, and a simulation that is fitted as a whole. All of them find the lumped parameters
//! `m_cart + m_pole`, `m_pole l` and `m_pole l²`.
//!
//! * `identify_cart_pole.png`, left: the largest relative error against the noise of the sensors, mean of 20 recordings. The error of the
//!   forces grows with the square of the noise, because the noise is also in what they are divided by. The simulation error grows in proportion to it, and is as small as possible.
//! * Right: one recording of the pole with noise, and what the parameters predict from its start. Being off by a few percent is
//!   enough to lose the phase.
//!
//! Run: `cargo run --release -p ua-robust --bin identify_cart_pole`

use rand::{SeedableRng, rngs::StdRng};
use skeg::nalgebra::{Vector1, Vector2, Vector3, Vector4};
use skeg_lab_core::grid::logspace;
use skeg_lab_optimal::{
    System,
    identify::{CartPoleForces, Forces, Record, energy_rows, fit, force_rows, refine},
    systems::CartPole,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_robust::normal;

const DT: f64 = 0.02;
/// Samples in a recording, and in each piece of it that is simulated.
const SAMPLES: usize = 200;
const PIECE: usize = 50;
const RUNS: usize = 20;

/// Four seconds under a force that changes with two frequencies, as sensors with this noise see them.
fn record(noise: f64, which: usize, rng: &mut StdRng) -> Record<2> {
    let force = |t: f64| 40.0 * ((2 * which + 3) as f64 * t).sin() + 25.0 * (7.3 * t).sin();
    let start = Vector4::new(0.0, 0.5 + which as f64, 0.0, 0.0);
    let path = CartPole::default().simulate(&start, DT, SAMPLES - 1, |t, _| Vector1::new(force(t)));
    let mut seen = |a: f64, b: f64| Vector2::new(a + noise * normal(rng), b + noise * normal(rng));
    Record {
        dt: DT,
        q: path.iter().map(|x| seen(x[0], x[1])).collect(),
        v: path.iter().map(|x| seen(x[2], x[3])).collect(),
        u: (0..SAMPLES)
            .map(|k| Vector2::new(force(k as f64 * DT), 0.0))
            .collect(),
    }
}

fn pieces(record: &Record<2>) -> Vec<Record<2>> {
    (0..SAMPLES / PIECE)
        .map(|i| {
            let range = i * PIECE..(i + 1) * PIECE;
            Record {
                dt: DT,
                q: record.q[range.clone()].to_vec(),
                v: record.v[range.clone()].to_vec(),
                u: record.u[range].to_vec(),
            }
        })
        .collect()
}

/// The parameters from the forces, from the energy, and from simulations.
fn identify(noise: f64, rng: &mut StdRng) -> anyhow::Result<[Vector3<f64>; 3]> {
    let model = CartPoleForces::default();
    let records: Vec<_> = (0..2).map(|i| record(noise, i, rng)).collect();
    let unclear = || anyhow::anyhow!("the recordings do not tell the parameters");
    let rows: Vec<_> = records
        .iter()
        .flat_map(|r| force_rows(&model, r, 4))
        .collect();
    let forces = fit(&rows).ok_or_else(unclear)?.parameters;
    let rows: Vec<_> = records
        .iter()
        .flat_map(|r| energy_rows(&model, r, 25))
        .collect();
    let energy = fit(&rows).ok_or_else(unclear)?.parameters;
    let short: Vec<_> = records.iter().flat_map(pieces).collect();
    let whole = refine(&model, &short, &forces, (noise, noise)).ok_or_else(unclear)?;
    Ok([forces, energy, whole.parameters])
}

fn main() -> anyhow::Result<()> {
    let names = ["forces", "energy", "simulation"];
    let truth = Vector3::new(11.0, 0.5, 0.25);
    let mut rng = StdRng::seed_from_u64(1);
    let noises = logspace(-3.0, -1.0, 7);
    let mut errors = [const { Vec::new() }; 3];
    println!("largest relative error, mean of {RUNS}:");
    println!("   noise     forces     energy  simulation");
    for &noise in &noises {
        let mut sums = [0.0; 3];
        for _ in 0..RUNS {
            for (sum, found) in sums.iter_mut().zip(identify(noise, &mut rng)?) {
                *sum += (found - truth).component_div(&truth).amax() / RUNS as f64;
            }
        }
        println!(
            "{noise:>8.4} {:>10.1e} {:>10.1e} {:>10.1e}",
            sums[0], sums[1], sums[2]
        );
        errors.iter_mut().zip(sums).for_each(|(e, s)| e.push(s));
    }
    let mut accuracy = LinePlot::new()
        .title("Error of the parameters")
        .x_label("noise of the sensors (m, rad, m/s, rad/s)")
        .y_label("largest relative error")
        .log_x(true)
        .log_y(true)
        .y_range(1e-4, 10.0);
    for (name, errors) in names.iter().zip(&errors) {
        accuracy = accuracy.series(Series::line(&noises, errors).label(*name));
    }

    let noise = 0.05;
    let found = identify(noise, &mut rng)?;
    println!(
        "one try with a noise of {noise}: (m_cart + m_pole, m_pole l, m_pole l²), true: 11, 0.5, 0.25"
    );
    let seen = record(noise, 0, &mut rng);
    let times: Vec<f64> = (0..SAMPLES).map(|k| k as f64 * DT).collect();
    let angles: Vec<f64> = seen.q.iter().map(|q| q[1]).collect();
    let mut prediction = LinePlot::new()
        .title(format!(
            "Prediction of the pole, learned with noise {noise}"
        ))
        .x_label("s")
        .y_label("rad")
        .y_range(-1.8, 3.2)
        .series(Series::points(&times, &angles).label("measured"));
    for (name, lumped) in names.iter().zip(&found) {
        println!(
            "  {name:<10} {:.3}, {:.4}, {:.4}",
            lumped[0], lumped[1], lumped[2]
        );
        let mut x = Vector4::new(0.0, 0.5, 0.0, 0.0);
        let mut path = Vec::with_capacity(SAMPLES);
        for u in &seen.u {
            path.push(x[1]);
            let rates = |x: &Vector4<f64>| {
                let (q, v) = (Vector2::new(x[0], x[1]), Vector2::new(x[2], x[3]));
                let a = CartPoleForces::default().accelerations::<f64, f64>(lumped, &q, &v, u);
                Vector4::new(v[0], v[1], a[0], a[1])
            };
            x = skeg::sim::rk4(rates, &x, DT);
        }
        prediction = prediction.series(Series::line(&times, &path).label(*name));
    }
    let path = skeg_lab_examples::output_path("ua-robust", "identify_cart_pole.png");
    Figure::new(1, 2)
        .panel_size(640, 460)
        .panel(accuracy)
        .panel(prediction)
        .save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
