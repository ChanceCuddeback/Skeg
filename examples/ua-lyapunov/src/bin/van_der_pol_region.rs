//! The region of attraction of the Van der Pol oscillator in reversed time.
//!
//! After the notes' "Region of attraction for the time-reversed Van der Pol oscillator" and the notebook
//! `van_der_pol_w_alternations`. The true edge is the limit cycle, known from simulation.
//!
//! * Orange: the `V` of the linear part, and the largest level that is proven.
//! * Alternations over all quadratic `V` gain little: no ellipse has more than 48.4 % of the area.
//! * With degree 4 the edge can bend, and the proof covers most of the region.
//!
//! Run: `cargo run --release -p ua-lyapunov --bin van_der_pol_region`

use skeg::nalgebra::{self, SMatrix, Vector1, matrix, vector};
use skeg_lab_optimal::{
    System,
    region::{Dynamics, grow, lyapunov_matrix},
    sos::Polynomial,
    systems::VanDerPol,
};
use skeg_lab_plot::{Figure, LinePlot, Series};
use ua_lyapunov::{area, edge};

fn main() -> anyhow::Result<()> {
    let [q, w] = Polynomial::variables();
    let system = Dynamics::smooth(vec![-w.clone(), &q + (&q * &q - 1.0) * &w]);
    let p = lyapunov_matrix(&matrix![0.0, -1.0; 1.0, -1.0], &SMatrix::identity())
        .ok_or_else(|| anyhow::anyhow!("the linear part must be stable"))?;
    let v = Polynomial::quadratic(&p);

    // In forward time, everything ends on the limit cycle.
    let model = VanDerPol::default();
    let settled = model.simulate(&vector![2.0, 0.0], 0.01, 5000, |_, _| Vector1::zeros())[5000];
    let lap = model.simulate(&settled, 0.01, 667, |_, _| Vector1::zeros());
    let (x, y): (Vec<f64>, Vec<f64>) = lap.iter().map(|x| (x[0], x[1])).unzip();
    let whole = area(&x, &y);

    let quadratic = grow::<2>(&v, &system, 2, 2, 8)?;
    let quartic = grow::<2>(&v, &system, 4, 6, 25)?;
    let first = &quadratic[0];
    println!(
        "V of the linear part: proven up to {:.4} (exact: 2.3045)",
        first.level
    );
    println!("Share of the true region:");
    let mut plot = LinePlot::new()
        .title("Van der Pol, reversed")
        .x_label("q")
        .y_label("dq/dt")
        .x_range(-2.6, 3.9)
        .y_range(-3.0, 3.0)
        .series(Series::line(&x, &y).width(3).label("true edge"));
    let last = |list: &[_]| list.len() - 1;
    for (region, name) in [
        (first, "linear part".to_string()),
        (&quadratic[last(&quadratic)], "best ellipse".to_string()),
        (&quartic[last(&quartic)], "degree 4".to_string()),
    ] {
        let (x, y) = edge(region);
        println!("  {name:<12} {:.1} %", 100.0 * area(&x, &y) / whole);
        plot = plot.series(Series::line(&x, &y).label(name));
    }
    println!("V of degree 4 = {:.3}", quartic[last(&quartic)].v);
    let (rounds, shares): (Vec<f64>, Vec<f64>) = quartic
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let (x, y) = edge(r);
            (k as f64, 100.0 * area(&x, &y) / whole)
        })
        .unzip();
    let progress = LinePlot::new()
        .title("Alternations with degree 4")
        .x_label("round")
        .y_label("proven share of the area in %")
        .y_range(0.0, 100.0)
        .series(Series::line(&rounds, &shares));
    let path = skeg_lab_examples::output_path("ua-lyapunov", "van_der_pol_region.png");
    let figure = Figure::new(1, 2).panel_size(560, 500);
    figure.panel(plot).panel(progress).save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
