//! One quadratic function for all systems of a family.
//!
//! After the notes' "Common Lyapunov analysis for linear systems". The question here is an own experiment on
//! `ẋ = [−1, a; −1/a, −1] x`: every member has the eigenvalues `−1 ± i`, but does one `V` work for `1/a` and `a` together?
//!
//! * Left: with one `V`, its value falls although the system jumps between two members of the family (`a = 2` and `½`), at the worst moments.
//! * Right: beyond `a = 1 + √2` there is no common `V`. The worst switching still settles a bit longer, and then
//!   diverges: having no common quadratic function is not the same as being unstable.
//!
//! Run: `cargo run --release -p ua-lyapunov --bin common_lyapunov`

use skeg::{
    nalgebra::{self, Matrix2, matrix, vector},
    sim::rk4,
};
use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::region::common_lyapunov;
use skeg_lab_plot::{Figure, LinePlot, Series};

fn member(a: f64) -> Matrix2<f64> {
    matrix![-1.0, a; -1.0 / a, -1.0]
}

/// The motion that always takes the member which moves outward faster. Returns the values of `|x|`, one per 0.002 s.
fn worst_switching(a: f64, seconds: f64) -> Vec<(f64, f64)> {
    let family = [member(a), member(1.0 / a)];
    let mut x = vector![1.0, 0.0];
    let mut states = vec![(x[0], x[1])];
    for _ in 0..(seconds / 0.002) as usize {
        let outward = |m: &Matrix2<f64>| x.dot(&(m * x));
        let worst = if outward(&family[0]) > outward(&family[1]) {
            family[0]
        } else {
            family[1]
        };
        x = rk4(|x| worst * x, &x, 0.002);
        states.push((x[0], x[1]));
    }
    states
}

fn main() -> anyhow::Result<()> {
    let family = [member(2.0), member(0.5)];
    let p =
        common_lyapunov(&family).ok_or_else(|| anyhow::anyhow!("a = 2 has a common function"))?;
    println!("a = 2: P ={p:.4}");
    let states = worst_switching(2.0, 4.0);
    let times: Vec<f64> = (0..states.len()).map(|k| k as f64 * 0.002).collect();
    let values: Vec<f64> = states
        .iter()
        .map(|&(x, y)| vector![x, y].dot(&(p * vector![x, y])))
        .collect();
    anyhow::ensure!(values.windows(2).all(|v| v[1] < v[0]), "V must fall");

    let (mut low, mut high) = (2.0, 4.0);
    while high - low > 1e-6 {
        let a = 0.5 * (low + high);
        if common_lyapunov(&[member(a), member(1.0 / a)]).is_some() {
            low = a;
        } else {
            high = a;
        }
    }
    println!(
        "A common V exists up to a = {low:.5} (1 + √2 = {:.5})",
        1.0 + 2.0_f64.sqrt()
    );

    // How much |x| grows per second under the worst switching.
    let ratios = linspace(1.0, 5.0, 81);
    let growth: Vec<f64> = ratios
        .iter()
        .map(|&a| {
            let &(x, y) = &worst_switching(a, 20.0)[10_000];
            x.hypot(y).ln() / 20.0
        })
        .collect();
    let unstable = ratios.iter().zip(&growth).find(|(_, g)| **g > 0.0);
    println!(
        "The worst switching diverges from about a = {:.2}",
        unstable.map_or(f64::NAN, |u| *u.0)
    );

    let left = LinePlot::new()
        .title("Worst switching for a = 2")
        .x_label("time in s")
        .y_label("common V")
        .log_y(true)
        .series(Series::line(&times, &values));
    let right = LinePlot::new()
        .title("Growth under the worst switching")
        .x_label("a")
        .y_label("growth rate in 1/s")
        .x_range(1.0, 5.0)
        .y_range(-1.1, 0.8)
        .series(Series::line(&ratios, &growth).label("growth"))
        .series(Series::line(&[low, low], &[-1.1, 0.4]).label("no common V beyond"))
        .series(Series::line(&[1.0, 5.0], &[0.0, 0.0]).width(1));
    let path = skeg_lab_examples::output_path("ua-lyapunov", "common_lyapunov.png");
    let figure = Figure::new(1, 2).panel_size(520, 420);
    figure.panel(left).panel(right).save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
