//! The region of attraction of `ẋ = −x + x³`, from inside and from outside.
//!
//! After the notes' examples "Region of attraction for the one-dimensional cubic system", "Maximizing the ROA
//! for the cubic polynomial system" and "Outer approximation for the cubic polynomial".
//!
//! * Left: `V = x²` falls exactly where `|x| < 1`. The polynomial `x² (V − ρ) − λ V̇` with the best `ρ = 1` and `λ = ½` is 0 everywhere, which
//!   is why the solver cannot prove `ρ = 1` itself, only a little less.
//! * Right: a function `B` with `B(0) = 0.1`. The notes allow `Ḃ ≤ 0.1 x²` and get an edge at 1.005 (their text asks for a negative `Ḃ`,
//!   but the sign in the code allows a positive one). Only `Ḃ ≤ 0` proves that `B > 0` on the whole region of attraction. But then
//!   the best `B` of degree 4 is constant, and says nothing.
//!
//! Run: `cargo run --release -p ua-lyapunov --bin cubic_region`

use skeg::nalgebra::{self, matrix};
use skeg_lab_core::grid::linspace;
use skeg_lab_optimal::{
    region::{Dynamics, largest_level, largest_level_by_search},
    sos::{Monomial, Polynomial, Program, monomials},
};
use skeg_lab_plot::{Figure, LinePlot, Series};

/// The even `B` of degree 4 with `Ḃ ≤ slack · x²` that is lowest on average between −2 and 2.
fn around(rates: &[Polynomial], slack: f64) -> anyhow::Result<Polynomial> {
    let [x] = Polynomial::variables();
    let mut program = Program::new(1);
    let b = program.polynomial(&[0, 2, 4].map(|p| Monomial::new(&[p])));
    program.require_squares(&(b.along(rates) * -1.0 + &(&x * &x * slack)));
    program.require_zero(&(b.at(&[0.0]) - &Polynomial::constant(1, 0.1)));
    // W ≥ 0 and W ≥ B + 1, with the smallest integral.
    let w = program.squares(&monomials(1, 0..=2));
    program.require_squares(&(w.clone() - &b - &Polynomial::constant(1, 1.0)));
    let integral = w.map(|p| {
        let term = |(m, c): (&Monomial, f64)| {
            let n = i32::from(m.powers()[0]) + 1;
            c * (2.0_f64.powi(n) - (-2.0_f64).powi(n)) / f64::from(n)
        };
        Polynomial::constant(1, p.terms().map(term).sum())
    });
    program.minimize(&integral);
    Ok(program.solve()?.value(&b))
}

fn main() -> anyhow::Result<()> {
    let [x] = Polynomial::variables();
    let rates = vec![x.power(3) - &x];
    let system = Dynamics::smooth(rates.clone());
    let v = Polynomial::quadratic(&matrix![1.0]);
    let region = largest_level::<1>(&v, &system, 0)?;
    println!("V = x², and the exact level is 1:");
    println!(
        "  one program:  the solver says {:.9}, proven up to {:.6}",
        region.highest, region.level
    );
    let proof = &region.certificates[0];
    println!(
        "  smallest eigenvalue {:.1e}, needed {:.1e} for rounding; the solver missed the polynomial by {:.1e}",
        proof.smallest, proof.needed, proof.residual
    );
    let search = largest_level_by_search::<1>(&v, &system, 2)?;
    println!("  by bisection: proven up to {:.6}", search.level);

    let xs = linspace(-1.6, 1.6, 321);
    let values = |p: &Polynomial| -> Vec<f64> { xs.iter().map(|&x| p.at(&[x])).collect() };
    let fall = v.along(&rates);
    let left = LinePlot::new()
        .title("From inside: V = x²")
        .x_label("x")
        .y_range(-0.5, 3.0)
        .series(Series::line(&xs, &values(&v)).label("V"))
        .series(Series::line(&xs, &values(&fall)).label("dV/dt"))
        .series(
            Series::line(&[-1.0, 1.0], &[0.0, 0.0])
                .width(5)
                .label("proven"),
        );

    let mut right = LinePlot::new()
        .title("From outside: B > 0")
        .x_label("x")
        .y_range(-0.5, 0.6)
        .series(Series::line(&[-1.6, 1.6], &[0.0, 0.0]).width(1));
    println!("B > 0 around the region:");
    for (slack, name) in [(0.1, "dB/dt ≤ 0.1 x²"), (0.0, "dB/dt ≤ 0")] {
        let b = around(&rates, slack)?;
        let edge = linspace(0.0, 10.0, 10_001)
            .into_iter()
            .find(|&x| b.at(&[x]) < 0.0);
        let edge = edge.map_or_else(|| "no edge".into(), |x| format!("edge at {x:.3}"));
        println!("  {name}: B = {b:.4}, {edge}");
        right = right.series(Series::line(&xs, &values(&b)).label(name));
    }
    let path = skeg_lab_examples::output_path("ua-lyapunov", "cubic_region.png");
    let figure = Figure::new(1, 2).panel_size(520, 440);
    figure.panel(left).panel(right).save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
