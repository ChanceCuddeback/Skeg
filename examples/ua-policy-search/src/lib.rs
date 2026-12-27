//! Shared pieces for the policy search examples.

use skeg_lab_plot::{Colormap, Figure, LinePlot, Series};

/// Adds a map of `height` to a plot: a grid of dots, whose color goes from dark (`low`) to light (`high`) in
/// steps, so that the edges between them are contour lines. Where there is no height, it stays white.
pub fn with_map(
    mut plot: LinePlot,
    [left, right]: [f64; 2],
    [bottom, top]: [f64; 2],
    [low, high]: [f64; 2],
    height: impl Fn(f64, f64) -> Option<f64>,
) -> LinePlot {
    const DOTS: usize = 110;
    const BANDS: usize = 14;
    let mut bands = vec![(Vec::new(), Vec::new()); BANDS];
    for i in 0..DOTS * DOTS {
        let part = |i: usize| (i as f64 + 0.5) / DOTS as f64;
        let x = left + (right - left) * part(i % DOTS);
        let y = bottom + (top - bottom) * part(i / DOTS);
        if let Some(height) = height(x, y) {
            let band = ((height - low) / (high - low) * BANDS as f64).max(0.0) as usize;
            let (xs, ys) = &mut bands[band.min(BANDS - 1)];
            xs.push(x);
            ys.push(y);
        }
    }
    for (band, (xs, ys)) in bands.iter().enumerate() {
        let color = Colormap::Viridis.color(0.15 + 0.85 * band as f64 / (BANDS - 1) as f64);
        plot = plot.series(Series::points(xs, ys).color(color).width(3));
    }
    plot.x_range(left, right).y_range(bottom, top)
}

/// Saves a figure of this package and says where.
///
/// # Errors
///
/// If it cannot be written.
pub fn save(figure: &Figure, name: &str) -> anyhow::Result<()> {
    let path = skeg_lab_examples::output_path("ua-policy-search", &format!("{name}.png"));
    figure.save(&path)?;
    println!("Wrote {}", path.display());
    Ok(())
}
