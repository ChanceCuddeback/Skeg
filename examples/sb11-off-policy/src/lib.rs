//! Shared pieces for the Sutton & Barto Chapter 11 examples.

use skeg_lab_plot::plotters::style::RGBColor;
use skeg_lab_plot::{Colormap, LinePlot, PALETTE, Series};

/// Values recorded over time, one vector per step.
#[derive(Clone, Debug, Default)]
pub struct History {
    rows: Vec<Vec<f64>>,
}

impl History {
    /// Record the values at the next time step.
    pub fn push(&mut self, values: &[f64]) {
        self.rows.push(values.to_vec());
    }

    /// Component `i` over time.
    pub fn component(&self, i: usize) -> Vec<f64> {
        self.rows.iter().map(|row| row[i]).collect()
    }

    /// The latest values.
    ///
    /// # Panics
    ///
    /// If nothing was recorded.
    pub fn last(&self) -> &[f64] {
        self.rows.last().expect("at least one record")
    }

    /// Largest absolute value over all components and times.
    pub fn max_abs(&self) -> f64 {
        self.rows.iter().flatten().fold(0.0, |m, v| m.max(v.abs()))
    }

    /// Add Baird's eight weights to `plot`, then one line for each further component,
    /// named by `extra`. The six weights of the upper states share a color scale,
    /// because they play the same role.
    pub fn plot(&self, mut plot: LinePlot, extra: &[&str]) -> LinePlot {
        for i in 0..6 {
            plot = plot.series(
                Series::indexed(&self.component(i))
                    .label(format!("w{}", i + 1))
                    .color(Colormap::Viridis.color(0.4 + 0.1 * i as f64)),
            );
        }
        let rest = ["w7", "w8"].iter().chain(extra);
        let colors = [
            PALETTE[1],
            PALETTE[0],
            RGBColor(0, 0, 0),
            RGBColor(150, 150, 150),
        ];
        for (k, (&label, color)) in rest.zip(colors).enumerate() {
            plot = plot.series(
                Series::indexed(&self.component(6 + k))
                    .label(label)
                    .color(color),
            );
        }
        plot
    }
}

/// Format a vector with two decimals.
pub fn show(v: &[f64]) -> String {
    let parts: Vec<String> = v.iter().map(|x| format!("{x:.2}")).collect();
    format!("({})", parts.join(", "))
}
