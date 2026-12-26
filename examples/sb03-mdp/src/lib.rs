//! Shared pieces for the Sutton & Barto Chapter 3 examples.
//!
//! [`save_grids`] draws grid worlds the way the book does: a number or arrows in
//! every cell.

use std::path::Path;

use skeg_lab_plot::Colormap;
use skeg_lab_plot::plotters::prelude::*;
use skeg_lab_plot::plotters::style::text_anchor::{HPos, Pos, VPos};
use skeg_lab_rl::gridworld::{DOWN, LEFT, RIGHT};

/// What one cell of a [`GridPanel`] shows.
#[derive(Clone, Debug)]
pub enum CellMark {
    /// A short text, such as a value.
    Text(String),
    /// One arrow per listed action (indices of `skeg_lab_rl::gridworld`).
    Arrows(Vec<usize>),
}

/// A grid of cells with a title, stored row by row.
#[derive(Clone, Debug)]
pub struct GridPanel {
    /// Text above the grid.
    pub title: String,
    /// Number of columns.
    pub cols: usize,
    /// Contents of the cells.
    pub marks: Vec<CellMark>,
    /// Background of each cell between 0 (low) and 1 (high).
    pub shade: Vec<f64>,
}

impl GridPanel {
    /// Values with one decimal, shaded from the lowest to the highest.
    pub fn values(title: impl Into<String>, cols: usize, values: &[f64]) -> Self {
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let span = if hi > lo { hi - lo } else { 1.0 };
        Self {
            title: title.into(),
            cols,
            marks: values
                .iter()
                .map(|v| CellMark::Text(format!("{v:.1}")))
                .collect(),
            shade: values.iter().map(|v| (v - lo) / span).collect(),
        }
    }

    /// Arrows for the listed actions of each cell.
    pub fn arrows(title: impl Into<String>, cols: usize, actions: Vec<Vec<usize>>) -> Self {
        Self {
            title: title.into(),
            cols,
            shade: vec![1.0; actions.len()],
            marks: actions.into_iter().map(CellMark::Arrows).collect(),
        }
    }
}

/// Draw `panels` side by side, `per_row` in each row, with square cells of `cell`
/// pixels. All panels must have the same size.
pub fn save_grids(
    path: &Path,
    panels: &[GridPanel],
    per_row: usize,
    cell: i32,
) -> anyhow::Result<()> {
    const MARGIN: i32 = 20;
    const TITLE: i32 = 40;
    let first = panels
        .first()
        .ok_or_else(|| anyhow::anyhow!("no panels to draw"))?;
    let rows = i32::try_from(first.marks.len() / first.cols)?;
    let width = i32::try_from(first.cols)? * cell + 2 * MARGIN;
    let height = rows * cell + TITLE + MARGIN;
    let size = (
        u32::try_from(width)? * per_row as u32,
        u32::try_from(height)? * panels.len().div_ceil(per_row) as u32,
    );
    let root = BitMapBackend::new(path, size).into_drawing_area();
    root.fill(&WHITE)?;
    let centered = Pos::new(HPos::Center, VPos::Center);
    let title_font = TextStyle::from(("sans-serif", 22).into_font()).pos(centered);
    let cell_font = TextStyle::from(("sans-serif", f64::from(cell) * 0.32).into_font());
    for (k, panel) in panels.iter().enumerate() {
        let x0 = i32::try_from(k % per_row)? * width + MARGIN;
        let y0 = i32::try_from(k / per_row)? * height + TITLE;
        root.draw(&Text::new(
            panel.title.clone(),
            (x0 + width / 2 - MARGIN, y0 - TITLE / 2),
            title_font.clone(),
        ))?;
        for (s, (mark, &shade)) in panel.marks.iter().zip(&panel.shade).enumerate() {
            let x = x0 + i32::try_from(s % panel.cols)? * cell;
            let y = y0 + i32::try_from(s / panel.cols)? * cell;
            let corners = [(x, y), (x + cell, y + cell)];
            // Pale colors, so that black text stays readable.
            let fill = Colormap::Viridis.color(shade).mix(0.35);
            root.draw(&Rectangle::new(corners, fill.filled()))?;
            root.draw(&Rectangle::new(corners, BLACK))?;
            let (cx, cy) = (x + cell / 2, y + cell / 2);
            match mark {
                CellMark::Text(t) => {
                    let style = cell_font.clone().pos(centered);
                    root.draw(&Text::new(t.clone(), (cx, cy), style))?;
                }
                CellMark::Arrows(actions) => {
                    for &a in actions {
                        let (dx, dy) = match a {
                            RIGHT => (1, 0),
                            DOWN => (0, 1),
                            LEFT => (-1, 0),
                            _ => (0, -1),
                        };
                        let (tip, head) = (cell * 2 / 5, cell / 8);
                        let end = (cx + dx * tip, cy + dy * tip);
                        let base = (end.0 - dx * head, end.1 - dy * head);
                        root.draw(&PathElement::new([(cx, cy), base], BLACK.stroke_width(2)))?;
                        // The head's base corners lie across the direction (dx, dy).
                        let side = head * 2 / 3;
                        root.draw(&Polygon::new(
                            [
                                end,
                                (base.0 + dy * side, base.1 + dx * side),
                                (base.0 - dy * side, base.1 - dx * side),
                            ],
                            BLACK.filled(),
                        ))?;
                    }
                }
            }
        }
    }
    root.present()?;
    Ok(())
}
