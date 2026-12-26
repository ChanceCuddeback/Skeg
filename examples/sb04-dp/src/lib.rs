//! Shared pieces for the Sutton & Barto Chapter 4 examples.
//!
//! [`save_grids`] draws tables over a grid of states: a number or arrows in every
//! cell, a background color, and optional axes.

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

/// A grid of cells with a title.
#[derive(Clone, Debug)]
pub struct GridPanel {
    /// Text above the grid.
    pub title: String,
    /// Number of columns.
    pub cols: usize,
    /// Contents and background of the cells, row by row.
    pub cells: Vec<(CellMark, RGBColor)>,
    /// Names of the horizontal and vertical axis, whose ticks count the cells from 0.
    /// With axes, row 0 is at the bottom, as in a plot; without, at the top.
    pub axes: Option<(String, String)>,
}

/// Pale version of the color for `t` in `[0, 1]`, so that black text stays readable.
pub fn pale(map: &Colormap, t: f64) -> RGBColor {
    let RGBColor(r, g, b) = map.color(t);
    let halfway_to_white = |v: u8| 128 + v / 2;
    RGBColor(
        halfway_to_white(r),
        halfway_to_white(g),
        halfway_to_white(b),
    )
}

/// Draw `panels`, `per_row` in each row, with square cells of `cell` pixels. All
/// panels must have the same size and either all or none of them axes.
pub fn save_grids(
    path: &Path,
    panels: &[GridPanel],
    per_row: usize,
    cell: i32,
) -> anyhow::Result<()> {
    const RIGHT_MARGIN: i32 = 16;
    const TITLE: i32 = 40;
    let first = panels
        .first()
        .ok_or_else(|| anyhow::anyhow!("no panels to draw"))?;
    let rows = i32::try_from(first.cells.len() / first.cols)?;
    let cols = i32::try_from(first.cols)?;
    let axis_space = if first.axes.is_some() { 50 } else { 16 };
    let width = axis_space + cols * cell + RIGHT_MARGIN;
    let height = TITLE + rows * cell + axis_space;
    let size = (
        u32::try_from(width)? * per_row as u32,
        u32::try_from(height)? * panels.len().div_ceil(per_row) as u32,
    );
    let root = BitMapBackend::new(path, size).into_drawing_area();
    root.fill(&WHITE)?;
    let font = |size: f64| {
        TextStyle::from(("sans-serif", size).into_font()).pos(Pos::new(HPos::Center, VPos::Center))
    };
    for (k, panel) in panels.iter().enumerate() {
        let x0 = i32::try_from(k % per_row)? * width + axis_space;
        let y0 = i32::try_from(k / per_row)? * height + TITLE;
        let middle = (x0 + cols * cell / 2, y0 + rows * cell / 2);
        root.draw(&Text::new(
            panel.title.clone(),
            (middle.0, y0 - TITLE / 2),
            font(20.0),
        ))?;
        for (s, (mark, fill)) in panel.cells.iter().enumerate() {
            let row = i32::try_from(s / panel.cols)?;
            let row = if panel.axes.is_some() {
                rows - 1 - row
            } else {
                row
            };
            let x = x0 + i32::try_from(s % panel.cols)? * cell;
            let y = y0 + row * cell;
            let corners = [(x, y), (x + cell, y + cell)];
            root.draw(&Rectangle::new(corners, fill.filled()))?;
            root.draw(&Rectangle::new(corners, RGBColor(150, 150, 150)))?;
            let center = (x + cell / 2, y + cell / 2);
            match mark {
                CellMark::Text(t) => {
                    let size = (f64::from(cell) * 0.32).max(11.0);
                    root.draw(&Text::new(t.clone(), center, font(size)))?;
                }
                CellMark::Arrows(actions) => {
                    for &a in actions {
                        let (line, head) = arrow(center, a, cell);
                        root.draw(&PathElement::new(line, BLACK.stroke_width(2)))?;
                        root.draw(&Polygon::new(head, BLACK.filled()))?;
                    }
                }
            }
        }
        if let Some((x_name, y_name)) = &panel.axes {
            let bottom = y0 + rows * cell;
            for i in (0..cols).step_by(5) {
                let at = (x0 + i * cell + cell / 2, bottom + 12);
                root.draw(&Text::new(i.to_string(), at, font(13.0)))?;
            }
            for i in (0..rows).step_by(5) {
                let at = (x0 - 12, bottom - i * cell - cell / 2);
                root.draw(&Text::new(i.to_string(), at, font(13.0)))?;
            }
            root.draw(&Text::new(
                x_name.clone(),
                (middle.0, bottom + 32),
                font(15.0),
            ))?;
            let upward = TextStyle::from(
                ("sans-serif", 15)
                    .into_font()
                    .transform(FontTransform::Rotate270),
            )
            .pos(Pos::new(HPos::Center, VPos::Center));
            root.draw(&Text::new(y_name.clone(), (x0 - 34, middle.1), upward))?;
        }
    }
    root.present()?;
    Ok(())
}

/// Position in pixels.
type Pixel = (i32, i32);

/// Shaft and head of an arrow from the center of a cell in direction `action`.
fn arrow(center: Pixel, action: usize, cell: i32) -> ([Pixel; 2], [Pixel; 3]) {
    let (dx, dy) = match action {
        RIGHT => (1, 0),
        DOWN => (0, 1),
        LEFT => (-1, 0),
        _ => (0, -1),
    };
    let (length, head) = (cell * 2 / 5, cell / 8);
    let tip = (center.0 + dx * length, center.1 + dy * length);
    let base = (tip.0 - dx * head, tip.1 - dy * head);
    // The other corners of the head lie across the direction (dx, dy).
    let side = head * 2 / 3;
    (
        [center, base],
        [
            tip,
            (base.0 + dy * side, base.1 + dx * side),
            (base.0 - dy * side, base.1 - dx * side),
        ],
    )
}
