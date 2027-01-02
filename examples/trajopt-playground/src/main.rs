//! Trajectory optimization playground: see how a solver bends a first guess into a motion that a pendulum can do,
//! and what the plan is worth when a real pendulum plays it.
//!
//! Run: `cargo run -p trajopt-playground --release`

use trajopt_playground::app::TrajoptApp;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Trajectory optimization playground")
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };
    eframe::run_native(
        "trajopt-playground",
        options,
        Box::new(|_cc| Ok(Box::new(TrajoptApp::default()))),
    )
}
