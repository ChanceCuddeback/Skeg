//! `SINDYc` playground: a ball in a landscape that nobody knows. See how its equation appears while somebody pushes it,
//! and what an MPC can do with that equation.
//!
//! Run: `cargo run -p sindyc-playground --release`

use sindyc_playground::app::SindycApp;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SINDYc playground")
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };
    eframe::run_native(
        "sindyc-playground",
        options,
        Box::new(|_cc| Ok(Box::new(SindycApp::default()))),
    )
}
