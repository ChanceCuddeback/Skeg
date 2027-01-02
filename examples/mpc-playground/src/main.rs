//! MPC playground: a brick on ice under model predictive control. See what it plans, do one step at a time,
//! and change the length of the plan, the limits and the real brick while it runs.
//!
//! Run: `cargo run -p mpc-playground --release`

use mpc_playground::app::MpcApp;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("MPC playground")
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };
    eframe::run_native(
        "mpc-playground",
        options,
        Box::new(|_cc| Ok(Box::new(MpcApp::default()))),
    )
}
