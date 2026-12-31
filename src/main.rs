//! luxon - a tiny native local-LLM chat app. Pure Rust, egui front end.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod attach;
mod engine;
mod extensions;
mod gguf;
mod hub;
mod markdown;
mod mcp;
mod model;
mod provider_api;
mod prompts;
mod providers;
mod quick;
mod rag;
mod runtime;
mod server;
mod store;
mod sys;
mod theme;

use app::LuxonApp;
use eframe::egui;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1240.0, 800.0])
            .with_min_inner_size([640.0, 420.0])
            .with_title("luxon"),
        ..Default::default()
    };
    eframe::run_native(
        "luxon",
        options,
        Box::new(|cc| Ok(Box::new(LuxonApp::new(cc)))),
    )
}
