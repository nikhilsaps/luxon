//! luxon - a tiny native local-LLM chat app. Pure Rust, egui front end.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;

use eframe::egui;
use engine::{Engine, MockEngine};

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 640.0])
            .with_min_inner_size([480.0, 360.0])
            .with_title("luxon"),
        ..Default::default()
    };
    eframe::run_native(
        "luxon",
        options,
        Box::new(|cc| Ok(Box::new(LuxonApp::new(cc)))),
    )
}

#[derive(PartialEq)]
enum Role {
    User,
    Assistant,
}

struct Message {
    role: Role,
    text: String,
}

struct LuxonApp {
    engine: Box<dyn Engine>,
    messages: Vec<Message>,
    input: String,
}

impl LuxonApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self {
            engine: Box::new(MockEngine::new()),
            messages: vec![Message {
                role: Role::Assistant,
                text: "luxon is awake. This is the mock engine; real inference lands in M1."
                    .to_owned(),
            }],
            input: String::new(),
        }
    }

    fn submit(&mut self) {
        let text = self.input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        self.input.clear();
        self.messages.push(Message {
            role: Role::User,
            text: text.clone(),
        });
        let reply = self.engine.send(&text);
        self.messages.push(Message {
            role: Role::Assistant,
            text: reply,
        });
    }
}

impl eframe::App for LuxonApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("top").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading("luxon");
                ui.separator();
                ui.label(format!("engine: {}", self.engine.name()));
            });
            ui.add_space(4.0);
        });

        egui::Panel::bottom("input").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let resp = ui.add_sized(
                    [ui.available_width() - 72.0, 28.0],
                    egui::TextEdit::singleline(&mut self.input).hint_text("Message luxon..."),
                );
                let clicked = ui.button("Send").clicked();
                let entered =
                    resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if clicked || entered {
                    self.submit();
                    resp.request_focus();
                }
            });
            ui.add_space(6.0);
        });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for m in &self.messages {
                        let (who, color) = match m.role {
                            Role::User => ("you", egui::Color32::from_rgb(120, 170, 255)),
                            Role::Assistant => {
                                ("luxon", egui::Color32::from_rgb(170, 225, 150))
                            }
                        };
                        ui.horizontal_wrapped(|ui| {
                            ui.colored_label(color, format!("{who}:"));
                            ui.label(&m.text);
                        });
                        ui.add_space(8.0);
                    }
                });
        });
    }
}
