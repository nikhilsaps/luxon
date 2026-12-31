//! The luxon application: a Jan-shaped shell with a thread sidebar, a chat
//! view, and a tabbed settings page. Engine-agnostic (talks to the trait only).

use eframe::egui;

use crate::engine::{Engine, MockEngine};
use crate::model::{Assistant, Message, Role, Settings, ThemeMode, Thread};
use crate::store;

#[derive(PartialEq, Eq, Clone, Copy)]
enum View {
    Chat,
    Settings,
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum SettingsTab {
    General,
    Parameters,
    Assistant,
    Engine,
    About,
}

pub struct LuxonApp {
    engine: Box<dyn Engine>,
    settings: Settings,
    assistant: Assistant,
    threads: Vec<Thread>,
    active: Option<String>,
    messages: Vec<Message>,
    input: String,
    view: View,
    tab: SettingsTab,
    theme_applied: bool,
}

impl LuxonApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let settings = store::load_settings();
        let assistant = store::load_assistant();
        let threads = store::list_threads();
        let active = threads.first().map(|t| t.id.clone());
        let messages = active
            .as_ref()
            .map(|id| store::load_messages(id))
            .unwrap_or_default();
        Self {
            engine: Box::new(MockEngine::new()),
            settings,
            assistant,
            threads,
            active,
            messages,
            input: String::new(),
            view: View::Chat,
            tab: SettingsTab::General,
            theme_applied: false,
        }
    }

    fn apply_theme(&self, ctx: &egui::Context) {
        match self.settings.theme {
            ThemeMode::Dark => ctx.set_visuals(egui::Visuals::dark()),
            ThemeMode::Light => ctx.set_visuals(egui::Visuals::light()),
            ThemeMode::System => {}
        }
    }

    fn select_thread(&mut self, id: &str) {
        self.active = Some(id.to_owned());
        self.messages = store::load_messages(id);
        self.view = View::Chat;
    }

    fn new_thread(&mut self) {
        self.active = None;
        self.messages.clear();
        self.input.clear();
        self.view = View::Chat;
    }

    fn delete_thread(&mut self, id: &str) {
        store::delete_thread(id);
        self.threads.retain(|t| t.id != id);
        if self.active.as_deref() == Some(id) {
            self.active = self.threads.first().map(|t| t.id.clone());
            self.messages = self
                .active
                .as_ref()
                .map(|i| store::load_messages(i))
                .unwrap_or_default();
        }
    }

    fn submit(&mut self) {
        let text = self.input.trim().to_owned();
        if text.is_empty() {
            return;
        }
        self.input.clear();

        // Create a thread on first message.
        if self.active.is_none() {
            let title: String = text.chars().take(40).collect();
            let t = Thread::new(title, self.settings.default_model.clone());
            let id = t.id.clone();
            store::save_thread(&t);
            self.threads.insert(0, t);
            self.active = Some(id);
            self.messages.clear();
        }

        self.messages.push(Message::new(Role::User, text));

        let system = self
            .assistant
            .instructions
            .replace("{{current_date}}", "today");
        let reply = self
            .engine
            .generate(&system, &self.messages, &self.assistant.parameters);
        self.messages.push(Message::new(Role::Assistant, reply));

        if let Some(id) = self.active.clone() {
            store::save_messages(&id, &self.messages);
            if let Some(t) = self.threads.iter_mut().find(|t| t.id == id) {
                t.updated = crate::model::now_ms();
                store::save_thread(t);
            }
            // keep most-recent on top
            self.threads.sort_by(|a, b| b.updated.cmp(&a.updated));
        }
    }

    // ---- rendering ----

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.heading("luxon");
            ui.separator();
            let title = self
                .active
                .as_ref()
                .and_then(|id| self.threads.iter().find(|t| &t.id == id))
                .map(|t| t.title.as_str())
                .unwrap_or("new chat");
            ui.label(egui::RichText::new(title).italics());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("settings").clicked() {
                    self.view = if self.view == View::Settings {
                        View::Chat
                    } else {
                        View::Settings
                    };
                }
                ui.label(format!("engine: {}", self.engine.name()));
            });
        });
        ui.add_space(4.0);
    }

    fn sidebar(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        if ui.button("+  New chat").clicked() {
            self.new_thread();
        }
        ui.separator();

        let list: Vec<(String, String)> = self
            .threads
            .iter()
            .map(|t| (t.id.clone(), t.title.clone()))
            .collect();

        let mut to_select: Option<String> = None;
        let mut to_delete: Option<String> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for (id, title) in &list {
                    ui.horizontal(|ui| {
                        let selected = self.active.as_deref() == Some(id);
                        if ui.selectable_label(selected, truncate(title, 24)).clicked() {
                            to_select = Some(id.clone());
                        }
                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                if ui.small_button("x").clicked() {
                                    to_delete = Some(id.clone());
                                }
                            },
                        );
                    });
                }
            });

        if let Some(id) = to_select {
            self.select_thread(&id);
        }
        if let Some(id) = to_delete {
            self.delete_thread(&id);
        }
    }

    fn chat(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("composer").show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let resp = ui.add_sized(
                    [ui.available_width() - 72.0, 28.0],
                    egui::TextEdit::singleline(&mut self.input)
                        .hint_text("Message luxon..."),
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
                    if self.messages.is_empty() {
                        ui.add_space(20.0);
                        ui.label(
                            egui::RichText::new("Start a conversation below.")
                                .weak(),
                        );
                    }
                    for m in &self.messages {
                        let (who, color) = match m.role {
                            Role::User => {
                                ("you", egui::Color32::from_rgb(120, 170, 255))
                            }
                            Role::Assistant => {
                                ("luxon", egui::Color32::from_rgb(170, 225, 150))
                            }
                            Role::System => {
                                ("system", egui::Color32::from_rgb(200, 180, 120))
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

    fn settings_page(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("settings_tabs")
            .default_size(150.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                ui.selectable_value(&mut self.tab, SettingsTab::General, "General");
                ui.selectable_value(&mut self.tab, SettingsTab::Parameters, "Parameters");
                ui.selectable_value(&mut self.tab, SettingsTab::Assistant, "Assistant");
                ui.selectable_value(&mut self.tab, SettingsTab::Engine, "Engine");
                ui.selectable_value(&mut self.tab, SettingsTab::About, "About");
            });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                SettingsTab::General => self.tab_general(ui),
                SettingsTab::Parameters => self.tab_parameters(ui),
                SettingsTab::Assistant => self.tab_assistant(ui),
                SettingsTab::Engine => self.tab_engine(ui),
                SettingsTab::About => self.tab_about(ui),
            });
        });
    }

    fn tab_general(&mut self, ui: &mut egui::Ui) {
        ui.heading("General");
        ui.add_space(8.0);
        ui.label("Theme");
        let mut changed = false;
        changed |= ui
            .radio_value(&mut self.settings.theme, ThemeMode::Dark, "Dark")
            .changed();
        changed |= ui
            .radio_value(&mut self.settings.theme, ThemeMode::Light, "Light")
            .changed();
        if changed {
            store::save_settings(&self.settings);
            self.theme_applied = false;
        }
        ui.add_space(12.0);
        ui.label("Data folder");
        ui.monospace(store::data_root().display().to_string());
    }

    fn tab_parameters(&mut self, ui: &mut egui::Ui) {
        ui.heading("Model Parameters");
        ui.add_space(8.0);
        let p = &mut self.assistant.parameters;
        let mut changed = false;
        changed |= ui
            .add(egui::Slider::new(&mut p.temperature, 0.0..=2.0).text("temperature"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut p.top_p, 0.0..=1.0).text("top_p"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut p.top_k, 0..=100).text("top_k"))
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut p.repeat_penalty, 0.8..=2.0)
                    .text("repeat_penalty"),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut p.max_tokens, 64..=8192).text("max_tokens"),
            )
            .changed();
        if changed {
            store::save_assistant(&self.assistant);
        }
    }

    fn tab_assistant(&mut self, ui: &mut egui::Ui) {
        ui.heading("Assistant");
        ui.add_space(8.0);
        let mut changed = false;
        ui.label("Name");
        changed |= ui.text_edit_singleline(&mut self.assistant.name).changed();
        ui.add_space(8.0);
        ui.label("System prompt (instructions)");
        changed |= ui
            .add(
                egui::TextEdit::multiline(&mut self.assistant.instructions)
                    .desired_rows(8)
                    .desired_width(f32::INFINITY),
            )
            .changed();
        if changed {
            store::save_assistant(&self.assistant);
        }
    }

    fn tab_engine(&mut self, ui: &mut egui::Ui) {
        ui.heading("Engine");
        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(
                "Inference backend: mock (real mistral.rs backend lands in M2).",
            )
            .weak(),
        );
        ui.add_space(8.0);
        let s = &mut self.settings;
        let mut changed = false;
        changed |= ui
            .add(egui::Slider::new(&mut s.ctx_size, 512..=131072).text("context size"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.gpu_layers, -1..=100).text("gpu layers (-1 = all)"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.threads, -1..=64).text("threads (-1 = auto)"))
            .changed();
        if changed {
            store::save_settings(&self.settings);
        }
    }

    fn tab_about(&mut self, ui: &mut egui::Ui) {
        ui.heading("About luxon");
        ui.add_space(8.0);
        ui.label(format!("version {}", env!("CARGO_PKG_VERSION")));
        ui.label("A tiny native local-LLM chat app. Pure Rust.");
        ui.add_space(6.0);
        ui.hyperlink_to("github.com/nikhilsaps/luxon", "https://github.com/nikhilsaps/luxon");
    }
}

impl eframe::App for LuxonApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        if !self.theme_applied {
            self.apply_theme(ui.ctx());
            self.theme_applied = true;
        }

        egui::Panel::top("header").show(ui, |ui| self.header(ui));
        egui::Panel::left("sidebar")
            .default_size(220.0)
            .show(ui, |ui| self.sidebar(ui));

        egui::CentralPanel::default().show(ui, |ui| match self.view {
            View::Chat => self.chat(ui),
            View::Settings => self.settings_page(ui),
        });
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_owned()
    } else {
        let t: String = s.chars().take(n).collect();
        format!("{t}...")
    }
}
